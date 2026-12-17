"""Week 3 live demo: draw a digit in the browser, classify it on the PL SNN accelerator.

Run on the PYNQ-Z2 as root (overlay download needs it), then open http://192.168.2.99:8080
    sudo -i python3 /home/xilinx/snn/sw/board/demo_server.py
Python standard library + numpy + OpenCV (both in the PYNQ venv); no extra packages.

Every request also runs the bit-exact golden model on the A9, so the page shows live that
board and simulation agree, and how much faster the PL is.
"""
import argparse
import base64
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw"))
from board.snn_driver import F_CLK_HZ, REG_NUM_STEPS, SNNAccel  # noqa: E402
from snn import golden  # noqa: E402
from snn.compiler import CompiledNet, quantize_input  # noqa: E402

PAGE = Path(__file__).resolve().parent / "demo" / "index.html"


def mnist_preprocess(gray: np.ndarray) -> np.ndarray | None:
    """White-on-black drawing (any size) -> 28x28 float in [0,1], MNIST style:
    crop to the bounding box, fit into 20x20 keeping aspect ratio, centre by centre of mass."""
    img = gray.astype(np.float32) / 255.0
    ys, xs = np.nonzero(img > 0.1)
    if len(ys) == 0:
        return None
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    m = out.sum()
    cy = (out.sum(axis=1) * np.arange(28)).sum() / m
    cx = (out.sum(axis=0) * np.arange(28)).sum() / m
    M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
    out = cv2.warpAffine(out, M, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 1)


class Demo:
    def __init__(self, bit: str, net_dir: str, steps: int):
        self.net = CompiledNet.load(net_dir)
        self.W = self.net.dense_weight()
        d = np.load(Path(net_dir) / "mnist_test_int8.npz")
        self.test_x, self.test_y = d["x"], d["y"]
        self.acc = SNNAccel(bit)
        self.acc.load_network(self.net, steps)
        self.steps = steps
        self.stats = dict(n=0, agree=0)

    def set_steps(self, t: int):
        if t != self.steps:
            self.acc.mmio.write(REG_NUM_STEPS, t)
            self.acc.num_steps = self.steps = t

    def classify(self, x_int: np.ndarray, steps: int, label=None) -> dict:
        self.set_steps(steps)
        t0 = time.perf_counter()
        pred, counts, cyc = self.acc.predict(x_int)
        e2e = time.perf_counter() - t0
        t0 = time.perf_counter()
        gcounts = golden.run_event(self.net, self.net.make_ext(x_int), steps, self.W)
        a9 = time.perf_counter() - t0
        gpred = int(np.argmax(gcounts))
        agree = bool(np.array_equal(np.asarray(counts), np.asarray(gcounts)))
        self.stats["n"] += 1; self.stats["agree"] += int(agree)
        return dict(pred=pred, counts=[int(c) for c in counts], golden_pred=gpred,
                    golden_counts=[int(c) for c in gcounts], agree=agree, steps=steps,
                    pl_cycles=int(cyc), pl_ms=cyc / F_CLK_HZ * 1e3, e2e_ms=1e3 * e2e, a9_ms=1e3 * a9,
                    image=[int(v) for v in np.asarray(x_int).reshape(-1)], label=label,
                    session=dict(self.stats))


def make_handler(demo: Demo):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                steps = int(req.get("steps", 25))
                if steps not in (25, 50, 100):
                    raise ValueError("steps must be 25, 50 or 100")
                if self.path == "/predict":
                    png = base64.b64decode(req["png"].split(",", 1)[1])
                    gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                    x = mnist_preprocess(gray)
                    if x is None:
                        return self._send(400, b'{"error":"empty drawing"}')
                    res = demo.classify(quantize_input(x.reshape(-1), demo.net.meta.get("scale", 64)), steps)
                elif self.path == "/sample":
                    i = int(np.random.randint(len(demo.test_x)))
                    res = demo.classify(demo.test_x[i], steps, label=int(demo.test_y[i]))
                    res["index"] = i
                else:
                    return self._send(404, b'{"error":"not found"}')
                self._send(200, json.dumps(res).encode())
            except Exception as e:  # report to the page instead of dropping the connection
                self._send(500, json.dumps(dict(error=str(e))).encode())

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default=str(ROOT / "hw/overlays/snn.bit"))
    ap.add_argument("--net", default=str(ROOT / "build/compiled"))
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    demo = Demo(args.bit, args.net, args.steps)
    print(f"SNN demo ready: http://<board-ip>:{args.port}  (Ctrl-C to stop)", flush=True)
    HTTPServer(("0.0.0.0", args.port), make_handler(demo)).serve_forever()


if __name__ == "__main__":
    main()
