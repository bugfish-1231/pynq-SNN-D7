"""Smoke test for the live demo server (run from WSL/PC): random MNIST samples at every T,
plus a synthetic hand-drawn '1' sent through /predict exactly like the browser does."""
import base64
import json
import sys
import urllib.request

import numpy as np

HOST = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.2.99:8080"


def post(path, body):
    req = urllib.request.Request(HOST + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return json.load(e)


def png_of(img):  # minimal grayscale PNG encoder (no PIL/cv2 needed on the PC)
    import struct
    import zlib
    h, w = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


ok = 0
for t in (25, 50, 100, 25, 25, 25):
    j = post("/sample", {"steps": t})
    ok += j["pred"] == j["label"]
    print(f"/sample T={t:3d}: label {j['label']} pred {j['pred']} agree={j['agree']} "
          f"PL {j['pl_ms']:.3f} ms e2e {j['e2e_ms']:.2f} ms A9 {j['a9_ms']:.1f} ms")

canvas = np.zeros((280, 280), np.uint8)
canvas[50:230, 130:150] = 255                      # a vertical stroke = "1"
j = post("/predict", {"steps": 25, "png": "data:image/png;base64," + base64.b64encode(png_of(canvas)).decode()})
print("/predict drawn '1':", {k: j[k] for k in ("pred", "counts", "agree", "pl_ms")} if "pred" in j else j)
print("/predict empty:", post("/predict", {"steps": 25, "png": "data:image/png;base64," +
                                            base64.b64encode(png_of(np.zeros((280, 280), np.uint8))).decode()}))
