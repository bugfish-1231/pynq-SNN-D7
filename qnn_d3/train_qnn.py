"""Week 3: equal-size QNN baseline (784-128-10, no bias) with Brevitas QAT — software only.

Same data, optimiser, batch, lr and epochs as the SNN (sw/scripts/train.py), so the only
difference is the neuron model. No FINN build (no Docker / Linux Vivado on this machine).

Usage (WSL repo root, needs `pip install brevitas`):
    .venv/bin/python qnn_d3/train_qnn.py            # float, W8A8, W4A4, W2A2
Writes qnn_d3/results/qnn_eval.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

import brevitas.nn as qnn

ROOT = Path(__file__).resolve().parents[1]


class QMLP(nn.Module):
    def __init__(self, wbits: int | None, abits: int | None, hidden: int = 128):
        super().__init__()
        if wbits is None:   # float reference, same topology
            self.net = nn.Sequential(nn.Linear(784, hidden, bias=False), nn.ReLU(),
                                     nn.Linear(hidden, 10, bias=False))
        else:
            self.net = nn.Sequential(
                qnn.QuantIdentity(bit_width=abits, return_quant_tensor=True),
                qnn.QuantLinear(784, hidden, bias=False, weight_bit_width=wbits),
                qnn.QuantReLU(bit_width=abits, return_quant_tensor=True),
                qnn.QuantLinear(hidden, 10, bias=False, weight_bit_width=wbits))

    def forward(self, x):
        return self.net(x.flatten(1))


def evaluate(model, loader):
    model.eval(); ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            ok += (model(x).argmax(1) == y).sum().item(); n += len(y)
    return 100.0 * ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--configs", default="float,8x8,4x4,2x2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="qnn_d3/results/qnn_eval.json")
    args = ap.parse_args()

    tf = transforms.ToTensor()
    train = datasets.MNIST(ROOT / "data", train=True, download=True, transform=tf)
    test = datasets.MNIST(ROOT / "data", train=False, download=True, transform=tf)
    tl = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True)
    vl = torch.utils.data.DataLoader(test, batch_size=1000)

    results = []
    for cfg in args.configs.split(","):
        torch.manual_seed(args.seed)
        wb, ab = (None, None) if cfg == "float" else map(int, cfg.split("x"))
        model = QMLP(wb, ab)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            for x, y in tl:
                opt.zero_grad(); F.cross_entropy(model(x), y).backward(); opt.step()
            print(f"{cfg} epoch {ep + 1}: test {evaluate(model, vl):.2f}%", flush=True)
        r = dict(config=cfg, wbits=wb, abits=ab, epochs=args.epochs, test_acc=evaluate(model, vl),
                 train_s=round(time.time() - t0, 1), macs_per_img=784 * 128 + 128 * 10,
                 weight_kbit=(784 * 128 + 128 * 10) * (wb or 32) / 1000)
        print(json.dumps(r), flush=True)
        results.append(r)

    out = ROOT / args.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(seed=args.seed, epochs=args.epochs, results=results), indent=2))


if __name__ == "__main__":
    main()
