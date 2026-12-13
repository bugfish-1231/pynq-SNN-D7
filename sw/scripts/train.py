"""Week 1/2: train the 784-128-10 SNN on MNIST with snnTorch surrogate gradients (BPTT).

Usage (from repo root):
    .venv/bin/python sw/scripts/train.py --epochs 3 --steps 25 --out models/snn_784_128_10.pt
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn.model import SpikingMLP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--steps", type=int, default=25, help="timesteps T")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/snn_784_128_10.pt")
    args = ap.parse_args()

    torch.manual_seed(0)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda t: t.view(-1))])
    train = datasets.MNIST(args.data, train=True, download=True, transform=tf)
    test = datasets.MNIST(args.data, train=False, download=True, transform=tf)
    tl = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True)
    vl = torch.utils.data.DataLoader(test, batch_size=1000)

    net = SpikingMLP((784, args.hidden, 10), num_steps=args.steps)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        net.train(); t0 = time.time()
        for i, (x, y) in enumerate(tl):
            counts, _ = net(x)
            loss = loss_fn(counts, y)          # rate code: spike counts used as logits
            opt.zero_grad(); loss.backward(); opt.step()
            net.clamp_weights()                # keep weights inside the int8 range
            if i % 100 == 0:
                acc = (counts.argmax(1) == y).float().mean().item()
                print(f"ep {ep} it {i:4d} loss {loss.item():.3f} acc {acc:.3f}")
        net.eval(); correct = 0
        with torch.no_grad():
            for x, y in vl:
                correct += (net(x)[0].argmax(1) == y).sum().item()
        print(f"epoch {ep}: float test acc {100 * correct / len(test):.2f}%  ({time.time() - t0:.0f}s)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "sizes": net.sizes, "num_steps": args.steps,
                "float_acc": 100 * correct / len(test)}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
