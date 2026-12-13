"""Week 2: quantize the trained model to int8 and compile it into tiles.

Writes build/compiled/{snn_net.npz, tile.hex, weight.hex, meta.json}
and the MNIST test set as int8 (build/compiled/mnist_test_int8.npz) for the board.

Usage:
    .venv/bin/python sw/scripts/compile_model.py --ckpt models/snn_784_128_10.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn.compiler import compile_mlp, quantize_input, quantize_weight  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/snn_784_128_10.pt")
    ap.add_argument("--out", default="build/compiled")
    ap.add_argument("--data", default="data")
    ap.add_argument("--skip-zero-tiles", action="store_true")
    ap.add_argument("--scale", type=int, default=64, help="w_int = round(w*scale); threshold = scale (<=127)")
    ap.add_argument("--wbits", type=int, default=8, help="weight bit-width 2..8 (Week 3 sweep)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck["state_dict"]
    keys = sorted(k for k in sd if k.startswith("fcs.") and k.endswith(".weight"))
    w_int = [quantize_weight(sd[k].numpy(), args.scale, args.wbits) for k in keys]
    for k, w in zip(keys, w_int):
        print(f"{k}: shape {w.shape}, int8 range [{w.min()}, {w.max()}], "
              f"zeros {100 * (w == 0).mean():.1f}%")

    net = compile_mlp(w_int, skip_zero_tiles=args.skip_zero_tiles)
    net.meta.update(thresh=args.scale, scale=args.scale, wbits=args.wbits, num_steps=ck["num_steps"], float_acc=ck.get("float_acc"), ckpt=args.ckpt)
    net.save(args.out)
    print(f"{net.num_tiles} tiles, {net.n_neurons} neurons -> {args.out}")

    test = datasets.MNIST(args.data, train=False, download=True, transform=transforms.ToTensor())
    x = test.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    np.savez_compressed(Path(args.out) / "mnist_test_int8.npz",
                        x=quantize_input(x, args.scale), y=test.targets.numpy().astype(np.int8))
    print("saved int8 MNIST test set")


if __name__ == "__main__":
    main()
