"""PyTorch / snnTorch model whose forward pass equals the hardware semantics.

* Integrate-and-fire without leak (beta = 1), threshold 1.0, reset to zero
  (paper Sec. 3.1: "there is no leak mechanism").
* Spike function: snntorch.surrogate.atan()  (forward: mem - thr > 0,
  backward: arctan surrogate, paper Sec. 2.2).
* Input layer = IF neurons driven by direct current injection of the pixel value
  (paper Sec. 3.1, "Input encoding").
* One-timestep synaptic delay between layers (paper Sec. 4.1).
After training: w_int = round(64 * w), x_int = round(64 * x), threshold = 64.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from snntorch import surrogate

W_MAX = 127 / 64      # int8 range after scaling by 64
W_MIN = -128 / 64


class IF(nn.Module):
    """IF neuron: v = mem + I ; spk = H(v - thr) ; mem = v * (1 - spk)."""

    def __init__(self, threshold: float = 1.0):
        super().__init__()
        self.threshold = threshold
        self.spike_fn = surrogate.atan()

    def forward(self, cur, mem):
        v = mem + cur
        spk = self.spike_fn(v - self.threshold)
        mem = v * (1.0 - spk.detach())          # reset to zero, no grad through reset
        return spk, mem


class SpikingMLP(nn.Module):
    def __init__(self, sizes=(784, 128, 10), num_steps: int = 25):
        super().__init__()
        self.sizes = list(sizes)
        self.num_steps = num_steps
        self.fcs = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(sizes[:-1], sizes[1:]))
        self.neurons = nn.ModuleList(IF() for _ in sizes)

    def forward(self, x):
        """x: (B, n_in) in [0, 1]. Returns spike counts (B, n_out) and output spikes (T, B, n_out)."""
        B = x.shape[0]
        mems = [torch.zeros(B, s, device=x.device) for s in self.sizes]
        prev = [torch.zeros(B, s, device=x.device) for s in self.sizes]   # spikes at t-1
        out = []
        for _ in range(self.num_steps):
            new = []
            for l, neuron in enumerate(self.neurons):
                cur = x if l == 0 else self.fcs[l - 1](prev[l - 1])
                spk, mems[l] = neuron(cur, mems[l])
                new.append(spk)
            prev = new
            out.append(new[-1])
        out = torch.stack(out)
        return out.sum(0), out

    @torch.no_grad()
    def clamp_weights(self):
        for fc in self.fcs:
            fc.weight.clamp_(W_MIN, W_MAX)
