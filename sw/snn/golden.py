"""Bit-exact integer model of hw/rtl/snn_core.v (numpy only).

Used for three things:
  1. the "simulation" accuracy that the on-board accuracy must match (Week 2 check-in),
  2. expected outputs for the RTL testbench,
  3. the ARM Cortex-A9 software baseline (run this file on the PYNQ board).

Semantics per timestep t (all neurons, synaptic delay = 1 timestep):
    v       = mem + W @ spk_{t-1} + ext
    spk_t   = v > thresh      (thresh register, default 64)
    mem     = where(spk_t, 0, v)
Output = spike count of the output neurons over all timesteps.
"""
from __future__ import annotations

import numpy as np

from .compiler import CompiledNet

MEM_BITS = 24


def run(net: CompiledNet, ext: np.ndarray, num_steps: int,
        W: np.ndarray | None = None, check_overflow: bool = True) -> np.ndarray:
    """ext: (B, n_neurons) int8 external input. Returns (B, n_out) spike counts."""
    if W is None:
        W = net.dense_weight()
    ext = np.atleast_2d(ext).astype(np.int32)
    B = ext.shape[0]
    mem = np.zeros((B, net.n_neurons), dtype=np.int64)
    spk = np.zeros((B, net.n_neurons), dtype=np.float32)
    counts = np.zeros((B, len(net.output_neurons)), dtype=np.int32)
    # float32 matmul uses BLAS (much faster than numpy's int matmul, esp. on the A9) and is
    # exact here: every partial sum is an integer with |x| <= n_neurons*128 << 2^24.
    WT = W.T.astype(np.float32)
    lim = 1 << (MEM_BITS - 1)
    thresh = net.thresh
    for _ in range(num_steps):
        v = mem + (spk @ WT).astype(np.int64) + ext
        if check_overflow and (v.max() >= lim or v.min() < -lim):
            raise OverflowError("membrane exceeds 24-bit range; raise MW in snn_core.v")
        fire = v > thresh
        mem = np.where(fire, 0, v)
        spk = fire.astype(np.float32)
        counts += fire[:, net.output_neurons]
    return counts


def run_event(net: CompiledNet, ext: np.ndarray, num_steps: int,
              W: np.ndarray | None = None) -> np.ndarray:
    """Event-driven single-image version of run() (the A9 software baseline).

    Same integer semantics, but per timestep it only adds the weight rows of neurons
    that spiked (spikes are sparse) and only for post-synaptic neurons that have any
    input synapse (784-128-10: 138 of 928 neurons). ext: (n_neurons,) int8.
    """
    if W is None:
        W = net.dense_weight()
    ext = np.asarray(ext).reshape(-1).astype(np.int64)
    post = np.flatnonzero(W.any(axis=1))              # neurons with incoming synapses
    WT = np.ascontiguousarray(W[post].T.astype(np.int64))   # (pre, post_subset)
    thresh = net.thresh
    mem = np.zeros(net.n_neurons, dtype=np.int64)
    active = np.zeros(0, dtype=np.int64)              # neurons that spiked at t-1
    out = np.asarray(net.output_neurons)
    counts = np.zeros(len(out), dtype=np.int64)
    for _ in range(num_steps):
        v = mem + ext
        if active.size:
            v[post] += WT[active].sum(axis=0)
        fire = v > thresh
        mem = np.where(fire, 0, v)
        active = np.flatnonzero(fire)
        counts += fire[out]
    return counts


def predict(net: CompiledNet, x_int: np.ndarray, num_steps: int, W=None) -> np.ndarray:
    """x_int: (B, n_inputs) int8 quantized inputs -> (B,) predicted class (argmax, ties -> lowest)."""
    ext = np.zeros((x_int.shape[0], net.n_neurons), dtype=np.int8)
    ext[:, net.input_neurons] = x_int
    return run(net, ext, num_steps, W).argmax(axis=1)


def expected_cycles(net: CompiledNet, num_steps: int) -> int:
    """Cycle model of snn_core.v: 64 clear cycles + per step (tiles + pipeline drain)."""
    drain = 8   # pipeline depth incl. RAM write (rev 2)
    return 64 + num_steps * (net.num_tiles + drain)
