"""PYNQ driver for the snn_axi overlay (runs on the PYNQ-Z2, Python 3 + pynq + numpy).

Register map: see hw/rtl/snn_axi.v.
"""
from __future__ import annotations

import time

import numpy as np
from pynq import MMIO, Overlay

REG_CTRL, REG_STATUS, REG_NUM_TILES, REG_NUM_STEPS, REG_CYCLES, REG_VERSION = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14
REG_THRESH = 0x18
OFF_OUT_CNT, OFF_TILE, OFF_INPUT, OFF_WEIGHT = 0x40, 0x1000, 0x2000, 0x20000
VERSION = 0x534E4E01
F_CLK_HZ = 100e6


class SNNAccel:
    def __init__(self, bitfile: str = "overlays/snn.bit", download: bool = True):
        self.ol = Overlay(bitfile, download=download)
        ip = self.ol.ip_dict["snn_axi_0"]
        self.mmio = MMIO(ip["phys_addr"], ip["addr_range"])
        v = self.mmio.read(REG_VERSION)
        if v != VERSION:
            raise RuntimeError(f"unexpected VERSION 0x{v:08x}")
        self.net = None

    # ------------------------------------------------------------------
    def _write_words(self, offset: int, words: np.ndarray, fast: bool):
        words = np.asarray(words, dtype=np.uint32)
        if fast:      # numpy bulk copy into the mapped window
            self.mmio.array[offset // 4: offset // 4 + len(words)] = words
        else:         # one 32-bit AXI-Lite write per word (slow but simplest)
            for i, w in enumerate(words):
                self.mmio.write(offset + 4 * i, int(w))

    def load_network(self, net, num_steps: int, fast: bool = True):
        """net: snn.compiler.CompiledNet."""
        t0 = time.perf_counter()
        self._write_words(OFF_TILE, net.tiles, fast)
        self._write_words(OFF_WEIGHT, net.weight_words(), fast)
        self.mmio.write(REG_NUM_TILES, net.num_tiles)
        self.mmio.write(REG_NUM_STEPS, num_steps)
        self.mmio.write(REG_THRESH, net.thresh)
        self.net, self.num_steps = net, num_steps
        return time.perf_counter() - t0

    def infer(self, x_int: np.ndarray, fast: bool = True):
        """x_int: (n_inputs,) int8. Returns (counts[n_out], pl_cycles)."""
        ext = self.net.make_ext(x_int)
        self._write_words(OFF_INPUT, self.net.ext_words(ext), fast)
        self.mmio.write(REG_CTRL, 1)
        t0 = time.perf_counter()
        while not (self.mmio.read(REG_STATUS) & 1):
            if time.perf_counter() - t0 > 1.0:     # a run takes < 1 ms
                raise TimeoutError(f"SNN core did not finish: STATUS=0x{self.mmio.read(REG_STATUS):x}")
        cycles = self.mmio.read(REG_CYCLES)
        n_out = len(self.net.output_neurons)
        base = int(self.net.output_neurons[0]) % 16
        counts = np.array([self.mmio.read(OFF_OUT_CNT + 4 * (base + i)) for i in range(n_out)])
        return counts, cycles

    def predict(self, x_int: np.ndarray, fast: bool = True):
        counts, cycles = self.infer(x_int, fast)
        return int(np.argmax(counts)), counts, cycles
