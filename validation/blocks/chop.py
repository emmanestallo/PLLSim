"""DTC chopping switch (test fixture) after Moleri et al., VLSI 2024 (Figs. 2-4).

Each cycle a random bit c[k] (seeded from the run's generator) puts the DTC either on the reference path
(c = 0: outputs ref_d and div) or on the divider path with the sign of its code swapped (c = 1: outputs
ref + toff2 and div_d). toff2 = 2 Toff is the fixed-offset correction that the paper's offset-DTC and
overflow-offset calibration supply; here it is ideal (converged). Wire ref_d from a DTC driven by +code and
div_d from an identical DTC driven by -code. on = 0 holds c = 0 (no chopping).
The DTC's own noise rides on whichever path holds the DTC, so chopping flips its sign at the PD:
jitter is its white part (rms, s per edge) and h its flicker part, S(f) = h / f (s^2/Hz, one-sided).
"""
import numpy as np

inputs = {"ref": "time", "ref_d": "time", "div": "time", "div_d": "time"}
outputs = {"r": "time", "d": "time", "c": "digital"}
params = {"on": 1, "toff2": 0.0, "jitter": 0.0, "h": 0.0}
noise = {"jitter": 0.0, "h": 0.0}


def reset(b):
    n, fs = b.sim.n, b.sim.fref
    b.c = (b.sim.rng.integers(0, 2, n) if b.on else [0] * n)
    b.c = [int(x) for x in b.c]
    x = b.sim.rng.standard_normal(n) * b.jitter if b.jitter > 0 else None
    if b.h > 0:
        W = np.fft.rfft(b.sim.rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / fs)
        g = np.zeros_like(f)
        g[1:] = np.sqrt(b.h / f[1:] * fs / 2)
        fl = np.fft.irfft(W * g, n)
        x = fl if x is None else x + fl
    b.nz = None if x is None else x.tolist()


def step(b, ref, ref_d, div, div_d):
    k = b.sim.k
    n = 0.0 if b.nz is None else b.nz[k]
    if b.c[k]:
        return ref + b.toff2, div_d + n, 1
    return ref_d + n, div, 0
