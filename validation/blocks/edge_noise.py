"""Edge noise (test fixture): adds white plus flicker-type (1/f^gamma) time noise to an edge.

The added time error x[k] has the one-sided density S_x(f) = 2 sigma^2 / fref + h / f^gamma (s^2/Hz), so a
white part of sigma rms per edge and a coloured part of level h (gamma = 1: flicker). Referred to an oscillator at f0 it reads
L(f) = (2 pi f0)^2 S_x(f) / 2. The flicker sequence is shaped in the frequency domain once, in reset.
Every block in blocks/ is white; this fixture stands in for the in-band flicker of a DTC or reference.
"""
import math

import numpy as np

inputs = {"t": "time"}
outputs = {"t_n": "time"}
params = {"sigma": 0.0, "h": 0.0, "gamma": 1.0}
noise = {"sigma": 0.0, "h": 0.0}


def reset(b):
    n, fs, rng = b.sim.n, b.sim.fref, b.sim.rng
    x = rng.standard_normal(n) * b.sigma if b.sigma > 0 else np.zeros(n)
    if b.h > 0:
        W = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / fs)
        g = np.zeros_like(f)
        g[1:] = np.sqrt(b.h / f[1:] ** b.gamma * fs / 2)   # unit white has S = 2/fs; scale it to h/f^gamma
        x = x + np.fft.irfft(W * g, n)
    b.x = x.tolist()


def step(b, t):
    return t + b.x[b.sim.k]
