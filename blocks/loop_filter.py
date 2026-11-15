"""Passive type-II loop filter driven by a current: C2 in parallel with (R + C1).

The input current flows during the first duty fraction of each reference cycle (duty = 1: always on, e.g. a held sampler driving a gm). Each cycle is split into steps exact sub-steps; the output is the control voltage averaged over the cycle, which is what sets the oscillator's average period.
"""
import numpy as np
from scipy.linalg import expm

inputs = {"i": "current"}
outputs = {"v": "voltage"}
params = {"r": 3e3, "c1": 100e-12, "c2": 7e-12, "duty": 1.0, "v0": 0.5, "steps": 8}


def reset(b):
    R, C1, C2 = b.r, b.c1, b.c2
    # state: v (across C2, the output) and v1 (across C1); the current enters the v node
    M = np.array([[-1 / (R * C2), 1 / (R * C2), 1 / C2],
                  [1 / (R * C1), -1 / (R * C1), 0.0],
                  [0.0, 0.0, 0.0]])
    b.E = expm(M * b.sim.tref / b.steps).tolist()     # exact step for a constant current
    b.v, b.v1 = b.v0, b.v0


def step(b, i):
    (p00, p01, g0), (p10, p11, g1), _ = b.E
    on = round(b.duty * b.steps)
    v, v1 = b.v, b.v1
    total = 0.5 * v
    for s in range(b.steps):
        u = i if s < on else 0.0
        v, v1 = p00 * v + p01 * v1 + g0 * u, p10 * v + p11 * v1 + g1 * u
        total += v
    total -= 0.5 * v
    b.v, b.v1 = v, v1
    return total / b.steps
