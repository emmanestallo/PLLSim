"""Passive type-II loop filter driven by a current (cycle-average model for the separate vco + divider blocks).

What it does in the PLL
    The transconductor's current charges C2 in parallel with a series R + C1. C1 integrates (type II: no static
    phase error), R gives the stabilizing zero, C2 the ripple-filtering pole. The control voltage it outputs
    is averaged over the reference cycle, which is what sets the oscillator's average period this cycle.
    The input current flows during the first duty fraction of each reference cycle (duty = 1: always on, e.g.
    a held sampler driving a gm). Each cycle is split into `steps` exact sub-steps.
    Accuracy: exact at the sampling instants in integer-N only. In fractional-N a held gm current flows from
    divider edge to divider edge, N_k * T_vco; this block integrates it over T_ref instead and so leaves out the
    hold-time modulation (odd fractional-spur harmonics about 0.8 dB high in the loop of tests/fracspur.py).
    Because the oscillator runs at a constant period within a cycle, reference and sampler noise at the
    oscillator output reads low above about f_ref / 15. Use lf_vco where either matters. duty is rounded to a
    multiple of 1/steps.

Parameters
    r       series resistor (ohm).
    c1      series (integrating) capacitor (F).
    c2      shunt capacitor at the output node (F).
    duty    fraction of the reference cycle the input current flows (0..1).
    v0      starting voltage of both capacitors (V).
    steps   sub-steps per reference cycle.

Input
    i       charging current (A).
Output
    v       control voltage averaged over this reference cycle (V).

State kept between cycles
    v       voltage across C2, the output node (V).
    v1      voltage across C1 (V).
    E       exact one-sub-step update for a constant current, from the matrix exponential of the circuit's
            state equations (state: v, v1, and the constant current).

Per-cycle variables in step()
    p00, p01, p10, p11   how v and v1 carry over one sub-step.
    g0, g1               how much the current adds to v and v1 in one sub-step.
    on                   sub-steps with the current flowing (round(duty * steps)).
    u                    the current in this sub-step (i or 0).
    total                trapezoidal sum of v over the cycle, for the average.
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
    total = 0.5 * v                                   # trapezoidal average over the cycle
    for s in range(b.steps):
        u = i if s < on else 0.0                      # current flows in the first `on` sub-steps
        v, v1 = p00 * v + p01 * v1 + g0 * u, p10 * v + p11 * v1 + g1 * u
        total += v
    total -= 0.5 * v
    b.v, b.v1 = v, v1
    return total / b.steps
