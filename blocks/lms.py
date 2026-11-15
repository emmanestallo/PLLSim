"""Sign-error LMS for the DTC gain (LMSLoop.m).

g1 += mu1 * e[k-1] * q[k-1] (linear gain); g3 += mu3 * e[k-1] * (q|q| - 0.6 q)[k-1] (optional nonlinear term).
d = g1 * q + g3 * (q|q| - 0.6 q) is the DTC code, in DTC full scales.
Adaptation starts after `start` cycles. The e input reads the previous cycle.
"""

inputs = {"e": "digital", "qacc": "digital"}
outputs = {"d": "digital", "g1": "digital", "g3": "digital"}
params = {"mu1": 2 ** -12, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 20000}
delayed = ["e"]      # the PD decision of the previous cycle


def reset(b):
    b.g1, b.g3 = b.g1_0, b.g3_0
    b.q_prev = b.b_prev = 0.0


def step(b, e, q):
    if b.sim.k > b.start:
        b.g1 += b.mu1 * e * b.q_prev
        b.g3 += b.mu3 * e * b.b_prev
    basis = q * abs(q) - 0.6 * q
    b.q_prev, b.b_prev = q, basis
    return b.g1 * q + b.g3 * basis, b.g1, b.g3
