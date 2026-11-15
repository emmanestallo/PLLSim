"""Frequency divider: counts N oscillator periods and outputs the edge time of the N-th one.

Each period adds the oscillator's period jitter, so N periods add sqrt(N) times as much. The phase detector reads this edge on the next reference cycle. Oscillator edges of the last pn_cycles reference cycles are kept in b.edges for the phase-noise plot.
"""
import math
import numpy as np

inputs = {"clk": "clock", "N": "digital"}
outputs = {"div": "time"}
params = {}
defaults = {"N": 43}
registered = ["div"]     # the PD reads this edge on the next cycle


def reset(b):
    b.t = 0.0            # time of the last oscillator edge
    b.edges = []
    b.noise = b.sim.rng.standard_normal(b.sim.n).tolist()


def step(b, clk, N):
    T, jitter = clk
    N, k = int(N), b.sim.k
    if k < b.sim.n - b.sim.pn_cycles:      # only the N-th edge is needed
        b.t += N * T + jitter * math.sqrt(N) * b.noise[k]
    else:                                   # keep every edge for the phase-noise plot
        e = b.t + np.cumsum(T + jitter * b.sim.rng.standard_normal(N))
        b.edges.append(e)
        b.t = float(e[-1])
    return b.t
