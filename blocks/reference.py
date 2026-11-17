"""Reference clock (addRefNoise.m): edge k at k * T_ref plus white phase noise.

What it does in the PLL
    The crystal (or reference buffer) edges every loop compares against. Its phase-noise floor sets the PLL's
    in-band noise floor, multiplied by N^2 at the output.

Parameter
    pn_dbc  single-sided phase-noise floor of the reference in dBc/Hz; -300 or lower turns it off.

Output
    t       reference edge time (s).

State kept between cycles
    jit     one timing error per edge (s): white, with rms phi_rms / (2 pi f_ref), where
            phi_rms = sqrt(10^(pn_dbc/10) * f_ref) is the rms phase noise of the floor integrated over the
            reference's Nyquist band (rad).
"""
import math

inputs = {}
outputs = {"t": "time"}
params = {"pn_dbc": -155.0}
noise = {"pn_dbc": -400}       # value that turns this noise source off (Contributions)


def reset(b):
    n, fref = b.sim.n, b.sim.fref
    if b.pn_dbc > -300:
        phi_rms = math.sqrt(10 ** (b.pn_dbc / 10) * fref)             # rms phase per edge (rad)
        b.jit = (b.sim.rng.standard_normal(n) * phi_rms / (2 * math.pi * fref)).tolist()
    else:
        b.jit = [0.0] * n


def step(b):
    k = b.sim.k
    return k * b.sim.tref + b.jit[k]          # ideal edge plus its timing error
