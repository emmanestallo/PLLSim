"""DTC with a tabulated INL (test fixture): the same transfer as blocks/dtc.py, but the nonlinearity is a
measured curve instead of a polynomial.

x = floor((gain * code + offset) * 2^bits) / 2^bits, clipped to 0..1 if sat; delay = x * fsr + INL(x * fsr).
The INL comes from `table` (a JSON file) under `key`: {"t_ps": [...], "inl_fs": [...]}, interpolated
linearly in delay and held at the end values outside the table. `scale` multiplies it (0 = ideal DTC).
`sine_pp` > 0 replaces the table by a sine of that peak-to-peak value (s), one period over the full scale.
jitter adds white Gaussian time noise (rms, s) to each edge, as in blocks/dtc.py.
"""
import json
import math
from pathlib import Path

import numpy as np

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 232e-12, "bits": 16, "gain": 0.5, "offset": 0.0, "sat": 0, "jitter": 0.0,
          "table": "", "key": "", "scale": 1.0, "sine_pp": 0.0}
noise = {"jitter": 0.0}


def reset(b):
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.jitter).tolist() if b.jitter > 0 else None
    b.tab = None
    if b.table and not b.sine_pp:
        d = json.loads(Path(b.table).read_text())[b.key]
        b.tab = (np.asarray(d["t_ps"], float) * 1e-12, np.asarray(d["inl_fs"], float) * 1e-15 * b.scale)


def inl(b, tau):
    if b.sine_pp:
        return 0.5 * b.sine_pp * math.sin(2 * math.pi * tau / b.fsr)
    if b.tab is None:
        return 0.0
    return float(np.interp(tau, b.tab[0], b.tab[1]))


def step(b, t, code):
    L = 2 ** b.bits
    x = math.floor((b.gain * code + b.offset) * L) / L
    if b.sat:
        x = min(max(x, 0.0), 1.0 - 1.0 / L)
    tau = x * b.fsr
    d = t + tau + inl(b, tau)
    return d if b.nz is None else d + b.nz[b.sim.k]
