"""Ramp sampling PD with a two-stage sampler (Wu et al., JSSC 2019, Figs. 1 and 12, eqs. 1 and 5).

The DTC edge (ref) starts a ramp of slope kslope (V/s); the divider edge (div) samples it on cs1:
v1 = vcm + kslope * (div - ref), clipped to 0..vmax. Then cs1 shares its charge with cs2:
v2[k] = lam * v1[k] + (1 - lam) * v2[k-1], lam = cs1 / (cs1 + cs2), a first-order IIR (eq. 5;
the half-cycle delay z^-0.5 is left out, about 1 degree at a 600 kHz bandwidth).
Gain near lock: K_SPD = kslope / (2 pi fref) V per rad of reference phase (eq. 1).
kT/C noise: kT/cs1 on the sample, and lam kT/cs2 left on cs2 after sharing. The sharing switch connects
two otherwise floating capacitors, so their total charge is conserved and its thermal noise drives only
their difference (variance kT/C_series); cs2 keeps lam of it, lam kT/cs2. Referred to the sample (divide
by lam) that is kT (1/cs1 + 1/cs2). kT/(cs1 + cs2), used until 18 Nov 2026, equals it only for cs1 = cs2.
ktc = 0 turns it off.
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage"}
params = {"kslope": 5e9, "vcm": 0.5, "vmax": 1.0, "cs1": 200e-15, "cs2": 200e-15, "temp": 300.0, "ktc": 1.0}
noise = {"ktc": 0.0}


def reset(b):
    kT = 1.380649e-23 * b.temp
    rng, n = b.sim.rng, b.sim.n
    on = 1.0 if b.ktc else 0.0
    b.lam = b.cs1 / (b.cs1 + b.cs2)
    b.n1 = (rng.standard_normal(n) * math.sqrt(kT / b.cs1) * on).tolist()
    b.n2 = (rng.standard_normal(n) * math.sqrt(b.lam * kT / b.cs2) * on).tolist()
    b.v2 = b.vcm


def step(b, ref, div):
    k = b.sim.k
    v1 = min(max(b.vcm + b.kslope * (div - ref), 0.0), b.vmax) + b.n1[k]
    b.v2 = b.lam * v1 + (1 - b.lam) * b.v2 + b.n2[k]
    return b.v2
