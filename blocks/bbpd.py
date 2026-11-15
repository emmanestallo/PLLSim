"""Bang-bang phase detector (BBPDBlock.m): e = +1 when the divider edge is late.

terr = div - ref is the ideal time error (used for gear shifting in the DLF only).
sigma adds Gaussian input-referred jitter to the decision (0 = ideal).
"""

inputs = {"ref": "time", "div": "time"}
outputs = {"e": "digital", "terr": "time"}
params = {"sigma": 0.0}
noise = {"sigma": 0.0}          # value that turns this noise source off (Contributions)


def reset(b):
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * b.sigma).tolist()


def step(b, ref, div):
    terr = div - ref
    e = 1 if terr + b.noise[b.sim.k] >= 0 else -1
    return e, terr
