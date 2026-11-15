"""DCO: f = f0 + kdco * code (kdco in Hz per LSB).

The clock output carries the period this cycle and the rms period jitter per DCO cycle (white FM, addVCONoise.m). Connect it to a divider.
"""

inputs = {"code": "digital"}
outputs = {"clk": "clock"}
params = {"f0": 6.5e9, "kdco": 1e9 / 2 ** 20, "jitter": 2e-15}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)


def step(b, code):
    return 1 / (b.f0 + b.kdco * code), b.jitter
