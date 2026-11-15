"""VCO: f = f0 + kvco * (v - v0) (kvco in Hz/V).

The clock output carries the period this cycle and the rms period jitter per VCO cycle. Connect it to a divider.
"""

inputs = {"v": "voltage"}
outputs = {"clk": "clock"}
params = {"f0": 6.44e9, "kvco": 100e6, "v0": 0.5, "jitter": 2e-15}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)
defaults = {"v": 0.5}


def step(b, v):
    return 1 / (b.f0 + b.kvco * (v - b.v0)), b.jitter
