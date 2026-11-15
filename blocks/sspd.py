"""Sub-sampling phase detector: the reference edge samples the VCO waveform directly (no divider).

v = vcm + amp * sin(2 pi phi) + kT/C noise, where phi is the VCO phase at the reference edge (cycles, from lf_vco.phi).
With positive gm and kvco the loop locks on the falling zero crossing (phi = 0.5). The gain there is amp volts per radian of VCO phase, with no division by N. Set cs = 0 for a noiseless sampler.
"""
import math

inputs = {"phi": "digital"}
outputs = {"v": "voltage"}
params = {"amp": 0.3, "vcm": 0.5, "cs": 1e-12, "temp": 300.0}
noise = {"cs": 0.0}             # value that turns this noise source off (Contributions)


def reset(b):
    sigma = math.sqrt(1.380649e-23 * b.temp / b.cs) if b.cs > 0 else 0.0
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * sigma).tolist()


def step(b, phi):
    return b.vcm + b.amp * math.sin(2 * math.pi * phi) + b.noise[b.sim.k]
