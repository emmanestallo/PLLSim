"""Sub-sampling phase detector: the reference edge samples the VCO waveform directly (no divider).

What it does in the PLL
    The VCO output, a sine of amplitude amp around vcm, is sampled at each reference edge. Its phase there,
    phi (from lf_vco), gives v = vcm + amp * sin(2 pi phi) + kT/C noise. With positive gm and kvco the loop
    locks on the falling zero crossing (phi = 0.5). The gain there is amp volts per radian of VCO phase, with
    no division by N, which is why sub-sampling PLLs have a low in-band noise floor.

Parameters
    amp     VCO sine amplitude at the sampler (V).
    vcm     its common-mode level (V).
    cs      sampling capacitor (F): kT/C noise of rms sqrt(k T / cs); cs = 0 for a noiseless sampler.
    temp    temperature for the kT/C noise (K).

Input
    phi     VCO phase at the reference edge (cycles, 0..1; lf_vco.phi in sub-sampling mode).

Output
    v       sampled voltage (V).

State kept between cycles
    noise   one kT/C noise sample per cycle (V).
"""
import math

inputs = {"phi": "digital"}
outputs = {"v": "voltage"}
params = {"amp": 0.3, "vcm": 0.5, "cs": 1e-12, "temp": 300.0}
noise = {"cs": 0.0}             # value that turns this noise source off (Contributions)


def reset(b):
    sigma = math.sqrt(1.380649e-23 * b.temp / b.cs) if b.cs > 0 else 0.0     # kT/C noise (V rms)
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * sigma).tolist()


def step(b, phi):
    return b.vcm + b.amp * math.sin(2 * math.pi * phi) + b.noise[b.sim.k]
