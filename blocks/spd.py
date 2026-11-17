"""Sampling phase detector (reference sampling): the divider edge samples a sinusoidal reference.

What it does in the PLL
    The reference is a sine of amplitude amp around vcm; the divider edge takes a sample of it, which is held
    for the cycle. Near lock the sample moves linearly with the time error, so this is a linear phase detector
    with gain 2 pi f_ref * amp volts per second of time error. The sampling capacitor adds kT/C noise.

        v = vcm + amp * sin(2 pi f_ref (div - ref)) + kT/C noise

Parameters
    amp     reference sine amplitude (V).
    vcm     its common-mode level, the lock-point voltage (V).
    cs      sampling capacitor (F): kT/C noise of rms sqrt(k T / cs); cs = 0 for a noiseless sampler.
    temp    temperature for the kT/C noise (K).

Inputs
    ref     reference edge time, after the DTC if there is one (s): the sine's zero crossing.
    div     divider edge time, the sampling instant (s).

Output
    v       sampled voltage, held until the next sample (V).

State kept between cycles
    noise   one kT/C noise sample per cycle (V).

Per-cycle variable in step()
    w       2 pi f_ref (rad/s): converts the time error into the sine's phase.
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage"}
params = {"amp": 0.5, "vcm": 0.5, "cs": 1e-12, "temp": 300.0}
noise = {"cs": 0.0}             # value that turns this noise source off (Contributions)


def reset(b):
    sigma = math.sqrt(1.380649e-23 * b.temp / b.cs) if b.cs > 0 else 0.0     # kT/C noise (V rms)
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * sigma).tolist()


def step(b, ref, div):
    w = 2 * math.pi * b.sim.fref
    return b.vcm + b.amp * math.sin(w * (div - ref)) + b.noise[b.sim.k]
