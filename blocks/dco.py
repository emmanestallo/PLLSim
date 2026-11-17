"""Digitally controlled oscillator (digital PLLs).

What it does in the PLL
    The digital loop filter's code sets the frequency: f = f0 + kdco * code. The block sends the divider a
    clock wire with this cycle's period, the oscillator's period jitter (white FM, addVCONoise.m) and its duty
    cycle.

Parameters
    f0      frequency at code 0 (Hz).
    kdco    tuning step (Hz per LSB of the code).
    jitter  rms period jitter per oscillator cycle (s): white frequency noise, phase noise
            L(f) = f0^3 jitter^2 / f^2.
    duty    fraction of each period the output is high (0.5 = ideal). Only matters when the divider stops on
            falling edges (DTC range reduction): a duty d puts the falling edge d * T after the rising edge.

Input
    code    frequency control word from the loop filter (LSBs).
Output
    clk     clock wire (T, jitter, duty): the period this cycle T = 1 / f, the period jitter and the duty.
"""

inputs = {"code": "digital"}
outputs = {"clk": "clock"}
params = {"f0": 6.5e9, "kdco": 1e9 / 2 ** 20, "jitter": 2e-15, "duty": 0.5}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)


def step(b, code):
    f = b.f0 + b.kdco * code              # oscillation frequency this cycle (Hz)
    return 1 / f, b.jitter, b.duty
