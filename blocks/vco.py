"""Voltage-controlled oscillator (analog PLLs with a separate loop filter and divider).

What it does in the PLL
    The loop filter's control voltage v sets the frequency: f = f0 + kvco * (v - v0). The block sends the
    divider a clock wire with this cycle's period, the oscillator's period jitter and its duty cycle.

Parameters
    f0      free-running frequency at v = v0 (Hz).
    kvco    tuning gain (Hz/V).
    v0      control voltage at which f = f0 (V).
    jitter  rms period jitter per oscillator cycle (s): white frequency noise, phase noise
            L(f) = f0^3 jitter^2 / f^2.
    duty    fraction of each period the output is high (0.5 = ideal). Only matters when the divider stops on
            falling edges (DTC range reduction): a duty d puts the falling edge d * T after the rising edge.

Input
    v       control voltage (V).
Output
    clk     clock wire (T, jitter, duty): the period this cycle T = 1 / f, the period jitter and the duty.
"""

inputs = {"v": "voltage"}
outputs = {"clk": "clock"}
params = {"f0": 6.44e9, "kvco": 100e6, "v0": 0.5, "jitter": 2e-15, "duty": 0.5}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)
defaults = {"v": 0.5}


def step(b, v):
    f = b.f0 + b.kvco * (v - b.v0)        # oscillation frequency this cycle (Hz)
    return 1 / f, b.jitter, b.duty
