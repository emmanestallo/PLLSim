"""Bang-bang phase detector (BBPDBlock.m): a single-bit time-to-digital converter.

What it does in the PLL
    It tells the loop only whether the divider edge came after the reference edge (+1, "late") or before it
    (-1, "early"). Its effective gain therefore depends on how much jitter it sees: for a Gaussian time error
    of rms sigma at its input, the average output is about sqrt(2/pi) * error / sigma.

Parameters
    sigma   rms input-referred jitter of the detector itself (s), e.g. the flip-flop's thermal noise and
            metastability window; 0 = an ideal decision.

Inputs
    ref     reference edge time after the DTC (s).
    div     divider edge time (s).

Outputs
    e       decision: +1 when the divider edge is late (div >= ref), -1 when early.
    terr    the ideal time error div - ref (s). It is not something the chip has; the DLF uses it only for the
            thesis's gear shifting (bigger loop gains while far from lock).

State kept between cycles
    noise   one Gaussian draw per cycle, already scaled by sigma (s).
"""

inputs = {"ref": "time", "div": "time"}
outputs = {"e": "digital", "terr": "time"}
params = {"sigma": 0.0}
noise = {"sigma": 0.0}          # value that turns this noise source off (Contributions)


def reset(b):
    b.noise = (b.sim.rng.standard_normal(b.sim.n) * b.sigma).tolist()


def step(b, ref, div):
    terr = div - ref                                   # time error: positive = divider edge late
    e = 1 if terr + b.noise[b.sim.k] >= 0 else -1      # the flip-flop's decision, with its own noise
    return e, terr
