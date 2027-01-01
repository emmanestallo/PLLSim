"""Digital-to-time converter (DTCBlock.m): delays an edge by a digitally set amount.

What it does in the PLL
    Placed on the reference path, it delays each reference edge by the divider's quantization error, so the
    phase detector sees an edge pair with that error cancelled. The delay is set by a code (from the LMS or
    straight from the DSM), converted to a fraction x of the DTC's full-scale range, quantized to its
    resolution, and bent by its integral nonlinearity (INL):

        u     = (gain * code + offset) * 2^bits                        (code in LSBs, not yet quantized)
        x     = floor(u + d) / 2^bits                                  (0..1 of full scale; d = dither, 0 if off)
        delay = (x + a2 * x^2 + a3 * x^3) * fsr                        (s)

    Use gain = +0.5 on the reference path and -0.5 on the divider path for the pseudo-differential split of the
    thesis model. With a signed code of -1..+1 oscillator periods, gain = offset = T_vco / fsr keeps x in 0..1
    (delay 0 .. 2 T_vco); with range reduction the code spans about half that.

    Dither. Without it the floor() truncates: the error floor(u) - u is a deterministic function of the code, and
    a code that follows the delta-sigma accumulator makes it periodic, so it comes out as spurs, not noise. A
    dither d added before the floor (an on-chip pseudo-random sequence) turns it into white noise:
        dither = 1  rectangular, d uniform on [0, 1) LSB. Unbiased (the mean error is 0, not truncation's
                    -1/2 LSB, a constant delay), variance r (1 - r) LSB^2 for a code with residue r = frac(u),
                    1/6 LSB^2 = 2 x the 1/12 of truncation when r is spread evenly (a busy code).
        dither = 2  triangular, d = U + U' - 1/2 on [-1/2, 3/2) LSB. Unbiased, variance exactly 1/4 LSB^2 =
                    3 x 1/12 for every code, so the error power no longer depends on the code at all.
    The sequence comes from the block's own generator, seeded by the run's seed and the block id, so it is the
    same in every run of a diagram: it is part of the digital (deterministic) signal path like the DSM, and
    it stays in the report's "deterministic noise" run. With sat = 1, keep the code 1 LSB (rectangular) or 1.5 LSB
    (triangular) inside the range, or the clip biases the dithered codes at the ends.

Parameters
    fsr     full-scale delay range (s).
    bits    resolution: 2^bits delay steps over fsr (one LSB = fsr / 2^bits).
    gain    code-to-full-scale gain: x per unit of code (T_vco / fsr when the code is in oscillator periods).
    offset  added to gain * code (full scales), to keep x positive for a signed code.
    a2, a3  INL as a polynomial in x: the delay curve's second- and third-order bend (relative to fsr).
            The default a2 is the thesis's variable-slope DTC bow.
    sat     1: clip x to the physical range 0 .. 1 - 1/2^bits (a code past full scale gives the end delay);
            0 (default): let x run past it, as the thesis model does.
    jitter  white Gaussian time noise added to every output edge (rms, s): the DTC's own thermal noise,
            independent of every other block.
    dither  requantization dither before the floor: 0 none (truncation, default), 1 rectangular (1 LSB),
            2 triangular (2 LSB). See above.

Inputs
    t       incoming edge time (s).
    code    delay code (units set by gain; oscillator periods in the usual wiring).

Output
    t_d     delayed edge time (s).

State kept between cycles
    nz      one noise draw per cycle (s), or None when jitter = 0 (then the shared random generator is not
            touched, so adding a noiseless DTC does not change other blocks' noise).
    dz      one dither value per cycle (LSB), or None when dither = 0 (no draws at all).

Per-cycle variables in step()
    levels  number of delay steps, 2^bits.
    x       quantized position in the full-scale range (0..1 when in range).
    d       delayed edge time before the DTC's own noise (s).
"""
import math
import zlib

import numpy as np

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 190e-12, "bits": 10, "gain": 0.5, "a2": -8.65e-3, "a3": 0.0, "offset": 0.0,
          "sat": 0, "jitter": 0.0, "dither": 0}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions); the dither is not
                                # listed: it replaces the truncation error, and it is the same in every run


def reset(b):
    # draw only when the noise is on, so a DTC without jitter leaves the shared generator untouched
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.jitter).tolist() if b.jitter > 0 else None
    mode = int(b.dither)
    if mode not in (0, 1, 2):
        raise ValueError(f"dither = {b.dither}: use 0 (none), 1 (rectangular) or 2 (triangular)")
    b.dz = None
    if mode:
        # own generator (crc32, not hash(): str hashes differ between processes), independent of the other blocks'
        # draws, so the contribution runs, which switch those off, all see the same dither
        g = np.random.default_rng([int(getattr(b.sim, "seed", 1)), zlib.crc32(str(b.id).encode())])
        d = g.random(b.sim.n)
        if mode == 2:
            d = d + g.random(b.sim.n) - 0.5
        b.dz = d.tolist()


def step(b, t, code):
    levels = 2 ** b.bits
    if b.dz is None:
        x = math.floor((b.gain * code + b.offset) * levels) / levels      # quantized position, full scales
    else:
        x = math.floor((b.gain * code + b.offset) * levels + b.dz[b.sim.k]) / levels
    if b.sat:
        x = min(max(x, 0.0), 1.0 - 1.0 / levels)                       # the physical range
    d = t + (x + b.a2 * x * x + b.a3 * x * x * x) * b.fsr              # delay, with the INL bend
    return d if b.nz is None else d + b.nz[b.sim.k]
