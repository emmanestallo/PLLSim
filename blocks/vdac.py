"""Voltage-domain quantization-error canceller: subtracts a code-set DAC voltage from the sampled PD voltage.

What it does in the PLL
    The voltage analogue of `dtc`. In a fractional-N sampling PLL without a DTC the divider edge reaches the
    slope PD early or late by the delta-sigma quantization error q * T_vco, so the sample moves by about
    K * q * T_vco (K = the ramp's slope in V/s). This block sits between the sampler and the gm stage and takes a
    DAC voltage set by the same code off the sample, so the gm stage sees the sample with the error removed. It
    stands for a capacitor DAC on the sampling capacitor or a DAC on the other input of the gm stage. The code
    path is the DTC's: the code (from lms.d or dsm.qacc) is converted to a fraction x of the DAC's full scale,
    quantized to its resolution and bent by its integral nonlinearity (INL):

        u     = (gain * code + offset) * 2^bits                  (code in LSBs, not yet quantized)
        x     = floor(u + d) / 2^bits                            (0..1 of full scale; d = dither, 0 if off)
        y(x)  = x + a2 * x^2 + a3 * x^3                          (the DAC curve, full scales)
        v_out = v_in - pol * fsr * (y(x) - y(center))  + noise   (V)

    The DAC voltage at x = center is taken as zero, so the lock point of the sampler does not move: the loop
    still locks where the sample equals gm.vref when the code sits at center. With a code in oscillator periods
    (lms.d with g1 near 1, or dsm.qacc), gain = K * T_vco / fsr matches the DAC to the ramp, and offset = center
    = 0.5 keeps x inside 0..1 when the code spans +-0.5 / gain. pol = +1 for a rising ramp (a late divider edge
    reads a higher voltage), -1 for a falling one.

    Complementary pair (comp = 1): two DACs, the P side at x and the N side at the complementary code 1 - x, read
    differentially, so the curve becomes

        y_c(x) = (y(x) - y(1 - x) + y(1)) / 2

    which equals y at the end points and is odd about x = 1/2 plus a line: the even-symmetric part of the bow
    (a2 x^2 about x = 1/2) cancels and only changes the gain (y_c = (1 + a2) x for a3 = 0); the odd part (a3)
    stays. Use it with a unipolar code (fold_lms.d): gain = K_d T_vco / fsr, offset = center = the x of |u| = 0.

    Dither, quantization and saturation are those of `dtc` (same code path, same semantics): without dither the
    floor() truncation is a deterministic function of the code and comes out as spurs; dither = 1 (rectangular)
    or 2 (triangular) turns it into white noise. The dither comes from the block's own generator, seeded by the
    run's seed and the block id, so it is the same in every run of a diagram (also in the report's no-noise
    run). With sat = 1, x is clipped to 0 .. 1 - 2^-bits.

Comparator
    e is the sign of the cancelled voltage against vth: +1 when (v_out - vth) * pol >= 0 (the divider edge is
    late after the cancellation), else -1. This is the phase-error sign the LMS needs: slope_spd.e is taken before
    the cancellation and still carries the quantization error. It is ideal (no offset, no noise); for a comparator
    with offset, noise and a threshold servo, or one after the polarity swap, use `cmp` (blocks/cmp.py).

Noise
    vn is a white voltage noise per sample (rms) added at the output: the DAC's thermal noise (its kT/C) plus the
    input-referred noise of the stage after it. Referred to time it is vn / K per sample. vn = 0 makes no draws, so
    a noiseless instance leaves every other block's random numbers unchanged.

Parameters
    fsr     DAC full-scale voltage (V).
    bits    resolution: 2^bits steps over fsr (one LSB = fsr / 2^bits).
    gain    code-to-full-scale gain: x per unit of code (K * T_vco / fsr when the code is in oscillator periods).
    offset  added to gain * code (full scales), to keep x inside 0..1 for a signed code.
    center  the x whose DAC voltage is taken as zero (full scales).
    a2, a3  INL as a polynomial in x: the DAC curve's second- and third-order bend (relative to fsr).
    sat     1: clip x to 0 .. 1 - 2^-bits; 0 (default): let x run past it.
    vn      white voltage noise per sample at the output (V rms).
    dither  requantization dither before the floor: 0 none (truncation, default), 1 rectangular (1 LSB),
            2 triangular (2 LSB), as in `dtc`.
    vth     comparator threshold for e (V): set it to gm.vref.
    pol     +1 rising ramp, -1 falling ramp: the sign of the subtraction and of the comparator.
    comp    0 (default): one DAC, curve y(x). 1: complementary pair, curve y_c(x) above.

Inputs
    v       sampled PD voltage (V), from slope_spd.v.
    code    cancellation code (units set by gain; oscillator periods in the usual wiring).

Outputs
    v       cancelled voltage (V), to gm.v.
    e       comparator sign of the cancelled voltage, +1 late / -1 early, to lms.e.

State kept between cycles
    yc      the DAC curve at center, y(center) (full scales).
    nz      one noise draw per cycle (V), or None when vn = 0 (no draws).
    dz      one dither value per cycle (LSB), or None when dither = 0 (no draws).

Not modelled
    DAC settling and glitches (the voltage is taken as settled at the sample), code-dependent loading of the
    reference or of the sampling capacitor (a capacitor DAC changes the sampler's total capacitance and so its
    kT/C and the charge-sharing ratio with the code), DAC flicker noise, comparator noise and offset (see `cmp`).
"""
import math
import zlib

import numpy as np

inputs = {"v": "voltage", "code": "digital"}
outputs = {"v": "voltage", "e": "digital"}
params = {"fsr": 0.5, "bits": 10, "gain": 0.5, "offset": 0.5, "center": 0.5, "a2": 0.0, "a3": 0.0,
          "sat": 0, "vn": 0.0, "dither": 0, "vth": 0.5, "pol": 1.0, "comp": 0}
noise = {"vn": 0.0}             # value that turns this noise source off (Contributions); the dither is not listed:
                                # it replaces the truncation error, and it is the same in every run


def reset(b):
    if b.fsr <= 0:
        raise ValueError("vdac: need fsr > 0")
    if b.pol not in (1, -1, 1.0, -1.0):
        raise ValueError(f"vdac: pol = {b.pol}: use +1 (rising ramp) or -1 (falling ramp)")
    if int(b.comp) not in (0, 1):
        raise ValueError(f"vdac: comp = {b.comp}: use 0 (one DAC) or 1 (complementary pair)")
    c = b.center
    b.yc = c + b.a2 * c * c + b.a3 * c * c * c                         # DAC curve at center: the zero
    if b.comp:
        b.yc = _ycomp(b, c)
    # draw only when the noise is on, so a vdac without noise leaves the shared generator untouched
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.vn).tolist() if b.vn > 0 else None
    mode = int(b.dither)
    if mode not in (0, 1, 2):
        raise ValueError(f"dither = {b.dither}: use 0 (none), 1 (rectangular) or 2 (triangular)")
    b.dz = None
    if mode:
        # own generator (crc32, not hash(): str hashes differ between processes), as in dtc
        g = np.random.default_rng([int(getattr(b.sim, "seed", 1)), zlib.crc32(str(b.id).encode())])
        d = g.random(b.sim.n)
        if mode == 2:
            d = d + g.random(b.sim.n) - 0.5
        b.dz = d.tolist()


def _y(b, x):
    return x + b.a2 * x * x + b.a3 * x * x * x


def _ycomp(b, x):
    """Complementary pair: P side at x, N side at 1 - x, read differentially (comp = 1)."""
    return 0.5 * (_y(b, x) - _y(b, 1.0 - x) + _y(b, 1.0))


def step(b, v, code):
    levels = 2 ** b.bits
    if b.dz is None:
        x = math.floor((b.gain * code + b.offset) * levels) / levels      # quantized position, full scales
    else:
        x = math.floor((b.gain * code + b.offset) * levels + b.dz[b.sim.k]) / levels
    if b.sat:
        x = min(max(x, 0.0), 1.0 - 1.0 / levels)                       # the physical range
    if b.comp:
        y = _ycomp(b, x)                                               # complementary pair: even bow cancels
    else:
        y = x + b.a2 * x * x + b.a3 * x * x * x                        # DAC curve, with the INL bend
    out = v - b.pol * b.fsr * (y - b.yc)
    if b.nz is not None:
        out += b.nz[b.sim.k]
    e = 1 if (out - b.vth) * b.pol >= 0 else -1
    return out, e
