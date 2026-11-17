"""Digital-to-time converter (DTCBlock.m): delays an edge by a digitally set amount.

What it does in the PLL
    Placed on the reference path, it delays each reference edge by the divider's quantization error, so the
    phase detector sees an edge pair with that error cancelled. The delay is set by a code (from the LMS or
    straight from the DSM), converted to a fraction x of the DTC's full-scale range, quantized to its
    resolution, and bent by its integral nonlinearity (INL):

        x     = floor((gain * code + offset) * 2^bits) / 2^bits        (0..1 of full scale)
        delay = (x + a2 * x^2 + a3 * x^3) * fsr                        (s)

    Use gain = +0.5 on the reference path and -0.5 on the divider path for the pseudo-differential split of the
    thesis model. With a signed code of -1..+1 oscillator periods, gain = offset = T_vco / fsr keeps x in 0..1
    (delay 0 .. 2 T_vco); with range reduction the code spans about half that.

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

Inputs
    t       incoming edge time (s).
    code    delay code (units set by gain; oscillator periods in the usual wiring).

Output
    t_d     delayed edge time (s).

State kept between cycles
    nz      one noise draw per cycle (s), or None when jitter = 0 (then the shared random generator is not
            touched, so adding a noiseless DTC does not change other blocks' noise).

Per-cycle variables in step()
    levels  number of delay steps, 2^bits.
    x       quantized position in the full-scale range (0..1 when in range).
    d       delayed edge time before the DTC's own noise (s).
"""
import math

inputs = {"t": "time", "code": "digital"}
outputs = {"t_d": "time"}
params = {"fsr": 190e-12, "bits": 10, "gain": 0.5, "a2": -8.65e-3, "a3": 0.0, "offset": 0.0,
          "sat": 0, "jitter": 0.0}
noise = {"jitter": 0.0}         # value that turns this noise source off (Contributions)


def reset(b):
    # draw only when the noise is on, so a DTC without jitter leaves the shared generator untouched
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.jitter).tolist() if b.jitter > 0 else None


def step(b, t, code):
    levels = 2 ** b.bits
    x = math.floor((b.gain * code + b.offset) * levels) / levels      # quantized position, full scales
    if b.sat:
        x = min(max(x, 0.0), 1.0 - 1.0 / levels)                       # the physical range
    d = t + (x + b.a2 * x * x + b.a3 * x * x * x) * b.fsr              # delay, with the INL bend
    return d if b.nz is None else d + b.nz[b.sim.k]
