"""Delta-sigma modulator (DSM) for the fractional-N divider: MASH 1-1-1, order 0 to 3 (MASH_2.m), with optional
half-period counting for DTC range reduction.

What it does in the PLL
    A divider can only count whole numbers of oscillator periods. To synthesize f_out = N_bar * f_ref with a
    fractional ratio N_bar = n_int + frac, the DSM picks an integer division ratio N every reference cycle so
    that N averages to N_bar. The cost is a quantization error: the divider edge arrives early or late by the
    running sum of (N - N_bar), in oscillator periods. The DSM outputs that running sum too, so a DTC can
    delay the reference by the same amount and cancel it at the phase detector.

    Range reduction (half = 1): the divider may also stop on the oscillator's falling edge, so it counts in
    half periods. The MASH then works on 2 * N_bar, and its accumulated error, still given in oscillator
    periods, spans half the range (about +-0.5 period for MASH 1-1 instead of +-1). The DTC needs half the
    delay range, which halves its noise and its INL. The falling edges bring a duty-cycle error with them;
    see divider.py (h output) and lms.py (gdc).

Parameters
    n_int   integer part of the division ratio N_bar.
    frac    fractional part of N_bar (0..1). It is rounded to a bits-bit word: with 16 bits, frac = 1e-5 becomes
            1/65536 = 1.526e-5, and the fractional spur sits at that times f_ref (2.29 kHz). In half mode the
            word is taken from 2 * frac, so the resolution is 2^-(bits+1).
    order   MASH order: 0 = integer-N (frac ignored), 1, 2 (MASH 1-1) or 3 (MASH 1-1-1).
    bits    accumulator width (sets the frac resolution above).
    phase   preload of the first accumulator, 0..1 of a full word (round(phase * 2^bits)). It shifts the
            quantization-error sequence in time without a DC shift: phase = 1/3 moves the fractional spur by
            120 degrees (multi-DTC spur cancellation). Default 0.
    half    0: ordinary divider, N counts whole oscillator periods (default).
            1: DTC range reduction, the count may end on a falling edge (N is then an end phase, see below).

Outputs
    N       ordinary mode: the division ratio for this cycle (an integer).
            half mode: the end phase of this cycle's count, in oscillator periods, measured from the rising
            edge at or before the previous divider edge. An integer means the count ends on a rising edge,
            a half-integer on a falling edge. Wire it to divider.N or lf_vco.N.
    qacc    accumulated quantization error of the N values already applied, in oscillator periods: the divider
            edge the PD reads this cycle is late by qacc * T_vco. Use it with the registered divider block,
            whose edge the PD reads one cycle after it is made.
    qnext   the same including this cycle's N. Use it with lf_vco, whose divider edge is read in the same cycle.

State kept between cycles
    M              accumulator modulus, 2^bits.
    F              fractional input word: round(frac * M), or in half mode the fractional part of 2 * frac, * M.
    a1, a2, a3     contents of the three MASH accumulators (stage 1, 2, 3).
    c2d, c3d, c3dd carries of earlier cycles, for the MASH noise-cancelling differentiators (c2[k-1], c3[k-1],
                   c3[k-2]).
    qacc           the running quantization error (see outputs). With a phase preload it starts at
                   -preload / M (times 1/2 in half mode), so it stays in the same range as without one.
    I2             half mode: the whole half-period count, 2 * n_int + floor(2 * frac).
    phi            half mode: where the next count starts within the oscillator period, 0 (rising edge) or
                   0.5 (falling edge).

Per-cycle variables in step()
    c1, c2, c3     carry (overflow) of each accumulator this cycle: 0 or 1.
    y              MASH output: the integer correction added to the whole count this cycle (from -1 to +2 for
                   MASH 1-1).
"""
import math

inputs = {}
outputs = {"N": "digital", "qacc": "digital", "qnext": "digital"}
params = {"n_int": 43, "frac": 11 / 65536, "order": 2, "bits": 16, "phase": 0.0, "half": 0}
fullscale = {"N": 64}


def reset(b):
    b.M = 2 ** int(b.bits)                    # accumulator modulus
    b.a1 = b.a2 = b.a3 = 0                    # accumulators
    b.a1 = round(b.phase * b.M) % b.M         # phase-control preload (0 by default)
    b.c2d = b.c3d = b.c3dd = 0                # delayed carries
    if not b.half:
        b.F = round(b.frac * b.M)             # fractional word
        b.qacc = -b.a1 / b.M if b.a1 else 0.0  # qacc = c2 - a1/M from the start (0 without a preload)
        return
    # half-period counting: the MASH runs on 2 * N_bar = I2 + F / M (half periods)
    if int(b.order) == 0:
        b.I2, b.F = 2 * int(b.n_int), 0       # integer-N: frac ignored
    else:
        two_frac = 2 * b.frac
        b.I2 = 2 * int(b.n_int) + math.floor(two_frac)
        b.F = round((two_frac - math.floor(two_frac)) * b.M)
    b.phi = 0.0                               # the first count starts on a rising edge
    b.qacc = -0.5 * b.a1 / b.M if b.a1 else 0.0


def step(b):
    M, order = b.M, int(b.order)

    # three cascaded first-order accumulators; each overflow (carry) is a +1 for the divider
    s = b.a1 + b.F
    c1, b.a1 = s // M, s % M
    s = b.a2 + b.a1
    c2, b.a2 = s // M, s % M
    s = b.a3 + b.a2
    c3, b.a3 = s // M, s % M

    # MASH recombination: later stages' carries are differentiated so their error is noise-shaped
    if order == 0:
        y = 0
    elif order == 1:
        y = c1
    elif order == 2:
        y = c1 + c2 - b.c2d
    else:
        y = c1 + c2 - b.c2d + c3 - 2 * b.c3d + b.c3dd
    b.c2d, b.c3dd, b.c3d = c2, b.c3d, c3

    if not b.half:
        # ordinary divider: N = n_int + y whole periods; the error grows by y - frac each cycle
        q = b.qacc                                      # error of the counts already applied
        b.qacc += y - (b.F / M if order else 0.0)       # ... including this cycle's
        return int(b.n_int) + y, q, b.qacc

    # half-period divider (range reduction): count I2 + y half periods from where the last count ended
    m = b.I2 + y                         # half periods this cycle
    end = b.phi + 0.5 * m                # end phase from the start period's rising edge (x.5 = falling edge)
    b.phi = end - math.floor(end)        # 0.0 or 0.5: where the next count starts
    q = b.qacc
    b.qacc += 0.5 * (y - (b.F / M if order else 0.0))  # the error in half periods, in oscillator periods
    return end, q, b.qacc
