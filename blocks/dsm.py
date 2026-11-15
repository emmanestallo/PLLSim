"""MASH 1-1-1 delta-sigma modulator for the divider (MASH_2.m), order 0 to 3.

N: division ratio the oscillator uses this cycle.
qacc: accumulated quantization error of the N values already applied, in oscillator periods. The divider edge is late by qacc * Tvco, so the DTC cancels it. Use it with the registered divider block, whose edge the PD reads one cycle later.
qnext: the same, including this cycle's N. Use it with lf_vco, whose divider edge is read in the same cycle.
frac is rounded to a bits-bit word: with 16 bits, frac = 1e-5 becomes 1/65536 = 1.526e-5, and the fractional spur sits at that times fref (2.29 kHz).
order 0 gives integer-N (frac is ignored).
"""

inputs = {}
outputs = {"N": "digital", "qacc": "digital", "qnext": "digital"}
params = {"n_int": 43, "frac": 11 / 65536, "order": 2, "bits": 16}
fullscale = {"N": 64}


def reset(b):
    b.M = 2 ** int(b.bits)
    b.F = round(b.frac * b.M)          # fractional word
    b.a1 = b.a2 = b.a3 = 0             # accumulators
    b.c2d = b.c3d = b.c3dd = 0         # delayed carries
    b.qacc = 0.0


def step(b):
    M, order = b.M, int(b.order)
    s = b.a1 + b.F
    c1, b.a1 = s // M, s % M
    s = b.a2 + b.a1
    c2, b.a2 = s // M, s % M
    s = b.a3 + b.a2
    c3, b.a3 = s // M, s % M
    if order == 0:
        y = 0
    elif order == 1:
        y = c1
    elif order == 2:
        y = c1 + c2 - b.c2d
    else:
        y = c1 + c2 - b.c2d + c3 - 2 * b.c3d + b.c3dd
    b.c2d, b.c3dd, b.c3d = c2, b.c3d, c3

    q = b.qacc
    b.qacc += y - (b.F / M if order else 0.0)
    return int(b.n_int) + y, q, b.qacc
