"""Polarity swap: multiplies the cancelled sampler voltage by the mode bit S about a reference level.

What it does in the PLL
    With the sign-folded sampler (`fold_spd`) the residue after the DAC carries the loop's time error as S eps:
    the ramp is started by whichever edge comes first. This block swaps the differential pair (or inverts about
    vref) when S = -1, so the gm stage sees eps with the same sign in both modes:

        v_out = vref + S (v_in - vref) + S vos_post

    vos_post is an offset added by the swap itself (switch charge injection after the comparator): it is not
    seen by the comparator in `vdac`, so the offset loop of `fold_lms` cannot remove it, and it reaches the loop
    as a pattern tied to S. Default 0. A comparator after the swap (`cmp` wired from this block's v, with
    fold_lms epost = 1) sees it, and the offset loop then removes it (blocks/cmp.py, blocks/fold_lms.py).

Parameters
    vref       the level the swap inverts about (V): the lock level, equal to gm.vref and vdac.vth.
    vos_post   offset added after the swap (V), with the sign of S.

Inputs
    v          cancelled voltage (V), from vdac.v.
    s          mode bit S, +1 or -1 (fold_lms.s); unconnected or 0 means +1.

Output
    v          swapped voltage (V), to gm.v.
"""

inputs = {"v": "voltage", "s": "digital"}
outputs = {"v": "voltage"}
params = {"vref": 0.5, "vos_post": 0.0}
defaults = {"s": 1}


def step(b, v, s):
    S = -1.0 if s < 0 else 1.0
    return b.vref + S * (v - b.vref) + S * b.vos_post
