"""Comparator with an input offset, optional input noise and a threshold servo: the sign of a voltage for an LMS.

What it does in the PLL
    The sign-error LMS calibrations (`lms`, `fold_lms`) need the sign of the residue that reaches the gm stage.
    `vdac` and `slope_spd` carry an ideal comparator of their own; this block is a comparator as a separate block,
    with the imperfections that decide where it may sit: an input-referred offset vos, input noise vn, and a
    threshold servo that tracks the median of its input, as in Wu et al., JSSC 2019, Sec. III. Each cycle

        c   = +1 if v + noise - vth - vos - th >= 0 else -1
        e   = pol * c
        th <- th + muth * c                     (acts from the next cycle; th is the value used this cycle)

    The servo settles where E[c] = 0, so vth + vos + th sits at the median of v: with the comparator at the gm
    input (wired from pswap.v, vdac.v or slope_spd.v, in parallel with the gm stage) the type-II loop holds the
    mean of v at the gm stage's zero, so the comparator's own offset and the gm offset drop out of e. For a
    residue of rms sigma (Gaussian) about the median, the comparator's gain is K_e = sqrt(2/pi) / sigma and the
    servo's time constant is

        tau_th = 1 / (muth K_e) = sigma / (muth sqrt(2/pi))     reference cycles

    and the threshold dither it leaves, of rms about sqrt(muth / (2 K_e)), changes decisions only: it does not
    enter the loop. muth = 0 is a fixed threshold vth + vos + th_0.

    In the sign-folded sampler the decision after the swap is e_p; fold_lms with epost = 1 folds it with S and
    uses S e_p in its updates (derivation and wiring in blocks/fold_lms.py). In an unfolded loop (slope_spd or
    vdac without a swap) wire cmp.e straight to lms.e.

Parameters
    vth     nominal threshold (V): the gm stage's reference (gm.vref, pswap.vref).
    vos     input-referred offset (V): adds to the threshold.
    muth    servo step (V per cycle); 0 (default) = fixed threshold.
    th_0    start value of the servo state (V).
    pol     +1 (default) or -1: the sign of e (-1 for a falling ramp, as vdac.pol).
    vn      input noise (V rms), white, one draw per cycle; 0 (default) makes no draws.

Inputs
    v       the voltage to decide on (V): pswap.v (folded sampler), vdac.v or slope_spd.v.

Outputs
    e       the decision, +1 or -1 (pol c), to lms.e or fold_lms.e (both delayed inputs: last cycle's decision).
    th      the servo state used this cycle (V).

State kept between cycles
    th      the servo state (V).
    nz      one noise draw per cycle (V), or None when vn = 0 (no draws).

Not modelled
    Metastability and hysteresis, kickback onto the sampled node, flicker noise and drift of the offset, a
    finite servo word length (th is continuous).
"""

inputs = {"v": "voltage"}
outputs = {"e": "digital", "th": "voltage"}
params = {"vth": 0.5, "vos": 0.0, "muth": 0.0, "th_0": 0.0, "pol": 1.0, "vn": 0.0}
noise = {"vn": 0.0}             # value that turns this noise source off (Contributions)


def reset(b):
    if b.pol not in (1, -1, 1.0, -1.0):
        raise ValueError(f"cmp: pol = {b.pol}: use +1 or -1")
    if b.muth < 0 or b.vn < 0:
        raise ValueError("cmp: need muth >= 0 and vn >= 0")
    b.th = float(b.th_0)
    # draw only when the noise is on, so a comparator without noise leaves the shared generator untouched
    b.nz = (b.sim.rng.standard_normal(b.sim.n) * b.vn).tolist() if b.vn > 0 else None


def step(b, v):
    th = b.th
    x = v - b.vth - b.vos - th
    if b.nz is not None:
        x += b.nz[b.sim.k]
    c = 1 if x >= 0 else -1
    b.th = th + b.muth * c
    return (c if b.pol > 0 else -c), th
