"""Sign-error LMS calibration in the folded domain, for the sign-folded sampler (`fold_spd` + `vdac` + `pswap`).

What it does in the PLL
    The delta-sigma's accumulated quantization error q (in VCO periods) tells in advance how late the divider
    edge will be. This block centres it, corrects it for the half-period divider's duty error, and splits it into
    a mode bit and a magnitude:

        u = q - qc + gdc (h - 1/2)        predicted lateness, centred and duty-corrected (VCO periods)
        s = sgn(u)  (+1 for u >= 0)       mode bit: which edge starts the ramp (fold_spd.s, pswap.s)
        a = |u|                           folded magnitude

    and drives a unipolar DAC (vdac, gain = K_d T_vco / fsr) with

        d = g1 a + g2 b2 + g3 b3 + gos          (centred = 1: g1 b1 in place of g1 a, below)

    plus, with the per-mode terms on, S (h1 b1 + h2 b2) (below).

    g1 matches the DAC to the ramp, g2 and g3 follow the ramp's bend (even and odd orders, both functions of |u|),
    gos holds the offset between the ramp level at u = 0 (v0 + K_d t0, an analog quantity) and the lock level,
    and gdc is the duty-cycle error of the falling-edge stops in VCO periods (it settles at duty - 0.5).

Update (sign-error LMS; the previous cycle's terms with the delayed comparator decision)
    e is the comparator of the cancelled voltage before the polarity swap (vdac.e): the sign of the folded
    residue V_r - V_ref (with epost = 1, S times a decision after the swap, below). With a rising ramp a longer
    on-time gives a higher voltage and vdac subtracts the code, so every coefficient whose term is short in the
    code leaves a residue of the same sign as its term:

        g1  += mu1  e b1      b1  = a - E[a]
        g2  += mu2  e b2      b2  = a^2 with its projection on 1 and a removed
        g3  += mu3  e b3      b3  = a^3 with its projection on 1, a and a^2 removed
        gos += muos e         (term 1)
        gdc += mudc e bdc     bdc = s (h - 1/2)

    The duty term: the true lateness is L = q - qc + delta (h - 1/2) (delta = duty - 0.5), the estimate u, so the
    on-time is |u| T_vco + s (L - u) T_vco + t0 and the residue carries K_d T_vco (delta - gdc) s (h - 1/2): its
    correlation with bdc is positive while gdc < delta, so + moves gdc toward delta.
    The terms are orthogonal over the running distribution of a (Gram-Schmidt with running moments of a up to
    a^5), so in open loop (the residue reaches the comparator unfiltered) each coefficient has its own mode:
    tau_i = T_ref / (mu_i K_e G_D var(b_i)), with K_e = sqrt(2/pi) / sigma_e the comparator's gain for a residue
    of rms sigma_e and G_D = vdac.fsr * vdac.gain (V per unit of d). Inside the PLL loop this no longer holds:
    the loop filters the residue the comparator sees (below), the terms are no longer orthogonal after that
    filtering, and the modes of g1, g2, g3 and gos mix.
    E[.] are running means from the first cycle, as in `lms`.

Closed loop: filtered regressors (fhp > 0)
    The PLL tracks the in-band part of what reaches the gm stage, y = S (V_r - V_ref), so its own error eps follows
    the in-band part of the folded residue: the comparator sees w = S E(z){S r}, with E = 1 / (1 + L) the loop's
    error transfer and r the residue the coefficients leave. The open-loop analysis above holds when the terms
    S b_i sit above the loop bandwidth. Near an integer channel they do not: S = sgn(u) follows the slow sawtooth
    of the MASH's first accumulator (at frac = 0.002, 200 MHz, half mode: 20 % of the power of S, 37 % of |u| and
    90 % of S (h - 1/2) lie below a 1.5 MHz crossover), the comparator no longer sees those components, the mean
    update matrix is no longer positive definite, and from a cold start (coefficients far from their values) the
    plain update can run away (measured: g1 1.00 -> 1.057 in tests/test_fold.py 3b, noise off, 120 k cycles,
    1.9 ps rms; the same cold start converges with a ten
    times narrower loop, and the plain update converges from a warm start). With fhp > 0 each regressor is passed
    through the same kind of high-pass the loop applies before it is correlated (filtered-x LMS):

        p_i = S HP(S b_i),    HP = two first-order high-pass sections at fhp (Hz),
                              x -> y: y[k] = c (y[k-1] + x[k] - x[k-1]),  c = 1 / (1 + 2 pi fhp T_ref)

    so the mean update matrix becomes E[E(S b_j) HP(S b_i)], close to a Gram matrix (positive) when HP has about
    the phase of E. fhp of about fc / 3 works for a type-II loop with 60 deg of phase margin (mean update matrix
    at fhp = 0.5 MHz, fc = 1.5 MHz: all modes positive and the symmetric part positive definite). At fhp = fc the
    symmetric part is no longer positive definite (a sufficient condition only; the modes stay positive), and
    that the update then fails is not verified: the noise-free cold start of the loop of tests/test_fold.py 3b,
    run with fhp = 1.5 MHz, still converged (g1, gos, gdc within 120 k cycles, g2, g3 more slowly). The code d
    is unchanged.

Centred code (centred = 1; kept for experiments, the default is the better choice in closed loop)
    The update correlates against the centred b1 = a - E[a]; the default code is built with the uncentred
    magnitude, d = g1 a + ... = g1 b1 + g2 b2 + g3 b3 + (gos + g1 E[a]). With centred = 1 the code is built from
    the terms that are updated (b1 unfiltered, as b2 and b3 are in the code):

        d = g1 b1 + g2 b2 + g3 b3 + gos,      b1 = a - E[a]

    The two forms span the same codes: for fixed coefficients they agree when gos(centred) = gos + g1 E[a], so a
    start that matches g1_0 = 1, gos_0 = 0 of the default form is gos_0 = E[a] (1/6 for a MASH 1-1 with
    half-period division). E[a] is the running mean m1, so the two forms differ by g1 (E[a] - m1) while m1
    settles. The update is unchanged. In the default form the offset loop follows the gain noise (it drives gos
    toward -E[a] dg1), so g1 and gos are anti-correlated; with centred = 1 they are not, and the standard deviation
    of gos falls (about 1.2e-4 -> 0.7e-4 in the study's folded diagram).
    A quieter gos does not mean a quieter loop. The code is subtracted before the swap, so a gain fluctuation dg1
    reaches the gm input as -G_D dg1 S x, with x the term it multiplies:
      default   x = a:            S a = u, the delta-sigma error itself, which is noise-shaped: almost none of it
                                  lies in band;
      centred   x = a - E[a]:     S (a - E[a]) = u - E[a] S: the second part follows the mode pattern S, most of
                                  which lies inside the loop bandwidth near an integer channel (S follows the
                                  first accumulator's slow sawtooth).
    With the default code that in-band pattern appears only as far as the offset loop follows the gain noise.
    Measured on the study's folded single-ended RC diagram (N = 40.002; rms edge-by-edge difference of the output
    to the run with every coefficient frozen): with a 24-bit DAC and only the gain loop adapting, 0.44 fs with the
    default code against 7.94 fs with centred = 1; with every loop adapting and a 10-bit DAC, 66.37 fs (default)
    against 66.74 fs (centred), all frozen 65.86 fs.
    Recommendation: keep centred = 0 and make the offset loop (muos) much slower than the gain loop.

Comparator after the swap (epost = 1)
    By default e is the comparator before the polarity swap (vdac.e), so its threshold offset reaches the gm
    stage with the sign of S and no loop removes it; it does not see a gm offset or vos_post either. With
    epost = 1 e is a decision taken after the swap, at the gm input (blocks/cmp.py, wired from pswap.v, with its
    threshold servo), and the block forms the folded-domain decision itself:

        e_f = S e_p,       S of the cycle the decision belongs to (the previous cycle's s, kept as state)

    and uses e_f in every update. With the servo holding the comparator's threshold at the median of the
    gm input, E[e_f] is proportional to the S-patterned offset at the gm input (the residue's offset plus
    pswap.vos_post), which the offset loop then drives to zero; the comparator's own offset and the gm offset
    are taken up by the threshold servo. With no offsets, no noise and the servo off (cmp.muth = 0,
    cmp.vth = pswap.vref) e_f equals vdac.e.
    A gm offset leaves one more error, which the per-mode terms below remove: the loop locks with a static phase
    error (offset / K_d), and on a curved ramp that phase error leaves a residue that is a function of |u| alone,
    with no S in front, which the code above cannot cancel (measured on an RC ramp with 9 % slope variation over
    the |u| distribution: 2 mV single-ended adds a spur near -59 dBc at a near-integer channel).

Per-mode terms (muh1, muh2, h1_0, h2_0)
    What they cancel: with the gm zero V_g above the swap centre the type-II loop holds the mean of the gm input
    at V_g, so the phase error has the mean eps_0 = V_g / K_d. The sample moves by K(a) eps_0, with K(a) the ramp's
    slope at the sampling instant (K_0 exp(-kappa a) on an RC ramp, kappa = T_vco / tau), and after the swap the
    gm stage sees V_g (1 + x(a)), x(a) = K(a) / E[K(a)] - 1: an error eps_0 x(a) in time, a function of a alone
    with no S in front. The code reaches the gm input as S G_D d, so no code that depends on a alone cancels it.
    (In the unfolded sampler the same term is a function of the signed q, which the signed polynomial absorbs;
    with a straight ramp x = 0.) Near an integer channel the part of x(a) that is periodic in the first
    accumulator's sawtooth comes out as a spur at that sawtooth's frequency.
    A ramp-rate difference between the modes (fold_spd kmode) leaves an error of the same kind: after the loop
    has taken its mean, (kmode / 2) T_vco w(a) in time, w = exp(-kappa a) (a - a~) / E[exp(-kappa a)],
    a~ = E[a exp(-kappa a)] / E[exp(-kappa a)] (see blocks/fold_spd.py); nominal h_i = (kmode / 2) E[exp(-kappa a)]
    c_i with c_i the regression slopes of w on b_i and G_D = K_0 T_vco (study's ramp, kmode = 1 %: h1 = +4.13e-3,
    h2 = -3.37e-3; the error falls from 69.8 fs rms to 7.0 fs with h1 and 0.35 fs with both).
    The code gets a part that changes sign with the mode, so after the swap it is a function of a alone:

        d = (code above) + S (h1 b1 + h2 b2)       b1, b2 the terms above (centred, orthogonal, unfiltered)

    in both forms of the code (one polynomial per mode, g_i +- h_i). After the swap the new part is
    -G_D (h1 b1 + h2 b2); it cancels V_g x(a) up to the part of x(a) outside the span of b1 and b2. A coefficient
    that is short leaves a residue with the sign of its term S b_i before the swap, so the update uses the folded
    decision e_f (vdac.e, or S e_p with epost = 1) against last cycle's S b_i:

        h1 += muh1 e_f ph1,   h2 += muh2 e_f ph2,     ph_i = S b_i            (fhp = 0)
                                                      ph_i = S HP(b_i)        (fhp > 0)

    The filtered form: the per-mode part reaches the gm input as b_i without S, the loop removes the in-band part
    of that, so the regressor is HP(b_i) (the same two high-pass sections at fhp, with their own state) folded
    with S; the existing terms use S HP(S b_i). For a symmetric q, S is independent of a and E[S b_i b_j] = 0,
    so in open loop the per-mode terms are orthogonal to g1 .. g3 and gos and their time constants are those of
    g1 and g2 (var(S b_i) = var(b_i)).
    Nominal values: h_i = s_i V_g / G_D, with s_i the regression slopes of x(a) on b_i. For an RC ramp with
    kappa = 0.818 and a MASH 1-1 in half-period mode (|u| triangular on 0 .. 1/2): s_1 = -0.795 per period,
    s_2 = +0.321 per period^2; with G_D = K_d T_vco (DAC scaled with the averaged slope) h_i = s_i eps_0 / T_vco,
    h1 = -2.27e-3 and h2 = +0.92e-3 for 2 mV single-ended (K_d = 5.61 GV/s, T_vco = 125 ps); with the DAC scaled
    with the slope at |u| = 0 (G_D = K_0 T_vco, vdac.gain = K_0 T_vco / fsr) they are E[exp(-kappa a)] = 0.877
    times that, -1.99e-3 and +0.80e-3. The first-order term alone leaves 0.46 % of eps_0 rms, both 0.016 %.
    h1 is negative for a gm zero above the swap centre.
    Start: the per-mode update begins at `start` with the others. While the running moments of |u| still move
    (the first tens of thousands of cycles near an integer channel) it runs off first: in the open-loop bench of
    tests/test_cmp.py, with adaptation from cycle 5000, h1 went to -7.8e-3 against -5.7e-3 and took about 100 k
    cycles to come back; in the study's closed loop (start 20 000) h2 sat near -3.8e-3 over the first 100 k cycles
    and was back after about 400 k. With the moments of an earlier run the bench settles directly.
    Not included: a constant S h0. After the swap it is a constant that could null eps_0 itself, but its only
    observable is the correlation of e_p with b1, which is second order (cov(x, a) = -0.011): at a given time
    constant its noise is about 11 times that of a matched loop.

Inputs
    e       folded comparator decision of the previous cycle (delayed): vdac.e; with epost = 1 the decision after
            the swap, cmp.e (cmp wired from pswap.v).
    qacc    dsm.qacc (registered divider) or dsm.qnext (lf_vco), VCO periods.
    h       divider.h: 1 when the edge is a falling edge (half-period divider); unconnected = 0.

Outputs
    d       unipolar DAC code (VCO periods), to vdac.code.
    s       mode bit +1 / -1, to fold_spd.s and pswap.s (same cycle).
    g1, g2, g3, gos, gdc   the coefficients.
    h1, h2  the per-mode coefficients.

Parameters
    mu1, mu2, mu3, muos, mudc        step sizes (0 freezes that coefficient).
    g1_0, g2_0, g3_0, gos_0, gdc_0   starting values.
    muh1, muh2, h1_0, h2_0           step sizes and starting values of the per-mode terms (default 0: off, and
                                     the block is bit-identical to the block without them).
    qc      the centre of q (VCO periods): 0 for a MASH (its accumulated error has zero mean).
    start   adaptation starts after this many reference cycles.
    fhp     corner (Hz) of the regressor high-pass for the closed loop (see above); 0 (default) = plain update.
    centred 0 (default, recommended): d = g1 a + g2 b2 + g3 b3 + gos. 1: d = g1 b1 + g2 b2 + g3 b3 + gos, for
            experiments: its gain noise reaches the loop in band (see above).
    epost   0 (default): e is the folded decision (vdac.e). 1: e is a decision after the swap (cmp.e) and the
            block multiplies it by last cycle's S (see above).

State kept between cycles
    g1, g2, g3, gos, gdc       coefficients.
    h1, h2                     per-mode coefficients.
    p1, p2, p3, pos, pdc       last cycle's regressors (b1, b2, b3, 1, bdc, or their filtered forms with fhp > 0).
    ph1, ph2                   last cycle's per-mode regressors (S b1, S b2, or S HP(b1), S HP(b2) with fhp > 0).
    hx, hy                     with fhp > 0: input and output of the two high-pass sections, per regressor (the
                               per-mode regressors b1, b2 have their own, entries 5 and 6).
    pm                         the per-mode terms are on (a step size or a start value not 0).
    n, m1 .. m5                number of samples and the running means of a^1 .. a^5.
    sp                         last cycle's mode bit S (used with epost = 1).

Not modelled
    Finite word length of the coefficients and of the code; the comparator's metastability (see cmp).
"""
import math

inputs = {"e": "digital", "qacc": "digital", "h": "digital"}
outputs = {"d": "digital", "s": "digital", "g1": "digital", "g2": "digital", "g3": "digital", "gos": "digital",
           "gdc": "digital", "h1": "digital", "h2": "digital"}
params = {"mu1": 2 ** -12, "mu2": 0.0, "mu3": 0.0, "muos": 0.0, "mudc": 0.0,
          "g1_0": 1.0, "g2_0": 0.0, "g3_0": 0.0, "gos_0": 0.0, "gdc_0": 0.0, "qc": 0.0, "start": 20000,
          "fhp": 0.0, "centred": 0, "epost": 0, "muh1": 0.0, "muh2": 0.0, "h1_0": 0.0, "h2_0": 0.0}
defaults = {"h": 0}
delayed = ["e"]


def reset(b):
    b.g1, b.g2, b.g3, b.gos, b.gdc = b.g1_0, b.g2_0, b.g3_0, b.gos_0, b.gdc_0
    b.p1 = b.p2 = b.p3 = b.pdc = 0.0
    b.pos = 1.0
    b.h1, b.h2 = b.h1_0, b.h2_0
    b.ph1 = b.ph2 = 0.0
    b.pm = any(getattr(b, k) != 0 for k in ("muh1", "muh2", "h1_0", "h2_0"))
    b.n = 0
    b.m1 = b.m2 = b.m3 = b.m4 = b.m5 = 0.0
    b.sp = 1
    if b.fhp < 0:
        raise ValueError("fold_lms: need fhp >= 0")
    for k in ("centred", "epost"):
        if getattr(b, k) not in (0, 1):
            raise ValueError(f"fold_lms: {k} = {getattr(b, k)}: use 0 or 1")
    b.hc = 1.0 / (1.0 + 2 * math.pi * b.fhp / b.sim.fref) if b.fhp > 0 else 0.0
    b.hx = [[0.0, 0.0] for _ in range(7)]          # last input of each section, per regressor (5, 6: per-mode)
    b.hy = [[0.0, 0.0] for _ in range(7)]          # last output of each section, per regressor


def _hp(b, i, x):
    """Two first-order high-pass sections for regressor i (filtered-x update, fhp > 0)."""
    c, hx, hy = b.hc, b.hx[i], b.hy[i]
    for j in (0, 1):
        y = c * (hy[j] + x - hx[j])
        hx[j], hy[j] = x, y
        x = y
    return x


def terms(b, a):
    """(b1, b2, b3) of the magnitude a with the current running moments: centred and mutually orthogonal."""
    m1, m2, m3, m4, m5 = b.m1, b.m2, b.m3, b.m4, b.m5
    c11 = m2 - m1 * m1                      # var(a)
    if c11 <= 1e-18:
        return a - m1, 0.0, 0.0
    c12 = m3 - m1 * m2                      # cov(a, a^2)
    c22 = m4 - m2 * m2                      # var(a^2)
    c13 = m4 - m1 * m3                      # cov(a, a^3)
    c23 = m5 - m2 * m3                      # cov(a^2, a^3)
    x1, x2, y = a - m1, a * a - m2, a * a * a - m3
    b2 = x2 - (c12 / c11) * x1
    det = c11 * c22 - c12 * c12
    if det <= 1e-30 * max(c11 * c22, 1e-300):
        return x1, b2, 0.0
    be1 = (c13 * c22 - c12 * c23) / det     # least squares of a^3 on (a, a^2), centred
    be2 = (c11 * c23 - c12 * c13) / det
    return x1, b2, y - be1 * x1 - be2 * x2


def step(b, e, q, h):
    # 1. learn: last cycle's folded decision against last cycle's terms
    if b.epost:                                    # decision after the swap: fold it with that cycle's S
        e = e * b.sp
    if b.sim.k > b.start:
        b.g1 += b.mu1 * e * b.p1
        b.g2 += b.mu2 * e * b.p2
        b.g3 += b.mu3 * e * b.p3
        b.gos += b.muos * e * b.pos
        b.gdc += b.mudc * e * b.pdc
        if b.pm:                                   # per-mode terms: the same folded decision against S b_i
            b.h1 += b.muh1 * e * b.ph1
            b.h2 += b.muh2 * e * b.ph2

    # 2. fold this cycle's predicted lateness
    hc = h - 0.5
    u = q - b.qc + b.gdc * hc
    s = 1 if u >= 0 else -1
    a = u if u >= 0 else -u

    # 3. running moments of a, then this cycle's (orthogonal) terms
    b.n += 1
    w = 1.0 / b.n
    a2 = a * a
    b.m1 += (a - b.m1) * w
    b.m2 += (a2 - b.m2) * w
    b.m3 += (a2 * a - b.m3) * w
    b.m4 += (a2 * a2 - b.m4) * w
    b.m5 += (a2 * a2 * a - b.m5) * w
    b1, b2, b3 = terms(b, a)
    bdc = s * hc
    if b.hc > 0:                                   # filtered-x: S HP(S b_i)
        b.p1, b.p2, b.p3, b.pos, b.pdc = (s * _hp(b, i, s * x) for i, x in enumerate((b1, b2, b3, 1.0, bdc)))
    else:
        b.p1, b.p2, b.p3, b.pdc = b1, b2, b3, bdc
    if b.pm:                                       # per-mode regressors: S b_i, or S HP(b_i) (no S before the HP)
        if b.hc > 0:
            b.ph1, b.ph2 = s * _hp(b, 5, b1), s * _hp(b, 6, b2)
        else:
            b.ph1, b.ph2 = s * b1, s * b2

    b.sp = s                                       # the S that this cycle's decision will be folded with

    # 4. the unipolar code
    if b.centred:                                  # built from the updated terms: g1 moves no mean code
        d = b.g1 * b1 + b.g2 * b2 + b.g3 * b3 + b.gos
    else:
        d = b.g1 * a + b.g2 * b2 + b.g3 * b3 + b.gos
    if b.pm:                                       # per-mode part: after the swap a function of |u| alone
        d += s * (b.h1 * b1 + b.h2 * b2)
    return d, s, b.g1, b.g2, b.g3, b.gos, b.gdc, b.h1, b.h2
