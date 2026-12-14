"""Sign-error LMS background calibration of the DTC (LMSLoop.m, extended to INL and duty-cycle correction).

What it does in the PLL
    The DTC must delay the reference by exactly the divider's quantization error, q * T_vco, so the phase
    detector never sees it. A real DTC gets this wrong in three ways the LMS can learn and undo:
    - its gain is off (process, voltage, temperature): an error proportional to q;
    - its delay curve bends (INL), here up to third order: errors shaped like q^2 and q^3;
    - with DTC range reduction, the divider sometimes stops on the oscillator's falling edge, which sits
      (duty - 0.5) * T_vco away from where an ideal 50 % clock would put it: an error on those cycles only.
    The LMS predistorts the DTC code:
        d = g1 * b1 + g2 * b2 + g3 * b3 + gdc * h
    and learns each coefficient from the phase-detector sign. If the PD keeps saying "late" whenever a term
    is positive, that term's coefficient is too small, so it is nudged up (sign-error LMS):
        g_i <- g_i + mu_i * e[k-1] * b_i[k-1]
    It settles where the PD error has no component left along any of the terms.

Inputs
    e       PD decision of the previous cycle (delayed): +1 = divider edge late, -1 = early (a bang-bang PD;
            in a linear-PD loop add a BBPD in parallel just for this).
    qacc    the divider's quantization error q for the edge the PD reads this cycle, in oscillator periods
            (dsm.qacc with the registered divider, dsm.qnext with lf_vco).
    h       1 if that edge is an oscillator falling edge (divider.h or lf_vco.h), else 0. Leave it
            unconnected without range reduction.

Outputs
    d       DTC code, in the units of q scaled by g1. With a single DTC whose gain is T_vco / fsr, d is in
            oscillator periods and g1 settles near 1. In the thesis wiring (two split DTCs with gain +-0.5,
            examples/bbpd_dpll.json) d is in DTC full scales and g1 settles near T_vco / fsr.
    g1      gain coefficient (see d).
    g3      third-order (cubic) INL coefficient.
    g2      second-order (parabolic) INL coefficient.
    gdc     duty-cycle correction: the extra code, in oscillator periods, added on falling-edge cycles. It
            settles at about (duty - 0.5) * g1 (negative for a duty below 50 %).

Parameters
    mu1, mu2, mu3, mudc   step sizes of g1, g2, g3, gdc (0 freezes that coefficient).
    g1_0, g2_0, g3_0, gdc_0   starting values.
    start   adaptation starts after this many reference cycles (lets the loop lock first).
    dcpre   0 (default): the duty term is added to the code, gdc * h, as above.
            1: the duty term is applied to the error before the polynomial (the unfolded counterpart of
            fold_lms), so the INL terms are evaluated at the duty-corrected lateness:
                q' = q + gdc * (h - 1/2)                 (gdc in oscillator periods, settles at duty - 0.5)
                d  = g1 * q' + g2 * (q'^2 - E[q'^2]) + g3 * (q'^3 - E[q'^4]/E[q'^2] * q')
            with the running means taken over q'. Why: with a bent ramp (or DTC) the falling-edge shift
            (duty - 0.5) T_vco multiplies the local slope, which depends on q, so the error has a cross term
            ~ (duty - 0.5) * q * h that none of the terms of the code above (q, q^2, q^3, h) can cancel; with
            the shift inside the polynomial's argument the q^2 term carries it (2 g2 gdc q h). The update is
            the same, gdc += mudc * e * (h - 1/2): a falling-edge stop that is late by more than gdc leaves a
            residue of the sign of h - 1/2.
    dcc     0 (default): with dcpre = 0, the duty term in the code is gdc * h, as above.
            1: with dcpre = 0, the duty term is centred, still outside the polynomial:
                d  = g1 * q + g2 * b2 + g3 * b3 + gdc * (h - 1/2)
            Why: gdc * h = gdc * (h - 1/2) + gdc / 2, so the uncentred term also shifts every code by gdc / 2,
            which acts as a phase offset of the loop; the sign-LMS keeps gdc moving by steps of mudc, so the
            noise of gdc is applied directly as a phase offset, which the PLL follows in band (output phase
            noise). Centred, gdc only moves the falling-edge cycles against the rising-edge ones. The
            update is unchanged (it already uses h - 1/2). With dcpre = 1 dcc has no effect (the duty term
            there is already centred, gdc * (h - 1/2) inside q').

The terms (basis functions)
    b1  = q                              the linear part: DTC gain.
    b2  = q^2 - E[q^2]                   parabolic INL, with its average removed (a constant delay is just a
                                         phase offset the loop absorbs).
    b3  = q^3 - (E[q^4] / E[q^2]) * q    cubic INL, with its linear part removed so g3 does not fight g1.
    bdc = h - 1/2                        falling-edge cycles against rising-edge cycles.
    E[.] are averages over the codes the DSM actually produces, tracked as running means, so the terms stay
    decorrelated whatever the code range (it halves with range reduction) and distribution. In the
    correction itself the duty term is gdc * h: only falling-edge cycles are shifted (gdc * (h - 1/2) with
    dcc = 1).

State kept between cycles
    g1, g2, g3, gdc   the coefficients.
    q_prev, b2_prev, b3_prev, hdc_prev   last cycle's terms, paired with last cycle's PD decision e[k-1].
    n, m2, m4         number of codes seen and the running means of q^2 and q^4.

Note: the thesis LMS (LMSLoop.m) has the gain term only by default; its optional second term used
q * |q| - 0.6 q. Here that slot (g3, mu3) holds the true cubic above. With mu2 = mu3 = mudc = 0 and their
starting values at 0 (the defaults) the code d is bit-identical to the thesis gain-only LMS.
"""

inputs = {"e": "digital", "qacc": "digital", "h": "digital"}
outputs = {"d": "digital", "g1": "digital", "g3": "digital", "g2": "digital", "gdc": "digital"}
params = {"mu1": 2 ** -12, "mu2": 0.0, "mu3": 0.0, "mudc": 0.0,
          "g1_0": 1.0, "g2_0": 0.0, "g3_0": 0.0, "gdc_0": 0.0, "start": 20000, "dcpre": 0, "dcc": 0}
defaults = {"h": 0}
delayed = ["e"]      # the PD decision of the previous cycle


def reset(b):
    b.g1, b.g2, b.g3, b.gdc = b.g1_0, b.g2_0, b.g3_0, b.gdc_0
    b.q_prev = b.b2_prev = b.b3_prev = b.hdc_prev = 0.0
    b.n, b.m2, b.m4 = 0, 0.0, 0.0


def step(b, e, q, h):
    # 1. learn: correlate last cycle's PD decision with last cycle's terms
    if b.sim.k > b.start:
        b.g1 += b.mu1 * e * b.q_prev
        b.g2 += b.mu2 * e * b.b2_prev
        b.g3 += b.mu3 * e * b.b3_prev
        b.gdc += b.mudc * e * b.hdc_prev

    if b.dcpre:                                # duty correction before the polynomial (see dcpre)
        q = q + b.gdc * (h - 0.5)

    # 2. track the code statistics that centre the INL terms
    b.n += 1
    q2 = q * q
    b.m2 += (q2 - b.m2) / b.n                  # running mean of q^2
    b.m4 += (q2 * q2 - b.m4) / b.n             # running mean of q^4

    # 3. this cycle's terms
    b2 = q2 - b.m2                             # parabolic INL term
    b3 = q2 * q - (b.m4 / b.m2) * q if b.m2 > 0 else 0.0   # cubic INL term, linear part removed
    hdc = h - 0.5                              # falling-edge cycle (+1/2) or rising-edge cycle (-1/2)
    b.q_prev, b.b2_prev, b.b3_prev, b.hdc_prev = q, b2, b3, hdc

    # 4. the predistorted DTC code
    if b.dcpre:
        d = b.g1 * q + b.g2 * b2 + b.g3 * b3   # q is q' here: the duty term is inside
    elif b.dcc:                                # centred duty term outside the polynomial (see dcc)
        d = b.g1 * q + b.g2 * b2 + b.g3 * b3 + b.gdc * hdc
    else:
        d = b.g1 * q + b.g2 * b2 + b.g3 * b3 + b.gdc * h
    return d, b.g1, b.g3, b.g2, b.gdc
