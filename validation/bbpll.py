"""Shared pieces of the DTC-based bang-bang PLL checks (V7-V10): the diagram, the output phase, and
the spur and jitter read-outs.

The loop is built from the normal library on the signal path (dsm, lms, bbpd, dlf, dco, divider, and
the dtc or the dtc_lut fixture), plus two test fixtures: edge_noise (white + 1/f time noise at the PD
input, standing in for the reference, DTC and BBPD noise) and tests/blocks/probe (records the divider
edge every cycle).

Output phase. A record of n DCO edges for a 1 kHz lower integration limit would need about 4.5e6 x N
edges. Instead the DCO phase is read once per reference cycle at the divider edge:
x[k] = t_div[k] - qacc[k] * T0, the divider edge less the known MASH quantization (T0 = Tref / Nbar).
That is the DCO time error sampled at fref; its spectrum is exact below fref/2 except for the aliased
DCO noise from above fref/2, which is checked against the all-edges spectrum of the short pn window
(`phase_noise(r.edges["div"])`) by `alias_check`.
"""
import math
import sys
from pathlib import Path

import numpy as np

from common import ROOT, HERE, diagram, library
from pllsim import load_block_file, run
from pllsim.analysis import signal_spectrum, welch_segment, phase_noise

DB = 10 / math.log(10)


def lib_bb():
    lib = library()
    lib["probe"] = load_block_file(ROOT / "tests" / "blocks" / "probe.py")
    return lib


def bbpll(fref, n_int, frac, *, sig_w, h_fl, dco_jit, gamma=1.0, beta, ab=1 / 128, kdco=10e3, order=2, bits=16,
          dtc_type="dtc_lut", dtc=None, mu=2 ** -20, cycles=4_300_000, pn_cycles=20_000, seed=1,
          bb_sigma=0.0, dsm_phase=0.0):
    """One DTC-based fractional-N bang-bang PLL, the DTC on the reference path (Levantino-style).

    dtc: parameters of the DTC block; gain and offset default to Tvco / fsr (code -1..+1 periods ->
    delay 0..2 Tvco, the MASH 1-1 range). Returns a diagram dict.
    """
    nbar = n_int + round(frac * 2 ** bits) / 2 ** bits
    f0 = nbar * fref
    dp = dict(dtc or {})
    fsr = dp.setdefault("fsr", 232e-12)
    g = (1 / f0) / fsr
    dp.setdefault("gain", g)
    dp.setdefault("offset", g)
    blocks = [("ref", "reference", {"pn_dbc": -400}),
              ("en", "edge_noise", {"sigma": sig_w, "h": h_fl, "gamma": gamma}),
              ("dsm", "dsm", {"n_int": n_int, "frac": frac, "order": order, "bits": bits, "phase": dsm_phase}),
              ("lms", "lms", {"mu1": mu, "mu3": 0.0, "g1_0": 1.0, "g3_0": 0.0, "start": 0}),
              ("dtc", dtc_type, dp),
              ("bbpd", "bbpd", {"sigma": bb_sigma}),
              ("dlf", "dlf", {"alpha": beta * ab, "beta": beta, "bits": 40, "frac": 24}),
              ("dco", "dco", {"f0": f0, "kdco": kdco, "jitter": dco_jit}),
              ("div", "divider", {}),
              ("probe", "probe", {})]
    wires = [("ref.t", "en.t"), ("en.t_n", "dtc.t"), ("dsm.qacc", "lms.qacc"), ("bbpd.e", "lms.e"),
             ("lms.d", "dtc.code"), ("dtc.t_d", "bbpd.ref"), ("div.div", "bbpd.div"), ("bbpd.e", "dlf.e"),
             ("dlf.code", "dco.code"), ("dco.clk", "div.clk"), ("dsm.N", "div.N"), ("div.div", "probe.t")]
    d = diagram(blocks, wires, fref=fref, cycles=cycles, pn_cycles=pn_cycles, seed=seed)
    d["meta"] = {"f0": f0, "nbar": nbar}
    return d


def out_phase(r, d, skip):
    """DCO time error (s) sampled once per reference cycle, from cycle `skip` on."""
    nbar, fref = d["meta"]["nbar"], d["sim"]["fref"]
    x = r.signals["probe.x"][skip:]
    q = r.signals["dsm.qacc"][skip:]
    return x - q / (nbar * fref)


def pn(x, fref, f0, fmin=1e3, fmax=100e6):
    """(f, L dBc/Hz, rms jitter s) of a time-error record sampled at fref, through pllsim.analysis."""
    f, s_db, rms = signal_spectrum(x, fref, fmin, fmax)
    L = s_db + 20 * math.log10(2 * math.pi * f0) - 10 * math.log10(2)
    return f, L, rms


def resolution(n, fs):
    seg, _ = welch_segment(n)
    return fs / seg


def _floor_db(L, j, half, w, f=None):
    """Local noise floor at bin j: a straight-line fit of L against log f over +-4w bins, leaving out the
    line's main lobe (+-2 half) and other lines (> 6 dB over the median), using only bins that exist
    (padding at the band edge biased the floor near 1 kHz; a median biases it on a sloped floor)."""
    idx = np.arange(max(j - 4 * w, 0), min(j + 4 * w + 1, len(L)))
    idx = idx[np.abs(idx - j) > 2 * half]
    v = L[idx]
    keep = v < np.median(v) + 6
    idx, v = idx[keep], v[keep]
    if f is None:
        return float(np.median(v))
    x = np.log(f[idx])
    a, b = np.polyfit(x, v, 1)
    return float(a * math.log(f[j]) + b)


def line_dbc(f, L, ft, res):
    """Integrated power (dBc) of the line nearest ft: sum of L df over the Hann main lobe (+-2 res and a
    bin) minus the local floor, the rule of pllsim/report.py. NaN if under the floor."""
    df = f[1] - f[0]
    half = int(math.ceil(2 * res / df)) + 1
    i0 = int(round((ft - f[0]) / df))
    lo, hi = max(i0 - half, 0), min(i0 + half + 1, len(f))
    j = lo + int(np.argmax(L[lo:hi]))
    a, b = max(j - half, 0), min(j + half + 1, len(f))
    w = max(15 * half, 41) | 1
    floor = _floor_db(L, j, half, w, f)
    P = 10 ** (L[a:b] / 10)
    lobe = P.sum() * df - 10 ** (floor / 10) * df * (b - a)
    return 10 * math.log10(lobe) if lobe > 0 else float("nan")


def discrete_jitter(f, L, res, f0, thresh=10.0):
    """rms jitter (s) of the lines at least thresh dB over the local floor (both sidebands counted, as
    the analyzer's 'discrete jitter'), and the list of (f, dBc) lines. Same lobe and floor rule as
    line_dbc (report.find_spurs, but without its edge padding)."""
    from scipy.ndimage import median_filter
    df = f[1] - f[0]
    half = int(math.ceil(2 * res / df)) + 1
    w = max(15 * half, 41) | 1
    rough = median_filter(L, size=w, mode="reflect")
    cand = np.nonzero(L - rough >= thresh)[0]
    cand = cand[(cand >= half) & (cand < len(f) - half)]
    found = []
    for i in cand[np.argsort(-L[cand])]:
        if any(abs(i - j) <= 2 * half for j, _ in found):
            continue
        j = i - half + int(np.argmax(L[i - half:i + half + 1]))
        fl = _floor_db(L, j, half, w, f)
        if L[j] - fl < thresh:
            continue
        lobe = (10 ** (L[j - half:j + half + 1] / 10)).sum() * df - 10 ** (fl / 10) * df * (2 * half + 1)
        if lobe > 0:
            found.append((j, 10 * math.log10(lobe)))
    p = sum(10 ** (pw / 10) for _, pw in found)
    return math.sqrt(2 * p) / (2 * math.pi * f0), [(f[j], pw) for j, pw in found]


def markers(f, L, at, rel=0.08):
    """Noise level at each offset in `at`, like an analyzer's spot-noise marker on a smoothed trace with
    spurs removed: the power average of the bins within +-rel, leaving out bins more than 5 dB over the
    window's median (spur lines)."""
    out = []
    df = f[1] - f[0]
    for x in at:
        w = max(rel * x, 1.5 * df)                 # at least three bins
        m = (f > x - w) & (f < x + w)
        v = L[m]
        if len(v) < 3:
            raise ValueError(f"marker at {x:g} Hz: {len(v)} bins in the window (record too short)")
        v = v[v < np.median(v) + 5]
        out.append(10 * math.log10(np.mean(10 ** (v / 10))))
    return out


def alias_check(r, d, fmin=10e6, fmax=100e6):
    """Jitter in [fmin, fmax] from every DCO edge of the pn window vs from the once-per-cycle samples
    of the same window (the latter folds the DCO noise above fref/2)."""
    f0 = d["meta"]["f0"]
    _, _, j_edges, _ = phase_noise(r.edges["div"], fmin, fmax)
    pn_c = d["sim"]["pn_cycles"]
    x = out_phase(r, d, d["sim"]["cycles"] - pn_c)
    _, _, j_samp = pn(x, d["sim"]["fref"], f0, fmin, fmax)
    return j_edges, j_samp


def log_interp_jitter(fm, Lm, lo, hi, f0, n=4000):
    """rms jitter (s) of a phase-noise curve given by markers, interpolated linearly in log f / dB."""
    fg = np.geomspace(lo, hi, n)
    Lg = np.interp(np.log10(fg), np.log10(fm), Lm)
    return math.sqrt(2 * np.trapezoid(10 ** (Lg / 10), fg)) / (2 * math.pi * f0)
