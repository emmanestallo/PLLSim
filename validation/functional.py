"""Shared helpers for the functional checks (f8..f12): does the model behave like the chip's loop?

Per chip the checks are: the loop bandwidth PLLSim actually produces, against the paper or a hand formula;
phase noise and jitter from noise sources a designer can compute by hand, PLLSim against the same hand
budget (a tool check) and against the measurement (how much the hand sources explain); spur positions;
LMS locking; and the paper's technique switched on and off. Spur levels are not checked.

Loop transfer: the reference-path noise x[k] (edge_noise output minus the clean reference edge) and the
output time error y[k] are recorded together; H(f) = S_xy / S_xx (Welch cross-spectrum). Other noise
sources are uncorrelated with x, so they add variance but no bias. |H| -> 1 in band is the self-check.
"""
import math

import numpy as np
from scipy.signal import csd, welch

import common  # noqa: F401  (puts the repo root on sys.path)
from pllsim.analysis import welch_segment

KB = 1.380649e-23


def xfer(x, y, fs):
    """Complex H(f) = S_xy / S_xx with the same Welch segments as pllsim.analysis."""
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float)
    y = y - np.polyval(np.polyfit(np.arange(len(y)), y, 1), np.arange(len(y)))
    seg, _ = welch_segment(len(x))
    f, sxy = csd(x, y, fs=fs, nperseg=seg, window="hann")
    _, sxx = welch(x, fs=fs, nperseg=seg, window="hann")
    m = f > 0
    return f[m], sxy[m] / sxx[m]


def logbin(f, H, per_dec=20, fmin=None, fmax=None):
    """Average the complex H estimate in log-spaced bins (per_dec per decade): (centres, H)."""
    fmin, fmax = fmin or f[0], fmax or f[-1]
    e = np.logspace(math.log10(fmin), math.log10(fmax), int(per_dec * math.log10(fmax / fmin)) + 1)
    fb, hb = [], []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (f >= lo) & (f < hi)
        if m.any():
            fb.append(math.sqrt(lo * hi))
            hb.append(np.mean(H[m]))
    return np.array(fb), np.array(hb)


def _cross(fb, y, level):
    """Highest frequency (log-interpolated) where y comes down through level, searching from the top of the
    band downwards: noise in H near 1 at low offsets (where L = H/(1-H) blows up) cannot fake a crossing."""
    above = np.nonzero(y >= level)[0]
    if not len(above) or above[-1] == len(y) - 1:
        return float("nan")
    i = above[-1]
    t = (y[i] - level) / (y[i] - y[i + 1])
    return float(10 ** (math.log10(fb[i]) + t * (math.log10(fb[i + 1]) - math.log10(fb[i]))))


def bw(f, H, Hh, inband=(10e3, 50e3), per_dec=20):
    """(-3 dB frequency of |H| (H(0) = 1), unity-gain crossover of L = H / (1 - H), in-band ratio dB),
    read from H averaged in log bins. The in-band self-check is |mean(H / H_hand)| over the band: the
    measured loop against the hand one where both should be near 1, averaged over many FFT bins (the
    reference noise can be weakly coherent with the output, so single bins scatter by tens of %)."""
    fb, hb = logbin(f, H, per_dec, fmin=inband[0])         # below ~10 kHz a log bin holds 1-3 FFT bins
    m = (f >= inband[0]) & (f <= inband[1])
    inb = 20 * math.log10(abs(np.mean(H[m] / Hh[m])))
    return _cross(fb, np.abs(hb), 1 / math.sqrt(2)), _cross(fb, np.abs(hb / (1 - hb)), 1.0), inb


def bw_hand(f, H):
    """The same read-out on a hand (noise-free) H."""
    return _cross(f, np.abs(H), 1 / math.sqrt(2)), _cross(f, np.abs(H / (1 - H)), 1.0)


def white_L(sig, f0, fref):
    """In-band floor (dBc/Hz) of a white time jitter sig (s rms per reference edge): (2 pi f0)^2 sig^2 / fref."""
    return 10 * math.log10((2 * math.pi * f0) ** 2 * sig ** 2 / fref)


def hand_budget(f, H, sig_in, f0, fref, jit_osc, f_lo, f_hi):
    """Hand L(f) and rms jitter: white input jitter sig_in through |H|^2, white-FM oscillator (period jitter
    jit_osc) through |1 - H|^2. One-sided time PSDs: 2 sig^2 / fref and f0 jit^2 / (2 pi^2 f^2)."""
    s_in = 2 * sig_in ** 2 / fref * np.abs(H) ** 2
    s_osc = f0 * jit_osc ** 2 / (2 * math.pi ** 2 * f ** 2) * np.abs(1 - H) ** 2
    S = s_in + s_osc
    L = 10 * np.log10(S * (2 * math.pi * f0) ** 2 / 2)
    m = (f >= f_lo) & (f <= f_hi)
    return L, math.sqrt(np.trapezoid(S[m], f[m]))


def lines_near(lines, expected, tol):
    """For each expected frequency, the strongest detected line within tol (Hz) or None."""
    out = []
    for fe in expected:
        c = [(fl, p) for fl, p in lines if abs(fl - fe) <= tol]
        out.append(max(c, key=lambda t: t[1]) if c else None)
    return out


def settle(g, k0=0, frac=0.01, smooth=25):
    """Sample index at which g, after a running mean over `smooth` samples (the sign-LMS ripple), stays within
    frac of its total move from its final value (mean of the last 10 %)."""
    g = np.asarray(g[k0:], float)
    if smooth > 1 and len(g) > 4 * smooth:
        g = np.convolve(g, np.ones(smooth) / smooth, mode="valid")
    gf = np.mean(g[-len(g) // 10:])
    out = np.nonzero(np.abs(g - gf) > frac * abs(gf - g[0]) + 1e-12)[0]
    return (k0 + out[-1] + 1 if len(out) else k0), gf
