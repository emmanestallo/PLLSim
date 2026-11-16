"""Phase noise, jitter and spectra (port of PN_dBc.m / calculateJitter.m).

All spectra use Welch's method like MATLAB's pwelch default (8 segments, 50 % overlap,
one-sided density), but with a Hann window: Hamming's sidelobes barely decay, so steeply
shaped noise (delta-sigma) leaks ~40 dB into the low-offset bins. Set WINDOW = "hamming"
to reproduce pwelch exactly.
"""
import numpy as np
from scipy.signal import welch, detrend

WINDOW = "hann"


def phase_noise(edges, fmin=10e3, fmax=100e6):
    """Edge times (s) -> (f, L in dBc/Hz, rms jitter in s, carrier in Hz).

    Same steps as PN_dBc.m: phase deviation from the mean period, linear detrend, Welch
    PSD (8 segments, 50 % overlap; see WINDOW), L(f) = PSD / 2, and
    jitter = sqrt(2 * integral of L) / (2 pi f0) between fmin and fmax.
    """
    t = np.asarray(edges, float)
    t = t - t[0]
    k = np.arange(len(t))
    tnom = np.polyfit(k, t, 1)[0]          # mean period
    fs = 1.0 / tnom
    phi = detrend(2 * np.pi * fs * (t - k * tnom), type="linear")
    f, psd = _welch(phi, fs)
    L = 10 * np.log10(psd / 2 + 1e-300)
    m = (f >= fmin) & (f <= fmax)
    f, L = f[m], L[m]
    jitter = np.sqrt(2 * np.trapezoid(10 ** (L / 10), f)) / (2 * np.pi * fs) if len(f) > 1 else np.nan
    return f, L, jitter, fs



def welch_segment(n):
    """(nperseg, nfft) that the spectra here use for a record of n samples: about 8 segments
    (n / 4.5) at 50 % overlap, zero-padded to a power of two. The resolution, the Hann window's
    noise bandwidth (1.5 fs / nperseg) and its main lobe (+-2 fs / nperseg) follow from nperseg."""
    seg = max(256, min(n, int(n / 4.5)))
    return seg, 1 << (seg - 1).bit_length()


def _welch(x, fs):
    seg, nfft = welch_segment(len(x))
    return welch(x, fs=fs, window=WINDOW, nperseg=seg, noverlap=seg // 2,
                 nfft=nfft, detrend=False, return_onesided=True, scaling="density")


def edge_phase_noise(t, tref, fmin=0.0, fmax=np.inf):
    """Edges that should sit at k*tref (one per reference cycle) -> (f, L dBc/Hz, jitter s).

    The phase is taken at the edge's own rate, fref. A divider edge reads N^2 (20 log N)
    lower than the oscillator in band; this is the same noise seen at the PD.
    """
    t = np.asarray(t, float)
    k = np.arange(len(t))
    phi = detrend(2 * np.pi / tref * (t - k * tref), type="linear")
    f, psd = _welch(phi, 1 / tref)
    m = (f > 0) & (f >= fmin) & (f <= fmax)
    f, psd = f[m], psd[m] / 2
    jitter = np.sqrt(2 * np.trapezoid(psd, f)) * tref / (2 * np.pi) if len(f) > 1 else np.nan
    return f, 10 * np.log10(psd + 1e-300), jitter


def signal_spectrum(x, fs, fmin=0.0, fmax=np.inf):
    """Samples at fs -> (f, PSD in dB/Hz, rms in the band). The mean and slope are removed."""
    x = detrend(np.asarray(x, float), type="linear")
    f, psd = _welch(x, fs)
    m = (f > 0) & (f >= fmin) & (f <= fmax)
    f, psd = f[m], psd[m]
    rms = np.sqrt(np.trapezoid(psd, f)) if len(f) > 1 else np.nan
    return f, 10 * np.log10(psd + 1e-300), rms
