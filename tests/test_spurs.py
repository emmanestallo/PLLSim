"""The report's spur finder (pllsim.report.find_spurs) on synthetic oscillator edges of known content: white phase
noise plus sinusoidal phase modulation, through the same spectrum as a run (pllsim.analysis.phase_noise).

1. One tone of -66 dBc at 400.563 kHz on a white floor far below it (84 dB under the line's peak density), at the
   record lengths of a 75 k- and a 150 k-cycle window at 8 GHz (resolution 12 kHz and 6 kHz): exactly one entry, at
   the tone (within one resolution width) and within 0.1 dB of -66 dBc. Before the fix the first case also listed
   a line of -69 dBc at 442.5 kHz: the peak search of a sidelobe candidate walked back onto the tone's skirt and
   summed the bins the two windows shared.
2. Two separate lines: (400.563 kHz, -66 dBc) with (801.1 kHz, -72 dBc), with (480 kHz, -75 dBc) and with
   (450 kHz, -75 dBc) (8 resolution widths apart at 6 kHz): both listed, each within 0.1 dB.
3. A tone on a floor only 20 dB under it (the study's in-band case): one entry within 0.5 dB.

    python3 tests/test_spurs.py            (about a minute; one record at a time)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim.analysis import phase_noise, welch_segment  # noqa: E402
from pllsim.report import find_spurs  # noqa: E402

F0 = 8.0004e9
FAIL = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAIL.append(name)


def spurs(n, sphi, tones, seed=7):
    """find_spurs of n oscillator edges with white phase noise sphi (rad rms per edge) and tones [(f, dBc)]."""
    k = np.arange(n)
    ph = np.random.default_rng(seed).standard_normal(n) * sphi
    for ft, dbc in tones:
        ph += 2 * 10 ** (dbc / 20) * np.sin(2 * np.pi * ft * k / F0 + 0.7)     # SSB power (beta / 2)^2
    f, L, _, fs = phase_noise(k / F0 + ph / (2 * np.pi * F0), 10e3, 100e6)
    seg, _ = welch_segment(n)
    return find_spurs(f, L, fs / seg), fs / seg


def txt(sp):
    return ", ".join(f"{s[0] / 1e3:.1f} kHz {s[1]:.2f} dBc" for s in sp) or "none"


def match(sp, tones, res, tol):
    """Every tone has exactly one entry within one resolution width, with its dBc within tol; no other entry."""
    if len(sp) != len(tones):
        return False
    for ft, dbc in tones:
        near = [s for s in sp if abs(s[0] - ft) <= res]
        if len(near) != 1 or abs(near[0][1] - dbc) > tol:
            return False
    return True


def main():
    tone = (400.563e3, -66.0)
    for n in (3_000_000, 6_000_300):
        sp, res = spurs(n, 2e-5, [tone])
        floor = 10 * math.log10(2e-5 ** 2 / F0)
        peak = tone[1] - 10 * math.log10(1.5 * res)
        check(f"1 one tone, floor {peak - floor:.0f} dB under its peak density (res {res / 1e3:.0f} kHz)",
              match(sp, [tone], res, 0.1), txt(sp))
    for other in ((801.1e3, -72.0), (480e3, -75.0), (450e3, -75.0)):
        sp, res = spurs(6_000_300, 2e-5, [tone, other])
        check(f"2 two lines, {tone[0] / 1e3:.1f} and {other[0] / 1e3:.1f} kHz (res {res / 1e3:.0f} kHz)",
              match(sp, [tone, other], res, 0.1), txt(sp))
    # in-band case: floor about 20 dB under the line's peak density
    sp, res = spurs(6_000_300, math.sqrt(10 ** (-125 / 10) * F0), [tone])
    check("3 one tone, floor 20 dB under its peak density", match(sp, [tone], res, 0.5), txt(sp))
    print("all passed" if not FAIL else f"{len(FAIL)} failed: {', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
