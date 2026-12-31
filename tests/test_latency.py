"""Checks of the output latency of the digital loop filter (blocks/dlf.py, latency) in a first-order bang-bang PLL.

The loop is that of validation/v4_tertinek.py: fref = 150 MHz, N = 43, f0 = 6.45 GHz, kdco = 1e9 / 2^20 Hz/LSB,
beta = 32, alpha = 0, gear shifting off (dlf.terr unconnected), reference and detector noise off. The time error
dt = bbpd.terr = t_div - t_ref is recorded every cycle (validation/blocks/tap.py). The decision taken at edge k sets
the period that follows it, so with a latency of D cycles

    dt[k+1] = dt[k] + N / (f0 + kdco code[k-D]) - T_ref,    code[k] = +-beta, the sign of dt[k];  code = 0 before.

One decision moves dt by K+ = N/f0 - N/(f0 + fb) or K- = N/(f0 - fb) - N/f0, fb = kdco beta; K is their mean. Without
noise dt settles to an orbit of 2 (2D + 1) cycles: the decision keeps its sign for 2D + 1 cycles, the peak to peak is
(2D + 1) K, and the rms about the mean is K sqrt((4 D^2 + 4 D + 3) / 12). K- - K+ (1e-5 K) makes the orbit drift slowly.

1. Noise off, D = 0, 1, 2, 3, 20 000 cycles: dt follows the recurrence, evaluated here from the first recorded sample,
   within 1e-3 K at every cycle. The loop's own start, dt[0] = 0, gives an orbit with samples within 1e-5 K of
   zero, where rounding could decide the sign, so the reference edges are shifted by -0.3 K (tests/blocks/ref_step.py):
   dt[0] = 0.3 K. The smallest |dt| is printed.
2. The same runs: every run of equal decisions after the start has length 2D + 1; over 20 periods the peak to peak and
   the rms about the mean are the closed forms within 0.1 %.
3. latency = 0 and latency absent from the diagram give identical arrays (oscillator jitter on).
4. Oscillator period jitter 2 fs, D = 0, 1, 2, 1 000 000 cycles after 20 000 discarded: the rms of dt agrees with the
   recurrence evaluated here with a Gaussian term of sqrt(N) 2 fs per cycle (independent seed), within 4 combined
   standard errors (batch means, 20 batches) or 0.3 %, whichever is larger.
5. The block alone, alpha on, both gears used, random decisions: the code with latency D is the code without it, D
   cycles later and 0 before; latency = -1 and 0.5 stop the run with an error, 2.0 is accepted.

    python3 tests/test_latency.py             (about 10 seconds; one simulation at a time)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import SimError, load_block_file, load_library, run  # noqa: E402

LIB, _ = load_library(ROOT / "blocks")
LIB["tap"] = load_block_file(ROOT / "validation" / "blocks" / "tap.py")
LIB["ref_step"] = load_block_file(ROOT / "tests" / "blocks" / "ref_step.py")

FREF, N, BETA = 150e6, 43, 32.0
TREF, F0, KDCO = 1 / FREF, N * FREF, 1e9 / 2 ** 20
SDCO = 2e-15                                    # oscillator period jitter (s rms)
SIG = math.sqrt(N) * SDCO                       # accumulated over one reference cycle
FB = KDCO * BETA
K = (N * FB / (F0 * (F0 + FB)) + N * FB / (F0 * (F0 - FB))) / 2       # (K+ + K-) / 2
CYCLES, WARM, LONG, BATCHES = 20_000, 20_000, 1_000_000, 20

ok = True


def ck(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'}  {name}{'   ' + detail if detail else ''}", flush=True)


def loop(cycles, latency=None, jitter=0.0, start=None, seed=1):
    """The first-order bang-bang loop; latency None leaves the parameter out, start sets dt[0] (s)."""
    dlf = {"alpha": 0.0, "beta": BETA, "bits": 20, "frac": 0}
    if latency is not None:
        dlf["latency"] = latency
    ref = ("reference", {"pn_dbc": -400}) if start is None else ("ref_step", {"delta": -start, "k0": 0})
    blocks = [("ref", *ref), ("bbpd", "bbpd", {"sigma": 0.0}), ("dlf", "dlf", dlf),
              ("dco", "dco", {"f0": F0, "kdco": KDCO, "jitter": jitter}), ("div", "divider", {}), ("tap", "tap", {})]
    wires = ["ref.t bbpd.ref", "div.div bbpd.div", "bbpd.e dlf.e", "dlf.code dco.code", "dco.clk div.clk",
             "bbpd.terr tap.t"]
    return {"sim": {"fref": FREF, "cycles": cycles, "seed": seed, "pn_cycles": 1000},
            "blocks": [{"id": i, "type": t, "params": p} for i, t, p in blocks],
            "wires": [dict(zip(("src", "dst"), (e.split(".") for e in w.split()))) for w in wires]}


def recurrence(D, x, n, sigma=0.0, seed=0):
    """dt[0..n-1] from dt[0] = x, evaluated directly."""
    w = (np.random.default_rng(seed).standard_normal(n) * sigma).tolist() if sigma else [0.0] * n
    step = {c: N / (F0 + KDCO * c) - TREF for c in (-BETA, 0.0, BETA)}
    codes, out = [0.0] * D, np.empty(n)         # codes[k] is applied in cycle k
    for k in range(n):
        out[k] = x
        codes.append(BETA if x >= 0 else -BETA)
        x += step[codes[k]] + w[k]
    return out


def rms_batches(x):
    """rms and its standard error from batch means."""
    ms = np.mean(x.reshape(BATCHES, -1) ** 2, axis=1)
    rms = math.sqrt(ms.mean())
    return rms, ms.std(ddof=1) / math.sqrt(BATCHES) / (2 * rms)


def noise_free():
    for D in range(4):
        x = run(loop(CYCLES, D, start=0.3 * K), LIB).signals["tap.x"]
        err = np.abs(x - recurrence(D, x[0], CYCLES)).max() / K
        ck(f"1. D = {D}: recurrence, {CYCLES} cycles", err <= 1e-3,
           f"dt[0] {x[0] / K:.4f} K, largest difference {err:.1e} K, smallest |dt| {np.abs(x).min() / K:.4f} K")
        flips = np.flatnonzero(np.diff(x >= 0)) + 1
        lengths = np.diff(flips)
        ck(f"2. D = {D}: run length of the decision", len(lengths) > 0 and np.all(lengths == 2 * D + 1),
           f"{sorted(set(lengths.tolist()))} in {len(lengths)} runs, expected {2 * D + 1}")
        y = x[flips[1]:flips[1] + 20 * 2 * (2 * D + 1)] / K
        for what, got, want in (("peak to peak", np.ptp(y), 2 * D + 1),
                                ("rms about the mean", y.std(), math.sqrt((4 * D * D + 4 * D + 3) / 12))):
            ck(f"2. D = {D}: {what}", abs(got / want - 1) <= 1e-3,
               f"{got:.5f} K, expected {want:.5f} K ({(got / want - 1) * 100:+.3f} %)")


def default():
    a, b = run(loop(CYCLES, 0, SDCO), LIB), run(loop(CYCLES, None, SDCO), LIB)
    same = all(np.array_equal(u[key], v[key])
               for u, v in ((a.signals, b.signals), (a.times, b.times), (a.edges, b.edges)) for key in u)
    ck("3. latency = 0 against the parameter left out: identical signals, time wires and edges", same)


def noisy():
    for D in range(3):
        m, em = rms_batches(run(loop(WARM + LONG, D, SDCO, seed=11 + D), LIB).signals["tap.x"][WARM:])
        p, ep = rms_batches(recurrence(D, 0.0, WARM + LONG, SIG, seed=101 + D)[WARM:])
        tol = max(4 * math.hypot(em, ep), 3e-3 * p)
        ck(f"4. D = {D}: rms with {SDCO * 1e15:.0f} fs oscillator jitter", abs(m - p) <= tol,
           f"{m * 1e15:.3f} +- {em * 1e15:.3f} fs, recurrence {p * 1e15:.3f} +- {ep * 1e15:.3f} fs "
           f"({(m / p - 1) * 100:+.2f} %, tolerance {tol / p * 100:.2f} %)")


def block_alone():
    typ, n = LIB["dlf"], 5000
    rng = np.random.default_rng(3)
    e, terr = np.where(rng.random(n) < 0.6, 1, -1).tolist(), (rng.standard_normal(n) * 150e-12).tolist()

    def codes(latency):
        b = SimpleNamespace(**dict(typ.params, latency=latency, frac=4))
        typ.reset(b)
        return [typ.step(b, *u) for u in zip(e, terr)]
    c0 = codes(0)
    ck("5. block alone: the code is delayed by D, 0 before", all(codes(D) == [0.0] * int(D) + c0[:n - int(D)]
                                                                for D in (1, 2.0, 7)), "D = 1, 2.0, 7")
    for bad in (-1, 0.5):
        try:
            run(loop(10, bad), LIB)
            msg = ""
        except SimError as err:
            msg = str(err)
        ck(f"5. latency = {bad} is rejected", "latency" in msg, msg)


def main():
    print(f"K = {K * 1e15:.5f} fs, sigma = {SIG * 1e15:.3f} fs per cycle, K / sigma = {K / SIG:.3f}")
    noise_free()
    default()
    noisy()
    block_alone()
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
