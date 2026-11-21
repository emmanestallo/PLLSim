"""Study of the slope sampling PD (blocks/slope_spd.py) on the fractional-N reference-sampling design.

    python3 docs/slope_spd_study.py characteristic   # the characteristics over one period (no simulation)
    python3 docs/slope_spd_study.py noise            # ramp noise vs capacitance and vs t_res
    python3 docs/slope_spd_study.py pullin           # acquisition from a frequency offset
    python3 docs/slope_spd_study.py all

Reference design: examples/rspll_frac.json (fref 150 MHz, N = 43.002, DTC with LMS, loop fc = 3.1 MHz). The sine PD
(amp 0.5 V) has the small-signal gain 2 pi fref * amp = 0.4712 V/ns at its lock point. Every slope variant here is
sized for the same slope K = 0.4712 V/ns where its sample equals the lock level gm.vref = 0.5 V, so the loop gain,
bandwidth and phase margin are those of the sine example and only the detector differs. The ramp is an RC charging
toward vdd = 1 V, so tau = r cs = (vdd - vref) / K = 1.061 ns at any cs. The LMS takes its sign from the slope PD's
comparator (spd.e); the BBPD of the sine example is removed. For comparison the noise figure also draws, by hand, a
current source of the same slope (kT/cs (1 + 4 gamma dV / V_eff), gamma = 1, V_eff = 0.2 V, dV = K t_res).

Figures go to docs/slope_spd/, numbers to docs/slope_spd/results.json (read by docs/PLLSim_guide.md).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "slope_spd"
sys.path.insert(0, str(ROOT))

from pllsim import load_library, load_diagram, run  # noqa: E402
from pllsim.report import analyze, DETERMINISTIC  # noqa: E402
from pllsim.linear import from_diagram, slope_lock  # noqa: E402


def cap_workers(n=3):
    """pllsim.report starts os.cpu_count() component workers; keep memory low with fewer."""
    os.cpu_count = lambda: n


FREF = 150e6
T = 1 / FREF
K = 2 * math.pi * FREF * 0.5                     # V/s: the sine PD's gain at amp = 0.5 V
VREF = 0.5                                       # lock level (gm.vref)
VDD = 1.0                                        # the rail the resistor charges toward
TAU = (VDD - VREF) / K                           # r cs: 1.061 ns for the slope K at VREF
VEFF = 0.2                                       # overdrive of the hand-drawn current source (comparison only)
F_TARGET = (43 + 131 / 65536) * FREF             # 43.002 rounded to the 16-bit DSM: 6450.2998 MHz
# converged LMS coefficients of examples/rspll_frac.json (3 M cycles, g1 = 1.9013, gdc = -0.3801)
LMS_FROZEN = {"g1_0": 1.9013, "gdc_0": -0.3801, "mu1": 0.0, "mudc": 0.0, "start": 0}


def lib():
    lib_, errors = load_library(ROOT / "blocks")
    assert not errors, errors
    return lib_


def slope_params(cs=1e-12, t_res=None, v0=0.25, **kw):
    """slope_spd parameters with slope K at the lock level VREF on the sampling capacitor cs (r = TAU / cs, charging
    toward VDD); t_res (s), if given, sets v0 = VDD - (VDD - VREF) exp(t_res / TAU)."""
    p = {"r": TAU / cs, "cs": cs, "ch": 0.0, "v0": VDD - (VDD - VREF) * math.exp(t_res / TAU) if t_res is not None else v0,
         "vdd": VDD, "vth": VREF, "temp": 300.0}
    p.update(kw)
    return p


def base(kind, cycles=1_000_000, pn=100_000, freeze=True, gm_imax=None, **pd):
    """The rspll_frac diagram with the PD of the given kind: 'sine', or 'slope' with slope_params(**pd).

    freeze: preset the converged LMS coefficients and stop adapting, so the sweeps measure the PD and not the
    calibration. With the slope PD the LMS sign is the PD's comparator (spd.e) and the BBPD is removed.
    gm_imax: limit of the gm stage's current (A), to make acquisition slow enough to slip cycles.
    """
    d = load_diagram(ROOT / "examples" / "rspll_frac.json")
    d["sim"].update(cycles=cycles, pn_cycles=pn)
    if freeze:
        next(b for b in d["blocks"] if b["id"] == "lms1")["params"].update(LMS_FROZEN)
    if kind == "slope":
        spd = next(b for b in d["blocks"] if b["id"] == "spd")
        spd["type"], spd["params"] = "slope_spd", slope_params(**pd)
        next(b for b in d["blocks"] if b["id"] == "gm")["params"]["vref"] = VREF
        d["blocks"] = [b for b in d["blocks"] if b["id"] != "bbpd1"]
        d["wires"] = [w for w in d["wires"] if "bbpd1" not in (w["src"][0], w["dst"][0])]
        d["wires"].append({"src": ["spd", "e"], "dst": ["lms1", "e"]})
    if gm_imax is not None:
        next(b for b in d["blocks"] if b["id"] == "gm")["params"]["imax"] = gm_imax
    return d


# ------------------------------------------------------------------------------ characteristic
CHAR = [("sine", {}, "sine, amp 0.5 V", "#1f77b4", "-"),
        ("slope", {}, "slope: RC ramp, vdd + (v0 - vdd) exp(-(div - ref)/(r cs))", "#d62728", "-")]


def characteristic(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    from pllsim.engine import Sim, block_params
    L = lib()
    dts = np.linspace(-T / 2, T, 3001)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = {}
    for kind, kw, lab, col, ls in CHAR:
        d = base(kind, **kw)
        spd = next(b for b in d["blocks"] if b["id"] == "spd")
        typ = L[spd["type"]]
        b = SimpleNamespace(**block_params(typ, spd["params"]))
        b.sim = Sim(fref=FREF, cycles=1, seed=1, pn_cycles=1)
        for k_, off in typ.noise.items():                   # every noise source of this PD type off
            setattr(b, k_, off)
        typ.reset(b)
        ref = 1000 * T
        v = np.array([typ.step(b, ref, ref + t) for t in dts])
        v = v[:, 0] if v.ndim == 2 else v
        t_lock = 0.0 if kind == "sine" else slope_lock(block_params(typ, spd["params"]), VREF)["t_res"]
        rows[lab] = dict(t_res_ns=t_lock * 1e9, params={k: v_ for k, v_ in spd["params"].items()})
        for a in ax:
            a.plot(dts * 1e9, v, color=col, ls=ls, lw=1.6, label=lab)
            a.plot([t_lock * 1e9], [VREF], "o", color=col, ms=4)
    ax[0].set_xlim(-T / 2 * 1e9, T * 1e9)
    ax[1].set_xlim(-0.3, 1.6)
    ax[1].set_ylim(0.1, 1.05)
    for a in ax:
        a.axhline(VREF, color="0.6", lw=0.8, ls=":")
        a.axvline(0, color="0.7", lw=0.8)
        a.set_xlabel("divider edge after the (DTC) reference edge,  t_div - t_ref (ns)")
        a.set_ylabel("sampled voltage (V)")
        a.grid(True, alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("one and a half reference periods (dots: lock points, sample = gm.vref = 0.5 V)", fontsize=9)
    ax[1].set_title("near lock: same slope 0.471 V/ns at 0.5 V; the slope PDs lock t_res late", fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "characteristic.png", dpi=130)
    plt.close(fig)
    results["characteristic"] = rows
    for lab, r in rows.items():
        print(f"  {lab:34s} t_res {r['t_res_ns']:.4f} ns")
    print(OUT / "characteristic.png")


# ------------------------------------------------------------------------------ noise
def edge_nets(parts, fmin=1e4, fmax=1e8):
    """Net jitter (s) of every single-source run, by subtracting the no-noise run edge by edge.

    The loop is linear (with the LMS frozen; when it adapts the subtraction is approximate), so the deterministic
    sequence is the same in every run and t_source - t_no_noise is the source's own edge deviation; its jitter is
    the source's contribution. Subtracting in power, sqrt(run^2 - no_noise^2), would leave the cross term
    2 <deterministic, source>.
    """
    from pllsim.analysis import phase_noise
    det = next(p for p in parts if p[0] == DETERMINISTIC)
    e_det = det[4]
    n = len(e_det)
    Tv = (e_det[-1] - e_det[0]) / (n - 1)
    out = {}
    for label, _, _, jit, e in parts:
        if label == DETERMINISTIC:
            out[label] = jit
            continue
        t = e_det[0] + np.arange(n) * Tv + (e - e_det)
        out[label] = phase_noise(t, fmin, fmax)[2]
    return out


def linear_ramp(d, L, fmin=1e4, fmax=1e8):
    """{source: jitter (s)} of the linear model over fmin..fmax, and the loop's fc, PM."""
    m = from_diagram(d, L)
    f = np.geomspace(fmin, fmax, 3000)
    parts = m.contributions(f)
    out = {k: m.jitter(v, f) for k, v in parts.items()}
    out["fc"], out["pm"] = m.metrics()
    return out


def timestamp_ramp(d, L):
    """Timestamp model of one diagram: net jitter of each PD source, and the total."""
    from pllsim.report import components
    r = run(d, L)
    parts = components(d, L, parallel=True, edges=True)
    rep = analyze(r, d, L, parts=parts)
    nets = edge_nets(parts, float(d["sim"].get("fmin", 1e4)), float(d["sim"].get("fmax", 1e8)))
    get = lambda k: nets.get(k, 0.0) * 1e15
    return dict(resistor_fs=get("spd.res only"), reset_fs=get("spd.rst only"), sampler_fs=get("spd.ktc only"),
                ref_fs=get("ref.pn_dbc only"), vco_fs=get("vco1.jitter only"), det_fs=nets[DETERMINISTIC] * 1e15,
                total_fs=rep["jit"] * 1e15)


def sweep_noise(results):
    L = lib()
    fs = 1e15
    tres0 = TAU * math.log((VDD - 0.25) / (VDD - VREF))     # v0 = 0.25 V: t_res = 0.430 ns
    one = lambda lr: {"resistor_fs": lr["ramp resistor"] * fs, "reset_fs": lr["ramp reset"] * fs,
                      "ramp_fs": math.hypot(lr["ramp resistor"], lr["ramp reset"]) * fs}
    rows = []
    print(f"linear model: ramp jitter vs sampling capacitance, K = {K / 1e9:.4f} V/ns at {VREF} V, tau = {TAU * 1e9:.3f} ns, "
          f"t_res = {tres0 * 1e9:.3f} ns")
    for c in np.geomspace(0.25e-12, 4e-12, 9):
        r = {"c_pf": c * 1e12, "r_ohm": TAU / c, "rc": one(linear_ramp(base("slope", cs=c, t_res=tres0), L))}
        rows.append(r)
        print(f"  cs {c * 1e12:5.2f} pF (r = {r['r_ohm']:7.1f} ohm): resistor {r['rc']['resistor_fs']:6.1f} reset "
              f"{r['rc']['reset_fs']:5.1f} ramp {r['rc']['ramp_fs']:6.1f} fs")
    results["noise_vs_c"] = rows
    rows = []
    print("linear model: ramp jitter vs t_res at cs = 1 pF (start levels v0 >= 0 V: t_res up to tau ln 2 = 0.735 ns)")
    for tres in np.geomspace(0.05e-9, 0.7e-9, 9):
        r = {"t_res_ns": tres * 1e9, "rc": one(linear_ramp(base("slope", cs=1e-12, t_res=tres), L))}
        rows.append(r)
        print(f"  t_res {tres * 1e9:5.3f} ns: resistor {r['rc']['resistor_fs']:6.1f} reset {r['rc']['reset_fs']:5.1f}"
              f" ramp {r['rc']['ramp_fs']:6.1f} fs")
    results["noise_vs_tres"] = rows
    spots = []
    print("timestamp model spot checks (1 M cycles, LMS frozen, nets of the deterministic part)")
    for lab, kw in ((f"1 pF, t_res {tres0 * 1e9:.2f} ns", dict(cs=1e-12, t_res=tres0)),
                    ("1 pF, t_res 0.1 ns", dict(cs=1e-12, t_res=0.1e-9)),
                    (f"0.25 pF, t_res {tres0 * 1e9:.2f} ns", dict(cs=0.25e-12, t_res=tres0))):
        d = base("slope", **kw)
        lr = linear_ramp(d, L)
        ts = timestamp_ramp(d, L)
        s = dict(label=lab, **kw, linear_resistor_fs=lr["ramp resistor"] * fs, linear_reset_fs=lr["ramp reset"] * fs,
                 fc_mhz=lr["fc"] / 1e6, pm_deg=lr["pm"], **ts)
        spots.append(s)
        print(f"  {lab:24s} resistor {ts['resistor_fs']:6.1f} (lin {s['linear_resistor_fs']:6.1f})  reset {ts['reset_fs']:5.1f}"
              f" (lin {s['linear_reset_fs']:5.1f}) fs   total {ts['total_fs']:6.1f} fs")
    results["noise_spots"] = spots
    figure_noise(results)


def figure_noise(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    col, grey = "#d62728", "0.55"
    tres0 = TAU * math.log((VDD - 0.25) / (VDD - VREF))
    r = results["noise_vs_c"]
    c = np.array([x["c_pf"] for x in r])
    ax[0].loglog(c, [x["rc"]["resistor_fs"] for x in r], "-", color=col, lw=1.4, label="RC ramp: resistor")
    ax[0].loglog(c, [x["rc"]["reset_fs"] for x in r], "--", color=col, lw=1.2, label="RC ramp: reset kT/cs, decayed")
    ramp_c = np.array([x["rc"]["ramp_fs"] for x in r])
    ax[0].loglog(c, ramp_c, ":", color=col, lw=2.6, zorder=4, label="RC ramp: both (= kT/cs)")
    ax[0].loglog(c, ramp_c * math.sqrt(1 + 4 * K * tres0 / VEFF), "-", color=grey, lw=1.0,
                 label="current source, same slope (hand)")
    r = results["noise_vs_tres"]
    t = np.array([x["t_res_ns"] for x in r])
    ax[1].loglog(t, [x["rc"]["resistor_fs"] for x in r], "-", color=col, lw=1.4, label="RC ramp: resistor")
    ax[1].loglog(t, [x["rc"]["reset_fs"] for x in r], "--", color=col, lw=1.2, label="RC ramp: reset kT/cs, decayed")
    ramp_t = np.array([x["rc"]["ramp_fs"] for x in r])
    ax[1].loglog(t, ramp_t, ":", color=col, lw=2.6, zorder=4, label="RC ramp: both (= kT/cs)")
    ax[1].loglog(t, ramp_t * np.sqrt(1 + 4 * K * t * 1e-9 / VEFF), "-", color=grey, lw=1.0,
                 label="current source, same slope (hand)")
    for s in results.get("noise_spots", []):
        a, x = (ax[0], s["cs"] * 1e12) if abs(s["t_res"] - tres0) < 1e-15 else (ax[1], s["t_res"] * 1e9)
        a.loglog([x], [s["resistor_fs"]], "o", color=col, mfc="none", ms=7)
        a.loglog([x], [s["reset_fs"]], "s", color=col, mfc="none", ms=6)
        if a is ax[0] and s["cs"] == 1e-12:
            ax[1].loglog([s["t_res"] * 1e9], [s["resistor_fs"]], "o", color=col, mfc="none", ms=7)
            ax[1].loglog([s["t_res"] * 1e9], [s["reset_fs"]], "s", color=col, mfc="none", ms=6)
    ax[0].set_xlabel(f"sampling capacitance cs (pF), slope fixed at 0.471 V/ns at 0.5 V, t_res = {tres0 * 1e9:.2f} ns")
    ax[1].set_xlabel("t_res: on-time at lock (ns), cs = 1 pF, slope fixed")
    for a in ax:
        a.set_ylabel("jitter, 10 kHz – 100 MHz (fs)")
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=7.5)
    ax[0].set_title("lines: linear model; circles/squares: timestamp model (resistor/reset)", fontsize=9)
    ax[1].set_title("the reset decays as the resistor's noise builds up: the sum stays kT/cs", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "noise_sweeps.png", dpi=130)
    plt.close(fig)
    print(OUT / "noise_sweeps.png")


# ------------------------------------------------------------------------------ pull-in
def pull_one(args):
    """Worker: one acquisition run; returns the control voltage of every cycle."""
    kind, kw, off, cycles = args
    L = lib()
    d = base(kind, cycles=cycles, pn=50_000, **kw)
    next(b for b in d["blocks"] if b["id"] == "vco1")["params"]["f0"] = F_TARGET + off
    return run(d, L).signals["loop_filter1.v"]


VARIANTS = [("sine", {}, "sine"),
            ("slope", {}, "slope")]


def pullin(results, cycles=400_000, variants=None, key="pullin"):
    """Acquisition from a VCO free-running frequency offset (LMS frozen at its converged values).

    The locked control voltage is v0 - offset / KVCO, so each run is judged against its own expected value.
    The control voltage is averaged over 20 cycles (0.13 us); lock = the first cycle after which that average
    stays within 5 mV (500 kHz of VCO frequency at 100 MHz/V) of the expected value for the rest of the run. The
    VCO has no tuning limit in the model, so offsets beyond a real tuning range test the detector, not a chip.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    kvco = 100e6
    variants = variants or VARIANTS
    offsets = [-160e6, -80e6, -40e6, -20e6, -10e6, -5e6, 5e6, 10e6, 20e6, 40e6, 80e6, 160e6]
    jobs = [(k, kw, o, cycles) for k, kw, _ in variants for o in offsets]
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as ex:
        out = list(ex.map(pull_one, jobs))
    table = {}
    for (kind, kw, off, _), v in zip(jobs, out):
        name = next(n for k, w, n in variants if k == kind and w == kw)
        v_exp = 0.5 - off / kvco
        vs = np.convolve(v, np.ones(20) / 20, "valid")
        bad = np.nonzero(~(np.abs(vs - v_exp) < 5e-3))[0]
        idx = (int(bad[-1]) + 1 if len(bad) else 0) + 10            # centre of the averaging window
        locked = bool(len(bad) == 0 or bad[-1] < len(vs) - 20000) and bool(np.all(np.isfinite(v)))
        table.setdefault(name, []).append(dict(offset_mhz=off / 1e6, locked=locked, lock_cycle=idx if locked else None,
                                               lock_us=idx / FREF * 1e6 if locked else None,
                                               v_end=float(np.mean(v[-20000:])), v_expected=v_exp))
    results[key] = table
    for name, rows in table.items():
        print(f"{name:28s}", "  ".join(f"{r['offset_mhz']:+.0f}: " + (f"{r['lock_us']:.2f}us" if r["locked"] else
              f"NO LOCK (v_end {r['v_end']:.3g} vs {r['v_expected']:.3f})") for r in rows))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    cap_workers(3)
    OUT.mkdir(parents=True, exist_ok=True)
    rpath = OUT / "results.json"
    results = {} if what == "all" else (json.loads(rpath.read_text()) if rpath.exists() else {})
    if what in ("characteristic", "all"):
        characteristic(results)
        rpath.write_text(json.dumps(results, indent=1))
    if what in ("noise", "all"):
        sweep_noise(results)
        rpath.write_text(json.dumps(results, indent=1))
    if what in ("pullin", "all"):
        pullin(results)
        rpath.write_text(json.dumps(results, indent=1))
    if what in ("noisefig",):
        figure_noise(results)


if __name__ == "__main__":
    main()
