"""Figures and numbers for docs/PLLSim_guide.md, all from examples/rspll_frac.json (the reference design) and
examples/rspll_frac_slope.json (the same loop with the slope PD). Output: docs/guide/*.png and docs/guide/results.json.

    python3 docs/make_guide_figures.py all            # everything (about 10 minutes)
    python3 docs/make_guide_figures.py run lms qn linear compare acq     # a subset
    QT_QPA_PLATFORM=offscreen python3 docs/make_guide_figures.py gui    # GUI screenshots (needs a display or offscreen Qt)

Nothing here edits the examples. Every number the guide quotes for the reference design comes from here.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "guide"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pllsim import load_library, load_diagram, run, phase_noise, only_noise  # noqa: E402
from pllsim.engine import block_params  # noqa: E402
from pllsim.report import analyze, save_figure, smooth, DETERMINISTIC  # noqa: E402
from pllsim.linear import from_diagram  # noqa: E402

FREF = 150e6
EX = ROOT / "examples"

import os  # noqa: E402
_cpu = os.cpu_count


def cap_workers(n=3):
    """Limit pllsim.report's component workers (it uses os.cpu_count()) so the 3 M-cycle runs stay under ~2 GB."""
    os.cpu_count = lambda: n


def lib():
    L, errors = load_library(ROOT / "blocks")
    assert not errors, errors
    return L


def load_results():
    p = OUT / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_results(res):
    (OUT / "results.json").write_text(json.dumps(res, indent=1))


def param(d, bid, key=None):
    p = next(b for b in d["blocks"] if b["id"] == bid)["params"]
    return p if key is None else p[key]


def set_param(d, bid, **kw):
    next(b for b in d["blocks"] if b["id"] == bid)["params"].update(kw)


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    return plt


# ------------------------------------------------------------------------------ full run + report
def full_run(res, name):
    """Run an example at its own settings with every component, save the report figure, keep the numbers."""
    L = lib()
    d = load_diagram(EX / f"{name}.json")
    t0 = time.time()
    r = run(d, L)
    secs = time.time() - t0
    from pllsim.report import components
    import slope_spd_study as S
    parts = components(d, L, parallel=True, edges=True)
    rep = analyze(r, d, L, parts=parts, name=name, secs=secs)
    save_figure(rep, OUT / f"{name}_pn.png")
    nets = S.edge_nets(parts, float(d["sim"].get("fmin", 1e4)), float(d["sim"].get("fmax", 1e8)))
    comps = {}
    for c in rep["comps"]:
        comps[c["label"]] = dict(raw_fs=c["raw_jit"] * 1e15, net_fs=nets[c["label"]] * 1e15)
    sig = {k: r.signals[k] for k in r.signals}
    out = dict(jitter_fs=rep["jit"] * 1e15, f0_ghz=rep["f0"] / 1e9, secs=secs, cycles=int(r.sim.n),
               components=comps, spurs=[dict(f_khz=f / 1e3, dbc=p, peak=pk) for f, p, pk in rep["spurs"]],
               linear_fs=rep["lin"]["jit_total"] * 1e15 if rep["lin"] else None,
               fc_mhz=rep["lin"]["fc"] / 1e6 if rep["lin"] else None, pm_deg=rep["lin"]["pm"] if rep["lin"] else None)
    for k in ("lms1.g1", "lms1.gdc"):
        if k in sig:
            out[k] = float(sig[k][-200_000:].mean())
    if "lms1.d" in sig and "dtc" in {b["id"] for b in d["blocks"]}:
        p = param(d, "dtc")
        x = p["gain"] * sig["lms1.d"][-500_000:] + p["offset"]
        out["dtc_x_min"], out["dtc_x_max"] = float(x.min()), float(x.max())
    res[name] = out
    print(name, f"{out['jitter_fs']:.1f} fs", f"fc {out['fc_mhz']:.3f} MHz PM {out['pm_deg']:.1f}", f"{secs:.0f} s run")
    return r, d, rep


# ------------------------------------------------------------------------------ LMS convergence and DTC range
def fig_lms(res):
    plt = mpl()
    L = lib()
    d = load_diagram(EX / "rspll_frac.json")
    r = run(d, L)
    n = r.sim.n
    k = np.arange(n)
    dec = slice(0, n, 500)
    p = param(d, "dtc")
    fsr, tvco = p["fsr"], 1 / (6.450299835e9)
    ideal_g1 = tvco / (p["gain"] * fsr)            # code units are VCO periods; x = gain * d + offset
    duty = param(d, "vco1", "duty")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(k[dec] / 1e6, r.signals["lms1.g1"][dec], color="#1f77b4", label="g1 (DTC gain)")
    ax[0].axhline(ideal_g1, color="#1f77b4", ls=":", lw=1, label=f"Tvco / (gain·fsr) = {ideal_g1:.3f}")
    ax[0].set_xlabel("reference cycles (millions)")
    ax[0].set_ylabel("g1")
    ax[0].legend(fontsize=8, loc="center right")
    ax2 = ax[0].twinx()
    ax2.plot(k[dec] / 1e6, r.signals["lms1.gdc"][dec], color="#d62728", label="gdc (duty-cycle term)")
    ax2.axhline((duty - 0.5) * ideal_g1, color="#d62728", ls=":", lw=1)
    ax2.set_ylabel("gdc", color="#d62728")
    ax2.grid(False)
    ax[0].set_title(f"LMS from g1 = 1, gdc = 0 (adapts from cycle {param(d, 'lms1', 'start'):,})", fontsize=9)
    x = p["gain"] * r.signals["lms1.d"][-500_000:] + p["offset"]
    ax[1].hist(x, bins=300, color="#2ca02c")
    ax[1].axvline(0, color="k", lw=1)
    ax[1].axvline(1, color="k", lw=1)
    ax[1].set_xlabel("DTC position x (full scales of the DTC)")
    ax[1].set_ylabel("cycles")
    ax[1].set_title(f"DTC range used: x = {x.min():.3f} … {x.max():.3f}  (physical 0 … 1, black lines)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "lms_convergence.png", dpi=130)
    plt.close(fig)
    out = res.setdefault("lms", {})
    out.update(g1_final=float(r.signals["lms1.g1"][-200_000:].mean()), gdc_final=float(r.signals["lms1.gdc"][-200_000:].mean()),
               g1_ideal=ideal_g1, gdc_ideal=(duty - 0.5) * ideal_g1, x_min=float(x.min()), x_max=float(x.max()),
               g1_at=[float(r.signals["lms1.g1"][i]) for i in (20_000, 100_000, 300_000, 1_000_000, 3_000_000 - 1)])
    print("lms", out)


# ------------------------------------------------------------------------------ quantization-noise cancellation
def fig_qn(res):
    """Time error at the phase detector with the DTC doing nothing, half calibrated, and calibrated; noise off."""
    plt = mpl()
    L = lib()
    base = load_diagram(EX / "rspll_frac.json")
    base["sim"].update(cycles=150_000, pn_cycles=100_000)
    cases = [("DTC code = 0 (no cancellation)", dict(mu1=0.0, mudc=0.0, g1_0=0.0, gdc_0=0.0)),
             ("g1 = 1.0, no duty term (uncalibrated)", dict(mu1=0.0, mudc=0.0, g1_0=1.0, gdc_0=0.0)),
             ("calibrated (g1 = 1.901, gdc = -0.380)", dict(mu1=0.0, mudc=0.0, g1_0=1.9013, gdc_0=-0.3801))]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    rows = []
    for (label, kw), col in zip(cases, ("#d62728", "#ff7f0e", "#2ca02c")):
        d = json.loads(json.dumps(base))
        set_param(d, "lms1", **kw)
        r = run(only_noise(d, L), L)                       # every random source off: the deterministic error
        td, dv = r.times["dtc.t_d"], r.times["divider1.div"]
        e = td[1:] - dv[:-1]                                # the PD reads the divider edge one cycle late
        e = e - e.mean()
        ax[0].plot(np.arange(300), e[2000:2300] * 1e12, color=col, lw=0.9, label=label)
        rows.append(dict(label=label, rms_fs=float(e.std() * 1e15), pp_fs=float((e.max() - e.min()) * 1e15)))
        print(f"  {label}: rms {e.std() * 1e12:.3f} ps, pp {(e.max() - e.min()) * 1e12:.3f} ps")
    ax[0].set_xlabel("reference cycle")
    ax[0].set_ylabel("PD time error t_dtc - t_div (ps)")
    ax[0].set_title("Time error at the sampler, noise off (300 cycles)", fontsize=9)
    ax[0].legend(fontsize=7.5, loc="upper right")
    ax[1].bar(range(3), [x["rms_fs"] for x in rows], color=("#d62728", "#ff7f0e", "#2ca02c"))
    ax[1].set_yscale("log")
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(["no cancellation", "uncalibrated", "calibrated"])
    for i, x in enumerate(rows):
        ax[1].text(i, x["rms_fs"] * 1.2, f"{x['rms_fs']:.0f} fs", ha="center", fontsize=8)
    ax[1].set_ylabel("rms time error at the PD (fs)")
    ax[1].set_title("What the sampler sees", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "qn_cancellation.png", dpi=130)
    plt.close(fig)
    res["qn"] = rows


# ------------------------------------------------------------------------------ linear model
def fig_linear(res):
    plt = mpl()
    L = lib()
    d = load_diagram(EX / "rspll_frac.json")
    m = from_diagram(d, L)
    fc, pm = m.metrics()
    f = np.geomspace(1e4, 0.499 * FREF, 600)
    Lg = m.loop_sd(f)
    G, H, S = m.transfer(f, "sd")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].semilogx(f, 20 * np.log10(np.abs(Lg)), color="#1f77b4")
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].axvline(fc, color="0.5", ls=":")
    ax[0].set_ylabel("|L(f)| (dB)")
    ax[0].set_xlabel("offset frequency (Hz)")
    ax[0].set_title(f"Loop gain: fc = {fc / 1e6:.2f} MHz", fontsize=9)
    ax[1].semilogx(f, 180 + np.degrees(np.unwrap(np.angle(Lg))) - 0, color="#d62728")
    ax[1].axhline(0, color="k", lw=0.7)
    ax[1].axvline(fc, color="0.5", ls=":")
    ax[1].set_ylabel("phase of L(f) + 180° (deg)")
    ax[1].set_xlabel("offset frequency (Hz)")
    ax[1].set_title(f"Phase margin {pm:.1f}°", fontsize=9)
    ax[2].semilogx(f, 20 * np.log10(np.abs(H)), label="|H| (reference, PD → output)", color="#ff7f0e")
    ax[2].semilogx(f, 20 * np.log10(np.abs(S)), label="|1 - H| (VCO → output)", color="#2ca02c")
    ax[2].axvline(fc, color="0.5", ls=":")
    ax[2].set_ylim(-60, 10)
    ax[2].set_xlabel("offset frequency (Hz)")
    ax[2].set_title("Noise transfer (sampled-data)", fontsize=9)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "linear_model.png", dpi=130)
    plt.close(fig)
    hpk = 20 * np.log10(np.abs(H)).max()
    res["linear"] = dict(fc_mhz=fc / 1e6, pm_deg=pm, h_peak_db=float(hpk), h_300k_db=float(20 * np.log10(abs(m.transfer(np.array([299.8e3]))[1][0]))))
    print("linear", res["linear"])


# ------------------------------------------------------------------------------ sine vs slope
def fig_compare(res):
    plt = mpl()
    out = {}
    reps = {}
    for name in ("rspll_frac", "rspll_frac_slope"):
        r, d, rep = full_run(res, name)
        reps[name] = rep
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for name, col, lab in (("rspll_frac", "#1f77b4", "sine PD (rspll_frac)"), ("rspll_frac_slope", "#d62728", "slope PD (rspll_frac_slope)")):
        rep = reps[name]
        f, Ls = smooth(rep["f"], rep["L"], 300)
        ax[0].semilogx(f, Ls, color=col, lw=1.3, label=f"{lab}: {rep['jit'] * 1e15:.1f} fs")
    ax[0].set_xlabel("offset frequency (Hz)")
    ax[0].set_ylabel("L(f) at the VCO (dBc/Hz), smoothed")
    ax[0].set_ylim(-170, -105)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Total phase noise, equal small-signal PD gain", fontsize=9)
    labels = ["reference", "VCO", "hold kT/C\n(sine: 10 pF)", "ramp current\nsource", "ramp reset\nkT/c (1 pF)", "deterministic"]
    keys = {"rspll_frac": ["ref.pn_dbc only", "vco1.jitter only", "spd.cs only", "-", "-", DETERMINISTIC],
            "rspll_frac_slope": ["ref.pn_dbc only", "vco1.jitter only", "spd.ktc only", "spd.gamma only", "spd.rst only",
                                 DETERMINISTIC]}
    w = 0.38
    for j, (name, col) in enumerate((("rspll_frac", "#1f77b4"), ("rspll_frac_slope", "#d62728"))):
        v = [res[name]["components"].get(k, {"net_fs": 0.0})["net_fs"] for k in keys[name]]
        ax[1].bar(np.arange(6) + (j - 0.5) * w, v, w, color=col, label=("sine" if j == 0 else "slope"))
        for i, x in enumerate(v):
            if x > 0:
                ax[1].text(i + (j - 0.5) * w, x + 3, f"{x:.0f}", ha="center", fontsize=7)
    ax[1].set_xticks(range(6))
    ax[1].set_xticklabels(labels, rotation=0, fontsize=7.5)
    ax[1].set_ylabel("jitter alone, net of the deterministic part (fs)")
    ax[1].set_title("Noise budget (10 kHz – 100 MHz)", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sine_vs_slope.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------ acquisition waveforms
def fig_acq(res):
    """Control voltage in the first microseconds after power-up with the VCO off the channel (LMS frozen)."""
    plt = mpl()
    L = lib()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import slope_spd_study as S
    variants = [("sine", {}, "sine", "#1f77b4", 2.4), ("slope", {}, "slope I/C, gate 1 (PFD)", "#d62728", 1.4),
                ("slope", {"gate": 0}, "slope I/C, gate 0 (reset at T/2)", "#ff9896", 1.0),
                ("slope", {"shape": "rc"}, "slope RC, gate 1", "#2ca02c", 1.0)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for a, off, ylim in zip(ax, (+10e6, +160e6), ((0.0, 0.55), (-3.2, 0.6))):
        for kind, kw, lab, col, lw in variants:
            d = S.base(kind, cycles=700, pn=500, **kw)
            set_param(d, "vco1", f0=S.F_TARGET + off)
            v = run(d, L).signals["loop_filter1.v"]
            a.plot(np.arange(len(v)) / FREF * 1e6, v, color=col, lw=lw, label=lab)
        a.axhline(0.5 - off / 100e6, color="k", ls=":", lw=0.8)
        a.set_ylim(*ylim)
        a.set_xlabel("time (µs)")
        a.set_ylabel("VCO control voltage (V)")
        a.set_title(f"VCO starts {off / 1e6:+.0f} MHz above the channel (dotted: locked value)", fontsize=9)
        a.legend(fontsize=7.5, loc="lower right" if off < 100e6 else "upper right")
    fig.tight_layout()
    fig.savefig(OUT / "acquisition.png", dpi=130)
    plt.close(fig)
    print(OUT / "acquisition.png")


# ------------------------------------------------------------------------------ block diagram
def fig_blocks(res, name="rspll_frac", out="block_diagram.png"):
    """The reference design drawn for reading (hand-placed boxes; the wires are the ones in the example file)."""
    plt = mpl()
    from matplotlib.patches import FancyBboxPatch
    d = load_diagram(EX / f"{name}.json")
    types = {b["id"]: b["type"] for b in d["blocks"]}
    W, H = 2.2, 1.0
    pos = {"ref": (0.2, 4.6), "dtc": (2.9, 4.6), "spd": (5.6, 4.6), "gm": (8.3, 4.6), "loop_filter1": (10.8, 4.6),
           "vco1": (13.5, 4.6), "lms1": (2.9, 2.5), "divider1": (10.8, 2.5), "bbpd1": (5.6, 0.4), "dsm": (13.5, 0.4)}
    pd_name = "sine" if types["spd"] == "spd" else "slope I/C"
    title = {"ref": "reference\n(edges + white PN)", "dtc": "DTC\n(delay set by code)", "spd": f"sampling PD\n({pd_name})",
             "gm": "gm\n(v to i)", "loop_filter1": "loop filter\nR, C1, C2", "vco1": "VCO\nf0 + Kvco (v - v0)",
             "divider1": "divider ÷N\n(registered)", "dsm": "MASH 1-1 DSM\n(half-period mode)",
             "lms1": "sign-LMS\n(g1, gdc)", "bbpd1": "BBPD\n(sign for the LMS)"}
    col = {"ref": "#fde7c8", "dtc": "#d6ecd2", "spd": "#e3d5f0", "gm": "#e3d5f0", "loop_filter1": "#e3d5f0",
           "vco1": "#d6e6f5", "divider1": "#d6e6f5", "dsm": "#f5d6d6", "lms1": "#f5d6d6", "bbpd1": "#f5d6d6"}
    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    ax.set_xlim(-0.2, 16.4)
    ax.set_ylim(-0.4, 6.0)
    ax.axis("off")
    for bid, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.12", fc=col[bid], ec="#444", lw=1.2))
        ax.text(x + W / 2, y + H / 2, title[bid], ha="center", va="center", fontsize=9)
        ax.text(x + 0.05, y + H + 0.07, bid, fontsize=7, color="#666")

    def P(bid, side, k=0.5):
        x, y = pos[bid]
        return {"l": (x, y + H * k), "r": (x + W, y + H * k), "t": (x + W * k, y + H), "b": (x + W * k, y)}[side]

    def wire(pts, label="", at=None, ls="-", color="#222"):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.4, ls=ls, solid_capstyle="butt")
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=ls, shrinkA=0, shrinkB=0))
        if label:
            ax.text(*at, label, fontsize=7.5, ha="center", va="center", color="#0a4a8a",
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.95))

    wire([P("ref", "r"), P("dtc", "l")], "t", (2.5, 5.28))
    wire([P("dtc", "r"), P("spd", "l")], "t_d", (5.35, 5.28))
    wire([P("spd", "r"), P("gm", "l")], "v", (8.05, 5.28))
    wire([P("gm", "r"), P("loop_filter1", "l")], "i", (10.55, 5.28))
    wire([P("loop_filter1", "r"), P("vco1", "l")], "v", (13.25, 5.28))
    wire([P("vco1", "b"), (P("vco1", "b")[0], 3.0), P("divider1", "r")], "clk (T, jitter, duty)", (15.0, 3.9))
    wire([P("divider1", "t", 0.25), (P("divider1", "t", 0.25)[0], 4.05), (P("spd", "b", 0.5)[0], 4.05), P("spd", "b", 0.5)],
         "div (registered)", (9.0, 4.05))
    wire([P("dsm", "l", 0.5), (12.5, 0.9), (12.5, 2.5)], "N", (12.85, 1.7))
    wire([P("lms1", "t", 0.5), P("dtc", "b", 0.5)], "d (code)", (4.55, 4.05))
    wire([P("dsm", "b"), (P("dsm", "b")[0], -0.15), (P("lms1", "b", 0.2)[0], -0.15), P("lms1", "b", 0.2)], "qacc (accumulated quantization error)", (9.3, -0.15))
    ax.plot([5.35], [5.1], marker="o", ms=3, color="#222")
    wire([(5.35, 5.1), (5.35, 0.9), P("bbpd1", "l")], "", ls="--")
    ax.text(5.27, 1.55, "t_d → bbpd.ref", fontsize=7.5, ha="right", color="#0a4a8a", bbox=dict(fc="white", ec="none", pad=0.5))
    wire([(11.2, 2.5), (11.2, 0.65), P("bbpd1", "r", 0.25)], "div → bbpd.div", (9.4, 0.65), ls="--")
    wire([P("bbpd1", "t", 0.3), (P("bbpd1", "t", 0.3)[0], 2.7), P("lms1", "r", 0.2)], "e", (6.45, 2.05))
    wire([P("divider1", "l", 0.8), P("lms1", "r", 0.8)], "h (falling-edge flag)", (8.0, 3.3))
    ax.set_title(f"{name}: fractional-N reference-sampling PLL (solid: loop and calibration; dashed: BBPD inputs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / out, dpi=130)
    plt.close(fig)
    print(OUT / out)


# ------------------------------------------------------------------------------ GUI screenshots
def gui_shots(names):
    sys.path.insert(0, str(ROOT / "gui"))
    import main as M
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(M.QSS.format(mono="DejaVu Sans Mono", **M.C))
    pg.setConfigOptions(antialias=True, background=M.C["sidebar"], foreground=M.C["dim"])
    for ex in names:
        w = M.Main(M.EXAMPLES / f"{ex}.json", "DejaVu Sans Mono")
        w.resize(1500, 950)
        w.show()
        w.split.setSizes([250, 1250])
        w.vsplit.setSizes([380, 570])
        app.processEvents()
        w.canvas.fit()
        payload = M.sim_job(w.diagram, w.lib, name=ex)(lambda f: None, lambda: False)
        w.sim_done(payload, 0.0)
        for _ in range(10):
            app.processEvents()
        w.grab().save(str(OUT / f"{ex}_gui.png"))
        print(OUT / f"{ex}_gui.png", f"{payload[2]['jit'] * 1e15:.1f} fs")
        w.dirty = False
        w.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cap_workers(3)
    what = set(sys.argv[1:]) or {"all"}
    res = load_results()
    steps = [("blocks", fig_blocks), ("lms", fig_lms), ("qn", fig_qn), ("linear", fig_linear), ("compare", fig_compare), ("acq", fig_acq)]
    if "gui" in what:
        gui_shots(["rspll_frac", "rspll_frac_slope"])
        return
    for name, fn in steps:
        if "all" in what or name in what:
            print(f"--- {name}")
            fn(res)
            save_results(res)
    if "run" in what:
        full_run(res, "rspll_frac")
        save_results(res)


if __name__ == "__main__":
    main()
