"""The phase-noise report figure (pllsim.report): what its legend, axis label, spur box and curves say.

1. A report built with report_from_curves from synthetic curves (a white total with one tone, two components, the
   deterministic noise, a linear overlay with two sources): the legend has the total, the components and the
   deterministic noise, each with its jitter, and nothing of the linear model; the dashed curves are drawn and the
   x-axis label names them ("linear model", or the name the overlay carries); show_linear=False drops both.
2. Net components (net=True) say what was subtracted, in the legend and in the box.
3. draw_axes on two Axes of one figure, with its own title and with the standard one.
4. The tone is found and listed in the box; overlays keep their labels; the defaults of report_from_curves.
5. A short run of examples/spd_pll.json through analyze() and figure(): the same rules, the jitter in the legend is
   that of the report; the printed and the stored name of the deterministic component.

    python3 tests/test_report_figure.py            (a few seconds, no GUI, writes no file)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import load_diagram, load_library, run  # noqa: E402
from pllsim.report import (COLORS, DETERMINISTIC, NBINS, analyze, comp_name, draw_axes, figure, label_name,  # noqa: E402
                           report_from_curves)

FAIL = []
F0, RES = 6.45e9, 10e3
TONE = (300e3, -60.0)                                                # Hz, dBc


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail != "" else ""))
    if not ok:
        FAIL.append(name)


def legend(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def dashed(ax):
    return [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]


def box(ax):
    return next(t.get_text() for t in ax.texts if t.get_text().startswith("spur"))


def synthetic(net=False, lin="yes", **kw):
    """10 kHz to 20 MHz in bins of RES, -120 dBc/Hz with TONE as a Hann line (1/6, 2/3, 1/6 of its power)."""
    f = np.arange(1, 2001) * RES
    S = np.full(len(f), 1e-12)
    i = int(round(TONE[0] / RES)) - 1
    S[i - 1:i + 2] += 10 ** (TONE[1] / 10) / RES * np.array([1, 4, 1]) / 6
    flat = np.full(len(f), -125.0)
    comps = [("ref.pn_dbc only", "reference", f, flat, 30e-15), ("vco1.jitter only", "oscillator", f, flat - 5, 20e-15),
             (DETERMINISTIC, "deterministic", f[:100], flat[:100] - 10, 10e-15)]
    if lin == "yes":
        fl = np.geomspace(f[0], f[-1], 50)
        lin = {"f": fl, "parts": {"reference": np.full(50, 3e-13), "vco": np.full(50, 1e-13)},
               "total": np.full(50, 4e-13), "fc": 2e6}                # no "jit": the figure must not need it
    return report_from_curves("synthetic", "vco1", F0, f, 10 * np.log10(S), 40e-15, RES, comps=comps, net=net,
                              lin=lin, **kw)


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    # 1. legend, dashed curves, x label
    rep = synthetic()
    ax = figure(rep).axes[0]
    want = ["timestamp model (total): 40.0 fs", "ref.pn_dbc: 30.0 fs", "vco1.jitter: 20.0 fs", "deterministic noise: 10.0 fs"]
    check("1 legend texts", legend(ax) == want, legend(ax))
    check("1 no linear model and no old wording in the legend",
          not any(w in t for t in legend(ax) for w in ("linear model", "no random", "no-noise")))
    cols = [ln.get_color() for ln in dashed(ax)]
    check("1 three dashed curves: two sources in their colours, the total black",
          cols == [COLORS["reference"], COLORS["oscillator"], "k"], cols)
    xl = ax.get_xlabel()
    check("1 x label", xl == "offset frequency (Hz), resolution 10 kHz; components smoothed; dashed: linear model", xl)
    check("1 title", ax.get_title() == "synthetic: vco1 at 6.450000 GHz, 40.0 fs rms (10 kHz to 20 MHz), "
                                       "fc = 2 MHz (dotted)", ax.get_title())
    ax = figure(synthetic(lin=dict(rep["lin"], name="closed form"))).axes[0]
    check("1 the overlay's own name in the x label", ax.get_xlabel().endswith("; dashed: closed form"), ax.get_xlabel())
    for what, a in (("show_linear=False", figure(rep, show_linear=False).axes[0]),
                    ("no model", figure(synthetic(lin=None)).axes[0])):
        check(f"1 {what}: no dashed curve, no note, no fc", not dashed(a) and "dashed" not in a.get_xlabel()
              and "fc" not in a.get_title() and legend(a) == want, a.get_xlabel())

    # 2. net components
    ax = figure(synthetic(net=True)).axes[0]
    check("2 net: legend texts", legend(ax) == [want[0], "ref.pn_dbc minus deterministic noise: 30.0 fs",
                                               "vco1.jitter minus deterministic noise: 20.0 fs", want[3]], legend(ax))
    line = "* each source minus the deterministic noise, edge by edge (treated as linear)"
    check("2 net: the box says so", line in box(ax).split("\n") and line not in box(figure(rep).axes[0]))

    # 3. two panels
    fig = Figure(figsize=(16, 5))
    a, b = fig.subplots(1, 2)
    draw_axes(a, rep, title="left panel")
    draw_axes(b, rep)
    check("3 draw_axes on two Axes", len(fig.axes) == 2 and legend(a) == legend(b) == want)
    check("3 title replaced, and standard", a.get_title() == "left panel" and b.get_title().startswith("synthetic: vco1 at"),
          f"{a.get_title()!r}, {b.get_title()!r}")
    check("3 figure() passes title, size and dpi", figure(rep, title="own").axes[0].get_title() == "own"
          and tuple(figure(rep, size=(8, 4), dpi=200).get_size_inches() * 200) == (1600, 800))

    # 4. spurs, overlays, defaults
    sp = rep["spurs"]
    check("4 the tone is found", len(sp) == 1 and abs(sp[0][0] - TONE[0]) < 1 and abs(sp[0][1] - TONE[1]) < 0.1, sp)
    check("4 the tone is in the box", any(r.split() == ["1:", "300", "kHz", "-60.0"] for r in box(figure(rep).axes[0]).split("\n")),
          box(figure(rep).axes[0]).split("\n")[1])
    check("4 spurs given are used", synthetic(spurs=[(1e6, -70.0, -110.0)])["spurs"] == [(1e6, -70.0, -110.0)])
    ax = figure(rep, overlays=[("ref.t referred: 1.0 fs", rep["f"], rep["L"])]).axes[0]
    check("4 an overlay keeps its label", legend(ax) == want + ["ref.t referred: 1.0 fs"])
    check("4 rss and ratio", math.isclose(rep["rss"], math.sqrt(1400) * 1e-15) and math.isclose(rep["ratio"], 1400 / 1600))
    check("4 long curves smoothed, short ones as given", len(rep["comps"][0]["f"]) <= NBINS and len(rep["comps"][2]["f"]) == 100)
    bare = report_from_curves("bare", "x", F0, rep["f"], rep["L"], 40e-15, RES, comps=[("any text", "unknown", [1e4, 1e7],
                              [-130, -140], 5e-15), ("no curve", "dtc", None, None, float("nan"))])
    check("4 unknown category drawn as other, entry without a curve left out",
          [c["cat"] for c in bare["comps"]] == ["other"] and legend(figure(bare).axes[0])[1:] == ["any text: 5.0 fs"])
    check("4 a report without components", legend(figure(report_from_curves("t", "x", F0, rep["f"], rep["L"], 40e-15, RES))
                                                  .axes[0]) == want[:1])

    # 5. a real run
    lib, errors = load_library(ROOT / "blocks")
    d = load_diagram(ROOT / "examples" / "spd_pll.json")
    d["sim"].update(cycles=30_000, pn_cycles=20_000)
    rep = analyze(run(d, lib), d, lib, parallel=False, name="spd_pll")
    ax = figure(rep).axes[0]
    names = [t.rsplit(":", 1)[0].replace(" minus deterministic noise", "") for t in legend(ax)]
    shown = [c for c in rep["comps"] if c["jit"] * 1e15 >= 1e-3]
    check("5 spd_pll: legend is the total and the components", not errors and len(shown) >= 3
          and names == ["timestamp model (total)"] + [comp_name(c) for c in shown], legend(ax))
    check("5 spd_pll: no linear-model entry, curves and note present", not any("linear" in t for t in legend(ax))
          and len(dashed(ax)) == len(rep["lin"]["parts"]) + 1 and ax.get_xlabel().endswith("; dashed: linear model"))
    check("5 spd_pll: the legend's jitter is the report's",
          legend(ax)[0].endswith(f" {rep['jit'] * 1e15:.1f} fs") and legend(ax)[1].endswith(f" {shown[0]['jit'] * 1e15:.1f} fs"))
    check("5 stored label unchanged, printed label new",
          rep["comps"][-1]["label"] == DETERMINISTIC == "no random noise (DSM, quantization, limit cycles)"
          and label_name(DETERMINISTIC) == "deterministic noise (DSM, quantization, limit cycles)"
          and label_name("ref.pn_dbc only") == "ref.pn_dbc only", label_name(DETERMINISTIC))

    print("all passed" if not FAIL else f"{len(FAIL)} failed: {', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
