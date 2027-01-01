"""Run a diagram without the GUI:

    python3 -m pllsim examples/bbpd_dpll.json [--cycles 300000] [--set dco.f0=6.45e9 ...]

After the run it saves a phase-noise report, runs/<diagram>_pn.png next to the diagram: the total,
one re-run per noise source (in parallel worker processes), the deterministic noise (the run with every
random source off), the linear model where it applies, and the spurs. --no-contrib skips the extra runs,
--plot PATH saves elsewhere, --no-plot saves nothing.
"""
import argparse
import time
from pathlib import Path

from . import load_diagram, load_library, run, phase_noise

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(prog="pllsim")
    ap.add_argument("diagram")
    ap.add_argument("--cycles", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", default=[], metavar="BLOCK.PARAM=VALUE")
    ap.add_argument("--blocks", default=str(ROOT / "blocks"))
    ap.add_argument("--plot", metavar="PATH", help="where to save the phase-noise report (default runs/<name>_pn.png)")
    ap.add_argument("--no-plot", action="store_true", help="save no phase-noise report")
    ap.add_argument("--no-contrib", action="store_true", help="report without the per-source re-runs")
    ap.add_argument("--serial", action="store_true", help="run the per-source re-runs one after another")
    a = ap.parse_args()

    d = load_diagram(a.diagram)
    if a.cycles:
        d["sim"]["cycles"] = a.cycles
    if a.seed is not None:
        d["sim"]["seed"] = a.seed
    for s in a.set:
        key, val = s.split("=", 1)
        bid, p = key.split(".", 1)
        next(b for b in d["blocks"] if b["id"] == bid).setdefault("params", {})[p] = float(val)

    lib, errors = load_library(a.blocks)
    for name, err in errors.items():
        print(f"[{name}] {err}")
    t0 = time.time()
    r = run(d, lib)
    secs = time.time() - t0
    print(f"{r.sim.n} cycles in {secs:.1f} s")
    s = d["sim"]
    for bid, e in r.edges.items():
        f, L, jit, f0 = phase_noise(e, s.get("fmin", 10e3), s.get("fmax", 100e6))
        print(f"{bid}: f = {f0 / 1e9:.7f} GHz, jitter = {jit * 1e15:.1f} fs "
              f"({s.get('fmin', 10e3):.0e} to {s.get('fmax', 100e6):.0e} Hz)")
    if a.no_plot:
        return
    from .report import save_report, default_path, label_name
    t1 = time.time()
    try:
        info = save_report(r, d, lib, a.plot or default_path(a.diagram), contrib=not a.no_contrib,
                           parallel=not a.serial, name=Path(a.diagram).stem, secs=secs)
    except Exception as e:                       # the run's result above stands either way
        print(f"phase-noise report failed: {type(e).__name__}: {e}")
        return
    if info is None:
        print("no oscillator edges to analyse: no phase-noise report")
        return
    if info["components"]:
        print("  components" + (" (minus the deterministic noise, treated as linear):" if info["net"] else " (single-source runs):"))
    for label, cj in info["components"]:
        print(f"    {label_name(label)}: {cj * 1e15:.1f} fs")
    for n, (fs, p, pk) in enumerate(info["spurs"], 1):
        print(f"  spur {n}: {fs / 1e6:.4f} MHz, {p:.1f} dBc")
    print(f"phase-noise report: {info['path']} ({time.time() - t1:.1f} s)")


if __name__ == "__main__":
    main()
