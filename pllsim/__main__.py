"""Run a diagram without the GUI:

    python3 -m pllsim examples/bbpd_dpll.json [--cycles 300000] [--set dco.f0=6.45e9 ...]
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
    print(f"{r.sim.n} cycles in {time.time() - t0:.1f} s")
    s = d["sim"]
    for bid, e in r.edges.items():
        f, L, jit, f0 = phase_noise(e, s.get("fmin", 10e3), s.get("fmax", 100e6))
        print(f"{bid}: f = {f0 / 1e9:.7f} GHz, jitter = {jit * 1e15:.1f} fs "
              f"({s.get('fmin', 10e3):.0e} to {s.get('fmax', 100e6):.0e} Hz)")


if __name__ == "__main__":
    main()
