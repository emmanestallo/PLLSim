"""Regression fingerprint: run every example diagram (and one diagram that turns on the optional block
features) with a fixed seed and short records, and hash every output the engine keeps (per-cycle signals,
time wires and oscillator edges). Two code versions that give the same hashes give bit-identical results.

    python3 tests/fingerprint.py --save      # record tests/fingerprint_baseline.json
    python3 tests/fingerprint.py             # compare with it (exit 1 on any difference)

The baseline stores the diagrams it ran (the examples as committed at HEAD, so local edits to an example
do not leak in), and the comparison reruns those stored diagrams, not the current example files.
One diagram runs at a time (small records, low memory).
"""
import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pllsim import load_block_file, load_library, run  # noqa: E402

BASE = Path(__file__).resolve().parent / "fingerprint_baseline.json"
CYCLES, PN = 30_000, 3_000


def committed(path):
    """An example as committed at HEAD (falls back to the file on disk outside a git checkout)."""
    try:
        rel = path.relative_to(ROOT).as_posix()
        return json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"],
                                                  stderr=subprocess.DEVNULL))
    except (subprocess.CalledProcessError, OSError, ValueError):
        return json.loads(path.read_text())


def options_diagram():
    """The bang-bang example with the optional features on: DTC saturation and jitter, DSM phase preload,
    LMS from a wrong start (so the update path runs), BBPD noise."""
    d = committed(ROOT / "examples" / "bbpd_dpll.json")
    for b in d["blocks"]:
        p = b.setdefault("params", {})
        if b["type"] == "dtc":
            p.update(sat=1, jitter=50e-15)
        if b["type"] == "dsm":
            p.update(phase=0.3)
        if b["type"] == "lms":
            p.update(g1_0=0.9, start=0)
        if b["type"] == "bbpd":
            p.update(sigma=100e-15)
    return d


def variant(name, edit):
    """A committed example with some parameters changed: edit(block_type, params) changes params in place."""
    d = committed(ROOT / "examples" / f"{name}.json")
    for b in d["blocks"]:
        edit(b["type"], b.setdefault("params", {}))
    return d


def lfvco_half_diagram():
    """Reference-sampling PLL on lf_vco with the half-period (range-reduction) divider control of
    validation/blocks/dsm_half.py, a DTC driven by its qnext, and an R3-C3 section in the filter."""
    fref, nbar = 150e6, 43.3
    f0 = nbar * fref
    fsr = 200e-12
    g = (1 / f0) / fsr
    blocks = [("ref", "reference", {"pn_dbc": -150}),
              ("dtc", "dtc", {"fsr": fsr, "bits": 10, "gain": g, "offset": 0.5, "a2": -8.65e-3}),
              ("spd", "spd", {"amp": 0.5, "cs": 1e-11}),
              ("gm", "gm", {"gm": 1e-3, "imax": 1e-2}),
              ("lfvco", "lf_vco", {"r": 1290.0, "c1": 3.29e-10, "c2": 2.06e-11, "r3": 500.0, "c3": 2e-12,
                                   "f0": f0, "kvco": 100e6, "jitter": 2e-15}),
              ("dsm", "dsm_half", {"n_int": 43, "frac": 0.3, "order": 2, "bits": 16})]
    wires = [("ref.t", "dtc.t"), ("dtc.t_d", "spd.ref"), ("lfvco.t", "spd.div"), ("spd.v", "gm.v"),
             ("gm.i", "lfvco.i"), ("dsm.N", "lfvco.N"), ("dsm.qnext", "dtc.code")]
    return {"sim": {"fref": fref, "cycles": 1000, "seed": 1, "pn_cycles": 100},
            "blocks": [{"id": i, "type": t, "x": 0, "y": 0, "params": p} for i, t, p in blocks],
            "wires": [{"src": a.split("."), "dst": c.split(".")} for a, c in wires]}


def diagrams():
    out = {}
    for p in sorted((ROOT / "examples").glob("*.json")):
        out[p.stem] = committed(p)
    out["options"] = options_diagram()
    out["dsm_order1"] = variant("bbpd_dpll", lambda t, p: p.update(order=1) if t == "dsm" else None)
    out["dsm_order3_dtc_a3"] = variant("bbpd_dpll", lambda t, p: p.update(order=3) if t == "dsm"
                                       else p.update(a3=0.004) if t == "dtc" else None)
    out["loop_filter_pulsed"] = variant("spd_pll", lambda t, p: p.update(duty=0.5) if t == "loop_filter" else None)
    out["lfvco_half_r3c3"] = lfvco_half_diagram()
    return out


def fingerprint(d, lib):
    d = copy.deepcopy(d)
    d["sim"].update(cycles=CYCLES, pn_cycles=PN, seed=1)
    r = run(d, lib)
    h = {}
    for name, store in (("signals", r.signals), ("times", r.times), ("edges", r.edges)):
        for k in sorted(store):
            h[f"{name}:{k}"] = hashlib.sha256(np.ascontiguousarray(store[k], dtype=float).tobytes()).hexdigest()[:16]
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    lib, err = load_library(ROOT / "blocks")
    if err:
        raise SystemExit(err)
    lib["dsm_half"] = load_block_file(ROOT / "validation" / "blocks" / "dsm_half.py")   # test fixture
    if a.save:
        ds = diagrams()
        got = {name: fingerprint(d, lib) for name, d in ds.items()}
        BASE.write_text(json.dumps({"diagrams": ds, "hashes": got}, indent=1, sort_keys=True))
        print(f"saved {sum(len(v) for v in got.values())} hashes for {len(got)} diagrams to {BASE}")
        return 0
    saved = json.loads(BASE.read_text())
    ref = saved["hashes"]
    got = {name: fingerprint(d, lib) for name, d in saved["diagrams"].items()}
    bad = 0
    for name, hs in ref.items():
        for k, v in hs.items():
            w = got.get(name, {}).get(k)
            if w != v:
                bad += 1
                print(f"DIFFERS  {name}  {k}: {v} -> {w}")
        new = set(got.get(name, {})) - set(hs)
        if new:
            print(f"new outputs in {name} (not in the baseline): {', '.join(sorted(new))}")
    print(f"{'bit-identical' if not bad else f'{bad} differences'} over {sum(len(v) for v in ref.values())} hashes, "
          f"{len(ref)} diagrams")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
