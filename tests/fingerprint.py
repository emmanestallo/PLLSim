"""Regression fingerprint: run every example diagram (plus variants that turn on the optional block features,
and the sign-folded loop of tests/test_fold.py with and without its options) with a fixed seed and short records, and hash every output the engine keeps (per-cycle signals,
time wires and oscillator edges). Two code versions that give the same hashes give bit-identical results.

    python3 tests/fingerprint.py --save      # record this platform's baseline
    python3 tests/fingerprint.py             # compare (exit 0 identical, 1 different, 2 no baseline for this platform)

There is one baseline per platform, tests/fingerprint_baseline.<key>.json (key: operating system and machine, as in
darwin-arm64), because results that pass through the platform's numerical libraries can differ in the last bits
between platforms: the linear-algebra library behind the filter matrices of loop_filter and lf_vco (shown for the
matrix exponential), and possibly the C maths library (exp and expm1 in fold_spd; not shown). Without a file for this
platform the comparison uses the reference, tests/fingerprint_baseline.json, which --save never writes; differences
from it give exit status 2. A baseline also records the numpy, scipy and Python versions it was made with: after an
upgrade of one of them the last bits can change too, and the comparison says so when it finds differences.
The baseline stores the diagrams it ran (the examples as committed at HEAD, so local edits to an example
do not leak in), and the comparison reruns those stored diagrams, not the current example files.
One diagram runs at a time (small records, low memory).
"""
import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pllsim import load_block_file, load_library, run  # noqa: E402

BASE = Path(__file__).resolve().parent / "fingerprint_baseline.json"      # the reference, never written here
KEY = f"{sys.platform}-{platform.machine().lower()}"
CYCLES, PN = 30_000, 3_000


def platform_file(key=KEY, base=BASE):
    """The baseline file of one platform, next to the reference baseline."""
    return base.with_name(f"{base.stem}.{key}{base.suffix}")


def choose_baseline(key=KEY, base=BASE):
    """(file to compare with, True if it was recorded on this platform): the platform's file, else the reference."""
    own = platform_file(key, base)
    return (own, True) if own.exists() else (base, False)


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


def fold_diagrams():
    """The sign-folded loop of tests/test_fold.py as it is (one side, noise on, fhp 0.5 MHz), the pair with the
    optional features on: fold_lms centred = 1 and epost = 1, a cmp after pswap (offset, noise, threshold servo),
    pswap.vos_post, the LMS adapting from cycle 5000; and the pair again with a gm offset and the per-mode terms
    adapting from non-zero starts (fold_permode), and that once more with a mode-dependent ramp rate (fold_spd
    kmode = 1 %, fold_kmode)."""
    from test_fold import folded_diagram
    base = folded_diagram(1, cycles=CYCLES)
    opt = folded_diagram(2, cycles=CYCLES, lms={"centred": 1, "epost": 1, "start": 5000, "gos_0": 1 / 6},
                         pswap__vos_post=1e-3)
    vl = next(b for b in opt["blocks"] if b["id"] == "pswap")["params"]["vref"]
    opt["blocks"].append({"id": "cmp", "type": "cmp", "x": 0, "y": 0,
                          "params": {"vth": vl, "vos": 2e-3, "muth": 0.5e-6, "vn": 2e-4}})
    opt["wires"] = [w for w in opt["wires"] if w["dst"] != ["lms", "e"]]
    opt["wires"] += [{"src": ["pswap", "v"], "dst": ["cmp", "v"]}, {"src": ["cmp", "e"], "dst": ["lms", "e"]}]
    pmode = copy.deepcopy(opt)
    for blk in pmode["blocks"]:
        if blk["id"] == "lms":
            blk["params"].update(muh1=2 ** -12, muh2=2 ** -10, h1_0=-1e-3, h2_0=5e-4)
        if blk["id"] == "gm":
            blk["params"]["vref"] = vl + 2e-3
    kmode = copy.deepcopy(pmode)
    next(b for b in kmode["blocks"] if b["id"] == "spd")["params"]["kmode"] = 0.01
    return {"fold_se": base, "fold_options": opt, "fold_permode": pmode, "fold_kmode": kmode}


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
    out.update(fold_diagrams())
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


def differences(ref, got):
    """[(diagram, output, reference hash, hash now or None)] for every reference hash that is not reproduced."""
    return [(name, k, v, got.get(name, {}).get(k)) for name, hs in ref.items() for k, v in hs.items()
            if got.get(name, {}).get(k) != v]


def count(hashes):
    return sum(len(v) for v in hashes.values())


def metadata(ds, got):
    """Where a baseline comes from, and how its hashes compare with the reference baseline. changed_diagrams are the
    diagrams edited since the reference was recorded: their hashes differ for that reason, on any platform."""
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, OSError):
        commit = None                                    # outside a git checkout
    libs = {}
    for mod in (np, scipy):                              # each can be built against its own library
        deps = mod.show_config(mode="dicts")["Build Dependencies"]
        libs[mod.__name__] = {k: f"{deps[k]['name']} {deps[k]['version']}" for k in ("blas", "lapack")}
    base = json.loads(BASE.read_text())
    ref = base["hashes"]
    bad = differences(ref, got)
    changed = sorted(name for name, d in base["diagrams"].items() if ds.get(name) != d)
    return {"platform": KEY, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "linear_algebra": libs, "commit": commit,
            "reference": {"equal": count(ref) - len(bad), "differ": len(bad),
                          "differing": [f"{name} {k}" for name, k, _, _ in bad], "changed_diagrams": changed}}


def versions_note(meta, now=None):
    """A line that names the library versions that differ from the ones a baseline was recorded with ('' if none)."""
    now = now or {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    changed = [f"{k} {meta[k]} -> {v}" for k, v in now.items() if k in meta and meta[k] != v]
    if not changed:
        return ""
    return (f"note: this baseline was recorded with other versions ({', '.join(changed)}); an upgrade can change the "
            f"last bits without any change of the code.\n")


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
        meta, path = metadata(ds, got), platform_file()
        path.write_text(json.dumps({"diagrams": ds, "hashes": got, "meta": meta}, indent=1, sort_keys=True))
        print(f"saved {count(got)} hashes for {len(got)} diagrams to {path}")
        print(f"against the reference {BASE.name}: {meta['reference']['equal']} equal, "
              f"{meta['reference']['differ']} differ (diagrams changed since: "
              f"{', '.join(meta['reference']['changed_diagrams']) or 'none'})")
        return 0
    path, own = choose_baseline()
    print(f"baseline: {path.name}")
    saved = json.loads(path.read_text())
    ref = saved["hashes"]
    got = {name: fingerprint(d, lib) for name, d in saved["diagrams"].items()}
    bad = differences(ref, got)
    for name, k, v, w in bad:
        print(f"DIFFERS  {name}  {k}: {v} -> {w}")
    for name, hs in ref.items():
        new = set(got.get(name, {})) - set(hs)
        if new:
            print(f"new outputs in {name} (not in the baseline): {', '.join(sorted(new))}")
    print(f"{f'{len(bad)} differences' if bad else 'bit-identical'} over {count(ref)} hashes, {len(ref)} diagrams")
    if not bad:
        return 0
    if own:
        print(versions_note(saved.get("meta", {})), end="")
        return 1
    print(f"""
There is no baseline for this platform ({KEY}), so the run was compared with the reference baseline.
If the reference was recorded on another platform, differences are expected: results that pass through the
platform's numerical libraries can differ in the last bits. This run cannot tell them from a real change.
Record a baseline for this platform at a commit whose other tests pass, then compare again:
    python3 tests/fingerprint.py --save""")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
