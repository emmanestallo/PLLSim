"""Sampling-PLL test cases shared by the step-response and noise cross-checks.

Two architectures at fref = 150 MHz, N = 43 (f_vco = 6.45 GHz):
- ss: sub-sampling. The reference samples the VCO (sspd, amp 0.3 V, so kpd = 0.3 V/rad), kvco = 50 MHz/V.
- rs: reference sampling. The divider edge samples a 0.5 V reference sine (spd, kpd = 0.5/43 V/rad), kvco = 100 MHz/V.
Each is sized for fc = 1.5 MHz (narrow, fc/fref = 0.01) or 15 MHz (wide, 0.1), with the zero at fc/4 and the
C2 pole at 4 fc. The gm current flows either for the whole period (tau = T, a held sample) or for a T/10 pulse
(gm is raised 10x to keep the same loop gain).
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREF, N = 150e6, 43
T = 1 / FREF
F0 = N * FREF
ARCH = {"ss": dict(amp=0.3, kvco=50e6, gm=1e-4, cs=1e-12),
        "rs": dict(amp=0.5, kvco=100e6, gm=1e-3, cs=10e-12)}
NOISE = dict(pn_dbc=-150.0, jitter=2e-15)


def design(mode, wide, pulsed):
    a = ARCH[mode]
    fc = 15e6 if wide else 1.5e6
    tau = T / 10 if pulsed else 0.0
    D = tau / T if pulsed else 1.0
    kpd = a["amp"] if mode == "ss" else a["amp"] / N
    gm = a["gm"] / D
    r = fc / (kpd * gm * D * a["kvco"])
    return dict(tp=tau, r=r, c1=1 / (2 * math.pi * r * fc / 4), c2=1 / (2 * math.pi * r * fc * 4),
                kvco=a["kvco"], gm=gm, amp=a["amp"], cs=a["cs"])


def name(mode, wide, pulsed):
    return f"{mode}_{'wide' if wide else 'narrow'}_{'pulse' if pulsed else 'hold'}"


def diagram(mode, wide, pulsed, cycles=90_000, pn_cycles=65_536, seed=1, ref_type="reference", ref_params=None,
            core_overrides=None):
    p = design(mode, wide, pulsed)
    core = dict(tp=p["tp"], r=p["r"], c1=p["c1"], c2=p["c2"], r3=0.0, c3=0.0, f0=F0, kvco=p["kvco"],
                v0=0.5, jitter=NOISE["jitter"], phi0=0.5)
    core.update(core_overrides or {})
    blocks = [
        {"id": "ref", "type": ref_type, "x": 40, "y": 60, "params": ref_params or {"pn_dbc": NOISE["pn_dbc"]}},
        {"id": "core", "type": "lf_vco", "x": 700, "y": 60, "params": core},
        {"id": "gm", "type": "gm", "x": 480, "y": 60, "params": {"gm": p["gm"], "vref": 0.5, "imax": 1e-2}},
    ]
    if mode == "ss":
        blocks.append({"id": "pd", "type": "sspd", "x": 260, "y": 60,
                       "params": {"amp": p["amp"], "vcm": 0.5, "cs": p["cs"], "temp": 300.0}})
        wires = [(("ref", "t"), ("core", "stop")), (("core", "phi"), ("pd", "phi"))]
    else:
        blocks.append({"id": "pd", "type": "spd", "x": 260, "y": 60,
                       "params": {"amp": p["amp"], "vcm": 0.5, "cs": p["cs"], "temp": 300.0}})
        wires = [(("ref", "t"), ("pd", "ref")), (("core", "t"), ("pd", "div"))]
    wires += [(("pd", "v"), ("gm", "v")), (("gm", "i"), ("core", "i"))]
    return {"sim": {"fref": FREF, "cycles": cycles, "seed": seed, "pn_cycles": pn_cycles,
                    "fmin": 10e3, "fmax": 100e6},
            "blocks": blocks,
            "wires": [{"src": list(s), "dst": list(d)} for s, d in wires]}


def frac_diagram(frac, cycles=90_000, pn_cycles=65_536, seed=1, order=2, a2=-8.65e-3, bits=10, pulsed=False,
                 fsr=340e-12):
    """Fractional-N reference sampling: a MASH drives lf_vco.N, and a DTC on the reference path delays the
    reference by the accumulated quantization error (dsm.qnext, -1..+1 VCO periods for MASH 1-1), plus one
    VCO period so that the delay stays positive. The DTC has a2 INL and bits of resolution. The loop is the
    rs narrow design (fc = 1.4 MHz)."""
    M = 2 ** 16
    alpha = round(frac * M) / M
    f0 = (N + alpha) * FREF
    g = (1 / f0) / fsr                                    # one VCO period in DTC full scales
    d = diagram("rs", False, pulsed, cycles=cycles, pn_cycles=pn_cycles, seed=seed, core_overrides={"f0": f0})
    d["blocks"] += [
        {"id": "dsm", "type": "dsm", "x": 700, "y": 240, "params": {"n_int": N, "frac": frac, "order": order, "bits": 16}},
        {"id": "dtc", "type": "dtc", "x": 160, "y": 160,
         "params": {"fsr": fsr, "bits": bits, "gain": g, "offset": g, "a2": a2, "a3": 0.0}}]
    d["wires"] = [w for w in d["wires"] if w["dst"] != ["pd", "ref"]]
    d["wires"] += [{"src": ["ref", "t"], "dst": ["dtc", "t"]}, {"src": ["dsm", "qnext"], "dst": ["dtc", "code"]},
                   {"src": ["dtc", "t_d"], "dst": ["pd", "ref"]}, {"src": ["dsm", "N"], "dst": ["core", "N"]}]
    return d, alpha, f0


def library():
    import sys
    sys.path.insert(0, str(ROOT))
    from pllsim import load_library, load_block_file
    lib, errors = load_library(ROOT / "blocks")
    if errors:
        raise RuntimeError(errors)
    for extra in ("ref_step", "probe"):
        lib[extra] = load_block_file(ROOT / "tests" / "blocks" / f"{extra}.py")
    return lib


def with_probes(d):
    """Add probes that record the reference edge and the core's sampling instant every cycle."""
    d["blocks"] += [{"id": "pref", "type": "probe", "x": 0, "y": 300, "params": {}},
                    {"id": "pcore", "type": "probe", "x": 0, "y": 400, "params": {}}]
    d["wires"] += [{"src": ["ref", "t"], "dst": ["pref", "t"]}, {"src": ["core", "t"], "dst": ["pcore", "t"]}]
    return d
