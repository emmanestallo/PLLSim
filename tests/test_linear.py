"""Anchor the linear model's absolute noise levels to published test vectors (PLLDesigner/MODEL.md).

The timestamp model and the linear model share the kT/C formula, so their agreement does not fix
its absolute level. These vectors do: in-band L = kT / (C * fref * kpd^2) per single-ended
sampler, halved for a differential pair (twice the noise, twice the gain).
- SSPD, C = 10 fF, fref = 55 MHz, A_vco = 0.4 V, single-ended: Gao et al., JSSC 44(12), 2009, eq. 14,
  L = kT / (C_sam A_vco^2 fref), gives -133.27 dBc/Hz at 300 K; the paper prints -133
- SSPD, C = 5 fF, fref = 40 MHz, A_vco = 0.5 V, differential: -133.83 dBc/Hz, second-hand (PLLDesigner);
  not in that paper
- RS-PD, C = 10 pF, N = 48, A_ref = 0.5 V, fref = 50 MHz, differential: -134.18 dBc/Hz from Sharma and
  Krishnaswamy, JSSC 54(5), 2019, eq. 4. The paper's text prints -134.9, which eq. 4 gives at N = 44.2
  (2.21 GHz / 50 MHz, the carrier its Fig. 7 is normalised to)
Also: the reference floor passes as N^2 * L_ref in band, and free-running VCO noise is f0^3 sigma^2 / f^2.

Regressions:
- exact multiples of fref: one alias term sits at 0 Hz there; every source must be finite and equal its limit
  (VCO -> c / f^2, reference and sampler -> 0 in a type-II loop, a finite |H|^2 with a shunt rp), and
  report.linear_overlay with fmax = fref must give finite jitters;
- DTC noise: white DTC jitter is (2 pi f_vco sigma)^2 / fref through |H|^2, a dithered DTC adds m Delta^2 / 12,
  and from_diagram finds the DTCs on the sampled edges (reference path, divider path, in series, sub-sampling).

    python3 tests/test_linear.py
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from pllsim import load_library, load_diagram  # noqa: E402
from pllsim.linear import SamplingPLL, from_diagram  # noqa: E402
from pllsim.report import linear_overlay  # noqa: E402

LF = dict(r=1e3, c1=400e-12, c2=25e-12)


def inband(m, src, f=1e3):
    return 10 * math.log10(m.contributions(np.array([f]))[src][0])


def main():
    ok = True

    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name:52s} {got:9.3f}  (expected {want} ± {tol})")

    gao = SamplingPLL(55e6, 40, "ss", 0.4, 1e-4, 0.0, LF, 50e6, cs=10e-15, temp=300.0)
    check("SSPD kT/C, Gao eq. 14: 10 fF, 55 MHz, 0.4 V, single-ended", inband(gao, "sampler"), -133.27, 0.05)
    check("the same vs the printed value (rounded to 1 dB)", inband(gao, "sampler"), -133, 0.5)
    ss = SamplingPLL(40e6, 55, "ss", 0.5, 1e-4, 0.0, LF, 50e6, cs=5e-15, temp=300.0)
    check("SSPD kT/C, second-hand: 5 fF, 40 MHz, 0.5 V, differential", inband(ss, "sampler") - 10 * math.log10(2), -133.83, 0.05)
    rs = SamplingPLL(50e6, 48, "rs", 0.5, 1e-3, 0.0, LF, 100e6, cs=10e-12, temp=300.0)
    check("RS-PD kT/C, Sharma eq. 4: 10 pF, N = 48, 50 MHz, 0.5 V, differential", inband(rs, "sampler") - 10 * math.log10(2), -134.18, 0.05)
    ref = SamplingPLL(150e6, 43, "ss", 0.3, 1e-4, 0.0, LF, 50e6, ref_dbc=-150.0)
    check("reference -150 dBc/Hz in band, N = 43 (+32.67 dB)", inband(ref, "reference"), -150 + 20 * math.log10(43), 0.02)
    vco = SamplingPLL(150e6, 43, "ss", 0.3, 1e-4, 0.0, LF, 50e6, vco_jitter=2e-15)
    f = np.array([400e6])                    # far outside the loop: free-running
    got = 10 * math.log10(vco.contributions(f, "ct")["vco"][0])
    check("VCO 2 fs white FM at 400 MHz offset (f0^3 s^2 / f^2)", got, round(10 * math.log10(6.45e9 ** 3 * 4e-30 / 16e16), 3), 0.05)

    # ---- exact multiples of fref (one alias term at 0 Hz)
    # The VCO's 1/f makes L(0) infinite in every loop (type-II, or type-I with a shunt rp), so H -> 0 at k*fref:
    # the reference and sampler terms go to 0 there (they are hundreds of dB down, so they are compared on an
    # absolute scale, against the VCO term), and the VCO noise is its direct part c / f^2 plus, in the type-I
    # loop, a finite folded part. Both must be finite and continuous through k*fref.
    F = 50e6
    loops = {"type-II": SamplingPLL(F, 48, "rs", 0.5, 1e-3, 0.0, LF, 100e6, ref_dbc=-150.0, vco_jitter=2e-15, cs=10e-12),
             "type-I (rp)": SamplingPLL(F, 48, "rs", 0.5, 1e-3, 0.0, dict(r=0.0, c1=0.0, c2=25e-12, rp=2e3), 100e6,
                                        ref_dbc=-150.0, vco_jitter=2e-15, cs=10e-12)}
    for name, mdl in loops.items():
        for k in (1, 2, 3):
            fk = np.array([k * F * (1 - 1e-6), k * F, k * F * (1 + 1e-6)])
            c = mdl.contributions(fk)
            check(f"{name}, f = {k}·fref: every source finite", float(all(np.all(np.isfinite(v)) for v in c.values())), 1, 0)
            check(f"{name}, f = {k}·fref: VCO continuous (dB vs ±1e-6)",
                  float(np.max(np.abs(10 * np.log10(c["vco"] / c["vco"][1])))), 0, 0.01)
            worst = max(np.max(c["reference"]), np.max(c["sampler"])) / c["vco"][1]
            check(f"{name}, f = {k}·fref: ref, sampler -> 0 (dB under the VCO, < -200)",
                  max(10 * math.log10(worst + 1e-300), -200.0), -200.0, 0)
        if name == "type-II":
            check("type-II, f = 3·fref: VCO = c / f^2 (ratio - 1)", c["vco"][1] / (mdl.vco_level() / (3 * F) ** 2) - 1, 0, 1e-6)
    lib, _ = load_library(ROOT / "blocks")
    d = load_diagram(ROOT / "examples" / "rspll.json")                          # fref = 150 MHz
    lo = linear_overlay(d, lib, 10e3, d["sim"]["fref"])
    check("linear_overlay with fmax = fref: total jitter finite (fs)", lo["jit_total"] * 1e15 if np.isfinite(lo["jit_total"]) else -1,
          linear_overlay(d, lib, 10e3, d["sim"]["fref"] * (1 - 1e-9))["jit_total"] * 1e15, 1e-3)

    # ---- DTC noise in the linear model
    sig = 80e-15
    dt = SamplingPLL(150e6, 43, "rs", 0.5, 1e-3, 0.0, LF, 100e6, dtc_jitter=sig)
    check("DTC jitter 80 fs in band: (2 pi f_vco s)^2 / fref (dBc/Hz)", inband(dt, "dtc"),
          10 * math.log10((2 * math.pi * 43 * 150e6 * sig) ** 2 / 150e6), 0.02)
    import cases                                                               # tests/cases.py
    fd, _, _ = cases.frac_diagram(0.002)
    dtcp = next(b for b in fd["blocks"] if b["id"] == "dtc")["params"]
    lsb = dtcp["fsr"] / 2 ** dtcp["bits"]
    dtcp.update(jitter=60e-15, dither=0)
    m = from_diagram(fd, lib)
    check("from_diagram: lf_vco + DTC on spd.ref, jitter (fs)", m.dtc_jitter * 1e15, 60.0, 1e-9)
    check("from_diagram: undithered DTC adds no quantization source", m.dtc_qvar, 0, 0)
    for mode, mult in ((1, 2), (2, 3)):
        dtcp.update(dither=mode)
        check(f"from_diagram: dither = {mode} -> {mult} LSB^2/12 (LSB^2 units)", from_diagram(fd, lib).dtc_qvar / lsb ** 2,
              mult / 12, 1e-12)
    dtcp.update(dither=0)
    fd["blocks"].append({"id": "dtc2", "type": "dtc", "params": dict(dtcp, jitter=80e-15)})   # a second DTC in series
    fd["wires"] = [w for w in fd["wires"] if w["dst"] != ["pd", "ref"]]
    fd["wires"] += [{"src": ["dtc", "t_d"], "dst": ["dtc2", "t"]}, {"src": ["dsm", "qnext"], "dst": ["dtc2", "code"]},
                    {"src": ["dtc2", "t_d"], "dst": ["pd", "ref"]}]
    check("from_diagram: two DTCs in series add in power (fs)", from_diagram(fd, lib).dtc_jitter * 1e15, 100.0, 1e-9)
    rf = load_diagram(ROOT / "examples" / "rspll_frac.json")                   # spd + loop_filter + vco + divider
    next(b for b in rf["blocks"] if b["id"] == "dtc")["params"]["jitter"] = 50e-15
    check("from_diagram: old-style rspll_frac, DTC jitter (fs)", from_diagram(rf, lib).dtc_jitter * 1e15, 50.0, 1e-9)
    sd = load_diagram(ROOT / "examples" / "sspll.json")                        # sub-sampling: ref -> dtc -> lf_vco.stop
    core = next(b["id"] for b in sd["blocks"] if b["type"] == "lf_vco")
    sd["blocks"].append({"id": "dtc", "type": "dtc", "params": {"fsr": 200e-12, "bits": 10, "gain": 0.0, "offset": 0.5,
                                                               "a2": 0.0, "jitter": 70e-15}})
    sd["wires"] = [w for w in sd["wires"] if w["dst"] != [core, "stop"]]
    sd["wires"] += [{"src": ["ref", "t"], "dst": ["dtc", "t"]}, {"src": ["dtc", "t_d"], "dst": [core, "stop"]}]
    check("from_diagram: sub-sampling, DTC on the reference (fs)", from_diagram(sd, lib).dtc_jitter * 1e15, 70.0, 1e-9)
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
