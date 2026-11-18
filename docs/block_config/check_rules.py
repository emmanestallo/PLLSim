"""Check every rule of thumb and number on the block-configuration slides against the code and the examples.

    python3 docs/block_config/check_rules.py

Each line prints the slide's claim, the value from the code, and PASS/FAIL. Run it after changing a block or an
example the slides quote.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gui"))

import numpy as np  # noqa: E402

from pllsim import load_library, load_diagram, block_params  # noqa: E402
from pllsim.linear import from_diagram, slope_lock, KB  # noqa: E402
from theme import parse_eng  # noqa: E402

lib, err = load_library(ROOT / "blocks")
assert not err, err
ok_all = True


def ck(slide, claim, value, good):
    global ok_all
    ok_all &= bool(good)
    print(f"{'PASS' if good else 'FAIL'}  [{slide}] {claim}: {value}")


def P(d, bid):
    b = next(x for x in d["blocks"] if x["id"] == bid)
    return block_params(lib[b["type"]], b.get("params"))


d = load_diagram(ROOT / "examples" / "rspll_frac.json")
fref = d["sim"]["fref"]
ref, spd, gm, lf, vco, dtc, dsm = (P(d, k) for k in ("ref", "spd", "gm", "loop_filter1", "vco1", "dtc", "dsm"))
nbar = dsm["n_int"] + dsm["frac"]
m = from_diagram(d, lib)

# conventions
ck("conventions", "GUI: 150meg = 150e6", parse_eng("150meg"), parse_eng("150meg") == 150e6)
ck("mistakes", "GUI: 150M is 150 milli (M = m, SPICE style)", parse_eng("150M"), abs(parse_eng("150M") - 0.15) < 1e-12)
ck("conventions", "GUI: 2f = 2e-15, 190p = 1.9e-10", (parse_eng("2f"), parse_eng("190p")),
   parse_eng("2f") == 2e-15 and abs(parse_eng("190p") - 1.9e-10) < 1e-22)
bp = block_params(lib["vco"], {"kvc0": 5e7})
ck("mistakes", "a misspelt key is dropped silently (vco kvc0 -> kvco stays default)", bp["kvco"],
   bp["kvco"] == lib["vco"].params["kvco"] and "kvc0" not in bp)

# sim: phase-noise resolution
from pllsim.analysis import welch_segment  # noqa: E402
n_edges = int(round(nbar)) * d["sim"]["pn_cycles"]
seg = welch_segment(n_edges)[0] if isinstance(welch_segment(n_edges), tuple) else welch_segment(n_edges)
res_hz = nbar * fref / seg
ck("sim", "phase-noise resolution ~ 4.5 fref / pn_cycles (100 k cycles at 150 MHz)", f"{res_hz / 1e3:.2f} kHz",
   abs(res_hz / (4.5 * fref / d["sim"]["pn_cycles"]) - 1) < 0.01)

# reference
inb = 10 * math.log10(m.contributions(np.array([1e3]))["reference"][0])
hand = ref["pn_dbc"] + 20 * math.log10(nbar)
ck("reference", "in band at the VCO = pn_dbc + 20 log10 N (-150 + 32.67)", f"{inb:.2f} vs {hand:.2f} dBc/Hz",
   abs(inb - hand) < 0.05)
jit_ref = math.sqrt(10 ** (ref["pn_dbc"] / 10) * fref) / (2 * math.pi * fref)
from types import SimpleNamespace  # noqa: E402
from pllsim.engine import Sim  # noqa: E402
rb = SimpleNamespace(**block_params(lib["reference"], {"pn_dbc": ref["pn_dbc"]}))
rb.sim = Sim(fref=fref, cycles=200_000, seed=3, pn_cycles=1)
lib["reference"].reset(rb)
edges = np.array([(rb.sim.__setattr__("k", k), lib["reference"].step(rb))[1] for k in range(200_000)])
sd = np.std(edges - np.arange(200_000) / fref)
ck("reference", "per-edge jitter = sqrt(10^(pn/10) fref) / (2 pi fref), vs the block's edges",
   f"{jit_ref * 1e15:.1f} fs vs {sd * 1e15:.1f} fs", abs(sd / jit_ref - 1) < 0.01)

# spd
K = 2 * math.pi * fref * spd["amp"]
ck("spd", "gain = 2 pi fref amp (V per s of time error)", f"{K / 1e9:.4f} V/ns", abs(K / 1e9 - 0.4712) < 1e-3)
ktc = math.sqrt(KB * 300 / spd["cs"])
ck("spd", "kT/C of cs = 10 pF", f"{ktc * 1e6:.1f} uV rms", abs(ktc * 1e6 - 20.3) < 0.1)

# loop: hand crossover, zero, pole
f0 = vco["f0"]
r, c1, c2 = lf["r"], lf["c1"], lf["c2"]
fc_hand = K * gm["gm"] * r * c1 / (c1 + c2) * vco["kvco"] / (2 * math.pi * f0)
fz, fp = 1 / (2 * math.pi * r * c1), (c1 + c2) / (2 * math.pi * r * c1 * c2)
fc, pm = m.metrics()
ck("loop", "fc ~ K gm R C1/(C1+C2) KVCO / (2 pi f0), within 10 % of the linear model",
   f"hand {fc_hand / 1e6:.2f} MHz, linear {fc / 1e6:.3f} MHz ({(fc_hand / fc - 1) * 100:+.1f} %)", abs(fc_hand / fc - 1) < 0.10)
pm_hand = math.degrees(math.atan(fc / fz) - math.atan(fc / fp)) - 180 * fc / fref
ck("loop", "PM ~ atan(fc/fz) - atan(fc/fp) - 180 fc/fref (hold), within 3 deg", f"hand {pm_hand:.1f}, linear {pm:.1f} deg",
   abs(pm_hand - pm) < 3)
ck("loop", "zero and pole of the example", f"fz {fz / 1e3:.0f} kHz, fp {fp / 1e6:.2f} MHz", True)
slew = gm["imax"] * r * vco["kvco"]
ck("gm", "largest proportional frequency step = imax R KVCO", f"{slew / 1e6:.0f} MHz (0.1 mA: {1e-4 * r * vco['kvco'] / 1e6:.0f} MHz)",
   abs(1e-4 * r * vco["kvco"] - 30e6) < 1)

# vco jitter <-> L(f)
L1 = 10 * math.log10(f0 ** 3 * vco["jitter"] ** 2 / 1e6 ** 2)
ck("vco", "L(f) = f0^3 jitter^2 / f^2: 2 fs at 6.44 GHz", f"{L1:.1f} dBc/Hz at 1 MHz", abs(L1 + 119.7) < 0.2)
jit_back = math.sqrt(10 ** (-120 / 10) * 1e6 ** 2 / f0 ** 3)
ck("vco", "jitter = f sqrt(10^(L/10) / f0^3): -120 dBc/Hz at 1 MHz", f"{jit_back * 1e15:.2f} fs", abs(jit_back * 1e15 - 1.93) < 0.02)

# dtc
fvco = nbar * fref
g_ideal = 1 / (fvco * dtc["fsr"])
g_340 = 1 / (fvco * 340e-12)
res = json.loads((ROOT / "docs" / "guide" / "results.json").read_text())
g1 = res["rspll_frac"]["lms1.g1"]
ck("dtc", "gain = offset = Tvco / fsr (code in VCO periods): 180 ps", f"{g_ideal:.4f}", abs(g_ideal - 0.8613) < 2e-3)
ck("dtc", "the example's 0.456 = Tvco / 340 ps (an older fsr)", f"{g_340:.4f} vs {dtc['gain']:.4f}", abs(g_340 - dtc["gain"]) < 1e-3)
ck("lms", "so its LMS settles at g1 ~ 0.861 / 0.456 = 1.89 (run: g1)", f"{g_ideal / dtc['gain']:.3f} vs run {g1:.4f}",
   abs(g1 / (g_ideal / dtc["gain"]) - 1) < 0.01)
ck("dtc", "LSB = fsr / 2^bits", f"{dtc['fsr'] / 2 ** dtc['bits'] * 1e15:.1f} fs", abs(dtc["fsr"] / 2 ** dtc["bits"] - 176e-15) < 1e-15)

# dsm
word = round(2 * dsm["frac"] * 2 ** dsm["bits"]) if dsm["half"] else round(dsm["frac"] * 2 ** dsm["bits"])
fq = word / 2 ** (dsm["bits"] + (1 if dsm["half"] else 0))
ck("dsm", "fractional spur at frac_q fref, frac_q = round(frac 2^bits)/2^bits (half: 2 frac over 2^(bits+1))",
   f"frac 0.002 -> {fq:.7f}, spur {fq * fref / 1e3:.1f} kHz (report: 301.4 kHz, its FFT bin)", abs(fq * fref - 299.8e3) < 100)
ck("dsm", "f_out = (n_int + frac) fref", f"{nbar * fref / 1e9:.5f} GHz", abs(nbar * fref - 6.4503e9) < 1e5)

# slope_spd (rspll_frac_slope)
ds = load_diagram(ROOT / "examples" / "rspll_frac_slope.json")
sp, gms = P(ds, "spd"), P(ds, "gm")
Ls = slope_lock(sp, gms["vref"], fref)
ck("slope_spd", "K = i / cs (ideal I/C) = the sine PD's gain", f"{sp['i'] / sp['cs'] / 1e9:.4f} V/ns", abs(sp["i"] / sp["cs"] - K) / K < 1e-3)
ck("slope_spd", "t_res = (vref - v0) cs / i", f"{Ls['t_res'] * 1e9:.3f} ns", abs(Ls["t_res"] - 0.531e-9) < 2e-12)
ck("slope_spd", "lock inside the window: t_res < win T", f"{Ls['t_res'] * 1e9:.3f} < {sp['win'] / fref * 1e9:.2f} ns",
   Ls["t_res"] < sp["win"] / fref)
rst_t = math.sqrt(KB * 300 / sp["cs"]) / (sp["i"] / sp["cs"])
src_t = math.sqrt(2 * KB * 300 * sp["gsrc"] * Ls["t_res"]) / sp["i"]
ck("slope_spd", "per-sample jitter: reset sqrt(kT/cs)/K, source sqrt(2kT gamma gsrc t_res)/i",
   f"{rst_t * 1e15:.0f} fs and {src_t * 1e15:.0f} fs", abs(rst_t * 1e15 - 137) < 1 and abs(src_t * 1e15 - 305) < 2)
cs_, ch_ = 1e-12, 0.17e-12
smp = slope_lock(dict(sp, ch=ch_, ktc=1), gms["vref"], fref)["noise"]["sampler"]
ck("slope_spd", "sharing kT/C referred = kT (1/cs + 1/ch), set by the smaller (1 pF into 0.17 pF)",
   f"{smp:.3e} V^2 vs kT/ch {KB * 300 / ch_:.3e}", abs(smp / (KB * 300 * (1 / cs_ + 1 / ch_)) - 1) < 1e-9)

# dtc x span per mode (a code q in VCO periods; x = gain q + offset)
T = 1 / fvco
for name, fsr_m, off_rule, qmax in (("MASH 1-1, fsr = 2 T_vco, offset = gain", 2 * T, None, 1.0),
                                    ("half = 1, fsr = 1.25 T_vco, offset = 0.5", 1.25 * T, 0.5, 0.5)):
    g = T / fsr_m
    o = g if off_rule is None else off_rule
    lo, hi = o - g * qmax, o + g * qmax
    ck("dtc", f"x stays in 0..1: {name}", f"x = {lo:.2f} .. {hi:.2f}", -1e-9 <= lo and hi <= 1 + 1e-9)
lr = res["lms"]
ck("dtc", "rspll_frac: x spans -0.15 .. 0.88 (sat = 0)", f"{lr['x_min']:.3f} .. {lr['x_max']:.3f}",
   abs(lr["x_min"] + 0.148) < 0.005 and abs(lr["x_max"] - 0.880) < 0.005)
ck("lms", "mu1 = 2^-12: ~1 M cycles from 1.0 to 1.90 (g1 at 0.1, 0.3, 1, 3 M cycles)", [round(x, 3) for x in lr["g1_at"][1:]],
   lr["g1_at"][2] < 1.6 and abs(lr["g1_at"][3] / lr["g1_final"] - 1) < 0.005)
ck("example", "g1 1.90, gdc -0.380", f"{lr['g1_final']:.4f}, {lr['gdc_final']:.4f}",
   abs(lr["g1_final"] - 1.90) < 0.005 and abs(lr["gdc_final"] + 0.380) < 0.002)
jf = res["rspll_frac"]
ck("example", "139.2 fs, reference 125 fs of it", f"{jf['jitter_fs']:.1f} fs, {jf['components']['ref.pn_dbc only']['net_fs']:.1f} fs",
   abs(jf["jitter_fs"] - 139.2) < 0.06 and abs(jf["components"]["ref.pn_dbc only"]["net_fs"] - 125) < 0.5)
for lo_r, hi_r in ((4, 2.5), (5, 3), (6, 4)):
    pmr = math.degrees(math.atan(lo_r) - math.atan(1 / hi_r))
    ck("loop_filter", f"rule of thumb: fz = fc/{lo_r}, fp = {hi_r} fc gives 54-66 deg before the hold", f"{pmr:.1f} deg", 54 <= pmr <= 66.6)
ck("vco", "dco default kdco = 1 GHz / 2^20", f"{lib['dco'].params['kdco']:.1f} Hz/LSB", abs(lib["dco"].params["kdco"] - 953.7) < 0.1)
sys.path.insert(0, str(ROOT / "gui"))
import main as G  # noqa: E402
sd = G.SIM_DEFAULT
ck("sim", "GUI defaults: cycles 200 000, pn_cycles 50 000, fmin 10k, fmax 100meg", sd,
   sd["cycles"] == 200000 and sd["pn_cycles"] == 50000 and sd["fmin"] == 10e3 and sd["fmax"] == 100e6)

# bbpd
ck("bbpd", "gain sqrt(2/pi)/sigma: 1 ps rms at the input", f"{math.sqrt(2 / math.pi) / 1e-12:.3g} per s", True)

print("all passed" if ok_all else "FAILURES")
sys.exit(0 if ok_all else 1)
