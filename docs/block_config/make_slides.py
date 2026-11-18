"""Write the block-configuration deck: deck.json and slides/<id>.html (the Slides artifact format, one <section> per
slide), with the GUI's block glyphs inline as SVG.

    python3 docs/block_config/make_slides.py

Every number on the slides is checked by check_rules.py against the code and examples/rspll_frac.json.
"""
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_icons import svg  # noqa: E402

E = html.escape


def icon(typ):
    return f'<div class="ico">{svg(typ, label=typ + " block icon")}</div>'


def head(eyebrow, title, typ=None, i0=0):
    ico = icon(typ) if typ else ""
    return (f'<div class="bhead in" style="--i:{i0}"><div class="ttl"><p class="eyebrow">{E(eyebrow)}</p>'
            f'<h2>{title}</h2></div>{ico}</div>')


def ptable(rows, cols=("Parameter", "Default", "What it is", "How to choose"), cls="ptab", i=1):
    th = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls} in" style="--i:{i}"><tr>{th}</tr>{body}</table>'


def rules(items, i=2):
    out = "".join(f'<div class="rule"><p class="t">{t}</p><p class="d">{d}</p></div>' for t, d in items)
    return f'<div class="rules in" style="--i:{i}">{out}</div>'


def section(sid, inner, notes, cls="blk"):
    return f'<section id="{sid}" class="{cls}">\n{inner}\n<aside>{E(notes)}</aside>\n</section>\n'


S = {}       # id -> html, in order

# ------------------------------------------------------------------------------------------------ basics
row = "".join(f'<div class="cico">{svg(t, label=t)}<p class="cl">{t}</p></div>'
              for t in ("reference", "dsm", "divider", "dtc", "lms", "spd", "slope_spd", "sspd", "bbpd", "gm",
                        "loop_filter", "vco", "lf_vco", "dlf", "dco"))
S["cover"] = section("cover", f"""<div class="bar in" style="--i:0"></div>
<p class="eyebrow in" style="--i:1">PLLSIM · BLOCK SETUP</p>
<h1 class="in" style="--i:2; width:1500px;">Configuring PLLSim blocks</h1>
<p class="lead in" style="--i:3; width:1450px;">What every parameter means, the unit it is in, and how to pick its value, block by block.</p>
<div class="covrow in" style="--i:4">{row}</div>
<p class="small in" style="--i:5">Every number quoted is checked by docs/block_config/check_rules.py against the code, the examples and their runs</p>""",
    "A field guide to the parameters of the 15 block types in blocks/. Each block slide gives the defaults, the meaning, "
    "how to choose a value, and the one or two equations that tie it to the loop. The icons are the ones the GUI now draws.",
    cls="cov")

S["conventions"] = section("conventions", head("BASICS", "How parameters work") + """
<div class="grid2 in" style="--i:1">
<div class="callout"><p class="t">A block is one file</p><p class="d">blocks/&lt;type&gt;.py. Its <b>params</b> dict gives every name and its default. A diagram stores only the values you change (examples/*.json, "params").</p></div>
<div class="callout"><p class="t">SI units</p><p class="d">s, Hz, V, A, F, Ω, K; phase noise in dBc/Hz. The GUI takes suffixes f p n u m k meg g t: <span class="mono">190p</span>, <span class="mono">150meg</span>. <b>M is milli</b>.</p></div>
<div class="callout"><p class="t">Noise switches</p><p class="d">Each block's <b>noise</b> dict lists its noise parameters and the value that turns each off (vco jitter 0, reference pn_dbc −400). Every run re-runs once per entry for the noise components.</p></div>
<div class="callout"><p class="t">Help in the GUI</p><p class="d">Hover a block or a library entry for its docstring; <span class="mono">{ }</span> opens its code. Click a block to edit its parameters in the sidebar.</p></div>
</div>""",
    "Parameters are plain Python values in the block file's params dict. The GUI's parser follows SPICE: M means milli, "
    "meg means 1e6. A misspelt key in a diagram is silently ignored (see the last slide).")

S["sim"] = section("sim", head("BASICS", "Simulation settings: the <span class=\"mono\">sim</span> section") + ptable([
    ("fref", "150meg", "reference frequency (Hz); one step per cycle", "the chip's reference after any doubler"),
    ("cycles", "200 000", "reference cycles in the run", "lock and LMS settling, then pn_cycles"),
    ("pn_cycles", "50 000", "last cycles kept for phase noise and spectra", "resolution ≈ 4.5·fref / pn_cycles: 6.75 kHz for 100 k at 150 MHz"),
    ("fmin, fmax", "10k, 100meg", "jitter integration band (Hz)", "fmin above a couple of resolution bins; fmax up to fref/2 or more"),
    ("seed", "1", "random seed", "same seed and parameters: the same run, edge for edge"),
], cols=("Setting", "Default", "What it is", "How to choose")) + rules([
    ("Example (rspll_frac)", "fref 150 MHz · 3 M cycles · pn_cycles 100 k · 10 kHz – 100 MHz"),
    ("Command line", "--cycles N --seed S --set block.param=value"),
]), "The examples use 3 M cycles so that the LMS has settled long before the last 100 k cycles that the phase noise "
    "is taken from. Resolution follows from the Welch estimator: about 8 segments of n/4.5 samples.")

S["order"] = section("order", head("BASICS", "The order to set a loop up in") + """
<div class="steps in" style="--i:1">
<div class="card"><p class="num">1 · TARGETS</p><p class="txt">fref, f_out, loop bandwidth, phase margin, jitter budget</p></div>
<div class="card"><p class="num">2 · FREQUENCY PLAN</p><p class="txt">reference · dsm (N = n_int + frac) · divider</p></div>
<div class="card"><p class="num">3 · DETECTOR GAIN</p><p class="txt">spd, slope_spd or bbpd: volts (or ±1) per second of time error</p></div>
<div class="card"><p class="num">4 · LOOP</p><p class="txt">gm · loop_filter (R, C1, C2) · KVCO: crossover and margin</p></div>
<div class="card"><p class="num">5 · NOISE</p><p class="txt">pn_dbc, oscillator jitter, kT/C, ramp source</p></div>
<div class="card"><p class="num">6 · FRACTIONAL-N</p><p class="txt">dtc (fsr, gain) · lms (step sizes, start)</p></div>
<div class="card"><p class="num">7 · CHECK</p><p class="txt">linear overlay (fc, PM), METRICS, noise components, spurs</p></div>
<div class="card note"><p class="num">THE LOOP GAIN</p><p class="txt mono">L(s) = K·gm·Z(s)·KVCO / (f0·s)</p></div>
</div>""" + rules([("Crossover, first order", "fc ≈ K·gm·R·C1/(C1+C2)·KVCO / (2π·f0)   rspll_frac: 3.27 MHz by hand, 3.089 MHz linear model")], i=2),
    "K is the detector's slope in volts per second of time error, Z(s) the loop filter's impedance, and KVCO/(f0 s) "
    "turns a frequency change into a time error at the divider. The hand crossover ignores the C2 pole and the hold; "
    "it reads 6 % above the linear model for rspll_frac.")

# ------------------------------------------------------------------------------------------------ frequency plan
S["reference"] = section("reference", head("FREQUENCY PLAN · reference", "reference: the crystal's edges", "reference") + ptable([
    ("pn_dbc", "−155", "single-sided phase-noise floor of the reference (dBc/Hz), white", "the XO's (or doubler's) far-out floor; −400 turns it off"),
]) + rules([
    ("In band at the VCO", "pn_dbc + 20·log10 N   −150 + 32.67 = −117.33 dBc/Hz (rspll_frac)"),
    ("Per-edge jitter", "√(10^(pn/10)·fref) / (2π·fref)   411 fs at −150 dBc/Hz, 150 MHz"),
]) + """<p class="lead in" style="--i:3; width:1550px;">The reference floor usually sets the in-band noise: it reaches the output multiplied by N², flat out to the loop bandwidth.</p>""",
    "Only a white floor is modelled; a close-in 1/f rise of a real XO is not. Output: t, the edge time.")

S["dsm"] = section("dsm", head("FREQUENCY PLAN · dsm, divider", "dsm and divider: the division ratio", "dsm") + ptable([
    ("n_int", "43", "integer part of N̄", "f_out = (n_int + frac)·fref"),
    ("frac", "11/65536", "fractional part (0..1), rounded to bits", "spur at frac_q·fref: 0.002 → 0.0019989 → 299.8 kHz"),
    ("order", "2", "MASH order: 0 integer-N, 1, 2 (1-1), 3 (1-1-1)", "2 is the usual choice; higher spreads the error wider"),
    ("bits", "16", "accumulator width", "sets frac's resolution 2^−bits (half mode 2^−(bits+1))"),
    ("phase", "0", "first accumulator preload (0..1)", "shifts the error sequence in time; 1/3 moves the spur 120°"),
    ("half", "0", "1: counts half periods (DTC range reduction)", "halves the DTC range; needs the duty term in the LMS"),
]) + rules([
    ("Wiring", "dsm.N → divider.N · dsm.qacc → lms/dtc with the registered divider · dsm.qnext with lf_vco"),
    ("divider", "no parameters: counts N VCO periods; div and h are registered (read next cycle)"),
]), "qacc is the accumulated quantization error of the edge the PD reads this cycle, in VCO periods; the DTC delays "
    "the reference by that amount. With lf_vco, which is its own divider, use qnext.")

S["dtc"] = section("dtc", head("FREQUENCY PLAN · dtc", "dtc: delays the reference edge by a code", "dtc") + ptable([
    ("fsr", "190p", "full-scale delay range (s)", "2·T_vco for MASH 1-1; ≈ 1.25·T_vco with half = 1"),
    ("bits", "10", "2^bits steps over fsr", "LSB = fsr/2^bits: 176 fs for 180 ps, 10 b"),
    ("gain", "0.5", "x per unit of code", "T_vco/fsr (code in VCO periods): 0.861 at 180 ps"),
    ("offset", "0", "added to gain·code (full scales)", "centres x: = gain for a ±1 code; 0.5 with half = 1"),
    ("a2, a3", "−0.00865, 0", "INL bow, a polynomial in x", "from the DTC's measured INL; 0 for an ideal DTC"),
    ("sat", "0", "1: clip x to 0..1 − 1/2^bits", "1 to see what an out-of-range code costs"),
    ("jitter", "0", "rms time noise per edge (s)", "the DTC's thermal jitter; 0 turns it off"),
]) + rules([
    ("Delay", "x = floor((gain·code + offset)·2^bits)/2^bits · delay = (x + a2·x² + a3·x³)·fsr"),
    ("In rspll_frac (half = 1)", "gain = offset = 0.456 = T_vco/340 ps (an older fsr): g1 = 1.90 absorbs it; x spans −0.15 … 0.88"),
]), "With the code in VCO periods, the ideal gain is T_vco/fsr. The example still carries the value for a 340 ps full "
    "scale; the LMS scales the code by g1 = 1.90 instead, so it works, but the code spans x = −0.15 … 0.88.")

S["lms"] = section("lms", head("FREQUENCY PLAN · lms", "lms: learns the DTC gain, INL and duty", "lms") + ptable([
    ("mu1", "2^−12", "step size of g1 (gain)", "larger: faster, more ripple; 2^−12 takes ~1 M cycles from 1.0 to 1.90"),
    ("mu2, mu3", "0, 0", "steps of g2, g3 (parabolic, cubic INL)", "turn on when the DTC has INL (a2, a3 ≠ 0)"),
    ("mudc", "0", "step of gdc (duty, half mode)", "1e-6 in rspll_frac; needs divider.h wired"),
    ("g1_0", "1", "starting gain coefficient", "1 when the DTC gain is T_vco/fsr (the example starts at 1)"),
    ("g2_0, g3_0, gdc_0", "0", "starting INL and duty coefficients", "0, or the last run's values to skip settling"),
    ("start", "20 000", "cycles before adapting", "after the loop has locked"),
]) + rules([
    ("Correction", "d = g1·b1 + g2·b2 + g3·b3 + gdc·h  ·  g_i ← g_i + mu_i·e[k−1]·b_i[k−1]"),
    ("Sign e", "a BBPD with the sine spd · slope_spd.e with the slope PD (not a BBPD)"),
]), "Sign-error LMS: the coefficients settle where the PD sign no longer correlates with any of the basis terms. g1 "
    "settles at (T_vco/fsr)/gain, 1.89 for the example (the run gives 1.90).")

# ------------------------------------------------------------------------------------------------ detectors
S["spd"] = section("spd", head("PHASE DETECTORS · spd, sspd", "spd and sspd: a sine, sampled", "spd") + ptable([
    ("amp", "0.5 / 0.3", "sine amplitude at the sampler (V)", "sets the gain: spd 2π·fref·amp V/s; sspd amp V/rad"),
    ("vcm", "0.5", "common mode: the lock-point voltage (V)", "= gm.vref"),
    ("cs", "1p", "sampling capacitor (F): noise √(kT/cs)", "20 µV for 10 pF; 0 makes the sampler noiseless"),
    ("temp", "300", "temperature for kT/C (K)", "300"),
]) + rules([
    ("spd gain", "K = 2π·fref·amp   0.471 V/ns for 0.5 V at 150 MHz"),
    ("sspd", "samples the VCO itself (no ÷N): wire lf_vco.stop to the reference, lf_vco.phi to sspd.phi"),
]) + """<p class="lead in" style="--i:3; width:1550px;">Both lock where the sample equals vcm, at the sine's zero crossing. The divider (or reference) edge is the sampling instant.</p>""",
    "The sine PD's slope at its zero crossing is 2 pi fref amp volts per second of time error. Sub-sampling divides by "
    "nothing, which is why its in-band floor is low.")

S["slope1"] = section("slope1", head("PHASE DETECTORS · slope_spd (1/2)", "slope_spd: the ramp and its lock point", "slope_spd") + ptable([
    ("shape", '"ic"', '"ic": current source; "rc": resistor', "ic: a linear ramp; rc: exactly kT/cs"),
    ("i, ro", "0.5m, 0", "ic: current (A), output resistance (Ω)", "i = K·cs for slope K; ro = 0 is ideal"),
    ("r", "1k", "rc: charging resistor (Ω)", "(vtop − vref)/(K·cs)"),
    ("cs", "1p", "charged by the ramp, holds the sample (F)", "larger: less kT/C, more current"),
    ("v0, vtop", "0.2, 1.0", "reset level; ic compliance / rc supply (V)", "v0 below the lock level by K·t_res"),
    ("win", "0.5", "fraction of T the ramp runs before reset", "keep t_res < win·T"),
    ("vth", "0.5", "comparator threshold for e (V)", "= gm.vref"),
]) + rules([
    ("Slope and lock", "K = i/cs (ic) · (vtop − vref)/(r·cs) (rc) · t_res = (vref − v0)·cs/i"),
    ("rspll_frac_slope", "0.4712 mA into 1 pF from 0.25 V: 0.471 V/ns, t_res = 0.531 ns"),
]), "The loop locks where the sample equals gm.vref, so t_res follows from the start level. Beyond win T the ramp is "
    "in reset: the capture range is finite and acquisition belongs to a separate loop, as in Wu and Mercandelli.")

S["slope2"] = section("slope2", head("PHASE DETECTORS · slope_spd (2/2)", "slope_spd: hold capacitor and noise", "slope_spd") + ptable([
    ("ch", "0", "hold capacitor cs shares into (F); 0 = none", "λ = cs/(cs + ch): an IIR pole in the loop"),
    ("gsrc", "5m", "ic: source transconductance (S)", "2·i/V_eff for a MOS (0.2 V overdrive)"),
    ("gamma", "1", "excess noise factor of the charging element", "1 for a resistor; 0 turns it off"),
    ("rst", "1", "kT/cs of the ramp's reset", "1; 0 turns it off"),
    ("ktc", "1", "kT/C of the cs → ch sharing switch", "acts only with ch > 0"),
    ("temp", "300", "temperature (K)", "300"),
]) + rules([
    ("Per-sample jitter", "reset √(kT/cs)/K: 137 fs · source √(2kT·γ·gsrc·t_res)/i: 305 fs"),
    ("Hold", "IIR λ/(1 − (1−λ)z⁻¹) · sharing kT·(1/cs + 1/ch): set by the smaller capacitor"),
]), "Two capacitors only: cs, which the ramp charges, and the hold ch. The I/C source noise grows with t_res, so keep "
    "the swing to the lock point small against the overdrive. The comparator output e gives the LMS its sign.")

S["bbpd"] = section("bbpd", head("PHASE DETECTORS · bbpd", "bbpd: early or late, nothing else", "bbpd") + ptable([
    ("sigma", "0", "rms input-referred jitter of the decision (s)", "flip-flop noise and metastability window; 0 = ideal"),
]) + rules([
    ("Output", "e = +1 when div ≥ ref (late), −1 when early · terr = div − ref (only for DLF gear shifting)"),
    ("Gain", "≈ √(2/π)/σ_total per second of time error: σ_total is all the jitter at its input"),
]) + """<p class="lead in" style="--i:3; width:1550px;">Its gain depends on the jitter it sees, so loop bandwidth and noise are coupled: check bang-bang loops by simulation (the linear model does not cover them).</p>""",
    "With a sine spd, a BBPD in parallel gives the LMS its sign. With a slope PD it must not: the divider edge is t_res "
    "late at lock, so a BBPD reads late on every cycle.")

# ------------------------------------------------------------------------------------------------ loop
S["gm"] = section("gm", head("LOOP · gm", "gm: sampled voltage to charging current", "gm") + ptable([
    ("gm", "1m", "transconductance (A/V)", "with R and KVCO sets the crossover (previous slide's formula)"),
    ("vref", "0.5", "input that gives zero current (V)", "the PD's lock level: spd.vcm, slope_spd.vth"),
    ("imax", "1m", "current limit, either direction (A)", "imax·R·KVCO = largest proportional frequency step"),
]) + rules([
    ("Transfer", "i = gm·(v − vref), clipped to ±imax"),
    ("Slewing", "rspll_frac: 10 mA·3 kΩ·100 MHz/V = 3 GHz · with 0.1 mA, 30 MHz: large offsets slew"),
]), "imax is the output stage's limit. A small imax makes acquisition slew-limited, which is how the guide's pull-in "
    "study makes the slope PD's finite capture range visible.")

S["loopfilter"] = section("loopfilter", head("LOOP · loop_filter", "loop_filter: the type-II filter", "loop_filter") + ptable([
    ("r", "3k", "series resistor (Ω): the zero", "fz = 1/(2π·R·C1): fc/4 … fc/6 (rule of thumb)"),
    ("c1", "100p", "series (integrating) capacitor (F)", "much larger than c2"),
    ("c2", "7p", "shunt capacitor (F): the ripple pole", "fp = (C1+C2)/(2π·R·C1·C2): 2.5 … 4·fc (54–66° before the hold)"),
    ("duty", "1", "fraction of each cycle the current flows", "1 for a held sampler driving gm"),
    ("v0", "0.5", "starting voltage of both capacitors (V)", "= vco.v0, so the VCO starts at f0"),
    ("steps", "8", "exact sub-steps per reference cycle", "8"),
]) + rules([
    ("rspll_frac", "fz 531 kHz · fp 8.11 MHz · fc 3.089 MHz · PM 55.7°"),
    ("Phase margin", "≈ atan(fc/fz) − atan(fc/fp) − 180°·fc/fref (hold): 55.7°"),
]), "fz at fc/4 to fc/6 and fp at 2.5 to 4 fc give 54 to 66 degrees before the hold. The separate loop_filter and vco "
    "blocks are cycle-averaged: reference and sampler noise reads low above about fref/15; lf_vco is exact.")

S["vco"] = section("vco", head("LOOP · vco, dco", "vco and dco: the oscillator", "vco") + ptable([
    ("f0", "6.44g", "frequency at v = v0 (dco: code 0) (Hz)", "near the channel: the model has no tuning limit"),
    ("kvco", "100meg", "tuning gain (Hz/V)", "the varactor's KVCO; sets fc with gm and R"),
    ("v0", "0.5", "control voltage at f0 (V)", "= loop_filter.v0"),
    ("jitter", "2f", "rms period jitter per VCO cycle (s): white FM", "f·√(10^(L/10)/f0³) from L(f) at offset f"),
    ("duty", "0.5", "fraction of the period high", "only for half-period division (half = 1)"),
    ("kdco", "1g/2^20", "dco: tuning step (Hz per LSB)", "954 Hz/LSB by default"),
]) + rules([
    ("Phase noise", "L(f) = f0³·jitter²/f²   2 fs at 6.44 GHz: −119.7 dBc/Hz at 1 MHz"),
    ("From a datasheet", "−120 dBc/Hz at 1 MHz, 6.44 GHz → jitter = 1.93 fs"),
]), "f = f0 + kvco (v − v0). Only white FM is modelled (no flicker). The dco is the same with a code: f = f0 + kdco code.")

S["lfvco"] = section("lfvco", head("LOOP · lf_vco", "lf_vco: loop filter, VCO and divider in one", "lf_vco") + """
<div class="row in" style="--i:1">""" + ptable([
    ("tp", "0", "gm pulse width (s); 0 = held"),
    ("r, c1", "1k, 400p", "series R–C1: the zero"),
    ("c2", "25p", "shunt capacitor: the pole"),
    ("r3, c3", "0, 0", "extra R3–C3 low-pass (0 = none)"),
], cols=("Filter", "Default", "What it is"), cls="ptab half", i=1) + ptable([
    ("f0, kvco", "6.45g, 50meg", "f = f0 + kvco·(v − v0)"),
    ("v0", "0.5", "f0's voltage; start of every cap"),
    ("jitter", "2f", "period jitter: white FM"),
    ("phi0, duty", "0.5, 0.5", "sub-sampling start phase; duty"),
], cols=("Oscillator", "Default", "What it is"), cls="ptab half", i=1) + "</div>" + rules([
    ("Reference sampling", "leave stop unconnected: lf_vco is the divider; t → spd.div, N ← dsm, qnext to the DTC"),
    ("Sub-sampling", "wire stop to the reference; phi → sspd.phi"),
]) + """<p class="lead in" style="--i:3; width:1550px;">Solved exactly in continuous time between sampling instants, so it stays accurate above fref/15, where loop_filter + vco reads low.</p>""",
    "Same filter values and design rules as loop_filter and vco. tp > 0 models a pulsed gm current. Every VCO edge of "
    "the last pn_cycles cycles is kept for the phase-noise plot.")

S["dlf"] = section("dlf", head("LOOP · dlf", "dlf: the digital PI filter", "dlf") + ptable([
    ("alpha", "1", "integral gain (LSB per decision)", "removes static frequency error; small next to beta"),
    ("beta", "32", "proportional gain (LSB per decision)", "sets the bandwidth (below); some papers swap the names"),
    ("bits, frac", "20, 0", "signed code width; fractional bits kept", "wide enough for the DCO's tuning range"),
    ("th1, ka1, kb1", "100p, 128, 32", "gear 1: while |terr| > th1, × ka1, × kb1", "fast lock; leave terr unwired to turn off"),
    ("th2, ka2, kb2", "200p, 4096, 1024", "gear 2: while |terr| > th2", "the larger gear for large errors"),
]) + rules([
    ("Filter", "integ ← integ + alpha·e · code = beta·e + integ"),
    ("Bandwidth, first order", "fc ≈ K_bb·beta·kdco / (2π·f0),  K_bb = √(2/π)/σ_total: depends on the jitter"),
]), "A bang-bang loop's bandwidth scales with 1/sigma, the jitter at the BBPD, so the loop and its noise are coupled. "
    "Confirm by simulation; the linear model does not cover bang-bang loops.")

# ------------------------------------------------------------------------------------------------ together
S["example"] = section("example", head("PUTTING IT TOGETHER", "rspll_frac, value by value") + ptable([
    ("reference", "pn_dbc −150", "−117.3 dBc/Hz in band at the VCO"),
    ("dsm", "43 + 0.002, order 2, half 1", "6.4503 GHz; range reduction; spur at 299.8 kHz"),
    ("dtc", "fsr 180p, 10 b, gain = offset 0.456", "LSB 176 fs; g1 1.90 absorbs the gain"),
    ("spd", "amp 0.5, cs 10p", "0.471 V/ns; 20 µV kT/C"),
    ("gm", "1m, vref 0.5, imax 10m", "vref = vcm"),
    ("loop_filter", "3k, 100p, 7p", "fz 531 kHz, fp 8.11 MHz"),
    ("vco", "6.44g, 100meg, 2f, duty 0.3", "−119.7 dBc/Hz at 1 MHz; duty for the LMS gdc"),
    ("lms", "mu1 2^−12, mudc 1e-6, start 20 k", "g1 1.90, gdc −0.380"),
], cols=("Block", "Values", "What they give"), cls="ptab ex") + rules([
    ("Result", "fc 3.089 MHz, PM 55.7° · 139.2 fs (10 kHz – 100 MHz), reference 125 fs of it"),
]), "The loop crossover comes from the sampler slope, gm, R and KVCO. The reference floor dominates the jitter.")

S["check"] = section("check", head("PUTTING IT TOGETHER", "Checking a configuration") + """
<div class="grid2 in" style="--i:1">
<div class="callout"><p class="t">Loop</p><p class="d">The dashed linear model and METRICS give fc and PM. Compare with your hand numbers before any noise study.</p></div>
<div class="callout"><p class="t">In-band level</p><p class="d">Flat floor = reference pn_dbc + 20·log10 N, plus the detector's own noise referred the same way.</p></div>
<div class="callout"><p class="t">Noise components</p><p class="d">Each source's curve next to its linear-model value; a large gap means a nonlinearity or a wiring mistake.</p></div>
<div class="callout"><p class="t">Spurs and calibration</p><p class="d">Fractional spurs at frac_q·fref and harmonics; plot lms1.g1 and gdc and see them settle.</p></div>
<div class="callout"><p class="t">Detector in range</p><p class="d">Plot spd.v: it should sit near vref. A slope PD's sample must stay off its rails (v0, vtop).</p></div>
<div class="callout"><p class="t">Run length</p><p class="d">Settled before the last pn_cycles; fmin above a couple of resolution bins.</p></div>
</div>""", "Most configuration errors show up as a loop that does not match the hand crossover, or a noise component that "
    "does not match its linear value.")

S["mistakes"] = section("mistakes", head("PUTTING IT TOGETHER", "Common mistakes") + ptable([
    ("A misspelt parameter", "is dropped without a warning: the block runs at its default", "check the sidebar shows your value"),
    ("150M in the GUI", "means 150 milli (SPICE style)", "write 150meg"),
    ("vth or vref off the lock level", "the loop locks somewhere else; the LMS sign is biased", "vth = gm.vref = spd.vcm"),
    ("A BBPD with a slope PD", "reads late every cycle: the LMS drifts", "wire slope_spd.e to lms.e"),
    ("f0 far from the channel", "long acquisition or no lock: finite capture range", "start f0 near (n_int + frac)·fref"),
    ("qacc with lf_vco", "the DTC cancels the wrong edge", "qnext with lf_vco, qacc with divider"),
    ("cs = 0 on slope_spd", "refused: the ramp needs a capacitor", "cs > 0 (on spd, cs = 0 means noiseless)"),
], cols=("Mistake", "What happens", "Fix"), cls="ptab mk"), "block_params keeps only keys the block defines, so a typo in a "
    "diagram file is silent. The GUI parser follows SPICE, where M is milli.")

ORDER = list(S)
SECTIONS = {"s1": {"description": "How parameters and the simulation settings work, and the order to set a loop up in.", "start": "cover"},
            "s2": {"description": "Frequency plan and timing: reference, dsm and divider, DTC, LMS.", "start": "reference"},
            "s3": {"description": "Phase detectors: sine, slope and bang-bang.", "start": "spd"},
            "s4": {"description": "Loop and oscillator: gm, loop filter, VCO/DCO, lf_vco, digital loop filter.", "start": "gm"},
            "s5": {"description": "The reference design value by value, how to check a configuration, common mistakes.", "start": "example"}}


def main():
    out = HERE / "slides"
    out.mkdir(exist_ok=True)
    for f in out.glob("*.html"):
        f.unlink()
    for sid, h in S.items():
        (out / f"{sid}.html").write_text(h)
    old = HERE / "deck.json"
    at = json.loads(old.read_text())["createdOnFiles"]["at"] if old.exists() else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    deck = {"v": 5, "createdOnFiles": {"v": 1, "at": at}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
            "title": "Configuring PLLSim blocks", "cover": "cover", "order": ORDER, "sections": SECTIONS,
            "faces": {"dm-sans": {"family": "DM Sans", "href": "https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;700&display=swap"},
                      "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap"}},
            "designSystems": []}
    old.write_text(json.dumps(deck))
    print(f"{len(S)} slides in {out}")


if __name__ == "__main__":
    main()
