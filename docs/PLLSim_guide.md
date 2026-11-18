# PLLSim guide

PLLSim is a cycle-by-cycle behavioural simulator for PLLs: you wire blocks (reference, DTC, phase detector, loop filter, oscillator, divider, ΔΣ modulator, calibration) in a diagram, run it, and read jitter, phase noise, spurs and calibration state from the same run. This guide documents the tool through one reference design, [`examples/rspll_frac.json`](../examples/rspll_frac.json) (a fractional-N reference-sampling PLL with a DTC, range reduction and an LMS calibration), then documents the **slope sampling PD** (`slope_spd`), a phase detector whose reference is a voltage ramp, charged by a current source (I/C) or through a resistor (RC), instead of a sine.

> Every number in the reference-design and slope-PD sections comes from a run of the code in this repository (seed 1, 3 M cycles unless stated). `docs/make_guide_figures.py` and `docs/slope_spd_study.py` regenerate the figures and write the numbers to `docs/guide/results.json` and `docs/slope_spd/results.json`.

**Contents**
1. [What it does and how to run it](#1-what-it-does-and-how-to-run-it)
2. [Concepts](#2-concepts)
3. [The reference design: `rspll_frac`](#3-the-reference-design-rspll_frac)
4. [Reading a run](#4-reading-a-run)
5. [The slope sampling PD](#5-the-slope-sampling-pd)
6. [Papers in the Dropbox folder, and what PLLSim takes from each](#6-papers-in-the-dropbox-folder-and-what-pllsim-takes-from-each)
7. [Tests and validation](#7-tests-and-validation)
8. [Block reference](#8-block-reference)
9. [Open items](#9-open-items)

---

## 1. What it does and how to run it

![PLLSim GUI with rspll_frac open: block diagram on top, METRICS panel below (jitter, noise components, linear model, spurs, parameters)](guide/rspll_frac_gui.png)

```bash
python3 -m pip install --user -r requirements.txt     # numpy, scipy, matplotlib, pyqtgraph, PyQt5/6
python3 pllsim_gui.py examples/rspll_frac.json         # GUI: F5 runs, then every noise source is re-run alone
python3 -m pllsim examples/rspll_frac.json             # no GUI: prints jitter, components, spurs; saves runs/rspll_frac_pn.png
```

Command-line options: `--cycles N`, `--seed S`, `--set block.param=value ...`, `--plot PATH`, `--no-plot`, `--no-contrib` (skip the per-source re-runs), `--serial` (re-runs one after another, lower memory). In a script:

```python
from pllsim import load_library, load_diagram, run, phase_noise
lib, _ = load_library("blocks")
d = load_diagram("examples/rspll_frac.json")
r = run(d, lib)
f, L, jitter, f0 = phase_noise(r.edges["divider1"], 10e3, 100e6)      # L in dBc/Hz, jitter in s
r.signals["lms1.g1"]         # one value per cycle for every digital / voltage output
r.times["dtc.t_d"]           # edge times of the last pn_cycles cycles for every time output
```

**Memory.** A 3 M-cycle run keeps the per-cycle signals and one pre-drawn noise list per noisy block (96 MB per list at 3 M cycles; `slope_spd` keeps one per noise source that is on): about 1 GB. The phase-noise report re-runs every noise source in worker processes (one per source plus one with no random noise), roughly 0.8 GB each; use `--serial` or `--no-contrib` on a small machine.

## 2. Concepts

**One step per reference cycle.** The engine calls every block's `step()` once per reference period, in signal-flow order, and passes values along the wires. A block is one Python file in `blocks/`: dictionaries `inputs`, `outputs`, `params` and a `step(b, ...)` function; its docstring is the tooltip. Writing a block: README, *Writing a block*, and the slide deck in [`docs/slides/`](slides/README.md).

**Wire kinds.**

| kind | carries | recorded |
|---|---|---|
| `time` | absolute edge time (s) | last `pn_cycles` cycles, for phase noise |
| `digital` | a number (code, decision) | every cycle |
| `voltage`, `current` | V, A | voltage every cycle |
| `clock` | `(period, rms period jitter, duty)` of an oscillator | not plotted |

**Latency.** A feedback loop needs one `registered` output or `delayed` input. In `rspll_frac` the divider's output `div` is registered: the phase detector reads, in cycle k, the divider edge made in cycle k−1. The ΔΣ's `qacc` output is built for exactly that alignment (see §3.3).

**Noise sources and contributions.** A block lists its noise parameters and the value that switches each off (`noise = {"cs": 0.0}`). After a run PLLSim re-runs the diagram once per source with the others off, plus once with no random noise (ΔΣ, DTC quantization and INL, limit cycles). These are the coloured curves in the report. With a BBPD in the loop (here only to give the LMS a sign) every single-source run still carries the deterministic part. The loop is linear, so the deterministic edge sequence is the same in every run and **t_source − t_no-noise, edge by edge, is that source's own contribution**; its jitter is the *net* number used below (`pllsim/report.py` does this when the loop has no BBPD; `docs/slope_spd_study.py::edge_nets` does it here). With the LMS frozen it is exact; with the LMS adapting (the 3 M-cycle examples) the runs' calibration differs slightly, so it is approximate. Subtracting in power, √(run² − no-noise²), is not equivalent: it keeps a cross term 2⟨deterministic, source⟩ that is several % of a 13 – 40 fs source next to a 52 fs deterministic part (measured on a short run: hold kT/C 13.5 fs by power vs 13.1 fs by edges, 13.1 fs in the linear model).

**Conventions** (as in `pllsim/linear.py`): phase in rad of VCO phase; L(f) = one-sided S_φ / 2 = two-sided S_φ (dBc/Hz); jitter σ_t = √(2∫L df) / (2π f_vco) over [fmin, fmax] = 10 kHz … 100 MHz; a divider edge reads 20·log₁₀N below the oscillator in band. Spurs are listed as integrated power in dBc (resolution-independent).

## 3. The reference design: `rspll_frac`

### 3.1 What it is

A 6.4503 GHz fractional-N PLL, fref = 150 MHz, N̄ = 43 + 262/2¹⁷ = 43.001999. The divider output edge **samples the reference** (reference-sampling PD), which is linear near lock with a gain of amp/N volts per radian of VCO phase; a DTC in the reference path cancels the ΔΣ quantization error before it reaches the sampler; an LMS loop calibrates the DTC from a bang-bang detector that runs in parallel just to give a sign.

![rspll_frac block diagram: reference, DTC, sampling PD, gm, loop filter, VCO, registered divider, MASH DSM, sign-LMS and BBPD](guide/block_diagram.png)

| Quantity | Value | Where |
|---|---|---|
| fref, N̄, f_vco | 150 MHz, 43.001999, 6.4502998 GHz | `sim.fref`, `dsm`, measured edge rate |
| fractional word | α = 262/2¹⁷ = 0.0019989 (half mode doubles the word) → spur at α·fref = 299.8 kHz | `dsm` |
| ΔΣ | MASH 1-1, 16-bit, `half = 1` (half-period counting, DTC range reduction) | `dsm` |
| VCO | f0 = 6.44 GHz at v0 = 0.5 V (10.3 MHz below the channel; the loop pulls it in), KVCO = 100 MHz/V, 2 fs period jitter, **duty 0.3** | `vco1` |
| DTC | 10 bit over FSR = 180 ps (LSB 0.176 ps), 2nd-order INL a2 = −8.65e-3, gain = offset = 0.456 | `dtc` |
| Sampling PD | sine, amp 0.5 V → gain 2π·fref·amp = 0.471 V/ns; kT/C on 10 pF | `spd` |
| gm | 1 mS, vref 0.5 V, limit 10 mA | `gm` |
| Loop filter | R = 3 kΩ, C1 = 100 pF, C2 = 7 pF | `loop_filter1` |
| Loop (linear model) | **fc = 3.089 MHz, phase margin 55.7°**, closed-loop peaking +1.37 dB | `pllsim/linear.py` |
| Reference | −150 dBc/Hz white floor → −117.3 dBc/Hz at the output in band (+20·log₁₀43) | `ref` |
| LMS | mu1 = 2⁻¹² (gain), mudc = 1e-6 (duty term), starts at cycle 20 000 from g1 = 1, gdc = 0 | `lms1` |

### 3.2 Block by block

| Block | Role in this loop | Key behaviour |
|---|---|---|
| `reference` | edge k at k·T plus white timing noise | `pn_dbc` is a single-sided white floor at fref; rms timing σ = √(10^(pn/10)·fref)/(2π fref) |
| `dtc` | delays the reference edge by the divider's quantization error | `x = floor((gain·code + offset)·2^bits)/2^bits`, `delay = (x + a2·x² + a3·x³)·fsr`; `sat = 1` would clip x to 0 … 1 |
| `spd` | the divider edge samples a sine on the DTC output | `v = vcm + amp·sin(2π fref (t_div − t_ref)) + kT/C`; held for the cycle |
| `gm` | v → current into the loop filter | `i = gm (v − vref)`, clipped to ±imax |
| `loop_filter` | R–C1 ∥ C2 type-II filter, exact per cycle (matrix exponential, `steps` sub-steps), outputs the cycle-average control voltage | exact at the sampling instants; reference and sampler noise read low above ≈ fref/15 (README, *Analog sampling PLLs*) |
| `vco` | f = f0 + KVCO (v − v0); sends a `clock` wire (T, jitter, duty) | white FM: L(f) = f0³σ²/f² |
| `divider` | counts oscillator periods (or half periods) and outputs the stop edge; registered | `h` flags edges that stop on a falling edge (duty-cycle error) |
| `dsm` | MASH 1-1 picks N each cycle; outputs `qacc` | `qacc` is the running error of the N values already applied, in oscillator periods: the divider edge the PD reads this cycle is late by `qacc·T_vco` |
| `lms` | sign-error LMS: `d = g1·q + gdc·h` (+ optional INL terms) | `g1 += mu1·e[k−1]·q[k−1]`; settles at T_vco/(gain·fsr) for g1 and ≈ (duty − 0.5)·g1 for gdc |
| `bbpd` | `e = +1` if the divider edge is late | its only job here is the LMS sign |

### 3.3 Wiring details that matter

- **`dsm.qacc` (not `qnext`) feeds the LMS** because the divider is registered. With the lf_vco core use `qnext` instead (README, *Fractional spurs*).
- **DTC code scaling.** The LMS output `d` is in oscillator periods × g1; `x = gain·d + offset` with `gain = offset = 0.456`, which equals 1/(f_vco·340 ps): the value for the earlier FSR of 340 ps. With FSR = 180 ps the ideal `g1` is T_vco / (gain·fsr) = 1.889, and the LMS finds it.
- **Half-period counting** halves the ΔΣ error range (about ±0.5 T_vco instead of ±1) and so the DTC range; the price is that a falling edge sits (duty − 0.5)·T_vco from where a 50 % clock would put it. With duty = 0.3 that is −0.2 T_vco = −31 ps on every falling-edge cycle, which the `gdc` term of the LMS corrects through the DTC.
- **BBPD on the same edges as the sampler.** `bbpd1` compares `dtc.t_d` with `divider1.div`. That works because the sine PD locks at zero time error. A slope PD locks with the divider edge t_res after the DTC edge, so a BBPD there would hand the LMS a constant sign; `slope_spd` has its own comparator output `e` (the sign of the sample against the lock level, as in Wu et al. and Jin et al.), and `rspll_frac_slope` wires that to the LMS instead (§5).

## 4. Reading a run

### 4.1 Phase noise, components, spurs

![Phase-noise report of rspll_frac: total (blue), reference, kT/C, VCO and no-noise components, dashed linear model, spurs](guide/rspll_frac_pn.png)

Measured on this design (3 M cycles, 100 k analysed, seed 1; the run takes 30 s, the report adds 33 s with 4 worker processes: reference, VCO, sampler and the no-noise run):

| | rms jitter, 10 kHz – 100 MHz | net of the deterministic part (edge by edge, §2) | linear model |
|---|---|---|---|
| **total** | **139.2 fs** | | 128.9 fs (noise only) |
| reference (−150 dBc/Hz) | 134.9 fs alone | 125.1 fs | 124.3 fs |
| VCO (2 fs period jitter) | 61.1 fs alone | 32.2 fs | 31.8 fs |
| sampler kT/C (10 pF) | 54.1 fs alone | 14.5 fs | 13.1 fs |
| no random noise (ΔΣ residue, DTC step and INL, duty) | 52.2 fs | 52.2 fs | not in the model |
| sum of the nets in power | 140.1 fs | | |

The nets are approximate here: the LMS adapts in these runs, so each single-source run has a slightly different calibration history, which the subtraction cannot remove (with the LMS frozen it is exact, §5.6). That is why the sum of the nets is 140.1 fs against the total of 139.2 fs.

- **Spurs:** 301.4 kHz at −57.9 dBc (the fractional spur, set by the DTC's INL bow) and 596.7 kHz at −63.8 dBc. The dashed linear model is the noise model only (reference, VCO, sampler), so the spurs are in the total and in the no-noise run, not in the dashed curves.
- **Why the GUI says "they do not add up".** The loop has a BBPD, so each single-source run still contains the deterministic 52.2 fs. The root sum of squares of the raw runs reads 142 %; the nets above add to 101 % of the total power.1 %.
- **Reading the budget.** The in-band floor is the reference (−117.3 dBc/Hz) with the detector and VCO well below it; the deterministic residue is the second largest item, and it is a DTC problem (INL and LSB), not a noise one.

### 4.2 DTC cancels the ΔΣ error, and the LMS finds the gain

![LMS convergence of g1 and gdc, and the DTC range used](guide/lms_convergence.png)

- g1 goes 1.000 → 1.336 (100 k cycles) → 1.520 (300 k) → 1.903 (1 M) → **1.901** (last 200 k of 3 M). The ideal is T_vco/(gain·fsr) = 1.889; the 0.6 % difference is the INL bow, which the gain absorbs. gdc ends at **−0.380** against (duty − 0.5)·g1 = −0.378. Convergence takes about 1 M cycles (6.7 ms); gdc is slower because mudc is 1e-6.
- The right panel is a flag on the design as edited (§9): the code spans **x = −0.148 … +0.880** of the DTC's full scale, so on its low side the model asks for a delay below zero, which `sat = 0` allows and a real DTC would not.

![Time error at the sampler with no DTC action, a wrong gain, and the calibrated code (noise off)](guide/qn_cancellation.png)

With every random source off, the time error between the DTC output and the divider edge (what the sampler sees) is 34.5 ps rms with the DTC doing nothing, 19.9 ps with g1 = 1 and no duty term, and **78 fs rms** (0.65 ps peak to peak) with the converged coefficients.

### 4.3 The linear model

![Loop gain, phase and noise transfer from pllsim/linear.py for rspll_frac](guide/linear_model.png)

`pllsim/linear.py` builds the sampled-data model from the diagram: G(f) = kpd·gm·Z(f)·KVCO/(jf) with kpd = amp/N V per rad of VCO phase, L(f) = Σₙ G(f + n·fref), H = G/(1+L). Reference and sampler noise reach the output through |H|², the VCO through |1−H|² plus folded images. At the spur offset |H| = +0.36 dB, so an in-band spur passes the loop at full strength; out of band the loop attenuates it (README, *Fractional spurs*, with a 1.4 MHz loop: 28.5 dB at 15 MHz). The step response of the timestamp model agrees with 1/(1+L(z)) to 2e-6 of the step (`tests/test_step.py`).

## 5. The slope sampling PD

### 5.1 Idea

The sine PD's gain is 2π·fref·A: it depends on the reference swing A and on fref. A **slope generator** turns the reference edge into a voltage ramp and the divider edge samples it (Wu et al., JSSC 2019, Fig. 1(c): "the rising edge of CLK_DTC triggers a well-defined voltage ramp"; Liao and Dai, JSSC 2021; Jin et al., RFIC 2021). The gain is the ramp's slope at the lock point, a design choice. Two ways to make the ramp, both in the literature:

- **I/C**: a current source charges (or discharges) a capacitor: a straight ramp, slope I/C (Liao and Dai's linear sampler; Jin et al.'s current-mirror Slope Gen). A finite output resistance bends it (Liao and Dai, eq. 6).
- **RC**: a resistor charges the capacitor toward a supply: an exponential ramp whose slope falls as it rises (Wu et al., Sec. IV-B: "it is beneficial to use an RC charging for ramp generation, similar to the DTC delay stage"; Liu et al., JSSC 2026, eq. 1, a discharge).

The price is the ramp's own noise: what the charging element injects while the ramp runs, and the kT/C of resetting the capacitor.

**Why this is the buildable detector.** A DTC outputs an *edge*, so in a DTC-based sampling PLL the sampler cannot see a sine: a slope generator after the DTC turns the edge into a ramp. The sine in `rspll_frac`'s `spd` is the idealized detector, and `slope_spd` is one that can be built. The comparison below is the cost of making the detector's reference realizable.

### 5.2 The block (`blocks/slope_spd.py`)

Drop-in for `spd` (same `ref`, `div` inputs and `v` output, plus a comparator output `e`). The reference-path edge (after the DTC) starts the ramp from its reset level `v0`; the divider edge samples it. Both shapes are one equation, t counted from the reference edge:

    v(t) = vf + (v0 − vf)·e^(−t/τ)
    ic:  vf = v0 + i·ro,  τ = ro·c        (ro = 0: v(t) = v0 + (i/c)·t; the ramp stops at the compliance limit vtop)
    rc:  vf = vtop,       τ = r·c         (vtop is the supply the resistor charges toward)

The output is the sampled voltage itself, so the loop **locks where the sample equals `gm.vref`**: the ramp has run

    t_res = τ·ln((vf − v0)/(vf − vref))        (ideal source: (vref − v0)·c/i)

when it is sampled. That is Liao and Dai's t_res = (V_charge − V_ref)/S: a consequence of the start level and the lock level, not a free parameter. The gain is the slope there, K = (vf − vref)/τ (i/c for an ideal source), in V per second of time error; Wu et al.'s K_SPD = K_slope/(2π·fref) per rad of reference phase. A falling ramp (i < 0, or vtop < v0) has a negative gain: give the gm stage a negative gm.

![The characteristics at equal slope at the lock point](slope_spd/characteristic.png)

*Sampled voltage against the time from the DTC edge to the divider edge. All slope variants have 0.471 V/ns at 0.5 V (the sine PD's gain at amp = 0.5 V); they lock t_res late: 0.531 ns (ideal I/C), 0.489 ns (r_out = 3 kΩ), 0.430 ns (RC). The sine locks at zero.*

| Parameter | Default | Meaning |
|---|---|---|
| `shape` | "ic" | "ic": current source; "rc": resistor |
| `i`, `ro` | 0.5 mA, 0 | ic: current at the start of the ramp (negative for a discharge) and the source's output resistance (0 = ideal) |
| `r` | 1 kΩ | rc: charging resistor |
| `cs` | 1 pF | sampling capacitor: the ramp charges it, the divider edge stops the charging and it holds the sample (count everything on that node) |
| `v0`, `vtop` | 0.2 V, 1.0 V | reset level; ic: compliance limit where the source stops, rc: the supply it charges toward |
| `win` | 0.5 | the fraction of the period the ramp runs before its reset (the window, below) |
| `ch` | 0 | hold capacitor that `cs` shares its charge with once per cycle (0 = none), below |
| `vth` | 0.5 V | comparator threshold for `e`: set it to `gm.vref` |
| `gsrc`, `gamma` | 5 mS, 1 | ic: transconductance of the current source (2I/V_eff for a MOS); excess noise factor of the charging element (1 for a resistor). `gamma = 0` switches its noise off |
| `rst`, `ktc` | 1, 1 | kT/cs of the ramp reset; kT/C of the charge-sharing switch (acts only with `ch` > 0) |

- **The window (far from lock).** Every reference edge starts a ramp, which is reset `win`·T later; the divider edge samples whatever is there, (div − ref) mod T into the ramp, or `v0` past the reset. This is the plain sampling PD of Wu et al. and Mercandelli et al.: no PFD in front. A divider edge more than `win`·T late reads `v0` and pushes the wrong way, so the capture range is finite, and as in those designs frequency acquisition belongs to a separate loop (Mercandelli et al.'s all-digital coarse tuning). Jin et al.'s PFD gating is not modelled.
- **Noise.** Each cycle the ramp restarts from its reset, so the noise is white from cycle to cycle. The ramp node is an Ornstein–Uhlenbeck process: current noise of one-sided density S into c, with the node's own time constant τ. At the sample,

      var(t) = kT/cs·e^(−2t/τ)  +  S·τ/(4cs²)·(1 − e^(−2t/τ))
               reset (rst)       charging element (gamma)

  with S = 4kTγ·gsrc for the current source and 4kTγ/r for the resistor. For an ideal source the second term is the integral of white noise, 2kTγ·gsrc·t/cs² (it uses the two-sided density S/2), and the reset stays kT/cs; `ro` is the slope of the source's I–V curve, not a resistor, and adds no noise of its own. For the RC with γ = 1 the two terms add to **exactly kT/cs at every t** (equipartition; Liu et al., eq. 24): the reset decays as the resistor's noise builds up. Stopping the charge at the divider edge (the source switched off, or the switch in series with the resistor opened, as in Liu et al.) adds no kT/C of its own: it freezes the ramp's noise, which var(t) already holds. In time, σ_t² = var/K².
- **Sampling and hold: two capacitors.** `cs` is the sampling capacitor: the ramp charges it and the divider edge stops the charging, so it holds the sample, as in every design read here (Mercandelli et al.'s C1, Wu et al.'s and Liu et al.'s CS1, Jin et al.'s C_CHG, Liao and Dai's sampling capacitor); none taps a separate capacitor off a larger ramp node. `ch > 0`: once per cycle `cs` shares its charge with the hold capacitor `ch` that drives the gm stage, v[k] = λ·sample[k] + (1−λ)·v[k−1] with λ = cs/(cs + ch) (Wu et al., eq. 5, without its half-cycle delay, which would cost 180·fc/fref degrees of phase margin; Wu et al.: CS1 = CS2 = 200 fF, λ = 0.5; Jin et al.: 1 pF into 0.17 pF, λ = 0.855; Mercandelli et al.: C1 = 250 fF into the loop-filter capacitor C2 = 750 fF, λ = 0.25): a first-order IIR in the loop. `ch = 0`: no hold stage, the gm stage reads `cs` (Liao and Dai). **The sharing switch's kT/C:** it opens between `cs` and `ch`, which are otherwise floating, so the charge on the pair is fixed and the switch's noise drives only their difference, kT over the two in series. That leaves λ·kT/ch on `ch`, kT·(1/cs + 1/ch) referred to the sample, which is **set by the smaller capacitor**: between kT/min (one much smaller) and 2·kT/min (equal). With the RC ramp (γ = 1) the hold settles to exactly kT/ch. The kT/(cs + ch) used by the earlier version of this block and by `validation/blocks/ramp_spd.py` is right only for cs = ch: for Jin et al.'s 1 pF into 0.17 pF it is 5.9× too small.
- **Comparator.** `e` is the sign of this cycle's sample against `vth`, +1 when the divider edge is late: the phase-error sign the LMS needs (Wu et al. and Jin et al. both take it from a comparator on the sampled voltage). A BBPD on the DTC and divider edges does not work here, since at lock the divider edge is t_res late and the BBPD would always say "late".
- **Linear model.** `linear.slope_lock` finds t_res and K at `gm.vref` and the noise there; `pd_model` maps the block to a sine PD with amp = K/(2π·fref) (the same loop gain), multiplies the loop gain by λ/(1 − (1−λ)z⁻¹) (it is periodic in fref, so it factors out of the alias sum), and adds three white sources referred to the sampled voltage: `ramp source`, `ramp reset` and `sampler` (kT·(1/cs + 1/ch) with a hold capacitor, 0 without; the sharing noise enters after λ, so λ·kT/ch is referred through 1/λ²). `from_diagram`, the dashed overlay and the report's colours know them.
- **Random numbers.** The block draws four lists per run, always, so switching a source off does not move any other block's random numbers; a block that resets after it in signal-flow order sees a different realization than after `spd`.
- **Not modelled:** flicker noise of the ramp source (it would move the slope slowly: a 1/f time error t_res·δI/I), charge injection and clock feedthrough (a constant offset the loop absorbs), the source's turn-on delay, hold droop and leakage, comparator noise and offset, a DAC-set ramp start (Jin et al.'s merged CS-DTC) and a code-set capacitor (Liu et al.'s variable slope).

### 5.3 Checks against the references (all pass)

`tests/test_slope_spd.py` (50 checks, about 1 min) and `tests/slope_crosscheck.py` (about 5 min):

| Check | Result |
|---|---|
| Ramp of each shape against v(t) = vf + (v0 − vf)·e^(−t/τ) written out separately; sample at t_res = vref; slope there = K; comparator sign; rail; both windows; a falling ramp | exact (≤ 2e-13 V; slope to 1e-4) |
| Liao and Dai eq. (6): a current source with output resistance R_S discharging C_S | exact (4e-13 V) |
| Liu et al. eq. (1)–(2): RC discharge V_DD·e^(−t/RC) and its delay to a threshold RC·ln(V_DD/V_th) | exact; 554.52 ps |
| Each noise source of the block (200 k cycles) against the closed form, for ideal I/C, I/C with r_out and RC | within 0.24 % (source) and 0.51 % (reset); tolerance 1.3 % |
| The closed form against an **Euler–Maruyama simulation of the circuit**, C·dv/dt = I(v) + i_n with white i_n (100 k trials), at 0.2, 0.6 and 1.5 ns | within 1.3 % for every shape |
| RC with γ = 1: reset + resistor at any sample level | kT/C exactly: 4.142e-9 V² at 1 pF |
| Liu et al. eq. (24) V_n² = kT/C_total and eq. (25) σ_t² = kT·R²·C_total/V_SAMP0² | exact (101.8 µV rms, 180.9 fs rms for 2 kΩ, 400 fF, 0.9 → 0.45 V) |
| Liao and Dai eq. (1): 0.5 mA into 500 fF at 8 GHz | 1 GV/s, β = 0.01989 V/rad |
| Liao and Dai eq. (3): in-band sampler noise kT·C·ω²/(I²·fref)·(1 + X·γ·gm·t_res/C) | matches with **X = 2**; the printed X = 4 is 1.9 dB (t_res = 62.5 ps) to 2.7 dB (300 ps) higher, see below |
| Wu et al. eq. (1): K_SPD = K_slope/(2π·fref) for 5 GV/s at 104 MHz | 7.652 V/rad (they round to 48/2π = 7.639) |
| Wu et al. eq. (5): two-stage sampler as an IIR, and Jin et al.'s 1 pF → 0.17 pF | step response 1 − (1−λ)^(k+1) exactly, λ = 0.5 and 0.855 |
| Wu et al.: "200 fF … keep the sampler PN floor below −170 dBc/Hz" (RC ramp on CS1 = 200 fF, shared into CS2 = 200 fF) | kT/CS1 (the RC's equipartition): −174.7 dBc/Hz (reference phase); with the CS2 sharing, 3kT/200 fF: −169.9 |
| Charge sharing against an **Euler–Maruyama simulation of a noisy switch between two floating capacitors**, either one the smaller: 1 pF into 0.17 pF (Jin et al.), 0.2 pF into 1 pF | per-cycle noise on ch 2.084e-8 vs 2.084e-8 V² (λ·kT/ch; kT/(cs+ch) would be 3.54e-9) and 7.00e-10 vs 6.91e-10 V²; the linear model's sampler term = circuit/λ² = kT/C_series within 0.1 % |
| RC ramp shared into a hold: reset + resistor + sharing switch, 0.2 pF into 1 pF and 1 pF into 0.17 pF | the hold settles to kT/ch (equipartition): 4.118e-9 vs 4.142e-9 V² (tol 3 %), 2.436e-8 vs 2.436e-8 V² |
| Linear model: loop gain = the sine PD's × λ/(1 − (1−λ)z⁻¹); in-band `ramp source` and `ramp reset` against the hand values | to 1e-10; −119.91 and −126.90 dBc/Hz both ways |
| Reference phase step, noise off, against 1/(1+L(z)): ideal I/C, I/C with r_out, RC, a reset at T/4, I/C with Jin's hold, RC with Wu's two-stage sampler | worst 3.8e-6 of the step |
| Noise cross-check, timestamp vs sampled-data model, 5 sources × 2 loops (ideal I/C on 1 pF shared into a 0.17 pF hold, fc 1.42 MHz; RC on CS1 = 200 fF shared into CS2 = 200 fF (Wu et al.), fc 12.25 MHz, PM 33°) | every group within the estimator scatter (\|z\| ≤ 3.9); e.g. ramp source 55.27 vs 55.25 fs and 163.70 vs 162.97 fs, ramp reset 24.52 vs 24.71 and 144.69 vs 145.76 fs, sampler (the sharing switch, set by the smaller capacitor) 64.84 vs 64.82 and 309.57 vs 309.01 fs |

**Liao and Dai's factor.** Their eq. (2) writes the current-source term as 4kTγ·gm·t_res/C_S². One device's white current noise of one-sided density 4kTγ·gm has autocorrelation 2kTγ·gm·δ(τ), so the charge it puts on C in t has variance 2kTγ·gm·t, half of that: the Euler–Maruyama simulation above confirms it, and the same convention gives kT/C for the RC (with 4 it would give 2kT/C, breaking equipartition). A 1:1 current mirror also copies its reference device's noise, which doubles the output noise, so their 4 may count the mirror; γ absorbs it either way, and neither γ nor gm is stated, so the paper's numbers do not decide it. The block uses 2 per device (set γ = 2 for a 1:1 mirror). The log of the cross-check is `docs/slope_spd/crosscheck_log.txt`.

### 5.4 On the reference design

`examples/rspll_frac_slope.json` is the current `rspll_frac.json` with three changes: `spd` replaced by `slope_spd` (ideal I/C, i = 0.4712 mA into cs = 1 pF from v0 = 0.25 V, so 0.4712 V/ns at the 0.5 V lock level, the sine PD's gain; t_res = 0.531 ns; gsrc = 2I/0.2 V; reset kT/cs on; no hold capacitor, so `ktc` off), the BBPD removed, and the LMS sign taken from `spd.e`. `gm.vref` stays 0.5 V. The loop gain, bandwidth and phase margin are those of the sine example.

![Sine PD and slope PD: total phase noise, and the noise budget](guide/sine_vs_slope.png)

| 3 M cycles, seed 1, 10 kHz – 100 MHz | sine PD (`rspll_frac`) | slope PD (`rspll_frac_slope`) | slope, linear model |
|---|---|---|---|
| **total jitter** | **139.2 fs** | **171.6 fs** | 163.4 fs (noise only) |
| reference (−150 dBc/Hz) | 125.1 fs | 125.0 fs | 124.2 fs |
| VCO (2 fs period jitter) | 32.2 fs | 32.4 fs | 31.8 fs |
| hold kT/C | 14.5 fs (10 pF) | none (no hold stage) | – |
| **ramp current source** (σ_t = 305 fs per sample, −119.9 dBc/Hz in band) | – | **93.2 fs** | 92.3 fs |
| **ramp reset kT/c**, 1 pF (137 fs, −126.9 dBc/Hz) | – | **42.3 fs** | 41.3 fs |
| deterministic (ΔΣ residue, DTC step and INL, duty) | 52.2 fs | 52.3 fs | not in the model |
| sum of the above in power | 140.1 fs | 172.9 fs | |
| fractional spur at 301.4 kHz | −57.9 dBc | −58.1 dBc | |
| loop fc, PM (linear model) | 3.089 MHz, 55.7° | 3.089 MHz, 55.7° | |
| LMS g1, gdc (last 200 k cycles) | 1.9009, −0.3801 (BBPD sign) | 1.9009, −0.3801 (comparator sign) | |

(Each single-source run carries the deterministic part, so each jitter is shown net: that run minus the no-noise run, edge by edge (§2). The LMS adapts in these runs, so the subtraction is approximate: the nets add to 172.9 fs against the total of 171.6 fs.)

![METRICS tab for rspll_frac_slope: each noise component next to its linear-model value](guide/rspll_frac_slope_gui.png)

- **Only the detector's own noise differs**: same loop, same spur (it is the DTC's INL, untouched by the detector), and the LMS converges to the same coefficients from the comparator's sign as from the BBPD's. The ramp adds 102 fs in power (current source 93 fs, reset 42 fs) and drops the sine example's 10 pF hold term (15 fs), taking the total from 139 to 172 fs.
- **Where it comes from.** The current source is gsrc = 2I/0.2 V = 4.7 mS integrated for t_res = 0.53 ns: 2γ·gsrc·t_res/cs = 5 times the reset's kT/cs. The in-band levels are −119.9 and −126.9 dBc/Hz against the reference's −117.3. With a DTC in front the sampler only spans the residual (0.65 ps peak to peak, §4.2), so t_res is not set by the signal; it is the start level's distance below the lock level. §5.6 shows what shortening it or switching to an RC ramp buys.
- **The comparator's sign is what makes the LMS work here.** A BBPD on `dtc.t_d` and `divider1.div` would read "late" on every cycle (the divider edge is 0.53 ns late at lock) and drive g1 away.

### 5.5 Acquisition

The VCO starts off the channel with the LMS frozen at its converged values. Lock means the 20-cycle average of the control voltage stays within 5 mV of the value expected for that offset (500 kHz of VCO frequency) for the rest of a 400 k-cycle run; the lock time is that of the frequency, not the phase. The model's VCO has no tuning limit, so the large offsets test the detector, not a chip (`docs/slope_spd_study.py pullin`).

![Control voltage during acquisition, VCO 10 MHz and 160 MHz above the channel](guide/acquisition.png)

| lock time (µs), VCO off by (MHz) | −160 | −80 | −40 | −20 | −10 | −5 | +5 | +10 | +20 | +40 | +80 | +160 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sine | 1.09 | 0.94 | 0.78 | 0.62 | 0.47 | 0.34 | 0.19 | 0.36 | 0.57 | 0.75 | 0.93 | 1.09 |
| slope, I/C | 1.12 | 0.98 | 0.85 | 0.73 | 0.66 | 0.61 | 0.44 | 0.34 | 0.21 | 0.63 | 0.85 | 1.59 |
| slope, RC | 0.97 | 0.95 | 0.83 | 0.71 | 0.63 | 0.57 | 0.36 | 0.29 | 0.36 | 0.67 | 0.87 | 1.57 |
| *gm current limited to 0.1 mA:* | | | | | | | | | | | | |
| sine | 7.15 | 1.89 | 0.73 | 0.62 | 0.47 | 0.34 | 0.19 | 0.36 | 0.57 | 0.71 | 1.85 | 7.27 |
| slope, I/C | **no lock** | 2.39 | 0.66 | 0.74 | 0.67 | 0.63 | 0.51 | 0.45 | 0.44 | 0.73 | 1.93 | 4.77 |
| slope, RC | **no lock** | 2.29 | 0.65 | 0.73 | 0.65 | 0.60 | 0.44 | 0.39 | 0.32 | 0.67 | 1.91 | 4.97 |

- **With the example's gm stage every variant locks from every offset.** The gm current is bounded by the detector's swing, gm·(vtop − vref) = 0.5 mA (gm.imax is 10 mA), and through R that corrects up to 3 kΩ × 0.5 mA × 100 MHz/V = 150 MHz within a cycle or two, before the time error reaches the ramp's reset at T/2.
- **With the current limited to 0.1 mA** (30 MHz through the proportional path), the large offsets slip cycles and the window decides. From 160 MHz **below** the channel the slope PD (I/C or RC) **does not lock**: a divider edge more than T/2 late reads the reset level and pushes the wrong way, and with the current clipped the beat average does too, so the control voltage runs away (to −14 V and −8.7 V here; the model's VCO has no tuning limit). From above, the same average points the right way and it locks, in 4.8 – 5.0 µs against the sine's 7.3 µs. This is the finite capture range of a plain sampling PD, and why Wu et al. and Mercandelli et al. pair it with a separate frequency-acquisition loop (Mercandelli et al.'s all-digital coarse tuning) rather than a PFD.
- **Near the channel the slope PD is 0.1 – 0.4 µs slower than the sine.** It powers up with the edges aligned and has to walk the divider edge t_res = 0.53 ns late (3.4 VCO periods) before it locks; the sine already sits at its lock point.
- **Its pull is asymmetric.** The sample can go 0.25 V below the lock level (to v0) but 0.5 V above it (to vtop), so the gm stage pulls the VCO down with at most 0.25 mA and up with 0.5 mA: from 160 MHz above the channel the control voltage slews down at half the rate and overshoots (figure, right), 1.59 µs against 1.12 µs from below. A lower v0 (longer t_res, more source noise) or a lock level nearer the middle of the swing would even it out.

### 5.6 Sizing: I/C against RC

Linear model on the reference design (every variant at 0.471 V/ns at 0.5 V; `docs/slope_spd_study.py noise`), checked by four timestamp runs (1 M cycles, LMS frozen, nets of the deterministic part):

![Ramp jitter against capacitance and against t_res, I/C and RC](slope_spd/noise_sweeps.png)

| ramp, cs = 1 pF, t_res = 0.53 ns | charging element | reset kT/cs | both | timestamp model (source / reset) |
|---|---|---|---|---|
| I/C, ideal (I = 0.471 mA) | 92.3 fs | 41.3 fs | 101.2 fs | 91.1 / 41.0 fs |
| RC (R = 1061 Ω, vtop = 1 V) | 32.8 fs | 25.0 fs | **41.3 fs = kT/C** | 32.4 / 24.8 fs |
| I/C, t_res = 0.1 ns | 40.1 fs | 41.3 fs | 57.6 fs | 39.5 / 41.0 fs |
| I/C, cs = 0.25 pF (I = 0.118 mA) | 184.7 fs | 82.6 fs | 202.3 fs | 182.2 / 81.9 fs |

The timestamp model is within 1.4 % of the linear model in every case. What the sweeps show:

- **At the same C, slope and lock point the RC is quieter.** Its ramp sits at kT/C; the current source adds 2γ·gsrc·t_res/C = 4γ·ΔV/V_eff times kT/C on top, with ΔV = vref − v0 the swing to the lock point (5 here: a factor 2.45 in jitter, 101 against 41 fs). Both draw the same charge per cycle, C·ΔV, so this is not a power trade. It is the reason Liu et al. give for a passive RC over a current-source ramp.
- **Both fall as 1/√C** at fixed slope (I and 1/R scale with C).
- **t_res only matters for the I/C.** Its source term grows as √t_res; the reset stays at kT/cs; they cross at 2γ·gsrc·t_res/cs = 1, about 0.1 ns here. The RC stays at kT/C whatever t_res, the reset part decaying as the resistor part grows.
- **What the RC costs.** Its gain depends on where it is sampled, K(t) = K·e^(−(t − t_res)/τ). With the DTC cancelling the ΔΣ error the residual here is 0.65 ps peak to peak (§4.2), a gain change of ±0.03 % at τ = 1.06 ns: negligible, as Wu et al. note. Without a DTC, or with a merged DTC whose start level moves over the quantization range, it would be a nonlinearity. It also needs headroom vtop − vref = K·τ and a slope that tracks R·C (Wu et al. reuse the DTC's resistor trim).

**Design equations** (white thermal noise, per sample; K the slope at the lock level):

    I/C:  σ_t² = kT/(C·K²)·(1 + 2γ·gsrc·t_res/C) = kT/(C·K²)·(1 + 4γ·ΔV/V_eff)     gsrc = 2I/V_eff, I = K·C, ΔV = K·t_res
    RC:   σ_t² = kT/(C·K²)                                                          K = (vtop − vref)/(R·C)
    C = cs, the sampling capacitor;  + kT·(1/cs + 1/ch)/K² for charge sharing into ch (≈ kT/min(cs, ch)/K² to 2×)
    L_ramp = (2π·f_vco)²·σ_t²/fref   in band at the VCO, flat to fc
    charge per cycle C·ΔV, average current C·ΔV·fref, the same for both shapes

### 5.7 What to take from it

- A slope PD with the same slope at its lock point as the sine PD gives the same loop. What it adds is the ramp's own noise, and a lock point t_res after the DTC edge that the LMS sign has to respect (the comparator, not a BBPD).
- For a current-source ramp the noise is kT/C times (1 + 4γ·ΔV/V_eff): keep the swing to the lock point small against the overdrive, or use a larger C at the same slope (more current). An RC ramp at the same C, slope and swing is at kT/C, at the price of a gain that depends on where it is sampled, harmless after a DTC.
- The detector is the plain sampling PD of Wu et al. and Mercandelli et al.: its capture range is finite, as theirs is, and frequency acquisition belongs to a separate loop.
- Two capacitors: the ramp charges the sampling capacitor `cs`, which holds the sample, and an optional hold `ch`. Charge sharing's kT/C is kT/C_series, set by the smaller of the two, not kT/(C1 + C2): λ·kT/ch on the hold, kT·(1/cs + 1/ch) referred to the sample. With a small hold after a big ramp capacitor (Jin et al.'s 1 pF into 0.17 pF) it is the largest detector term.

### 5.8 In three published loops (validation F13)

`validation/f13_slope_papers.py` puts `slope_spd` into loops rebuilt from three papers in the Dropbox folder and checks what each paper lets one check without fitting. The tolerances were fixed before the first run, and all 7 checks pass. The output is in `validation/results/f13_slope_papers.{json,log}` and `validation/figures/f13_slope_papers.png`.

![F13: Mercandelli 2022 and Wu 2019 sampler noise against the hand budget; Yang 2025 frequency steps from lock](../validation/figures/f13_slope_papers.png)

| Paper and loop | Check | PLLSim | Hand / paper | |
|---|---|---|---|---|
| Mercandelli et al., JSSC 2022: type I, I/C on cs = C1 = 250 fF shared into the loop-filter capacitor ch = C2 = 750 fF (cs the smaller), K_PD = 15.1 V/ns, 500 MHz, N = 25 | M1 crossover | 5.57 MHz (PM 70°) | paper f_BW = K_PD·K_F/(2π·N·fref) = 5.77 MHz (−3.4 %; their formula leaves out the sharing pole) | pass |
| | M2 jitter of the kT/C terms alone, 10 kHz – 100 MHz | 2.59 fs | 2.58 fs (hand loop of F12) | pass |
| | M3 input-referred jitter per sample, σ_v/K_PD, from the in-band floor | 13.10 fs | 13.02 fs = √(kT/C1 + kT·(1/C1 + 1/C2))/K_PD. Paper Fig. 14: whole SPD, current source included, < 20 fs. The old kT/(C1 + C2) gave 19.1 fs | pass |
| Wu et al., JSSC 2019: type II, RC ramp at 5 GV/s on cs = CS1 = 200 fF shared into ch = CS2 = 200 fF, 104 MHz, loop of V6 (617 kHz, 73°) | W1 SPD floor in band, reference-referred | −169.81 dBc/Hz | 3kT/200 fF: −169.91 (+0.10 dB). Paper: 200 fF "to keep the sampler PN floor below −170 dBc/Hz"; kT/CS1 alone is −174.7 | pass |
| Yang et al., TCAS-I 2025 (Sec. II): type II, 100 MHz → 6.5 GHz, 5 GV/s from 0 to 1 V (T_CR = 200 ps), lock at 0.3 V, bandwidth 2 MHz | Y1 loop designed to their numbers (R, C, gm not published) | crossover 2.00 MHz, PM 59.9°, −3 dB 2.84 MHz | 2 MHz, ~60° | pass |
| | Y2 rail hit (sample at 0 or 1 V) after a frequency or phase step: linear model vs timestamp model, 16 steps on each of two designs (2 MHz as crossover, and as closed-loop −3 dB) | the same in all 32 | | pass |
| | Y3 no true cycle slip (divider edge moving a whole period) | none in 32 steps | | pass |

**Yang et al.'s lock-in claims (Y4, reported).** Lock at 0.3 V leaves 60 ps to the start of the ramp and 140 ps to its top. The timestamp model follows the linear model to 0.1 ps until a rail is hit, so the boundary is the margin divided by the peak per f_BW of step. Expressed in f_BW, that boundary depends on what "2 MHz" means:
- **Read as the open-loop crossover** (their Fig. 17(a) is an open-loop plot; −3 dB is then 2.84 MHz): 17.8 ps per f_BW, so the rail is reached at 3.4·f_BW when the divider runs early and 7.9·f_BW when it runs late. In the runs, 3·f_BW (−53 ps) stays off the rail and 4·f_BW (−79 ps) hits it.
- **Read as the closed-loop −3 dB** (crossover 1.42 MHz): 24.7 ps per f_BW, so the rail is reached at 2.4·f_BW early and 5.7·f_BW late.

A phase step of T_CR/2 = 100 ps hits the rail when early, not when late; T_CR hits it on both sides.

Nothing slips a whole period. Past the ramp the sample sits at a rail with the right sign, out to T/2 from the lock point. The loop slews and relocks in 50 – 60 cycles to ±100 ppm, against 5 – 40 cycles without a rail hit.

Their "f_LI ≈ 2·f_BW" is Best's rule of thumb, and their R, C and gm, the Gm cell's current limit and the sign of the step are not given. Read as −3 dB, the early side (2.4·f_BW) is close to their 2·f_BW; the late side has more than twice the margin. Their "slip at T_CR" matches the rail hit at T_CR.

## 6. Papers in the Dropbox folder, and what PLLSim takes from each

The folder is `IC Design Research/PLL Novel Techniques/RF Analog PLL/`. Each subfolder holds the journal and/or conference version (PDF) and sometimes slides; **the folder year is the conference year** (e.g. `(2021) Merged CS-DTC and Linear Sampling PD` holds the RFIC 2021 paper and the JSSC 2024 extension). Citations below are from the PDFs themselves.

| Folder | Paper | In PLLSim |
|---|---|---|
| (2009) Sub-Sampling PLL | X. Gao, E. A. M. Klumperink, M. Bohsali, B. Nauta, "A low noise sub-sampling PLL in which divider noise is eliminated and PD/CP noise is not multiplied by N²," JSSC 44(12), Dec 2009 (ISSCC 2009) | `sspd` + `lf_vco` (sub-sampling mode), `linear.py` "ss" |
| (2018) Reference Sampling PLL | J. Sharma, H. Krishnaswamy, "A 2.4-GHz reference-sampling phase-locked loop that simultaneously achieves low-noise and low-spur performance," JSSC 54(5), May 2019 (ISSCC 2018) | `spd` (the divider edge samples the reference), `examples/rspll*.json`, "rs" mode of the linear model; its kT/C test vector is in `tests/test_linear.py` |
| (2019) Reference Clock Duty Cycle Correction | W. Wu et al., "A 28-nm 75-fs rms analog fractional-N sampling PLL with a highly linear DTC incorporating background DTC gain calibration and reference clock duty cycle correction," JSSC 54(5), May 2019 (RFIC 2018) | DTC + LMS gain calibration + ramp SPD with a two-stage sampler (`validation/blocks/ramp_spd.py`, validation V6); **`slope_spd` shape `rc`** ("RC charging for ramp generation", Sec. IV-B), eq. (1) K_SPD, eq. (5) the two-stage sampler IIR (CS1 = `cs`, the ramp's capacitor; CS2 = `ch`); validation F13 |
| (2021) DTC Range Reduction | W. Wu et al., "A 14-nm ultra-low jitter fractional-N PLL using a DTC range reduction technique and a reconfigurable dual-core VCO," JSSC 56(12), Dec 2021 | `dsm half = 1`, divider `h`, oscillator `duty`, LMS `gdc`; validation V11 / F11 |
| (2020) Sampling PLL with CDAC-Based Fractional Spur Cancellation | D. Liao, F. F. Dai, "A fractional-N reference sampling PLL with linear sampler and CDAC based fractional spur cancellation," JSSC 56(3), Mar 2021 | **`slope_spd` shape `ic`**: a constant (dis)charge current linearizes the RS-PD; eq. (1) the gain, eq. (2)–(3) the sampler noise and t_res, eq. (6) the output resistance (`ro`). Their current-source term is 2× one device's integrated white noise; a 1:1 mirror would double it (§5.3) |
| (2021) Merged CS-DTC and Linear Sampling PD | G. Jin, F. Feng, W. Chen, Y. Shu, X. Luo, X. Gao, "A fractional-N sampling PLL with a merged constant-slope DTC and sampling PD," JSSC 59(8), Aug 2024 (RFIC 2021) | **`slope_spd` shape `ic`**, from the RFIC 2021 paper: current-mirror ramp on C_CHG (1 pF, 0.5 mA), track-and-hold on C_HOLD (0.17 pF: `ch`), the comparator for the LMS sign (`e`). Their PFD gating in front of the ramp is not modelled. The paper's text has CLK_REF start the ramp in Sec. II and CLK_FB start it in the Fig. 3 description; the block follows Wu et al. and Liao and Dai (the reference edge starts it). Its VDAC-set start level is not modelled (a separate DTC is used). The JSSC version was not read here (the PDF is larger than the extraction limit), so none of its equations are used |
| (2020) Type-I Sampling | M. Mercandelli et al., "A 12.5-GHz fractional-N type-I sampling PLL achieving 58-fs integrated jitter," JSSC 57(2), Feb 2022 (ISSCC 2020) | validation V12 / F12 (ramp SPD K_PD = I_spd/C1, `lf_vco` type I); F13: **`slope_spd` shape `ic`** on C1 = `cs` shared into the loop-filter capacitor C2 = `ch` |
| (2026) Charge-Injection Cancellation | Y. Liu, K. Wang, Y. Li, X. Yu, R. Ni, "An ultralow jitter fractional-N PLL enabled by an intrinsically linear variable-slope SPD for QE cancellation," JSSC (early access, DOI 10.1109/JSSC.2026.3735859) | **`slope_spd` shape `rc`** checked against eq. (1)–(2) (RC discharge and its delay) and eq. (24)–(25) (kT/C_total, σ_t²); the variable-slope QE cancellation itself (a code-set capacitor) is not modelled |
| (2026) Capacitive INL DTC Range Reduction | Y. Liu, K. Wang, Y. Li, Y. Liu, X. Yu, R. Ni, "An ultralow jitter fractional-N sampling PLL with 8× DTC range reduction," JSSC (early access, DOI 10.1109/JSSC.2026.3677286) | related to range reduction (`dsm half`), reference-phase selection not modelled |
| (2025) DTC-Less Voltage-Domain QE Cancellation | H. An, H. Nam, C. An, H. Yoon, "A DTC-less fractional-N sampling PLL with a voltage-domain quantization noise cancellation achieving 134-fs RMS jitter," JSSC (early access, DOI 10.1109/JSSC.2026.3741508) | not modelled (the alternative to a DTC) |
| (2024) Adaptive FP Calibration | J. Yang, T. Xu, X. Meng, Z. Li, J. Yin, R. P. Martins, P.-I. Mak, Q. Pan, "Design and analysis of a type-II sampling PLL with automatic frequency and phase calibrations achieving 0.62-µs locking time," TCAS-I 72(9), Sep 2025 | Sec. II, lock-in of a plain slope-SPD type-II loop (5 GV/s over T_CR = 200 ps, lock at 0.3 V, 2 MHz): validation F13 (§5.8). Their TDC-based frequency and phase calibration (AFPC) is not modelled |
| (2020) Charge-Sampling PD | J. Gong, E. Charbon, F. Sebastiano, M. Babaie, "A low-jitter and low-spur charge-sampling PLL," JSSC 57(2), Feb 2022 | not modelled (charge-domain sub-sampling PD) |

Also in the folder, not used here: Fast Phase-Error Correction (2017), FLL-Less Gear-Shifting (2023), Charge-Domain BW Optimization (2024), Polarity-Reversible SSPD (JSSC 2025, DOI 10.1109/JSSC.2025.3629876), Bottom-Plate Sampling PD, Chopper-Refolding SPD, Current-Interpolation DTC, Double Edge Sampling PLL, TA Sampling PLL, Wide-Voltage PLL (2026). The digital bang-bang DTC PLLs used for validation V8–V10 are in the sibling `RF Digital PLL` folder.

## 7. Tests and validation

```bash
python3 tests/test_slope_spd.py            # ~1 min: closed forms, Euler-Maruyama noise, paper equations, linear model, 6 step responses
python3 tests/slope_crosscheck.py          # ~5 min: slope PD timestamp vs sampled-data model, 5 sources x 2 loops (I/C + 0.17 pF hold, RC + 200/200 fF)
python3 validation/f13_slope_papers.py     # ~1 min: slope PD in Mercandelli 2022, Wu 2019 and Yang 2025 loops (§5.8)
python3 tests/test_step.py                 # sine PD: reference step vs 1/(1+L(z)), 12 loops
python3 tests/test_linear.py               # linear model vs published kT/C test vectors
python3 tests/fingerprint.py               # 105 hashes: every example bit-identical with the committed baseline
python3 docs/slope_spd_study.py all        # characteristics, I/C vs RC noise vs C and t_res, pull-in
python3 docs/make_guide_figures.py all     # every figure and number in this guide (~10 min)
QT_QPA_PLATFORM=offscreen python3 docs/make_guide_figures.py gui    # GUI screenshots
```

The published-paper validation (V1–V12, F8–F13, journal round) is in [`validation/README.md`](../validation/README.md) and the slides in `docs/paper_validation/`. The existing blocks are unchanged by the slope PD: the fingerprint test stays bit-identical (105 hashes, 10 diagrams).

## 8. Block reference

| Block | Inputs | Outputs | Parameters (defaults) |
|---|---|---|---|
| `reference` | – | `t` | `pn_dbc` = −155 |
| `dtc` | `t`, `code` | `t_d` | `fsr` 190 ps, `bits` 10, `gain` 0.5, `offset` 0, `a2` −8.65e-3, `a3` 0, `sat` 0, `jitter` 0 |
| `spd` | `ref`, `div` (time) | `v` | `amp` 0.5, `vcm` 0.5, `cs` 1 pF, `temp` 300 |
| `slope_spd` | `ref`, `div` (time) | `v`, `e` | `shape` "ic", `i` 0.5 mA, `ro` 0, `r` 1 kΩ, `cs` 1 pF, `v0` 0.2, `vtop` 1.0, `win` 0.5, `ch` 0, `vth` 0.5, `gsrc` 5 mS, `gamma` 1, `rst` 1, `ktc` 1, `temp` 300 |
| `sspd` | `phi` | `v` | `amp` 0.3, `vcm` 0.5, `cs` 1 pF, `temp` 300 |
| `bbpd` | `ref`, `div` | `e`, `terr` | `sigma` 0 |
| `gm` | `v` | `i` | `gm` 1 mS, `vref` 0.5, `imax` 1 mA |
| `loop_filter` | `i` | `v` | `r` 3 kΩ, `c1` 100 pF, `c2` 7 pF, `duty` 1, `v0` 0.5, `steps` 8 |
| `vco` | `v` | `clk` | `f0` 6.44 GHz, `kvco` 100 MHz/V, `v0` 0.5, `jitter` 2 fs, `duty` 0.5 |
| `dco` | `code` | `clk` | `f0` 6.5 GHz, `kdco` 953.7 Hz/LSB, `jitter` 2 fs, `duty` 0.5 |
| `lf_vco` | `i` (delayed), `stop`, `N` | `t`, `phi`, `v`, `h` | `tp`, `r`, `c1`, `c2`, `r3`, `c3`, `f0`, `kvco`, `v0`, `jitter`, `phi0`, `duty` |
| `divider` | `clk`, `N` | `div` (registered), `h` (registered) | – |
| `dsm` | – | `N`, `qacc`, `qnext` | `n_int`, `frac`, `order` 2, `bits` 16, `phase` 0, `half` 0 |
| `lms` | `e` (delayed), `qacc`, `h` | `d`, `g1`, `g3`, `g2`, `gdc` | `mu1` 2⁻¹², `mu2`, `mu3`, `mudc` 0, `g1_0` 1, `g2_0`, `g3_0`, `gdc_0` 0, `start` 20 000 |
| `dlf` | `e`, `terr` | `code` | `alpha`, `beta`, `bits`, gear-shift thresholds |

Full per-block documentation (parameters, state, per-cycle variables) is the docstring at the top of each file in `blocks/` and the tooltip in the GUI.

## 9. Open items

1. **The edited `rspll_frac` needs a look (not changed here).** FSR was changed to 180 ps but `dtc.gain` and `dtc.offset` still carry the 340 ps value (0.456). The LMS compensates the gain (g1 = 1.90), but the code spans x = −0.148 … 0.880 of the DTC, i.e. 185 ps of delay range in a 180 ps DTC, with `sat = 0` hiding it. Staying inside 0 … 1 needs `offset` ≈ 0.60 and FSR ≳ 190 ps (or less gdc). The README's `rspll_frac` numbers (FSR 340 ps, 138.9 fs, no LMS) are from the earlier version of this file.
2. **Slope PD, not yet modelled:** a DAC-set ramp start (Jin et al.'s merged CS-DTC, no separate DTC) and a code-set ramp capacitor (Liu et al.'s variable-slope QE cancellation); flicker noise of the ramp source; charge injection, turn-on delay and hold droop; comparator noise and offset (Wu et al. and Jin et al. trim the threshold with a ΔV-DAC); Wu et al.'s half-cycle delay of the second sampling stage.
3. **Literature.** Liao and Dai's eq. (2)–(3) carry 4kTγ·gm·t_res/C² for the current source; one device's integrated white noise gives 2kTγ·gm·t_res/C², and a 1:1 mirror copying its reference device's noise would give their 4 (§5.3). Jin et al.'s JSSC equations were not checked: the PDF could not be read here.
4. **`validation/blocks/ramp_spd.py` (V6, V12, V12j, F12) still uses kT/(Cs1 + Cs2) for the charge sharing.** The correct value on Cs2 is λ·kT/Cs2 (§5.2): the same for Cs1 = Cs2 (V6, Wu et al.), about 3× lower for Mercandelli's 250/750 fF. Those results are recorded with the old formula on this branch. The fix is on branch `claude/cranky-babbage-078717` (V12j/F12 rerun, no verdict moved). F13 (§5.8) runs Mercandelli's loop with `slope_spd` and the correct value: 13.0 fs per sample against the old 19.1 fs.
