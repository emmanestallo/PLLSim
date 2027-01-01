# PLLSim guide

PLLSim is a cycle-by-cycle behavioural simulator for PLLs: you wire blocks (reference, DTC, phase detector, loop filter, oscillator, divider, ΔΣ modulator, calibration) in a diagram, run it, and read jitter, phase noise, spurs and calibration state from the same run. This guide documents the tool through one reference design, [`examples/rspll_frac.json`](../examples/rspll_frac.json) (a fractional-N reference-sampling PLL with a DTC, range reduction and an LMS calibration), then documents the **slope sampling PD** (`slope_spd`), a phase detector whose reference is a voltage ramp, charged through a resistor (an RC ramp, as in Wu et al.), instead of a sine.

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

**Memory.** A 3 M-cycle run keeps the per-cycle signals and one pre-drawn noise list per noisy block (96 MB per list at 3 M cycles; `slope_spd` keeps one per noise source that is on): about 1 GB. The phase-noise report re-runs every noise source in worker processes (one per source plus one with every random source off), roughly 0.8 GB each; use `--serial` or `--no-contrib` on a small machine.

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

In a digital loop the decision taken at one reference edge therefore sets the oscillator period that follows it: the smallest latency of a sampled loop, D = 0 in the bang-bang PLL literature. A filter with pipeline registers or a retimed oscillator code has D ≥ 1. Set it with `dlf.latency` = D: the code leaves the filter D reference cycles after it is computed, while the integrator and the gear selection keep working on the current inputs. In a first-order bang-bang loop without noise, with a step K per decision, the limit cycle then has a period of 2(2D + 1) cycles, a peak to peak of (2D + 1)·K and an rms about its mean of K·√((4D² + 4D + 3)/12) (`tests/test_latency.py`).

**Noise sources and contributions.** A block lists its noise parameters and the value that switches each off (`noise = {"cs": 0.0}`); a name there that is not a parameter is an internal switch, always on and turned off only for these runs (`slope_spd`'s `rst`, `res`, `ktc`). After a run PLLSim re-runs the diagram once per source with the others off, plus once with every random noise source off (the no-noise run). What that last run shows is the **deterministic noise**: the ΔΣ residue, the DTC and DLF quantization and the DTC's INL, a DTC's dither sequence, limit cycles. These are the coloured curves in the report (the deterministic noise in grey). With a BBPD in the loop (here only to give the LMS a sign) every single-source run still carries the deterministic part. The loop is linear, so the deterministic edge sequence is the same in every run and **t_source − t_no-noise, edge by edge, is that source's own contribution**; its jitter is the *net* number used below (`pllsim/report.py` does this when the loop has no BBPD; `docs/slope_spd_study.py::edge_nets` does it here). With the LMS frozen it is exact; with the LMS adapting (the 3 M-cycle examples) the runs' calibration differs slightly, so it is approximate. Subtracting in power, √(run² − no-noise²), is not equivalent: it keeps a cross term 2⟨deterministic, source⟩ that is several % of a 13 – 40 fs source next to a 52 fs deterministic part (measured on a short run: hold kT/C 13.5 fs by power vs 13.1 fs by edges, 13.1 fs in the linear model).

**Shared random sequence.** The blocks draw their noise from one shared generator, in signal-flow order (a few sources, such as the DTC dither, have their own), and a source that is off may or may not still draw: `reference` skips its draws, `spd` draws with `cs` = 0 as well. The reference-only and the sampler-only run of `rspll_frac` therefore use the same random sequence, so their curves carry the same ripple and are not independent samples. The levels are unaffected, and in the total run every source has its own draws.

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
| `loop_filter` | R–C1 ∥ C2 type-II filter, exact per cycle (matrix exponential, `steps` sub-steps), outputs the cycle-average control voltage | exact at the sampling instants in integer-N only. In fractional-N the held gm current flows for N_k·T_vco, which this block replaces by T_ref: without that hold-time modulation the odd spur harmonics read about 0.8 dB high on the loop of `tests/fracspur.py` (−57.08 / −68.52 / −75.73 dBc for harmonics 1 to 3, independent review, against −57.9 / −68.4 / −76.6 dBc with `lf_vco`). Reference and sampler noise read low above ≈ fref/15 (README, *Analog sampling PLLs*, *Fractional spurs*) |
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

![Phase-noise report of rspll_frac: total (blue), reference, kT/C and VCO components, deterministic noise (grey), dashed linear model, spurs](guide/rspll_frac_pn.png)

Measured on this design (3 M cycles, 100 k analysed, seed 1; the run takes 30 s, the report adds 33 s with 4 worker processes: reference, VCO, sampler and the deterministic noise). The legend gives the jitter of the timestamp model only. The linear model is drawn dashed, in the colour of its source and in black for the total, and is not in the legend; its jitter is the last column of this table and is listed in the METRICS tab:

| | rms jitter, 10 kHz – 100 MHz | net of the deterministic part (edge by edge, §2) | linear model |
|---|---|---|---|
| **total** | **139.2 fs** | | 128.9 fs (noise only) |
| reference (−150 dBc/Hz) | 134.9 fs alone | 125.1 fs | 124.3 fs |
| VCO (2 fs period jitter) | 61.1 fs alone | 32.2 fs | 31.8 fs |
| sampler kT/C (10 pF) | 54.0 fs alone | 14.6 fs | 13.1 fs |
| deterministic noise (no random noise: ΔΣ residue, DTC step and INL, duty) | 52.2 fs | 52.2 fs | not in the model |
| sum of the nets in power | 140.1 fs | | |

The nets are approximate here: the LMS adapts in these runs, so each single-source run has a slightly different calibration history, which the subtraction cannot remove (with the LMS frozen it is exact, §5.6). That is why the sum of the nets is 140.1 fs against the total of 139.2 fs.

- **Spurs:** 301.4 kHz at −57.9 dBc (the fractional spur, set by the DTC's INL bow) and 596.7 kHz at −63.8 dBc. The dashed linear model is the noise model only (reference, VCO, sampler), so the spurs are in the total and in the deterministic noise, not in the dashed curves.
- **Why the GUI says "they do not add up".** The loop has a BBPD, so each single-source run still contains the deterministic 52.2 fs. The root sum of squares of the raw runs reads 142 %; the nets above add to 101 % of the total power.
- **Reading the budget.** The in-band floor is the reference (−117.3 dBc/Hz) with the detector and VCO well below it; the deterministic residue is the second largest item, and it is a DTC problem (INL and LSB), not a noise one.

### 4.2 DTC cancels the ΔΣ error, and the LMS finds the gain

![LMS convergence of g1 and gdc, and the DTC range used](guide/lms_convergence.png)

- g1 goes 1.000 → 1.336 (100 k cycles) → 1.520 (300 k) → 1.903 (1 M) → **1.901** (last 200 k of 3 M). The ideal is T_vco/(gain·fsr) = 1.889; the 0.6 % difference is the INL bow, which the gain absorbs. gdc ends at **−0.380** against (duty − 0.5)·g1 = −0.378. Convergence takes about 1 M cycles (6.7 ms); gdc is slower because mudc is 1e-6.
- The right panel is a flag on the design as edited (§9): the code spans **x = −0.148 … +0.880** of the DTC's full scale, so on its low side the model asks for a delay below zero, which `sat = 0` allows and a real DTC would not.

![Time error at the sampler with no DTC action, a wrong gain, and the calibrated code (noise off)](guide/qn_cancellation.png)

With every random source off, the time error between the DTC output and the divider edge (what the sampler sees) is 34.5 ps rms with the DTC doing nothing, 19.9 ps with g1 = 1 and no duty term, and **78 fs rms** (0.65 ps peak to peak) with the converged coefficients.

### 4.3 The linear model

![Loop gain, phase and noise transfer from pllsim/linear.py for rspll_frac](guide/linear_model.png)

`pllsim/linear.py` builds the sampled-data model from the diagram: G(f) = kpd·gm·Z(f)·KVCO/(jf) with kpd = amp/N V per rad of VCO phase (N the mean ratio N̄ of the `dsm`, fraction included, so f_vco = N̄·fref), L(f) = Σₙ G(f + n·fref), H = G/(1+L). Reference and sampler noise reach the output through |H|², the VCO through |1−H|² plus folded images. At the spur offset |H| = +0.36 dB, so an in-band spur passes the loop at full strength; out of band the loop attenuates it (README, *Fractional spurs*, with a 1.4 MHz loop: 28.5 dB at 15 MHz). The step response of the timestamp model agrees with 1/(1+L(z)) to 2e-6 of the step (`tests/test_step.py`).

## 5. The slope sampling PD

### 5.1 Idea

The sine PD's gain is 2π·fref·A: it depends on the reference swing A and on fref. In a **slope sampling PD** the reference edge starts charging a capacitor and the divider edge stops it, so the capacitor holds a voltage set by the time between the two edges. Wu et al. (JSSC 2019, Sec. IV-B) charge it **through a resistor**: "It is beneficial to use an RC charging for ramp generation", because the DTC's resistor code then tracks the ramp's process spread. Mercandelli et al. (PoliMi, JSSC 2022) switch C1 to the supply through a digitally set number of pMOS transistors: near lock the pMOS is saturated, so they analyse it as a current generator (K_pd = I_spd/C1), and for a large error C1 charges asymptotically to Vdd = 0.9 V (their Fig. 12(a)). `slope_spd` models the switch as a resistance to the rail: the RC ramp. Its gain is the slope where it is sampled, a design choice. Its noise is only the kT/C of the sampling capacitor: the reset's kT/cs decays through the resistor while the resistor's own noise builds up, and the two add to exactly kT/cs however long the ramp runs (Liu et al., JSSC 2026, eq. 24). A current source of the same slope adds its own integrated noise on top.

**Why this is the buildable detector.** A DTC outputs an *edge*, so in a DTC-based sampling PLL the sampler cannot see a sine: the slope generator after the DTC turns the edge into a ramp. The sine in `rspll_frac`'s `spd` is the idealized detector, and `slope_spd` is one that can be built.

### 5.2 The block (`blocks/slope_spd.py`)

Drop-in for `spd` (same `ref`, `div` inputs and `v` output, plus a comparator output `e`). The **on-time is the phase difference** dt = div − ref. A resistor `r` charges `cs` from the reset level `v0` toward the rail `vdd`:

    v = vdd + (v0 − vdd)·exp(−dt/τ),   τ = r·cs       for dt > 0
    v = v0                                            for dt ≤ 0 (the divider edge came first: no charge)

The loop **locks where the sample equals `gm.vref`**, so at lock the ramp has run t_res = τ·ln((vdd − v0)/(vdd − vref)) (Liao and Dai's t_res: a consequence of the start level and the lock level, not a free parameter). The gain is the slope there, **K = (vdd − vref)/τ** volts per second of time error, which is Wu et al.'s K_SPD = K_slope/(2π·fref) per rad. Size r for the slope you want: r = (vdd − vref)/(K·cs). The ramp bends: its slope falls as exp(−dt/τ) and is (vdd − v0)/τ at the start, 1.5× K in the example. With a DTC in front the sample moves only by the DTC's residual, so the loop sees K (Wu et al.: the nonlinearity "is negligible compared to DTC"; ±3 ps around lock on their 100 ps τ bends the reading by 45 fs, 0.07 of their DTC LSB). Without a DTC the bend is a nonlinearity on the phase error. A falling ramp (vdd < v0, a discharge toward ground as in Liu et al.) has a negative gain: give the gm stage a negative gm.

![The characteristic at equal slope at the lock point](slope_spd/characteristic.png)

*Sampled voltage against the time from the DTC edge to the divider edge. The slope PD has 0.471 V/ns at 0.5 V (the sine PD's gain at amp = 0.5 V) and locks t_res = 0.430 ns late; the sine locks at zero.*

| Parameter | Default | Meaning |
|---|---|---|
| `r` | 1 kΩ | charging resistor, the switch's on-resistance included |
| `cs` | 1 pF | sampling capacitor: charged through `r`, holds the sample |
| `ch` | 0 | hold capacitor that `cs` shares its charge with once per cycle (0 = none) |
| `v0`, `vdd` | 0.2 V, 1.0 V | reset level; the rail the resistor charges toward (below `v0` for a discharge) |
| `vth` | 0.5 V | comparator threshold for `e`: set it to `gm.vref` |
| `temp` | 300 K | temperature; 0 makes the block noiseless |
| `gamma` | 0 | channel-noise factor of a current-source ramp; 0 = an RC ramp, no extra noise |
| `veff` | 0.2 V | the current source's overdrive, g_m = 2I/V_eff (used only with `gamma` > 0) |

- **Far from lock.** Each reference edge is paired with the divider edge of the same cycle. A late divider edge reads close to `vdd`, an early one `v0`, both with the right sign, so this model acquires from any frequency offset. A real detector of this kind relies on a separate frequency-acquisition loop; the model leaves acquisition out of scope.
- **Noise, always on.** Each cycle the capacitor is reset before the ramp, so the noise is white from cycle to cycle. The ramp node is an Ornstein–Uhlenbeck process: the resistor's noise (one-sided 4kT/r) into `cs`, discharged through `r`, starting from the reset's kT/cs. At the sample:

      reset     kT/cs·exp(−2·dt/τ)           the reset's kT/cs, decaying through r
      resistor  kT/cs·(1 − exp(−2·dt/τ))     the resistor's noise, building up
      ramp      kT/cs                        their sum, at any dt
      sharing   λ·kT/ch on ch, kT·(1/cs + 1/ch) referred to the sample (with ch > 0)

      current   4kT·γ·I·dt/(V_eff·cs²),  I = |vdd − v0|/r     (only with gamma > 0)

  At lock exp(−2·t_res/τ) = ((vdd − vref)/(vdd − v0))², 0.444 in the example. The sources have no parameters to switch them. Every run's noise components show them apart as `spd.rst`, `spd.res`, `spd.isrc` and `spd.ktc`, the block's internal noise switches, which only the contribution runs turn off. Opening the resistor's switch at the divider edge adds no kT/C of its own: it freezes the node. In time, σ_t² = var/K² = kT/(cs·K²).
- **Current-source ramp.** With `gamma` > 0 the block models a current-source ramp as an RC toward a far rail (`vdd` = I·r_o, `r` = r_o, so the ramp is nearly linear) and adds the source's channel noise, one-sided 4kT·γ·g_m with g_m = 2I/V_eff, integrated on `cs` over the on-time: 4kT·γ·I·dt/(V_eff·cs²) with I = |vdd − v0|/r. At lock the ramp's total is then kT/cs·(1 + 4γ·K·t_res/V_eff) (Jin et al., JSSC 2024, eq. 1). The current is taken at the start of the ramp and the term is not filtered by r, which holds to first order in t_res/τ. The draws come from the block's own generator (seeded by the run seed and the block id): `gamma` = 0 is bit-identical to the block without it, and turning it on changes no other block's random numbers.
- **Sampling and hold: two capacitors.** `cs` is the sampling capacitor (Wu et al.'s CS1): the resistor charges it and it holds the sample. With `ch > 0`, once per cycle `cs` shares its charge with the hold capacitor `ch` that drives the gm stage: v[k] = λ·sample[k] + (1−λ)·v[k−1], λ = cs/(cs + ch). That is a first-order IIR in the loop (Wu et al., eq. 5, without its half-cycle delay, which would cost 180·fc/fref degrees of phase margin). Wu et al. use CS1 = CS2 = 200 fF (λ = 0.5), Jin et al. 1 pF into 0.17 pF (λ = 0.855), and Mercandelli et al. C1 = 250 fF into the loop-filter capacitor C2 = 750 fF (λ = 0.25). **The sharing switch's kT/C** is kT over the two capacitors in series, on their difference, so it is **set by the smaller capacitor**: between kT/min and 2·kT/min. The kT/(cs + ch) used by an earlier version of this block and, until 2026-11-18, by `validation/blocks/ramp_spd.py` is right only for cs = ch; for Jin et al.'s capacitors it is 5.9× too small.
- **Comparator.** `e` is the sign of this cycle's sample against `vth`, +1 when the divider edge is late: the phase-error sign the LMS needs (Wu et al.'s comparator). A BBPD on the DTC and divider edges does not work here: at lock the divider edge is t_res late, so it would always say "late".
- **Linear model.** `linear.slope_lock` gives t_res, K = (vdd − vref)/τ and the three noise terms at `gm.vref`. `pd_model` maps the block to a sine PD with amp = K/(2π·fref), the same loop gain, and multiplies the loop gain by λ/(1 − (1−λ)z⁻¹). It then adds `ramp resistor`, `ramp reset`, `ramp current source` (with `gamma` > 0) and `sampler` as white sources referred to the sampled voltage. `from_diagram`, the dashed overlay and the report's colours know them.
- **Not modelled:** a current-source ramp's own shape (a source modelled with `gamma` is an RC toward a far rail; the current's dependence on the node voltage beyond r_o is not modelled) and the saturated region of a MOS switch (Mercandelli et al.'s pMOS near lock, which keeps their characteristic linear over 0 – 51 ps); a constant current is the RC's limit τ ≫ t_res at fixed (vdd − v0)/r, but with a MOS's noise (§5.6); flicker noise, charge injection and clock feedthrough (a constant offset), the switch's turn-on delay, hold droop and leakage, comparator noise and offset, frequency acquisition, a DAC-set ramp start (Jin et al.) and a code-set capacitor (Liu et al.).

### 5.3 Checks against the references (all pass)

`tests/test_slope_spd.py` (34 checks, under 1 min) and `tests/slope_crosscheck.py` (about 5 min):

| Check | Result |
|---|---|
| Ramp vdd + (v0 − vdd)·exp(−dt/τ); sample at t_res = vref; slope there (numerical derivative) = (vdd − vref)/τ; comparator sign; an early divider edge reads v0; a late one creeps toward vdd and never passes it; a falling ramp | exact (≤ 2e-13 V); slope 0.47124 V/ns, 1e-6 |
| Each noise source of the block (200 k cycles) against the closed form at t_res | within 0.24 % (resistor) and 0.51 % (reset); tolerance 1.3 % |
| The block's total at dt = −0.2, +0.1 and +3 ns: kT/cs whatever the on-time (Liu et al., eq. 24) | within 0.53 % |
| The closed form against an **Euler–Maruyama simulation of the circuit**, cs·dv/dt = (vdd − v)/r + i_n with white i_n of one-sided 4kT/r (100 k trials), at 0.1 ns, t_res, 1.5 and 4 ns: the total, the reset alone, the resistor alone | within 0.72 %, 1.28 % and 0.90 % |
| Wu et al. eq. (1): K_SPD = K_slope/(2π·fref) for 5 GV/s at 104 MHz, K_slope the slope at lock (200 fF, 500 Ω, τ = 100 ps) | 7.652 V/rad (they round to 48/2π = 7.639) |
| Wu et al.: "200 fF … keep the sampler PN floor below −170 dBc/Hz" (CS1 = CS2 = 200 fF) | the ramp's kT/CS1: −174.7 dBc/Hz (reference phase); with the CS2 sharing, 3kT/200 fF: −169.9 |
| Wu et al., Sec. IV-B: the RC bend is negligible next to the DTC once the error moves by a few ps | ±3 ps around lock: 45.5 fs of time error (dt²/2τ = 45.0 fs), 0.07 of their 642 fs DTC LSB |
| Wu et al. eq. (5): two-stage sampler as an IIR, and Jin et al.'s 1 pF → 0.17 pF | step response 1 − (1−λ)^(k+1) to 1e-3 (the RC bend over a 0.2 ps step), λ = 0.5 and 0.855 |
| A constant-current ramp (Mercandelli et al.'s saturated pMOS, eq. 2) as the RC's limit: τ = 66 ns ≫ 25 ps with (vdd − v0)/r = 3.775 mA into 250 fF | 15.094 V/ns = Mercandelli et al.'s K_pd = I_spd/C1 (eq. 2); noise 2kT·t/(r·cs²), a source of noise conductance 1/r, to 0.1 % |
| Charge sharing against an **Euler–Maruyama simulation of a noisy switch between two floating capacitors**, either one the smaller: 1 pF into 0.17 pF (Jin et al.), 0.2 pF into 1 pF | per-cycle noise on ch 2.084e-8 vs 2.084e-8 V² (λ·kT/ch; kT/(cs+ch) would be 3.54e-9) and 7.00e-10 vs 6.91e-10 V²; the linear model's sampler term = circuit/λ² = kT/C_series within 0.1 % |
| The RC ramp's kT/cs shared into a hold, 0.2 pF into 1 pF and 1 pF into 0.17 pF | the hold settles to kT/ch (equipartition): 4.118e-9 vs 4.142e-9 V², 2.436e-8 vs 2.436e-8 V² |
| Linear model: loop gain = the sine PD's × λ/(1 − (1−λ)z⁻¹); in-band ramp total = (2π·f_vco)²·kT/(cs·K²)/fref, split ((vdd − vref)/(vdd − v0))² to the reset | to 1e-10; −126.90 dBc/Hz both ways (reset −130.42, resistor −129.45) |
| Reference phase step, noise off, against 1/(1+L(z)): narrow and wide loops, Jin's hold, Wu's two-stage sampler | worst 4.7e-6 of the step |
| Noise cross-check, timestamp vs sampled-data model, 5 sources × 2 loops (1 pF shared into 0.17 pF, fc 1.42 MHz; CS1 = CS2 = 200 fF in a wide loop with a pulsed current) | every group within the estimator scatter (\|z\| ≤ 3.2); ramp resistor 18.42 vs 18.42 fs and 163.70 vs 162.97 fs, ramp reset 16.34 vs 16.47 and 144.69 vs 145.76 fs, sampler (the sharing switch, set by the smaller capacitor) 64.84 vs 64.82 and 309.57 vs 309.01 fs |

The log of the cross-check is `docs/slope_spd/crosscheck_log.txt`.

### 5.4 On the reference design

`examples/rspll_frac_slope.json` is the current `rspll_frac.json` with three changes: `spd` replaced by `slope_spd` (r = 1061 Ω into cs = 1 pF from v0 = 0.25 V toward vdd = 1 V, so τ = 1.061 ns and 0.4712 V/ns at the 0.5 V lock level, the sine PD's gain; t_res = 0.430 ns; no hold capacitor), the BBPD removed, and the LMS sign taken from `spd.e`. `gm.vref` stays 0.5 V. The loop gain, bandwidth and phase margin are those of the sine example.

![Sine PD and slope PD: total phase noise, and the noise budget](guide/sine_vs_slope.png)

| 3 M cycles, seed 1, 10 kHz – 100 MHz | sine PD (`rspll_frac`) | slope PD (`rspll_frac_slope`) | slope, linear model |
|---|---|---|---|
| **total jitter** | **139.2 fs** | **145.0 fs** | 134.8 fs (noise only) |
| reference (−150 dBc/Hz) | 125.1 fs | 125.2 fs | 124.3 fs |
| VCO (2 fs period jitter) | 32.2 fs | 32.5 fs | 31.8 fs |
| hold kT/C | 14.6 fs (10 pF) | none (no hold stage) | – |
| **ramp resistor** (−129.5 dBc/Hz in band) | – | **32.1 fs** | 30.8 fs |
| **ramp reset**, kT/cs decayed through r (−130.4 dBc/Hz) | – | **28.7 fs** | 27.5 fs |
| ramp, both: kT/cs on 1 pF (σ_t = 137 fs per sample, −126.9 dBc/Hz) | – | 43.1 fs | 41.3 fs |
| deterministic (ΔΣ residue, DTC step and INL, duty) | 52.2 fs | 52.3 fs | not in the model |
| sum of the above in power | 140.1 fs | 146.0 fs | |
| fractional spur at 301.4 kHz | −57.9 dBc | −57.8 dBc | |
| loop fc, PM (linear model) | 3.089 MHz, 55.7° | 3.089 MHz, 55.7° | |
| LMS g1, gdc (last 200 k cycles) | 1.9009, −0.3801 (BBPD sign) | 1.9009, −0.3801 (comparator sign) | |

(Each single-source run carries the deterministic part, so each jitter is shown net: that run minus the deterministic noise, edge by edge (§2). The LMS adapts in these runs, so the subtraction is approximate: the nets add to 146.0 fs against the total of 145.0 fs.)

![METRICS tab for rspll_frac_slope: each noise component next to its linear-model value](guide/rspll_frac_slope_gui.png)

- **Only the detector's own noise differs**: same loop, same spur (it is the DTC's INL, untouched by the detector), and the LMS converges to the same coefficients from the comparator's sign as from the BBPD's. The ramp adds 43 fs in power (resistor 32 fs, reset 29 fs) and drops the sine example's 10 pF hold term (14.6 fs), taking the total from 139 to 145 fs. The current-source ramp this block had before (same slope, gn = 2I/0.2 V) added 102 fs and gave 171.6 fs.
- **Where it comes from.** kT/cs on 1 pF read at 0.471 V/ns is 137 fs per sample, −126.9 dBc/Hz in band against the reference's −117.3. The reset keeps ((vdd − vref)/(vdd − v0))² = 0.444 of it and the resistor supplies the rest. With a DTC in front the sampler only spans the residual (0.65 ps peak to peak, §4.2), where the bend is invisible; t_res is the start level's distance below the lock level, and for an RC ramp it does not change the noise (§5.6).
- **The comparator's sign is what makes the LMS work here.** A BBPD on `dtc.t_d` and `divider1.div` would read "late" on every cycle (the divider edge is 0.43 ns late at lock) and drive g1 away.
- The report also lists a −97 dBc line at 34.05 MHz for this run. The noiseless runs of both detectors carry the same line, identical for the two (−88.8 dBc in a 1 M-cycle check with the LMS not yet converged), so it comes from the ΔΣ and DTC sequence, not from the ramp; whether the report's spur finder lists it depends on the noise around it.

### 5.5 Acquisition

The VCO starts off the channel with the LMS frozen at its converged values. Lock means the 20-cycle average of the control voltage stays within 5 mV of the value expected for that offset (500 kHz of VCO frequency) for the rest of a 400 k-cycle run; the lock time is that of the frequency, not the phase. The model's VCO has no tuning limit, so the large offsets test the detector, not a chip (`docs/slope_spd_study.py pullin`).

![Control voltage during acquisition, VCO 10 MHz and 160 MHz above the channel](guide/acquisition.png)

| lock time (µs), VCO off by (MHz) | −160 | −80 | −40 | −20 | −10 | −5 | +5 | +10 | +20 | +40 | +80 | +160 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sine | 1.09 | 0.94 | 0.78 | 0.62 | 0.47 | 0.34 | 0.19 | 0.36 | 0.57 | 0.75 | 0.93 | 1.09 |
| slope | 0.97 | 0.95 | 0.83 | 0.71 | 0.63 | 0.57 | 0.36 | 0.29 | 0.36 | 0.67 | 0.87 | 1.57 |

- **Every offset locks, for both detectors.** The slope PD pairs each reference edge with the divider edge of the same cycle; a late edge reads close to vdd and an early one v0, both with the right sign, so in this model it acquires from any offset. A real plain sampling PD has a finite capture range, which is why Wu et al. and Mercandelli et al. add a separate frequency-acquisition loop; the model leaves that out of scope.
- **From below the channel and at +5 MHz the slope PD is 0.1 – 0.25 µs slower than the sine.** It powers up with the edges aligned and has to walk the divider edge t_res = 0.43 ns (2.8 VCO periods) late before it locks; the sine already sits at its lock point. At +10 and +20 MHz it is faster (0.29 and 0.36 µs against 0.36 and 0.57 µs).
- **Its pull is asymmetric.** The sample can go 0.25 V below the lock level (to v0) but almost 0.5 V above it (toward vdd), so the gm stage pulls the VCO down with at most 0.25 mA and up with nearly 0.5 mA: from 160 MHz above the channel the control voltage slews down at half the rate and overshoots (figure, right), 1.57 µs against 1.09 µs for the sine.

### 5.6 Sizing

Linear model on the reference design (every variant at 0.471 V/ns at 0.5 V, vdd = 1 V, so τ = r·cs = 1.061 ns; `docs/slope_spd_study.py noise`), checked by three timestamp runs (1 M cycles, LMS frozen, nets of the deterministic part). The grey lines are a current source of the same slope and on-time, by hand (γ = 1, V_eff = 0.2 V):

![Ramp jitter against capacitance and against t_res](slope_spd/noise_sweeps.png)

| RC slope PD, 0.471 V/ns at 0.5 V | resistor | reset | both | timestamp model (resistor / reset) |
|---|---|---|---|---|
| cs = 1 pF, t_res = 0.43 ns (r = 1061 Ω, v0 = 0.25 V) | 30.8 fs | 27.5 fs | 41.3 fs | 30.4 / 27.3 fs |
| cs = 1 pF, t_res = 0.1 ns (v0 = 0.451 V) | 17.1 fs | 37.6 fs | 41.3 fs | 16.9 / 37.3 fs |
| cs = 0.25 pF, t_res = 0.43 ns (r = 4244 Ω) | 61.6 fs | 55.1 fs | 82.6 fs | 60.7 / 54.6 fs |

The timestamp model agrees with the linear model in every case (within 1.5 %). What the sweeps show:

- **The ramp's noise does not depend on t_res.** From 0.05 to 0.7 ns the sum stays at 41.3 fs: t_res only moves the noise from the reset to the resistor, with equal shares at τ·ln2/2 = 0.37 ns. A current source of the same slope and on-time multiplies kT/cs by 1 + 4γ·K·t_res/V_eff (5.05 at 0.43 ns: 93 fs instead of 41 fs).
- **It falls as 1/√cs** at fixed slope (r scales as 1/cs, τ fixed), at the cost of current: charge per cycle cs·ΔV, average current cs·ΔV·fref, as for a current source.
- **The price is the bend.** The slope is (vdd − v)/τ: 1.5× K at v0 = 0.25 V, K at the lock level, zero at vdd. Over a range Δt around lock it changes by Δt/τ, nothing for a DTC's residual, about 10 % for the tens of ps of a frequency step (§5.8, Yang et al.). A flatter ramp needs more headroom, vdd − vref ≫ the swing. In that limit the RC becomes a current source I = (vdd − v0)/r whose noise conductance is 1/r = I/(vdd − v0): quieter than a MOS source's γ·2I/V_eff whenever vdd − v0 > V_eff/(2γ).

**Design equations** (white thermal noise, per sample; τ = r·cs):

    K = (vdd − vref)/τ,   t_res = τ·ln((vdd − v0)/(vdd − vref))
    σ_t² = kT/(cs·K²)        (the reset keeps ((vdd − vref)/(vdd − v0))² of it, the resistor the rest)
    + kT·(1/cs + 1/ch)/K² for charge sharing into ch (≈ kT/min(cs, ch)/K² to 2×)
    L_ramp = (2π·f_vco)²·σ_t²/fref   in band at the VCO, flat to fc

### 5.7 What to take from it

- A slope PD with the same slope at its lock point as the sine PD gives the same loop. What it adds is its own noise, and a lock point t_res after the DTC edge that the LMS sign has to respect (the comparator, not a BBPD).
- With `gamma` = 0 (the default) the block is Wu et al.'s resistive detector and nothing more: an RC ramp whose on-time is the phase difference div − ref, the gain (vdd − vref)/(r·cs) at the lock point, and thermal-noise sources that are always on. It has nine parameters: `r`, `cs`, `ch`, `v0`, `vdd`, `vth` and `temp` for this detector, and `gamma` and `veff` for the optional channel noise of a current-source ramp.
- The RC ramp's noise is kT/cs whatever t_res: the reset decays through r as the resistor's noise builds up. Only cs and the slope set it, σ_t² = kT/(cs·K²). A current source of the same slope multiplies it by 1 + 4γ·ΔV/V_eff (ΔV = K·t_res).
- The price of the resistor is the bend: the slope falls as exp(−dt/τ). With a DTC in front the sample moves by picoseconds and the loop sees K; without one, the bend is a nonlinearity on the phase error.
- Two capacitors: the resistor charges the sampling capacitor `cs`, which holds the sample, and an optional hold `ch`. Charge sharing's kT/C is kT/C_series, set by the smaller of the two, not kT/(C1 + C2). With a small hold after a big sampling capacitor (Jin et al.'s 1 pF into 0.17 pF) it is the largest detector term.

### 5.8 In three published loops (validation F13)

`validation/f13_slope_papers.py` puts `slope_spd` into loops rebuilt from three papers in the Dropbox folder and checks what each paper lets one check without fitting. Each loop gets the RC ramp with the paper's slope at the lock point, r = (vdd − vlock)/(K·cs), vdd = 1 V (Mercandelli et al.: their 0.9 V). The tolerances were fixed before the first run (with the earlier linear ramp) and were not changed. **6 of 7 checks pass; Y2 fails on 1 of 32 steps**, because of the RC bend (below). The output is in `validation/results/f13_slope_papers.{json,log}` and `validation/figures/f13_slope_papers.png`.

![F13: Mercandelli 2022 and Wu 2019 sampler noise against the hand budget; Yang 2025 frequency steps from lock](../validation/figures/f13_slope_papers.png)

| Paper and loop | Check | PLLSim | Hand / paper | |
|---|---|---|---|---|
| Mercandelli et al., JSSC 2022: type I, their pMOS switches to Vdd = 0.9 V modelled as a resistance to 0.9 V with their K_PD = 15.1 V/ns at the 0.385 V lock level (τ = 34.1 ps, r = 136 Ω; their saturated pMOS makes the real characteristic straighter near lock), on cs = C1 = 250 fF shared into the loop-filter capacitor ch = C2 = 750 fF (cs the smaller), 500 MHz, N = 25 | M1 crossover | 5.57 MHz (PM 70°) | paper f_BW = K_PD·K_F/(2π·N·fref) = 5.77 MHz (−3.4 %; their formula leaves out the sharing pole) | pass |
| | M2 jitter of the kT/C terms alone, 10 kHz – 100 MHz | 2.58 fs | 2.58 fs (hand loop of F12) | pass |
| | M3 input-referred jitter per sample, σ_v/K_PD, from the in-band floor | 13.32 fs | 13.02 fs = √(kT/C1 + kT·(1/C1 + 1/C2))/K_PD (+2.3 %, tolerance 5 %). Paper Fig. 14: whole SPD, current source included, < 20 fs. The old kT/(C1 + C2) gave 19.1 fs | pass |
| Wu et al., JSSC 2019: type II, their RC ramp at 5 GV/s at the 0.5 V lock level (τ = 100 ps, r = 500 Ω) on cs = CS1 = 200 fF shared into ch = CS2 = 200 fF, 104 MHz, loop of V6 (617 kHz, 73°) | W1 SPD floor in band, reference-referred (the ramp's kT/CS1 + sharing) | −169.81 dBc/Hz | 3kT/200 fF: −169.91 (+0.10 dB). Paper: 200 fF "to keep the sampler PN floor below −170 dBc/Hz"; kT/CS1 alone is −174.7 | pass |
| Yang et al., TCAS-I 2025 (Sec. II): type II, 100 MHz → 6.5 GHz, 5 GV/s at the 0.3 V lock level (their ramp: linear, 0 to 1 V in T_CR = 200 ps; here RC toward 1 V, τ = 140 ps), bandwidth 2 MHz | Y1 loop designed to their numbers (R, C, gm not published) | crossover 2.00 MHz, PM 59.9°, −3 dB 2.84 MHz | 2 MHz, ~60° | pass |
| | Y2 start-level rail hit (sample at 0 V; the RC ramp has no top rail) after a frequency or phase step: linear model vs timestamp model, 16 steps on each of two designs (2 MHz as crossover, and as closed-loop −3 dB) | the same in 31 of 32 | | **fail** |
| | Y3 no true cycle slip (divider edge moving a whole period): true by construction, since the block pairs edge k with edge k and never wraps | none in 32 steps | | pass |

**Why Y2 fails.** With the linear ramp the timestamp model followed the linear model to 0.1 ps until a rail was hit, so a linear prediction of the rail was exact. The RC ramp's slope is (vdd − v)/τ: it rises to 1.43·K at the start of the ramp and falls above the lock level. Early edges therefore see more loop gain than the linear model assumes, and late edges less. At f_e = +3·f_BW (design a) the linear model's peak is −53.4 ps, past the 49.9 ps margin to the start, while the timestamp model turns around at −47.5 ps, short of it. On the late side the excursions grow past the linear ones instead (−4·f_BW: 71 ps linear, 86 ps timestamp). The check is a statement about the linear model near a rail, and for an RC ramp it is only approximate; it is reported, not re-posed.

**Yang et al.'s lock-in claims (Y4, reported).** On the RC ramp, lock at 0.3 V leaves 49.9 ps to the start of the ramp (60 ps on their linear ramp) and no top rail: a late edge only meets a falling slope, exp(−Δt/τ)·K, 0.24·K at 200 ps late. In units of f_BW the early boundary depends on what "2 MHz" means:
- **Read as the open-loop crossover** (their Fig. 17(a) is an open-loop plot; −3 dB is then 2.84 MHz): 17.8 ps per f_BW in the linear model, so it predicts the rail at 2.8·f_BW when the divider runs early. In the runs, 3·f_BW (−47.5 ps) stays off the rail and 4·f_BW hits it.
- **Read as the closed-loop −3 dB** (crossover 1.42 MHz): 24.7 ps per f_BW, so the rail is predicted at 2.0·f_BW early. In the runs, 2·f_BW (−44.4 ps) stays off and 3·f_BW hits it.

A phase step of T_CR/2 = 100 ps or T_CR = 200 ps hits the rail when early; when late there is no rail to hit. Nothing slips a whole period, and after a rail hit the loop relocks to ±100 ppm in 18 – 91 cycles.

Their "f_LI ≈ 2·f_BW" is Best's rule of thumb, and their R, C and gm, the Gm cell's current limit and the sign of the step are not given. Read as −3 dB, the early side (2.0·f_BW linear, between 2 and 3·f_BW in the runs) is close to their 2·f_BW. Their "slip at T_CR" matches the rail hit at T_CR on the early side.

### 5.9 Wu et al. 2019 rebuilt with the RC slope PD (validation F14)

`validation/f14_wu2019_rc.py` rebuilds the paper's PLL around `slope_spd`, the RC-charging SPD it describes. The model has:
- the 104 MHz doubled reference with the measured 48.5 ps duty error on every other edge;
- MASH 1-1;
- an `lms` that learns both the DTC gain (KDTC, g1) and the duty-cycle correction (gdc) from the SPD's comparator, as the paper's calibrations do;
- a 10-bit DTC with a 642 fs LSB;
- the RC ramp, 500 Ω into CS1 = CS2 = 200 fF, 5 GV/s at lock;
- V6's P+I loop (600 kHz crossover).

The tolerances were fixed before the first run. **7 of 10 checks pass and 3 fail, none because of a model fault**; one of them (R1) measures a real, small RC effect against a tight limit. The full table and the post-hoc reads are in `validation/README.md` (F14).

![F14: loop, noise, KDTC and DCC through the SPD comparator, near-integer spurs](../validation/figures/f14_wu2019_rc.png)

- **Performance against the chip.** With the reference-path floor set by hand for the measured −115 dBc/Hz at 400 kHz (it lands 0.6 dB under, the hand calibration having assumed white DTC quantization), PLLSim gives 59.3 fs (doubler) and 78.4 fs (52 MHz), against the chip's 74.2 and 96.2 fs. V6, with a linear ramp, gave 57.7 and 76.9 fs. The doubler's improvement, 2.43 dB against the measured 2.26 dB, passes. The SPD is 1.6 % of the IPN. Swapping in the RC ramp moves nothing at the chip level, because its noise is kT/CS1 either way. The gap to the chip is close-in reference noise and the unpublished loop shape (V6's diagnosis).
- **The calibrations work through the comparator.** KDTC, started at 0.5, settles to 1.0000, and the DCC settles to δ/T_vco = 0.3069 (hand 0.3070). With the DCC on, the jitter is that of a reference with no duty error (52.5 against 51.7 fs, hand noise sources). **With the DCC off,** the 24 ps alternating error dominates the comparator's sign. KDTC stalls at 0.88 and the jitter rises 8× (427 fs): the paper's argument for its DCC.
- **The RC bend.** With noise off, the bend turns the picosecond DTC residual into a small extra error: 2.7 fs (6.33 GHz) and 8.5 fs (near-integer) added in power. That is 0.1 – 1 % of the calibrated 6.33 GHz jitter: "negligible", as Wu et al. say, though just over the 1 % that R1 allowed on the deterministic jitter alone. With the DTC off, the SPD spans the whole ΔΣ error and the bend matters (723 → 1030 fs).
- **The other two failures.** B1 was the scatter of a short record (a 4× record lands on the hand loop). N1's hand budget used white DTC quantization, LSB/√12 = 185 fs per edge, which is an upper bound here. With the code straight from the MASH and no dither, the truncation is mostly lines, about 14 dB below white in band (11.0 fs in jitter, not 27.9), and with that term the hand budget matches to 0.2 %. With the LMS running, its every-cycle steps partly whiten the truncation (18.8 fs, about 4 dB under white in band).

## 6. Papers in the Dropbox folder, and what PLLSim takes from each

The folder is `IC Design Research/PLL Novel Techniques/RF Analog PLL/`. Each subfolder holds the journal and/or conference version (PDF) and sometimes slides; **the folder year is the conference year** (e.g. `(2021) Merged CS-DTC and Linear Sampling PD` holds the RFIC 2021 paper and the JSSC 2024 extension). Citations below are from the PDFs themselves.

| Folder | Paper | In PLLSim |
|---|---|---|
| (2009) Sub-Sampling PLL | X. Gao, E. A. M. Klumperink, M. Bohsali, B. Nauta, "A low noise sub-sampling PLL in which divider noise is eliminated and PD/CP noise is not multiplied by N²," JSSC 44(12), Dec 2009 (ISSCC 2009) | `sspd` + `lf_vco` (sub-sampling mode), `linear.py` "ss" |
| (2018) Reference Sampling PLL | J. Sharma, H. Krishnaswamy, "A 2.4-GHz reference-sampling phase-locked loop that simultaneously achieves low-noise and low-spur performance," JSSC 54(5), May 2019 (ISSCC 2018) | `spd` (the divider edge samples the reference), `examples/rspll*.json`, "rs" mode of the linear model; its kT/C test vector is in `tests/test_linear.py` |
| (2019) Reference Clock Duty Cycle Correction | W. Wu et al., "A 28-nm 75-fs rms analog fractional-N sampling PLL with a highly linear DTC incorporating background DTC gain calibration and reference clock duty cycle correction," JSSC 54(5), May 2019 (RFIC 2018) | DTC + LMS gain calibration + ramp SPD with a two-stage sampler (`validation/blocks/ramp_spd.py`, a linear K_slope, validation V6); **`slope_spd`** is their SPD: the RC charging ramp of Sec. IV-B (with its bend), eq. (1) K_SPD = K_slope/(2π·fref) with K_slope the slope at lock, eq. (5) the two-stage sampler IIR (CS1 = `cs`, CS2 = `ch`); validation F13, and F14 (the whole PLL with KDTC and DCC calibration, §5.9) |
| (2021) DTC Range Reduction | W. Wu et al., "A 14-nm ultra-low jitter fractional-N PLL using a DTC range reduction technique and a reconfigurable dual-core VCO," JSSC 56(12), Dec 2021 | `dsm half = 1`, divider `h`, oscillator `duty`, LMS `gdc`; validation V11 / F11 |
| (2020) Sampling PLL with CDAC-Based Fractional Spur Cancellation | D. Liao, F. F. Dai, "A fractional-N reference sampling PLL with linear sampler and CDAC based fractional spur cancellation," JSSC 56(3), Mar 2021 | a constant (dis)charge current linearizes the RS-PD; eq. (1) the gain, eq. (2)–(3) the sampler noise and t_res. `slope_spd` takes their t_res. With `gamma` > 0 it also models a current source's channel noise, but not with their factor: their eq. (2) carries 4kTγ·gm·t_res/C_S², the block 2kTγ·gm·t/cs² = 4kTγ·I·t/(V_eff·cs²), the noise of one device and the same as Jin et al.'s eq. (1). The kT/C limit of an RC supports the factor 2; a 1:1 mirror that copies its reference device's noise would give 4 (§9). The ramp of their eq. (6), a current I_S with output resistance R_S, is the block's RC discharge with `r` = R_S and `vdd` = −I_S·R_S |
| (2021) Merged CS-DTC and Linear Sampling PD | G. Jin, F. Feng, W. Chen, Y. Shu, X. Luo, X. Gao, "A fractional-N sampling PLL with a merged constant-slope DTC and sampling PD," JSSC 59(8), Aug 2024 (RFIC 2021) | **`slope_spd`**, from the RFIC 2021 paper: track-and-hold on C_HOLD (0.17 pF: `ch`) after C_CHG (1 pF: `cs`), the comparator for the LMS sign (`e`). Their current-mirror ramp (0.5 mA) is modelled only as an RC toward a far rail with the source's channel noise (`gamma`, `veff`), which is eq. (1) of the JSSC paper; their PFD gating in front of it is not modelled. The paper's text has CLK_REF start the ramp in Sec. II and CLK_FB start it in the Fig. 3 description; the block follows Wu et al. and Liao and Dai (the reference edge starts it). Its VDAC-set start level is not modelled (a separate DTC is used). |
| (2020) Type-I Sampling | M. Mercandelli et al., "A 12.5-GHz fractional-N type-I sampling PLL achieving 58-fs integrated jitter," JSSC 57(2), Feb 2022 (ISSCC 2020) | validation V12 / F12 (ramp SPD K_PD = I_spd/C1, `lf_vco` type I); their SPD switches C1 to Vdd = 0.9 V through programmable pMOS transistors from the reference edge until the divider edge (Sec. IV-A); near lock the pMOS is saturated and eq. (1)–(3) treat it as a current generator. **`slope_spd`** models the switch as a resistance to the rail; F13 runs their loop with it (vdd = 0.9 V, their slope at lock) on C1 = `cs` shared into the loop-filter capacitor C2 = `ch`; eq. (2) is checked as the RC's limit τ ≫ t_res |
| (2026) Charge-Injection Cancellation | Y. Liu, K. Wang, Y. Li, X. Yu, R. Ni, "An ultralow jitter fractional-N PLL enabled by an intrinsically linear variable-slope SPD for QE cancellation," JSSC (early access, DOI 10.1109/JSSC.2026.3735859) | **`slope_spd`**: its RC sampler (eq. 1, a discharge: vdd < v0) and kT/C_total whatever the on-time (eq. 24) are the block's ramp and noise; the variable-slope QE cancellation (a code-set capacitor) is not modelled |
| (2026) Capacitive INL DTC Range Reduction | Y. Liu, K. Wang, Y. Li, Y. Liu, X. Yu, R. Ni, "An ultralow jitter fractional-N sampling PLL with 8× DTC range reduction," JSSC (early access, DOI 10.1109/JSSC.2026.3677286) | related to range reduction (`dsm half`), reference-phase selection not modelled |
| (2025) DTC-Less Voltage-Domain QE Cancellation | H. An, H. Nam, C. An, H. Yoon, "A DTC-less fractional-N sampling PLL with a voltage-domain quantization noise cancellation achieving 134-fs RMS jitter," JSSC (early access, DOI 10.1109/JSSC.2026.3741508) | not modelled (the alternative to a DTC) |
| (2024) Adaptive FP Calibration | J. Yang, T. Xu, X. Meng, Z. Li, J. Yin, R. P. Martins, P.-I. Mak, Q. Pan, "Design and analysis of a type-II sampling PLL with automatic frequency and phase calibrations achieving 0.62-µs locking time," TCAS-I 72(9), Sep 2025 | Sec. II, lock-in of a plain slope-SPD type-II loop (5 GV/s over T_CR = 200 ps, lock at 0.3 V, 2 MHz): validation F13 (§5.8). Their TDC-based frequency and phase calibration (AFPC) is not modelled |
| (2020) Charge-Sampling PD | J. Gong, E. Charbon, F. Sebastiano, M. Babaie, "A low-jitter and low-spur charge-sampling PLL," JSSC 57(2), Feb 2022 | not modelled (charge-domain sub-sampling PD) |

Also in the folder, not used here: Fast Phase-Error Correction (2017), FLL-Less Gear-Shifting (2023), Charge-Domain BW Optimization (2024), Polarity-Reversible SSPD (JSSC 2025, DOI 10.1109/JSSC.2025.3629876), Bottom-Plate Sampling PD, Chopper-Refolding SPD, Current-Interpolation DTC, Double Edge Sampling PLL, TA Sampling PLL, Wide-Voltage PLL (2026). The digital bang-bang DTC PLLs used for validation V8–V10 are in the sibling `RF Digital PLL` folder.

## 7. Tests and validation

```bash
python3 tests/test_slope_spd.py            # ~1 min: closed forms, Euler-Maruyama noise of the RC circuit, current-source term, paper equations, linear model, 4 step responses
python3 tests/test_vdac.py                 # seconds: vdac cancellation of an ideal ramp, LSB, noise, INL, comparator, dither, linear model
python3 tests/test_fold.py                 # ~6 min: sign-folded sampler, polarity swap, folded LMS (open and closed loop), vdac comp, lms dcpre and dcc, linear model
python3 tests/test_cmp.py                  # ~2.5 min: cmp (static, noise, threshold servo), fold_lms centred and epost with cmp after pswap (open and closed loop, offset cases), linear model with cmp, fold_lms per-mode terms (defaults, static, update, open loop on an RC ramp with a gm offset or fold_spd kmode, closed loop with a gm offset)
python3 tests/test_spurs.py                # ~1 min: spur finder on synthetic tones (one tone one entry, two separate lines two)
python3 tests/test_report_figure.py        # seconds: the phase-noise report figure: legend, dashed curves and their note, spur box, stored curves, two panels, one short run
python3 tests/slope_crosscheck.py          # ~5 min: slope PD timestamp vs sampled-data model, 5 sources x 2 loops (1 pF + 0.17 pF hold, 200/200 fF)
python3 validation/f13_slope_papers.py     # ~1 min: slope PD in Mercandelli 2022, Wu 2019 and Yang 2025 loops (§5.8)
python3 validation/f14_wu2019_rc.py --plot # ~1 min: Wu 2019 rebuilt with the RC slope PD (§5.9); --diag for the post-hoc reads
python3 tests/test_step.py                 # sine PD: reference step vs 1/(1+L(z)), 12 loops
python3 tests/test_latency.py              # ~10 s: dlf latency 0 to 3 in a first-order bang-bang PLL: recurrence, limit cycle, jitter
python3 tests/test_band_scatter.py         # ~10 s: scatter of a band of a spectrum estimate: closed forms and Monte Carlo
python3 tests/test_linear.py               # linear model vs kT/C test vectors
python3 tests/fingerprint.py               # every example, option variants and the folded loop bit-identical with this platform's baseline
python3 docs/slope_spd_study.py all        # characteristic, RC noise vs C and t_res (a current source by hand), pull-in
python3 docs/make_guide_figures.py all     # every figure and number in this guide (~10 min)
QT_QPA_PLATFORM=offscreen python3 docs/make_guide_figures.py gui    # GUI screenshots
```

The published-paper validation (V1–V12, F8–F13, journal round) is in [`validation/README.md`](../validation/README.md) and the slides in `docs/paper_validation/`. The existing blocks are unchanged by the slope PD: the fingerprint test stays bit-identical.

## 8. Block reference

| Block | Inputs | Outputs | Parameters (defaults) |
|---|---|---|---|
| `reference` | – | `t` | `pn_dbc` = −155 |
| `dtc` | `t`, `code` | `t_d` | `fsr` 190 ps, `bits` 10, `gain` 0.5, `offset` 0, `a2` −8.65e-3, `a3` 0, `sat` 0, `jitter` 0 |
| `spd` | `ref`, `div` (time) | `v` | `amp` 0.5, `vcm` 0.5, `cs` 1 pF, `temp` 300 |
| `slope_spd` | `ref`, `div` (time) | `v`, `e` | `r` 1 kΩ, `cs` 1 pF, `ch` 0, `v0` 0.2, `vdd` 1.0, `vth` 0.5, `temp` 300, `gamma` 0, `veff` 0.2 |
| `vdac` | `v` (voltage), `code` | `v`, `e` | `fsr` 0.5 V, `bits` 10, `gain` 0.5, `offset` 0.5, `center` 0.5, `a2` 0, `a3` 0, `sat` 0, `vn` 0, `dither` 0, `vth` 0.5, `pol` 1, `comp` 0 |
| `fold_spd` | `ref`, `div` (time), `s` | `v` | `r` 1 kΩ, `cs` 1 pF, `v0` 0.1, `vdd` 5.0, `temp` 300, `gamma` 0, `veff` 0.2, `t0` 30 ps, `jt0` 0, `skew` 0, `sides` 1, `kmis` 0, `kmode` 0 (ramp-rate difference between the modes: 1/τ_S = (1 + S·kmode/2)/τ per side; not in the linear model; cancelled by the per-mode terms of `fold_lms`) |
| `pswap` | `v` (voltage), `s` | `v` | `vref` 0.5, `vos_post` 0 |
| `fold_lms` | `e` (delayed), `qacc`, `h` | `d`, `s`, `g1`, `g2`, `g3`, `gos`, `gdc`, `h1`, `h2` | `mu1` 2⁻¹², `mu2`, `mu3`, `muos`, `mudc` 0, `g1_0` 1, `g2_0`, `g3_0`, `gos_0`, `gdc_0` 0, `qc` 0, `start` 20 000, `fhp` 0, `centred` 0 (1: code g1·b1 + … + gos), `epost` 0 (1: `e` is a decision after the swap, folded with last cycle's S), `muh1`, `muh2`, `h1_0`, `h2_0` 0 (per-mode terms: code + S·(h1·b1 + h2·b2), update h_i += muh_i·e_f·S·b_i, or S·HP(b_i) with `fhp` > 0; they cancel the error a gm offset or a mode-dependent ramp rate (`fold_spd` `kmode`) leaves on a curved ramp) |
| `cmp` | `v` (voltage) | `e`, `th` | `vth` 0.5, `vos` 0, `muth` 0 (threshold servo step, V per cycle), `th_0` 0, `pol` 1, `vn` 0 |
| `sspd` | `phi` | `v` | `amp` 0.3, `vcm` 0.5, `cs` 1 pF, `temp` 300 |
| `bbpd` | `ref`, `div` | `e`, `terr` | `sigma` 0 |
| `gm` | `v` | `i` | `gm` 1 mS, `vref` 0.5, `imax` 1 mA |
| `loop_filter` | `i` | `v` | `r` 3 kΩ, `c1` 100 pF, `c2` 7 pF, `duty` 1, `v0` 0.5, `steps` 8 |
| `vco` | `v` | `clk` | `f0` 6.44 GHz, `kvco` 100 MHz/V, `v0` 0.5, `jitter` 2 fs, `duty` 0.5 |
| `dco` | `code` | `clk` | `f0` 6.5 GHz, `kdco` 953.7 Hz/LSB, `jitter` 2 fs, `duty` 0.5 |
| `lf_vco` | `i` (delayed), `stop`, `N` | `t`, `phi`, `v`, `h` | `tp`, `r`, `c1`, `c2`, `r3`, `c3`, `f0`, `kvco`, `v0`, `jitter`, `phi0`, `duty` |
| `divider` | `clk`, `N` | `div` (registered), `h` (registered) | – |
| `dsm` | – | `N`, `qacc`, `qnext` | `n_int`, `frac`, `order` 2, `bits` 16, `phase` 0, `half` 0 |
| `lms` | `e` (delayed), `qacc`, `h` | `d`, `g1`, `g3`, `g2`, `gdc` | `mu1` 2⁻¹², `mu2`, `mu3`, `mudc` 0, `g1_0` 1, `g2_0`, `g3_0`, `gdc_0` 0, `start` 20 000, `dcpre` 0, `dcc` 0 |
| `dlf` | `e`, `terr` | `code` | `alpha` 1, `beta` 32, `bits` 20, `frac` 0, gear shifting `th1` 100 ps, `ka1` 128, `kb1` 32, `th2` 200 ps, `ka2` 4096, `kb2` 1024, `latency` 0 (reference cycles by which the code leaves late; integer ≥ 0) |

Full per-block documentation (parameters, state, per-cycle variables) is the docstring at the top of each file in `blocks/` and the tooltip in the GUI.

## 9. Open items

1. **The edited `rspll_frac` needs a look (not changed here).** FSR was changed to 180 ps but `dtc.gain` and `dtc.offset` still carry the 340 ps value (0.456). The LMS compensates the gain (g1 = 1.90), but the code spans x = −0.148 … 0.880 of the DTC, i.e. 185 ps of delay range in a 180 ps DTC, with `sat = 0` hiding it. Staying inside 0 … 1 needs `offset` ≈ 0.60 and FSR ≳ 190 ps (or less gdc). The README quotes the numbers of the file as committed (139.2 fs, §4.1); only its editor screenshot of `rspll_frac` still shows the earlier version (FSR 340 ps, no LMS, 138.9 fs).
2. **Slope PD, not yet modelled:** a current-source ramp beyond an RC toward a far rail with the source's channel noise (`gamma`, `veff`; Liao and Dai, Jin et al.); the saturated region of a MOS charging switch (Mercandelli et al.'s pMOS near lock); frequency acquisition (the model acquires from any offset); a DAC-set ramp start (Jin et al.'s merged CS-DTC, no separate DTC) and a code-set ramp capacitor (Liu et al.'s variable-slope QE cancellation); flicker noise; charge injection, turn-on delay and hold droop; comparator noise and offset (Wu et al. and Jin et al. trim the threshold with a ΔV-DAC); Wu et al.'s half-cycle delay of the second sampling stage.
3. **Literature.** Liao and Dai's eq. (2)–(3) and Mercandelli et al.'s eq. (3) carry 4kTγ·gm·t_res/C² for the current source. One device's white current noise of one-sided density 4kTγ·gm puts 2kTγ·gm·t on C in t (the same convention gives kT/C for the RC ramp, which the circuit simulation in §5.3 confirms; with 4 it would give 2kT/C and break equipartition). A 1:1 mirror copying its reference device's noise would give their 4. With `gamma` > 0 `slope_spd` models the current source's channel noise and adds 4kTγ·I·t/(V_eff·cs²) with I = |vdd − v0|/r, which is the 2kTγ·gm·t/C² of one device given above (gm = 2I/V_eff). Jin et al. (JSSC 59(8), 2024) give the same expression in their eq. (1), v² = 4kTγ·I_ramp·t_on/(C_charge²·V_eff).
4. **`validation/blocks/ramp_spd.py` (V6, V12, V12j, F12) now uses λ·kT/Cs2 for the charge sharing** (fixed 2026-11-18; it used kT/(Cs1 + Cs2)). The two agree for Cs1 = Cs2 (V6, Wu et al.); for Mercandelli's 250/750 fF the new value is about 3× lower. V12j and F12 were rerun with it and no verdict moved; the earlier runs are kept as `v12j_*_run1` and `f12_*_run3`. V6 and V12 were not rerun, since their capacitors are equal. F13 (§5.8) runs Mercandelli's loop with `slope_spd` (a resistance to their 0.9 V supply, their slope at lock): 13.3 fs per sample (hand 13.0 fs), against 19.1 fs with the old formula.
5. **Digital loop, not modelled:** any latency of the digital path beyond the default, unless `dlf.latency` is set (with 0 the decision at one reference edge sets the period that follows it). The delay is a whole number of reference cycles and applies to the filter's output only; a separate latency of the integral path or a fraction of a cycle has no parameter.
