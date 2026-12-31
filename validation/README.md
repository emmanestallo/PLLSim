# Validation against published work

Each script builds a small diagram from the normal block library, runs it through `pllsim.run`, and compares the result with a closed-form result or a measurement from a published paper. Tolerances are fixed in advance: either 4× the estimator scatter (z = error / σ, |z| ≤ 4) or a stated model error. σ of a band power is `pllsim.band_scatter` (V1, V3, V5; see "Estimator scatter" below).

```bash
cd validation
python3 v1_conventions.py --plot    # ~2 s
python3 v2_gardner.py --plot        # ~50 s
python3 v3_riley.py --plot          # ~2 min
python3 v4_tertinek.py --plot       # ~30 s
python3 v5_sampler_dtc.py --plot    # ~25 s
python3 v6_wu2019.py --plot         # ~8 min
python3 v8_rossoni2024.py --plot    # ~5 min with the cached calibration (~15 min without)
python3 v9_castoro2023.py --plot    # ~25 min
python3 v10_moleri2024.py --plot    # ~15 min
python3 v11_wu2021.py --plot        # ~25 min
python3 v12_mercandelli2020.py --plot   # ~7 min
```

V8-V12 test DTC-based chips from the conference-papers folder against what their authors measured. They
calibrate the random noise once on the paper's clean-state PN markers (and the loop bandwidth, which no
digest publishes), freeze it, switch on what the paper switched, and compare numbers the calibration did
not touch. Bang-bang loops are run at two corners of the unpublished BBPD input noise (A: least white
noise the markers allow, B: most); a check is PASS if both corners pass, FAIL if both fail, OPEN if they
straddle. Each docstring has the published inputs, the assumptions, the calibration, the tolerances
(fixed before the first run) and the record of reruns; first runs are kept in `results/` as they came
out. Results are written to `results/*.json`; the slides in `docs/paper_validation/` read them.

Figures go to `validation/figures/`. Test fixtures (blocks that exist only for these checks) are in `validation/blocks/`.

| | Reference | What is checked | Blocks exercised | Result |
|---|---|---|---|---|
| V1 | Demir, Mehrotra, Roychowdhury, TCAS-I 2000 (white-FM limit); estimator conventions | White-FM L(f) = f0³σ²/f² (exact edge-sampled form), reference floor, divider at −20·log₁₀N, tone dBc rule | `dco`, `divider`, `reference`, `analysis.py` | all within 4σ (largest \|z\| 1.9, the reference floor: −0.059 dB, σ 0.032 dB); tone rule exact (0.000 dB) |
| V2 | Gardner, IEEE Trans. Commun. 1980 | Sampled-loop poles and the stability limit ωn² < ωi²/(π(π+ωiτ2)), **reference sampling and sub-sampling** | `lf_vco`, `spd`, `sspd`, `gm`, `linear.py` | 24/24 points: fitted c1, c0 within 1e-4 of the exact recurrence (typ. 1e-5); unstable points grow, stable decay |
| V3 | Riley, Copeland, Kwasniewski, JSSC 1993 | MASH ΔΣ phase noise (2π)²/(12fref)·\|2sin(πf/fref)\|^2(m−1), open loop and through a closed **reference-sampling** loop, orders 2 and 3 | `dsm`, `divider`, `dco`, `lf_vco` | every scored band within 4σ (largest \|z\| 1.2). MASH-3 at N = 43, 1–10 MHz is reported, not scored: +0.28 dB at σ = 0.10 dB, z = 2.8, also inside 4σ (see below) |
| V4 | Tertinek, Gleeson, Feely, TCAS-I 2010 | Exact rms timing jitter of a first-order **bang-bang** PLL with accumulative jitter (eq. 60), K/σ from 0.075 to 9.6 | `bbpd`, `dlf`, `dco`, `divider` | 8/8 within 4σ (worst +2.3 % at K = 0.075σ, where the scatter is 2.9 %; ≤ 0.5 % for K ≥ 0.15σ); optimum 1.271σ vs 1.259σ (eq. 60) |
| V5 | Gao et al. JSSC 2009, eq. 14 (SSPD kT/C, single-ended), Sharma & Krishnaswamy JSSC 2019, eq. 4 (RS-PD kT/C, differential), W. Wu IEEE CAS tutorial 2024 (DTC QN) | In-band sampler noise of the **time-domain** sub-sampling and reference-sampling loops at the papers' vectors and at one second-hand sub-sampling vector; DTC quantization noise (2πTres)²fref/12 | `sspd`, `spd`, `lf_vco`, `dtc`, `dsm` | SS, Gao's example (10 fF, 55 MHz, 0.4 V): −133.27 dBc/Hz, printed −133. SS, second-hand (5 fF, 40 MHz, 0.5 V, −133.83 differential; not in Gao's paper): −130.82 single-ended. RS (10 pF, N = 48, 50 MHz, 0.5 V): eq. 4 gives −134.18 differential, −131.17 single-ended; the paper's text prints −134.9, which eq. 4 gives at N = 44.2 (2.21 GHz / 50 MHz, the carrier of its Fig. 7). Engine within 4σ at all three (largest \|z\| 1.4); DTC QN −162.6 dBc/Hz (slide: −163), error 0.002 dB (σ 0.028 dB, indicative only: MASH tones) |
| V6 | Wu et al., JSSC 54(5) 2019 (28 nm, 75 fs analog fractional-N sampling PLL) | Rebuilt from its published parameters; jitter with and without the reference doubler vs measured | `reference`, `dsm`, `dtc`, `ramp_spd` (new), `gm`, `lf_vco` | doubler gains match, one marginally (in band 2.24 dB vs 3 dB in the text, 3.34 dB from the markers; IPN 2.50 vs 2.26 dB); sampler 6.3 % of IPN (paper: < 10 %); absolute jitter 57.7 vs 74.2 fs and 76.9 vs 96.2 fs: **pre-set 15 % tolerance missed**. The missing power is about half close in (10–200 kHz; the reference path is non-white there, as the authors' own budget shows, and every PLLSim block is white) and half near the bandwidth (200 kHz–2 MHz; the loop zero and RC pole are not published); 2–10 MHz agrees (22.4 vs 21.1 fs) |
| V8 | Rossoni et al., ISSCC 2024 (8.75 GHz DTC BB-PLL, RCVS-DTC) | Measured INL (digitized, ACZ off 1.2 ps pp / on 242 fs pp) → spurs, discrete jitter, jitter vs 13 channels; random part off vs on | `dsm`, `lms`, `dtc_lut`, `bbpd`, `dlf`, `dco`, `divider` | 5 pass, 3 fail. ACZ on: spurs, discrete jitter (+9 %), 13 channels (≤ 8 %) pass; 3.8 kHz line −61.8 vs −66.3 dBc fails (the digitized curve alone gives −61.8 open loop). ACZ off: line −48.4/−49.0 vs −50.9 dBc passes; discrete jitter +17/+26 % and the channel curve (≤ 20 %) fail: the BBPD tracks the median of a bimodal INL error, which depends on the unpublished PD noise |
| V9 | Castoro et al., ISSCC 2023 (9.25 GHz multi-DTC BB-PLL) | One vs three DTCs (noise averaging), 120° phase shift (spur cancellation) | three `dsm` (`phase`), `lms`, `dtc`, `bbpd`; `avg3`, `tshift` | 2 pass, 1 open, 1 fail; the noise calibration does not hold (every fit misses 1 MHz by 3.8 dB and integrates to 120–133 fs vs 69 fs), so the averaging checks (ratio 1.06/1.15 vs 1.243; in-band +1.0/+3.0 vs 4.8 dB) are not meaningful; 120° cancellation passes (by construction: matched DTCs); the engine self-check (each harmonic within 1.5 dB of the 3-phasor sum) fails at 14.6 dB on harmonics 2 and 3, which sit near the noise floor; harmonic 1 follows it within 1.7 dB (corner A) and 0.2 dB (B) |
| V10 | Moleri et al., VLSI 2024 (9.275 GHz DTC BB-PLL, DTC chopping) | Calibrated chopping on → jitter with chopping off; spur removal; 1 MHz noise rise | two `dtc` (±code), `chop`, `bbpd`, `dlf`, `dco`, `divider` | 2 pass, 1 fail: off-state jitter 94.8/98.8 vs 93.0 fs and spur removal pass; 1 MHz rise +0.3/+0.2 vs +1.6 dB fails |
| V11 | Wu et al., ISSCC 2021 (14 nm analog sampling PLL, DTC range reduction) | One vs two VCO cores; jitter vs fvco 5.2–7.0 GHz with and without range reduction (10-b 320 ps DTC saturating) | `dtc` (`sat`), `ramp_spd`, `gm`, `lf_vco` (half-integer N), `dsm`/`dsm_half`, `lms`, `bbpd` | 3 pass, 2 fail: one core 96.9 vs 91.5 fs, range reduction on within 12 %, off inside the offset bracket at all five channels below 6.25 GHz; the strict cliff test fails on the centred offset at 6.0 GHz (+6 % vs > 10 %) and 6.6–7.0 GHz misses (expected: DTC noise not scaled with range) |
| V12 | Mercandelli et al., ISSCC 2020 (12.5 GHz type-I sampling PLL) | Far (15.6 MHz) / near-integer (30.5 kHz) spur ratio through the calibrated loop | `dtc`, `ramp_spd`, `gm`, `lf_vco` (type I), `dsm`, `lms`, `bbpd` | 1 fail: −3.8 vs −10.8 dB; the noise markers pick a 9 MHz loop, the spur needs about half that |

### Functional checks (F8–F12): does the model behave like the loop?

The checks the slides in `docs/paper_validation/` report. Same five chips, no fitting, spur levels not
checked. Per chip: the loop transfer measured inside PLLSim (cross-spectrum of a reference-path noise
source with the output, `functional.xfer`) against a hand loop model and the paper's bandwidth; phase
noise and jitter from hand-calculable sources only, against a hand budget (and, loosely, the chip); spur
positions; DTC-gain LMS locking from g1 = 0.9 to its hand value; the paper's technique on/off. One run at a
time, under 0.7 GB each.

```
python3 f8_rossoni2024.py --plot      # ~30 s each
python3 f9_castoro2025.py --plot
python3 f10_moleri2026.py --plot
python3 f11_wu2021.py --plot
python3 f12_mercandelli2022.py --plot
```

| | Loop: PLLSim / hand / paper | Noise: jitter PLLSim / hand (chip) | Spurs | LMS | Technique | Result |
|---|---|---|---|---|---|---|
| F8 | −3 dB 2.56 / 2.76 MHz / not published | 35.4 / 35.1 fs (chip 50.5 random) | k × 61 kHz | 1.0004 vs 1.0005 | ACZ INL: spur −12.2 dB (chip −15.4) | 6 / 6 |
| F9 | 1.24 / 1.27 MHz / not published | 54.2 / 54.0 fs (authors’ Fig. 4 model) | h3 under the detector in one path | 4 gains at 1.0255 vs 1.0256 | 3 paths −3.15 dB (hand −2.96); 120° removes h1, h2, keeps h3 | 6 / 7 |
| F10 | 0.95 / 1.00 / ~1 MHz | 73.0 / 69.9 fs (chip 79.3) | k × 42.7 kHz | 1.0138 (ON, OFF) | chopping removes the line; 1 kHz −19.3 dB (chip −3.8: other 1/f) | 6 / 6 |
| F11 | 1.27 / 1.27 / 1.2 MHz (paper value used as the design) | 59.6 / 59.6 fs (chip 83.4) | k × 300 kHz, ×600 kHz with RR | 1.0158 vs 1.0159 | RR: 5.2 GHz 204 → 60 fs (chip 259 → 84); 6.2 GHz +33 % without RR, from the INL over the doubled range (ideal DTC: 58 fs; chip: no rise) | 5 / 6 |
| F12 | crossover 5.45 / 5.57 / 5.77 MHz (published gains); −3 dB 8.58 / 8.69 MHz | 45.4 / 45.0 fs (chip 58.2) | k × 122 kHz | 1.0480 vs 1.0494 | DPEC not modelled | 5 / 5 |

28 of 30 pass (chip comparisons are reported, not scored). Against the chips, V11 is the one fully independent
case (every source published): the hand sources explain 51 % of its jitter power; for V8, V10 and V12 the
oscillator is read off the chip's own far-out marker. Open: F11 shows an INL-induced hump near 10 kHz at
6.2 GHz that is not a line of the code sequence. Fixes made after first runs (read-out, F9's hand value, and
one extra cycle of delay in the F11/F12 hand loops, which had made F12's -3 dB look 11 % low) are in each docstring.

### F13: the slope sampling PD in three published loops

`f13_slope_papers.py` (about 1 min) puts `blocks/slope_spd.py` into loops from three papers in the Dropbox folder. The block is an RC ramp: a resistor charges the sampling capacitor `cs`, which holds the sample, toward `vdd`; one hold capacitor `ch`. Each loop gets the paper's slope at the lock point. The tolerances were fixed before the first run (2026-11-18, with the earlier linear ramp) and were not changed when the block became an RC ramp (2026-11-21); there was no fitting. Fixture: `blocks/ref_fstep.py`, a reference with a frequency step.

| | Loop | Check | PLLSim | Hand / paper | |
|---|---|---|---|---|---|
| M | Mercandelli et al., JSSC 2022: type I, their pMOS switches to Vdd = 0.9 V as a resistance, 15.1 V/ns at lock (their saturated pMOS, straighter near lock, is not modelled), cs = 250 fF into ch = 750 fF | M1 crossover | 5.57 MHz | paper 5.77 MHz (15 %) | pass |
| | | M2 kT/C jitter, 10 kHz – 100 MHz | 2.58 fs | 2.58 fs (10 %) | pass |
| | | M3 input-referred jitter per sample | 13.32 fs | 13.02 fs (5 %); paper Fig. 14: whole SPD < 20 fs | pass |
| W | Wu et al., JSSC 2019: type II, their RC ramp, 5 GV/s at lock, cs = ch = 200 fF (V6 loop) | W1 SPD floor in band, reference-referred | −169.81 dBc/Hz | 3kT/200 fF −169.91 (1 dB); paper < −170 for kT/CS1 (−174.7) | pass |
| Y | Yang et al., TCAS-I 2025, Sec. II: type II, 5 GV/s at the 0.3 V lock level (their ramp linear over 200 ps; here RC, τ = 140 ps), 2 MHz | Y1 designed loop | 2.00 MHz, 59.9° | 2 MHz, 60° | pass |
| | | Y2 start-level rail hit after 16 frequency/phase steps on two designs (2 MHz as crossover / as −3 dB): linear vs timestamp | agree in 31 of 32 | | **fail** |
| | | Y3 true cycle slips (none by construction: edge k pairs with edge k) | none | | pass |

6 of 7 pass. Y2 fails at f_e = +3·f_BW (2 MHz read as crossover): the linear model peaks at −53.4 ps, past the 49.9 ps margin to the ramp's start, and the timestamp model at −47.5 ps. The RC ramp's slope rises to 1.43·K below the lock level and falls above it, so early edges see more loop gain than the linear model and late ones less; a linear prediction near the rail is no longer exact (it was to 0.1 ps on the linear ramp, 7 of 7). The RC ramp has no top rail. The linear model puts the early rail at 2.8·f_BW (crossover) or 2.0·f_BW (−3 dB); the runs hit it between 3 and 4·f_BW, or between 2 and 3·f_BW. The paper's rule of thumb is "slip at 2·f_BW"; their loop components are not given. Details are in the script's docstring and in `docs/PLLSim_guide.md` §5.8.

### F14: Wu et al., JSSC 2019, rebuilt with the RC slope PD

`f14_wu2019_rc.py` (about 1 min; `--plot`, `--diag`) rebuilds the 28 nm, 75 fs analog sampling PLL with `slope_spd`, the RC-charging SPD the paper describes (Sec. IV-B). The model has the 104 MHz doubled reference with the measured 48.5 ps duty error (fixture `blocks/ref_dbl.py`: every other edge late, `h` for the DCC) and MASH 1-1. The `lms` learns KDTC (g1) and the DCC (gdc) from the SPD's comparator. The DTC is 10 b with a 642 fs LSB, followed by the RC ramp (500 Ω, CS1 = CS2 = 200 fF, 5 GV/s at lock) and V6's P+I loop. The tolerances were fixed before the first run; the hand budget uses only the paper's numbers (DTC floor −160 dBc/Hz, 642 fs/√12, 3kT/CS1, VCO −125 dBc/Hz at 1 MHz). Expected before the run: the calibrated jitter would land near V6's, since the RC ramp's noise is kT/CS1, the value V6's linear ramp used.

| Check | PLLSim | Hand / paper | |
|---|---|---|---|
| B1 loop vs hand: in band 0.3 dB, −3 dB and crossover 10 % | +0.30 dB; −3 dB 876 kHz; crossover 569 kHz | 786 kHz; 617 kHz | **fail** (post-hoc: record scatter; 4× record 787 kHz, +0.02 dB) |
| B2 crossover vs paper ~600 kHz (15 %) | 569 kHz (−3 dB 876) | 600 kHz | pass |
| N1 vs hand budget: PN 1 dB, jitter 10 % | −3.4 / −1.5 / −0.8 dB; 42.6 fs | 49.6 fs | **fail** (post-hoc: white LSB/√12, 27.9 fs, is an upper bound; the undithered truncation is tonal, 11.0 fs, and with it the hand budget gives 42.5 fs; with the LMS running it is 18.8 fs) |
| N2 vs chip, reference floor set by hand for −115 dBc/Hz at 400 kHz (lands 0.6 dB under; reported) | 59.3 fs (104 MHz), 78.4 fs (52 MHz) | chip 74.2, 96.2 fs; V6 57.7, 76.9 fs | info |
| N2b doubler IPN improvement (1 dB) | 2.43 dB | 2.26 dB | pass |
| N3 SPD share of IPN (< 10 %) | 1.6 % net (5.8 % counted as V6 did) | paper: SPD + GM + MMDIV < 10 % | pass |
| S1 near-integer 6240.1 MHz, 1 LSB DTC bow: lines at 100, 200 kHz | 100.0, 200.0 kHz | | pass |
| L1 KDTC from 0.5 settles to 1 (1 %) | 1.0000 in 59 µs | paper: < 1 %, < 50 µs | pass |
| L2 DCC settles to δ/T_vco = 0.307 (2 %) | 0.3069 in 65 µs | paper: 20 µs | pass |
| T1 DCC on: g1, gdc settle, no alternating error, jitter within 10 % of no duty error | 0 fs alternating; 52.5 vs 51.7 fs | | pass |
| T1 DCC off: alternating error δ/2 (10 %), g1 and jitter worse | 24.39 ps; g1 0.879; 427 fs (8.1×) | δ/2 = 24.25 ps | pass |
| R1 RC bend vs an ideal linear ramp, noise off (1 %) | +0.97 % (6.33 GHz), +1.13 % (near-integer) | | **fail**: a real RC effect, against a tight limit (post-hoc: the bend adds 2.7 and 8.5 fs in power, 0.1 % and 1 % of the calibrated 6.33 GHz total, 59 fs) |
| R1 with the DTC off (reported) | 1030 fs | linear ramp 723 fs | info |

7 of 10 pass (T1's two rows are one check). None of the three fails is a model fault. B1's tolerance was tighter than its 2¹⁸-cycle record supports. N1's hand budget used white DTC quantization, an upper bound that an undithered MASH-driven code undercuts with lines. R1 measures a real RC effect, the bend rectifying the picosecond DTC residual, just over a tight 1 % limit at the near-integer channel. The RC SPD changes nothing measurable at the chip level: 59.3 fs against V6's 57.7 fs with a linear ramp, and the chip's 74.2 fs. The remaining gap is V6's (close-in reference noise, unpublished loop shape). What the model adds is that both calibrations work through the SPD's comparator. Without the DCC, the duty error corrupts KDTC and costs 8× in jitter, as the paper argues. Details and the post-hoc reads are in the script's docstring.

### Journal round (V9j–V12j)

The same chips rebuilt from their JSSC versions (in the RF Digital / RF Analog PLL folders), which publish
what the digests left out. Where a journal states the inputs of the authors' own simulations, those are
reproduced too: same inputs, PLLSim's blocks, compared with the authors' numbers. Checks run after a
result had been seen (a published value found late, or a reading chosen after a failed run) are labelled
and reported apart. Script docstrings carry the inputs, assumptions, tolerances and record, as above.

```
python3 v9j_castoro2025.py --plot          # ~2 min
python3 v10j_moleri2026.py --part 1 --plot # ~10 s; --part 2 ~12 min; --part 3 (needs part 2) ~2 min
python3 v11j_wu2021.py --plot [--bw3db]    # ~8 min each
python3 v12j_mercandelli2022.py --plot     # ~5 min
```

| | Journal | What it added | Result |
|---|---|---|---|
| V8 | Rossoni et al., JSSC 2024 | DTC jitter 83–130 fs; no loop values or noise budget | not rerun: the DTC jitter sits at corner A (101 fs) and V8 had no OPEN verdict to settle |
| V9j | Castoro et al., JSSC 2025 | every input of the authors' spur-cancellation simulation (Fig. 4) and its 10 % mismatch case (Fig. 10) | authors' simulation, linear PD (their eq. 4): 4 of 7, every line 1–2 dB above theirs (h1 −47.9 vs −49.3, 120° h3 −66.4 vs −68.4, mismatch h1 −72.7 vs −74.0 dBc); mismatch h2 −84.5 vs "below −90", which a linear 3-phasor sum of their own h2 cannot reach (−85.4). Closed loop with bang-bang PDs at their 250 fs noise: 1 of 7 (≈ 1 ps of cycle-to-cycle INL error overdrives the BBPDs and h2 drops 10 dB; the mismatch case lacked the per-path offset calibration of their Fig. 9, so it is not interpreted). Their single-path harmonics behave like a linear PD (inference) |
| V10j | Moleri et al., JSSC 2026 | the authors' simulation inputs (cubic INL fit, MASH 1-1, 1 MHz loop, DTC flicker); the measured static INL (359.5 fs pp); the statement that the measured spur is set by dynamic INL (457 fs pp with memory) | authors' simulations 9 of 9 (spurs within 0.3 dB, jitter within 10 %; flicker 19.9/3.7 vs 18.1/3.6 fs, the first only fixing the carrier reading); static-INL spur at 342 kHz −59.5 (linear) / −58.5 (closed loop) vs their −60.5 dBc. Chip, closed loop: 0 of 3 (OFF jitter 82.1 vs 93.0 fs, 1 MHz rise +0.2 vs +1.6 dB, 1 kHz drop −7.9 vs −3.8 dB); the static INL gives −58.2 dBc where the chip shows −52.0 (dynamic INL, per the paper). The paper gives two DTC flicker levels 5 dB apart (Sec. III: −135 dBc/Hz at 1 kHz, “consistent with” DTC simulations; Sec. V-A: −163 dBc/Hz floor with a 200 kHz corner, −140 at 1 kHz). Run 1 used the first; rerun after the fact with the second: 1 kHz drop −4.1 dB, PASS. BBPD-noise bracket collapsed (A = B) |
| V11j | Wu et al., JSSC 2021 | loop bandwidth 1.2 MHz, XO / DTC / VCO noise, DTC INL shape, centred code | run 1 (1.2 MHz as the open-loop crossover): calibration invalid (1 MHz marker ≥ 1.9 dB high at every C2 pole; its rule also let the 10 MHz marker go unchecked), so not scored. Run 2 (`--bw3db`, 1.2 MHz read as the closed-loop −3 dB bandwidth, chosen after run 1 failed, reported apart): calibration valid (1 MHz −0.29 dB); 4 pass, 2 fail: IPN 93.1 vs 83.4 fs, one core 100.3 vs 96.3 fs, 10 MHz −147.2 vs −149.0 dBc/Hz, range reduction on within 14.9 %; without it, 5.4 GHz falls outside the A..B bracket and 6.6–7.0 GHz is 16 % low. The in-band noise still needs 458 fs at the reference vs 276 fs from the published XO and DTC |
| V12j | Mercandelli et al., JSSC 2022 | the loop: K_PD 15.1 V/ns over 51 ps, C1 250 fF, C2 750 fF, K_F 30 MHz/V (f_BW 5.8 MHz) | 2 pass, 1 open, 1 fail with no loop fit: far/near spur −9.5/−8.7 vs −10.5 dB (the digest run's −3.8 failed), 1 MHz marker within 0.6 dB, 10 MHz open; the spur-vs-offset curve misses by up to 4.3 dB (the chip rolls off about an octave earlier: the RC section is unpublished and K_PD / K_F are nominal, with Ispd trimmable; half the K_PD would account for an octave); jitter 55.8/52.5 vs 58.2 fs (largely from the noise fit) |

## Findings worth knowing

- **Dynamic DTC INL is outside the model (V10j).** The JSSC version of V10 shows its −52.0 dBc spur comes from supply ripple and memory effects (457 fs pp), not the static INL (359.5 fs pp, which gives −58 dBc here). PLLSim's DTC is memoryless, so chip spurs set by dynamic INL can't be predicted from a static INL; a fit to the spur (the digest run) silently absorbs it.

- **A bang-bang PD tracks the median of its input (V8).** With a large DTC INL, the MASH toggles the time error between two INL branches, so the BBPD input is bimodal and the loop follows a larger pattern than the INL's mean; adding white PD noise linearizes it (V8's 3.8 kHz line: −48.2 → −51.0 dBc from 0 to 600 fs added, open loop −51.5, chip −50.9). Closed-loop spur predictions for BBPLLs therefore depend on the BBPD input noise, which papers rarely publish.
- **Digests rarely pin the loop (V8–V12).** Calibrations to four or five PN markers with white/1/f^γ PD noise and white-FM oscillators often cannot meet all markers (V9: 1 MHz off by 3.8 dB; V12: noise and spur data want different bandwidths), and a fit that meets the markers can still integrate to the wrong jitter (V9: 2×).
- **Independent review of V8–V12 (fable-reviewer, 17 Nov 2026).** It found errors in the check scripts, not in the engine: V10 read its spur on a virtual 2 f0 carrier (6 dB) and calibrated on the wrong analyzer trace; V12's RC pole was at 0.36 fc (with c2 = 0 the current sees R + r3); empty or one-bin 10 kHz marker windows (V11, V12); `dsm` phase preload shifted the code by a DC offset (now a pure phase shift); the spur floor was padded at the 1 kHz band edge (also in `pllsim/report.py` `find_spurs`, not yet changed there). All fixed in the scripts and rerun; first runs kept in `results/`. It verified the spectrum and line read-outs on a synthetic tone (≤ 0.01 dB), the per-cycle phase read-out, the LMS sign, the chop fixture and the digitized data.
- **Charge-share kT/C in the `ramp_spd` fixture (18 Nov 2026).** The fixture left kT/(cs1 + cs2) on cs2 after cs1 shared its charge with it. A switch between two otherwise floating capacitors conserves their total charge, and its noise drives only their difference (variance kT/C_series), so cs2 keeps λkT/cs2, λ = cs1/(cs1 + cs2): kT(1/cs1 + 1/cs2) referred to the sample. The library `slope_spd` had the same error (found by an independent review, checked against an Euler–Maruyama run of the noisy switch). The two formulas agree only for cs1 = cs2, so V6, V11, V11j, F11 and V12 (200 / 200 fF) are bit-identical (F11 rerun: same JSON, byte for byte). V12j and F12 (250 / 750 fF, 3× lower on that term) were rerun with their earlier results kept (`v12j_mercandelli2022_run1.*`, `f12_mercandelli2022_run3.*`): no V12j verdict moved (jitter 55.9 → 55.8 fs at corner A, markers within 0.02 dB, spur curves within 0.01 dB). F12's hand kT/C went from 19.1 to 13.0 fs, its jitter from 45.5 to 45.4 fs (hand 45.1 → 45.0); 5 / 5 still pass.

- **MASH-3 band at N = 43 (V3): +0.28 dB, not significant.** Through the closed reference-sampling loop the 1–10 MHz band reads +0.277 dB over Riley's LTI prediction at N = 43 and +0.013 dB at N = 172. The corrected scatter of that band is 0.10 dB (it was taken as 0.068 dB, which made the deviation 4.1σ and an exception), so +0.277 dB is 2.8σ, inside the 4σ rule. One mechanism would give an excess of this sign: without a DTC the sampling instant (the divider edge) moves by the accumulated quantization error, up to about ±2 VCO periods for MASH 1-1-1, the gm pulse starts there, and high-frequency quantization noise can fold in, in proportion to Tvco/T. The fall with N (an earlier run gave +0.10 dB at N = 86) has the trend that mechanism predicts. It is not established: no single band is significant, the runs at different N use the same MASH sequence, so their errors are not independent samples, and MASH noise is not strictly Gaussian. Longer records or several values of F would decide it; neither was run. Also open: a floor near −125 dBc/Hz below 2 MHz at N = 43, not rechecked at N = 172.
- **Large-signal residuals (V2).** The residual against Gardner's linear recurrence scales with the step size: linearly in reference sampling, consistent with the moving sampling instant, and quadratically in sub-sampling, consistent with the sine PD's curvature (it sees the VCO phase with no ÷N). Small-signal tests need steps of 1e-4 VCO period or less.
- **DTC quantization noise is not quite white (V5).** With a MASH-driven code it matches (2πTres)²fref/12 over the band but reads about 5 dB lower below 100 kHz, with MASH tones. The formula assumes a white, uniform error.
- **Estimator scatter (V1, V3, V5).** The relative variance of a band power is (1/K)·Σᵢⱼ pᵢpⱼ·[c + 2(K−1)/K·x]/(Σp)², c and x taken at the lag |i−j|: p are the predicted densities at the bins, K the number of Welch segments, c the correlation between bins of one Hann segment (4/9 and 1/36 at lags 1 and 2 without zero padding) and x that between two half-overlapping segments (`pllsim.band_scatter`, checked by `tests/test_band_scatter.py`). The checks used 1.5 (the window's noise bandwidth, which relates a tone's peak to its power) with K/1.06, counted zero-padded bins as independent, and took K = 8 where an odd segment length gives 7; their σ was 13 to 37 % too small. No verdict changed with the correction. On a 1/f² spectrum the lowest bins carry the band power, so the band scatters far more than its bin count suggests: 0.48 dB over 0.1–75 MHz for V1's divider edge (20 seeds of a pure random walk: 0.54 dB), against 0.03 dB for a flat spectrum. σ assumes Gaussian noise; where MASH tones carry the power (V5's DTC check) it is only indicative.

## Independent code review (fable-reviewer, 16 Nov 2026)

No error found in units, 2π factors, one- vs two-sided spectra, PSD normalization, noise levels, cycle timing, signs, the MASH, edge bookkeeping or `linear.py`. `dtc`, `dlf`, `dsm`, `lms` and `bbpd` are bit-identical to the thesis MATLAB blocks; the full `bbpd_dpll` loop matches MATLAB over five seeds (86.6 vs 86.9 fs mean, g1 0.81598 vs 0.81599). Findings, the first two reproduced here:

1. **Spur dBc reading (medium-low).** The GUI prints `f[1] − f[0]` = fs/nfft (zero-padded) as the resolution, but the README's rule `dBc = peak + 10·log10(1.5 × resolution)` needs fs/nperseg. Using the displayed number under-reads spurs by 10·log10(nfft/nperseg): 2.24 dB on `rspll`, `sspll`, `rspll_frac`; 0.40 dB on `bbpd_dpll`, `spd_pll`. The PSD and jitter are correct (V1's tone check uses fs/nperseg).
2. A block with `outputs = {}` crashes at cycle 0 (`engine.py:295`, `TypeError`).
3. Records shorter than 256 samples crash the spectrum functions (`analysis.py:37`).
4. `loop_filter` rounds `duty` to a multiple of 1/`steps`; a small duty can round to zero and open the loop silently.
5. Old-style `from_diagram` uses `n_int` (ignores the fraction) and the unrounded duty.
6. CLI `--set` makes every value a float (`--set lf.steps=16` fails).
7. `linear.py` returns NaN exactly at f = n·fref.
8. `requirements.txt` does not pin NumPy ≥ 2.0, which `np.trapezoid` needs.

## Not covered by an external reference

- The DTC + sign-LMS gain calibration and the split-path DTCs of `examples/bbpd_dpll.json` (checked only against the thesis MATLAB model).
- DLF gear shifting, and the type-II bang-bang loop (V4 is first order).
- The INL-driven fractional-spur prediction of `tests/fracspur.py` (checked against its own bit-true residual model).
- The older cycle-average `loop_filter` + `vco` + `divider` path.
