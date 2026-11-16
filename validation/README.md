# Validation against published work

Each script builds a small diagram from the normal block library, runs it through `pllsim.run`, and compares the result with a closed-form result or a measurement from a published paper. Tolerances are fixed in advance: either 4× the estimator scatter (z = error / σ, |z| ≤ 4) or a stated model error.

```bash
cd validation
python3 v1_conventions.py --plot    # ~2 s
python3 v2_gardner.py --plot        # ~50 s
python3 v3_riley.py --plot          # ~2 min
python3 v4_tertinek.py --plot       # ~30 s
python3 v5_sampler_dtc.py --plot    # ~25 s
python3 v6_wu2019.py --plot         # ~8 min
```

Figures go to `validation/figures/`. Test fixtures (blocks that exist only for these checks) are in `validation/blocks/`.

| | Reference | What is checked | Blocks exercised | Result |
|---|---|---|---|---|
| V1 | Demir, Mehrotra, Roychowdhury, TCAS-I 2000 (white-FM limit); estimator conventions | White-FM L(f) = f0³σ²/f² (exact edge-sampled form), reference floor, divider at −20·log₁₀N, tone dBc rule | `dco`, `divider`, `reference`, `analysis.py` | all within 4σ; tone rule exact (0.000 dB) |
| V2 | Gardner, IEEE Trans. Commun. 1980 | Sampled-loop poles and the stability limit ωn² < ωi²/(π(π+ωiτ2)), **reference sampling and sub-sampling** | `lf_vco`, `spd`, `sspd`, `gm`, `linear.py` | 24/24 points: fitted c1, c0 within 1e-4 of the exact recurrence (typ. 1e-5); unstable points grow, stable decay |
| V3 | Riley, Copeland, Kwasniewski, JSSC 1993 | MASH ΔΣ phase noise (2π)²/(12fref)·\|2sin(πf/fref)\|^2(m−1), open loop and through a closed **reference-sampling** loop, orders 2 and 3 | `dsm`, `divider`, `dco`, `lf_vco` | all bands within 4σ, except MASH-3 at N = 43, 1–10 MHz: +0.28 dB (see below) |
| V4 | Tertinek, Gleeson, Feely, TCAS-I 2010 | Exact rms timing jitter of a first-order **bang-bang** PLL with accumulative jitter (eq. 60), K/σ from 0.075 to 9.6 | `bbpd`, `dlf`, `dco`, `divider` | 8/8 within 4σ (worst +2.3 % at K = 0.075σ, where the scatter is 2.9 %; ≤ 0.5 % for K ≥ 0.15σ); optimum 1.271σ vs 1.259σ (eq. 60) |
| V5 | Gao et al. (SSPD kT/C), Sharma & Krishnaswamy JSSC 2019 (RS-PD kT/C), W. Wu IEEE CAS tutorial 2024 (DTC QN) | In-band sampler noise of the **time-domain** sub-sampling and reference-sampling loops at the published test vectors; DTC quantization noise (2πTres)²fref/12 | `sspd`, `spd`, `lf_vco`, `dtc`, `dsm` | SS −130.82, RS −131.17 dBc/Hz (single-ended = published differential + 3.01 dB), engine within 4σ; DTC QN −162.6 dBc/Hz (slide: −163), error 0.002 dB |
| V6 | Wu et al., JSSC 54(5) 2019 (28 nm, 75 fs analog fractional-N sampling PLL) | Rebuilt from its published parameters; jitter with and without the reference doubler vs measured | `reference`, `dsm`, `dtc`, `ramp_spd` (new), `gm`, `lf_vco` | doubler gains match, one marginally (in band 2.24 dB vs 3 dB in the text, 3.34 dB from the markers; IPN 2.50 vs 2.26 dB); sampler 6.3 % of IPN (paper: < 10 %); absolute jitter 57.7 vs 74.2 fs and 76.9 vs 96.2 fs: **pre-set 15 % tolerance missed**. The missing power is about half close in (10–200 kHz; the reference path is non-white there, as the authors' own budget shows, and every PLLSim block is white) and half near the bandwidth (200 kHz–2 MHz; the loop zero and RC pole are not published); 2–10 MHz agrees (22.4 vs 21.1 fs) |

## Findings worth knowing

- **Non-uniform sampling in fractional-N reference sampling (V3).** The excess is consistent with this mechanism (it scales with Tvco/T as shown below; the independent review found the same N_k × δT product term in the divider path). Without a DTC, the sampling instant (the divider edge) moves by the accumulated quantization error, up to about ±2 VCO periods for MASH 1-1-1. The gm pulse starts there, so the charge timing is modulated by the same sequence that sets the error. This folds high-frequency quantization noise in: +0.28 dB over Riley's LTI prediction at 1–10 MHz at N = 43. There is also a floor near −125 dBc/Hz below 2 MHz at N = 43, which was not rechecked at N = 172. The 1–10 MHz excess scales with Tvco/T: +0.10 dB at N = 86, +0.01 dB at N = 172. MASH 1-1 stays within the scatter at every N. Riley's formula assumes uniform sampling; the timestamp model does not.
- **Large-signal residuals (V2).** The residual against Gardner's linear recurrence scales with the step size: linearly in reference sampling, consistent with the moving sampling instant, and quadratically in sub-sampling, consistent with the sine PD's curvature (it sees the VCO phase with no ÷N). Small-signal tests need steps of 1e-4 VCO period or less.
- **DTC quantization noise is not quite white (V5).** With a MASH-driven code it matches (2πTres)²fref/12 over the band but reads about 5 dB lower below 100 kHz, with MASH tones. The formula assumes a white, uniform error.
- **Estimator scatter on steep spectra (V1).** On a 1/f² spectrum the band power is carried by the lowest bins, so its scatter is set by the effective number of bins (Σp)²/Σp², not the bin count (20 seeds of a pure random walk: 0.54 dB over 0.1–75 MHz).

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
