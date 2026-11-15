# PLLSim

A Python port of the thesis cycle-by-cycle time-domain PLL model (`../mainLoop.m`), split into blocks you wire together and edit in a VS Code Dark Modern GUI.

```bash
python3 -m pip install --user -r requirements.txt
python3 pllsim_gui.py                          # opens examples/bbpd_dpll.json
python3 pllsim_gui.py examples/spd_pll.json
python3 -m pllsim examples/bbpd_dpll.json      # no GUI: prints the jitter
```

## What is in it

| Example | Blocks |
|---|---|
| `examples/bbpd_dpll.json` | the thesis model: Reference → DTC → BBPD → DLF (gear shifting) → DCO → ÷N divider, MASH 1-1 DSM driving N, split-path DTCs with sign-LMS gain calibration |
| `examples/spd_pll.json` | sampling PD → gm stage → type-II loop filter (R, C1, C2) → VCO → ÷N divider |
| `examples/sspll.json` | **sub-sampling PLL**: the reference samples the VCO (sspd) → gm, pulsed for T/10 → `lf_vco` (exact continuous-time loop filter + VCO) |
| `examples/rspll.json` | **reference-sampling PLL**: the ÷N edge of `lf_vco` samples a reference sine (spd) → gm, current held for the whole period → `lf_vco` |

See **Analog sampling PLLs** below for `lf_vco`, the phase-domain linear model, and the cross-check between them.

The oscillator is set by its gain only: **DCO** `f = f0 + kdco·code` (Hz/LSB), **VCO** `f = f0 + kvco·(v − v0)` (Hz/V). The coarse/fine tuning-curve model of `DCOBlock.m` is gone. The oscillator sends a **clock** wire (its period and period jitter) to the **divider**, which counts N periods and outputs the divider edge.

The port was checked against the MATLAB model. Both ran 1.3 M cycles with the LMS turned on at cycle 10⁶:

| | MATLAB | Python |
|---|---|---|
| Jitter, 10 kHz – 100 MHz | 86.0 fs | 86.5 fs |
| LMS gain g1 | 0.8156 | 0.8159 (ideal Tdco/FSR = 0.8160) |
| L(f) at 100 kHz / 1 MHz / 10 MHz | −119.3 / −118.0 / −131.5 | −119.8 / −118.4 / −131.4 dBc/Hz |
| Run time | ~10 s | 5 s |

The only expected difference is the locked DLF code: −52838 in MATLAB and −52431 in Python. The MATLAB DCO is linear in period and the Python one is linear in frequency.

## Using the GUI

- **Blocks:** double-click a block type in the library, or drag it onto the diagram. Select a block to edit its parameters in PROPERTIES. Values take SPICE notation (`190p`, `6.5g`, `100meg`, `2**-12`).
- **Code:** **double-click a block**, or click the **{ }** in its header, to open its code in a tab. **Ctrl+S** saves the file and reloads the block, and every block of that type picks up the change. F5 also saves open code tabs before it runs. Errors show in OUTPUT and the line is highlighted.
- **Wires:** drag from a pin to a pin. An input has one driver; Delete removes the selection.
- **Plots:** after a run (F5), **click a wire or an output pin** to plot it. Ctrl+click adds another trace. The SIGNALS panel has two views:
  - **Waveform:** digital and voltage signals vs time. Digital values are shown as value / full scale (each port declares its full scale, e.g. the DLF code is divided by 2^(bits−1)).
  - **Spectrum:** the same signals over the last `pn_cycles` cycles. Digital wires are in dBFS/Hz (value / full scale) and voltage wires in dBV/Hz (dB re 1 V²/Hz). **Time wires** (reference, DTC and divider edges) show their **phase noise** L(f) in dBc/Hz at fref, with the rms jitter in the legend. A divider edge reads 20·log₁₀N below the oscillator in band. Clicking a time wire switches to this view.
  - Current and clock wires cannot be plotted.
- **Phase noise:** after a run, the PHASE NOISE tab shows L(f) and the rms jitter at the oscillator output. The method follows `PN_dBc.m`; the divider keeps the oscillator edges of the last `pn_cycles` reference cycles, so the curve is labeled with the divider's id. Every FFT bin is drawn, so spurs keep their height. The title shows the resolution (about fosc / (pn_cycles·N/4.5)), and a spur closer in than a few resolution bins can't be seen, so raise `pn_cycles` to see it. Spurs read in dBc/Hz: add 10·log10(1.5 × resolution) to get dBc (Hann window; see `WINDOW` in `pllsim/analysis.py`).
  - **Overlay a node:** with the PHASE NOISE tab open, click a time wire (e.g. `ref.t`) to draw its phase noise referred to the output (+20·log₁₀N). Ctrl+click adds more.
  - **Contributions:** re-runs the diagram once per noise source with the others off, plus once with no random noise. The last run is the deterministic part: ΔΣ, DTC and DLF quantization, and the bang-bang limit cycle. Each run is drawn on top of the total. They add up exactly only in a linear loop; in a bang-bang loop the BBPD gain depends on the jitter, and the no-noise run limit-cycles.
  - **Smooth** averages every curve in log-spaced bins to make them easier to compare; it flattens spurs.
- Keys: F5 run, Shift+F5 stop, Ctrl+S save, Ctrl+O open, Ctrl+Shift+N new block type, Ctrl+B side bar, Ctrl+J panel, Ctrl+0 fit diagram. Wheel zooms; dragging the background pans.

## Writing a block

Each file in `blocks/` is one block type: a few dictionaries and a `step` function. **New block type…** creates one from this template:

```python
"""Tooltip text."""

inputs = {"x": "voltage"}         # name: kind
outputs = {"y": "voltage"}
params = {"gain": 1.0}            # each one becomes b.gain


def reset(b):                     # optional: before every run
    pass


def step(b, x):                   # once per reference cycle
    return b.gain * x             # one value per output (comma-separated if several)
```

- **`b`** holds the block's parameters (`b.gain`), anything you store on it to keep from cycle to cycle (`b.integ = 0.0` in `reset`, `b.integ += ...` in `step`), and the run settings in `b.sim`: `fref`, `tref`, `n` (cycles), `k` (this cycle), `rng` (seeded numpy generator), `pn_cycles`.
- **Kinds:** `"time"` carries absolute edge times in seconds, `"digital"` a number, `"voltage"` volts, `"current"` amperes, and `"clock"` an oscillator's `(period, rms period jitter)` in seconds.
- **Optional extras** in the same file:

  | Line | Meaning |
  |---|---|
  | `defaults = {"N": 43}` | value of an input when nothing is wired to it (otherwise 0) |
  | `fullscale = {"code": 2**19}` | full scale of a digital output in plots (a number, or a function of `b` like `lambda b: 2 ** (b.bits - 1)`); default 1 |
  | `delayed = ["e"]` | these inputs read last cycle's value (LMS error) |
  | `registered = ["div"]` | every reader sees this output one cycle later (oscillators: the PD reads the divider edge on the next cycle) |
  | `noise = {"jitter": 0}` | noise-source parameters and the value that turns each off (used by Contributions) |

- **Feedback loops** need one `delayed` input or `registered` output somewhere in the loop. The canvas marks both with z⁻¹. Without either, the run stops with an "algebraic loop" message.
- A block that keeps `b.edges` (a list of oscillator edge-time arrays, as the divider does) gets a phase-noise plot.
- For speed, pre-draw noise in `reset` as a list (`b.noise = b.sim.rng.standard_normal(b.sim.n).tolist()`) and read `b.noise[b.sim.k]` in `step`.

## Scripting

```python
from pllsim import load_library, load_diagram, run, phase_noise

lib, _ = load_library("blocks")
d = load_diagram("examples/bbpd_dpll.json")
for beta in (16, 32, 64):
    next(b for b in d["blocks"] if b["id"] == "dlf")["params"]["beta"] = beta
    r = run(d, lib)
    f, L, jit, f0 = phase_noise(r.edges["div"], 10e3, 100e6)
    print(beta, f"{jit * 1e15:.1f} fs", r.signals["lms.g1"][-1])
```

`r.signals["block.port"]` holds one value per cycle for every digital or voltage output, and `r.times["block.port"]` the edge times of every time output over the last `pn_cycles` cycles. `r.spectrum(key, fmin, fmax)` returns `(f, dB/Hz, rms)` for any of them (phase noise and jitter for time wires). `r.normalized(key)` divides digital values by their full scale. `r.blocks[id]` is that block's `b`, with its final state.

## Model notes

- **Timing:** one step per reference cycle, as in `mainLoop.m`. The DLF sets the oscillator period for this cycle; the divider counts N of those periods from the last oscillator edge and outputs the divider edge, which the PD reads next cycle (`registered`).
- **Oscillator noise:** the divider adds the period jitter of each of the N periods. When edges are not stored they are added as one draw, √N·σ, which has the same statistics. In the last `pn_cycles` cycles every edge is generated, so the phase noise reaches past fref/2.
- **DSM:** MASH 1-1-1, order 0 to 3. `qacc` is the accumulated error of the N values already applied, so the DTC at cycle k cancels the divider edge that arrives at cycle k. This is the same alignment as `qerr_acc(k-1)` in `mainLoop.m`.
- **Loop filter:** the gm current flows for the first `duty` fraction of each cycle. Each cycle is integrated exactly (matrix exponential) in `steps` sub-steps, and the VCO gets the cycle-average control voltage.
- **Sampling PD:** samples a sine reference, `v = vcm + amp·sin(2π fref (t_div − t_ref))`, plus kT/C noise.

## Analog sampling PLLs (sub-sampling and reference sampling)

### Timestamp model: `lf_vco`

`blocks/lf_vco.py` holds the gm current pulse, the loop filter and the VCO phase in one block, and steps from one sampling instant to the next. Within an interval the RC network and the VCO phase are solved in closed form (modal solution, `pllsim/ctloop.py`), and every VCO edge is found by Newton iteration on the exact phase. The edge timestamps stay exact when the control voltage moves inside the cycle (a pulsed gm, ripple), which the older `loop_filter` + `vco` + `divider` blocks approximate with a constant period per cycle.

| | Sub-sampling (`examples/sspll.json`) | Reference sampling (`examples/rspll.json`) |
|---|---|---|
| Wiring | `ref.t → lf_vco.stop`, `lf_vco.phi → sspd.phi` | `stop` unconnected; `lf_vco.t → spd.div`, `ref.t → spd.ref` |
| Interval ends at | the reference edge | the N-th VCO edge (the divider edge, N from the `N` input) |
| Sampler output | `amp·sin(2π·phi)`, phi = VCO phase at the reference edge | `amp·sin(2π·fref·(t_div − t_ref))` |
| Gain | `amp` V per rad of VCO phase (no N) | `amp/N` V per rad of VCO phase |
| Lock point | falling crossing, phi = 0.5 (positive gm, kvco) | t_div = t_ref |

Both are closed with `sspd.v`/`spd.v → gm.v` and `gm.i → lf_vco.i`. `i` is a delayed input: the sample taken at one instant drives the current for the interval that follows.

- **Current:** gm·(v − vref) flows for `tp` seconds from the sampling instant; `tp = 0` holds it until the next sample.
- **Loop filter:** C2 in parallel with R + C1, plus an optional R3–C3 section in front of the VCO (`r3 = 0`: none). `c2 = 0` is allowed.
- **Noise:**
  - VCO: white FM with rms period jitter `jitter` per cycle, so L(f) = f0³·jitter²/f². It is a Wiener process in phase, and between sampling instants the edges follow a Brownian bridge.
  - Reference: white edge jitter (the `reference` block).
  - Sampler: kT/C on each sample (`cs` on `sspd`/`spd`).
- **Not modeled:** frequency acquisition (sub-sampling has no frequency detector, so set f0 = N·fref and the block starts at the lock point), gm and resistor noise, flicker noise, sampler tracking and charge sharing, differential samplers, and a pulse that fires some time after the sample (here the current always starts at the sampling instant; a later pulser adds that delay to the loop).

### Phase-domain linear model: `pllsim/linear.py`

The conventions are those of PLLDesigner: phases are in rad of VCO phase, L(f) = one-sided S_φ / 2, and jitter = √(2∫L df)/(2π·f_vco).

    G(f) = kpd · gm · (τ/T) · e^(−jπfτ) · sinc(fτ) · Z(f) · kvco / (j f)        (τ = T: zero-order hold)
    L(f) = Σₙ G(f + n·fref),   H = G / (1 + L)
    reference, sampler:  |H|² · S_in          VCO:  |1 − H|² · S_vco(f) + |H|² · Σ_{n≠0} S_vco(f − n·fref)

- **Pulse shape:** the gm pulse enters with its own shape, D·e^(−jπfτ)·sinc(fτ), where D = τ/T, starting at the sampling instant. A full-period hold scaled by D is a different loop: it places the charge T/2 after the sample on average instead of τ/2. At fc/fref = 0.1 with τ = T/10 it reads 45.9° of phase margin where a pulse that starts at the sample (and the timestamp model) gives 55.9°. If the real pulser fires later in the hold phase, model that delay instead.
- **Building it:** `from_diagram(diagram, lib)` builds the model from a PLLSim diagram (`lf_vco` + `sspd`/`spd` + `gm`, or the older `spd` + `loop_filter` + `vco`).
- **Methods:**
  - `contributions(f, "sd" | "ct")`: L(f) per source, sampled-data or continuous-time.
  - `sampled_contributions(f)`: the VCO phase sampled at kT.
  - `metrics()`: fc and phase margin.
  - `jitter(S, f)`: rms jitter of a density.
- **In the GUI:** **PHASE NOISE → Linear model** overlays the sampled-data total and each source, and the continuous-time total dotted, on the simulated L(f).

### Cross-check

```bash
python3 tests/test_ctloop.py     # propagator vs a hand-written ODE (DOP853, rtol 1e-13)
python3 tests/test_linear.py     # linear model vs published kT/C test vectors (Gao 2015, Sharma JSSC'19)
python3 tests/test_step.py       # noise off, reference phase step: timestamp model vs 1/(1+L(z))
python3 tests/crosscheck.py --plots docs/sampling_crosscheck    # noise, 8 cases x 3 sources (~10 min)
```

The cases are sub-sampling and reference sampling at fref = 150 MHz and N = 43, each with fc/fref ≈ 0.01 and 0.1, and with the current either held for the whole period or pulsed for T/10 (`tests/cases.py`).

| Check | Result |
|---|---|
| Propagator vs ODE (6 filters, pulsed and held) | edge times within 2e-23 s, phase within 2e-14 cycles |
| Linear model vs published kT/C vectors | SSPD −133.83 dBc/Hz, RS-PD −134.18 dBc/Hz (both differential) |
| Reference step, noise off (12 cases, including R3–C3 and no-C2 filters) | within 1.8e-6 of the step, which is float rounding of the absolute times |
| A: VCO phase at kT, 1M cycles, vs `sampled_contributions` (24 runs) | max \|z\| 3.4, mean error −0.04 to +0.06 dB |
| B: VCO-edge L(f) from 0.5 MHz to 3·fref vs the sampled-data model (24 runs) | max \|z\| 3.7, ≤ 1.3 dB per group at K = 42 Welch segments; jitter within ±2.3 % |
| B: the same against the continuous-time model | up to 4.5 dB off in the fc/fref = 0.1 loops (VCO folding, images at n·fref); jitter 261 fs vs 275 fs in `ss_wide_pulse` |

z is the group error divided by the estimator scatter, and every case runs with its own seed. The sub-sampling and reference-sampling cases are sized to the same G(f), so the matrix is four loop shapes in two architectures. The plots are in `docs/sampling_crosscheck/`.

Both examples also lock from a frequency offset (`rspll` from ±10 MHz, `sspll` from ±1 MHz) to 6.45 GHz, with the same jitter as when they start in lock.

The older blocks in `examples/spd_pll.json` (cycle-average `loop_filter` + `vco` + `divider`) match a continuous-time solution at the sampling instants to 0.003 % (independent review). The VCO phase between divider edges, however, is a straight line. Their reference and sampler noise at the VCO output therefore matches the exact model only up to about fref/15. It is 1.7 dB low at 36 MHz and 5.8 dB low at 57 MHz (fref = 150 MHz), and wrong above fref/2. `loop_filter` also rounds `duty` to a multiple of 1/`steps`, so a duty of 0.1 runs as 0.125.
