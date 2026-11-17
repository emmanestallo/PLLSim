"""Write slides/fsummary.html and slides/f8..f12.html from validation/results/f*_*.json (the functional checks).

    python3 docs/paper_validation/make_functional.py
"""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "validation" / "results"

CHIPS = [
    ("f8", "f8_rossoni2024", "V8", "Rossoni, ISSCC / JSSC 2024", "8.75 GHz DTC bang-bang PLL, reverse-concavity DTC with ACZ",
     "ACZ", {"B1": "Loop vs hand model", "B2": "PD jitter vs hand", "N1": "Noise vs hand budget", "N2": "Noise vs chip",
             "S1": "Spur positions", "T1": "ACZ off → on", "L1": "LMS lock"}),
    ("f9", "f9_castoro2025", "V9", "Castoro, ISSCC 2023 / JSSC 2025", "10 GHz multi-DTC bang-bang PLL (authors’ Fig. 4 model)",
     "averaging, cancellation", {"B1": "Loop vs hand model", "B2": "PD jitter vs hand", "N1": "Noise vs hand budget",
                                 "T1": "Noise averaging, 3 paths", "S1": "Spur positions, 1 path", "T2": "Cancellation at 120°",
                                 "L1": "LMS lock (4 gains)"}),
    ("f10", "f10_moleri2026", "V10", "Moleri, VLSI 2024 / JSSC 2026", "9.275 GHz DTC bang-bang PLL with DTC chopping",
     "chopping", {"B1": "Loop vs hand model", "B2": "PD jitter vs hand", "N1": "Noise vs hand budget (ON)",
                  "N2": "Noise vs chip (ON)", "S1": "Spur positions (OFF)", "T1": "Chopping on", "L1": "LMS lock (ON, OFF)"}),
    ("f11", "f11_wu2021", "V11", "Wu, ISSCC / JSSC 2021", "6.2 GHz analog sampling PLL, DTC range reduction",
     "range reduction", {"B1": "Loop vs hand model", "B2": "Loop vs paper (1.2 MHz)", "N1": "Noise vs hand budget",
                         "N2": "Noise vs chip", "S1": "Spur positions", "L1": "LMS lock", "T1": "Range reduction off → on"}),
    ("f12", "f12_mercandelli2022", "V12", "Mercandelli, ISSCC 2020 / JSSC 2022", "12.5 GHz type-I sampling PLL with a DTC",
     "DPEC", {"B1": "Loop vs hand model", "B2": "Loop vs paper (5.77 MHz)", "N1": "Noise vs hand budget",
                             "N2": "Noise vs chip", "S1": "Spur positions", "L1": "Sign-LMS lock"}),
]

HEAD = {
    "f8": "Loop, noise, LMS as hand model; ACZ drops the spur",
    "f9": "Loop and noise as hand; 120° kills h1, h2, keeps h3",
    "f10": "Loop, noise, LMS as hand; chopping kills the spur",
    "f11": "Loop matches its hand model; RR fixes saturation",
    "f12": "Published loop: crossover within 6 % of the paper",
}
NOTE = {
    "f8": "No bandwidth or loop gains are published: the loop is designed for the hand minimum-jitter bandwidth "
          "(2.76 MHz), so only PLLSim against the hand model is checked. The ACZ loop itself is not modelled; its two "
          "converged states are the measured INL tables. Hand sources: DTC floor 101 fs, DCO from the 10 MHz marker.",
    "f9": "Loop and noise use the authors’ Fig. 4 model exactly (250 fs reference, DCO −118 dBc/Hz at 1 MHz); bandwidth "
          "1.27 MHz assumed (eq. 8). The averaging check assumes 250 fs per DTC (unpublished). In one path the 180 kHz "
          "line is only ~5 dB over the floor, under the detector’s 10 dB threshold, hence S1. Aux-DTC offset loop: ideal.",
    "f10": "Hand sources from Sec. V-A: DTC floor −163 dBc/Hz (85 fs), flicker −140 dBc/Hz at 1 kHz, measured static "
           "INL; DCO from the 10 MHz marker. Loop designed for the paper’s ~1 MHz; the measured H is noisy in band (the 85 fs "
           "source is ~30 % coherent), so its −3 dB is approximate. The chip’s extra 1/f (unpublished) is "
           "why its 1 kHz drop is 3.8 dB, not ~19 dB. Offset calibration (OOC): ideal.",
    "f11": "Hand sources: XO 257 fs, DTC 102 fs, DTC quantization 90 fs, sampler kT/C 50 fs, VCO from Fig. 15. Loop: "
           "−3 dB set to the paper’s 1.2 MHz (so B2 is by construction), zero and C2 pole assumed. T1’s 6.2 GHz part "
           "fails: without RR the jitter rises 33 %; with an ideal DTC it does not (58 fs), so it is the INL over the "
           "doubled code range, which the chip does not show. Open: an INL-induced hump near 10 kHz.",
    "f12": "Loop fully published (K_PD, K_F, C1, C2); RC pole assumed 50 MHz: the one independent bandwidth check. "
           "Hand in-band source is only the sampler kT/C (19 fs, paper: < 20 fs); the "
           "SAW reference and DTC noise are unpublished, so 1–10 MHz is VCO-limited and the in-band gap is large.",
}


def pill(v):
    return f'<span class="pill {v.lower()}">{v}</span>' if v in ("PASS", "FAIL", "OPEN") else '<span class="pill open">INFO</span>'


def short(detail):
    return html.escape(detail.replace("+-", "±"))


def chip_slide(sid, stem, tag, who, what, tech, labels):
    d = json.loads((RES / f"{stem}.json").read_text())
    rows = []
    for name, v, det in d["rows"]:
        code = name.split()[0]
        rows.append(f"<tr><td>{html.escape(labels.get(code, code))}</td><td class='small'>{short(det)}</td><td>{pill(v)}</td></tr>")
    np_ = sum(1 for _, v, _ in d["rows"] if v == "PASS")
    nf = sum(1 for _, v, _ in d["rows"] if v == "FAIL")
    out = f"""<section id="{sid}" style="gap:12px; padding-top:72px;">
<p class="eyebrow">{tag} · {html.escape(who.upper())} · {html.escape(what.upper())}</p>
<h2>{html.escape(HEAD[sid])}</h2>
<img class="fig" src="figures/{stem}.png" style="width:1660px; height:341px;" alt="{tag}: loop transfer measured in PLLSim against the hand model, phase noise from hand-calculable sources, and LMS or technique panel">
<table style="font-size:16px; width:1660px;">
<tr><th style="width:17%;">Check</th><th>PLLSim result (tolerance in the script, fixed before the run)</th><th style="width:7%;"></th></tr>
{chr(10).join(rows)}
</table>
<aside>{html.escape(NOTE[sid])} {np_} pass, {nf} fail. Script: validation/{stem}.py; results: validation/results/{stem}.json.</aside>
</section>
"""
    (HERE / "slides" / f"{sid}.html").write_text(out)
    return d


def cell(rows, codes):
    vs = [v for name, v, _ in rows if name.split()[0] in codes]
    if not vs:
        return '<span class="small">not modelled</span>'
    if all(v == "INFO" for v in vs):
        return ""
    return " ".join(pill(v) for v in vs if v != "INFO")


def summary(data):
    tr = []
    tot = {"PASS": 0, "FAIL": 0}
    for (sid, stem, tag, who, what, tech, _), d in zip(CHIPS, data):
        r = d["rows"]
        for _, v, _ in r:
            if v in tot:
                tot[v] += 1
        bw = d["bw"]
        paper = bw.get("paper") or {"f11": 1.2e6}.get(sid)
        bwtxt = (f"{bw['pllsim_3db'] / 1e6:.2f} / {bw['hand_3db'] / 1e6:.2f}"
                 + (f" / {paper / 1e6:.2f}" if paper else " / —") + " MHz")
        if sid == "f12":
            bwtxt = f"crossover {bw['pllsim_cross'] / 1e6:.2f} / {bw['hand_cross'] / 1e6:.2f} / {paper / 1e6:.2f} MHz"
        nz = d["noise"]
        jtxt = f"{nz['j'] * 1e15:.1f} / {nz['j_hand'] * 1e15:.1f} fs"
        chipj = {"f8": "50.5 fs (random)", "f9": "— (authors’ model)", "f10": "79.3 fs", "f11": "83.4 fs", "f12": "58.2 fs"}[sid]
        tr.append(f"<tr><td>{tag}</td><td class='small'>{html.escape(what)}</td>"
                  f"<td>{cell(r, ('B1', 'B2'))}<br><span class='small'>{bwtxt}</span></td>"
                  f"<td>{cell(r, ('N1',))}<br><span class='small'>{jtxt}</span></td>"
                  f"<td class='small'>{chipj}</td>"
                  f"<td>{cell(r, ('S1',))}</td><td>{cell(r, ('L1',))}</td>"
                  f"<td>{cell(r, ('T1', 'T2'))}<br><span class='small'>{html.escape(tech)}</span></td></tr>")
    out = f"""<section id="fsummary" style="gap:20px; padding-top:80px;">
<p class="eyebrow">FUNCTIONAL CHECKS · HAND-CALCULABLE NOISE ONLY · NO FITTING</p>
<h2>{tot['PASS']} of {tot['PASS'] + tot['FAIL']} checks pass; loops match hand models</h2>
<table style="font-size:19px;">
<tr><th style="width:5%;"></th><th style="width:19%;">Chip</th><th style="width:19%;">Loop BW<br><span class="small">PLLSim / hand / paper</span></th><th style="width:14%;">Noise vs hand<br><span class="small">jitter PLLSim / hand</span></th><th style="width:10%;">Chip jitter</th><th style="width:8%;">Spur positions</th><th style="width:7%;">LMS lock</th><th>Technique</th></tr>
{chr(10).join(tr)}
</table>
<p class="lead" style="width:1660px; font-size:24px;">Loop: PLLSim’s measured transfer matches the hand model within 8 % at −3 dB on all five. Only V12 publishes its loop gains: its crossover lands within 6 % of the paper (V10, V11 were designed to their stated bandwidth). Noise: within 1 dB and 5 % of the hand budget. The chips are 9–43 % noisier; their reference, buffer and 1/f sources are not published.</p>
<aside>Generated by make_functional.py from validation/results/f8..f12_*.json. Loop: H(f) measured in PLLSim as the cross-spectrum of a reference-path noise source and the output, against a hand loop model written from the block values (bang-bang loops with the linearised BBPD gain sqrt(2/pi)/sigma_PD). Bandwidth not published for V8 and V9 (hand design used). Noise: only sources published in the papers or given by a formula; the oscillator from the paper's open-loop curve (V11) or a far-out marker (others). The chip-jitter column is the measured value for comparison; the hand sources explain 49-85 % of its power (V8 49, V10 85, V11 51, V12 61 %), but only V11's is independent: for V8, V10 and V12 the oscillator is read off the chip's own far-out marker (V12's 45.5 fs is mostly that VCO; V8 still reads 2.7 dB over its 10 MHz marker). Spur levels are not checked.</aside>
</section>
"""
    (HERE / "slides" / "fsummary.html").write_text(out)
    print(tot)


def main():
    data = [chip_slide(*c) for c in CHIPS]
    summary(data)


if __name__ == "__main__":
    main()
