# PLLSim functional validation against published DTC-based PLLs (slides)

The deck now reports the functional checks F8–F12 (loop bandwidth, hand-budget noise, spur positions, LMS
locking, technique on/off; see `validation/README.md`). `make_functional.py` writes `slides/fsummary.html`
and `slides/f8..f12.html` from `validation/results/f*_*.json`; cover, criteria, open and takeaways are
hand-written. The earlier spur-level slides (summary, v8..v12, jsummary, v9j..v12j, written by
`make_summary.py`) are kept in `slides/` but are not in `deck.json`'s order.

## Earlier rounds

Results of validation checks V8–V12: five ISSCC/VLSI DTC chips (three bang-bang, two sampling) rebuilt in
PLLSim from their papers, calibrated on their clean-state phase noise, then asked to predict what the
authors measured. Every number comes from `validation/results/*.json`, written by `validation/v8_*.py` …
`v12_*.py`; the figures are copies of `validation/figures/`.

- **PDF:** `paper_validation.pdf` (one 1920x1080 slide per page, no speaker notes). Regenerate with `python3 docs/export_pdf.py docs/paper_validation docs/slides` (headless Chrome).
- **View it:** open `index.html` in a browser (works offline; fonts load from Google Fonts when online).
  Speaker notes are under each slide.
- **Source:** `deck.json` (slide order), `deck.css` (the shared white/blue look, same as `docs/slides/`)
  and `slides/<id>.html`, one `<section>` per slide. After editing, rebuild the preview with
  `python3 docs/paper_validation/build_preview.py` (it also copies the figures from `validation/figures/`).
