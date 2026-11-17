# Writing your own PLLSim blocks (slides)

A 15-slide guide to writing new block types: anatomy, the per-cycle timing, wire kinds, `b` and `b.sim`, the optional lines (`defaults`, `fullscale`, `delayed`, `registered`, `noise`), latency, noise sources, three worked examples (a linear sampling PD, Wu et al.'s ramp SPD with a two-stage sampler, and wiring a block into a PLL), how to test a block, the traps the engine does not catch, and what the engine has been validated against.

- **PDF:** `slides.pdf` (one 1920x1080 slide per page, no speaker notes). Regenerate with `python3 docs/export_pdf.py docs/paper_validation docs/slides` (headless Chrome).
- **View it here:** open `index.html` in a browser (it works offline; the fonts load from Google Fonts when online). Speaker notes are under each slide.
- **Edit or present it:** the deck is published as a claude.ai artifact, private to its owner: https://claude.ai/artifact/SURBSDbuGgN51upUYJr9QJ. Its Export menu downloads PowerPoint or PDF.
- **Source:** `deck.json` (title, slide order, sections, fonts), `deck.css` (the shared look: white background, blue accents) and `slides/<id>.html`, one `<section>` per slide, in the artifact's slide format. After editing a slide, rebuild the preview with `python3 docs/slides/build_preview.py`.

Every code snippet on the slides was run through `load_block_file` and `run` before it went on a slide. Some slides describe the GUI as of commit 54b3da8 (the METRICS tab, the separate phase-noise window and the noise components computed on every run).
