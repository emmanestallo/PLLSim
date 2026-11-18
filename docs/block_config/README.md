# Configuring PLLSim blocks (slides)

A 19-slide guide to the parameters of every block type in `blocks/`. It covers what each parameter means, its unit and default, how to choose its value, and the one or two equations that tie it to the loop. It also has the simulation settings, the order to set a loop up in, `rspll_frac` worked through value by value, how to check a configuration, and the common mistakes. Each block slide carries the block's icon, the same glyph the GUI draws (`gui/icons.py`).

- **Edit or present it:** the deck is published as a claude.ai artifact, private to its owner: https://claude.ai/artifact/2tyQcHHkFayeBv3xsfhVMf. Its Export menu downloads PowerPoint or PDF.
- **PDF:** `block_config.pdf`, one 1920x1080 slide per page, without speaker notes. Regenerate it with `python3 docs/export_pdf.py docs/block_config` (headless Chrome).
- **View it here:** open `index.html` in a browser. Speaker notes are under each slide.
- **Source:** `make_slides.py` writes `deck.json` and `slides/<id>.html` from one table of content per slide. `make_icons.py` turns the GUI glyphs into inline SVG, and `deck.css` is the shared white/blue look of `docs/slides/`. After editing:

```bash
python3 docs/block_config/check_rules.py     # every number and rule on the slides, against the code and examples
python3 docs/block_config/make_slides.py
python3 docs/block_config/build_preview.py
python3 docs/export_pdf.py docs/block_config
```

`check_rules.py` checks 38 claims: unit parsing, the reference's in-band level and per-edge jitter, the sine and slope PD gains, the hand crossover and phase margin against the linear model, the VCO jitter–L(f) relation, the DTC gain and LSB, the fractional spur, the DTC code span in each mode, the LMS settling and coefficients, the example's jitter, the GUI defaults, and the slope PD's t_res, noise and sharing kT/C.

Changes made in the artifact's editor are not copied back here. Re-read the slides from the artifact before regenerating them from `make_slides.py`.
