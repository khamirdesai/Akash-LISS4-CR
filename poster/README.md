# ICVGIP 2026 poster

<p align="center"><a href="Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf"><img src="poster_preview.jpg" width="480" alt="Poster preview"></a></p>

[`Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf`](Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf): portrait, 48 in tall ×
36 in wide (121.9 × 91.4 cm), vector text and diagrams, fonts embedded. Print at 100% (no "fit to page") on a
48 × 36 in sheet. The four QR codes open the project page, the demo, the dataset and this repository.

Source: [`src/poster.html`](src/poster.html), printed to PDF with Chrome:

```bash
chrome --headless=new --no-pdf-header-footer --virtual-time-budget=9000 --print-to-pdf=poster.pdf poster/src/poster.html
```

The architecture figure is generated as vector SVG by [`src/gen_arch.py`](src/gen_arch.py) from the real outputs of
the released weights on benchmark tile 1306, the paper's figure tile (`src/img2/arch_*.jpg` from `src/arch_tile.py`, scores in `src/img2/arch.json`); the poster
inlines `src/img2/arch.svg`, `scoreline.svg`, `regime.svg` and `transfer.svg`. The hero is the Teesta window (z3) of the 20 Jun 2025 scene: delivered LISS-IV, same-day Sentinel-1 VV, and the map-mode output, from `demo/site/assets/gtk_jun/z3`.

Fonts: IBM Plex Serif/Mono, Instrument Sans, STIX Two (SIL OFL). Imagery: LISS-IV © NRSC/ISRO; Sentinel-1 and
GLO-30 © ESA/Copernicus.
