---
title: Akash-LISS4-CR · Live demo
emoji: ☁️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: true
license: other
license_name: mit-code-nrsc-noncommercial-weights
short_description: Remove clouds from ISRO LISS-IV imagery, live (ICVGIP 2026)
models:
  - khamirdesai/Akash-LISS4-CR-models
datasets:
  - khamirdesai/Akash-LISS4-CR
tags:
  - remote-sensing
  - cloud-removal
  - satellite-imagery
  - liss-iv
  - sentinel-1
---

# Akash-LISS4-CR · live demo

Runs the released cascade (FusionNet R44 + DehazeNet2) from
[khamirdesai/Akash-LISS4-CR-models](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) on CPU.

* **Benchmark tiles**: twelve tiles of the benchmark with exact same-date truth, scored live with the paper's metric
  code. Switch radar or terrain off to reproduce the released ablation.
* **Real scenes**: genuinely cloudy LISS-IV windows over North-East India, or your own GeoTIFF / Bhoonidhi zip. You
  get a cloud-free GeoTIFF on the input grid, a per-pixel trust map and a report.

Demo code: MIT. LISS-IV data © NRSC/ISRO and the LISS-IV-trained weights: non-commercial, under NRSC terms.
`liss4_min.py` is the project's delivered scene runtime, copied unchanged. Fonts: SIL OFL (see `fonts/`).
