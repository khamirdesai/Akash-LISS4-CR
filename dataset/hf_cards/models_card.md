---
license: other
license_name: nrsc-non-commercial-and-mit
license_link: LICENSE.md
library_name: pytorch
pipeline_tag: image-to-image
datasets:
- khamirdesai/Akash-LISS4-CR
tags:
- remote-sensing
- earth-observation
- cloud-removal
- liss-iv
- resourcesat
- sentinel-1
- sar
- multimodal
- safetensors
model-index:
- name: Akash-LISS4-CR release (FusionNet R44, stage 1)
  results:
  - task:
      type: image-to-image
      name: Cloud removal
    dataset:
      type: khamirdesai/Akash-LISS4-CR
      name: Akash-LISS4-CR benchmark (3,008 exact-ground-truth tiles)
      config: benchmark
      split: test
    metrics:
    - type: psnr
      value: 34.95
      name: PSNR (dB)
    - type: psnr
      value: 32.32
      name: cPSNR, inside cloud (dB)
    - type: ssim
      value: 0.918
      name: SSIM
    - type: sam
      value: 4.04
      name: SAM (degrees)
---

# Akash-LISS4-CR models

**Every checkpoint behind the numbers of _Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud
Removal in High-Resolution LISS-IV Imagery_ (ICVGIP 2026)**: 95 checkpoints in safetensors, the 17 behind the paper's tables among them, a one-call loader, and the
exact inference path the benchmark scored.

[Dataset DOI 10.57967/hf/11073](https://doi.org/10.57967/hf/11073) ·
[Project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) ·
[Data portal](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data) ·
[Dataset](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) ·
[Code (GitHub)](https://github.com/khamirdesai/Akash-LISS4-CR/tree/main)

![A delivered LISS-IV scene under 97% monsoon cloud dissolving into the map-mode product](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/resolve/main/assets/hero.gif)

*Teesta river south-east of Siliguri, 20 Jun 2025, 97% cloud. Map mode: the ground comes from the cloud-free
4 Dec 2023 archive pass, fused with Sentinel-1 radar. False colour, R = NIR.*

![The reference cascade](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/resolve/main/assets/fig_model.jpg)

## ★ Flagship model: the release cascade

**FusionNet R44 (stage 1) + DehazeNet2 (stage 2)** · radar- and terrain-guided · 117.4M parameters ·
[`release/`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/tree/main/release)

**34.95 dB PSNR on all 3,008 exact-ground-truth benchmark tiles, +1.87 dB [+1.46, +2.29] over the mean-colour floor.**
It is the only method above the floor. Every other model, including our own backbone fine-tuned alone, stays below it.

| Thin cloud | Ordinary cloud | Opaque cloud | Unseen places | cPSNR (in cloud) | SSIM | SAM | Detail kept |
|---|---|---|---|---|---|---|---|
| **38.14** | **35.80** | 30.89 | **34.44** | 32.32 | 0.918 | 4.04° | 0.85 |

The release falls below the floor only under fully opaque cloud (30.89 vs 33.02 dB), where the trust map marks every
filled pixel as an estimate. Re-run from this repository on all 3,008 tiles it scores 34.9462 dB, every tile within
0.0005 dB of the paper ([Verified](#verified)). Run it in three lines with the [quick start](#quick-start).

| Cloudy input | Release output | Exact target |
|---|---|---|
| ![](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR/resolve/main/tiles/1621_cloudy.jpg) | ![](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR/resolve/main/tiles/1621_ours.jpg) | ![](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR/resolve/main/tiles/1621_target.jpg) |

*Benchmark tile 1621, ordinary cloud: 43.04 dB, +12.71 over the floor; one of twelve tiles picked to show the method at
its best. The median tile scores 38.2 dB under thin cloud, 35.8 dB under ordinary cloud and 30.6 dB under opaque cloud.*

## Top models at a glance

| Rank | Model | Weights | Score |
|---|---|---|---|
| ★ 1 | **Release cascade (flagship)**: FusionNet R44 (stage 1) + DehazeNet2 (stage 2) | [`release/stage1_fusionnet_R44`](release/stage1_fusionnet_R44.safetensors), [`release/stage2_dehazenet2`](release/stage2_dehazenet2.safetensors) | **34.95 dB** on the LISS-IV benchmark, the only method above the 33.07 dB mean-colour floor |
| 2 | Warm-start of the LISS-IV curriculum (R35) | [`liss4/warmstart_R35`](liss4/warmstart_R35.safetensors) | 32.82 dB |
| 3 | FusionNet after the equal-budget LISS-IV fine-tune | [`liss4_equal_budget/fusionnet`](liss4_equal_budget/fusionnet.safetensors) | 31.20 dB, best of the five equal-budget models |
| proxy | CloudBridge on SEN12MS-CR | [`sen12mscr/cloudbridge`](sen12mscr/cloudbridge.safetensors) | 32.91 dB on SEN12MS-CR (Table 3), the best there |
| proxy | FusionNet on SEN12MS-CR | [`sen12mscr/fusionnet`](sen12mscr/fusionnet.safetensors) | 32.55 dB, the best deterministic model there |

Beyond these, the repository holds the weights of **every** checkpoint the project trained, on SEN12MS-CR and on LISS-IV, with every training log and validation curve. See [Every checkpoint](#every-checkpoint-168-distinct-251-files) and [Training logs and curves](#training-logs-and-curves).

## Model Details

### Model Description

- **Developed by:** Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar and Mayuri Mehta
  (SCET Surat, Dhirubhai Ambani University, NESAC Umiam)
- **Model type:** image-to-image reconstruction (cloud removal) with radar and terrain guidance; PyTorch, safetensors
- **Input:** LISS-IV green, red, NIR (5.8 m), Sentinel-1 VV/VH, elevation and hillshade, and a cloud mask, as 256 × 256 px tiles
- **Output:** the reconstructed G/R/NIR tile; clear pixels are returned unchanged by the identity gate
- **Trained on:** [Akash-LISS4-CR](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) (DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073)), warm-started from
  our SEN12MS-CR backbone
- **License:** LISS-IV-trained weights non-commercial under the NRSC terms; SEN12MS-CR weights and code MIT ([License](#license))

### Model Sources

- **Paper:** *Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution
  LISS-IV Imagery*, ICVGIP 2026 (ACM), accepted, to appear
- **Code:** <https://github.com/khamirdesai/Akash-LISS4-CR>
- **Project page:** <https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR>

## Uses

### Direct Use

Cloud removal on LISS-IV tiles with co-registered radar and terrain, and a baseline to beat on the
[benchmark](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR): load a checkpoint with `akash_cr.load` and score it with the dataset's `tools/score.py`.

### Downstream Use

Fine-tuning or transfer to other LISS-IV tasks, and warm starts for other optical–radar fusion models. The 141 LISS-IV
and 27 SEN12MS-CR checkpoints, with their logs, also support studies of training dynamics and ablations.

### Out-of-Scope Use

- Commercial use of the LISS-IV-trained weights (NRSC terms).
- Treating reconstructed pixels as observations. Inside opaque cloud the output is an estimate; the trust map marks it.
- Other sensors or regions without validation: the models are trained and tested over North-East India.

## Quick start

```bash
pip install torch timm safetensors huggingface_hub numpy opencv-python datasets
```

```python
import io, sys, numpy as np, torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
sys.path.insert(0, snapshot_download("khamirdesai/Akash-LISS4-CR-models", allow_patterns="akash_cr/*"))
from akash_cr import load, reconstruct, cascade

row = next(iter(load_dataset("khamirdesai/Akash-LISS4-CR", "benchmark", split="test", streaming=True)))
t = lambda k: torch.from_numpy(np.load(io.BytesIO(row[k])).astype("float32"))[None]
cloudy, radar, terrain, mask, target = t("cloudy"), t("radar"), t("terrain"), t("cloud_opacity")[:, None], t("target")

net = load("release/stage1_fusionnet_R44")                     # downloads 456 MB once, loads strictly
pred = reconstruct(net, cloudy, radar, terrain, mask)          # [1,3,256,256] in [0,1]
print(10 * torch.log10(1 / ((pred - target) ** 2).mean()))     # 36.313 dB: tile 0's score in the paper

s1, dehazed, levelled = cascade(net, load("release/stage2_dehazenet2"), cloudy, radar, terrain, mask)
```

`load(name)` builds the architecture from `akash_cr/` (the project's own code, copied unchanged) and loads the weights
with `strict=True`. `reconstruct()` is the benchmark's forward pass (`code/benchmark.py` on GitHub): identical inputs for
every model and the same composite, so clear pixels keep the input. The raw weights are plain safetensors:
`safetensors.torch.load_file(hf_hub_download("khamirdesai/Akash-LISS4-CR-models", "release/stage1_fusionnet_R44.safetensors"))`.

**Inputs.** LISS-IV G/R/NIR as DN / 1023 in [0, 1]; Sentinel-1 VV, VH γ⁰ (dB in [−25, 0] scaled to [0, 1]); terrain =
elevation (rescaled) and hillshade; cloud mask = opacity or probability in [0, 1]. All on the 5 m grid, 256 × 256 px
tiles. The dataset's benchmark rows are already in this form.

## Checkpoints

**Release and LISS-IV curriculum** (trained on Akash-LISS4-CR)

| File (`.safetensors`) | What it is | Paper | Benchmark PSNR | Parameters | Size |
|---|---|---|---|---|---|
| `release/stage1_fusionnet_R44` | **Release, stage 1**: FusionNet with radar + terrain guidance, FFC blocks, cloud head | Table 2, *Release* | **34.95** | 113,966,603 | 456 MB |
| `release/stage2_dehazenet2` | **Release, stage 2**: cloud-guided, Ångström-constrained dehazer | Sec. 4, 3.41M | (cascade) | 3,406,997 | 14 MB |
| `liss4/warmstart_R35` | Warm-start checkpoint of the curriculum | Table 2, *Warm-start* | 32.82 | 113,772,395 | 455 MB |
| `liss4/dev_R46_texture` | Texture-tuned development checkpoint (map mode) | Figures 1 and 8 | — | 113,966,603 | 456 MB |
| `liss4/dev_d_ref_psnr_optimal` | PSNR-optimal development checkpoint, no adversarial term | Secs. 6.5, 6.6 | — | 113,966,603 | 456 MB |
| `liss4/dehazenet_v1_fixed_alpha` | Superseded fixed-α DehazeNet v1 | Sec. 6.6 haze numbers | — | 1,739,110 | 7 MB |

**Baselines after the equal-budget LISS-IV fine-tune** (one pre-drawn sample stream, 1,000 iterations, each model's own
loss; our re-implementations, not the authors' code or weights)

| File | Method | Paper | Benchmark PSNR | Parameters | Size |
|---|---|---|---|---|---|
| `liss4_equal_budget/fusionnet` | FusionNet (ours) | Table 2, middle | 31.20 | 69,398,452 | 278 MB |
| `liss4_equal_budget/glfcr` | GLF-CR | Table 2, middle | 30.71 | 7,430,931 | 30 MB |
| `liss4_equal_budget/uncrtaints` | UnCRtainTS | Table 2, middle | 30.71 | 7,431,078 | 30 MB |
| `liss4_equal_budget/dsen2cr` | DSen2-CR | Table 2, middle | 30.38 | 3,698,947 | 15 MB |
| `liss4_equal_budget/diffcr` | DiffCR | Table 2, middle | 29.74 | 8,799,843 | 35 MB |

**SEN12MS-CR models** (G/R/NIR + Sentinel-1, one protocol, all trained by us)

| File | Method | SEN12MS-CR PSNR (Table 3, n = 825) | LISS-IV zero-shot PSNR | Parameters | Size |
|---|---|---|---|---|---|
| `sen12mscr/cloudbridge` | CloudBridge (ours): diffusion bridge from the FusionNet estimate; a variant, not in the released cascade | **32.91** | — | 8,799,843 | 35 MB |
| `sen12mscr/fusionnet` | FusionNet (ours) | 32.55 | 25.37 | 69,398,452 | 278 MB |
| `sen12mscr/uncrtaints` | UnCRtainTS | 31.81 | 26.22 | 7,431,078 | 30 MB |
| `sen12mscr/glfcr` | GLF-CR | 31.48 | 28.41 | 7,430,931 | 30 MB |
| `sen12mscr/diffcr` | DiffCR | 29.60 | 27.51 | 8,799,843 | 35 MB |
| `sen12mscr/dsen2cr` | DSen2-CR | 29.36 | 26.11 | 3,698,947 | 15 MB |

Benchmark PSNR is over all 3,008 tiles of the [Akash-LISS4-CR benchmark](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR)
at peak 1; read it against the mean-colour floor of 33.07 dB (a method at or below it predicts colour, not structure).
Per-tile scores of every row are in the dataset's `metadata/benchmark_scores/`. The SEN12MS-CR checkpoints are fed the
tile's own cheap cloud probability as their cloud channel, as they were trained (`reconstruct()` does this). CloudBridge is not part of the
released cascade: it is stochastic and so cannot hold the bit-exact gate. Its checkpoint is here so that Table 3 can
be reproduced (`bridge()` runs it on top of `sen12mscr/fusionnet`).

<!-- CATALOGUE:BEGIN -->
## Every checkpoint: 168 distinct, 251 files

The project archive holds 251 checkpoint files, which are 168 distinct checkpoints
(119 GB): 141 trained on LISS-IV and 27 on SEN12MS-CR.
- **Weights here.** 90 of them are model weights. Each is in this repository as safetensors, under `checkpoints/` or the
  folders above, checked tensor for tensor against its source. With the five equal-budget fine-tunes in
  `liss4_equal_budget/`, trained for the paper and not in the archive, the repository holds 95 safetensors files.
- **Training states.** The other 78 are training states (model, EMA copy and optimiser, for resuming a run). They stay in the
  [full archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive).

Every row links to its file. Each checkpoint was classified from its own tensors, without loading the weights.
[`catalogue/checkpoints.csv`](catalogue/checkpoints.csv) and [`.json`](catalogue/checkpoints.json) give, for each one:
- every path that holds it;
- its SHA-256;
- its architecture and parameter count;
- the epoch and best score stored in it;
- its run's best validation score;
- the authors' note from the archive's model manifest.

| Family | Architecture | Checkpoints |
|---|---|---|
| LISS-IV | DehazeNet2, cloud-guided | 2 |
| LISS-IV | FusionNet stage 1, gen 1, 4 auxiliary channels | 55 |
| LISS-IV | FusionNet stage 1, gen 2, 6 auxiliary channels | 5 |
| LISS-IV | FusionNet stage 1, gen 2, 6 auxiliary channels, FFC blocks | 2 |
| LISS-IV | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 18 |
| LISS-IV | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 41 |
| LISS-IV | cloud detector | 1 |
| LISS-IV | dehazer v1 (base 32) | 1 |
| LISS-IV | dehazer v1 (base 48) | 4 |
| LISS-IV | diffusion bridge (14 input channels) | 4 |
| LISS-IV | diffusion bridge (18 input channels) | 8 |
| SEN12MS-CR | CloudBridge diffusion bridge | 5 |
| SEN12MS-CR | DSen2-CR (our re-implementation) | 2 |
| SEN12MS-CR | DSen2-CR research variant | 1 |
| SEN12MS-CR | DiffCR (our re-implementation) | 2 |
| SEN12MS-CR | FusionNet (optical + Sentinel-1) | 12 |
| SEN12MS-CR | GLF-CR (our re-implementation) | 2 |
| SEN12MS-CR | UnCRtainTS (our re-implementation) | 2 |
| SEN12MS-CR | early fusion network (train_ddp_v4) | 1 |

<details><summary><b>LISS-IV: 141 checkpoints</b></summary>

| Checkpoint | Architecture | Parameters | Stored epoch / best | Run best score | Weights here | Note |
|---|---|---|---|---|---|---|
| [`R35_SOTA/stage_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 29.606 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/liss4/warmstart_R35.safetensors) | Warm-start checkpoint (Table 2, Warm-start) |
| [`R36_FUSION/d_ref/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/d_ref/best.pt) (+2 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 25.673 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/liss4/dev_d_ref_psnr_optimal.safetensors) | PSNR-optimal development checkpoint, no adversarial term (Sections 6.5, 6.6) |
| [`R38_HAZE/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R38_HAZE/best.pt) (+1 copies) | dehazer v1 (base 48) | 1,739,110 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/liss4/dehazenet_v1_fixed_alpha.safetensors) | Superseded fixed-alpha DehazeNet v1 (the haze numbers of Section 6.6) |
| [`R41_HAZECG/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_HAZECG/best.pt) (+6 copies) | DehazeNet2, cloud-guided | 3,406,997 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/release/stage2_dehazenet2.safetensors) | Release Stage 2: DehazeNet2, cloud-guided, 3.41M parameters |
| [`R44_SARSCALE/coarse/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/coarse/best.pt) (+4 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.049 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/release/stage1_fusionnet_R44.safetensors) | Release Stage 1: FusionNet R44 (Table 2, Release) |
| [`R46_CHROMA/c10/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c10/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 29.135 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/liss4/dev_R46_texture.safetensors) | Texture-tuned development checkpoint of Figures 1 and 8 (map mode) |
| [`FINAL/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/FINAL/best.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels | 69,473,969 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/FINAL/best.safetensors) |  |
| [`FINAL/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/FINAL/last_full.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels | 69,473,969 | 5 / 38.229 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/FINAL/last_full.pt) |  |
| [`R34_BRIDGE/bridge/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/bridge/best.pt) | diffusion bridge (18 input channels) | 8,805,027 |  | 33.557 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R34_BRIDGE/bridge/best.safetensors) |  |
| [`R34_BRIDGE/bridge/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/bridge/last.pt) | diffusion bridge (18 input channels) | 8,805,027 | 11 / 33.557 | 33.557 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/bridge/last.pt) |  |
| [`R34_BRIDGE/stage_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/stage_a/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 33.465 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R34_BRIDGE/stage_a/best.safetensors) |  |
| [`R34_BRIDGE/stage_a/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/stage_a/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 5 / 33.465 | 33.465 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R34_BRIDGE/stage_a/last.pt) |  |
| [`R35_SOTA/abl_full/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_full/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 28.540 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/abl_full/best.safetensors) |  |
| [`R35_SOTA/abl_full/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_full/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 3 / 28.540 | 28.540 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_full/last.pt) |  |
| [`R35_SOTA/abl_grad15/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_grad15/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 28.326 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/abl_grad15/best.safetensors) |  |
| [`R35_SOTA/abl_grad15/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_grad15/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 3 / 28.326 | 28.326 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_grad15/last.pt) |  |
| [`R35_SOTA/abl_nodem/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nodem/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 28.501 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/abl_nodem/best.safetensors) |  |
| [`R35_SOTA/abl_nodem/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nodem/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 3 / 28.501 | 28.501 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nodem/last.pt) |  |
| [`R35_SOTA/abl_none/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_none/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 28.565 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/abl_none/best.safetensors) |  |
| [`R35_SOTA/abl_none/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_none/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 3 / 28.565 | 28.565 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_none/last.pt) |  |
| [`R35_SOTA/abl_nosar/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nosar/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 28.580 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/abl_nosar/best.safetensors) |  |
| [`R35_SOTA/abl_nosar/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nosar/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 3 / 28.580 | 28.580 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/abl_nosar/last.pt) |  |
| [`R35_SOTA/bridge/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge/best.pt) | diffusion bridge (18 input channels) | 8,805,027 |  | 30.077 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/bridge/best.safetensors) |  |
| [`R35_SOTA/bridge/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge/last.pt) | diffusion bridge (18 input channels) | 8,805,027 | 9 / 30.077 | 30.077 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge/last.pt) |  |
| [`R35_SOTA/bridge_v2/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge_v2/best.pt) | diffusion bridge (18 input channels) | 8,805,027 |  | 29.731 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/bridge_v2/best.safetensors) |  |
| [`R35_SOTA/bridge_v2/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge_v2/last.pt) | diffusion bridge (18 input channels) | 8,805,027 | 7 / 29.731 | 29.731 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/bridge_v2/last.pt) |  |
| [`R35_SOTA/stage_a/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 7 / 29.606 | 29.606 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a/last.pt) |  |
| [`R35_SOTA/stage_a_attempt1_ffc_ringing/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a_attempt1_ffc_ringing/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 29.874 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R35_SOTA/stage_a_attempt1_ffc_ringing/best.safetensors) |  |
| [`R35_SOTA/stage_a_attempt1_ffc_ringing/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a_attempt1_ffc_ringing/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 2 / 29.874 | 29.874 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R35_SOTA/stage_a_attempt1_ffc_ringing/last.pt) |  |
| [`R36_FUSION/a_cur/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/a_cur/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 |  | 27.358 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/a_cur/best.safetensors) |  |
| [`R36_FUSION/a_cur/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/a_cur/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks | 113,772,401 | 5 / 27.358 | 27.358 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/a_cur/last.pt) |  |
| [`R36_FUSION/b_fus/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/b_fus/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 27.321 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/b_fus/best.safetensors) | opaque curriculum + SAR decoder skips Use: reproducing the ablation chain |
| [`R36_FUSION/b_fus/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/b_fus/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 5 / 27.300 | 27.321 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/b_fus/last.pt) |  |
| [`R36_FUSION/bridge_v3/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/bridge_v3/best.pt) (+1 copies) | diffusion bridge (18 input channels) | 8,805,027 |  | 26.972 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/bridge_v3/best.safetensors) | diffusion bridge on d_ref Use: optional texture refiner; Stage A alone scored better |
| [`R36_FUSION/bridge_v3/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/bridge_v3/last.pt) | diffusion bridge (18 input channels) | 8,805,027 | 7 / 26.972 | 26.972 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/bridge_v3/last.pt) |  |
| [`R36_FUSION/c_hard/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/c_hard/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 25.633 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/c_hard/best.safetensors) | before the map-mode fine-tune Use: reproducing the ablation chain |
| [`R36_FUSION/c_hard/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/c_hard/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 2 / 25.630 | 25.633 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/c_hard/last.pt) |  |
| [`R36_FUSION/d_ref/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/d_ref/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 1 / 25.659 | 25.673 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/d_ref/last.pt) |  |
| [`R36_FUSION/no_sar/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/no_sar/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 25.517 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/no_sar/best.safetensors) | trained no-SAR control, same protocol Use: the SAR-value claim rests on this |
| [`R36_FUSION/no_sar/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/no_sar/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 5 / 25.517 | 25.517 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/no_sar/last.pt) |  |
| [`R36_FUSION/rim_ft/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/rim_ft/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 27.522 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R36_FUSION/rim_ft/best.safetensors) |  |
| [`R36_FUSION/rim_ft/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/rim_ft/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 1 / 27.485 | 27.522 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R36_FUSION/rim_ft/last.pt) |  |
| [`R37_TEX/adv_hi/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_hi/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.699 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R37_TEX/adv_hi/best.safetensors) | two defaults ago. Adversarial (w_adv 0.05) on the full R36 lineage Use: -1.37 dB visPSNR vs R41 thin |
| [`R37_TEX/adv_hi/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_hi/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.487 | 28.699 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_hi/last.pt) |  |
| [`R37_TEX/adv_lo/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_lo/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 26.831 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R37_TEX/adv_lo/best.safetensors) | milder adversarial (w_adv 0.015) Use: middle of the perception/distortion trade |
| [`R37_TEX/adv_lo/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_lo/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 26.705 | 26.831 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R37_TEX/adv_lo/last.pt) |  |
| [`R40_FINAL/opq/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/opq/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.519 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R40_FINAL/opq/best.safetensors) |  |
| [`R40_FINAL/opq/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/opq/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 5 / 28.466 | 28.519 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/opq/last.pt) |  |
| [`R40_FINAL/sar/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/sar/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.565 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R40_FINAL/sar/best.safetensors) |  |
| [`R40_FINAL/sar/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/sar/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 5 / 28.505 | 28.565 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R40_FINAL/sar/last.pt) |  |
| [`R41_EDGE/despeckle/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/despeckle/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.486 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R41_EDGE/despeckle/best.safetensors) |  |
| [`R41_EDGE/despeckle/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/despeckle/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 4 / 28.463 | 28.486 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/despeckle/last.pt) |  |
| [`R41_EDGE/lvl_only/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/lvl_only/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 0 / -1000000000.000 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/lvl_only/last.pt) |  |
| [`R41_EDGE/thin/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/thin/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.513 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R41_EDGE/thin/best.safetensors) | previous default. adv_hi + thin-cloud curriculum, fill level anchor, detector head threshold 0.10 Use: more detail (0.797 vs 0.719), 61% mor |
| [`R41_EDGE/thin/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/thin/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 4 / 28.513 | 28.513 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R41_EDGE/thin/last.pt) |  |
| [`R43_BIGTILE/big/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/big/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.052 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R43_BIGTILE/big/best.safetensors) |  |
| [`R43_BIGTILE/big/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/big/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 2 / 28.010 | 28.052 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/big/last.pt) |  |
| [`R43_BIGTILE/bigopq/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/bigopq/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.111 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R43_BIGTILE/bigopq/best.safetensors) |  |
| [`R43_BIGTILE/bigopq/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/bigopq/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 2 / 28.111 | 28.111 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R43_BIGTILE/bigopq/last.pt) |  |
| [`R44_SARSCALE/coarse/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/coarse/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 2 / 27.673 | 28.049 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/coarse/last.pt) |  |
| [`R44_SARSCALE/lowsar/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/lowsar/best.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 28.106 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R44_SARSCALE/lowsar/best.safetensors) |  |
| [`R44_SARSCALE/lowsar/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/lowsar/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 2 / 27.652 | 28.106 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R44_SARSCALE/lowsar/last.pt) |  |
| [`R45_SKIRT/wide/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R45_SKIRT/wide/best.pt) | DehazeNet2, cloud-guided | 3,406,997 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R45_SKIRT/wide/best.safetensors) |  |
| [`R46_CHROMA/c1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c1/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 29.085 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R46_CHROMA/c1/best.safetensors) |  |
| [`R46_CHROMA/c1/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c1/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.940 | 29.085 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c1/last.pt) |  |
| [`R46_CHROMA/c10/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c10/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.964 | 29.135 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c10/last.pt) |  |
| [`R46_CHROMA/c3/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c3/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 29.104 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R46_CHROMA/c3/best.safetensors) |  |
| [`R46_CHROMA/c3/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c3/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.971 | 29.104 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/c3/last.pt) |  |
| [`R46_CHROMA/w1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w1/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 29.002 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R46_CHROMA/w1/best.safetensors) |  |
| [`R46_CHROMA/w1/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w1/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.901 | 29.002 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w1/last.pt) |  |
| [`R46_CHROMA/w3/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w3/best.pt) (+1 copies) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 |  | 29.101 | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/R46_CHROMA/w3/best.safetensors) |  |
| [`R46_CHROMA/w3/last.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w3/last.pt) | FusionNet stage 1, gen 3, 8 auxiliary channels (reference, terrain, radar), FFC blocks, radar skips | 113,966,609 | 3 / 28.937 | 29.101 | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/R46_CHROMA/w3/last.pt) |  |
| [`ULTIMATE/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE/best.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels | 69,473,969 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/ULTIMATE/best.safetensors) |  |
| [`ULTIMATE/best_STALE_0802_1330.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE/best_STALE_0802_1330.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels | 69,473,969 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/ULTIMATE/best_STALE_0802_1330.safetensors) |  |
| [`ULTIMATE/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE/last_full.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels | 69,473,969 | 7 / 38.587 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE/last_full.pt) |  |
| [`ULTIMATE_A/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE_A/best.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels, FFC blocks | 113,770,673 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/ULTIMATE_A/best.safetensors) |  |
| [`ULTIMATE_A/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE_A/last_full.pt) | FusionNet stage 1, gen 2, 6 auxiliary channels, FFC blocks | 113,770,673 | 1 / 38.469 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ULTIMATE_A/last_full.pt) |  |
| [`det2.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/det2.pt) | cloud detector | 266,522 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/det2.safetensors) |  |
| [`hazenet2_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/hazenet2_best.pt) (+1 copies) | dehazer v1 (base 48) | 1,905,572 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/hazenet2_best.safetensors) |  |
| [`hazenet3_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/hazenet3_best.pt) | dehazer v1 (base 48) | 1,905,572 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/hazenet3_best.safetensors) |  |
| [`hazenet4_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/hazenet4_best.pt) (+1 copies) | dehazer v1 (base 48) | 1,905,572 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/hazenet4_best.safetensors) |  |
| [`hazenet_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/hazenet_best.pt) (+2 copies) | dehazer v1 (base 32) | 851,140 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/hazenet_best.safetensors) |  |
| [`r24_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_a/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r24_a/best.safetensors) |  |
| [`r24_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 4 / 35.924 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_a/last_full.pt) |  |
| [`r24_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_gan/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r24_gan/best.safetensors) |  |
| [`r24_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 1 / 35.477 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_gan/last_full.pt) |  |
| [`r24_init.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r24_init.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r24_init.safetensors) |  |
| [`r25_p1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r25_p1/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r25_p1/best.safetensors) |  |
| [`r25_p1/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r25_p1/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 1 / 32.904 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r25_p1/last_full.pt) |  |
| [`r26_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_a/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r26_a/best.safetensors) |  |
| [`r26_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 | 2 / 33.958 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_a/last_full.pt) |  |
| [`r26_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_gan/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r26_gan/best.safetensors) |  |
| [`r26_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 | 1 / 33.278 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_gan/last_full.pt) |  |
| [`r26_p1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_p1/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r26_p1/best.safetensors) |  |
| [`r26_p1/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_p1/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,406,330 | 7 / 32.869 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r26_p1/last_full.pt) |  |
| [`r27_p1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r27_p1/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r27_p1/best.safetensors) |  |
| [`r27_p1/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r27_p1/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 | 3 / 33.013 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r27_p1/last_full.pt) |  |
| [`r28_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28_a/best.pt) (+2 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r28_a/best.safetensors) |  |
| [`r28_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 | 4 / 35.918 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28_a/last_full.pt) |  |
| [`r28c_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28c_a/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r28c_a/best.safetensors) |  |
| [`r28c_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28c_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 | 9 / 36.160 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28c_a/last_full.pt) |  |
| [`r28d_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28d_a/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r28d_a/best.safetensors) |  |
| [`r28d_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28d_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,469,169 | 5 / 36.635 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r28d_a/last_full.pt) |  |
| [`r34_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_a/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r34_a/best.safetensors) |  |
| [`r34_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 | 7 / 34.000 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_a/last_full.pt) |  |
| [`r34_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_gan/best.pt) (+1 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r34_gan/best.safetensors) |  |
| [`r34_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 | 1 / 33.900 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r34_gan/last_full.pt) |  |
| [`r35_border/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r35_border/best.pt) (+3 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/r35_border/best.safetensors) |  |
| [`r35_border/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r35_border/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,472,241 | 3 / 33.552 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/r35_border/last_full.pt) |  |
| [`experiments/liss4/runs/ip_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/liss4/runs/ip_a/best.pt) (+4 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/liss4/runs/ip_a/best.safetensors) |  |
| [`experiments/liss4/runs/ip_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/liss4/runs/ip_gan/best.pt) (+4 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/liss4/runs/ip_gan/best.safetensors) |  |
| [`experiments/runs/ip_a_v1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_a_v1/best.pt) (+3 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/ip_a_v1/best.safetensors) |  |
| [`experiments/runs/ip_a_v1/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_a_v1/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 2 / 48.854 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_a_v1/last_full.pt) |  |
| [`experiments/runs/ip_a_v2small/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_a_v2small/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 5 / 45.004 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_a_v2small/last_full.pt) |  |
| [`experiments/runs/ip_b/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_b/best.pt) (+3 copies) | diffusion bridge (14 input channels) | 8,801,571 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/ip_b/best.safetensors) |  |
| [`experiments/runs/ip_b/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_b/last_full.pt) | diffusion bridge (14 input channels) | 8,801,571 | 5 / 45.652 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_b/last_full.pt) |  |
| [`experiments/runs/ip_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/ip_gan/best.safetensors) |  |
| [`experiments/runs/ip_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 0 / 42.120 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan/last_full.pt) |  |
| [`experiments/runs/ip_gan_pre21/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan_pre21/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 1 / 44.542 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan_pre21/last_full.pt) |  |
| [`experiments/runs/ip_gan_v1/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan_v1/best.pt) (+3 copies) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/ip_gan_v1/best.safetensors) |  |
| [`experiments/runs/ip_gan_v1/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan_v1/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 2 / 50.109 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/ip_gan_v1/last_full.pt) |  |
| [`experiments/runs/rf_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_a/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/rf_a/best.safetensors) |  |
| [`experiments/runs/rf_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 3 / 39.206 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_a/last_full.pt) |  |
| [`experiments/runs/rf_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_gan/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs/rf_gan/best.safetensors) |  |
| [`experiments/runs/rf_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 1 / 38.314 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs/rf_gan/last_full.pt) |  |
| [`experiments/runs_a/l4_a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_a/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/l4_a/best.safetensors) |  |
| [`experiments/runs_a/l4_a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_a/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 29 / 26.359 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_a/last_full.pt) |  |
| [`experiments/runs_a/l4_b/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_b/best.pt) | diffusion bridge (14 input channels) | 8,801,571 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/l4_b/best.safetensors) |  |
| [`experiments/runs_a/l4_b/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_b/last_full.pt) | diffusion bridge (14 input channels) | 8,801,571 | 13 / 22.986 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_b/last_full.pt) |  |
| [`experiments/runs_a/l4_gan/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_gan/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/l4_gan/best.safetensors) |  |
| [`experiments/runs_a/l4_gan/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_gan/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 7 / 25.552 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/l4_gan/last_full.pt) |  |
| [`experiments/runs_a/m1_noref/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m1_noref/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/m1_noref/best.safetensors) |  |
| [`experiments/runs_a/m1_noref/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m1_noref/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 29 / 26.568 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m1_noref/last_full.pt) |  |
| [`experiments/runs_a/m2_scratch/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m2_scratch/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/m2_scratch/best.safetensors) |  |
| [`experiments/runs_a/m2_scratch/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m2_scratch/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 29 / 8.151 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m2_scratch/last_full.pt) |  |
| [`experiments/runs_a/m3_realonly/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m3_realonly/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/m3_realonly/best.safetensors) |  |
| [`experiments/runs_a/m3_realonly/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m3_realonly/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 7 / 6.060 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m3_realonly/last_full.pt) |  |
| [`experiments/runs_a/m4_ssl/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m4_ssl/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/m4_ssl/best.safetensors) |  |
| [`experiments/runs_a/m4_ssl/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m4_ssl/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 11 / 7.951 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m4_ssl/last_full.pt) |  |
| [`experiments/runs_a/m5_sslft/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m5_sslft/best.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/liss4/experiments/runs_a/m5_sslft/best.safetensors) |  |
| [`experiments/runs_a/m5_sslft/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m5_sslft/last_full.pt) | FusionNet stage 1, gen 1, 4 auxiliary channels | 69,400,186 | 29 / 8.578 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/05_isro_experiments/experiments/runs_a/m5_sslft/last_full.pt) |  |

</details>

<details><summary><b>SEN12MS-CR: 27 checkpoints</b></summary>

| Checkpoint | Architecture | Parameters | Stored epoch / best | Run best score | Weights here | Note |
|---|---|---|---|---|---|---|
| [`bridge/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/bridge/best.pt) (+1 copies) | CloudBridge diffusion bridge | 8,799,843 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/cloudbridge.safetensors) | CloudBridge (ours), trained by us on SEN12MS-CR (Table 3) |
| [`diffcr/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/diffcr/best.pt) (+1 copies) | DiffCR (our re-implementation) | 8,799,843 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/diffcr.safetensors) | DiffCR (our re-implementation), trained by us on SEN12MS-CR (Table 3) |
| [`dsen2cr/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/dsen2cr/best.pt) (+1 copies) | DSen2-CR (our re-implementation) | 3,698,947 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/dsen2cr.safetensors) | DSen2-CR (our re-implementation), trained by us on SEN12MS-CR (Table 3) |
| [`fusionnet/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/fusionnet/best.pt) (+5 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/fusionnet.safetensors) | FusionNet (ours), trained by us on SEN12MS-CR (Table 3) |
| [`glfcr/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/glfcr/best.pt) (+1 copies) | GLF-CR (our re-implementation) | 7,430,931 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/glfcr.safetensors) | GLF-CR (our re-implementation), trained by us on SEN12MS-CR (Table 3) |
| [`uncrtaints/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/uncrtaints/best.pt) (+1 copies) | UnCRtainTS (our re-implementation) | 7,431,078 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/sen12mscr/uncrtaints.safetensors) | UnCRtainTS (our re-implementation), trained by us on SEN12MS-CR (Table 3) |
| [`checkpoints/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/checkpoints/best.pt) (+4 copies) | CloudBridge diffusion bridge | 8,799,843 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/checkpoints/best.safetensors) |  |
| [`checkpoints/stageA_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/checkpoints/stageA_best.pt) (+1 copies) | early fusion network (train_ddp_v4) | 40,807,875 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/checkpoints/stageA_best.safetensors) |  |
| [`checkpoints/stageB_best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/checkpoints/stageB_best.pt) (+1 copies) | CloudBridge diffusion bridge | 8,799,843 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/checkpoints/stageB_best.safetensors) |  |
| [`a/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/a/best.pt) (+3 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/a/best.safetensors) |  |
| [`a/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/a/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 29 / 30.549 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/a/last_full.pt) |  |
| [`b/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/b/last_full.pt) | CloudBridge diffusion bridge | 8,799,843 | 19 / 30.995 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/b/last_full.pt) |  |
| [`bridge/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/bridge/last_full.pt) | CloudBridge diffusion bridge | 8,799,843 | 15 / 30.655 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/bridge/last_full.pt) |  |
| [`diffcr/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/diffcr/last_full.pt) | DiffCR (our re-implementation) | 8,799,843 | 39 / 27.144 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/diffcr/last_full.pt) |  |
| [`dsen2cr/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/dsen2cr/last_full.pt) | DSen2-CR (our re-implementation) | 3,698,947 | 29 / 26.515 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/dsen2cr/last_full.pt) |  |
| [`ens_s101/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s101/best.pt) (+1 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/ens_s101/best.safetensors) |  |
| [`ens_s101/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s101/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 19 / 30.256 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s101/last_full.pt) |  |
| [`ens_s202/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s202/best.pt) (+1 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/ens_s202/best.safetensors) |  |
| [`ens_s202/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s202/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 19 / 30.274 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s202/last_full.pt) |  |
| [`ens_s303/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s303/best.pt) (+1 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/ens_s303/best.safetensors) |  |
| [`ens_s303/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s303/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 19 / 30.343 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/ens_s303/last_full.pt) |  |
| [`fusionnet/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/fusionnet/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 24 / 30.389 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/fusionnet/last_full.pt) |  |
| [`glfcr/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/glfcr/last_full.pt) | GLF-CR (our re-implementation) | 7,430,931 | 27 / 29.529 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/glfcr/last_full.pt) |  |
| [`smoke/best.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/smoke/best.pt) (+1 copies) | FusionNet (optical + Sentinel-1) | 69,398,458 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/smoke/best.safetensors) |  |
| [`smoke/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/smoke/last_full.pt) | FusionNet (optical + Sentinel-1) | 69,398,458 | 0 / 9.582 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/smoke/last_full.pt) |  |
| [`uncrtaints/last_full.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/uncrtaints/last_full.pt) | UnCRtainTS (our re-implementation) | 7,431,078 | 27 / 29.873 |  | training state: [archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs/uncrtaints/last_full.pt) |  |
| [`runs_research/dsen2cr.pt`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/04_models_and_runs/runs_research/dsen2cr.pt) | DSen2-CR research variant | 3,612,515 |  |  | [safetensors](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/checkpoints/sen12mscr/runs_research/dsen2cr.safetensors) |  |

</details>

## Training Details

### Training Data

The `curated` training tiles of [Akash-LISS4-CR](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR)
(166,319 tiles), with transplanted real cloud; no test acquisition is used. The backbone is first trained on the
G/R/NIR bands and radar of SEN12MS-CR.

### Training Procedure

- **Stage 1 (FusionNet).** A ConvNeXt-Small optical encoder and a radar/terrain stem meet in eight-head cross-modal
  attention, initialised near zero; six FFC residual blocks follow; a U-Net decoder returns the reconstruction and a
  cloud map. The loss is a cloud-weighted Charbonnier term + 0.15 (1 − SSIM) + 0.2 spectral angle + 0.1 focal frequency
  + 0.5 cloud cross-entropy + a patch adversarial term, plus a radar edge-agreement term at about 23 m on LISS-IV.
- **Curriculum.** Warm-start from the SEN12MS-CR backbone, then an opaque-cloud diet, a gate dilation that halves
  cloud-edge halos, and a hard-opacity stage that zeroes optical transmission so radar and terrain are the only evidence.
- **Stage 2 (DehazeNet2, 3.41M parameters).** Treats haze as I = tR + (1 − t)A with one optical-depth field and one
  Ångström exponent in [0.4, 2.2], and inverts it in closed form.
- **Equal-budget baselines** (`liss4_equal_budget/`). 1,000 iterations, batch 4, 128 px crops, AdamW at 1e-4 with
  cosine decay, each with its own loss.

## Training logs and curves

Every run's validation log (`epochs.jsonl`), best score, baseline scores and training log (91 folders) is in
[`training/logs/`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/tree/main/training/logs), at its archive path. [`training/curves/`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/tree/main/training/curves) plots each of the 36 runs with a
validation log. The *selection score* is each run's own model-selection metric and changes between run series, so compare
it within a series, not across series. The `gt_*` values are scored against exact targets on that series' validation tiles.

![R44_SARSCALE/coarse](training/curves/R44_SARSCALE__coarse.png)
![R35_SOTA/stage_a](training/curves/R35_SOTA__stage_a.png)
![R46_CHROMA/c10](training/curves/R46_CHROMA__c10.png)
![R36_FUSION/d_ref](training/curves/R36_FUSION__d_ref.png)
![R41_HAZECG](training/curves/R41_HAZECG.png)
![R34_BRIDGE/bridge](training/curves/R34_BRIDGE__bridge.png)

| Run | Epochs logged | Best score | Best epoch | Curves |
|---|---|---|---|---|
| `R34_BRIDGE/bridge` | 12 | 33.557 | 7 | [png](training/curves/R34_BRIDGE__bridge.png) |
| `R34_BRIDGE/stage_a` | 6 | 33.465 | 2 | [png](training/curves/R34_BRIDGE__stage_a.png) |
| `R35_SOTA/abl_full` | 4 | 28.540 | 3 | [png](training/curves/R35_SOTA__abl_full.png) |
| `R35_SOTA/abl_grad15` | 4 | 28.326 | 1 | [png](training/curves/R35_SOTA__abl_grad15.png) |
| `R35_SOTA/abl_nodem` | 4 | 28.501 | 3 | [png](training/curves/R35_SOTA__abl_nodem.png) |
| `R35_SOTA/abl_none` | 4 | 28.565 | 3 | [png](training/curves/R35_SOTA__abl_none.png) |
| `R35_SOTA/abl_nosar` | 4 | 28.580 | 1 | [png](training/curves/R35_SOTA__abl_nosar.png) |
| `R35_SOTA/bridge` | 10 | 30.077 | 2 | [png](training/curves/R35_SOTA__bridge.png) |
| `R35_SOTA/bridge_v2` | 8 | 29.731 | 1 | [png](training/curves/R35_SOTA__bridge_v2.png) |
| `R35_SOTA/stage_a` | 8 | 29.606 | 1 | [png](training/curves/R35_SOTA__stage_a.png) |
| `R35_SOTA/stage_a_attempt1_ffc_ringing` | 2 | 29.874 | 2 | [png](training/curves/R35_SOTA__stage_a_attempt1_ffc_ringing.png) |
| `R36_FUSION/a_cur` | 6 | 27.358 | 5 | [png](training/curves/R36_FUSION__a_cur.png) |
| `R36_FUSION/b_fus` | 6 | 27.321 | 6 | [png](training/curves/R36_FUSION__b_fus.png) |
| `R36_FUSION/bridge_v3` | 8 | 26.972 | 4 | [png](training/curves/R36_FUSION__bridge_v3.png) |
| `R36_FUSION/c_hard` | 3 | 25.633 | 3 | [png](training/curves/R36_FUSION__c_hard.png) |
| `R36_FUSION/d_ref` | 2 | 25.673 | 2 | [png](training/curves/R36_FUSION__d_ref.png) |
| `R36_FUSION/no_sar` | 6 | 25.517 | 5 | [png](training/curves/R36_FUSION__no_sar.png) |
| `R36_FUSION/rim_ft` | 2 | 27.522 | 2 | [png](training/curves/R36_FUSION__rim_ft.png) |
| `R37_TEX/adv_hi` | 4 | 28.699 | 4 | [png](training/curves/R37_TEX__adv_hi.png) |
| `R37_TEX/adv_lo` | 4 | 26.831 | 4 | [png](training/curves/R37_TEX__adv_lo.png) |
| `R38_HAZE` | 8 |  |  | [png](training/curves/R38_HAZE.png) |
| `R40_FINAL/opq` | 6 | 28.519 | 6 | [png](training/curves/R40_FINAL__opq.png) |
| `R40_FINAL/sar` | 6 | 28.565 | 6 | [png](training/curves/R40_FINAL__sar.png) |
| `R41_EDGE/despeckle` | 5 | 28.486 | 5 | [png](training/curves/R41_EDGE__despeckle.png) |
| `R41_EDGE/thin` | 5 | 28.513 | 4 | [png](training/curves/R41_EDGE__thin.png) |
| `R41_HAZECG` | 14 |  |  | [png](training/curves/R41_HAZECG.png) |
| `R43_BIGTILE/big` | 3 | 28.052 | 3 | [png](training/curves/R43_BIGTILE__big.png) |
| `R43_BIGTILE/bigopq` | 2 | 28.111 | 2 | [png](training/curves/R43_BIGTILE__bigopq.png) |
| `R44_SARSCALE/coarse` | 3 | 28.049 | 3 | [png](training/curves/R44_SARSCALE__coarse.png) |
| `R44_SARSCALE/lowsar` | 3 | 28.106 | 3 | [png](training/curves/R44_SARSCALE__lowsar.png) |
| `R45_SKIRT/wide` | 8 |  |  | [png](training/curves/R45_SKIRT__wide.png) |
| `R46_CHROMA/c1` | 4 | 29.085 | 4 | [png](training/curves/R46_CHROMA__c1.png) |
| `R46_CHROMA/c10` | 4 | 29.135 | 4 | [png](training/curves/R46_CHROMA__c10.png) |
| `R46_CHROMA/c3` | 4 | 29.104 | 4 | [png](training/curves/R46_CHROMA__c3.png) |
| `R46_CHROMA/w1` | 4 | 29.002 | 4 | [png](training/curves/R46_CHROMA__w1.png) |
| `R46_CHROMA/w3` | 4 | 29.101 | 4 | [png](training/curves/R46_CHROMA__w3.png) |

<!-- CATALOGUE:END -->

## Evaluation

All 3,008 tiles of the dataset's `benchmark` config, with exact, same-date targets. Metrics: PSNR at peak 1 over the
tile, cPSNR inside cloud (opacity above one half), SSIM, spectral angle and a detail ratio, overall and by regime, with
95% intervals from a bootstrap over the 46 test pairs. Results are in the flagship table above
and the dataset's leaderboard; every score is read against the 33.07 dB mean-colour floor.

## Verified

- **Conversion.** Each file was converted from the checkpoint the paper used and compared tensor for tensor
  (`torch.equal`) before upload. `provenance.json` gives each file's source path in the project archive
  ([`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive)), the source's SHA-256,
  tensor count and size; `SHA256SUMS.txt` gives the SHA-256 of every file here.
- **Reproduction.** `verify.py` downloads every checkpoint from this repository, loads it through `akash_cr` with
  `strict=True` and re-scores benchmark tiles 0, 1003, 2006 and 3007. The 12 checkpoints with per-tile scores in the
  paper's score files match them within 0.0001 dB, the last printed digit.
- **Flagship, full benchmark.** `rescore_release.py` (in the code repository) streams all 3,008 benchmark tiles from the
  Hub and runs `release/stage1_fusionnet_R44` through `akash_cr`: **34.9462 dB**, against the paper's 34.9462 dB, with
  every tile within 0.0005 dB of its stored score. The other five load strictly and run; stage 2
  is checked through the full cascade on tile 0 (`verification.json`).

## Bias, Risks, and Limitations

- Trained and tested on one region (North-East India, 2012–2026). Expect a drop elsewhere.
- Under fully opaque cloud with no radar, any fill is a plausible estimate, not a measurement: the release still falls
  below the mean-colour floor in the opaque regime (30.89 vs 33.02 dB). Treat pixels deep inside opaque cloud as
  estimates; the paper's trust map (`code/cascade_tile.py` on GitHub) marks them.
- Transplanted-cloud scores cannot show defects that appear only under real cloud (such as a desaturated fill); the
  paper's real-cloud evaluation and the dataset's `realcloud` config address this.

## License

- **LISS-IV-trained weights** (`release/`, `liss4/`, `liss4_equal_budget/`) are derived from LISS-IV imagery,
  **Source: NRSC, ISRO/DOS ([www.nrsc.gov.in](https://www.nrsc.gov.in))**, and are for **non-commercial use only**
  under the NRSC terms; keep this attribution with any reuse.
- **SEN12MS-CR weights** (`sen12mscr/`) and the code in `akash_cr/` are released under the MIT licence; SEN12MS-CR
  (Ebel et al., 2020) is distributed under CC BY 4.0.

See [LICENSE.md](LICENSE.md).

## Citation

If you use these models, the data or the benchmark, **please cite both the dataset (DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073)) and the paper**. The paper is accepted at ICVGIP 2026 and will
appear in the ACM proceedings; until then, cite it as to appear.

```bibtex
@misc{akashliss4cr_dataset,
  title        = {Akash-{LISS4}-{CR}: A Multimodal {LISS-IV} Cloud-Removal Dataset and Benchmark},
  author       = {Desai, Khamir and Rathod, Daksh and Tejot, Harshil and Chouhan, Avinash and
                  Lyngdoh, Rosly B and Kumar, Pankaj},
  year         = {2026},
  version      = {1.0},
  publisher    = {Hugging Face},
  doi          = {10.57967/hf/11073},
  howpublished = {\url{https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR}}
}

@inproceedings{desai2026akashliss4cr,
  title     = {Akash-{LISS4}-{CR}: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal
               in High-Resolution {LISS-IV} Imagery},
  author    = {Desai, Khamir and Rathod, Daksh and Tejot, Harshil and Chouhan, Avinash and
               Lyngdoh, Rosly B and Kumar, Pankaj and Mehta, Mayuri},
  booktitle = {Proceedings of the 17th Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)},
  year      = {2026},
  address   = {Kolkata, India},
  publisher = {ACM},
  note      = {Accepted, to appear}
}
```

## Model Card Authors

Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar.

## Model Card Contact

Open a [discussion](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/discussions) or a
[GitHub issue](https://github.com/khamirdesai/Akash-LISS4-CR/issues). Author emails are on the first page of the paper.
