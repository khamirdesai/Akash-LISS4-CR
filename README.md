<div align="center">

# Akash-LISS4-CR

### A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution LISS-IV Imagery

**ICVGIP 2026** · 17th Indian Conference on Computer Vision, Graphics and Image Processing · Kolkata, India

Khamir Desai<sup>1</sup>, Daksh Rathod<sup>2</sup>, Harshil Tejot<sup>2</sup>, Avinash Chouhan<sup>3</sup>,
Rosly B Lyngdoh<sup>3</sup>, Pankaj Kumar<sup>2</sup>, Mayuri Mehta<sup>1</sup>

<sup>1</sup>Sarvajanik College of Engineering and Technology, Surat ·
<sup>2</sup>Dhirubhai Ambani University, Gandhinagar ·
<sup>3</sup>North Eastern Space Applications Centre, Umiam, Meghalaya

[**Project page**](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) ·
[**Demo**](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo) ·
[**Data portal**](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data) ·
[**Dataset 🤗**](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) ·
[**Models 🤗**](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) ·
**Paper**: ICVGIP 2026 (ACM), to appear ·
[Datasheet](dataset/DATASHEET.md) · [Croissant](dataset/croissant.json) · [TorchGeo loader](code/torchgeo) · [Demo](demo)

[![Dataset DOI](https://img.shields.io/badge/dataset%20DOI-10.57967%2Fhf%2F11073-blue)](https://doi.org/10.57967/hf/11073)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-Akash--LISS4--CR-yellow)](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-168%20checkpoints-yellow)](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)
![Code: MIT](https://img.shields.io/badge/code-MIT-blue)
![Data: non-commercial, NRSC terms](https://img.shields.io/badge/data-non--commercial%20(NRSC%20terms)-orange)
![Sensor: LISS-IV 5.8 m](https://img.shields.io/badge/sensor-LISS--IV%205.8%20m-green)
[![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20demo-see%20it%20run-purple)](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo)
[![Poster](https://img.shields.io/badge/poster-ICVGIP%202026-purple)](poster/Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf)

<img src="docs/assets/hero.gif" width="640" alt="A delivered LISS-IV scene under 97% monsoon cloud dissolving into the map-mode product">

<sub>Teesta river south-east of Siliguri, 20 Jun 2025, 97% cloud. Map mode: the ground comes from the cloud-free
4 Dec 2023 archive pass, fused with Sentinel-1 radar. False colour, R = NIR.</sub>

</div>

---

## News

- **Dec 2026.** [Demo](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo): the released cascade on benchmark tiles with exact truth (with
  radar and terrain switchable) and on real cloudy scenes, every output produced by the released code. To run it on your
  own GeoTIFF, run [`demo/space`](demo/space) locally. The ICVGIP poster is in [`poster/`](poster).
- **Oct 2026.** Dataset version 1.0 released with DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073):
  benchmark, real-cloud set, curated and pool tiers, the 4.9 TB archive and every model checkpoint.
- **Oct 2026.** The paper is accepted at ICVGIP 2026 and will appear in the ACM proceedings.

## Start here

| I want to… | Go to |
|---|---|
| **See the model work** on benchmark tiles and real cloudy scenes, with radar and terrain switchable | [Demo](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo) (precomputed by the released code; nothing to install) |
| **Score my own method** exactly as the paper does | [Quick start](#quick-start-score-a-method-on-the-benchmark): one `.npy`, one command |
| **Run the released cascade** on a benchmark tile or my own GeoTIFF | [Python snippet](#get-the-data-and-models-hugging-face) (tile 0 → 36.313 dB) · [`demo/space`](demo/space) for GeoTIFFs |
| **Train on LISS-IV** | [`curated`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) (244,473 tiles) and `pool` (2.55 M) tiers, or the [TorchGeo loader](code/torchgeo) |
| **Read the work in one page** | [Poster](poster) · [project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) |

## Overview

Cloud removal is mature on Sentinel-2, with thirteen bands and a public paired benchmark. The Indian
**LISS-IV** sensor on Resourcesat-2/2A has three VNIR bands at 5.8 m and had no paired corpus to train or
measure on. **Akash-LISS4-CR** is that corpus: real LISS-IV imagery over North-East India, paired by
same-location temporal pairing, co-located with Sentinel-1 radar and a DEM, and supervised with
pixel-exact ground truth by **cloud transplantation**, which gives exact targets without solving the
~600 px cross-date misregistration.

On it we build a multimodal cascade whose identity gate returns clear pixels bit-exact and whose
dehazer inverts a Beer-Lambert model in closed form. Its release checkpoint reaches **34.95 dB against
a 33.07 dB mean-colour floor**, the only method above that floor, but it falls **2.13 dB below the floor
under opaque cloud**, the open problem this benchmark exposes.

## Highlights

- **A real LISS-IV benchmark.** 581 acquisitions at 66 locations (2012 to 2026); 244,473 curated tiles
  from 270 pairs at 53 locations; a fixed **3,008-tile exact-ground-truth test set** from 46
  acquisition-disjoint pairs, nine at locations absent from training; 14 genuinely cloudy scenes over
  eight cities for reference-free evaluation.
- **Every score is read against a floor that reconstructs nothing.** Painting each tile's own mean
  colour scores 33.07 dB; cloudy input and classical inpainting score far below it.
- **A split by pair leaks.** Clear acquisitions are reused across pairs: in a pair-level split, 80.4% of
  validation tiles have a ground truth that is also a training target, which inflates the margin over
  the floor by 0.85 dB. Every number here is on an acquisition-disjoint split.
- **Sentinel-2 models do not transfer.** Four published methods, re-implemented under one protocol
  (not the authors' code or weights), fall 4.67 to 7.71 dB below the floor zero-shot, and none reaches it
  after an equal-budget LISS-IV fine-tune.
- **Fusion pays only where the optical channel is dark.** Under partial cover, removing radar or terrain
  changes PSNR by at most 0.02 dB; once the cover is fully opaque they are worth +0.66 dB, radar most
  over water and the DEM most over relief.
- **The PSNR-optimal checkpoint is the flattest, not the one to release.** Under opaque cloud the
  warm-start's flat fill and the release's textured one are 1.71 dB apart while their detail ratios
  differ ten-fold.

## Results on the benchmark (Table 2)

All 3,008 exact-ground-truth tiles; identical inputs and reference cloud mask for every method.
PSNR at peak 1 (DN/1023); cPSNR is PSNR inside cloud; *detail* is |∇ŷ|/|∇y| (1 ideal, a flat fill 0);
*unseen* is the 576 tiles of the nine pairs at locations absent from training. Sentinel-2 models are our
re-implementations, fine-tuned at one equal LISS-IV budget; the last column is their zero-shot PSNR.

| Method | PSNR | cPSNR | SSIM | SAM ↓ | NDVI ↓ | detail | thin | ordinary | opaque | unseen | zero-shot |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cloudy input | 13.98 | 8.04 | 0.498 | 18.64 | 0.412 | 1.19 | 23.34 | 11.30 | 7.30 | 13.87 | |
| *Mean-colour floor* | *33.07* | *33.12* | *0.894* | *4.87* | *0.084* | *0* | *33.03* | *33.18* | *33.02* | *31.58* | |
| Inpainting (Telea) | 15.79 | 11.05 | 0.536 | 17.56 | 0.383 | 0.99 | 23.34 | 16.72 | 7.30 | 15.72 | |
| DSen2-CR | 30.38 | 29.36 | 0.878 | 7.30 | 0.149 | 0.66 | 31.63 | 30.37 | 29.15 | 29.99 | 26.11 |
| GLF-CR | 30.71 | 29.88 | 0.881 | 6.91 | 0.146 | 0.55 | 31.70 | 30.98 | 29.46 | 30.30 | 28.41 |
| UnCRtainTS | 30.71 | 29.81 | 0.882 | 7.14 | 0.147 | 0.52 | 31.80 | 30.91 | 29.43 | 30.33 | 26.22 |
| DiffCR | 29.74 | 28.42 | 0.857 | 8.84 | 0.188 | 0.77 | 31.39 | 29.66 | 28.16 | 29.28 | 27.51 |
| FusionNet (ours) | 31.20 | 30.68 | 0.890 | 6.07 | 0.125 | 0.51 | 31.90 | 32.09 | 29.61 | 30.87 | 25.37 |
| Warm-start (ours) | 32.82 | 31.90 | 0.901 | 5.62 | 0.113 | 0.58 | 34.28 | 34.98 | 29.18 | 32.38 | |
| **Release (ours)** | **34.95** | **32.32** | **0.918** | **4.04** | **0.077** | **0.85** | **38.14** | **35.80** | **30.89** | **34.44** | |
| Release − floor | +1.87 [+1.46, +2.29] | | | | | | +5.12 [+4.42, +5.81] | +2.62 [+2.35, +2.94] | −2.13 [−2.60, −1.68] | +2.86 | |

Intervals are 95% bootstrap intervals over the 46 distinct test pairs. Per-tile scores of every row are in
[`dataset/akash-liss4-cr/benchmark_scores`](dataset/akash-liss4-cr/benchmark_scores), so any number can be
recomputed or compared pair by pair.

<p align="center"><img src="docs/assets/fig_sota.jpg" width="900" alt="One benchmark tile reconstructed by every method"></p>

<p align="center"><sub>One heavily clouded benchmark tile, every method given the same inputs. The Sentinel-2 baselines fill with a
blurred average; ours keeps the road and the ridge texture. False colour, R = NIR.</sub></p>

<p align="center"><img src="docs/assets/fig_opacity.png" width="560" alt="Margin over the mean-colour floor by mean cloud opacity"></p>

On the SEN12MS-CR proxy (G/R/NIR plus Sentinel-1, every model trained by us), our backbone FusionNet
reaches 32.55 dB and leads the strongest re-implemented baseline by +0.74 dB [+0.61, +0.87]; removing
radar costs the baselines 6.5 to 11.8 dB and FusionNet 0.00 dB (Table 3 of the paper).

## The cascade

<p align="center"><img src="docs/assets/fig_arch.jpg" width="960" alt="The released cascade on one benchmark tile, and the FusionNet backbone"></p>

<p align="center"><sub>(a) The released cascade on benchmark tile 1306, the tile of the paper's figure; every image is a real output of the released weights.
(b) Inside FusionNet. Vector source: <a href="poster/src/gen_arch.py"><code>poster/src/gen_arch.py</code></a>.</sub></p>

**FusionNet** (Stage 1) has a ConvNeXt-Small encoder for the cloudy tile and a cloud-probability
channel, a lighter stem for radar and terrain, eight-head cross-modal attention at the bottleneck
(initialised near zero), six FFC blocks for an image-wide receptive field, and a U-Net decoder. A
**composite identity gate** passes clear pixels through unchanged, **DehazeNet2** (3.41M parameters)
inverts I = tR + (1 − t)A with one optical-depth field and one Ångström exponent, a **level match**
corrects the fill's low-frequency bias, and a three-level **trust map** marks each pixel observed,
reconstructed or extrapolated.

## Get the data and models (Hugging Face)

| Release | What it holds |
|---|---|
| [Project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) | Overview, statistics, protocol, sortable leaderboard, models, downloads, citation; mirrored in [`docs/`](docs) |
| [Data page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data) | Every download tier with its loader code, a tile browser over all six layers, and every SEN12MS-CR and LISS-IV checkpoint; mirrored in [`docs/data/`](docs/data) |
| [`khamirdesai/Akash-LISS4-CR`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) | `benchmark` (3,008 tiles, 3.25 GB) and `realcloud` (259 tiles, 0.18 GB) as Parquet, bit-identical to the scored arrays; `curated` (244,473 training, validation and test-pair tiles, 75.7 GB) and `pool` (2,546,219 tiles, 0.79 TB), each tile with its radar and terrain crops; `curated_index` (244,473 tiles) and `pool_index` (2,546,219 tiles) with `tools/fetch_tiles.py` to read any selection from the archive; scorers, splits, per-tile scores |
| [`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) | The complete project archive, 80,275 files at their original paths (4.90 TB unique): raw NRSC scenes, every tile shard, radar and terrain stores, every run, checkpoint and log; every file checked against the source by hash |
| [`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) | The 17 paper checkpoints plus the weights of every other model trained (95 safetensors), a catalogue of all 168 checkpoints, 36 training-curve figures and every training log; re-run from the Hub, the 12 checkpoints with stored per-tile scores match the paper within 0.0001 dB |

```python
import io, sys, numpy as np, torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
sys.path.insert(0, snapshot_download("khamirdesai/Akash-LISS4-CR-models", allow_patterns="akash_cr/*"))
from akash_cr import load, reconstruct

row = next(iter(load_dataset("khamirdesai/Akash-LISS4-CR", "benchmark", split="test", streaming=True)))
t = lambda k: torch.from_numpy(np.load(io.BytesIO(row[k])).astype("float32"))[None]
pred = reconstruct(load("release/stage1_fusionnet_R44"), t("cloudy"), t("radar"), t("terrain"), t("cloud_opacity")[:, None])
print(10 * torch.log10(1 / ((pred - t("target")) ** 2).mean()))   # 36.313 dB, tile 0's score in the paper
```

## Repository map

| Path | What it holds |
|---|---|
| [`dataset/`](dataset) | The dataset package ([`akash-liss4-cr/`](dataset/akash-liss4-cr): splits, benchmark metadata, per-tile scores of every method, loader, scorers and test-set builders), the [datasheet](dataset/DATASHEET.md), the [Croissant metadata](dataset/croissant.json) and the Hugging Face cards |
| [`code/`](code) | Benchmark harness, equal-budget fine-tuning, evaluation scripts and their result files, distinct-tile accounting |
| [`code/hf_release/`](code/hf_release) | The Hugging Face release: Parquet builders, model conversion, and the verifiers that checked every tile and every archive byte |
| [`code/torchgeo/`](code/torchgeo) | `AkashLISS4CR`, a TorchGeo `NonGeoDataset`, with fake test data and tests |
| [`code/site/`](code/site) | Sources of the project page and the data portal; [`docs/`](docs) is the built copy |
| [`weights/`](weights) | Provenance and checksums of the equal-budget fine-tunes; the weights themselves are on the Hub |
| [`demo/`](demo) | The Hugging Face demo ([`demo/static`](demo/static), with the script that precomputes it from the released code), the local GeoTIFF app ([`demo/space`](demo/space)), the offline map platform and the recorded demo |
| [`poster/`](poster) | The ICVGIP 2026 poster (48 × 36 in PDF) and its HTML source |

## Quick start: score a method on the benchmark

```bash
pip install numpy torch opencv-python      # scorers; the builders also need huggingface_hub and requests
# 1. your method's output: float32 [3008, 3, 256, 256] in [0, 1], one tile per row of test/meta.json (G/R/NIR)
# 2. score it exactly as the paper does (overall, by regime, by cloud class, unseen locations)
python dataset/akash-liss4-cr/tools/score.py --root <dataset_root> --pred my_method.npy --name "My method"
# genuine cloud, no exact target: seam and chroma scores on the 259 real-cloud tiles
python dataset/akash-liss4-cr/tools/score_real.py --root <dataset_root> --pred my_method_real.npy
```

The benchmark's input arrays (`test/{cloudy,target,cloudmask,sar,dem}.npy`) are rebuilt bit-for-bit from
the project archive by [`tools/build_testset.py`](dataset/akash-liss4-cr/tools/build_testset.py), and the
real-cloud tiles by `tools/build_realcloud.py`. Every method receives the same cloudy tile, radar, terrain
and reference cloud mask, and every output passes through the same composite, so differences are
reconstruction only. See the [dataset card](dataset/akash-liss4-cr/README.md) for the layout, the splits
and the leaderboard of all 15 runs.

## Data

| Part | Contents | Size |
|---|---|---|
| Benchmark (`benchmark`, `realcloud`) | 3,008 exact-GT test tiles (cloudy, target, opacity, radar, terrain) and 259 real-cloud tiles | 3.4 GB |
| Curated set (`curated`) | 244,473 distinct tiles from 270 pairs at 53 locations, with opacity, coherence flag and harmonisation | 75.7 GB |
| Extended pool (`pool`) | 2,546,219 distinct tiles that share no acquisition with the test pairs | 0.79 TB |
| Archive | Every raw scene, tile shard, radar and terrain store, run, checkpoint and log | 4.90 TB |

Radar (Sentinel-1 VV/VH γ⁰) and terrain (GLO-30 elevation and hillshade, 20 m) come with every tile.

Each tile is 256 × 256 px of LISS-IV B2/B3/B4 (green, red, NIR), 10-bit, on a 5 m grid. Counts are of
distinct tiles: the working archive stores some pairs under two names and some tiles twice, and
[`ARCHIVE_ACCOUNTING_17Oct.md`](code/ARCHIVE_ACCOUNTING_17Oct.md)
accounts for every byte of it. The benchmark metadata, splits and per-tile scores are in this repository;
every tier is released as Parquet in [`khamirdesai/Akash-LISS4-CR`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR)
(DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073)), and the full archive is
[`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive).

## Models

All 17 checkpoints are in [`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)
as safetensors, with the `akash_cr` loader. Their sources:

| Checkpoint | Use | Where |
|---|---|---|
| FusionNet R44 `stage1_cloud_R44_coarsesar.pt` + DehazeNet2 `stage2_dehaze_cloudguided.pt` | The release cascade (Table 2, *Release*) | archive `05_isro_experiments/experiments/MODELS/` |
| Warm-start `baseline_R35.pt` | Table 2, *Warm-start* | same folder |
| `stage1_cloud_R46_chroma10.pt` | Texture-tuned development checkpoint of Figures 1 and 8 | same folder |
| SEN12MS-CR checkpoints of FusionNet, CloudBridge and the four re-implemented baselines | Table 3; the starting points of the fine-tunes | archive `09_deliverables/main/runs__*__best.pt` |
| Equal-budget LISS-IV fine-tunes of DSen2-CR, GLF-CR, UnCRtainTS, DiffCR and FusionNet | Table 2, middle block | [`liss4_equal_budget/`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/tree/main/liss4_equal_budget) on the Hub; provenance in [`weights/`](weights) |

## Reproducibility

- **Every published tile was checked, not sampled.** [`verify_tiles.py`](code/hf_release/verify_tiles.py) decoded all
  2,790,692 `curated` and `pool` tiles from the Hub and compared them with the archive bit for bit;
  [`verify_archive.py`](code/hf_release/verify_archive.py) downloaded and hashed every byte of the 4.90 TB archive.
  Mismatches: 0.
- **The models reproduce the paper.** [`rescore_release.py`](code/hf_release/rescore_release.py) runs the flagship from
  the Hub on all 3,008 benchmark tiles: 34.9462 dB, equal to the paper, every tile within 0.0005 dB.
- **Every number can be recomputed.** Per-tile scores of every method are in
  [`dataset/akash-liss4-cr/benchmark_scores`](dataset/akash-liss4-cr/benchmark_scores), and Table 2, the leaderboard
  and the figures are rebuilt by the scripts listed in [`code/README.md`](code/README.md).

All camera-ready experiments (benchmark scoring, equal-budget fine-tunes, ablations) ran on CPU; the original models
were trained on GPUs.

## Use with TorchGeo

```python
from torchgeo.datasets import AkashLISS4CR   # or: from code/torchgeo/akash_liss4cr.py until it is merged upstream
ds = AkashLISS4CR("data/akash", split="test", download=True)   # the 3,008-tile benchmark
x = ds[0]   # image, target, mask, sar, dem: float32, 256 x 256
```

## Add your method

Score all 3,008 tiles with `tools/score.py` and open a
[leaderboard issue](https://github.com/khamirdesai/Akash-LISS4-CR/issues/new?template=leaderboard.yml) or a
[discussion on the dataset](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/discussions) with the per-tile
JSON and a link to your paper or code. Bugs and questions go to the
[issues](https://github.com/khamirdesai/Akash-LISS4-CR/issues).

## Poster

<p align="center"><a href="poster/Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf"><img src="poster/poster_preview.jpg" width="520" alt="ICVGIP 2026 poster"></a></p>

<p align="center"><sub>ICVGIP 2026 poster, 48 in × 36 in portrait. <a href="poster/Akash-LISS4-CR_ICVGIP2026_poster_48x36in.pdf">PDF</a> ·
<a href="poster/src/poster.html">HTML source</a></sub></p>

## Licence and attribution

- **Code** in this repository: [MIT](LICENSE).
- **LISS-IV data: Source: NRSC, ISRO/DOS ([www.nrsc.gov.in](https://www.nrsc.gov.in)).** Under the Indian
  Space Policy 2023, ISRO remote-sensing data of 5 m GSD and coarser are free and open (LISS-IV is 5.8 m),
  and the [NRSC terms](https://www.nrsc.gov.in/nrscnew/termsConditions.php) allow non-commercial use and
  derivative products with this attribution and link. The data are therefore for **non-commercial use
  only**; see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Radar and terrain:** contains modified Copernicus Sentinel data (Sentinel-1) and the Copernicus DEM
  GLO-30.

## Citation

If you use the data, a model or the benchmark, please cite both the dataset and the paper. The paper is accepted at
ICVGIP 2026 and will appear in the ACM proceedings; until then, cite it as to appear.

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

## Acknowledgments

We thank the National Remote Sensing Centre (NRSC), ISRO, for the Resourcesat-2/2A LISS-IV data
distributed through Bhoonidhi, and ESA and the Copernicus programme for Sentinel-1 data and the GLO-30
digital elevation model.
