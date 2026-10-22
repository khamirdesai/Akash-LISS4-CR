# Akash-LISS4-CR

**A real, multimodal cloud-removal dataset for 5.8 m LISS-IV imagery over North-East India**

> **Released on Hugging Face:** [`khamirdesai/Akash-LISS4-CR`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR)
> (benchmark and real-cloud sets as Parquet, distinct-tile indexes, tools) ·
> [models](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) ·
> [project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR). This folder is the
> package those were built from.

Akash-LISS4-CR pairs real cloudy Resourcesat-2/2A LISS-IV acquisitions with clear acquisitions of
the same ground, co-located with Sentinel-1 radar and terrain. It is built for a region where clear
skies are rare: over North-East India the nearest clear revisit to a cloudy scene is a median of
**234 days** away, and only **11%** of cloudy scenes have one within 90 days. Same-season pairing,
as used for Sentinel-2 benchmarks, is not available here, so the benchmark scores methods against
**exact ground truth**: real LISS-IV cloud transplanted onto clear LISS-IV tiles.

Source imagery: NRSC, ISRO/DOS (Bhoonidhi). See *License and attribution*.

## At a glance

| | |
|---|---|
| Sensor | LISS-IV (Resourcesat-2/2A), bands B2/B3/B4 = green / red / NIR, 5.8 m GSD, delivered on a 5.0 m grid |
| Auxiliary | Sentinel-1 VV, VH (γ⁰, dB in [−25, 0] scaled to [0, 1]); DEM elevation + hillshade |
| Region | North-East India, 21.7–29.0 °N, 90.9–95.9 °E |
| Time span | 2012–2026, all twelve months |
| Raw archive | 581 acquisitions at 66 locations (path / row / sub-scene) |
| Curated paired set | **244,473** distinct tiles of 256 × 256 px from **270** cloudy/clear pairs at **53** locations, **97** clear targets (the archive lists 249,734 tiles under 287 pair names: 15 pairs are stored under two or three names and 5,261 tiles twice) |
| Cloud classes | heavy (cloudy scene ≥ 30% cover) 107,193 · moderate (20–30%) 73,819 · light (15–20%) 63,461 distinct tiles |
| Extended pool | 2.55M distinct tiles that share no acquisition with the test pairs, same fields (the full pairing pool holds 2.84M distinct tiles; it lists 3.16M, with 320,909 repeats) |
| Benchmark | fixed exact-ground-truth test set: 47 pair entries × 64 tiles = **3,008** tiles, from **46** distinct acquisition-disjoint pairs (one pair is stored twice, so its 64 targets recur under different clouds) |
| Real-world set | 14 genuinely cloudy scenes over 8 cities (Agartala, Aizawl, Dispur, Gangtok, Imphal, Itanagar, Kohima, Shillong) |

Cloud classes come from a quicklook cloud estimate used to sort scenes into pairs; they describe
the pair, not a calibrated per-pixel cloud product. Per-pixel cloud opacity is provided as `alpha`.

## What a sample contains

Each curated tile carries:

| field | type | meaning |
|---|---|---|
| `cloudy` | uint16 [3,256,256] | real cloudy LISS-IV tile, 10-bit DN (divide by 1023) |
| `clear` | uint16 [3,256,256] | clear tile of the same ground from another date |
| `alpha` | float16 [256,256] | cloud opacity of the cloudy tile, [0, 1] |
| `hab` | float16 [3,2] | per-band (gain, bias) harmonising the clear partner into the cloudy date's radiometry |
| `coh`, `w` | uint8 | cross-date coherence flag and sampling weight from quality control |
| `sid`, `yx` | str, int32[2] | source pair id and the tile's offset on the 5 m grid |
| radar, terrain | float [2,256,256] each | cropped from `aux/sar`, `aux/dem` at (`sid`, `yx`) by `tools/loader.py` |

Cross-date pairs differ in phenology and atmosphere, and raw Level-1 pairs can be misregistered by
hundreds of pixels in hilly terrain. The `coh` flag marks tiles whose cross-date alignment passed
quality control; use it before treating a clear partner as a pixel target.

`alpha` misses some grey or shadowed cloud (visible on inspection of real cloudy tiles), and `coh`
is computed on the pixels `alpha` marks clear, so a coherence-flagged tile can still hold cloud
the mask does not show. Even on coherence-flagged real-cloud test tiles, the aligned, harmonised
clear partner agrees with the pixels `alpha` marks visible at a median of only 19.7 dB PSNR.
Score real cloud with reference-free measures (`tools/`), and use the exact-target benchmark for
pixel scores.

## Splits

| split | pairs | tiles | definition |
|---|---|---|---|
| train | 228 | 166,319 | the curated training pairs (240 pair names) |
| val | 32 | 62,799 | curated validation pairs (35 pair names) |
| **test** | **46** | 285,245 in the archive (3,008 in the fixed benchmark) | pairs whose clear **and** cloudy acquisitions never occur in train (47 pair names) |
| ↳ unseen location | 9 | | test pairs at locations absent from train |

The test split is **acquisition-disjoint** from training: no image that a test tile is built from,
and in particular no ground-truth image, appears in a training pair. This matters because the
pairing pipeline reuses one clear acquisition as the target for several cloudy dates; a split by
pair alone would let a test target appear in training. Of the original validation tiles, 80.4%
(distinct tiles) had a clear target that was also a training target. On the disjoint test set the margin of trained
models over the mean-colour floor is about 0.85 dB lower than on those leaked tiles.

Most test locations are also imaged in training on other dates (a temporal hold-out); the 9
unseen-location pairs are reported separately. Splits are listed per pair in `splits/*.json`.

## The benchmark

`test/` holds the fixed benchmark: for each of the 47 test pair entries (46 distinct pairs), 64 tiles spread evenly over the
pair, quality-checked (no-data and residual bright cloud rejected), each with one real LISS-IV cloud
from a bank of 1,427 distinct transplant sources (1,535 entries) composited onto the clear tile:
`cloudy = (1 − α)·clear + L`, with cloud radiance `L` and opacity `α` taken from a real cloud.
Regimes rotate over tiles: thin veil, ordinary cloud, opaque cloud (half fully opaque, α = 1).
The test set is 85% heavy-class and 15% moderate-class pairs.

Every method receives the same cloudy tile, radar, terrain and **reference cloud mask**, and is
scored after the same composite (clear pixels keep the input), so scores measure reconstruction.
`cloudmask` is the transplanted cloud's opacity α in [0, 1]; thin-regime tiles stay below
α = 0.45, opaque tiles cover the whole tile. Metrics, per tile: PSNR over the tile and inside
cloud (cPSNR, α > 0.5; undefined on thin tiles), SSIM, SAM, NDVI error in cloud, and a
detail ratio |∇ŷ|/|∇y| (1.0 is ideal; a flat fill scores 0). Always report the
**mean-colour floor** (the target's own mean colour painted over the tile) next to any result: a
method below it is predicting colour, not structure.

```
python tools/score.py --root . --pred my_method.npy --name "My method"
```

**Blind entries.** The reference mask isolates reconstruction. A method may also run *blind*, with
its own cloud detection, and is then scored the same way but reported as blind. `cloudmask` is the
true opacity, so a detector can also be scored on its own (precision, recall and IoU of opacity
above 0.5). Run blind with its own detector and full cascade, the released cascade scores 24.2 dB on
the fixed 512-tile subset, against 35.1 dB with the reference mask: detection, not reconstruction,
is its largest error.

## Real cloud

`test_realcloud/` holds 259 genuinely cloudy tiles from 9 test pairs whose cross-date alignment
passed quality control, each with the clear partner of the same ground (`clear_u16`; the per-band
`hab` in the metadata harmonises it into the cloudy date) and the cloud mask used for scoring (`mask`, uint8: the larger of
`alpha` and the reference detector's cloud probability). Real cloud has no exact target, so
`tools/score_real.py` scores a method with reference-free measures: the seam ratio at the mask
boundary and the chroma of the fill relative to the surrounding ground. The scene list of the
14-scene real-world set is in `splits/real_world_cities.json`.

```
python tools/build_realcloud.py --root .          # tile arrays from curated/val
python tools/score_real.py --root . --pred my_method_real.npy --name "My method"
```

## Leaderboard (fixed benchmark, 3,008 tiles)

| method | PSNR | cPSNR | SSIM | SAM | detail | thin | ordinary | opaque | unseen loc. |
|---|---|---|---|---|---|---|---|---|---|
| Cloudy input | 13.98 | 8.04 | 0.498 | 18.64 | 1.19 | 23.34 | 11.30 | 7.30 | 13.87 |
| Mean-colour floor | 33.07 | 33.12 | 0.894 | 4.87 | 0.00 | 33.03 | 33.18 | 33.02 | 31.58 |
| Inpainting (Telea) | 15.79 | 11.05 | 0.536 | 17.56 | 0.99 | 23.34 | 16.72 | 7.30 | 15.72 |
| DSen2-CR, SEN12MS-CR checkpoint, zero-shot | 26.11 | 24.41 | 0.828 | 11.40 | 0.78 | 28.48 | 25.34 | 24.52 | 26.22 |
| GLF-CR, SEN12MS-CR checkpoint, zero-shot | 28.41 | 27.64 | 0.849 | 8.99 | 0.69 | 29.36 | 28.67 | 27.20 | 27.96 |
| UnCRtainTS, SEN12MS-CR checkpoint, zero-shot | 26.22 | 24.96 | 0.829 | 9.39 | 0.72 | 27.82 | 25.72 | 25.12 | 25.83 |
| DiffCR, SEN12MS-CR checkpoint, zero-shot | 27.51 | 26.39 | 0.815 | 10.53 | 0.80 | 28.97 | 28.13 | 25.42 | 27.51 |
| FusionNet (ours), SEN12MS-CR checkpoint, zero-shot | 25.37 | 23.42 | 0.772 | 16.12 | 1.00 | 28.44 | 25.11 | 22.55 | 24.92 |
| DSen2-CR, equal-budget LISS-IV fine-tune | 30.38 | 29.36 | 0.878 | 7.30 | 0.66 | 31.63 | 30.37 | 29.15 | 29.99 |
| GLF-CR, equal-budget LISS-IV fine-tune | 30.71 | 29.88 | 0.881 | 6.91 | 0.55 | 31.70 | 30.98 | 29.46 | 30.30 |
| UnCRtainTS, equal-budget LISS-IV fine-tune | 30.71 | 29.81 | 0.882 | 7.14 | 0.52 | 31.80 | 30.91 | 29.43 | 30.33 |
| DiffCR, equal-budget LISS-IV fine-tune | 29.74 | 28.42 | 0.857 | 8.84 | 0.77 | 31.39 | 29.66 | 28.16 | 29.28 |
| FusionNet (ours), equal-budget LISS-IV fine-tune | 31.20 | 30.68 | 0.890 | 6.07 | 0.51 | 31.90 | 32.09 | 29.61 | 30.87 |
| Our cascade, warm-start | 32.82 | 31.90 | 0.901 | 5.62 | 0.58 | 34.28 | 34.98 | 29.18 | 32.38 |
| Our cascade, release | 34.95 | 32.32 | 0.918 | 4.04 | 0.85 | 38.14 | 35.80 | 30.89 | 34.44 |

Equal-budget fine-tunes start from each method's SEN12MS-CR checkpoint and get the same LISS-IV training tiles, transplant generator, 1,000 iterations, batch, crop, optimiser and schedule, each with its own loss.

Regime columns are PSNR. Under opaque cloud no method yet reaches the mean-colour floor; that is the open problem. Per-tile scores are in `benchmark_scores/`.

## Layout

```
curated/{train,val}/<shard>_{cloudy,clear,alpha,hab,coh,w,sid,yx}.npy
pool/<batch>/<class>/pairs_{train,val}/<shard>_{cloudy,clear,alpha,sid,yx}.npy
aux/sar/<pair>.npy   aux/dem/<pair>.npy
test/{cloudy,target,cloudmask,sar,dem}.npy  test/meta.json
test_realcloud/{cloudy_u16,clear_u16,mask}.npy  test_realcloud/meta.json
splits/{train,val,test}.json  splits/real_world_cities.json
tools/loader.py  tools/score.py  tools/score_real.py  tools/build_testset.py  tools/build_realcloud.py
tools/test_candidates_*.json
```

`test/meta.json` has one record per benchmark tile: `pair`, `location`, `cloud_class`
(heavy / moderate), `regime` (thin / ordinary / opaque), `unseen_location`, `city`, and the
provenance of the tile (`source_shard`, `source_tile`, `cloud_seed`). `tools/build_testset.py`
regenerates the arrays bit-for-bit from the archive and the reference code.

## Limitations

- One region (North-East India). Results may not transfer to other climates or land covers.
- The benchmark uses transplanted real cloud. It cannot see defects that only appear under real
  cloud, such as a desaturated fill (measured at −15.6% chroma on real cloud versus ~0 on
  transplanted cloud). Use the real-world set and reference-free measures for those.
- Radar for 51 pairs (7%) whose optical dates precede Sentinel-1 (October 2014) comes from later
  acquisitions and is not contemporaneous.
- Cloud classes are pairing estimates, not a calibrated cloud product.

## License and attribution

**LISS-IV imagery: Source: NRSC, ISRO/DOS ([www.nrsc.gov.in](https://www.nrsc.gov.in)).** Under the Indian Space Policy
2023, ISRO remote-sensing data of 5 m GSD and coarser are free and open; LISS-IV is 5.8 m. The NRSC terms and conditions
(https://www.nrsc.gov.in/nrscnew/termsConditions.php) allow non-commercial use with this attribution and a link to
www.nrsc.gov.in, and allow value-added products and derivative works; the data remain the property of NRSC, ISRO, and
users indemnify NRSC for claims arising from their use. **The LISS-IV data in this dataset are therefore for
non-commercial use only**, and every reuse must keep the attribution and link.

Radar and terrain: contains modified Copernicus Sentinel data (Sentinel-1), and the Copernicus DEM GLO-30 (© DLR e.V.
2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA).

Code: released separately under an open-source licence (see the code repository).
