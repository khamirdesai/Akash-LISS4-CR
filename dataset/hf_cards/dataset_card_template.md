---
license: other
license_name: nrsc-non-commercial
license_link: LICENSE.md
pretty_name: Akash-LISS4-CR
language:
- en
task_categories:
- image-to-image
tags:
- remote-sensing
- earth-observation
- satellite-imagery
- cloud-removal
- liss-iv
- resourcesat
- sentinel-1
- sar
- dem
- multimodal
- benchmark
size_categories:
- 1M<n<10M
configs:
- config_name: benchmark
  default: true
  data_files:
  - split: test
    path: data/benchmark/*.parquet
- config_name: realcloud
  data_files:
  - split: test
    path: data/realcloud/*.parquet
- config_name: curated
  data_files:
  - split: train
    path: data/curated/train/*.parquet
  - split: validation
    path: data/curated/validation/*.parquet
  - split: test_pair
    path: data/curated/test_pair/*.parquet
- config_name: pool
  data_files:
  - split: train
    path: data/pool/*.parquet
- config_name: curated_index
  data_files:
  - split: train
    path: index/curated.parquet
- config_name: pool_index
  data_files:
  - split: train
    path: index/pool.parquet
- config_name: archive_manifest
  data_files:
  - split: train
    path: archive/manifest.parquet
---

# Akash-LISS4-CR

**A real, multimodal cloud-removal benchmark for 5.8 m LISS-IV imagery over North-East India**
— *ICVGIP 2026*

[Data portal](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data) ·
[Dataset DOI 10.57967/hf/11073](https://doi.org/10.57967/hf/11073) ·
[Project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) ·
[Code (GitHub)](https://github.com/khamirdesai/Akash-LISS4-CR/tree/main) ·
[Datasheet](DATASHEET.md) ·
[Croissant](croissant.json) ·
[Models: all 168 checkpoints](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) ·
[Full project archive, 4.9 TB](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive)

Akash-LISS4-CR pairs real cloudy Resourcesat-2/2A LISS-IV acquisitions with clear acquisitions of the same
ground, co-located with Sentinel-1 radar and a DEM. Over North-East India a cloudy scene's nearest clear
acquisition is a median of **234 days** away, and only **11%** of cloudy scenes have one within 90 days, so
same-season pairs barely exist. The benchmark therefore scores methods against **exact ground truth**: a real
LISS-IV cloud (radiance *L*, opacity *α*) composited onto a clear tile, `cloudy = (1 − α)·clear + L`, so the clear
tile is a pixel-exact, same-date target.

![Forty benchmark tiles turning from their real-cloud input into their exact clear target](assets/mosaic.gif)

*Forty benchmark tiles from across the test set, each turning from its real-cloud input into its exact clear target,
straight from the `benchmark` config. No model is involved. False colour, R = NIR.*

![Akash-LISS4-CR at a glance](assets/fig_stats.png)

## Dataset Details

### Dataset Description

Akash-LISS4-CR is the first public paired corpus for the LISS-IV sensor. It pairs real cloudy acquisitions with clear
acquisitions of the same ground, adds Sentinel-1 radar and GLO-30 terrain to every tile, and scores methods on a fixed
benchmark with exact, same-date targets.

- **Curated by:** Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar
- **Version:** 1.0, released 19 October 2026 · DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073) · revision `8563a37`
- **Modality:** multispectral satellite imagery (green, red, NIR), SAR backscatter and elevation; no text
- **License:** imagery non-commercial under the NRSC terms; Copernicus attribution for radar and terrain; code MIT ([License and attribution](#license-and-attribution))
- **Paper:** *Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution
  LISS-IV Imagery*, ICVGIP 2026 (ACM), accepted, to appear

| | |
|---|---|
| Sensor | LISS-IV (Resourcesat-2/2A), bands B2/B3/B4 = green / red / NIR, 5.8 m GSD on a 5 m grid, 10-bit |
| Auxiliary | Sentinel-1 VV/VH γ⁰ (dB in [−25, 0] scaled to [0, 1]); GLO-30 elevation + hillshade; both at 20 m |
| Region and time | North-East India, 21.7–29.0 °N, 90.9–95.9 °E; 2012–2026, all twelve months |
| Raw archive | 581 acquisitions at 66 locations (path / row / sub-scene) |
| Curated set | **244,473** distinct tiles of 256 × 256 px from **270** cloudy/clear pairs at **53** locations, **97** clear targets |
| Extended pool | **2,546,219** distinct tiles from 413 pairs at 52 locations, none sharing an acquisition with the test pairs |
| Benchmark | **3,008** exact-ground-truth test tiles from **46** acquisition-disjoint pairs, 9 at locations absent from training |
| Real cloud | 259 genuinely cloudy test tiles from 9 test pairs; 14 cloudy scenes over 8 cities in the real-world set |

### Dataset Sources

- **Repository:** this dataset, plus the [full project archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) (4.90 TB) and the [models](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)
- **Code:** <https://github.com/khamirdesai/Akash-LISS4-CR>
- **Project page:** <https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR>
- **Data portal:** <https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data>

## Uses

### Direct Use

- **Anyone working with LISS-IV.** The first public paired corpus for the sensor: 2,790,692 co-registered 256 px tiles over
  North-East India, 2012–2026, each with Sentinel-1 VV/VH radar and GLO-30 terrain, every tile traceable to its raw scene.
- **Anyone testing a new multimodal architecture.** A fixed benchmark of 3,008 tiles with exact, same-date targets,
  optical, radar and terrain inputs, an acquisition-disjoint split, a floor that reconstructs nothing, and the paper's own
  scorer. Report against the same protocol as every method in the leaderboard below.
- **Pretraining at scale.** `pool` (2,546,219 tiles) shares no acquisition with the test pairs, so a model pretrained on it
  can still be scored fairly on `benchmark`.

**Add your method to the leaderboard:** score all 3,008 tiles with `tools/score.py` and open a
[discussion](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/discussions) with the per-tile JSON and a link to
your paper or code.

### Out-of-Scope Use

- **Commercial use.** The NRSC terms allow non-commercial use only.
- **Training on test tiles.** Training on `benchmark`, `realcloud` or the `test_pair` split of `curated` invalidates a
  benchmark score.
- **Reconstructions as observations.** Filled pixels are estimates. They should not stand in for observed data in
  decisions; the released model marks them in a trust map.
- **Unvalidated regions.** Results are measured over North-East India only.

## Dataset Structure

### Configurations

| Config | Rows | Size | What it is |
|---|---|---|---|
| `benchmark` (default) | 3,008 | 3.25 GB | The fixed exact-GT test set, exactly the arrays the paper scored |
| `realcloud` | 259 | 0.18 GB | Genuinely cloudy test tiles with their harmonised clear partner, for reference-free scoring |
| `curated` | 244,473 | 75.7 GB | The paper's training (166,319) and validation (62,799) tiles, and the test pairs' tiles (15,355), each with radar, terrain, coherence flag, weight and per-band harmonisation. 255 shard files; every tile checked against the archive ([Verification](#verification)). |
| `pool` | 2,546,219 | 0.79 TB | Every distinct extended-pool tile (413 pairs, 52 locations) that shares no acquisition with the test pairs, with radar and terrain. 5,221 shard files; every tile checked against the archive ([Verification](#verification)). |
| `curated_index` | 244,473 | 0.15 MB | Every distinct curated tile and where it lives in the archive (`train` / `val` / `test_pair`) |
| `pool_index` | 2,546,219 | 1.1 MB | Every distinct extended-pool tile free of test acquisitions, and where it lives |

The `curated` and `pool` configs hold the training tiles themselves, as zstd-compressed Parquet with every array stored as
exact `.npy` bytes. Stream them with `load_dataset(..., "curated", split="train", streaming=True)`. Their source is the
complete project archive, mirrored file by file in
[`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) (4.90 TB, complete). The training tiles can also be read straight from the original archive
[`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive). The two index configs
list each **distinct** tile once (the archive stores some pairs under two names and some tiles twice), and
[`tools/fetch_tiles.py`](tools/fetch_tiles.py) reads any selection of them by HTTP range requests, with radar and
terrain cropped exactly as in training. It reproduces the benchmark's ground truth, radar and terrain bit for bit
from the archive.

The `archive_manifest` config lists all 80,275 files of the
[archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) with their sizes and SHA-256, so this
dataset's DOI also fixes the archive's exact content.

### Fields

**`benchmark`** — one row per test tile, `tile_index` 0–3007 (the row order of every per-tile score file):

| Field | Type | Meaning |
|---|---|---|
| `cloudy` | npy float16 [3,256,256] | transplanted-cloud input, [0, 1] (DN / 1023) |
| `target` | npy float16 [3,256,256] | the exact ground truth: the clear tile itself |
| `cloud_opacity` | npy float16 [256,256] | the transplanted cloud's opacity α, the reference cloud mask every method receives |
| `radar` | npy float16 [2,256,256] | Sentinel-1 VV, VH; zeros where the footprint is missing (9.0% of tiles) |
| `terrain` | npy float16 [2,256,256] | elevation (rescaled to [0, 1]) and hillshade from each scene's own sun geometry |
| `regime` | string | `thin`, `ordinary` or `opaque` (about 1,000 tiles each; half the opaque tiles fully opaque) |
| `cloud_class` | string | pair class from the cloudy scene's estimated cover: `heavy` (≥ 30%) or `moderate` (20–30%) |
| `unseen_location`, `city` | bool, string | the 576 tiles of the nine pairs at locations absent from training; city name where applicable |
| `pair_id`, `pair_name`, `location`, `clear_date`, `cloudy_date` | string | the pair (location key + both acquisition dates) |
| `source`, `archive_shard`, `shard_tile`, `y`, `x`, `cloud_seed` | | provenance: where the clear tile lives in the archive, its offset on the 5 m grid, and the transplant seed |
| `cloudy_preview`, `target_preview` | image | false-colour previews (R = NIR) for browsing; not for scoring |

**`realcloud`** — `cloudy` and `clear_partner` (npy uint16 [3,256,256], 10-bit DN), `alpha` (npy float16), `scoring_mask`
(npy uint8: the larger of `alpha` and the reference detector's cloud probability), `harmonisation_gain_bias` (per band),
`cloud_fraction`, `visible_fraction`, pair and provenance fields, previews.

**`curated`, `pool`**:
- `cloudy`, `clear`: npy uint16 [3,256,256], 10-bit DN.
- `alpha`: npy float16 [256,256], cloud opacity.
- `radar`: npy float16 [2,64,64], Sentinel-1 VV, VH at 20 m.
- `terrain`: npy float16 [2,64,64], elevation stored with 1.5 headroom, and hillshade.
- Pair and provenance fields: `index_row` (row in the matching index), `archive_shard`, `shard_tile`, `y`, `x`.
- `curated` also has `split`, `coherent`, `weight` and `harmonisation_gain_bias` [3,2].

`radar` and `terrain` are the exact 20 m crops the training code takes. Training then resizes them to 256 with `cv2.resize`,
divides elevation by 1.5 and clips it to [0, 1], as `tools/loader.py` does. Every row of both configs has been compared
with the archive; see [Verification](#verification).

**`curated_index`, `pool_index`** — `pair_id`, `location`, `clear_date`, `cloudy_date`, `cloud_class`, `split`, `y`, `x`,
`archive_shard`, `shard_tile`, `pair_name`.

### Files

```
data/benchmark/test-*.parquet      data/realcloud/test-*.parquet
data/curated/{train,validation,test_pair}/*.parquet      data/pool/train-*.parquet      index/{curated,pool}.parquet
metadata/test_meta.json            metadata/realcloud_meta.json       metadata/stats.json
metadata/splits/{train,val,test}.json, real_world_cities.json      metadata/benchmark_scores/*.json
tools/score.py  score_real.py  materialize.py  fetch_tiles.py  loader.py
tools/build_testset.py  build_realcloud.py  test_candidates_{curated,pool}.json      (how the benchmark was built)
archive/manifest.parquet           (every archive file: path, bytes, sha256, git_blob)
assets/  (the paper's figures)      LICENSE.md   DATASHEET.md   croissant.json
```

## Quick start

```python
import io, numpy as np
from datasets import load_dataset

ds = load_dataset("khamirdesai/Akash-LISS4-CR", "benchmark", split="test")   # 3,008 tiles, 3.25 GB
# or browse without downloading: load_dataset(..., split="test", streaming=True)
arr = lambda b: np.load(io.BytesIO(b))            # arrays are stored as .npy bytes: dtype and shape travel with them
row = ds[0]
cloudy, target = arr(row["cloudy"]), arr(row["target"])   # float16 [3,256,256] in [0,1], G/R/NIR
alpha = arr(row["cloud_opacity"])                          # float16 [256,256], the reference cloud mask
radar, terrain = arr(row["radar"]), arr(row["terrain"])    # float16 [2,256,256]: VV, VH / elevation, hillshade
print(row["regime"], row["cloud_class"], row["unseen_location"], row["pair_id"])
```

Score a method exactly as the paper does (overall, by regime, by cloud class, unseen locations):

```bash
pip install numpy torch opencv-python pandas pyarrow requests datasets huggingface_hub
hf download khamirdesai/Akash-LISS4-CR --repo-type dataset --include "tools/*" --include "metadata/*" --local-dir akash-liss4-cr
cd akash-liss4-cr
python tools/materialize.py --root akash      # writes akash/test/*.npy and akash/test_realcloud/*.npy (bit-identical)
# needs about 13 GB free: the Hub cache (3.4 GB of Parquet plus its Arrow copy) and 4.6 GB of arrays
python tools/score.py --root akash --pred my_method.npy --name "My method"   # my_method.npy: float [3008,3,256,256]
python tools/score_real.py --root akash --pred my_method_real.npy            # genuine cloud, reference-free
```

Run the released models (weights and a one-call loader in
[`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)):

```python
import torch
from huggingface_hub import snapshot_download
import sys; sys.path.insert(0, snapshot_download("khamirdesai/Akash-LISS4-CR-models", allow_patterns="akash_cr/*"))
from akash_cr import load, reconstruct
net = load("release/stage1_fusionnet_R44")
t = lambda k: torch.from_numpy(arr(row[k]).astype("float32"))[None]
pred = reconstruct(net, t("cloudy"), t("radar"), t("terrain"), t("cloud_opacity")[:, None])   # [1,3,256,256]
```

Fetch training tiles from the archive:

```bash
python tools/fetch_tiles.py --index curated --split train --limit 5000 --aux --out train_5k.npz
python tools/fetch_tiles.py --index pool --cloud-class heavy --limit 20000 --aux --aux-size 256 --out pool_heavy.npz
```

## Benchmark

### Protocol

- **Train and test share no acquisition.** Clear acquisitions are reused across pairs, so a split by pair leaks:
  in a pair-level split, 80.4% of validation tiles have a ground truth that is also a training target, which inflates the
  margin over the floor by 0.85 dB. Train only on `train` (and `pool`) tiles; never on `test_pair` tiles.
- **Identical inputs.** Every method receives the same cloudy tile, radar, terrain and reference cloud mask, and every
  output passes through the same composite (clear pixels keep the input), so scores measure reconstruction only.
- **Read every score against the mean-colour floor** (the target's own mean colour painted over the tile, 33.07 dB).
  A method at or below it predicts colour, not structure.
- **Report intervals over test pairs.** Tiles of one pair are correlated; the paper bootstraps over the 46 distinct pairs.

### Leaderboard (3,008 tiles)

| Method | PSNR | cPSNR | SSIM | SAM ↓ | detail | thin | ordinary | opaque | unseen |
|---|---|---|---|---|---|---|---|---|---|
| Cloudy input | 13.98 | 8.04 | 0.498 | 18.64 | 1.19 | 23.34 | 11.30 | 7.30 | 13.87 |
| *Mean-colour floor* | *33.07* | *33.12* | *0.894* | *4.87* | *0* | *33.03* | *33.18* | *33.02* | *31.58* |
| Inpainting (Telea) | 15.79 | 11.05 | 0.536 | 17.56 | 0.99 | 23.34 | 16.72 | 7.30 | 15.72 |
| DSen2-CR, equal-budget LISS-IV fine-tune | 30.38 | 29.36 | 0.878 | 7.30 | 0.66 | 31.63 | 30.37 | 29.15 | 29.99 |
| GLF-CR, equal-budget LISS-IV fine-tune | 30.71 | 29.88 | 0.881 | 6.91 | 0.55 | 31.70 | 30.98 | 29.46 | 30.30 |
| UnCRtainTS, equal-budget LISS-IV fine-tune | 30.71 | 29.81 | 0.882 | 7.14 | 0.52 | 31.80 | 30.91 | 29.43 | 30.33 |
| DiffCR, equal-budget LISS-IV fine-tune | 29.74 | 28.42 | 0.857 | 8.84 | 0.77 | 31.39 | 29.66 | 28.16 | 29.28 |
| FusionNet (ours), equal-budget LISS-IV fine-tune | 31.20 | 30.68 | 0.890 | 6.07 | 0.51 | 31.90 | 32.09 | 29.61 | 30.87 |
| Our cascade, warm-start | 32.82 | 31.90 | 0.901 | 5.62 | 0.58 | 34.28 | 34.98 | 29.18 | 32.38 |
| **Our cascade, release** | **34.95** | **32.32** | **0.918** | **4.04** | **0.85** | **38.14** | **35.80** | **30.89** | **34.44** |

PSNR at peak 1; cPSNR inside cloud (α > 0.5); *detail* = |∇ŷ|/|∇y|. The four baselines are our re-implementations,
trained on SEN12MS-CR and fine-tuned at one equal LISS-IV budget (not the authors' code or weights). Per-tile scores of
every row, and of the five zero-shot runs, are in [`metadata/benchmark_scores/`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/tree/main/metadata/benchmark_scores). To add a
method, score it with `tools/score.py` and open a discussion on this page with its per-tile JSON.

## Dataset Creation

### Curation Rationale

Cloud removal needs a cloudy input and a clear target of the same ground. Over North-East India the nearest clear pass is a
median of 234 days from a cloudy one, and the two dates misregister by about 600 px, so real temporal pairs cannot give
exact targets. Transplanting real cloud onto clear tiles does, and the `realcloud` config keeps genuine cloud in the test.

### Source Data

#### Data Collection and Processing

1. **Pair the same ground on two dates.** The 581 acquisitions are grouped by location (path, row, sub-scene), and each
   cloudy scene is paired with clear acquisitions of the same footprint.
2. **Transplant real cloud.** A real cloud layer (opacity α and radiance L) is cut from a cloudy acquisition and composited
   onto a clear tile of the same ground: `cloudy = (1 − α)·clear + L`. The clear tile is then an exact, same-date target.
3. **Join radar and terrain.** Sentinel-1 VV/VH and the GLO-30 elevation and hillshade are co-registered to every footprint
   at 20 m.
4. **Split by acquisition, not by pair.** The 46 test pairs share no acquisition with any training tile; 9 of them are at
   locations absent from training.

The full pipeline is in the paper (Section 3) and in `tools/build_testset.py` and `tools/build_realcloud.py`.

#### Who are the source data producers?

- **LISS-IV:** National Remote Sensing Centre (NRSC), ISRO: Resourcesat-2 and Resourcesat-2A, distributed through Bhoonidhi.
- **Radar and terrain:** the European Space Agency and the Copernicus programme (Sentinel-1; Copernicus DEM GLO-30).

### Annotations

There are no human annotations. Targets are the clear acquisitions themselves; `cloud_opacity` is the transplanted layer's α;
`regime` follows from α; `cloud_class` is a pairing estimate from the cloudy scene's quicklook; the `realcloud` scoring
mask also uses the paper's reference cloud detector.

#### Personal and Sensitive Information

None. The imagery is 5.8 m satellite data; no person is identifiable and no personal data is included.

## Verification

Every published tile has been checked, not sampled. The checks read the Hub anonymously, as any user would, and the
scripts are in the code repository
([`verify_tiles.py`](https://github.com/khamirdesai/Akash-LISS4-CR/blob/main/code/hf_release/verify_tiles.py),
[`verify_archive.py`](https://github.com/khamirdesai/Akash-LISS4-CR/blob/main/code/hf_release/verify_archive.py)).

{{VERIFY_TABLE}}

## Bias, Risks, and Limitations

- One region (North-East India); results may not transfer to other climates or land covers.
- Transplanted cloud cannot reveal defects that appear only under real cloud, such as a desaturated fill (−15.6% chroma
  on real cloud, ~0 on transplanted cloud). Use the `realcloud` config and reference-free measures for those.
- Radar for pairs before Sentinel-1 (October 2014) comes from later acquisitions; 9.0% of benchmark tiles have no radar.
- Cloud classes are pairing estimates from a quicklook, not a calibrated cloud product.
- One region's land cover, terrain and monsoon climate, and three VNIR bands (no blue, no SWIR).

### Recommendations

Read every score against the mean-colour floor, report intervals over the 46 test pairs, check real-cloud behaviour on
`realcloud`, and validate before using a model outside North-East India.

## Versions and maintenance

| Version | Date | DOI | Revision | Changes |
|---|---|---|---|---|
| 1.0 | 19 Oct 2026 | [10.57967/hf/11073](https://doi.org/10.57967/hf/11073) | `8563a37` | First release: `benchmark`, `realcloud`, `curated`, `pool`, indexes, scorer and tools |

Commits after `8563a37` change the documentation and add the datasheet, the Croissant file and the archive manifest; the
data files are unchanged. The authors maintain the dataset. Corrections are released as new versions with a row in this
table; every earlier revision stays available by its commit, and the repository cannot be deleted while it carries a DOI.

## License and attribution

**LISS-IV imagery: Source: NRSC, ISRO/DOS ([www.nrsc.gov.in](https://www.nrsc.gov.in)).** Under the Indian Space Policy
2023, ISRO data of 5 m GSD and coarser are free and open (LISS-IV is 5.8 m), and the
[NRSC terms](https://www.nrsc.gov.in/nrscnew/termsConditions.php) allow non-commercial use and derivative products with this
attribution and link. **This dataset is for non-commercial use only**; see [LICENSE.md](LICENSE.md). Radar and terrain
contain modified Copernicus Sentinel data and the Copernicus DEM GLO-30.

## Citation

If you use the data, a model or the benchmark, **please cite both the dataset (DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073)) and the paper**. The paper is accepted at ICVGIP 2026 and will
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

APA:

> Desai, K., Rathod, D., Tejot, H., Chouhan, A., Lyngdoh, R. B., & Kumar, P. (2026). *Akash-LISS4-CR: A multimodal
> LISS-IV cloud-removal dataset and benchmark* (Version 1.0) [Data set]. Hugging Face. https://doi.org/10.57967/hf/11073
>
> Desai, K., Rathod, D., Tejot, H., Chouhan, A., Lyngdoh, R. B., Kumar, P., & Mehta, M. (2026). Akash-LISS4-CR: A
> multimodal benchmark and reconstruction cascade for cloud removal in high-resolution LISS-IV imagery. In *Proceedings
> of the 17th Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)*. ACM. To appear.

## More Information

- [`DATASHEET.md`](DATASHEET.md): answers to the *Datasheets for Datasets* questions (Gebru et al., 2021).
- [`croissant.json`](croissant.json): Croissant metadata with the Responsible AI fields. The Hub also serves its own
  generated Croissant at `https://huggingface.co/api/datasets/khamirdesai/Akash-LISS4-CR/croissant`.

## Dataset Card Authors

Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar.

## Dataset Card Contact

Open a [discussion](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/discussions) or a
[GitHub issue](https://github.com/khamirdesai/Akash-LISS4-CR/issues). Author emails are on the first page of the paper.
