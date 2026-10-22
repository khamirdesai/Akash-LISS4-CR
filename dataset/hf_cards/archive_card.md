---
license: other
license_name: nrsc-non-commercial
license_link: https://www.nrsc.gov.in/nrscnew/termsConditions.php
pretty_name: Akash-LISS4-CR full project archive
viewer: false
tags:
- remote-sensing
- earth-observation
- satellite-imagery
- cloud-removal
- liss-iv
- resourcesat
- sentinel-1
- dem
- archive
---

# Akash-LISS4-CR: the full project archive

[Dataset DOI 10.57967/hf/11073](https://doi.org/10.57967/hf/11073) · [Project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) · [Data portal](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data) · [Citation](#citation)

> **Complete (19 Oct 2026).** All 80,275 files are here, at their original paths. Each was checked against `_mirror/listing.parquet`: every path is present and every size and content hash matches (SHA-256 for LFS files, git blob id for small files).

> **Re-verified byte for byte (19 Oct 2026).** Every distinct content in this repository, 38,735 contents (4.90 TB) at 80,275 paths, was downloaded back anonymously and hashed again: 0 failures. 22,023 were hashed directly by [`verify_archive.py`](https://github.com/khamirdesai/Akash-LISS4-CR/blob/main/code/hf_release/verify_archive.py), and the 16,712 tile shards and radar and terrain stores by [`verify_tiles.py`](https://github.com/khamirdesai/Akash-LISS4-CR/blob/main/code/hf_release/verify_tiles.py), which also compared all 2,790,692 tiles of the `curated` and `pool` configs with them bit for bit. The original's listing, minus the 163 files withheld below, equals this repository's listing exactly.

**Everything behind _Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in
High-Resolution LISS-IV Imagery_ (ICVGIP 2026), exactly as it was produced:**
- raw NRSC LISS-IV scenes;
- every tile shard;
- radar and terrain stores;
- the real-cloud test scenes;
- every training run, checkpoint and log;
- the evaluation outputs.

| | |
|---|---|
| Files | **80,275**, at their original paths |
| Size of all paths | **8.46 TB** |
| Unique content | **4.90 TB**. Identical files are stored once, so a byte-identical copy costs nothing. |
| Source | `Earther/research10-archive`, mirrored file by file, with content hashes checked |

> **Want to train or evaluate?** Start from the curated release instead:
> [**khamirdesai/Akash-LISS4-CR**](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR).
> It holds the benchmark, the real-cloud set, and the `curated` and `pool` configs, each tile listed once and loadable with
> `load_dataset`.
> - Models: [khamirdesai/Akash-LISS4-CR-models](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)
> - Project page: [huggingface.co/spaces/khamirdesai/Akash-LISS4-CR](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR)
> - Code: [GitHub](https://github.com/khamirdesai/Akash-LISS4-CR/tree/main)
>
> This archive is for full provenance, raw scenes and every intermediate run.

## Folder guide

| Folder | Files | Size of paths | Unique content | What it holds |
|---|---|---|---|---|
| `01_liss4_raw/` | 10,718 | 2.947 TB | 1.328 TB | Raw Resourcesat-2/2A LISS-IV scenes as delivered by NRSC (GeoTIFF and the original zips, with metadata), in seven download batches. |
| `02_liss4_patches/` | 56,613 | 4.103 TB | 2.434 TB | Every tile shard: cloudy and clear 256 × 256 tiles, cloud opacity, per-tile scene id, position and pair lists. Organised by batch and by heavy / moderate / light class (platinum / gold / silver). `held_back_batches/` (1.196 TB) is almost entirely byte-identical copies of other shards (1.194 TB in 10,785 of its 16,189 files). |
| `03_liss4_dem/` | 1,547 | 0.115 TB | 0.072 TB | Per-scene terrain stores (elevation and hillshade at 20 m), DEM source tiles and caches. `_superseded_oldsun_BROKEN/` is an earlier, broken version kept for the record. |
| `04_models_and_runs/` | 4,401 | 0.499 TB | 0.480 TB | Every training run: checkpoints, `epochs.jsonl` validation logs, best scores and galleries (`runs/`). Also the curated tile set `r34/patches_v3/` and the radar stores `r34/sar_store/` (Sentinel-1 VV/VH at 20 m). |
| `05_isro_experiments/` | 3,823 | 0.291 TB | 0.263 TB | Experiment code and notebooks, the deployed model files (`experiments/MODELS/`, with its `MANIFEST.md`), and the real-cloud test scenes and their outputs (`test_sets/`). |
| `06_sen12mscr/` | 47 | 0.097 TB | 0.097 TB | Third-party copies: SEN12MS-CR (Ebel et al., CC BY 4.0) as Parquet, and MedMNIST (CC BY 4.0). |
| `07_code/` | 104 | 0.001 TB | 0.001 TB | Code snapshots from the training cluster (`root_scripts/`, `allonet/`, `allonet_libs/`, `bin/`). |
| `08_figures/` | 44 | <0.001 TB | <0.001 TB | Figures. |
| `09_deliverables/` | 97 | 0.003 TB | <0.001 TB | Earlier deliverables, including the SEN12MS-CR benchmark results (`main/results__benchmark.csv`). |
| `10_logs/` | 5 | <0.001 TB | <0.001 TB | Logs of data pulls and the final evaluation. |
| `11_caches/` | 2,851 | 0.402 TB | 0.218 TB | Package and Hugging Face caches from the training cluster. |
| `12_environments/` | 8 | 0.007 TB | 0.007 TB | Packed software environments from the cluster (`.tar.zst`). |
| `_misc/` | 15 | <0.001 TB | <0.001 TB | Notebook checkpoints, training logs and unsorted checkpoints. |
| `_source/` | 1 | | | The source repository's `.gitattributes`. |
| `MANIFEST.json` | 1 | | | Map from the cluster paths to these folders. |
| `_mirror/` | | | | `listing.parquet` (every file: path, size, SHA-256) and `excluded.json` (see below). |

## Download only what you need

```bash
# one batch of raw scenes
hf download khamirdesai/Akash-LISS4-CR-archive --repo-type dataset --include "01_liss4_raw/phase_a/*" --local-dir archive
# every training log and best score, without checkpoints
hf download khamirdesai/Akash-LISS4-CR-archive --repo-type dataset --include "04_models_and_runs/runs/**/*.jsonl" --include "04_models_and_runs/runs/**/*.json" --local-dir archive
# one checkpoint
hf download khamirdesai/Akash-LISS4-CR-archive 05_isro_experiments/experiments/MODELS/stage1_cloud_R44_coarsesar.pt --repo-type dataset --local-dir archive
```

Each file's SHA-256 is in `_mirror/listing.parquet`. A catalogue of all 168 distinct checkpoints, with architecture, parameters, stored scores and links, is in
[khamirdesai/Akash-LISS4-CR-models/catalogue](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/tree/main/catalogue).

## What was left out, and why

163 files (1.60 GB) of the source are not mirrored. `_mirror/excluded.json` lists them, by folder for the caches. None of them is research data.

| Left out | Files | Why |
|---|---|---|
| `_misc/unsorted/rclone.conf.bak` | 1 | live cloud-storage OAuth credentials |
| `11_caches/dot_cache/mozilla/`, `12_environments/mozilla.tar.zst` | 82 | web-browser profile: cache, cookies and saved-password database |
| `11_caches/dot_cache/` (a command-line tool's cache) | 62 | command-line assistant logs, including e-mail and CRM connector logs |
| `12_environments/ipython.tar.zst`, eight `_misc/dotfiles/` shell files | 9 | shell command history and shell configuration |
| `12_environments/vscode_server.tar.zst`, `antigravity_ide_server.tar.zst` | 2 | IDE servers with their local user state |
| `README.md` | 1 | the source repository's placeholder card (this mirror has its own) |
| `_misc/jupyter_logs/jlab.log` | 1 | notebook-server log with an access token |
| `11_caches/hf_cache/xet/logs/` | 5 | transfer-client logs with signed download URLs |

Every other text file in the archive was scanned for credentials, tokens in URLs and signed URLs before upload. So were the members of the other eight environment tarballs; the only matches were library test fixtures.

## Licence and attribution

- **LISS-IV imagery and everything derived from it: Source: NRSC, ISRO/DOS ([www.nrsc.gov.in](https://www.nrsc.gov.in)).**
  - Under the Indian Space Policy 2023, ISRO data of 5 m GSD and coarser are free and open; LISS-IV is 5.8 m.
  - The [NRSC terms](https://www.nrsc.gov.in/nrscnew/termsConditions.php) allow non-commercial use and derivative products, with this attribution and link.
  - **Non-commercial use only.**
- **Radar and terrain:** these contain modified Copernicus Sentinel data and the Copernicus DEM GLO-30.
- **Third-party copies:** SEN12MS-CR and MedMNIST (CC BY 4.0), plus the packages in `11_caches/` and `12_environments/`, keep their own licences.

## Citation

The archive is part of the Akash-LISS4-CR dataset release. If you use it, **please cite the dataset (DOI
[10.57967/hf/11073](https://doi.org/10.57967/hf/11073)) and the paper**. The paper is accepted at ICVGIP 2026 and
will appear in the ACM proceedings; until then, cite it as to appear.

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
