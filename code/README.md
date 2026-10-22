# Code: benchmark, fine-tuning, evaluation and audit

These are the scripts that produced the camera-ready's LISS-IV numbers, with their result files. They run
on CPU.

To run the released models without the archive, use the `akash_cr` loader in
[`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models); its
`reconstruct()` is `benchmark.py`'s forward pass.

## Setup

The scripts import the reference implementation (FusionNet, the cascade, the re-implemented baselines,
the exact-GT generator and the metric code) from the project archive on Hugging Face,
[`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive). They expect a
working folder holding this directory's scripts and a partial copy of the archive in `hfdl/`:

```python
from huggingface_hub import snapshot_download
snapshot_download("khamirdesai/Akash-LISS4-CR-archive", repo_type="dataset", local_dir="hfdl",
                  allow_patterns=["05_isro_experiments/experiments/*.py", "05_isro_experiments/experiments/MODELS/*",
                                  "09_deliverables/main/*", "07_code/root_scripts/*",
                                  "04_models_and_runs/r34/sar_store/*", "03_liss4_dem/dem_store/*",
                                  "03_liss4_dem/cache/chhaya_*.npy"])
```

The benchmark arrays (`testset/`) are built by `dataset/akash-liss4-cr/tools/build_testset.py`.

## Scripts

| Script | What it does | Output here |
|---|---|---|
| `benchmark.py` | Scores every method on the 3,008-tile benchmark, per tile, with identical inputs and composite | per-tile scores in `dataset/akash-liss4-cr/benchmark_scores/`, `bench_summary.json` |
| `ft_dump.py`, `ft_prep.py`, `finetune_pre.py` | The equal-budget LISS-IV fine-tunes (one pre-drawn sample stream, 1,000 iterations, each model's own loss) | `ft_runs/*.json`, weights in `weights/liss4_equal_budget/` |
| `clean_eval.py` | The leak table: validation tiles whose target was a training target against clean ones | `clean_eval.json` |
| `map_eval.py`, `map_eval2.py` | Accuracy of the deployed cloud map and trust map | `map_eval.json`, `map_eval2.json` |
| `real_eval.py` | Scores on genuine cloud against harmonised cross-date references | |
| `black_eval.py`, `blur_check3.py` | Crushed-black pixels; blurred and flat copies of the target as a PSNR sanity check | `black_*.json`, `blur_check3.json` |
| `make_main_table2.py`, `make_leaderboard.py`, `make_stats.py`, `make_fig_opacity_distinct.py` | Table 2, the leaderboard, Figure 2 and Figure 6 | |
| `cascade_tile.py`, `cascade_deploy.py` | The cascade figure's panels and a deployment run | |
| `audit/` | `audit_v1_claims.py` checks every claim of the paper (125 claims, 0 failures) and writes `claims.json`; `make_audit_pdf.py` renders the report; `make_changes_highlighted.sh` builds the highlighted-changes PDF | |
| `hf_release/` | Builds the Hugging Face dataset and model release and verifies both after upload (every shard bit-identical; every checkpoint re-scored to four decimals) | see `hf_release/README.md` |
| `dedup/` | Distinct-count checks: tile positions, pixel comparison of repeats, intervals over distinct pairs | see `dedup/README.md` |

`ARCHIVE_ACCOUNTING_17Oct.md` accounts for every byte of the project archive (8.47 TB, 4.90 TB unique).
