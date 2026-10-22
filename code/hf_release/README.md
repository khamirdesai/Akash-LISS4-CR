# Hugging Face release: how it was built and checked

These scripts built the public release and verified it after upload:

- [`khamirdesai/Akash-LISS4-CR`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR) (dataset)
- [`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models) (models)
- [project page](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR) (its source is `docs/`)

Each script reads the token from `HF_TOKEN`; none is stored anywhere.

| Script | What it does | Result here |
|---|---|---|
| `build_dataset.py` | Writes the `benchmark` (24 Parquet shards) and `realcloud` (2 shards) configs from the scored arrays, storing arrays as `.npy` bytes so dtype and values are exact. Writes `index/curated.parquet` (244,473 distinct tiles: train 166,319, val 62,799, test-pair 15,355) and `index/pool.parquet` (2,546,219 distinct tiles sharing no test acquisition). | |
| `verify_shards.py` | Downloads every published shard anonymously and compares every array with the scored arrays. | `verify_shards.json`: 26 files; 3,008 benchmark and 259 real-cloud rows; 0 mismatches |
| `publish_models.py` | Converts the 17 checkpoints to safetensors, checks each tensor with `torch.equal` against its source, and uploads it with its provenance. | `model_provenance.json`: source path, source SHA-256, file SHA-256, tensor and parameter counts |
| `verify_models.py` | Downloads every checkpoint from the Hub, loads it with `strict=True` through the `akash_cr` loader, and re-scores benchmark tiles 0, 1003, 2006 and 3007. | `verify_models.json`: all 13 benchmarked checkpoints match the paper's per-tile PSNR to four decimals; the other 4 load and run |

The dataset tools `fetch_tiles.py` and `materialize.py` are in
[`dataset/akash-liss4-cr/tools/`](../../dataset/akash-liss4-cr/tools). Two checks were run on them:

- `fetch_tiles.py` reproduces the benchmark's target, radar and terrain exactly from the archive.
- `materialize.py --only realcloud`, run from the Hub, writes arrays and metadata identical to the originals.
