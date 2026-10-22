"""Write the benchmark and real-cloud sets as plain .npy arrays, the layout tools/score.py and tools/score_real.py read.

    python tools/materialize.py --root akash_liss4cr            # both sets (about 4.5 GB)
    python tools/materialize.py --root akash_liss4cr --only benchmark

Produces
  <root>/test/{cloudy,target,cloudmask,sar,dem}.npy + meta.json          3,008 tiles, row i = tile_index i
  <root>/test_realcloud/{cloudy_u16,clear_u16,alpha,mask}.npy + meta.json  259 tiles
The arrays are bit-identical to the ones the paper scored. Requires: numpy, datasets, huggingface_hub."""
import argparse, io, json, os
import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO = "khamirdesai/Akash-LISS4-CR"
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--only", choices=["benchmark", "realcloud"])
a = ap.parse_args()
dec = lambda b: np.load(io.BytesIO(b), allow_pickle=False)


def write(config, sub, columns, meta_file):
    ds = load_dataset(REPO, config, split="test").sort("tile_index")
    out = os.path.join(a.root, sub); os.makedirs(out, exist_ok=True)
    first = ds[0]; arrs = {}
    for col, name in columns:
        x0 = dec(first[col]); arrs[name] = np.lib.format.open_memmap(f"{out}/{name}.npy", "w+", x0.dtype, (len(ds),) + x0.shape)
    for i, r in enumerate(ds.select_columns([c for c, _ in columns] + ["tile_index"])):
        assert r["tile_index"] == i
        for col, name in columns: arrs[name][i] = dec(r[col])
    for m in arrs.values(): m.flush()
    meta = json.load(open(hf_hub_download(REPO, f"metadata/{meta_file}", repo_type="dataset")))
    json.dump(meta, open(f"{out}/meta.json", "w"))
    print(f"wrote {out}: {len(ds)} tiles, " + ", ".join(f"{n} {arrs[n].dtype}{list(arrs[n].shape)}" for n in arrs))


if a.only in (None, "benchmark"):
    write("benchmark", "test", [("cloudy", "cloudy"), ("target", "target"), ("cloud_opacity", "cloudmask"), ("radar", "sar"), ("terrain", "dem")],
          "test_meta.json")
if a.only in (None, "realcloud"):
    write("realcloud", "test_realcloud", [("cloudy", "cloudy_u16"), ("clear_partner", "clear_u16"), ("alpha", "alpha"), ("scoring_mask", "mask")],
          "realcloud_meta.json")
