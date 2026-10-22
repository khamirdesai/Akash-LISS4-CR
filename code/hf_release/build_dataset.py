"""Build the Akash-LISS4-CR Hugging Face dataset shards (Parquet) and upload them one at a time.

Configs written here:
  benchmark  data/benchmark/test-*.parquet  3,008 exact-ground-truth test tiles, exactly the arrays the paper scored
  realcloud  data/realcloud/test-*.parquet  259 genuinely cloudy test tiles with a harmonised clear partner
  curated    index/curated.parquet          244,473 distinct curated tiles: where each one lives in the archive
  pool       index/pool.parquet             2,546,219 distinct extended-pool tiles that share no test acquisition

Arrays are stored as .npy bytes (dtype and shape travel with them; decode with numpy.load(io.BytesIO(b))), so the
values are bit-identical to the ones scored. Each tile also carries false-colour previews (R = NIR) for the viewer.
usage: HF_TOKEN=... python3 -I build_dataset.py <scratchpad> [benchmark] [realcloud] [index]"""
import io, json, os, re, sys, collections
import numpy as np
from PIL import Image
import datasets
from datasets import Features, Value, Image as HFImage, Sequence
from huggingface_hub import HfApi

S = sys.argv[1]; WHAT = set(sys.argv[2:]) or {"benchmark", "realcloud", "index"}
REPO = "khamirdesai/Akash-LISS4-CR"; api = HfApi(token=os.environ["HF_TOKEN"])
P = f"{S}/dspkg/akash-liss4-cr"; OUT = f"{S}/hfrel/shards"; os.makedirs(OUT, exist_ok=True)
RX = re.compile(r'(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})')
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
iso = lambda d: f"{d[5:9]}-{MON[d[2:5]]:02d}-{d[:2]}"
CLASS = {"PLATINUM": "heavy", "GOLD": "moderate", "SILVER": "light"}


def npy(a):
    b = io.BytesIO(); np.save(b, np.ascontiguousarray(a), allow_pickle=False); return b.getvalue()


def stretch(ref):
    """Per-band 2-98 percentile stretch of a [3,H,W] tile (any scale)."""
    r = np.asarray(ref, np.float32); lo = np.percentile(r, 2, axis=(1, 2)); hi = np.percentile(r, 98, axis=(1, 2))
    return lo, np.maximum(hi - lo, 1e-6)


def preview(x, st):
    lo, sp = st; x = np.asarray(x, np.float32)
    v = np.clip((x - lo[:, None, None]) / sp[:, None, None], 0, 1)
    rgb = np.stack([v[2], v[1], v[0]], -1)                 # false colour: R = NIR, G = red, B = green
    b = io.BytesIO(); Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(b, "JPEG", quality=88); return {"bytes": b.getvalue(), "path": None}


def pair_fields(name):
    loc, dclear, dcloudy = RX.search(name).groups()
    return {"pair_id": f"{loc}|{dclear}|{dcloudy}", "location": loc, "clear_date": iso(dclear), "cloudy_date": iso(dcloudy)}


def shard_paths():
    """archive shard prefix and its position file, keyed by shard basename (curated: prefer validation shards)"""
    m = {}
    for lst, dl in ((f"{S}/yxdl/list.txt", f"{S}/yxdl"), (f"{S}/yxdl3/list.txt", f"{S}/yxdl3")):
        for i, p in enumerate(open(lst).read().split(), 1):
            pre = p[:-len("_yx.npy")]; base = os.path.basename(pre)
            if base in m and "/pairs_val/" not in pre: continue
            m[base] = (pre, f"{dl}/{i}.npy")
    return m


DRY = os.environ.get("DRY") == "1"


def upload(table_rows, features, path_in_repo, msg):
    cols = table_rows if isinstance(table_rows, dict) else {k: [r[k] for r in table_rows] for k in features}
    ds = datasets.Dataset.from_dict(cols, features=features)
    local = f"{OUT}/{os.path.basename(path_in_repo)}"; ds.to_parquet(local); sz = os.path.getsize(local)
    if DRY: print("DRY: kept", local); return sz
    api.upload_file(path_or_fileobj=local, path_in_repo=path_in_repo, repo_id=REPO, repo_type="dataset", commit_message=msg)
    os.remove(local); return sz


ARR = Value("binary")
if "benchmark" in WHAT:
    meta = json.load(open(f"{P}/test/meta.json")); T = f"{S}/testset"
    A = {k: np.load(f"{T}/{k}.npy", mmap_mode="r") for k in ("cloudy", "target", "cloudmask", "sar", "dem")}
    assert all(len(a) == len(meta) == 3008 for a in A.values())
    SP = shard_paths(); yxc = {}
    F = Features({"tile_index": Value("int32"), "pair_name": Value("string"), "pair_id": Value("string"), "location": Value("string"),
                  "clear_date": Value("string"), "cloudy_date": Value("string"), "cloud_class": Value("string"), "regime": Value("string"),
                  "unseen_location": Value("bool"), "city": Value("string"), "cloud_seed": Value("int32"), "source": Value("string"),
                  "archive_shard": Value("string"), "shard_tile": Value("int32"), "y": Value("int32"), "x": Value("int32"),
                  "cloudy": ARR, "target": ARR, "cloud_opacity": ARR, "radar": ARR, "terrain": ARR,
                  "cloudy_preview": HFImage(), "target_preview": HFImage()})
    N = 128; nsh = (len(meta) + N - 1) // N; tot = 0
    for s in (range(1) if DRY else range(nsh)):
        rows = []
        for i in range(s * N, min((s + 1) * N, len(meta))):
            m = meta[i]; pre, yxf = SP[m["source_shard"]]
            if yxf not in yxc: yxc[yxf] = np.load(yxf)
            y, x = (int(v) for v in yxc[yxf][m["source_tile"]])
            st = stretch(A["target"][i])
            rows.append({"tile_index": i, "pair_name": m["pair"], **pair_fields(m["pair"]), "cloud_class": m["cloud_class"],
                         "regime": m["regime"], "unseen_location": bool(m["unseen_location"]), "city": m["city"],
                         "cloud_seed": int(m["cloud_seed"]), "source": "curated" if pre.startswith("04_models_and_runs/r34/patches_v3") else "pool",
                         "archive_shard": pre, "shard_tile": int(m["source_tile"]), "y": y, "x": x,
                         "cloudy": npy(A["cloudy"][i]), "target": npy(A["target"][i]), "cloud_opacity": npy(A["cloudmask"][i]),
                         "radar": npy(A["sar"][i]), "terrain": npy(A["dem"][i]),
                         "cloudy_preview": preview(A["cloudy"][i], st), "target_preview": preview(A["target"][i], st)})
        tot += upload(rows, F, f"data/benchmark/test-{s:05d}-of-{nsh:05d}.parquet", f"benchmark: shard {s + 1} of {nsh}")
        print(f"benchmark shard {s + 1}/{nsh} uploaded; {tot / 1e9:.2f} GB so far", flush=True)

if "realcloud" in WHAT:
    rm = json.load(open(f"{S}/realset/meta.json")); dm = json.load(open(f"{P}/test_realcloud/meta.json"))
    assert len(rm) == len(dm) == 259 and all(a["pair"] == b["pair"] and list(a["yx"]) == list(b["yx"]) for a, b in zip(rm, dm))
    cl = np.load(f"{S}/realset/cloudy_u16.npy", mmap_mode="r"); cr = np.load(f"{S}/realset/clear_u16.npy", mmap_mode="r")
    al = np.load(f"{S}/realset/alpha.npy", mmap_mode="r"); mk = np.load(f"{P}/test_realcloud/mask.npy", mmap_mode="r")
    SP = shard_paths()
    F = Features({"tile_index": Value("int32"), "pair_name": Value("string"), "pair_id": Value("string"), "location": Value("string"),
                  "clear_date": Value("string"), "cloudy_date": Value("string"), "archive_shard": Value("string"), "shard_tile": Value("int32"),
                  "y": Value("int32"), "x": Value("int32"), "cloud_fraction": Value("float32"), "visible_fraction": Value("float32"),
                  "harmonisation_gain_bias": Sequence(Sequence(Value("float32"))),
                  "cloudy": ARR, "clear_partner": ARR, "alpha": ARR, "scoring_mask": ARR,
                  "cloudy_preview": HFImage(), "clear_partner_preview": HFImage()})
    N = 130; nsh = 2
    for s in range(nsh):
        rows = []
        for i in range(s * N, min((s + 1) * N, 259)):
            d = dm[i]; st = stretch(cl[i])
            rows.append({"tile_index": i, "pair_name": d["pair"], **pair_fields(d["pair"]), "archive_shard": SP[d["source_shard"]][0],
                         "shard_tile": int(d["source_tile"]), "y": int(d["yx"][0]), "x": int(d["yx"][1]),
                         "cloud_fraction": float(d["cloud_frac"]), "visible_fraction": float(d["visible_frac"]),
                         "harmonisation_gain_bias": [[float(v) for v in r] for r in d["hab"]],
                         "cloudy": npy(cl[i]), "clear_partner": npy(cr[i]), "alpha": npy(al[i]), "scoring_mask": npy(mk[i]),
                         "cloudy_preview": preview(cl[i], st), "clear_partner_preview": preview(cr[i], stretch(cr[i]))})
        sz = upload(rows, F, f"data/realcloud/test-{s:05d}-of-{nsh:05d}.parquet", f"realcloud: shard {s + 1} of {nsh}")
        print(f"realcloud shard {s + 1}/{nsh} uploaded ({sz / 1e6:.0f} MB)", flush=True)

if "index" in WHAT:
    test = json.load(open(f"{P}/splits/test.json")); tkeys = {RX.search(p["pair"]).groups() for p in test}
    tacq = {(k[0], d) for k in tkeys for d in k[1:]}

    def walk(lst, dl):
        for i, p in enumerate(open(lst).read().split(), 1):
            pre = p[:-len("_yx.npy")]; names = json.load(open(f"{S}/hfdl/{pre}_meta.json")); yx = np.load(f"{dl}/{i}.npy")
            for t, (n, (y, x)) in enumerate(zip(names, yx.tolist())): yield pre, t, n, int(y), int(x)
    F = Features({"pair_id": Value("string"), "location": Value("string"), "clear_date": Value("string"), "cloudy_date": Value("string"),
                  "cloud_class": Value("string"), "split": Value("string"), "y": Value("int32"), "x": Value("int32"),
                  "archive_shard": Value("string"), "shard_tile": Value("int32"), "pair_name": Value("string")})
    for name, lst, dl in (("curated", f"{S}/yxdl3/list.txt", f"{S}/yxdl3"), ("pool", f"{S}/yxdl/list.txt", f"{S}/yxdl")):
        seen = set(); cols = {k: [] for k in F}; pf = {}
        order = sorted(walk(lst, dl), key=lambda r: ("/pairs_val/" in r[0], r[0], r[1])) if name == "curated" else walk(lst, dl)
        for pre, t, n, y, x in order:
            k = RX.search(n).groups()
            if (k, y, x) in seen: continue
            if name == "pool" and ((k[0], k[1]) in tacq or (k[0], k[2]) in tacq): continue
            seen.add((k, y, x))
            if n not in pf: pf[n] = pair_fields(n)
            split = "pool" if name == "pool" else ("test_pair" if k in tkeys else ("train" if "/pairs_train/" in pre else "val"))
            for kk, vv in pf[n].items(): cols[kk].append(vv)
            cols["cloud_class"].append(CLASS[n.split("/")[1].upper()]); cols["split"].append(split); cols["y"].append(y); cols["x"].append(x)
            cols["archive_shard"].append(pre); cols["shard_tile"].append(t); cols["pair_name"].append(n)
        del seen
        c = collections.Counter(cols["split"]); print(name, len(cols["split"]), dict(c), flush=True)
        sz = upload(cols, F, f"index/{name}.parquet", f"index: {name} ({len(cols['split']):,} distinct tiles)")
        print(f"index {name} uploaded ({sz / 1e6:.0f} MB)", flush=True)
print("done")
