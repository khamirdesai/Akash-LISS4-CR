"""Catalogue every checkpoint in the project archive and plot every training log.

    python3 -I make_catalogue.py <listing.json> <peek_all.json> <logs dir> <model_provenance.json> <out dir>

<peek_all.json> is ckpt_peek.summarize() of every checkpoint (tensor shapes, parameter counts, stored epoch and best
score), read from the first megabytes of each file. Writes
  catalogue/checkpoints.json, checkpoints.csv   one row per distinct checkpoint, with every path that holds it
  training/curves/<run>.png                     validation curves from each run's epochs.jsonl
  training/logs/...                             every log, score and manifest file, at its archive path"""
import csv, json, os, re, shutil, sys, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIST, PEEK, LOGS, PROV, OUT = sys.argv[1:6]
ARCHIVE = "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/blob/main/"
MODELS = "https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/"
rows = {r["path"]: r for r in json.load(open(LIST))}
peek = json.load(open(PEEK)); prov = json.load(open(PROV))
os.makedirs(f"{OUT}/catalogue", exist_ok=True); os.makedirs(f"{OUT}/training/curves", exist_ok=True)

# descriptions written by the authors in the archive's model manifest
manifest = {}
mf = f"{LOGS}/05_isro_experiments/experiments/MODELS/MANIFEST.md"
for line in open(mf):
    m = re.match(r"\|\s*`([^`]+\.pt)`\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*([^|]*)\|", line)
    if m: manifest[m.group(1)] = (m.group(3).strip() + (" Use: " + m.group(4).strip() if m.group(4).strip() else "")).replace("**", "")

key = lambda p: rows[p]["sha256"] or rows[p]["blob_id"]
by_hash = collections.defaultdict(list)
for p in peek: by_hash[key(p)].append(p)
published = {}
for r in prov:
    for p in by_hash.get(r["source_sha256"], []): published[key(p)] = (r["file"], r["description"])


def main_sd(v):
    sds = v["state_dicts"]
    for k in ("(root)", "ema", "model"):
        if k in sds: return k, sds[k]
    return (next(iter(sds)), next(iter(sds.values()))) if sds else (None, None)


def classify(path, v):
    k, sd = main_sd(v)
    if sd is None: return "other", "no state dict", None
    sh = sd["shapes"]; n = sd["elements"]; first = sd["keys_sample"][0]
    if "sar.blocks.0.0.weight" in sh:
        aux = sh["sar.blocks.0.0.weight"][1]
        if aux == 2: return "SEN12MS-CR", "FusionNet (optical + Sentinel-1)", aux
        gen = {4: "gen 1, 4 auxiliary channels", 6: "gen 2, 6 auxiliary channels", 8: "gen 3, 8 auxiliary channels (reference, terrain, radar)"}.get(aux, f"{aux} auxiliary channels")
        return "LISS-IV", f"FusionNet stage 1, {gen}" + (", FFC blocks" if sd["has_ffc"] else "") + (", radar skips" if sd["has_szip"] else ""), aux
    if "net.inp.weight" in sh:
        cin = sh["net.inp.weight"][1]
        if cin == 12: return "SEN12MS-CR", ("DiffCR (our re-implementation)" if "diffcr" in path else "CloudBridge diffusion bridge"), None
        return "LISS-IV", f"diffusion bridge ({cin} input channels)", None
    if "e1.0.weight" in sh:
        cin, base = sh["e1.0.weight"][1], sh["e1.0.weight"][0]
        return "LISS-IV", ("DehazeNet2, cloud-guided" if cin == 4 else f"dehazer v1 (base {base})"), None
    if first == "head.weight": return "SEN12MS-CR", "DSen2-CR (our re-implementation)", None
    if first == "o_in.0.weight": return "SEN12MS-CR", ("UnCRtainTS (our re-implementation)" if n == 7431078 else "GLF-CR (our re-implementation)"), None
    if first.startswith("opt_enc."): return "SEN12MS-CR", "early fusion network (train_ddp_v4)", None
    if first.startswith("d1."): return "LISS-IV", "cloud detector", None
    if first.startswith("sar.net."): return "SEN12MS-CR", "DSen2-CR research variant", None
    return "other", first, None


def best_score(path):
    f = os.path.join(LOGS, os.path.dirname(path), "best_score.json")
    if os.path.exists(f):
        d = json.load(open(f)); return d.get("best"), d.get("epoch")
    return None, None


entries = []
for h, paths in by_hash.items():
    paths = sorted(paths, key=lambda p: (p.startswith(("05_isro_experiments/experiments/liss4/LISS4_", "05_isro_experiments/experiments/deliverables")), p))
    p = paths[0]; v = peek[p]
    fam, arch, aux = classify(p, v); k, sd = main_sd(v)
    names = [os.path.basename(q) for q in paths]
    desc = next((manifest[n] for n in names if n in manifest), "")
    bs, be = None, None
    for q in paths:
        bs, be = best_score(q)
        if bs is not None: break
    sc = v.get("scalars", {})
    kind = "training state (model + EMA + optimizer)" if k == "ema" else "weights"
    pub = published.get(h)
    entries.append({"path": p, "also_at": paths[1:], "family": fam, "architecture": arch, "kind": kind,
                    "parameters": sd["elements"] if sd else None, "tensors": sd["tensors"] if sd else None,
                    "bytes": rows[p]["size"], "sha256": rows[p]["sha256"],
                    "stored_epoch": sc.get("epoch"), "stored_best": sc.get("best"),
                    "run_best_score": bs, "run_best_epoch": be, "manifest_note": desc,
                    "published_as": pub[0] if pub else None, "paper_role": pub[1] if pub else None,
                    "url": ARCHIVE + p, "published_url": MODELS + pub[0] if pub else None})
order = {"LISS-IV": 0, "SEN12MS-CR": 1, "other": 2}
entries.sort(key=lambda e: (order[e["family"]], e["published_as"] is None, e["path"]))
json.dump(entries, open(f"{OUT}/catalogue/checkpoints.json", "w"), indent=1)
with open(f"{OUT}/catalogue/checkpoints.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in entries[0] if k != "also_at"] + ["also_at"]); w.writeheader()
    for e in entries: w.writerow({**e, "also_at": " ; ".join(e["also_at"])})
print(len(entries), "distinct checkpoints from", len(peek), "files:", dict(collections.Counter(e["family"] for e in entries)),
      "| published:", sum(e["published_as"] is not None for e in entries), "| GB", round(sum(e["bytes"] for e in entries) / 1e9, 1))

# every log and score file, at its archive path
for root, _, files in os.walk(LOGS):
    for fn in files:
        if fn.startswith(".") or "/.cache" in root: continue
        src = os.path.join(root, fn); dst = os.path.join(OUT, "training/logs", os.path.relpath(src, LOGS))
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)

# validation curves
PREF = [("score", "selection score"), ("gt_psnr", "PSNR, exact target (dB)"), ("gt_psnr_cloud", "cPSNR, exact target (dB)"),
        ("psnr", "PSNR (dB)"), ("psnr_cloud", "cPSNR (dB)"), ("gt_ssim", "SSIM, exact target"), ("ssim", "SSIM"), ("detail", "detail ratio")]
curves = []
for root, _, files in os.walk(LOGS):
    if "epochs.jsonl" not in files: continue
    recs = [json.loads(l) for l in open(os.path.join(root, "epochs.jsonl")) if l.strip()]
    if not recs: continue
    run = os.path.relpath(root, LOGS).replace("04_models_and_runs/runs/", "")
    keys = [(k, lab) for k, lab in PREF if any(k in r for r in recs)][:4]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 2.8), squeeze=False)
    for ax, (k, lab) in zip(axes[0], keys):
        for which in sorted({r.get("which", "model") for r in recs}):
            pts = [(r["epoch"], r[k]) for r in recs if r.get("which", "model") == which and isinstance(r.get(k), (int, float))]
            if pts: ax.plot(*zip(*pts), marker="o", ms=3, lw=1.5, label=which)
        ax.set_title(lab, fontsize=9); ax.set_xlabel("epoch", fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    axes[0][0].legend(fontsize=7, frameon=False)
    bs, be = best_score(os.path.relpath(os.path.join(root, "x"), LOGS))
    fig.suptitle(f"{run}" + (f"   best score {bs:.3f} at epoch {be}" if isinstance(bs, (int, float)) else ""), fontsize=10)
    fig.tight_layout(); name = run.replace("/", "__") + ".png"; fig.savefig(f"{OUT}/training/curves/{name}", dpi=130); plt.close(fig)
    curves.append({"run": run, "png": f"training/curves/{name}", "epochs": len(recs), "best_score": bs, "best_epoch": be})
json.dump(sorted(curves, key=lambda c: c["run"]), open(f"{OUT}/training/curves/index.json", "w"), indent=1)
print(len(curves), "training-curve figures")
