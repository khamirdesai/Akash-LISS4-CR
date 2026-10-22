"""Merge the converted-checkpoint mapping into the catalogue and write the catalogue sections of the model card.

    python3 -I finish_model_card.py <model repo dir> <mapping.json>"""
import csv, json, os, sys, collections

R, MAP = sys.argv[1:3]
MODELS = "https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/"
cat = json.load(open(f"{R}/catalogue/checkpoints.json")); mp = json.load(open(MAP))
for e in cat:
    m = mp.get(e["path"])
    e["model_repo_file"] = e["published_as"] or (m["file"] if m else None)
    e["model_repo_url"] = MODELS + e["model_repo_file"] if e["model_repo_file"] else None
json.dump(cat, open(f"{R}/catalogue/checkpoints.json", "w"), indent=1)
with open(f"{R}/catalogue/checkpoints.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in cat[0] if k != "also_at"] + ["also_at"]); w.writeheader()
    for e in cat: w.writerow({**e, "also_at": " ; ".join(e["also_at"])})

short = lambda p: p.replace("04_models_and_runs/runs/", "").replace("05_isro_experiments/experiments/", "experiments/").replace("04_models_and_runs/", "").replace("09_deliverables/", "deliverables/")
fmt = lambda x, d=2: "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def table(rows):
    out = ["| Checkpoint | Architecture | Parameters | Stored epoch / best | Run best score | Weights here | Note |", "|---|---|---|---|---|---|---|"]
    for e in rows:
        here = f"[safetensors]({e['model_repo_url']})" if e["model_repo_url"] else "training state: [archive]({})".format(e["url"])
        note = (e["paper_role"] or e["manifest_note"] or "").replace("|", "/")[:140]
        sb = "" if e["stored_epoch"] is None else f"{e['stored_epoch']} / {fmt(e['stored_best'], 3)}"
        dup = f" (+{len(e['also_at'])} copies)" if e["also_at"] else ""
        out.append(f"| [`{short(e['path'])}`]({e['url']}){dup} | {e['architecture']} | {e['parameters']:,} | {sb} | {fmt(e['run_best_score'], 3)} | {here} | {note} |")
    return "\n".join(out)


fam = collections.defaultdict(list)
for e in cat: fam[e["family"]].append(e)
arch = collections.Counter((e["family"], e["architecture"]) for e in cat)
n_here = sum(e["model_repo_file"] is not None for e in cat)
curves = json.load(open(f"{R}/training/curves/index.json"))
sec = [f"""## Every checkpoint: {len(cat)} distinct, {sum(len(e['also_at']) + 1 for e in cat)} files

The project archive holds {sum(len(e['also_at']) + 1 for e in cat)} checkpoint files, which are {len(cat)} distinct checkpoints
({sum(e['bytes'] for e in cat) / 1e9:.0f} GB): {len(fam['LISS-IV'])} trained on LISS-IV and {len(fam['SEN12MS-CR'])} on SEN12MS-CR.
- **Weights here.** {n_here} of them are model weights. Each is in this repository as safetensors, under `checkpoints/` or the
  folders above, checked tensor for tensor against its source.
- **Training states.** The other {len(cat) - n_here} are training states (model, EMA copy and optimiser, for resuming a run). They stay in the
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
""" + "\n".join(f"| {f} | {a} | {n} |" for (f, a), n in sorted(arch.items())) + "\n"]
for f in ("LISS-IV", "SEN12MS-CR", "other"):
    if fam[f]:
        sec.append(f"<details><summary><b>{f}: {len(fam[f])} checkpoints</b></summary>\n\n{table(fam[f])}\n\n</details>\n")
key_runs = ["R44_SARSCALE/coarse", "R35_SOTA/stage_a", "R46_CHROMA/c10", "R36_FUSION/d_ref", "R41_HAZECG", "R34_BRIDGE/bridge"]
sec.append(f"""## Training logs and curves

Every run's validation log (`epochs.jsonl`), best score, baseline scores and training log ({sum(1 for _ in os.walk(f'{R}/training/logs'))} folders) is in
[`training/logs/`](training/logs), at its archive path. [`training/curves/`](training/curves) plots each of the {len(curves)} runs with a
validation log. The *selection score* is each run's own model-selection metric and changes between run series, so compare
it within a series, not across series. The `gt_*` values are scored against exact targets on that series' validation tiles.

""" + "\n".join(f"![{r}](training/curves/{r.replace('/', '__')}.png)" for r in key_runs if any(c['run'] == r for c in curves)) + "\n\n" +
    "| Run | Epochs logged | Best score | Best epoch | Curves |\n|---|---|---|---|---|\n" +
    "\n".join(f"| `{c['run']}` | {c['epochs']} | {fmt(c['best_score'], 3)} | {fmt(c['best_epoch'])} | [png]({c['png']}) |" for c in curves) + "\n")
txt = "\n".join(sec)
readme = open(f"{R}/README.md").read()
A, B = "<!-- CATALOGUE:BEGIN -->", "<!-- CATALOGUE:END -->"
block = f"{A}\n{txt}\n{B}"
readme = readme[:readme.index(A)] + block + readme[readme.index(B) + len(B):] if A in readme else readme.replace("## Verified", block + "\n\n## Verified", 1)
open(f"{R}/README.md", "w").write(readme)
print("catalogue rows", len(cat), "with weights here", n_here, "| curves", len(curves))
