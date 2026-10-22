"""Convert every weights checkpoint of the catalogue that is not yet in khamirdesai/Akash-LISS4-CR-models to
safetensors, check it tensor for tensor against the source, and upload it under checkpoints/<family>/<run>/.
Training states (model + EMA + optimizer) stay in the archive mirror. Resumable.

    HF_TOKEN=... python3 -I convert_all_weights.py <checkpoints.json> <work dir> <out mapping.json>"""
import hashlib, json, os, sys, time
import torch
from safetensors.torch import save_file, load_file
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

CAT, WORK, MAP = sys.argv[1:4]
SRC, DST = "Earther/research10-archive", "khamirdesai/Akash-LISS4-CR-models"
api = HfApi(token=os.environ["HF_TOKEN"]); os.makedirs(WORK, exist_ok=True)
LOG = open(os.path.join(WORK, "convert.log"), "a", buffering=1)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
STRIP = [("04_models_and_runs/runs/", ""), ("05_isro_experiments/experiments/", "experiments/"), ("09_deliverables/", "deliverables/"),
         ("04_models_and_runs/", "")]


def dst_name(e):
    p = e["path"]
    for a, b in STRIP:
        if p.startswith(a): p = b + p[len(a):]; break
    fam = {"LISS-IV": "liss4", "SEN12MS-CR": "sen12mscr"}.get(e["family"], "other")
    return f"checkpoints/{fam}/{os.path.splitext(p)[0]}.safetensors"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


cat = json.load(open(CAT))
todo = [e for e in cat if e["kind"] == "weights" and not e["published_as"]]
have = {f.path for f in api.list_repo_tree(DST, recursive=True) if getattr(f, "size", None) is not None}
mapping = json.load(open(MAP)) if os.path.exists(MAP) else {}
pend, pend_b = [], 0
log(f"start: {len(todo)} weights checkpoints, {sum(dst_name(e) in have for e in todo)} already uploaded")


def flush():
    global pend, pend_b
    if not pend: return
    ops = [CommitOperationAdd(path_in_repo=d, path_or_fileobj=p) for d, p in pend]
    for t in range(8):
        try:
            api.create_commit(DST, ops, num_threads=8, commit_message=f"Add {len(ops)} checkpoints (all verified tensor for tensor), e.g. {ops[0].path_in_repo}")
            break
        except Exception as ex:
            log(f"retry commit: {type(ex).__name__} {str(ex)[:200]}"); time.sleep(min(600, 15 * 2 ** t))
    else: raise RuntimeError("commit failed")
    for _, p in pend: os.remove(p)
    json.dump(mapping, open(MAP, "w"), indent=1); log(f"committed {len(ops)} files; {len(mapping)} mapped")
    pend, pend_b = [], 0


for e in todo:
    d = dst_name(e)
    if d in have and e["path"] in mapping: continue
    src = hf_hub_download(SRC, e["path"], repo_type="dataset", local_dir=os.path.join(WORK, "src"))
    sd = torch.load(src, map_location="cpu", weights_only=True)
    assert isinstance(sd, dict) and all(isinstance(v, torch.Tensor) for v in sd.values()), e["path"]
    n = sum(v.numel() for v in sd.values()); assert n == e["parameters"] and len(sd) == e["tensors"], (e["path"], n, e["parameters"])
    out = os.path.join(WORK, "out", d); os.makedirs(os.path.dirname(out), exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, out,
              metadata={"source": f"Earther/research10-archive:{e['path']}", "source_sha256": e["sha256"] or "",
                        "family": e["family"], "architecture": e["architecture"]})
    back = load_file(out); assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd), f"mismatch {e['path']}"
    mapping[e["path"]] = {"file": d, "sha256": sha(out), "bytes": os.path.getsize(out)}
    os.remove(src); del sd, back
    pend.append((d, out)); pend_b += os.path.getsize(out)
    if pend_b > 2e9 or len(pend) >= 20: flush()
flush(); log("all done")
