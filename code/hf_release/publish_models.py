"""Convert every checkpoint the paper uses to safetensors, verify it tensor-for-tensor against the source,
and upload it to the model repo with its provenance. One checkpoint at a time, so the disk never holds more
than one copy.  usage: HF_TOKEN=... python3 -I publish_models.py <scratchpad> <repo dir>"""
import hashlib, json, os, sys, tempfile
import torch
from safetensors.torch import save_file, load_file
from huggingface_hub import HfApi, hf_hub_download

S, R = sys.argv[1], sys.argv[2]
REPO = "khamirdesai/Akash-LISS4-CR-models"; ARCH = "Earther/research10-archive"
api = HfApi(token=os.environ["HF_TOKEN"])
H = f"{S}/hfdl"; W = f"{R}/weights/liss4_equal_budget"
M = "05_isro_experiments/experiments/MODELS"; D = "09_deliverables/main"
# (path in the model repo, source, archive path of the source, what it is)
JOBS = [
    ("release/stage1_fusionnet_R44.safetensors", f"{H}/{M}/stage1_cloud_R44_coarsesar.pt", f"{M}/stage1_cloud_R44_coarsesar.pt",
     "Release Stage 1: FusionNet R44 (Table 2, Release)"),
    ("release/stage2_dehazenet2.safetensors", f"{H}/{M}/stage2_dehaze_cloudguided.pt", f"{M}/stage2_dehaze_cloudguided.pt",
     "Release Stage 2: DehazeNet2, cloud-guided, 3.41M parameters"),
    ("liss4/warmstart_R35.safetensors", None, f"{M}/baseline_R35.pt", "Warm-start checkpoint (Table 2, Warm-start)"),
    ("liss4/dev_R46_texture.safetensors", f"{H}/{M}/stage1_cloud_R46_chroma10.pt", f"{M}/stage1_cloud_R46_chroma10.pt",
     "Texture-tuned development checkpoint of Figures 1 and 8 (map mode)"),
    ("liss4/dev_d_ref_psnr_optimal.safetensors", f"{H}/{M}/stage1_cloud_d_ref_maxPSNR.pt", f"{M}/stage1_cloud_d_ref_maxPSNR.pt",
     "PSNR-optimal development checkpoint, no adversarial term (Sections 6.5, 6.6)"),
    ("liss4/dehazenet_v1_fixed_alpha.safetensors", None, f"{M}/stage2_dehaze.pt",
     "Superseded fixed-alpha DehazeNet v1 (the haze numbers of Section 6.6)"),
] + [(f"liss4_equal_budget/{m}.safetensors", f"{W}/{m}.pt" if m != "fusionnet" else "JOIN", None,
      f"{lab} after the equal-budget LISS-IV fine-tune (Table 2, middle block)")
     for m, lab in (("dsen2cr", "DSen2-CR (our re-implementation)"), ("glfcr", "GLF-CR (our re-implementation)"),
                    ("uncrtaints", "UnCRtainTS (our re-implementation)"), ("diffcr", "DiffCR (our re-implementation)"),
                    ("fusionnet", "FusionNet (ours)"))] + \
    [(f"sen12mscr/{n}.safetensors", f"{H}/{D}/runs__{k}__best.pt", f"{D}/runs__{k}__best.pt", f"{lab}, trained by us on SEN12MS-CR (Table 3)")
     for n, k, lab in (("fusionnet", "fusionnet", "FusionNet (ours)"), ("cloudbridge", "bridge", "CloudBridge (ours)"),
                       ("dsen2cr", "dsen2cr", "DSen2-CR (our re-implementation)"), ("glfcr", "glfcr", "GLF-CR (our re-implementation)"),
                       ("uncrtaints", "uncrtaints", "UnCRtainTS (our re-implementation)"), ("diffcr", "diffcr", "DiffCR (our re-implementation)"))]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


prov = []
tmp = tempfile.mkdtemp(dir=f"{S}/hfrel")
done = {f.rfilename for f in api.model_info(REPO, files_metadata=False).siblings} if api.repo_exists(REPO) else set()
for dst, src, apath, what in JOBS:
    cleanup = []
    if src is None:
        src = hf_hub_download(ARCH, apath, repo_type="dataset", local_dir=f"{tmp}/dl"); cleanup.append(src)
    elif src == "JOIN":
        src = f"{tmp}/fusionnet.pt"; cleanup.append(src)
        with open(src, "wb") as out:
            for i in range(10):
                out.write(open(f"{W}/fusionnet.pt.part{i:02d}", "rb").read())
    sd = torch.load(src, map_location="cpu", weights_only=True)
    assert isinstance(sd, dict) and all(isinstance(v, torch.Tensor) for v in sd.values()), dst
    out = f"{tmp}/{os.path.basename(dst)}"
    src_sha = sha(src)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, out,
              metadata={"source": apath or f"weights/liss4_equal_budget/{os.path.basename(dst).replace('.safetensors', '.pt')} (the authors' working repository)",
                        "source_sha256": src_sha, "description": what})
    back = load_file(out)
    assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd), f"mismatch {dst}"
    n_par = sum(v.numel() for v in sd.values())
    rec = {"file": dst, "description": what, "tensors": len(sd), "parameters": n_par, "bytes": os.path.getsize(out),
           "sha256": sha(out), "source": apath or "the authors' working repository weights/liss4_equal_budget", "source_sha256": src_sha}
    if dst not in done:
        api.upload_file(path_or_fileobj=out, path_in_repo=dst, repo_id=REPO, repo_type="model",
                        commit_message=f"Add {dst} (verified tensor-for-tensor against {os.path.basename(apath or src)})")
    prov.append(rec); print(json.dumps(rec), flush=True)
    os.remove(out)
    for c in cleanup: os.remove(c)
json.dump(prov, open(f"{S}/hfrel/model_provenance.json", "w"), indent=1)
print("done", len(prov))
