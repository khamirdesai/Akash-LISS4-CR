"""Equal-budget LISS-IV adaptation (pre-drawn sample stream; see ft_dump.py). Every SEN12MS-CR model (four published baselines and our
backbone) starts from its own SEN12MS-CR checkpoint and gets the SAME LISS-IV training subset
(ft/, train pairs only), the SAME transplant generator and regime mix as the benchmark, the SAME
iterations / batch / crop / optimiser / schedule, and its NATIVE loss. Like our LISS-IV models on
the benchmark, each receives the reference cloud mask as its cloud channel."""
import os, sys, json, time, math, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
os.environ["LISS4_SAR_STORE"] = os.path.join(H, "04_models_and_runs/r34/sar_store")
os.environ["LISS4_DEM_STORE"] = os.path.join(H, "03_liss4_dem/dem_store")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["dsen2cr", "glfcr", "uncrtaints", "diffcr", "fusionnet"])
ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--crop", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default=os.path.join(HERE, "ft_runs"))
ap.add_argument("--time_only", type=int, default=0)
FA = ap.parse_args()
src = open(os.path.join(HERE, "benchmark.py")).read().split("def metrics")[0]
sys.argv = ["benchmark.py", "--methods", "all", "--threads", str(FA.threads)]
globals()["__file__"] = os.path.join(HERE, "benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
torch.set_num_threads(FA.threads); torch.manual_seed(0)
SO = _old_crlib()                                         # the SEN12MS-CR trainer's own crlib
# The training stream pre-drawn by ft_dump.py: the exact samples, in the exact order, that
# finetune.py's online generator yields (same seeds), so a run here sees identical data.
_FS = {k: np.load(os.path.join(HERE, "ft_samples", k + ".npy"), mmap_mode="r") for k in ("x", "y", "cm", "sar")}
_ptr = [0]
def sample():
    k = _ptr[0]; _ptr[0] += 1
    return tuple(torch.from_numpy(np.array(_FS[n][k])) for n in ("x", "y", "cm", "sar"))
if FA.model == "fusionnet":
    net = SO.FusionNet(opt_ch=3, encoder="convnext_small", pretrained=False, cloud_head=True); ltype = "recon"
else:
    net, ltype = B.build_model(FA.model, opt_ch=3, pretrained=False)
net.load_state_dict(sload(f"09_deliverables/main/runs__{FA.model}__best.pt")); net.train()
crit = SO.ReconLossSOTA() if ltype == "recon" else None
opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=FA.lr, weight_decay=1e-4)
def lr_at(t): return FA.lr * min(1.0, (t + 1) / 50) * 0.5 * (1 + math.cos(math.pi * t / FA.iters))
os.makedirs(FA.out, exist_ok=True); log = []; t0 = time.time()
CKR = os.path.join(FA.out, f"{FA.model}.resume.pt"); t_start = 0
if os.path.exists(CKR) and not FA.time_only:              # resume: same weights, optimiser, RNG and stream position
    st = torch.load(CKR, map_location="cpu", weights_only=True)
    net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); torch.set_rng_state(st["rng"])
    t_start = int(st["t"]) + 1; _ptr[0] = int(st["ptr"]); log = list(st["log"])
    print(f"[{FA.model}] resumed at iteration {t_start}", flush=True)
for t in range(t_start, FA.iters if not FA.time_only else FA.time_only):
    for gp in opt.param_groups: gp["lr"] = lr_at(t)
    xs, ys, cs, ss = zip(*[sample() for _ in range(FA.batch)])
    x, y, cm, sar = (torch.stack(v).float() for v in (xs, ys, cs, ss)); cp = cm
    if ltype == "recon":
        out = net(x, sar, cp); loss = crit(SO.recon_of(out).float(), y, cm, sar=sar, cloud_logits=SO.cloud_logits_of(out))
    elif ltype == "nll":
        mean, logvar = net(x, sar, cp); loss = B.gaussian_nll(mean.float(), logvar.float(), y, cm)
    else:
        cond = B.diffcr_cond(x, sar, cp); loss = net(x, y, cond, 1 + 2 * cm).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if t % 50 == 0 or t == FA.iters - 1 or FA.time_only:
        el = time.time() - t0; log.append({"it": t, "loss": float(loss), "sec": el})
        print(f"[{FA.model}] it {t:5d} loss {float(loss):.4f}  {el / (t + 1 - t_start):.2f} s/it", flush=True)
    if not FA.time_only and t % 100 == 99 and t < FA.iters - 1:
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(), "t": t, "ptr": _ptr[0], "log": log}, CKR + ".tmp")
        os.replace(CKR + ".tmp", CKR)
if not FA.time_only:
    torch.save(net.state_dict(), os.path.join(FA.out, f"{FA.model}.pt"))
    json.dump({"model": FA.model, "iters": FA.iters, "batch": FA.batch, "crop": FA.crop, "lr": FA.lr, "log": log}, open(os.path.join(FA.out, f"{FA.model}.json"), "w"))
    if os.path.exists(CKR): os.remove(CKR)
    print(f"[{FA.model}] saved after {time.time() - t0:.0f}s", flush=True)
