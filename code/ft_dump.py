"""Equal-budget LISS-IV adaptation. Every SEN12MS-CR model (four published baselines and our
backbone) starts from its own SEN12MS-CR checkpoint and gets the SAME LISS-IV training subset
(ft/, train pairs only), the SAME transplant generator and regime mix as the benchmark, the SAME
iterations / batch / crop / optimiser / schedule, and its NATIVE loss. Like our LISS-IV models on
the benchmark, each receives the reference cloud mask as its cloud channel."""
import os, sys, json, time, math, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
os.environ["LISS4_SAR_STORE"] = os.path.join(H, "04_models_and_runs/r34/sar_store")
os.environ["LISS4_DEM_STORE"] = os.path.join(H, "03_liss4_dem/dem_store")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="uncrtaints", choices=["dsen2cr", "glfcr", "uncrtaints", "diffcr", "fusionnet"])
ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--crop", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default=os.path.join(HERE, "ft_runs"))
ap.add_argument("--time_only", type=int, default=0)
FA = ap.parse_args()
src = open(os.path.join(HERE, "benchmark.py")).read().split("def metrics")[0]
sys.argv = ["benchmark.py", "--methods", "all", "--threads", str(FA.threads)]
globals()["__file__"] = os.path.join(HERE, "benchmark.py"); exec(compile(src, "benchmark.py", "exec"), globals())
torch.set_num_threads(FA.threads); torch.manual_seed(0)
import liss4_chhaya as CH
CH.CL, CH.CA, CH.CS = [os.path.join(H, f"03_liss4_dem/cache/chhaya_{c}.npy") for c in "LAS"]
import r34_data as RD
SO = _old_crlib()                                         # the SEN12MS-CR trainer's own crlib
XC = np.load(os.path.join(HERE, "ft/clear_u16.npy"), mmap_mode="r"); FM = json.load(open(os.path.join(HERE, "ft/meta.json")))["tiles"]
class Base:
    def __init__(self): self.rows = list(range(len(FM)))
    def _get(self, j, f):
        if f == "clear": return np.asarray(XC[j])
        if f == "sid": return np.asarray(FM[j]["sid"])
        if f == "yx": return np.asarray(FM[j]["yx"])
        raise KeyError(f)
base = Base()
REG = [dict(thin_frac=1.0), dict(), dict(opaque_frac=1.0, opaque_hard=0.5)]   # the benchmark's three regimes
gens = [RD.R34ExactGT(base, n=1, seed=0, **kw) for kw in REG]
rng = np.random.RandomState(0)
def sample():
    j = int(rng.randint(len(FM))); g = gens[int(rng.randint(3))]; g.idx = [j]; g.seed = int(rng.randint(1 << 30)); b = g[0]
    x, y, cm, aux = b["cloudy"], b["target"], b["cmask"], b["sar"]
    c = FA.crop; oy, ox = rng.randint(0, 256 - c + 1, 2); k = int(rng.randint(4)); fl = rng.rand() < 0.5
    def T(t):
        t = t[..., oy:oy + c, ox:ox + c]; t = torch.rot90(t, k, (-2, -1)); return torch.flip(t, (-1,)) if fl else t
    return T(x), T(y), T(cm), T(aux[6:8])

N = FA.iters * FA.batch if not FA.time_only else FA.time_only
c = FA.crop
from numpy.lib.format import open_memmap
os.makedirs(os.path.join(HERE, "ft_samples"), exist_ok=True)
P = lambda n: os.path.join(HERE, "ft_samples", n + ".npy")
AX = open_memmap(P("x"), "w+", np.float32, (N, 3, c, c)); AY = open_memmap(P("y"), "w+", np.float32, (N, 3, c, c))
AC = open_memmap(P("cm"), "w+", np.float32, (N, 1, c, c)); AS = open_memmap(P("sar"), "w+", np.float32, (N, 2, c, c))
t0 = time.time()
for k in range(N):                       # same call order as the training loop: batch samples per iteration
    x, y, cm, sar = sample()
    AX[k], AY[k], AC[k], AS[k] = x.numpy(), y.numpy(), cm.numpy(), sar.numpy()
    if k % 200 == 0: print(f"{k}/{N} {time.time()-t0:.0f}s", flush=True)
for A in (AX, AY, AC, AS): A.flush()
json.dump({"iters": FA.iters, "batch": FA.batch, "crop": FA.crop, "n": N}, open(os.path.join(HERE, "ft_samples", "meta.json"), "w"))
print("DONE", N, f"{time.time()-t0:.0f}s", flush=True)
