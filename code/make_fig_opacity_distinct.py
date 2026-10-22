import numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42})
a, _ = np.load("tile_alpha.npy")
L = lambda f: {r["i"]: r["psnr"] for r in json.load(open(f))["rows"]}
F, R, W = L("bench/Mean-colour_floor.json"), L("bench/R44_(shipped).json"), L("bench/R35_Stage_A.json")
import re  # bootstrap over DISTINCT test pairs (location + both dates): the archive stores one pair under two names
RX = re.compile(r"(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})")
meta = json.load(open("release/akash-liss4-cr/test/meta.json")); pair = np.array(["|".join(RX.search(m["pair"]).groups()) for m in meta])
n = len(a); dR = np.array([R[i] - F[i] for i in range(n)]); dW = np.array([W[i] - F[i] for i in range(n)])
bins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.001]); c = (bins[:-1] + np.minimum(bins[1:], 1)) / 2
rng = np.random.default_rng(0); P = np.unique(pair)
def curve(d):
    mu, lo, hi = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (a >= b0) & (a < b1); mu.append(d[m].mean())
        bp = [p for p in P if (m & (pair == p)).any()]; bs = []
        for _ in range(1000):
            s = rng.choice(bp, len(bp)); v = np.concatenate([d[m & (pair == p)] for p in s]); bs.append(v.mean())
        lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    return map(np.array, (mu, lo, hi))
fig, ax = plt.subplots(figsize=(3.3, 1.45))
for d, col, lab in ((dW, "#9a8fb8", "Warm-start"), (dR, "#5b2d9e", "Release")):
    mu, lo, hi = curve(d)
    ax.fill_between(c, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(c, mu, "-o", color=col, ms=2.4, lw=1.1, label=lab)
ax.axhline(0, color="k", lw=0.7, ls="--"); ax.text(0.015, 0.25, "mean-colour floor", fontsize=6, va="bottom")
ax.axvspan(0.95, 1.0, color="#d9d9d9", alpha=0.6, lw=0)
ax.text(0.975, 6.6, f"opaque\n{np.mean(a >= 0.95)*100:.0f}% of tiles", fontsize=5.6, ha="center", va="top")
ax.set_xlim(0, 1); ax.set_xlabel(r"mean cloud opacity $\bar\alpha$ of the tile", labelpad=1)
ax.set_ylabel("PSNR over floor (dB)", labelpad=1); ax.set_ylim(-5.2, 7.2)
ax.legend(frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.02))
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.2); plt.savefig("fig_opacity_distinct.pdf"); plt.savefig("fig_opacity_distinct.png", dpi=200)
m = a >= 0.95; print("opaque share", m.mean(), "release below floor share overall", np.mean(dR < 0), "nonopaque win", np.mean(dR[~m] > 0), "nonopaque mean", dR[~m].mean())
