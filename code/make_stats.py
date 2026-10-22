"""Dataset statistics for Akash-LISS4-CR: numbers (stats.json) and the 4-panel figure."""
import json, glob, re, collections, datetime as dt, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.io.shapereader as shp

HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "hfdl")
P = lambda n: re.search(r'(P(\d+)_R(\d+)_D([A-F]))__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})', n).groups()
M = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
D = lambda s: dt.date(int(s[5:9]), M[s[2:5]], int(s[:2]))

# ---------------- curated set and the split used by the released checkpoints
v3 = os.path.join(H, "04_models_and_runs/r34/patches_v3")
def cnt(s):
    c = collections.Counter()
    for f in glob.glob(f"{v3}/{s}/*meta.json"): c.update(json.load(open(f)))
    return c
tr, va = cnt("pairs_train"), cnt("pairs_val")
# Count every DISTINCT tile once. The archive stores some pairs under two or three names and some tiles twice
# (byte-identical); a tile is identified by its location, both acquisition dates and its position (yx), read from
# the shards' own position files (yxdl3/, downloaded from the archive; list.txt gives their order).
RXK = re.compile(r'(P\d+_R\d+_D[A-F])__(\d{2}[A-Z]{3}\d{4})_vs_(\d{2}[A-Z]{3}\d{4})')
_seen = set()
def cnt_distinct(s):
    c = collections.Counter()
    for i, p in enumerate(open(os.path.join(HERE, "yxdl3/list.txt")).read().split(), 1):
        if f"/{s}/" not in p: continue
        pre = p[:-len("_yx.npy")]; meta = json.load(open(os.path.join(H, pre + "_meta.json")))
        for n, yx in zip(meta, np.load(os.path.join(HERE, f"yxdl3/{i}.npy")).tolist()):
            k = RXK.search(n).groups() + tuple(yx)
            if k not in _seen: _seen.add(k); c[n] += 1
    return c
tr, va = cnt_distinct("pairs_train"), cnt_distinct("pairs_val")   # train first: a tile in both splits counts once, in train
clean_v3 = set(json.load(open(os.path.join(HERE, "clean_set.json")))["clean"])
pool_clean = json.load(open(os.path.join(HERE, "pool_clean.json")))["pool_clean"]
test_pairs = sorted(clean_v3 | set(pool_clean))
tr_loc = {P(n)[0] for n in tr}
split = {}
for n in tr: split[n] = "train"
for n in va: split[n] = "test" if n in clean_v3 else "val"
for n in pool_clean: split[n] = "test"
tier_of = lambda n: n.split("/")[1]
tiles = collections.Counter({**tr, **va})

# ---------------- locations: centroid from scene metadata
S = json.load(open(os.path.join(HERE, "scenes_meta.json")))
cen = collections.defaultdict(list)
for s in S: cen[(s["path"], s["row"], s["q"])].append((s["lat"], s["lon"]))
def loc_xy(key):
    _, p, r, q = re.match(r'P(\d+)_R(\d+)_D([A-F])', key).group(0), *re.match(r'P(\d+)_R(\d+)_D([A-F])', key).groups()
    v = cen.get((int(p), int(r), q)) or cen.get((int(p), int(r), "A")) or cen.get((int(p), int(r), "C"))
    return np.mean(v, 0) if v else None
loc_role = {}
for n, sp in split.items():
    k = P(n)[0]
    if sp == "test":
        loc_role[k] = "test_unseen" if k not in tr_loc else "test_seen"
    elif k not in loc_role:
        loc_role[k] = "train"
CITIES = {"Itanagar": (27.08, 93.61), "Dispur": (26.14, 91.79), "Imphal": (24.82, 93.94), "Shillong": (25.58, 91.89),
          "Aizawl": (23.73, 92.72), "Kohima": (25.67, 94.11), "Gangtok": (27.33, 88.61), "Agartala": (23.83, 91.28)}

# ---------------- acquisitions (all raw), revisit gaps
L = json.load(open(os.path.join(HERE, "hftree/locations.json")))
acq = [(dt.date.fromisoformat(d), pct) for v in L.values() for d, pct, _ in v]
months = collections.Counter(d.month for d, _ in acq)
gaps = []
for v in L.values():
    v = [(dt.date.fromisoformat(d), p) for d, p, _ in v]
    clear = [d for d, p in v if p is not None and p <= 10]
    for d, p in v:
        if p is not None and p >= 30:
            g = [abs((d - c).days) for c in clear if c != d]
            if g: gaps.append(min(g))
gaps = np.array(gaps)

stats = {
    "curated_pairs": len({tuple(RXK.search(n).groups()) for n in tiles}), "curated_pair_names": len(tiles), "curated_tiles": int(sum(tiles.values())),
    "locations": len({P(n)[0] for n in tiles}), "clear_targets": len({(P(n)[0], P(n)[4]) for n in tiles}),
    "split_tiles": {sp: int(sum(t for n, t in tiles.items() if split.get(n) == sp)) for sp in ("train", "val", "test")},
    "split_pairs": {sp: sum(1 for n in tiles if split.get(n) == sp) for sp in ("train", "val", "test")},
    "test_pairs_total": len(test_pairs), "test_pairs_unseen_location": sum(P(n)[0] not in tr_loc for n in test_pairs),
    "tier_tiles": {t: int(sum(v for n, v in tiles.items() if tier_of(n) == t)) for t in ("PLATINUM", "GOLD", "SILVER")},
    "raw_acquisitions": len(acq), "raw_locations": len(L),
    "years": [min(d.year for d, _ in acq), max(d.year for d, _ in acq)],
    "months": [months[m] for m in range(1, 13)],
    "revisit_gap_days": {"n": int(len(gaps)), "median": float(np.median(gaps)), "p25": float(np.percentile(gaps, 25)),
                         "p75": float(np.percentile(gaps, 75)), "within_90d": float((gaps <= 90).mean())},
    "sensor": {"gsd_m": 5.8, "grid_m": 5.0, "lat": [21.70, 28.97], "lon": [90.94, 95.85]},
}
json.dump(stats, open(os.path.join(HERE, "stats.json"), "w"), indent=1)
print(json.dumps(stats, indent=1))

# ---------------- figure
import matplotlib.patheffects as pe
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"train": "#8a8f98", "test_seen": "#e08a2c", "test_unseen": "#c0392b", "city": "#1f4e79"}
fig = plt.figure(figsize=(7.0, 2.25))
ax = fig.add_axes([0.0, 0.06, 0.29, 0.92], projection=ccrs.PlateCarree())
ax.set_extent([88.0, 97.2, 21.4, 29.6])
rd = shp.Reader(shp.natural_earth("10m", "cultural", "admin_1_states_provinces"))
NE = {"Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Sikkim", "Tripura"}
for rec in rd.records():
    if rec.attributes.get("admin") in ("India", "Bangladesh", "Bhutan", "Myanmar", "Nepal", "China"):
        ne = rec.attributes.get("name") in NE and rec.attributes.get("admin") == "India"
        ax.add_geometries([rec.geometry], ccrs.PlateCarree(), facecolor="#eef2f6" if ne else "#fafafa",
                          edgecolor="#9aa5b1" if ne else "#d5d9de", linewidth=0.35 if ne else 0.25)
for k, role in sorted(loc_role.items(), key=lambda x: x[1] != "train"):
    xy = loc_xy(k)
    if xy is None: continue
    t = sum(v for n, v in tiles.items() if P(n)[0] == k)
    ax.scatter(xy[1], xy[0], s=6 + 0.0012 * max(t, 500), c=C[role], edgecolors="white", linewidths=0.4,
               zorder=3, transform=ccrs.PlateCarree())
OFF = {"Itanagar": (-0.15, 0.22, "right"), "Agartala": (-0.14, -0.05, "right"), "Aizawl": (0.14, -0.22, "left"),
       "Dispur": (-0.14, 0.12, "right"), "Shillong": (0.14, -0.18, "left"), "Gangtok": (0.14, 0.10, "left")}
for nm, (la, lo) in CITIES.items():
    ax.plot(lo, la, marker="*", ms=4.2, color=C["city"], mec="white", mew=0.3, zorder=4, transform=ccrs.PlateCarree())
    dx, dy, ha = OFF.get(nm, (0.14, 0.06, "left"))
    ax.text(lo + dx, la + dy, nm, fontsize=5.0, color=C["city"], zorder=5, ha=ha, transform=ccrs.PlateCarree(),
            path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
for lab, col, mk in (("train", C["train"], "o"), ("test, location seen", C["test_seen"], "o"),
                     ("test, unseen location", C["test_unseen"], "o"), ("real-cloud city", C["city"], "*")):
    ax.plot([], [], mk, color=col, ms=3.5, label=lab)
ax.legend(loc="lower left", fontsize=4.8, frameon=False, handletextpad=0.2, borderpad=0.1, labelspacing=0.2)
ax.set_title("(a) locations by split", fontsize=7, loc="left")

ax2 = fig.add_axes([0.355, 0.2, 0.18, 0.66])
mm = stats["months"]; ax2.bar(range(1, 13), mm, color=["#5b8db8" if 6 <= m <= 9 else "#9fb7cc" for m in range(1, 13)], width=0.75)
ax2.set_xticks(range(1, 13)); ax2.set_xticklabels("JFMAMJJASOND", fontsize=5.6); ax2.tick_params(axis="x", length=1.5, pad=1.5); ax2.set_ylabel("acquisitions")
ax2.set_title("(b) acquisitions by month", fontsize=7, loc="left")
ax2.text(7.5, max(mm) * 1.02, "monsoon", ha="center", fontsize=5.5, color="#3a6e99")

ax3 = fig.add_axes([0.6, 0.2, 0.17, 0.66])
ax3.hist(np.clip(gaps, 0, 1500), bins=np.arange(0, 1550, 60), color="#9fb7cc", edgecolor="white", linewidth=0.3)
ax3.axvspan(0, 90, color="#e08a2c", alpha=0.15, lw=0); ax3.axvline(np.median(gaps), color="#c0392b", lw=0.8)
ax3.text(np.median(gaps) + 25, ax3.get_ylim()[1] * 0.88, f"median {np.median(gaps):.0f} d", fontsize=5.5, color="#c0392b")
ax3.text(430, ax3.get_ylim()[1] * 0.55, "same season\n(\u226490 d): 11%", fontsize=5, ha="left", color="#a35d14",
         path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
ax3.set_xlabel("days to nearest clear date"); ax3.set_ylabel("cloudy scenes")
ax3.set_title("(c) clear revisits are rare", fontsize=7, loc="left")

ax4 = fig.add_axes([0.83, 0.2, 0.16, 0.66])
TL = [("PLATINUM", "heavy", "#3a6e99"), ("GOLD", "moderate", "#7fa7c9"), ("SILVER", "light", "#c9d9e8")]
comp = {"train": [sum(t for n, t in tiles.items() if split.get(n) == "train" and tier_of(n) == k) for k, _, _ in TL],
        "val": [sum(t for n, t in tiles.items() if split.get(n) == "val" and tier_of(n) == k) for k, _, _ in TL],
        "test": [64 * sum(1 for n in test_pairs if tier_of(n) == k) for k, _, _ in TL]}
stats["split_tier_tiles"] = comp
json.dump(stats, open(os.path.join(HERE, "stats.json"), "w"), indent=1)
for xi, sp in enumerate(comp):
    v = np.array(comp[sp], float); f = v / v.sum(); b = 0
    for (k, lab, col), fr in zip(TL, f):
        ax4.bar(xi, fr, bottom=b, color=col, width=0.62, label=lab if xi == 0 else None); b += fr
    ax4.text(xi, 1.02, f"{round(v.sum()/1e3) if v.sum()>=1e4 else round(v.sum()/1e3,1)}k", ha="center", fontsize=5.5)
ax4.set_xticks(range(3)); ax4.set_xticklabels(list(comp)); ax4.set_ylim(0, 1.12); ax4.set_ylabel("share of tiles")
ax4.legend(fontsize=5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.36), ncol=3, handlelength=0.8, columnspacing=0.6)
ax4.set_title("(d) cloud class by split", fontsize=7, loc="left")
out = os.path.join(HERE, "fig_stats.pdf"); fig.savefig(out, bbox_inches="tight", pad_inches=0.02); fig.savefig(out[:-4] + ".png", dpi=200, bbox_inches="tight")
print("wrote", out)
