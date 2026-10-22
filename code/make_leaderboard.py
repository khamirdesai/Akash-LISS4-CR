"""Rewrite the dataset card's leaderboard from bench_summary.json and copy the per-tile scores into the release."""
import json, os, re, shutil
os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = json.load(open("bench_summary.json"))
R = "release/akash-liss4-cr"
rows = [("Cloudy input", "Cloudy input"), ("Mean-colour floor", "Mean-colour floor"), ("Inpainting (Telea)", "Inpainting (Telea)")]
for k in ("DSen2-CR", "GLF-CR", "UnCRtainTS", "DiffCR"):
    rows.append((f"{k}, SEN12MS-CR checkpoint, zero-shot", f"{k} (S2, zero-shot)"))
rows.append(("FusionNet (ours), SEN12MS-CR checkpoint, zero-shot", "FusionNet (S2, zero-shot)"))
for k in ("DSen2-CR", "GLF-CR", "UnCRtainTS", "DiffCR"):
    rows.append((f"{k}, equal-budget LISS-IV fine-tune", f"{k} (LISS-IV ft)"))
rows.append(("FusionNet (ours), equal-budget LISS-IV fine-tune", "FusionNet (LISS-IV ft)"))
rows += [("Our cascade, warm-start", "R35 Stage A"), ("Our cascade, release", "R44 (shipped)")]
L = ["| method | PSNR | cPSNR | SSIM | SAM | detail | thin | ordinary | opaque | unseen loc. |", "|---|---|---|---|---|---|---|---|---|---|"]
missing = []
for lab, k in rows:
    if k not in s: missing.append(k); continue
    a = s[k]["all"]; g = s[k]
    L.append(f"| {lab} | {a['psnr']:.2f} | {a['psnr_cloud']:.2f} | {a['ssim']:.3f} | {a['sam']:.2f} | {a['detail']:.2f} | "
             f"{g['thin']['psnr']:.2f} | {g['ordinary']['psnr']:.2f} | {g['opaque']['psnr']:.2f} | {g['unseen']['psnr']:.2f} |")
table = "\n".join(L)
p = f"{R}/README.md"; t = open(p).read()
a = t.index("## Leaderboard (fixed benchmark, 3,008 tiles)"); b = t.index("Regime columns are PSNR.")
note = ("Equal-budget fine-tunes start from each method's SEN12MS-CR checkpoint and get the same LISS-IV training tiles, "
        "transplant generator, 1,000 iterations, batch, crop, optimiser and schedule, each with its own loss.\n\n")
t = t[:a] + "## Leaderboard (fixed benchmark, 3,008 tiles)\n\n" + table + "\n\n" + note + t[b:]
open(p, "w").write(t)
os.makedirs(f"{R}/benchmark_scores", exist_ok=True)
for lab, k in rows:
    f = "bench/" + k.replace("/", "_").replace(" ", "_") + ".json"
    if os.path.exists(f): shutil.copy(f, f"{R}/benchmark_scores/")
shutil.copy("bench_summary.json", f"{R}/benchmark_scores/summary.json")
print("leaderboard rows:", len(L) - 2, "missing:", missing)
