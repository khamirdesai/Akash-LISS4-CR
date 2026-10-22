"""Table 2 (camera-ready): reference points; published models after the equal-budget LISS-IV adaptation, with
their zero-shot PSNR in the last column; our curriculum models; the release's margin over the floor."""
import json, sys, numpy as np
SUM = sys.argv[1] if len(sys.argv) > 1 else "bench_summary.json"; OUT = sys.argv[2] if len(sys.argv) > 2 else "tab_main.tex"
s = json.load(open(SUM)); bt = s["_boot"]
PUB = [("DSen2-CR~\\cite{meraner2020dsen2cr}", "DSen2-CR"), ("GLF-CR~\\cite{xu2022glfcr}", "GLF-CR"),
       ("UnCRtainTS~\\cite{ebel2023uncrtaints}", "UnCRtainTS"), ("DiffCR~\\cite{zou2024diffcr}", "DiffCR"),
       ("\\fusionnet\\ (ours)", "FusionNet")]
groups = [("Reference points", [("Cloudy input", "Cloudy input", None), ("\\emph{Mean-colour floor}", "Mean-colour floor", None),
                                ("Inpainting~\\cite{telea2004inpainting}", "Inpainting (Telea)", None)]),
          ("Sentinel-2 models, equal-budget LISS-IV adaptation", [(lab, f"{k} (LISS-IV ft)", f"{k} (S2, zero-shot)") for lab, k in PUB]),
          ("Our LISS-IV curriculum", [("Warm-start", "R35 Stage A", None), ("Release", "R44 (shipped)", None)])]
groups = [(t, [r for r in rows if r[1] in s]) for t, rows in groups]; groups = [g for g in groups if g[1]]
cols = [("all", "psnr", 2, 1), ("all", "psnr_cloud", 2, 1), ("all", "ssim", 3, 1), ("all", "sam", 2, -1),
        ("all", "ndvi_cloud", 3, -1), ("all", "detail", 2, 0), ("thin", "psnr", 2, 1), ("ordinary", "psnr", 2, 1),
        ("opaque", "psnr", 2, 1), ("unseen", "psnr", 2, 1)]
learned = [k for t, rows in groups if t != "Reference points" for _, k, _ in rows]
best = {}
for g, m, d, sign in cols:
    v = {k: s[k][g][m] for k in learned}
    best[(g, m)] = (max(v, key=v.get) if sign == 1 else min(v, key=v.get) if sign == -1 else min(v, key=lambda k: abs(v[k] - 1)))
zs_keys = [z for t, rows in groups for _, _, z in rows if z and z in s]
zs_best = max(zs_keys, key=lambda z: s[z]["all"]["psnr"]) if zs_keys else None
L = []
for gi, (title, rows) in enumerate(groups):
    if gi: L.append("    \\midrule")
    L.append(f"    \\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
    for lab, k, z in rows:
        cells = []
        for g, m, d, sign in cols:
            v = s[k][g][m]
            c = "0" if (k == "Mean-colour floor" and m == "detail") else f"{v:.{d}f}"
            if v < 10 and d == 2 and m in ("psnr", "psnr_cloud"): c = "\\phantom{0}" + c
            if best.get((g, m)) == k: c = f"\\textbf{{{c}}}"
            if k == "Mean-colour floor": c = f"\\emph{{{c}}}"
            cells.append(c)
        cells.append(f"{s[z]['all']['psnr']:.2f}" if z and z in s else "")
        L.append(f"    {lab} & " + " & ".join(cells) + " \\\\")
rel = "R44 (shipped)"
def ci(reg):
    b = bt[f"{rel} - floor [{reg}]"]; f = lambda x: f"{x:+.2f}".replace("+", "{+}").replace("-", "{-}")
    return f"${f(b['mean'])}$", f"\\tiny$[{f(b['lo'])},{f(b['hi'])}]$"
L.append("    \\midrule")
a = {r: ci(r) for r in ("all", "thin", "ordinary", "opaque")}
L.append("    Release ${-}$ floor & " + a["all"][0] + " & \\multicolumn{5}{l}{" + a["all"][1] + "\\ \\footnotesize pair bootstrap, $95\\%$} & "
         + " & ".join(a[r][0] for r in ("thin", "ordinary", "opaque")) + f" & ${s[rel]['unseen']['psnr']-s['Mean-colour floor']['unseen']['psnr']:+.2f}$".replace("+", "{+}") + " & \\\\")
L.append("     & & \\multicolumn{5}{l}{} & " + " & ".join(a[r][1] for r in ("thin", "ordinary", "opaque")) + " & & \\\\")
body = "\n".join(L)
n = s["Mean-colour floor"]["all"]["n"]; nu = s["Mean-colour floor"]["unseen"]["n"]
tex = r"""\begin{table*}[t]
  \centering
  \caption{\textbf{The \dataset\ benchmark.} All $%s$ exact-GT tiles of the $47$ acquisition-disjoint
  test pairs; every method gets the same cloudy tile, radar, terrain and reference cloud mask and the
  same composite. cPSNR is PSNR inside cloud; \emph{detail} is $\lvert\nabla\hat{y}\rvert/\lvert\nabla y\rvert$
  ($1$ ideal, a flat fill $0$); regimes have about $1{,}000$ tiles each and the \emph{unseen} column the
  $%s$ tiles of the nine pairs at locations absent from training. Sentinel-2 models are fine-tuned under
  one equal LISS-IV budget (Sec.~\ref{sec:experiments}); the last column is their PSNR applied zero-shot
  from SEN12MS-CR. The \emph{mean-colour floor} paints the target's own mean colour and reconstructs
  nothing; \textbf{bold} is the best learned model. Under opaque cloud no model reaches the floor.}
  \label{tab:main}
  \small
  \setlength{\tabcolsep}{3.7pt}
  \begin{tabular}{@{}l cccccc @{\hskip 7pt} ccc @{\hskip 7pt} c @{\hskip 7pt} c@{}}
    \toprule
    & \multicolumn{6}{c}{all tiles} & \multicolumn{3}{c}{PSNR by regime} & unseen & zero-shot \\
    \cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-11}\cmidrule(l){12-12}
    Method & PSNR & cPSNR & SSIM & SAM\,$\downarrow$ & NDVI\,$\downarrow$ & detail & thin & ordinary & opaque & PSNR & PSNR \\
    \midrule
%s
    \bottomrule
  \end{tabular}
\end{table*}
""" % (f"{n:,}".replace(",", "{,}"), nu, body)
open(OUT, "w").write(tex); print(tex[-900:])
