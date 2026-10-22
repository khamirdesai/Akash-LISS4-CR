film($("#mv"), null, null, null, $("#mplay"));
tiers($("#tiers"));
stackTables();
wireCopy();

const LAYERS = [["cloudy", "Cloudy input", "false colour"], ["ours", "Release output", "FusionNet R44"], ["target", "Exact target", "same stretch"],
                ["alpha", "Cloud opacity α", "√ scale, 0 to 1"], ["radar", "Sentinel-1 VV", "γ⁰, 20 m"], ["terrain", "Terrain", "GLO-30 hillshade"]];
let EREG = "thin", EIDX = 0;
function showTile() {
  const set = TILES.filter(t => t.regime === EREG), t = set[EIDX % set.length];
  $("#tilepick").innerHTML = set.map((s, k) => `<button aria-label="${k + 1}: benchmark tile ${s.i}" aria-pressed="${k === EIDX % set.length}" data-k="${k}">${k + 1}</button>`).join("");
  $$("#tilepick button").forEach(b => b.addEventListener("click", () => { EIDX = +b.dataset.k; showTile(); }));
  $("#layers").innerHTML = LAYERS.map(([k, lab, sub]) => `<figure>${k === "radar" && !t.radar_ok ? '<div class="none">No radar for this pair</div>' : `<img src="tiles/${t.i}_${k}.jpg" width="512" height="512" loading="lazy" alt="${lab}, benchmark tile ${t.i}">`}<figcaption><b>${lab}</b>${sub}</figcaption></figure>`).join("");
  $("#tmeta").innerHTML = [["Tile", "#" + t.i], ["Regime", t.regime], ["Location", t.location + (t.unseen ? " (unseen)" : "")], ["Clear", t.clear], ["Cloudy", t.cloudy],
    ["Pair class", t.cls], ["Mean α", t.alpha.toFixed(3)], ["Release PSNR", t.psnr.toFixed(2) + " dB"], ["Over the floor", "+" + t.margin.toFixed(2) + " dB"]].map(([a, b]) => `<div><span>${a}</span>${b}</div>`).join("");
}
$$("#eregs button").forEach(b => b.addEventListener("click", () => { $$("#eregs button").forEach(o => o.setAttribute("aria-pressed", String(o === b))); EREG = b.dataset.r; EIDX = 0; showTile(); }));
showTile();

const SNIPS = [
  ["Stream", `import io, numpy as np
from datasets import load_dataset

ds = load_dataset("khamirdesai/Akash-LISS4-CR", "benchmark", split="test", streaming=True)
row = next(iter(ds))
arr = lambda k: np.load(io.BytesIO(row[k]))
print(row["pair_id"], row["regime"], arr("cloudy").shape, arr("radar").shape)`,
   "Streaming reads shard by shard; nothing is downloaded up front."],
  ["PyTorch", `import io, numpy as np, torch
from datasets import load_dataset

ds = load_dataset("khamirdesai/Akash-LISS4-CR", "curated", split="train", streaming=True)
t = lambda r, k: torch.from_numpy(np.load(io.BytesIO(r[k])).astype("float32"))

class Tiles(torch.utils.data.IterableDataset):
    def __iter__(self):
        for r in ds:
            yield {"cloudy": t(r, "cloudy") / 1023, "clear": t(r, "clear") / 1023, "alpha": t(r, "alpha"),
                   "radar": t(r, "radar"), "terrain": t(r, "terrain")}   # radar, terrain: 64 x 64 at 20 m

loader = torch.utils.data.DataLoader(Tiles(), batch_size=16)
batch = next(iter(loader))`,
   "curated and pool store 10-bit DN, so divide by 1023. Training resizes radar and terrain to 256 and divides elevation by 1.5, as tools/loader.py does."],
  ["Score", `hf download khamirdesai/Akash-LISS4-CR --repo-type dataset --include "tools/*" --include "metadata/*" --local-dir akash-liss4-cr
cd akash-liss4-cr
python tools/materialize.py --root akash          # benchmark + realcloud as .npy (needs ~13 GB free)
python tools/score.py --root akash --pred my_method.npy --name "My method"
python tools/score_real.py --root akash --pred my_method_real.npy`,
   "my_method.npy is float [3008, 3, 256, 256] in [0, 1], one row per tile_index. The scorer is the paper's own metric code and reports every regime."],
  ["Subset", `# from the dataset repo's tools/: read any selection straight from the archive, radar and terrain included
python tools/fetch_tiles.py --index pool --cloud-class heavy --limit 20000 --aux --out pool_heavy.npz
python tools/fetch_tiles.py --index curated --split train --limit 5000 --aux --out train_5k.npz`,
   "fetch_tiles.py reproduces the benchmark's targets, radar and terrain bit for bit from the archive."],
  ["Archive", `# one folder of the 4.9 TB archive
hf download khamirdesai/Akash-LISS4-CR-archive --repo-type dataset --include "01_liss4_raw/sorted_b1/*" --local-dir archive
# every training log and best score, no checkpoints
hf download khamirdesai/Akash-LISS4-CR-archive --repo-type dataset --include "04_models_and_runs/runs/**/*.json*" --local-dir archive`,
   "_mirror/listing.parquet lists every file with its SHA-256."]
];
let TAB = 0;
function showTab() {
  $("#tabs").innerHTML = SNIPS.map((s, k) => `<button role="tab" aria-selected="${k === TAB}" data-k="${k}">${s[0]}</button>`).join("");
  $$("#tabs button").forEach(b => b.addEventListener("click", () => { TAB = +b.dataset.k; showTab(); }));
  $("#snippet").textContent = SNIPS[TAB][1]; $("#snipnote").textContent = SNIPS[TAB][2];
}
showTab();

const HF = "https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/";
const PAPER = [
  ["Release cascade: FusionNet R44 + DehazeNet2", "LISS-IV", "34.95", "—", "—", "release/stage1_fusionnet_R44", true],
  ["Cascade warm-start R35", "LISS-IV", "32.82", "—", "—", "liss4/warmstart_R35", true],
  ["FusionNet (ours)", "SEN12MS-CR → LISS-IV", "31.20", "25.37", "32.55", "liss4_equal_budget/fusionnet", true],
  ["GLF-CR", "SEN12MS-CR → LISS-IV", "30.71", "28.41", "31.48", "liss4_equal_budget/glfcr"],
  ["UnCRtainTS", "SEN12MS-CR → LISS-IV", "30.71", "26.22", "31.81", "liss4_equal_budget/uncrtaints"],
  ["DSen2-CR", "SEN12MS-CR → LISS-IV", "30.38", "26.11", "29.36", "liss4_equal_budget/dsen2cr"],
  ["DiffCR", "SEN12MS-CR → LISS-IV", "29.74", "27.51", "29.60", "liss4_equal_budget/diffcr"],
  ["CloudBridge (ours)", "SEN12MS-CR", "—", "—", "32.91", "sen12mscr/cloudbridge", true]
];
$("#paper").innerHTML = PAPER.map((m, k) => `<tr${m[6] ? ` class="ours${k === 0 ? " best" : ""}"` : ""}><td>${m[0]}</td><td>${m[1]}</td><td class="n">${m[2]}</td><td class="n">${m[3]}</td><td class="n">${m[4]}</td><td>${m[1].includes("→") ? `<a href="${HF}${m[5]}.safetensors" target="_blank" rel="noopener">LISS-IV</a> · <a href="${HF}${m[5].replace("liss4_equal_budget", "sen12mscr")}.safetensors" target="_blank" rel="noopener">SEN12MS-CR</a>` : `<a href="${HF}${m[5]}.safetensors" target="_blank" rel="noopener">${m[1] === "SEN12MS-CR" ? "SEN12MS-CR" : "LISS-IV"}</a>`}</td></tr>`).join("");
stackTables();   // label the rows just filled

let F = "all", SORT = null, DIR = 1;
const fmtN = n => n == null ? "—" : n.toLocaleString("en-US");
function showCat() {
  const q = $("#q").value.toLowerCase(), w = $("#wonly").checked;
  let rows = CAT.filter(r => (F === "all" || r[1] === F) && (!w || r[4]) && (!q || (r[0] + " " + r[2] + " " + r[9]).toLowerCase().includes(q)));
  if (SORT !== null) rows = rows.slice().sort((a, b) => { const x = a[SORT], y = b[SORT]; if (x == null) return 1; if (y == null) return -1; return (typeof x === "number" ? x - y : String(x).localeCompare(y)) * DIR; });
  $("#cat tbody").innerHTML = rows.map(r => `<tr><td><a href="${r[8]}" target="_blank" rel="noopener" title="${r[9].replace(/"/g, "&quot;")}">${r[0]}</a>${r[10] ? ` <span class="dup">+${r[10]}</span>` : ""}<div class="fam">${r[1]}</div></td><td class="w">${r[2]}</td><td class="n">${fmtN(r[3])}</td><td class="n">${r[5] == null ? "—" : r[5].toFixed(2)}</td><td>${r[7] ? `<a href="${r[7]}" target="_blank" rel="noopener">safetensors</a>` : `<a href="${r[8]}" target="_blank" rel="noopener">training state</a>`}</td></tr>`).join("");
  $("#catnote").textContent = `${rows.length} of ${CAT.length} checkpoints shown. "+n" marks byte-identical copies at other archive paths. "Run best" is that run's own selection score, so compare it only within a run series. Training states (model, EMA and optimiser) stay in the archive.`;
}
$$("#catctl .seg button").forEach(b => b.addEventListener("click", () => { $$("#catctl .seg button").forEach(o => o.setAttribute("aria-pressed", String(o === b))); F = b.dataset.f; showCat(); }));
$("#wonly").addEventListener("change", showCat);
$("#q").addEventListener("input", showCat);
$$("#cat th.sort").forEach(th => th.addEventListener("click", () => { const s = +th.dataset.s; DIR = SORT === s ? -DIR : (s >= 3 ? -1 : 1); SORT = s; showCat(); }));
showCat();

$("#vlead").textContent = VERIFY.lead;
$("#checks").innerHTML = VERIFY.checks.map(c => `<div><span class="ok${c.ok ? "" : " wait"}" aria-label="${c.ok ? "passed" : "running"}">${c.ok ? "✓" : "…"}</span><div><h3>${c.title}</h3><p>${c.text}</p></div></div>`).join("");
