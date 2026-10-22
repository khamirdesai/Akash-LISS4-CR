film($("#hv"), HERO_CAPS, $("#hcap"), $("#hsegs"), $("#hplay"));
if ($("#tiers")) tiers($("#tiers"));
wireCopy();

const LB = [
  ["Cloudy input","ref",13.980,8.040,0.498,18.640,1.191,23.335,11.296,7.301,13.873,null],
  ["Mean-colour floor","floor",33.074,33.118,0.894,4.874,0.000,33.028,33.179,33.017,31.576,null],
  ["Inpainting (Telea)","ref",15.790,11.051,0.536,17.564,0.993,23.336,16.725,7.301,15.720,null],
  ["DSen2-CR","base",30.381,29.359,0.878,7.297,0.657,31.626,30.366,29.150,29.993,26.115],
  ["GLF-CR","base",30.715,29.877,0.881,6.914,0.552,31.701,30.982,29.460,30.296,28.409],
  ["UnCRtainTS","base",30.715,29.813,0.882,7.137,0.523,31.800,30.915,29.428,30.329,26.221],
  ["DiffCR","base",29.736,28.415,0.857,8.841,0.766,31.388,29.663,28.157,29.276,27.506],
  ["FusionNet (ours, fine-tuned)","base",31.198,30.681,0.890,6.067,0.514,31.897,32.090,29.606,30.865,25.365],
  ["Cascade warm-start (ours)","ours",32.815,31.898,0.901,5.622,0.581,34.284,34.977,29.180,32.384,null],
  ["Cascade release (ours)","ours",34.946,32.324,0.918,4.041,0.855,38.143,35.801,30.890,34.437,null]
];
const COL = {all: 2, thin: 7, ordinary: 8, opaque: 9, unseen: 10};
const NAME = {all: "all 3,008 tiles", thin: "thin cloud", ordinary: "ordinary cloud", opaque: "opaque cloud", unseen: "the 576 tiles at unseen locations"};
const tip = $("#tip"), sgn = d => (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(2);
let REG = "all";

function draw() {
  const svg = $("#fc"), j = COL[REG], floor = LB[1][j];
  const rows = LB.filter(r => r[1] === "base" || r[1] === "ours").map(r => ({name: r[0], kind: r[1], v: r[j], d: r[j] - floor})).sort((a, b) => b.d - a.d);
  const W = Math.round(Math.max(330, Math.min(1100, svg.parentElement.clientWidth || 1100))), small = W < 640;
  const L = small ? 44 : 250, R = small ? 44 : 70, top = 44, rh = small ? 46 : 42, H = top + rows.length * rh + 34, fs = small ? 12.5 : 14.5;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const lo = Math.min(-4, Math.floor(Math.min(...rows.map(r => r.d)))), hi = Math.max(4, Math.ceil(Math.max(...rows.map(r => r.d))));
  const x = v => L + (v - lo) / (hi - lo) * (W - L - R), step = hi - lo > 10 || small ? 2 : 1;
  let s = "";
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
    s += `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 6}" y2="${H - 28}" stroke="${css("--rule")}"/>`;
    s += `<text x="${x(t)}" y="${H - 9}" text-anchor="middle" font-size="12.5" fill="${css("--ink-3")}">${t > 0 ? "+" : t < 0 ? "−" : ""}${Math.abs(t)}</text>`;
  }
  s += `<text x="${W - 6}" y="${H - 9}" text-anchor="end" font-size="12.5" fill="${css("--ink-3")}">dB</text>`;
  rows.forEach((r, i) => {
    const y = top + i * rh, w = Math.abs(x(r.d) - x(0)), ours = r.kind === "ours";
    s += `<g class="row" data-i="${i}"><rect x="0" y="${y}" width="${W}" height="${rh}" fill="transparent"/>`;
    const by = small ? y + 22 : y + 12, bh = small ? 12 : rh - 24, ty = small ? by + 10 : y + rh / 2 + 5;   // phones: name above the bar
    s += `<text x="${small ? 4 : L - 10}" y="${small ? y + 15 : y + rh / 2 + 5}" text-anchor="${small ? "start" : "end"}" font-size="${fs}" fill="${ours ? css("--ink") : css("--ink-2")}" font-weight="${ours ? 600 : 400}"${small ? ` paint-order="stroke" stroke="${css("--card")}" stroke-width="5" stroke-linejoin="round"` : ""}>${r.name}</text>`;
    s += `<rect x="${Math.min(x(0), x(r.d))}" y="${by}" width="${Math.max(w, 2)}" height="${bh}" rx="3" fill="${ours ? css("--accent") : css("--base")}"/>`;
    s += `<text x="${r.d >= 0 ? x(r.d) + 8 : x(r.d) - 8}" y="${ty}" text-anchor="${r.d >= 0 ? "start" : "end"}" font-size="${small ? 11.5 : 13.5}" fill="${css("--ink")}">${sgn(r.d)}</text></g>`;
  });
  s += `<line x1="${x(0)}" x2="${x(0)}" y1="${top - 18}" y2="${H - 28}" stroke="${css("--floor")}" stroke-width="2"/>`;
  s += `<text x="${small ? W - 4 : x(0) + 8}" y="${top - 22}" text-anchor="${small ? "end" : "start"}" font-size="${small ? 11.5 : 13}" fill="${css("--floor")}">mean-colour floor, ${floor.toFixed(2)} dB</text>`;
  svg.innerHTML = s;
  svg.querySelectorAll(".row").forEach(g => {
    const r = rows[+g.dataset.i];
    g.addEventListener("pointermove", e => { tip.hidden = false; tip.innerHTML = `<b>${r.name}</b><br>${r.v.toFixed(2)} dB on ${NAME[REG]}<br>${sgn(r.d)} dB against the floor`; tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + "px"; tip.style.top = (e.clientY + 14) + "px"; });
    g.addEventListener("pointerleave", () => { tip.hidden = true; });
  });
  const above = rows.filter(r => r.d > 0).map(r => r.name);
  $("#fcnote").textContent = (above.length ? `${above.length} of ${rows.length} methods clear the floor on ${NAME[REG]}: ${above.join(", ")}.` : `No method clears the floor on ${NAME[REG]}.`) + " The cloudy input and classical inpainting sit 17 to 26 dB below it; they are in the table.";
}
$$("#regs button").forEach(b => b.addEventListener("click", () => { $$("#regs button").forEach(o => o.setAttribute("aria-pressed", String(o === b))); REG = b.dataset.r; draw(); }));
redraw.push(draw); draw();
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(draw, 120); });

$("#lb tbody").innerHTML = LB.map(r => {
  const fl = {7: 33.028, 8: 33.179, 9: 33.017};
  const cls = r[1] === "floor" ? "floor" : r[1] === "ours" ? "ours" + (r[0].includes("release") ? " best" : "") : "";
  return `<tr class="${cls}"><td>${r[0]}</td>` + r.slice(2).map((v, k) => {
    const j = k + 2, c = fl[j] && r[1] !== "floor" && v !== null ? (v > fl[j] ? " above" : " below") : "";
    return `<td class="n${c}">${v === null ? "—" : v.toFixed(j === 4 ? 3 : 2)}</td>`;
  }).join("") + "</tr>";
}).join("");

const HF = "https://huggingface.co/khamirdesai/Akash-LISS4-CR-models/blob/main/";
const MODELS = [
  ["release/stage1_fusionnet_R44","Release stage 1: FusionNet with radar and terrain guidance","34.95","113,966,603"],
  ["release/stage2_dehazenet2","Release stage 2: cloud-guided, Ångström-constrained dehazer","cascade","3,406,997"],
  ["liss4/warmstart_R35","Warm-start of the curriculum","32.82","113,772,395"],
  ["liss4/dev_R46_texture","Texture-tuned development checkpoint (Figures 1, 8)","—","113,966,603"],
  ["liss4/dev_d_ref_psnr_optimal","PSNR-optimal development checkpoint","—","113,966,603"],
  ["liss4/dehazenet_v1_fixed_alpha","Superseded fixed-α DehazeNet v1","—","1,739,110"],
  ["liss4_equal_budget/fusionnet","FusionNet, equal-budget LISS-IV fine-tune","31.20","69,398,452"],
  ["liss4_equal_budget/glfcr","GLF-CR, equal-budget fine-tune","30.71","7,430,931"],
  ["liss4_equal_budget/uncrtaints","UnCRtainTS, equal-budget fine-tune","30.71","7,431,078"],
  ["liss4_equal_budget/dsen2cr","DSen2-CR, equal-budget fine-tune","30.38","3,698,947"],
  ["liss4_equal_budget/diffcr","DiffCR, equal-budget fine-tune","29.74","8,799,843"],
  ["sen12mscr/cloudbridge","CloudBridge, SEN12MS-CR 32.91 dB (variant, not in the cascade)","—","8,799,843"],
  ["sen12mscr/fusionnet","FusionNet, SEN12MS-CR 32.55 dB","25.37 zs","69,398,452"],
  ["sen12mscr/uncrtaints","UnCRtainTS, SEN12MS-CR 31.81 dB","26.22 zs","7,431,078"],
  ["sen12mscr/glfcr","GLF-CR, SEN12MS-CR 31.48 dB","28.41 zs","7,430,931"],
  ["sen12mscr/diffcr","DiffCR, SEN12MS-CR 29.60 dB","27.51 zs","8,799,843"],
  ["sen12mscr/dsen2cr","DSen2-CR, SEN12MS-CR 29.36 dB","26.11 zs","3,698,947"]
];
$("#mtab").innerHTML = MODELS.map(m => `<tr${m[0].startsWith("release/stage1") ? ' class="ours best"' : ""}><td><a href="${HF}${m[0]}.safetensors" target="_blank" rel="noopener">${m[0]}</a></td><td class="w">${m[1]}</td><td class="n">${m[2]}</td><td class="n">${m[3]}</td></tr>`).join("");

/* compare viewer: three scenes and the twelve benchmark tiles */
const SCN = [
  {k: "river", t: "Teesta river, 97% cloud", b: "assets/hero_river_before.jpg", a: "assets/hero_river_after.jpg",
   note: "20 Jun 2025, south-east of Siliguri, ≈6.6 km at 5 m. Map mode: the ground comes from the 4 Dec 2023 archive pass, fused with radar."},
  {k: "ridges", t: "Ridges east of Gangtok", b: "assets/hero_before.jpg", a: "assets/hero_after.jpg",
   note: "27 Jan 2025, partial cloud, ≈20 km at 20 m. Map mode with the texture-tuned checkpoint; the faint grey patch is where the cloud bank was."},
  {k: "channel", t: "Braided channel, 97% cloud", b: "assets/hero_channel_before.jpg", a: "assets/hero_channel_after.jpg",
   note: "20 Jun 2025, near Siliguri. Map mode, as above."}
];
let CUR = {kind: "tile", i: TILES.findIndex(t => t.i === 1621)}, RIGHT = "ours";
function view() {
  const L = $("#baL"), R = $("#baR"), seg = $("#rside");
  if (CUR.kind === "scene") {
    const s = SCN[CUR.i]; L.src = s.b; R.src = s.a; L.alt = "Delivered scene: " + s.t; R.alt = "Our map-mode product of the same scene";
    $("#tagL").textContent = "Delivered"; $("#tagR").textContent = "Our product"; seg.style.visibility = "hidden";
    $("#vtitle").textContent = s.t; $("#vnote").textContent = s.note; $("#vkv").innerHTML = "";
  } else {
    const t = TILES[CUR.i]; seg.style.visibility = "visible";
    L.src = `tiles/${t.i}_cloudy.jpg`; R.src = `tiles/${t.i}_${RIGHT}.jpg`;
    L.alt = `Benchmark tile ${t.i}, cloudy input`; R.alt = `Benchmark tile ${t.i}, ${RIGHT === "ours" ? "release output" : "exact target"}`;
    $("#tagL").textContent = "Cloudy input"; $("#tagR").textContent = RIGHT === "ours" ? "Our output" : "Exact target";
    $("#vtitle").textContent = `Benchmark tile ${t.i}`; $("#vnote").textContent = `${t.regime[0].toUpperCase() + t.regime.slice(1)} cloud at ${t.location}${t.unseen ? ", a location never seen in training" : ""}.`;
    $("#vkv").innerHTML = [["Clear date", t.clear], ["Cloudy date", t.cloudy], ["Mean opacity", t.alpha.toFixed(2)], ["Release PSNR", t.psnr.toFixed(2) + " dB"], ["Over the floor", "+" + t.margin.toFixed(2) + " dB"]].map(([a, b]) => `<span>${a}</span><b>${b}</b>`).join("");
  }
  $$("#vthumbs button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.kind === CUR.kind && +b.dataset.i === CUR.i)));
}
$("#vthumbs").innerHTML = SCN.map((s, i) => `<button data-kind="scene" data-i="${i}" aria-label="${s.t}"><img src="${s.a}" alt="" loading="lazy"></button>`).join("") +
  TILES.map((t, i) => `<button data-kind="tile" data-i="${i}" aria-label="Benchmark tile ${t.i}, ${t.regime} cloud"><img src="tiles/${t.i}_target.jpg" alt="" loading="lazy"></button>`).join("");
$$("#vthumbs button").forEach(b => b.addEventListener("click", () => { CUR = {kind: b.dataset.kind, i: +b.dataset.i}; view(); }));
$$("#rside button").forEach(b => b.addEventListener("click", () => { $$("#rside button").forEach(o => o.setAttribute("aria-pressed", String(o === b))); RIGHT = b.dataset.v; view(); }));
slider($("#ba")); view();
