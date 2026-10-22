const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const root = document.documentElement, redraw = [];
// Sections off screen skip layout (content-visibility) until a jump needs their real heights
if (location.hash) root.classList.add("cv-off");
document.addEventListener("click", e => { if (e.target.closest('a[href^="#"]')) root.classList.add("cv-off"); }, true);

try { const t = localStorage.getItem("akash-theme"); if (t) root.dataset.theme = t; } catch (e) {}
$("#theme").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("akash-theme", root.dataset.theme); } catch (e) {}
  redraw.forEach(f => f());
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redraw.forEach(f => f()));

addEventListener("scroll", () => $("#bar").classList.toggle("scrolled", scrollY > 8), {passive: true});
const navs = $$(".nav a");
const spy = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) navs.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id)); }), {rootMargin: "-40% 0px -55% 0px"});
$$("section[id]").forEach(s => spy.observe(s));

function stackTables() {   // phone layout: each row becomes label/value pairs
  document.querySelectorAll(".tbl.stack table").forEach(t => {
    const h = [...t.querySelectorAll("thead th")].map(th => th.textContent);
    const taken = [];   // columns still held by a cell spanning rows from above
    t.querySelectorAll("tbody tr").forEach((tr, r) => {
      let c = 0;
      [...tr.children].forEach(td => {
        while (taken[c] > r) c++;
        const span = td.colSpan || 1;
        td.setAttribute("data-label", h[c + span - 1] || "");
        if (td.childNodes.length > 1 && !td.querySelector(":scope > .cv")) { const v = document.createElement("span"); v.className = "cv"; v.append(...td.childNodes); td.append(v); }   // one grid cell for mixed content
        for (let k = c; k < c + span; k++) taken[k] = r + (td.rowSpan || 1);
        c += span;
      });
    });
  });
}
function wireCopy(scope) {
  (scope || document).querySelectorAll(".copy").forEach(b => b.addEventListener("click", async () => {
    const pre = b.parentElement.querySelector("pre");
    try { await navigator.clipboard.writeText(pre.innerText); b.textContent = "Copied"; }
    catch (e) { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = "Selected"; }
    setTimeout(() => { b.textContent = "Copy"; }, 1500);
  }));
}

/* a looping video with captions and scene marks kept in step with its clock */
function film(video, caps, capEl, segsEl, playEl) {
  if (!video) return;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const srcs = [...video.querySelectorAll("source[data-src]")];   // the poster paints first; the video loads once the page has
  if (srcs.length) {
    const boot = () => { srcs.forEach(s => { s.src = s.dataset.src; }); video.load(); if (!still) video.play().catch(() => {}); };
    document.readyState === "complete" ? setTimeout(boot, 0) : addEventListener("load", () => setTimeout(boot, 0), {once: true});
  }
  const start = +(video.closest("[data-start]")?.dataset.start || 0);   // skip the opening frames of solid cloud
  if (start) { const go = () => { if (video.currentTime < start) video.currentTime = start; }; video.readyState >= 1 ? go() : video.addEventListener("loadedmetadata", go, {once: true}); }
  const scenes = caps ? caps.scenes : [], dur = caps ? caps.duration : 0;
  if (segsEl) segsEl.innerHTML = scenes.map((s, k) => `<button aria-label="Jump to scene ${k + 1}: ${s.title}" data-k="${k}"><i></i></button>`).join("");
  const bars = segsEl ? [...segsEl.querySelectorAll("i")] : [];
  if (segsEl) segsEl.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { video.currentTime = scenes[+b.dataset.k].t0 + 0.01; video.play(); }));
  let last = -1;
  const tick = () => {
    const t = video.currentTime % (dur || 1e9);
    const k = scenes.findIndex(s => t >= s.t0 && t < s.t1);
    if (k >= 0 && k !== last && capEl) { capEl.innerHTML = `<b>${scenes[k].title}</b><span>${scenes[k].note}</span>`; last = k; }
    bars.forEach((b, j) => { const s = scenes[j]; b.style.width = (t >= s.t1 ? 100 : t <= s.t0 ? 0 : (t - s.t0) / (s.t1 - s.t0) * 100) + "%"; });
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  const icon = p => p ? '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor"><path d="M3 1.5v9l7-4.5z"/></svg>'
                      : '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor"><rect x="2" y="1" width="3" height="10" rx="1"/><rect x="7" y="1" width="3" height="10" rx="1"/></svg>';
  const sync = () => { if (playEl) { playEl.innerHTML = icon(video.paused); playEl.setAttribute("aria-label", video.paused ? "Play the video" : "Pause the video"); } };
  if (playEl) playEl.addEventListener("click", () => { video.paused ? video.play() : video.pause(); });
  video.addEventListener("play", sync); video.addEventListener("pause", sync);
  if (still) { video.removeAttribute("autoplay"); video.pause(); }
  sync();
}

function slider(ba) {
  const top = ba.querySelector(".top"), line = ba.querySelector(".line"), knob = ba.querySelector(".knob");
  const set = p => { p = Math.max(0, Math.min(100, p)); top.style.clipPath = `inset(0 0 0 ${p}%)`; line.style.left = knob.style.left = p + "%"; ba.setAttribute("aria-valuenow", Math.round(p)); };
  const at = e => { const r = ba.getBoundingClientRect(); set((e.clientX - r.left) / r.width * 100); };
  let drag = false;
  ba.addEventListener("pointerdown", e => { drag = true; ba.setPointerCapture(e.pointerId); at(e); });
  ba.addEventListener("pointermove", e => { if (drag) at(e); });
  ba.addEventListener("pointerup", () => { drag = false; });
  ba.addEventListener("keydown", e => { const v = +ba.getAttribute("aria-valuenow"); if (e.key === "ArrowLeft") set(v - 5); if (e.key === "ArrowRight") set(v + 5); });
  set(50);
}

const ARCHIVE_BYTES = 4.9e12;
const TIERS = [
  {name: "Evaluate", cfg: "benchmark + realcloud", bytes: 3.43e9, size: "3.4 GB", count: "3,008 + 259", unit: "tiles", stream: false,
   what: "The exact-ground-truth benchmark and the real-cloud set, bit-identical to the arrays the paper scored. Report this number.",
   inside: ["3,008 test tiles with exact, same-date targets", "259 tiles under real cloud", "Thin, ordinary and opaque regimes; 576 tiles at unseen places"],
   cmd: '<span class="k">from</span> datasets <span class="k">import</span> load_dataset\nds = load_dataset(<span class="s">"khamirdesai/Akash-LISS4-CR"</span>, <span class="s">"benchmark"</span>,\n                  split=<span class="s">"test"</span>)'},
  {name: "Train", cfg: "curated", bytes: 7.57e10, size: "75.7 GB", count: "244,473", unit: "tiles", stream: true,
   what: "The paper's own training, validation and test-pair tiles, ready to train on.",
   inside: ["166,319 train, 62,799 validation, 15,355 test-pair tiles", "Radar, terrain and cloud opacity on every tile", "Per-band harmonisation, coherence flag and weight"],
   cmd: 'ds = load_dataset(<span class="s">"khamirdesai/Akash-LISS4-CR"</span>, <span class="s">"curated"</span>,\n                  split=<span class="s">"train"</span>, streaming=True)'},
  {name: "Pretrain", cfg: "pool", bytes: 7.92e11, size: "0.79 TB", count: "2,546,219", unit: "tiles", stream: true,
   what: "Every distinct tile that shares no acquisition with the test pairs, so a model pretrained on it can still be scored fairly.",
   inside: ["413 pairs at 52 locations", "Radar, terrain and cloud opacity on every tile", "No test acquisition"],
   cmd: 'ds = load_dataset(<span class="s">"khamirdesai/Akash-LISS4-CR"</span>, <span class="s">"pool"</span>,\n                  split=<span class="s">"train"</span>, streaming=True)'},
  {name: "Everything", cfg: "archive", bytes: 4.9e12, size: "4.90 TB", count: "80,275", unit: "files", stream: false, repo: "archive",
   what: "The whole project archive at its original paths, for new tasks, new tilings and full provenance.",
   inside: ["Raw NRSC LISS-IV scenes", "Every tile shard; radar and terrain stores", "Every training run, checkpoint and log"],
   cmd: 'hf download khamirdesai/Akash-LISS4-CR-archive \\\n  --repo-type dataset --include <span class="s">"01_liss4_raw/phase_a/*"</span> \\\n  --local-dir archive'}
];
const dur = s => s < 3600 ? `≈ ${Math.max(1, Math.round(s / 60))} min` : s < 86400 ? `≈ ${(s / 3600).toFixed(s < 36000 ? 1 : 0)} h` : `≈ ${(s / 86400).toFixed(1)} days`;
const share = f => f >= 1 ? "100%" : `${f < 0.01 ? (f * 100).toFixed(2) : f < 0.1 ? (f * 100).toFixed(1) : Math.round(f * 100)}%`;
function tierCite(t) {
  const D = (typeof DOIS !== "undefined" && DOIS) || {};
  const doi = t.repo === "archive" ? D.archive : D.dataset;
  const name = t.repo === "archive" ? "the archive" : "the dataset";
  return doi ? `Cite ${name}, <a href="https://doi.org/${doi}" target="_blank" rel="noopener">doi:${doi}</a>, and the paper. <a href="#cite">BibTeX</a>`
             : `Cite the dataset${D.dataset ? `, <a href="https://doi.org/${D.dataset}" target="_blank" rel="noopener">doi:${D.dataset}</a>,` : ""} and the paper. <a href="#cite">BibTeX</a>`;
}
function tiers(el) {
  const one = matchMedia("(max-width: 720px)");
  el.setAttribute("aria-label", "Dataset tiers");
  el.innerHTML = TIERS.map((t, i) => {
    const f = t.bytes / ARCHIVE_BYTES;
    return `<button class="tcard" id="tier-tab-${i}" aria-controls="tier-panel" aria-pressed="false">
      <span class="tname">${t.name}</span><span class="tcfg">${t.cfg}</span>
      <span class="tcount">${t.count}</span><span class="tunit">${t.unit}</span>
      <span class="tspec"><span>Size</span><b>${t.size}</b><span>Share of archive</span><b>${share(f)}</b><span>Download, 100 Mbit/s</span><b>${dur(t.bytes * 8 / 1e8)}</b></span>
    </button>`; }).join("") + `<div class="tpanel" role="region" aria-live="polite" id="tier-panel"></div>`;
  const tabs = [...el.querySelectorAll(".tcard")], panel = el.querySelector(".tpanel");
  function pick(i, focus) {
    const t = TIERS[i];
    tabs.forEach((b, k) => { b.setAttribute("aria-pressed", k === i); b.style.order = 2 * k; });
    panel.setAttribute("aria-labelledby", tabs[i].id);
    panel.style.order = one.matches ? 2 * i + 1 : 99;
    panel.innerHTML = `<div class="tpl"><p class="twhat">${t.what}</p><ul class="tin">${t.inside.map(x => `<li>${x}</li>`).join("")}</ul>
        <p class="tcite">${tierCite(t)}</p></div>
      <div class="tpr"><div class="code"><button class="copy">Copy</button><pre>${t.cmd}</pre></div>
        <p class="small">${t.stream ? "Streaming reads shard by shard, so nothing is downloaded up front." : t.repo === "archive" ? "Use <code>--include</code> to take one folder at a time; the folder guide is on the archive card." : "Downloads once and is cached."}</p></div>`;
    wireCopy(panel);
    if (focus) tabs[i].focus();
  }
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => pick(i));
    b.addEventListener("keydown", e => {
      const n = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (n) { e.preventDefault(); pick((i + n + tabs.length) % tabs.length, true); }
    });
  });
  one.addEventListener("change", () => pick(tabs.findIndex(b => b.getAttribute("aria-pressed") === "true")));
  pick(0);
}
