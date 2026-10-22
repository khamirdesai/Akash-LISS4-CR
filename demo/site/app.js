/* Akash-LISS4-CR Explorer.
   Every image on this page is an archived output of our pipeline (or its input), georeferenced by
   demo/build_assets.py; the numbers come from data.js, which that script computed from the outputs.
   All motion runs on one clock: real time normally, a stepped virtual clock under ?rec=1 so the
   recorder can capture every frame exactly. */
(function () {
  "use strict";
  const D = window.AKASH;
  const REC = /[?&]rec=1/.test(location.search);
  if (REC) document.body.classList.add("rec");
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  // ------------------------------------------------------------------ clock + tweens
  const Clock = { t: 0, virtual: REC, now() { return this.virtual ? this.t : performance.now(); } };
  const ease = { io: (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2), lin: (p) => p,
                 out: (p) => 1 - Math.pow(1 - p, 3) };
  let tweens = [];
  let raf = null;
  function step() {
    const n = Clock.now();
    const done = [];
    tweens = tweens.filter((w) => {
      const p = w.dur <= 0 ? 1 : Math.min(1, Math.max(0, (n - w.t0) / w.dur));
      w.fn(w.ease(p));
      if (p >= 1) { done.push(w); return false; }
      return true;
    });
    done.forEach((w) => w.res());
  }
  function kick() {
    if (Clock.virtual || raf) return;
    const loop = () => { step(); raf = tweens.length ? requestAnimationFrame(loop) : null; };
    raf = requestAnimationFrame(loop);
  }
  function tween(dur, fn, e) {
    return new Promise((res) => { tweens.push({ t0: Clock.now(), dur, fn, ease: e || ease.io, res }); kick(); });
  }
  const lerp = (a, b, p) => a + (b - a) * p;

  // ------------------------------------------------------------------ map + basemap
  const map = L.map("map", { zoomSnap: 0, zoomDelta: 0.5, wheelPxPerZoomLevel: 110, zoomAnimation: !REC,
    fadeAnimation: false, markerZoomAnimation: !REC, inertia: !REC, preferCanvas: true, zoomControl: false,
    minZoom: 5.5, maxZoom: 15, maxBounds: [[19.5, 83.5], [31.3, 99.5]], maxBoundsViscosity: 0.8 });
  L.control.zoom({ position: "bottomright" }).addTo(map);
  L.control.scale({ position: "bottomright", imperial: false, maxWidth: 160 }).addTo(map);
  map.attributionControl.setPrefix(false).addAttribution(
    "Basemap: Natural Earth · LISS-IV: ISRO/NRSC · Sentinel-1: ESA Copernicus · GLO-30: Copernicus DEM");
  [["ov-before", 410], ["ov-input", 415], ["ov-after", 420], ["ov-trust", 430], ["ov-line", 440]].forEach(([n, z]) => {
    map.createPane(n).style.zIndex = z; map.getPane(n).style.pointerEvents = "none";
  });
  const bm = D.basemap;
  L.geoJSON(bm.states, { interactive: false, style: (f) => ({
    fillColor: f.properties.ne ? "#e3e8f3" : "#f8f9fb", fillOpacity: 1,
    color: f.properties.ne ? "#97a1b8" : "#d6dae2", weight: f.properties.ne ? 1.1 : 0.7 }) }).addTo(map);
  L.geoJSON(bm.rivers, { interactive: false, style: (f) => ({
    color: "#86b6e2", weight: (f.properties.rank || 9) <= 5 ? 2.6 : 1.4, opacity: 0.95 }) }).addTo(map);
  L.geoJSON(bm.borders, { interactive: false, style: () => ({ color: "#6f7891", weight: 1.7, dashArray: "7 5", fill: false }) }).addTo(map);
  const label = (ll, txt, cls) => L.marker(ll, { interactive: false, icon: L.divIcon({ className: "", iconSize: null,
    html: `<div class="lbl ${cls || ""}" style="transform:translate(-50%,-50%)">${txt}</div>` }) }).addTo(map);
  [[[27.55, 90.45], "Bhutan"], [[28.05, 86.2], "Nepal"], [[23.85, 90.25], "Bangladesh"], [[22.9, 95.7], "Myanmar"],
   [[29.6, 91.9], "China"]].forEach(([ll, t]) => label(ll, t, "country"));
  [[[27.95, 94.2], "Arunachal Pradesh"], [[26.35, 92.75], "Assam"], [[25.75, 91.05], "Meghalaya"], [[26.05, 94.45], "Nagaland"],
   [[24.55, 93.75], "Manipur"], [[23.2, 92.75], "Mizoram"], [[23.55, 91.6], "Tripura"], [[27.62, 88.4], "Sikkim"]]
    .forEach(([ll, t]) => label(ll, t));
  D.cities.forEach((c) => {
    L.marker([c.lat, c.lon], { interactive: false, icon: L.divIcon({ className: "", iconSize: [9, 9], html: '<div class="dot"></div>' }) }).addTo(map);
    label([c.lat - 0.11, c.lon], c.name, "city");
  });
  const HOME = [[22.2, 87.6], [29.3, 96.9]];
  map.fitBounds(HOME, { animate: false });
  const coords = $("#coords");
  const showLL = (ll) => { coords.textContent = `${ll.lat.toFixed(4)}° N   ${ll.lng.toFixed(4)}° E`; };
  map.on("mousemove", (e) => { if (!REC) showLL(e.latlng); });
  showLL(map.getCenter());

  // ------------------------------------------------------------------ camera (tweened, identical live and recorded)
  function flyTo(bounds, dur, pad) {
    const tgt = map.getBoundsZoom(L.latLngBounds(bounds), false, L.point(pad || 60, pad || 60));
    const c1 = L.latLngBounds(bounds).getCenter(); const c0 = map.getCenter(); const z0 = map.getZoom();
    const z1 = Math.min(tgt, map.getMaxZoom());
    const dip = Math.max(0, Math.min(1.2, map.distance(c0, c1) / 120000)) ;
    return tween(dur || 2200, (p) => {
      const z = lerp(z0, z1, p) - dip * Math.sin(Math.PI * p);
      map.setView([lerp(c0.lat, c1.lat, p), lerp(c0.lng, c1.lng, p)], z, { animate: false });
    });
  }

  // ------------------------------------------------------------------ state
  const S = { scene: null, ctx: null, revealed: false, ratio: 0, trust: false, layer: "liss4", ov: {}, tile: null };
  const divider = $("#divider");
  function clip() {
    const panes = [map.getPane("ov-after"), map.getPane("ov-trust")];
    if (!S.revealed) { panes.forEach((p) => (p.style.clip = "rect(0px,0px,0px,0px)")); divider.hidden = true; return; }
    const size = map.getSize(); const nw = map.containerPointToLayerPoint([0, 0]); const se = map.containerPointToLayerPoint(size);
    const x = nw.x + size.x * S.ratio;
    panes.forEach((p) => (p.style.clip = `rect(${nw.y}px, ${x}px, ${se.y}px, ${nw.x}px)`));
    divider.hidden = false; divider.style.left = size.x * S.ratio + "px";
    divider.querySelector(".tagl").style.opacity = S.ratio > 0.16 ? 1 : 0;
    divider.querySelector(".tagr").style.opacity = S.ratio < 0.84 ? 1 : 0;
  }
  map.on("move zoom viewreset resize zoomend", clip);
  clip();
  function setRatio(r) { S.ratio = Math.max(0, Math.min(1, r)); clip(); }

  // live: drag the knob
  const knob = divider.querySelector(".knob");
  knob.addEventListener("pointerdown", (e) => {
    e.preventDefault(); map.dragging.disable(); knob.setPointerCapture(e.pointerId);
    const mv = (ev) => { const r = $("#map").getBoundingClientRect(); setRatio((ev.clientX - r.left) / r.width); };
    const up = () => { map.dragging.enable(); knob.removeEventListener("pointermove", mv); knob.removeEventListener("pointerup", up); };
    knob.addEventListener("pointermove", mv); knob.addEventListener("pointerup", up);
  });

  const scenes = D.scenes;
  const assetURL = (p) => p;              // paths in data.js are relative to the site root
  function overlay(url, bounds, pane) { return L.imageOverlay(assetURL(url), bounds, { pane, interactive: false }); }
  // overlays are built once, so every image is already decoded when it is first shown
  Object.values(scenes).forEach((s) => {
    const o = { before: [], after: [], trust: [], sar: [], dem: [] };
    o.before.push(overlay(s.before, s.bounds, "ov-before"));
    if (s.after) o.after.push(overlay(s.after, s.bounds, "ov-after"));
    if (s.trust) o.trust.push(overlay(s.trust, s.bounds, "ov-trust"));
    o.sar.push(overlay(s.sar, s.bounds, "ov-input")); o.dem.push(overlay(s.dem, s.bounds, "ov-input"));
    s.windows.forEach((w) => {
      // the near-total windows' delivered renders used a different stretch from the scene's; the
      // scene-level delivered layer already shows that cloud, so only the 20 m detail adds its own
      if (w.pixel_m > 6) o.before.push(overlay(w.before, w.bounds, "ov-before"));
      o.after.push(overlay(w.after, w.bounds, "ov-after"));
      o.trust.push(overlay(w.trust, w.bounds, "ov-trust"));
      o.sar.push(overlay(w.sar, w.bounds, "ov-input")); o.dem.push(overlay(w.dem, w.bounds, "ov-input"));
      w.outline = L.rectangle(w.bounds, { pane: "ov-line", color: "#ffffff", weight: 2, dashArray: "6 5", fill: false, interactive: false });
    });
    o.foot = L.polygon(s.footprint, { pane: "ov-line", color: "#2b3990", weight: 2.5, dashArray: "8 6", fill: false, interactive: false });
    S.ov[s.key] = o;
  });
  const preload = [];
  Object.values(scenes).forEach((s) => {
    [s.before, s.after, s.trust, s.sar, s.dem].concat(...s.windows.map((w) => [w.before, w.after, w.trust, w.sar, w.dem]))
      .filter(Boolean).forEach((u) => { const im = new Image(); im.src = u; preload.push(im.decode().catch(() => {})); });
  });
  D.tiles.forEach((t) => ["cloudy", "ours", "truth", "sar", "dem", "gate"].forEach((k) => { const im = new Image(); im.src = t[k]; preload.push(im.decode().catch(() => {})); }));
  const ready = Promise.all(preload);

  // ------------------------------------------------------------------ pins + featured list
  const PINS = [
    { key: "gtk_jan", ll: [27.33, 88.61], label: "Gangtok · 27 Jan 2025" },
    { key: "gtk_jun", ll: [26.76, 88.62], label: "Siliguri plains · 20 Jun 2025" },
  ];
  PINS.forEach((p) => {
    p.m = L.marker(p.ll, { icon: L.divIcon({ className: "", iconSize: [22, 22], iconAnchor: [11, 11], html: '<div class="pin"></div>' }) })
      .addTo(map).on("click", () => select(p.key));
    p.lab = L.marker(p.ll, { interactive: true, icon: L.divIcon({ className: "", iconSize: null,
      html: `<div class="pinlab" style="transform:translate(16px,-50%)">${p.label}</div>` }) }).addTo(map).on("click", () => select(p.key));
  });
  D.tiles.forEach((t) => {
    if (!t.latlon) return;
    L.marker(t.latlon, { icon: L.divIcon({ className: "", iconSize: [18, 18], iconAnchor: [9, 9], html: '<div class="pin navy" style="width:18px;height:18px;border-width:3px"></div>' }) })
      .addTo(map).bindTooltip(`Exact-truth test tile #${t.i}`, { direction: "top" }).on("click", () => { tab("bench"); selectTile(t.i); });
  });
  const featured = $("#featured");
  const FEAT = [
    { key: "gtk_jan", pill: "partial cloud · 0.5 % + haze", red: false },
    { key: "gtk_jun", pill: "97 % cloud cover", red: true },
  ];
  FEAT.forEach((f) => {
    const s = scenes[f.key];
    const b = document.createElement("button"); b.className = "feat"; b.dataset.key = f.key;
    b.innerHTML = `<img src="${s.thumb_liss4}" alt=""><div><b>${s.title}</b><span>${s.sat} · ${s.date}</span><br><span class="pill ${f.red ? "red" : ""}">${f.pill}</span></div>`;
    b.onclick = () => select(f.key); featured.appendChild(b);
  });
  {
    const b = document.createElement("button"); b.className = "feat"; b.dataset.key = "bench";
    b.innerHTML = `<img src="${D.tiles[0].truth}" alt=""><div><b>Exact-truth test tiles</b><span>${D.tiles.length} of 3,008 · scored against truth</span><br><span class="pill">benchmark</span></div>`;
    b.onclick = () => { tab("bench"); }; featured.appendChild(b);
  }

  // ------------------------------------------------------------------ search
  const ENTRIES = [
    { key: "gtk_jan", title: "Gangtok, Sikkim", sub: "LISS-IV · 27 Jan 2025 · partial cloud", kw: "gangtok sikkim himalaya east" },
    { key: "gtk_jun", title: "Siliguri plains, West Bengal", sub: "LISS-IV · 20 Jun 2025 · 97 % cloud", kw: "siliguri plains bengal river monsoon gangtok jun" },
  ].concat(D.tiles.map((t) => ({ tile: t.i, title: `Test tile #${t.i}${t.city ? " · " + t.city : ""}`, sub: `${t.path_row} · exact truth`, kw: `tile test benchmark ${t.city} ${t.i}`.toLowerCase() })));
  const q = $("#q"), sugg = $("#sugg");
  let hl = 0, hits = [];
  function renderSugg() {
    const v = q.value.trim().toLowerCase();
    hits = v ? ENTRIES.filter((e) => (e.title + " " + e.kw).toLowerCase().includes(v)) : [];
    sugg.innerHTML = hits.map((e, i) => `<div class="it ${i === hl ? "hl" : ""}" data-i="${i}"><b>${e.title}</b><small>${e.sub}</small></div>`).join("");
    sugg.classList.toggle("on", hits.length > 0);
    $$("#sugg .it").forEach((el) => (el.onclick = () => pick(hits[+el.dataset.i])));
  }
  function pick(e) {
    if (!e) return; sugg.classList.remove("on"); q.value = e.title; q.blur();
    if (e.key) select(e.key); else { tab("bench"); selectTile(e.tile); }
  }
  q.addEventListener("input", () => { hl = 0; renderSugg(); });
  q.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown") { hl = Math.min(hl + 1, hits.length - 1); renderSugg(); }
    if (ev.key === "ArrowUp") { hl = Math.max(hl - 1, 0); renderSugg(); }
    if (ev.key === "Enter") pick(hits[hl]);
  });

  // ------------------------------------------------------------------ scene selection
  const pct = (v) => (v >= 10 ? v.toFixed(1) : v.toFixed(2)).replace(/\.?0+$/, (m) => (m.includes(".") ? "" : m)) + " %";
  function clearScene() {
    if (!S.scene) return;
    const o = S.ov[S.scene.key];
    [...o.before, ...o.after, ...o.trust, ...o.sar, ...o.dem, o.foot, ...S.scene.windows.map((w) => w.outline)].forEach((l) => map.removeLayer(l));
  }
  function select(key) {
    tab("explore");
    clearScene();
    const s = scenes[key]; S.scene = s; S.ctx = null; S.revealed = false; S.trust = false; S.ratio = 0;
    $("#trust").checked = false; trustPanes(false); clip();
    $("#home").hidden = true; $("#scene").hidden = false; $("#result").hidden = true;
    $("#go").classList.remove("done"); $("#go").textContent = "Remove clouds";
    $("#s-title").textContent = s.title;
    $("#s-meta").innerHTML = `${s.sat} · ${s.date}<br>${s.km} · ${s.cloud_pct} % cloud${s.haze_pct >= 1 ? " + " + s.haze_pct + " % haze" : ""}`;
    $("#s-prod").textContent = `Our product · ${s.report.mode === "MAP" ? "map mode, with the archive pass" : "blind mode"}`;
    $("#inputs").classList.remove("compact");
    PINS.forEach((p) => { map.removeLayer(p.m); map.removeLayer(p.lab); });
    const im = $$("#inputs img");
    im[0].src = s.thumb_liss4; im[1].src = s.thumb_sar; im[2].src = s.thumb_dem; im[3].src = s.thumb_ref;
    $("#ref-lab").textContent = `Archive clear pass · ${s.ref_date}`;
    const o = S.ov[key];
    o.before.forEach((l) => { l.addTo(map); l.setOpacity(0); });
    o.foot.addTo(map);
    showLayer("liss4", true);
    q.value = s.title;
    tween(900, (p) => o.before.forEach((l) => l.setOpacity(p)), ease.out);
    return flyTo(s.bounds, 2400, 40);
  }
  function chip(txt) { const c = $("#layerchip"); c.hidden = !txt; c.textContent = txt || ""; }
  function showLayer(kind, quiet) {
    const s = S.scene; if (!s) return; const o = S.ov[s.key];
    S.layer = kind;
    $$("#inputs .inp").forEach((b) => b.classList.toggle("on", b.dataset.layer === kind));
    [...o.sar, ...o.dem].forEach((l) => map.removeLayer(l));
    $("#refpop").hidden = true;
    o.before.forEach((l) => l.setOpacity(kind === "sar" || kind === "dem" ? 0 : 1));
    if (kind === "sar") { o.sar.forEach((l) => l.addTo(map)); chip(`Sentinel-1 VV radar · sees through cloud`); }
    else if (kind === "dem") { o.dem.forEach((l) => l.addTo(map)); chip(`GLO-30 terrain · elevation and hillshade`); }
    else if (kind === "ref") {
      chip(`Delivered LISS-IV · ${s.date}`);
      const p = $("#refpop"); p.hidden = false; p.querySelector("img").src = s.thumb_ref;
      p.querySelector("div").innerHTML = `<b>Archive clear pass · ${s.ref_date}</b><br>LISS-IV of the same ground on another date, used as the temporal reference (map mode).`;
    } else chip(S.revealed ? null : `Delivered LISS-IV · ${s.date}`);
    if (!quiet && S.revealed && kind !== "liss4" && kind !== "ref") { /* inputs sit under the result; show them by closing the swipe */ setRatio(0); }
  }
  $$("#inputs .inp").forEach((b) => (b.onclick = () => showLayer(b.dataset.layer)));

  function context(w) {
    const s = S.scene; S.ctx = w || null;
    const src = w || s;
    const tp = src.trust_pct;
    countUp("#p-obs", tp.observed); countUp("#p-rec", tp.reconstructed); countUp("#p-ext", tp.extrapolated);
    $("#r-where").textContent = w ? `· ${w.label} (${w.km} km, ${w.pixel_m} m)` : `· whole scene`;
    const d = w && w.dl_cloudfree ? w : s.windows.find((x) => x.dl_cloudfree);
    $("#dl").innerHTML = d ? `<a href="${d.dl_cloudfree}" download data-kind="cloudfree">Cloud-free GeoTIFF</a><a class="alt" href="${d.dl_trust}" download data-kind="trust">Trust map GeoTIFF</a>` : "";
    $$("#dl a").forEach((a) => (a.onclick = (ev) => { if (REC) ev.preventDefault(); toast(`Saved ${a.getAttribute("href").split("/").pop()}`); }));
    const b = (w || s).bounds;
    $("#gis").innerHTML = `CRS  EPSG:${s.epsg}  WGS 84 / UTM 45N<br>Grid ${w ? w.pixel_m : s.pixel_m} m · ${w ? w.size_px + " px window of" : ""} ${s.raster_wh[0]} × ${s.raster_wh[1]} px scene<br>` +
      `Bounds ${b[0][0].toFixed(3)}–${b[1][0].toFixed(3)}° N, ${b[0][1].toFixed(3)}–${b[1][1].toFixed(3)}° E`;
    $$("#wins .chip").forEach((c) => c.classList.toggle("on", (w ? w.name : "scene") === c.dataset.w));
  }
  // numbers appear at their computed value and fade in; no count-up, so no frame shows a value
  // that the pipeline did not produce
  function countUp(sel, v) {
    const el = $(sel); el.textContent = pct(v);
    tween(500, (p) => { el.style.opacity = p; }, ease.out);
  }
  function trustPanes(on) {
    const s = S.scene; if (!s) return; const o = S.ov[s.key];
    o.trust.forEach((l) => (on ? l.addTo(map) : map.removeLayer(l)));
    map.getPane("ov-after").classList.toggle("trust-on", on);
    $("#legend").hidden = !on;
  }
  async function reveal() {
    const s = S.scene; if (!s) return;
    showLayer("liss4", true);
    const o = S.ov[s.key];
    if (!S.revealed) {
      o.after.forEach((l) => l.addTo(map));
      s.windows.forEach((w) => w.outline.addTo(map));
      S.revealed = true; setRatio(0); chip(null);
      $("#result").hidden = false;
      $("#wins").innerHTML = (s.after ? `<button class="chip" data-w="scene">Whole scene</button>` : "") +
        s.windows.map((w) => `<button class="chip" data-w="${w.name}">${w.label}</button>`).join("");
      $$("#wins .chip").forEach((c) => (c.onclick = () => gotoWindow(c.dataset.w)));
      context(s.after ? null : s.windows[0]);
      $("#go").classList.add("done"); $("#go").textContent = "Cloud-free result shown";
      $("#inputs").classList.add("compact");
    }
    await tween(2600, (p) => setRatio(p), ease.io);
    await tween(1100, (p) => setRatio(lerp(1, 0.52, p)), ease.io);
  }
  $("#go").onclick = () => reveal();
  function gotoWindow(name) {
    const s = S.scene;
    if (name === "scene") { context(null); return flyTo(s.bounds, 1800, 40); }
    const w = s.windows.find((x) => x.name === name); context(w);
    return flyTo(w.bounds, 2000, S.zoomPad || (w.pixel_m <= 6 ? 150 : 30));
  }
  async function setTrust(on) {
    S.trust = on; $("#trust").checked = on; trustPanes(on);
    if (on) await tween(900, (p) => setRatio(lerp(S.ratio, 1, p)), ease.io);
  }
  $("#trust").addEventListener("change", (e) => setTrust(e.target.checked));

  // ------------------------------------------------------------------ tabs + benchmark
  function tab(name) {
    $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
    $$(".tab").forEach((t) => t.classList.toggle("on", t.id === name));
    if (name === "explore") setTimeout(() => map.invalidateSize(false), 0);
  }
  $$("#tabs button").forEach((b) => (b.onclick = () => tab(b.dataset.tab)));
  const tc = $("#tilechips");
  D.tiles.forEach((t) => { const c = document.createElement("button"); c.className = "chip"; c.dataset.i = t.i; c.textContent = `#${t.i}`; c.onclick = () => selectTile(t.i); tc.appendChild(c); });
  function selectTile(i) {
    const t = D.tiles.find((x) => x.i === i) || D.tiles[0]; S.tile = t;
    $("#b-cloudy").src = t.cloudy; $("#b-ours").src = t.ours; $("#b-truth").src = t.truth; $("#b-gate").src = t.gate;
    $("#b-sar").src = t.sar; $("#b-dem").src = t.dem;
    const ps = $("#b-psnr"), ss = $("#b-ssim"), kp = $("#b-keep");
    ps.textContent = t.psnr.toFixed(2) + " dB"; ss.textContent = t.ssim.toFixed(3); kp.textContent = t.untouched_pct.toFixed(1) + " %";
    tween(500, (p) => { [ps, ss, kp].forEach((e) => (e.style.opacity = p)); }, ease.out);
    $("#b-where").innerHTML = `Tile #${t.i} · ${t.path_row}${t.city ? " · " + t.city : ""}<br>${t.unseen_location ? "Location never seen in training" : "Test acquisition, held out from training"} · ${t.regime} cloud<br>${t.rebuilt_pct} % of pixels rebuilt by the gate`;
    $$("#tilechips .chip").forEach((c) => c.classList.toggle("on", +c.dataset.i === t.i));
  }
  $("#gatebox").addEventListener("change", (e) => $("#b-gate").classList.toggle("on", e.target.checked));
  selectTile(D.tiles[0].i);

  // ------------------------------------------------------------------ misc
  let toastT = null;
  function toast(msg, ms) {
    const t = $("#toast"); t.textContent = msg; t.hidden = false;
    const t0 = Clock.now(); toastT = t0;
    tween(ms || 2600, () => {}).then(() => { if (toastT === t0) t.hidden = true; });
  }
  window.App = { D, map, Clock, step, tween, ease, flyTo, select, showLayer, reveal, setRatio, setTrust, gotoWindow, tab, selectTile,
    toast, S, ready, showLL, HOME, home() { clearScene(); S.scene = null; $("#home").hidden = false; $("#scene").hidden = true; chip(null);
      PINS.forEach((p) => { p.m.addTo(map); p.lab.addTo(map); }); return flyTo(HOME, 1500, 0); } };
})();
