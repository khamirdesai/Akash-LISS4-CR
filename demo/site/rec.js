/* Record mode (?rec=1): a scripted walk through the platform, driven by the app's own handlers.
   Time is virtual: record.py calls REC.tick(1000/30) once per frame and screenshots the result, so
   every animation lands on an exact frame and the captions/SRT are timed to the same clock. */
(function () {
  "use strict";
  const A = window.App, C = A.Clock, $ = (s) => document.querySelector(s);
  const css = document.createElement("style");
  css.textContent = `
  #capbar { position: fixed; left: 0; right: 0; bottom: 0; height: 104px; background: #2b3990; color: #fff; z-index: 9000;
    display: flex; align-items: center; justify-content: center; text-align: center; padding: 0 60px;
    font: 700 33px/1.25 Arial, "Liberation Sans", sans-serif; border-top: 4px solid #e53935; }
  #capbar span { transition: none; }
  #cur { position: fixed; left: 0; top: 0; width: 34px; height: 34px; z-index: 9500; pointer-events: none; transform: translate(-3px, -2px); }
  #ripple { position: fixed; z-index: 9400; width: 60px; height: 60px; margin: -30px 0 0 -30px; border-radius: 50%;
    border: 4px solid #e53935; pointer-events: none; opacity: 0; }
  .rcard { position: fixed; inset: 0; z-index: 9200; background: #fff; display: flex; flex-direction: column; align-items: center;
    justify-content: center; font-family: Arial, "Liberation Sans", sans-serif; opacity: 0; }
  .rcard .rule { width: 160px; height: 6px; background: #e53935; margin: 26px 0; border-radius: 3px; }
  .rcard h1 { font-size: 104px; color: #2b3990; margin: 0; letter-spacing: 1px; }
  .rcard h2 { font-size: 40px; color: #1d2233; margin: 0; font-weight: 400; }
  .rcard .l3 { font-size: 28px; color: #5d6478; margin-top: 18px; }
  .rcard .l4 { font-size: 24px; color: #2b3990; margin-top: 44px; font-weight: 700; }
  .rcard .tiles { display: grid; grid-template-columns: repeat(2, 700px); gap: 22px; margin-top: 10px; }
  .rcard .tiles div { background: #f4f6fb; border-radius: 16px; padding: 22px 28px; border-left: 8px solid #2b3990; }
  .rcard .tiles b { display: block; font-size: 50px; color: #2b3990; }
  .rcard .tiles span { font-size: 23px; color: #1d2233; }
  .rcard .fine { font-size: 19px; color: #5d6478; margin-top: 30px; }
  .rcard .mk { width: 120px; height: 120px; margin-bottom: 18px; }`;
  document.head.appendChild(css);
  const cap = document.createElement("div"); cap.id = "capbar"; cap.innerHTML = "<span></span>"; document.body.appendChild(cap);
  const cur = document.createElement("div"); cur.id = "cur";
  cur.innerHTML = `<svg viewBox="0 0 24 24" width="34" height="34"><path d="M3 2 L3 19 L7.6 15.2 L10.6 22 L13.6 20.7 L10.7 14 L17 14 Z"
    fill="#ffffff" stroke="#1d2233" stroke-width="1.5" stroke-linejoin="round"/></svg>`;
  document.body.appendChild(cur);
  const rip = document.createElement("div"); rip.id = "ripple"; document.body.appendChild(rip);
  const MARK = `<svg class="mk" viewBox="0 0 40 40"><circle cx="20" cy="20" r="18" fill="#2b3990"/><path d="M7 24c4-6 9-9 13-9s9 3 13 9" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"/><circle cx="29" cy="12" r="3.2" fill="#e53935"/></svg>`;
  const H = A.D.headline;
  const title = document.createElement("div"); title.className = "rcard";
  title.innerHTML = `${MARK}<h1>Akash-LISS4-CR</h1><div class="rule"></div><h2>Trust-aware cloud removal for ISRO's LISS-IV</h2>
    <div class="l3">Resourcesat-2/2A LISS-IV &middot; Sentinel-1 radar &middot; GLO-30 terrain &middot; platform demo</div>
    <div class="l4">Paper under review at ICVGIP &middot; code &amp; data released on acceptance</div>`;
  const end = document.createElement("div"); end.className = "rcard";
  end.innerHTML = `<h1 style="font-size:84px">Akash-LISS4-CR</h1><div class="rule"></div>
    <div class="tiles">
      <div><b>${H.psnr} &middot; ${H.ssim} SSIM</b><span>on ${H.tiles} exact-truth test tiles</span></div>
      <div><b>Only method above the floor</b><span>the ${H.floor} mean-colour floor</span></div>
      <div><b>${H.corpus} tiles</b><span>curated from a ${H.archive} LISS-IV archive</span></div>
      <div><b>Clear pixels bit-exact</b><span>the identity gate leaves clear ground alone</span></div>
    </div>
    <div class="l4" style="font-size:30px">code &amp; data released on acceptance</div>
    <div class="fine">Scene results: our map-mode product (with an archive clear pass). Benchmark: blind mode against exact truth.</div>`;
  document.body.appendChild(title); document.body.appendChild(end); end.style.display = "none";

  // ------------------------------------------------------------------ virtual-time primitives
  let waits = [];
  const wait = (ms) => new Promise((res) => waits.push({ t: C.t + ms, res }));
  const flush = () => new Promise((r) => setTimeout(r, 0));
  const frames = (n) => new Promise((r) => { const f = (k) => (k ? requestAnimationFrame(() => f(k - 1)) : r()); f(n); });
  let finished = false, err = null;
  const srt = []; let capOpen = null; const marks = {};
  async function tick(dt) {
    C.t += dt;
    for (let pass = 0; pass < 6; pass++) {
      const due = waits.filter((w) => w.t <= C.t + 1e-6); waits = waits.filter((w) => w.t > C.t + 1e-6);
      due.forEach((w) => w.res());
      await flush();
      A.step();
      if (!waits.some((w) => w.t <= C.t + 1e-6)) break;
    }
    const pend = Array.from(document.images).filter((i) => i.src && !i.complete);
    if (pend.length) await Promise.all(pend.map((i) => i.decode().catch(() => {})));
    await frames(2);
    return { t: C.t, done: finished, err };
  }
  function caption(text) {
    if (capOpen) { capOpen.end = C.t; srt.push(capOpen); capOpen = null; }
    cap.firstChild.textContent = text || "";
    if (text) capOpen = { start: C.t, end: null, text };
  }
  const mark = (k) => (marks[k] = C.t);

  // ------------------------------------------------------------------ cursor
  const P = { x: 1180, y: 560 };
  function place() { cur.style.left = P.x + "px"; cur.style.top = P.y + "px"; overMap(); }
  function overMap() {
    const r = $("#map").getBoundingClientRect();
    if ($("#explore").classList.contains("on") && P.x > r.left && P.x < r.right && P.y > r.top && P.y < r.bottom)
      A.showLL(A.map.containerPointToLatLng([P.x - r.left, P.y - r.top]));
  }
  function move(x, y, ms) {
    const x0 = P.x, y0 = P.y; const dx = x - x0, dy = y - y0;
    const bend = Math.min(80, Math.hypot(dx, dy) * 0.12);
    return A.tween(ms || 900, (p) => {
      const b = Math.sin(Math.PI * p) * bend;
      P.x = x0 + dx * p - (dy / (Math.hypot(dx, dy) || 1)) * b; P.y = y0 + dy * p + (dx / (Math.hypot(dx, dy) || 1)) * b; place();
    }, A.ease.io);
  }
  function center(sel, ox, oy) {
    const el = typeof sel === "string" ? $(sel) : sel; const r = el.getBoundingClientRect();
    return [r.left + r.width * (ox == null ? 0.5 : ox), r.top + r.height * (oy == null ? 0.5 : oy)];
  }
  const to = (sel, ms, ox, oy) => { const [x, y] = center(sel, ox, oy); return move(x, y, ms); };
  async function press() {
    rip.style.left = P.x + "px"; rip.style.top = P.y + "px";
    A.tween(450, (p) => { rip.style.opacity = 1 - p; rip.style.transform = `scale(${0.4 + p})`; }, A.ease.out);
    cur.style.transform = "translate(-3px,-2px) scale(.88)"; await wait(110); cur.style.transform = "translate(-3px,-2px)";
  }
  async function click(sel, ms, ox, oy) {
    await to(sel, ms || 900, ox, oy); await wait(160); await press();
    const el = typeof sel === "string" ? $(sel) : sel; el.click(); await wait(120);
  }
  async function type(sel, text, cps) {
    const el = $(sel); el.focus();
    for (const ch of text) { el.value += ch; el.dispatchEvent(new Event("input")); await wait(1000 / (cps || 9)); }
  }
  async function drag(r1, ms) {
    const mr = $("#map").getBoundingClientRect();
    const kx = () => mr.left + mr.width * A.S.ratio, ky = mr.top + mr.height / 2;
    await move(kx(), ky, 700); await press();
    const r0 = A.S.ratio;
    await A.tween(ms, (p) => { A.setRatio(r0 + (r1 - r0) * p); P.x = kx(); P.y = ky; place(); }, A.ease.io);
  }
  async function fade(el, on, ms) {
    el.style.opacity = on ? 0 : 1; if (on) el.style.display = "flex";
    await A.tween(ms, (p) => (el.style.opacity = on ? p : 1 - p), A.ease.io);
    if (!on) el.style.display = "none";
  }
  const nf = (v) => (v >= 10 ? v.toFixed(1) : v.toFixed(2)).replace(/\.00$/, "") + " %";

  // ------------------------------------------------------------------ the walk-through
  async function main() {
    await A.ready;
    place();
    // 1 · title
    mark("title"); title.style.opacity = 1; title.style.display = "flex"; cur.style.display = "none";
    await wait(6200); await fade(title, false, 800); cur.style.display = "block";
    // 2 · problem
    mark("problem");
    caption("Monsoon cloud hides North-East India for months: cloudy LISS-IV scenes get discarded.");
    await move(905, 485, 1800); await wait(900);
    await to(document.querySelector('.feat[data-key="gtk_jun"]'), 1400); await wait(1700);
    await move(1160, 640, 1500); await wait(2800);
    // 3 · search Gangtok
    mark("search");
    caption("Search a place: the delivered LISS-IV scene loads at its true map coordinates.");
    await click("#q", 1100, 0.35); await wait(300);
    await type("#q", "Gangtok", 8); await wait(900);
    await click("#sugg .it", 700);
    await wait(2700);
    await move(1280, 520, 1500); await wait(1400);
    // 4 · inputs
    mark("inputs");
    caption("Four inputs: LISS-IV optics, Sentinel-1 radar, GLO-30 terrain and one clear archive pass.");
    await click('.inp[data-layer="sar"]', 1100); await wait(2500);
    await click('.inp[data-layer="dem"]', 700); await wait(2500);
    await click('.inp[data-layer="ref"]', 700); await wait(2900);
    await click('.inp[data-layer="liss4"]', 800); await wait(1200);
    // 5 · remove clouds
    mark("reveal");
    caption("One click: the cloud is rebuilt from radar, terrain and the archive pass.");
    await click("#go", 900);
    await wait(4400);
    await move(1180, 300, 1200); await wait(3200);
    // 6 · swipe
    mark("swipe");
    caption("Swipe to compare: one acquisition, 103 × 97 km, 27 January 2025.");
    await drag(0.22, 2200); await wait(500); await drag(0.86, 3000); await wait(500); await drag(0.5, 1800); await wait(1300);
    // 7 · zoom to 20 m
    mark("zoom");
    caption("Zoom to 20 m: ridges and valleys run straight through where the cloud was.");
    const det = Array.from(document.querySelectorAll("#wins .chip")).find((c) => c.dataset.w === "detail");
    await click(det, 1100); await wait(2300);
    await drag(0.06, 1800); await wait(400); await drag(0.95, 4200); await wait(700); await drag(0.45, 2000); await wait(900);
    await move(1010, 420, 1600); await wait(500); await move(1290, 610, 1800); await wait(900);
    // 8 · trust map
    mark("trust");
    caption("Every rebuilt pixel is flagged: observed, reconstructed, or extrapolated.");
    await click("#trust + .sw", 1100); await wait(2600);
    await to("#p-rec", 900); await wait(800);
    const tp = A.S.ctx.trust_pct;
    caption(`Computed from the output: ${nf(tp.observed)} observed, ${nf(tp.reconstructed)} reconstructed, ${nf(tp.extrapolated)} extrapolated.`);
    await to("#p-ext", 900); await wait(2300);
    await move(1200, 450, 1300); await wait(1500);
    await click("#trust + .sw", 1000); await wait(600);
    // 9 · near-total cover
    mark("dense");
    caption("Near-total cover: 97 % of this scene is cloud. The optics carry nothing.");
    $("#q").value = ""; await click("#q", 1100, 0.35); await type("#q", "Siliguri", 8); await wait(700);
    await click("#sugg .it", 700); await wait(2900);
    await move(1250, 560, 1300); await wait(1500);
    const sc = A.S.scene; const ws = sc.windows;
    const ub = L.latLngBounds(ws[0].bounds); ws.forEach((w) => ub.extend(L.latLngBounds(w.bounds)));
    await A.flyTo(ub, 2600, 70); await wait(900);
    // 10 · radar sees the river
    mark("radar");
    caption("Sentinel-1 radar sees through the deck: the river channels are there.");
    await click('.inp[data-layer="sar"]', 1100); await wait(2600);
    await move(1290, 470, 1200); await wait(1800); await move(1420, 640, 1400); await wait(1500);
    await click('.inp[data-layer="liss4"]', 1000); await wait(600);
    // 11 · rebuild
    mark("rebuild");
    caption("Radar, terrain and the archive pass bring rivers, sandbars and fields back.");
    await click("#go", 900); await wait(4300);
    await drag(0.85, 2200); await wait(1400);
    const z0 = Array.from(document.querySelectorAll("#wins .chip")).find((c) => c.dataset.w === "z0");
    A.S.zoomPad = 230;
    await click(z0, 1000); await wait(2400);
    await drag(0.08, 1600); await wait(300); await drag(0.92, 3800); await wait(1400);
    caption("Channels and sandbars come back more than 128 px from any clear ground.");
    const z1 = Array.from(document.querySelectorAll("#wins .chip")).find((c) => c.dataset.w === "z1");
    await click(z1, 1000); await wait(2400); await drag(0.1, 1500); await wait(300); await drag(0.88, 3400); await wait(1200);
    const z3 = Array.from(document.querySelectorAll("#wins .chip")).find((c) => c.dataset.w === "z3");
    await click(z3, 1000); await wait(2400); await drag(0.12, 1500); await wait(300); await drag(0.9, 3400); await wait(1500);
    // 12 · trust says so
    mark("trust2");
    caption("And the platform says so: every pixel here is flagged as extrapolated.");
    await click("#trust + .sw", 1100); await wait(2600); await to("#p-ext", 900); await wait(3600);
    // 13 · GIS-ready
    mark("gis");
    caption("GIS-ready: a GeoTIFF on the scene's own grid and CRS, plus its trust map.");
    await move(1180, 520, 1200); await wait(600); await move(1420, 700, 1700); await wait(800);
    await to("#gis", 1000, 0.3); await wait(2200);
    await click('#dl a[data-kind="cloudfree"]', 900); await wait(2000);
    await click('#dl a[data-kind="trust"]', 800); await wait(2400);
    // 14 · benchmark
    mark("bench");
    caption("Scored against exact truth: real cloud laid over clear LISS-IV of the same ground.");
    await click('#tabs button[data-tab="bench"]', 1100); await wait(2600);
    await to("#b-psnr", 1000); await wait(2600);
    await click('#tilechips .chip[data-i="1615"]', 1000); await wait(3200);
    caption("The gate rebuilds only the cloud; every untouched pixel stays bit-exact.");
    await click("#gatebox + .sw", 1000); await wait(2600); await to("#b-keep", 900); await wait(1800);
    await click("#gatebox + .sw", 900); await wait(500);
    await click('#tilechips .chip[data-i="844"]', 900); await wait(3000);
    await click('#tilechips .chip[data-i="202"]', 900); await wait(2800);
    await click('#tilechips .chip[data-i="2140"]', 900); await wait(3000);
    mark("headline");
    caption(`${H.psnr} PSNR / ${H.ssim} SSIM on ${H.tiles} exact-truth tiles: the only method above the ${H.floor} floor.`);
    await to(".banner .big", 1200); await wait(2800); await to(".banner .txt", 1100); await wait(4800);
    // 15 · how it works
    mark("how");
    caption(`${H.corpus} curated tiles from a ${H.archive} archive: three stages and a trust map.`);
    await click('#tabs button[data-tab="how"]', 1100); await wait(2300);
    await to(".flow .col:first-child .box:nth-child(3)", 1100); await wait(1800);
    caption("Stage 1 fuses optics, radar and terrain; the identity gate leaves clear pixels alone.");
    await to(".flow .col.wide .box:nth-child(2)", 1100); await wait(2400);
    await to(".flow .col.wide .box:nth-child(3)", 900); await wait(2600);
    caption("Stage 2 removes haze by inverting the scattering model; stage 3 levels the fill.");
    await to(".flow .col.wide .box:nth-child(4)", 1000); await wait(2400);
    await to(".flow .col.wide .box:nth-child(5)", 900); await wait(2600);
    caption("Out come a cloud-free GeoTIFF and a trust map, on the scene's own grid.");
    await to(".flow .col:last-child .box:nth-child(2)", 1000); await wait(2200);
    await to(".facts div:first-child", 1100); await wait(2400);
    // closing shot: back on the map
    mark("closing");
    caption("Search a place, remove the cloud, and see which pixels to trust.");
    await click('#tabs button[data-tab="explore"]', 1100); await wait(600);
    await A.select("gtk_jan"); await A.reveal(); await wait(600);
    await drag(0.18, 2000); await drag(0.82, 3200); await drag(0.5, 1600); await wait(1600);
    // 16 · end
    mark("end"); caption(null);
    cap.style.display = "none";
    await fade(end, true, 800); cur.style.display = "none"; await wait(9200);
    mark("fin");
    finished = true;
  }
  async function thumb() {
    await A.ready; cap.style.display = "none"; cur.style.display = "none"; title.style.display = "none";
    document.getElementById("app").style.height = "100vh";
    A.map.invalidateSize(false);
    await A.select("gtk_jan"); await A.reveal(); A.S.zoomPad = 0;
    await A.gotoWindow("detail"); A.setRatio(0.5); document.getElementById("gis").style.display = "none"; await wait(300);
    const band = document.createElement("div");
    band.style.cssText = "position:fixed;left:0;right:0;bottom:0;height:250px;z-index:9300;background:#2b3990;color:#fff;display:flex;flex-direction:column;justify-content:center;padding:0 70px;font-family:Arial,'Liberation Sans',sans-serif;border-top:6px solid #e53935";
    band.innerHTML = `<div style="font-size:78px;font-weight:700">Akash-LISS4-CR</div><div style="font-size:36px;margin-top:6px">Cloud-free LISS-IV on a map, with a trust map for every rebuilt pixel</div>`;
    document.body.appendChild(band); await wait(200); finished = true;
  }
  window.REC = { tick, marks, srt: () => srt, thumb() { thumb().catch((e) => { err = String(e && e.stack || e); finished = true; }); }, start() { main().catch((e) => { err = String(e && e.stack || e); finished = true; }); } };
})();
