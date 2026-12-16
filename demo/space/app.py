"""Akash-LISS4-CR — live demo of the released cloud-removal cascade for ISRO LISS-IV imagery.

Two modes, both running the released weights on CPU:

  * Benchmark tiles: twelve tiles of the published benchmark, each with an exact same-date target.
    The output is scored live with the benchmark's own metric code, and the radar / terrain inputs
    can be switched off to reproduce the paper's ablation.
  * Real scenes: genuinely cloudy LISS-IV acquisitions (or your own GeoTIFF). Cloud detection,
    tiled reconstruction, physical dehazing and level matching, exactly as the delivered
    pipeline runs them, with a per-pixel trust map and a GeoTIFF on the input grid.

Weights and architecture code are pulled from the model repository; nothing here re-implements them.
"""
import html
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

import cv2
import gradio as gr
import numpy as np
import torch
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "examples")
MODELS_REPO = "khamirdesai/Akash-LISS4-CR-models"
torch.set_num_threads(max(1, os.cpu_count() or 2))

# ---------------------------------------------------------------- models (the released code, unchanged)
_pkg = snapshot_download(MODELS_REPO, allow_patterns=["akash_cr/*", "release/*"])
sys.path.insert(0, _pkg)
import akash_cr as AC                                                     # noqa: E402

sys.path.insert(0, HERE)
import liss4_min as M                                                     # noqa: E402  (delivered scene runtime)

S = AC.S                                                                  # the benchmark's metric code
STAGE1 = AC.load("release/stage1_fusionnet_R44")
STAGE2 = AC.load("release/stage2_dehazenet2")
STAGE2.v2 = True                                                          # liss4_min's flag for the cloud-guided net

BENCH = json.load(open(os.path.join(EX, "bench_meta.json")))
REGIME_ORDER = {"thin": 0, "ordinary": 1, "opaque": 2}
BENCH.sort(key=lambda m: (REGIME_ORDER.get(m["regime"], 9), -m["paper_psnr"]))
SCENES = json.load(open(os.path.join(EX, "scenes", "scenes.json")))
MAX_SIDE = 1024                                                           # CPU budget for one request
TRUST_RELIABLE_PX = 128                                                   # the pipeline's extrapolation threshold

# ---------------------------------------------------------------- display helpers
INK_RECON = np.array([220, 164, 60], np.float32)                          # --floor (amber)
INK_EXTRA = np.array([229, 89, 111], np.float32)                          # --accent (crimson)


def fcc(x):
    """[3,H,W] G/R/NIR -> [H,W,3] standard false colour (R = NIR, G = red, B = green)."""
    return np.transpose(np.asarray(x)[[2, 1, 0]], (1, 2, 0))


def stretch_from(ref, mask=None):
    v = ref[:, mask] if mask is not None and mask.sum() > 500 else ref.reshape(3, -1)
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    return float(lo), float(max(hi, lo + 1e-4))


def to_rgb(x, lohi, gamma=0.92, scale=1):
    lo, hi = lohi
    im = np.clip((fcc(x) - lo) / (hi - lo), 0, 1) ** gamma
    im = (im * 255 + 0.5).astype(np.uint8)
    if scale > 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return im


def gray(a, lo=None, hi=None, scale=1, cmap=None):
    a = np.asarray(a, np.float32)
    lo = np.percentile(a, 1) if lo is None else lo
    hi = np.percentile(a, 99) if hi is None else hi
    g = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    im = cv2.cvtColor(cv2.applyColorMap(g, cmap), cv2.COLOR_BGR2RGB) if cmap is not None else np.repeat(g[..., None], 3, 2)
    if scale > 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return im


def fmt_db(v):
    return f"{v:.2f}"


def card(label, value, unit="", note="", tone=""):
    return (f'<div class="ak-card {tone}"><div class="ak-card-l">{label}</div>'
            f'<div class="ak-card-v">{value}<span class="ak-card-u">{unit}</span></div>'
            f'<div class="ak-card-n">{note}</div></div>')


# ---------------------------------------------------------------- benchmark mode
def bench_thumbs():
    out = []
    for m in BENCH:
        d = np.load(os.path.join(EX, f"bench_{m['tile_index']}.npz"))
        lohi = stretch_from(d["target"])
        a, b = to_rgb(d["cloudy"], lohi), to_rgb(d["target"], lohi)
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        im = np.where((xx + yy >= a.shape[0])[..., None], b, a)          # cloudy ◤ | truth ◢
        line = np.abs(xx + yy - a.shape[0]) <= 1
        im[line] = (255, 255, 255)
        out.append((cv2.resize(im, (320, 320), interpolation=cv2.INTER_AREA), f"{m['regime']} {m['paper_psnr']:.1f}"))
    return out


DEFAULT_TILE = next((k for k, m in enumerate(BENCH) if m["tile_index"] == 1621), 0)


@torch.no_grad()
def run_bench(idx, use_radar, use_terrain, against="Cloudy input"):
    if idx is None:
        idx = DEFAULT_TILE
    m = BENCH[int(idx)]
    d = np.load(os.path.join(EX, f"bench_{m['tile_index']}.npz"))
    T = lambda k: torch.from_numpy(np.ascontiguousarray(d[k], np.float32))[None]   # noqa: E731
    x, sar, dem, y = T("cloudy"), T("radar"), T("terrain"), T("target")
    cm = T("cloud_opacity")[:, None]
    if not use_radar:
        sar = torch.zeros_like(sar)
    if not use_terrain:
        dem = torch.zeros_like(dem)
    t0 = time.time()
    pred = AC.reconstruct(STAGE1, x, sar, dem, cm)
    dt = time.time() - t0
    floor = y.mean((2, 3), keepdim=True).expand_as(y)
    psnr, fpsnr = S.psnr(pred, y).item(), S.psnr(floor, y).item()
    ipsnr = S.psnr(x, y).item()
    cpsnr = S.psnr_masked(pred, y, cm).item()
    ssim, sam = S.ssim(pred, y).item(), S.sam_deg(pred, y).item()

    lohi = stretch_from(d["target"])
    sc = 3
    cloudy_im, pred_im, tgt_im = (to_rgb(a, lohi, scale=sc) for a in (d["cloudy"], pred[0].numpy(), d["target"]))
    err = np.abs(pred[0].numpy() - d["target"]).mean(0)
    panels = [
        (to_rgb(d["target"], lohi, scale=2), "Truth"),
        (gray(d["cloud_opacity"], 0, 1, scale=2), "Opacity α"),
        (gray(d["radar"][0], scale=2) if use_radar else gray(np.zeros((256, 256)), 0, 1, scale=2),
         "Radar VV" + ("" if use_radar else " · off")),
        (gray(d["terrain"][1], scale=2) if use_terrain else gray(np.zeros((256, 256)), 0, 1, scale=2),
         "Hillshade" + ("" if use_terrain else " · off")),
        (gray(err, 0, 0.08, scale=2, cmap=cv2.COLORMAP_INFERNO), "|Error|"),
    ]

    full = use_radar and use_terrain
    if full:
        ref, what = m["paper_psnr"], "the paper"
    else:
        key = "neither" if not (use_radar or use_terrain) else ("no_radar" if not use_radar else "no_terrain")
        ref, what = m.get("released_ablation", {}).get(key), "the released ablation"
    repro = ref is not None and abs(psnr - ref) < 0.01
    paper_note = (f"matches {what} ✓" if repro else f"{what}: {ref:.2f} dB") if ref is not None else \
        "ablation not in the released 512-tile subset"
    margin = psnr - fpsnr
    cards = "".join([
        card("PSNR vs exact truth", fmt_db(psnr), " dB", paper_note, "good" if repro else ""),
        card("Over the mean-colour floor", f"{margin:+.2f}", " dB", f"floor {fpsnr:.2f} dB · input {ipsnr:.2f} dB",
             "good" if margin > 0 else "bad"),
        (card("Inside the cloud", fmt_db(cpsnr), " dB", "PSNR over pixels more than half opaque")
         if np.isfinite(cpsnr) else
         card("Inside the cloud", "—", "", "thin cloud: no pixel is more than half opaque")),
        card("SSIM · SAM", f"{ssim:.3f}", f" · {sam:.2f}°", f"{dt * 1000:.0f} ms on this CPU"),
    ])
    where = f"{m['location']} · cloudy {m['cloudy_date']} · clear {m['clear_date']}"
    head = (f'<div class="ak-tilehead"><span class="ak-chip {m["regime"]}">{m["regime"]}</span>'
            f'<span>Benchmark tile <b>#{m["tile_index"]}</b></span><span class="ak-dim">{html.escape(where)}</span></div>')
    left = tgt_im if against == "Exact truth" else cloudy_im
    return (left, pred_im), panels, head + f'<div class="ak-cards">{cards}</div>'


def on_bench_select(evt: gr.SelectData, use_radar, use_terrain, against):
    return (evt.index, *run_bench(evt.index, use_radar, use_terrain, against))


# ---------------------------------------------------------------- scene mode
def _unpack(path, work):
    p = str(path)
    if p.lower().endswith(".zip"):
        d = os.path.join(work, "scene")
        os.makedirs(d, exist_ok=True)
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():                                       # no path traversal
                if n.endswith("/") or os.path.isabs(n) or ".." in n.replace("\\", "/").split("/"):
                    continue
                if n.lower().endswith((".tif", ".tiff")):
                    tgt = os.path.join(d, os.path.basename(n))
                    with z.open(n) as src, open(tgt, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        return d
    return p


@torch.no_grad()
def run_scene(path, dehaze, level, progress=gr.Progress()):
    if not path:
        raise gr.Error("Choose an example scene or upload a LISS-IV GeoTIFF (3 bands) or a Bhoonidhi zip.")
    t_all = time.time()
    work = tempfile.mkdtemp(prefix="akash_")
    progress(0.02, desc="Reading the scene")
    u16, prof = M.read_scene(_unpack(path, work))
    if u16 is None:
        raise gr.Error("No LISS-IV bands found. Upload one 3-band GeoTIFF (B2, B3, B4) or a zip with BAND2/3/4.tif.")
    note = []
    H, W = u16.shape[-2:]
    if max(H, W) > MAX_SIDE:
        y0, x0 = max(0, H // 2 - MAX_SIDE // 2), max(0, W // 2 - MAX_SIDE // 2)
        u16 = u16[:, y0:y0 + MAX_SIDE, x0:x0 + MAX_SIDE]
        prof = M.crop_profile(prof, y0, x0, u16.shape[-2], u16.shape[-1])
        note.append(f"centre-cropped from {W}×{H} to {u16.shape[-1]}×{u16.shape[-2]} px to fit the free CPU")
    if u16.max() > 1023 * 1.05:
        note.append("values exceed LISS-IV's 10-bit range; they were clipped to 1023 DN")
    r = M.refl(u16)
    h, w = r.shape[-2:]
    pad_y, pad_x = max(0, 448 - h), max(0, 448 - w)                       # the network runs on 448-px windows
    rp = np.pad(r, ((0, 0), (0, pad_y), (0, pad_x)), mode="reflect") if (pad_y or pad_x) else r

    progress(0.08, desc="Detecting cloud")
    cp_p = M.cloud_prob(rp)
    cloud = float((cp_p[:h, :w] > 0.5).mean())

    t1 = time.time()
    progress(0.15, desc="Stage 1 · FusionNet R44 reconstructs the cloud")
    s1 = M.predict_scene(STAGE1, rp, cp_p, tile=448, overlap=168, batch=4, device="cpu", dilate=9)
    out = s1
    if dehaze:
        progress(0.75, desc="Stage 2 · DehazeNet2 inverts the haze")
        out = M.apply_dehaze(STAGE2, out, cp=cp_p, device="cpu")
    if level:
        progress(0.9, desc="Level-matching the fill to the ground around it")
        out = M.level_match(out, cp_p)
    t_net = time.time() - t1
    s1, out, cp = s1[:, :h, :w], out[:, :h, :w], cp_p[:h, :w]

    # trust map, as the pipeline writes it: 0 observed, 1 reconstructed, 2 extrapolated (> 128 px from clear ground)
    cl = (cp > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(cl, cv2.DIST_L2, 5) if cl.any() else np.zeros_like(cp)
    trust = np.where(cl == 0, 0, np.where(dist > TRUST_RELIABLE_PX, 2, 1)).astype(np.uint8)
    rec, ext = float((trust == 1).mean()), float((trust == 2).mean())

    progress(0.95, desc="Writing the GeoTIFFs")
    tag = os.path.splitext(os.path.basename(str(path).rstrip("/")))[0][:60]
    odir = tempfile.mkdtemp(prefix="akash_out_")
    f_tif = os.path.join(odir, f"{tag}_cloudfree.tif")
    M.write_geotiff(f_tif, out, u16, prof)
    f_trust = os.path.join(odir, f"{tag}_trustmap.tif")
    import rasterio
    tp = dict(driver="GTiff", height=h, width=w, count=1, dtype="uint8", compress="deflate")
    if prof is not None and prof.get("crs") is not None:
        tp.update(crs=prof["crs"], transform=prof["transform"])
    with rasterio.open(f_trust, "w", **tp) as ds:
        ds.write(trust[None])
        ds.update_tags(VALUES="0 observed, 1 reconstructed (<=128 px from clear ground), 2 extrapolated (>128 px)")
    rep = dict(model="khamirdesai/Akash-LISS4-CR-models release/stage1_fusionnet_R44 + release/stage2_dehazenet2",
               mode="blind (no radar / terrain in an uploaded scene)", input=os.path.basename(str(path)),
               shape=[3, h, w], cloud_fraction=round(cloud, 4), reconstructed_fraction=round(rec, 4),
               extrapolated_fraction=round(ext, 4), dehaze=bool(dehaze), level_match=bool(level),
               seconds_network=round(t_net, 1), seconds_total=round(time.time() - t_all, 1), notes=note)
    f_rep = os.path.join(odir, f"{tag}_report.json")
    json.dump(rep, open(f_rep, "w"), indent=2)
    shutil.rmtree(work, ignore_errors=True)

    # display: one shared stretch fitted on the clear ground of the input
    k = max(1, max(h, w) // 1400)
    lohi = stretch_from(r[:, ::k, ::k], cp[::k, ::k] < 0.2)
    before, after = to_rgb(r[:, ::k, ::k], lohi), to_rgb(out[:, ::k, ::k], lohi)
    t_small = trust[::k, ::k]
    ov = after.astype(np.float32) * 0.55
    ov[t_small == 1] = ov[t_small == 1] * 0.35 + INK_RECON * 0.65
    ov[t_small == 2] = ov[t_small == 2] * 0.35 + INK_EXTRA * 0.65
    trust_im = ov.clip(0, 255).astype(np.uint8)
    cp_im = gray(cp[::k, ::k], 0, 1)
    stage_im = to_rgb(s1[:, ::k, ::k], lohi)

    cards = "".join([
        card("Cloud", f"{cloud * 100:.1f}", "%", "detected by the pipeline's own detector"),
        card("Reconstructed", f"{rec * 100:.1f}", "%", "within 128 px of clear ground", "warn"),
        card("Extrapolated", f"{ext * 100:.1f}", "%", "deep inside cloud: an estimate", "bad" if ext > 0.05 else ""),
        card("Runtime", f"{t_net:.1f}", " s", f"{w}×{h} px · 5.8 m · CPU"),
    ])
    nh = "".join(f'<div class="ak-note">{html.escape(n)}</div>' for n in note)
    return ((before, after), [(cp_im, "Cloud probability"), (stage_im, "Stage 1 only (before dehaze / level match)"),
                              (trust_im, "Trust map · amber reconstructed · red extrapolated")],
            f'<div class="ak-cards">{cards}</div>{nh}', [f_tif, f_trust, f_rep])


def scene_thumbs():
    return [(os.path.join(EX, "scenes", s["thumb"]), f"{s['title'].split(',')[0]} · {s['cloud']}% cloud") for s in SCENES]


def on_scene_select(evt: gr.SelectData, dehaze, level, progress=gr.Progress()):
    s = SCENES[evt.index]
    p = os.path.join(EX, "scenes", s["file"])
    slider, panels, stats, files = run_scene(p, dehaze, level, progress)
    head = (f'<div class="ak-tilehead"><span class="ak-chip">LISS-IV</span><span><b>{html.escape(s["title"])}</b> · '
            f'{html.escape(s["date"])}</span><span class="ak-dim">{html.escape(s["blurb"])} · scene {s["scene_id"][:22]}…'
            f' · 1024 px window at 5.8 m</span></div>')
    return p, slider, panels, head + stats, files


# ---------------------------------------------------------------- page
FONT_URL = "/gradio_api/file=fonts/"
gr.set_static_paths(paths=[os.path.join(HERE, "fonts")])
HEAD = f"""
<meta name="description" content="Live demo: remove clouds from ISRO LISS-IV satellite imagery with the released Akash-LISS4-CR cascade (ICVGIP 2026).">
<meta property="og:title" content="Akash-LISS4-CR · live cloud removal for LISS-IV">
<meta property="og:image" content="https://khamirdesai-akash-liss4-cr.static.hf.space/assets/hero_poster.jpg">
<style>
@font-face {{ font-family: 'Newsreader'; font-style: normal; font-weight: 400; font-display: swap; src: url({FONT_URL}Newsreader-normal-400-latin.woff2) format('woff2'); }}
@font-face {{ font-family: 'Newsreader'; font-style: italic; font-weight: 400; font-display: swap; src: url({FONT_URL}Newsreader-italic-400-latin.woff2) format('woff2'); }}
@font-face {{ font-family: 'IBM Plex Sans'; font-style: normal; font-weight: 400; font-display: swap; src: url({FONT_URL}IBMPlexSans-normal-400-latin.woff2) format('woff2'); }}
@font-face {{ font-family: 'IBM Plex Mono'; font-style: normal; font-weight: 400; font-display: swap; src: url({FONT_URL}IBMPlexMono-normal-400-latin.woff2) format('woff2'); }}
@font-face {{ font-family: 'IBM Plex Mono'; font-style: normal; font-weight: 500; font-display: swap; src: url({FONT_URL}IBMPlexMono-normal-500-latin.woff2) format('woff2'); }}
</style>
"""

CSS = open(os.path.join(HERE, "style.css")).read()

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#fbeef0", c100="#f4e4e5", c200="#efc3c9", c300="#e69aa5", c400="#e5596f",
                                c500="#c43a52", c600="#a3233a", c700="#861c30", c800="#6a1626", c900="#4f101c", c950="#2b161b"),
    neutral_hue=gr.themes.Color(c50="#f6f5f1", c100="#efede6", c200="#e3e0d8", c300="#cdc9bf", c400="#8a8e97",
                                c500="#646a73", c600="#444952", c700="#25282e", c800="#181a1f", c900="#15171b", c950="#0f1013"),
    font=[gr.themes.Font("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.Font("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#f6f5f1", body_background_fill_dark="#0f1013",
    block_background_fill="#ffffff", block_background_fill_dark="#181a1f",
    block_border_color="#e3e0d8", block_border_color_dark="#25282e",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    button_primary_background_fill="#15171c", button_primary_background_fill_dark="#edebe5",
    button_primary_text_color="#f6f5f1", button_primary_text_color_dark="#0f1013",
    button_primary_background_fill_hover="#2a2d33", button_primary_background_fill_hover_dark="#ffffff",
    checkbox_background_color_selected="#a3233a", checkbox_background_color_selected_dark="#e5596f",
)

LINKS = [("Project page", "https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR"),
         ("Dataset", "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR"),
         ("Models", "https://huggingface.co/khamirdesai/Akash-LISS4-CR-models"),
         ("Code", "https://github.com/khamirdesai/Akash-LISS4-CR")]
HEADER = (
    '<div class="ak-bar"><a class="ak-mark" href="https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR" target="_blank" rel="noopener">'
    'Akash-LISS4-CR<small>live demo</small></a><nav class="ak-nav">'
    + "".join(f'<a href="{u}" target="_blank" rel="noopener">{t}</a>' for t, u in LINKS) +
    '</nav></div>'
    '<header class="ak-hero"><div class="ak-venue">ICVGIP 2026 · ACM · dataset DOI '
    '<a href="https://doi.org/10.57967/hf/11073" target="_blank" rel="noopener">10.57967/hf/11073</a></div>'
    '<h1>See through the monsoon.</h1>'
    '<p class="ak-sub">The released Akash cascade removes cloud from India\'s 5.8 m LISS-IV imagery. '
    'It runs here, live, on a free CPU: pick a tile or a real cloudy scene, or bring your own.</p>'
    '<ul class="ak-facts"><li><b>Clear pixels are never touched.</b> Outside the cloud gate the output is the input, bit for bit.</li>'
    '<li><b>Every number is live.</b> Benchmark tiles are scored against exact same-date truth with the paper\'s metric code.</li>'
    '<li><b>It says where it is guessing.</b> The trust map marks ground more than 128 px from any clear pixel.</li></ul>'
    '</header>'
)
FOOTER = (
    '<footer class="ak-foot"><div><b>Cite</b> · Desai, Rathod, Tejot, Chouhan, Lyngdoh, Kumar, Mehta. '
    '<i>Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution LISS-IV Imagery.</i> '
    'ICVGIP 2026, ACM.</div>'
    '<div class="ak-dim">LISS-IV data © NRSC/ISRO, used under NRSC terms (non-commercial). Sentinel-1 © ESA/Copernicus. '
    'Weights: non-commercial, as the data. Demo code: MIT.</div></footer>'
)

with gr.Blocks(title="Akash-LISS4-CR · live cloud removal for LISS-IV", fill_width=False) as demo:
    gr.HTML(HEADER)
    with gr.Tabs(elem_classes="ak-tabs"):
        # ------------------------------------------------------------ benchmark
        with gr.Tab("Benchmark tiles · exact truth", id="bench"):
            gr.HTML('<p class="ak-lead">Each tile pairs a clear LISS-IV patch with <b>real cloud cut from another '
                    'acquisition of the same ground</b>, so the true surface under the cloud is known exactly. '
                    'Pick one: the released stage 1 reconstructs it and is scored against that truth. '
                    'Switch radar or terrain off to see what each modality contributes.</p>')
            sel = gr.State(DEFAULT_TILE)
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300):
                    gal = gr.Gallery(value=bench_thumbs(), columns=3, height="auto", allow_preview=False,
                                     show_label=False, elem_classes="ak-picker", object_fit="cover",
                                     selected_index=DEFAULT_TILE)
                    gr.HTML('<p class="ak-small">Thumbnails: cloudy input ◤ | exact truth ◢. Four tiles each of thin, '
                            'ordinary and opaque cloud, with the score the paper reports. Opaque cloud, where whole tiles '
                            'are white, is where the method is weakest.</p>')
                    with gr.Group(elem_classes="ak-controls"):
                        with gr.Row():
                            use_radar = gr.Checkbox(True, label="Sentinel-1 radar")
                            use_terrain = gr.Checkbox(True, label="GLO-30 terrain")
                        against = gr.Radio(["Cloudy input", "Exact truth"], value="Cloudy input",
                                           label="Slide the reconstruction against")
                with gr.Column(scale=7, min_width=420):
                    bhead = gr.HTML()
                    bslider = gr.ImageSlider(label="Reconstruction, false colour (R = NIR)", type="numpy",
                                             buttons=["fullscreen"], elem_classes="ak-slider", height=560,
                                             slider_position=55)
                    bpanels = gr.Gallery(show_label=False, columns=5, height="auto",
                                         allow_preview=True, object_fit="contain", elem_classes="ak-strip")
                    gr.HTML('<p class="ak-small">Same-date truth, the transplanted cloud\'s opacity, the radar and terrain the network sees, and the absolute error against truth (black 0, yellow ≥ 0.08 reflectance). Click any panel to enlarge.</p>')
            bouts = [bslider, bpanels, bhead]
            binps = [sel, use_radar, use_terrain, against]
            gal.select(on_bench_select, binps[1:], [sel] + bouts)
            for c in (use_radar, use_terrain, against):
                c.change(run_bench, binps, bouts)
            demo.load(run_bench, binps, bouts)

        # ------------------------------------------------------------ scenes
        with gr.Tab("Real scenes · your GeoTIFF", id="scene"):
            gr.HTML('<p class="ak-lead">Genuinely cloudy LISS-IV acquisitions over North-East India, run through the '
                    'delivered pipeline: cloud detection, tiled reconstruction (448 px windows, 168 px overlap), '
                    'cloud-guided dehazing and level matching. There is no truth here, so the '
                    '<b>trust map</b> shows how far each filled pixel is from real evidence.</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300):
                    sgal = gr.Gallery(value=scene_thumbs(), columns=3, height="auto", allow_preview=False,
                                      show_label=False, elem_classes="ak-picker", object_fit="cover")
                    sfile = gr.File(label="…or upload a LISS-IV GeoTIFF (B2/B3/B4) or a Bhoonidhi scene zip",
                                    file_types=[".tif", ".tiff", ".zip"], type="filepath")
                    with gr.Row():
                        dehaze = gr.Checkbox(True, label="Dehaze (stage 2)")
                        level = gr.Checkbox(True, label="Level match")
                    srun = gr.Button("Remove clouds", variant="primary")
                    gr.HTML(f'<p class="ak-small">Uploads run in <b>blind mode</b>: a delivered scene carries no radar '
                            f'or terrain, so the network gets zeros there, as it was trained to handle. Scenes larger '
                            f'than {MAX_SIDE} px are centre-cropped to fit the free CPU. The full scene tool is in the '
                            f'<a href="https://github.com/khamirdesai/Akash-LISS4-CR" target="_blank" rel="noopener">code</a>.</p>')
                with gr.Column(scale=7, min_width=420):
                    sstats = gr.HTML('<div class="ak-empty">Pick a scene on the left, or upload your own, then watch '
                                     'the cascade run. A 1024 px window takes about half a minute on this CPU.</div>')
                    sslider = gr.ImageSlider(label="Delivered scene ⟷ cloud-free product (false colour, R = NIR)",
                                             type="numpy", buttons=["fullscreen"], elem_classes="ak-slider", height=560)
                    spanels = gr.Gallery(label="Cloud, stage 1, trust", columns=3, height="auto",
                                         allow_preview=True, object_fit="contain")
                    sfiles = gr.File(label="Downloads: cloud-free GeoTIFF (input grid and CRS), trust map, report",
                                     file_count="multiple", interactive=False)
            outs = [sslider, spanels, sstats, sfiles]
            sgal.select(on_scene_select, [dehaze, level], [sfile] + outs)
            srun.click(run_scene, [sfile, dehaze, level], outs)
            sfile.upload(run_scene, [sfile, dehaze, level], outs)

        # ------------------------------------------------------------ how it works
        with gr.Tab("How it works", id="how"):
            gr.HTML(open(os.path.join(HERE, "how.html")).read())
    gr.HTML(FOOTER)

if __name__ == "__main__":
    demo.queue(max_size=24, default_concurrency_limit=1).launch(
        theme=THEME, css=CSS, head=HEAD, allowed_paths=[os.path.join(HERE, "fonts")], footer_links=["gradio"])
