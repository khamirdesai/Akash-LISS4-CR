"""Make the looping videos for the project and data pages from real products and real benchmark tiles.

hero:   three delivered scenes; the cloud dissolves into our map-mode product (scene images from the site assets)
mosaic: 40 benchmark tiles from 40 test pairs; each turns from its real-cloud input into its exact clear target

    python3 -I make_media.py hero <assets dir> <out dir>
    python3 -I make_media.py candidates <out dir>              # streams the benchmark anonymously, keeps the top 3 per pair
    python3 -I make_media.py mosaic <out dir> mosaic_chosen.json  # the 40 tile_index values picked by eye from them

Writes <name>.mp4 (H.264), <name>.webm (VP9), <name>.gif (for READMEs), <name>_poster.jpg and, for the hero,
hero_captions.json (seconds -> caption) for the page to show beside the video."""
import io, json, os, subprocess, sys
import numpy as np
from PIL import Image

FPS = 30


def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def fbm(h, w, seed, octaves=5):
    """Smooth value noise in [0, 1], sums of upsampled random grids."""
    rng, n, amp, tot = np.random.default_rng(seed), np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        gh, gw = 3 * 2 ** o + 1, int(3 * 2 ** o * w / h) + 1
        g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        n += amp * np.asarray(g, np.float32) / 255; tot += amp; amp *= 0.5
    n /= tot; return (n - n.min()) / (n.max() - n.min())


def encode(frames, out, w, h, gif_w=480, gif_fps=10, gif_t=None):
    """frames: iterator of uint8 HxWx3. Writes mp4 then derives webm and gif from it."""
    mp4 = out + ".mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4],
                         stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); assert p.wait() == 0
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1",
                    "-deadline", "good", "-cpu-used", "2", out + ".webm"], check=True)
    vf = f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4] + (["-t", str(gif_t)] if gif_t else []) +
                   ["-vf", vf, "-loop", "0", out + ".gif"], check=True)


def load_pair(b, a, w, h):
    """Centre-crop both images to w:h and resize to (w, h) * 1.06 so the slow push-in never shows an edge."""
    ims = []
    for f in (b, a):
        im = Image.open(f).convert("RGB"); W, H = im.size
        if W / H > w / h: cw, ch = int(H * w / h), H
        else: cw, ch = W, int(W * h / w)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        ims.append(np.asarray(im.crop((x0, y0, x0 + cw, y0 + ch)).resize((int(w * 1.06), int(h * 1.06)), Image.LANCZOS), np.float32))
    return ims


def push(img, k, w, h):
    """Crop a (w, h) window from the oversized image, zoomed by k in [0, 1] (0 = widest)."""
    H, W = img.shape[:2]
    cw, ch = int(w * 1.06 / (1 + 0.06 * k)), int(h * 1.06 / (1 + 0.06 * k))
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return np.asarray(Image.fromarray(img[y0:y0 + ch, x0:x0 + cw].astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32)


SCENES = [("river", "Teesta river south-east of Siliguri · 20 Jun 2025 · 97% cloud",
           "Map mode: the ground comes from the cloud-free 4 Dec 2023 archive pass, fused with Sentinel-1 radar."),
          ("ridges", "Ridges east of Gangtok · 27 Jan 2025 · partial cloud",
           "Map mode with the texture-tuned checkpoint. The faint grey patch is where the cloud bank was."),
          ("channel", "Braided channel near Siliguri · 20 Jun 2025 · 97% cloud",
           "The same monsoon scene; ground from the 4 Dec 2023 archive pass, fused with radar.")]
FILES = {"river": ("hero_river_before.jpg", "hero_river_after.jpg"), "ridges": ("hero_before.jpg", "hero_after.jpg"),
         "channel": ("hero_channel_before.jpg", "hero_channel_after.jpg")}


def hero(assets, out_dir, w=1280, h=720):
    hold0, dis, hold1, xf = 0.8, 2.6, 2.2, 0.8                # seconds: cloudy, dissolve, product, cross-fade
    per = hold0 + dis + hold1
    pairs = [load_pair(*(os.path.join(assets, f) for f in FILES[k]), w, h) for k, _, _ in SCENES]
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    noise = [0.55 * fbm(h, w, 7 + i) + 0.45 * xs for i in range(len(SCENES))]   # left-to-right drift, cloud-shaped edge
    total = per * len(SCENES); caps, t_scene = [], 0.0
    for k, (_, title, note) in enumerate(SCENES):
        caps.append({"t0": round(k * per, 2), "t1": round((k + 1) * per, 2), "title": title, "note": note})

    def frame(t):
        k = int(t // per) % len(SCENES); u = t - k * per; b, a = pairs[k]; z = u / per
        m = ease((u - hold0) / dis) * 1.25 - 0.1               # threshold sweeps past both ends
        mask = ease((m - noise[k]) / 0.09 + 0.5)[..., None]
        f = push(b, z, w, h) * (1 - mask) + push(a, z, w, h) * mask
        if u > per - xf:                                        # cross-fade into the next scene's cloudy frame
            nb = pairs[(k + 1) % len(SCENES)][0]; c = ease((u - (per - xf)) / xf)
            f = f * (1 - c) + push(nb, 0, w, h) * c
        return np.clip(f, 0, 255).astype(np.uint8)

    n = int(round(total * FPS)); out = os.path.join(out_dir, "hero")
    encode((frame(i / FPS) for i in range(n)), out, w, h, gif_t=per)     # the README GIF is the first scene
    Image.fromarray(frame(hold0 + dis + 0.5)).save(out + "_poster.jpg", quality=88)
    json.dump({"duration": round(n / FPS, 3), "scenes": caps}, open(out + "_captions.json", "w"), indent=1)


def fcc(img, lo, hi, gamma=0.9):
    x = (np.asarray(img, np.float32)[[2, 1, 0]] - lo) / (hi - lo + 1e-6)
    over = np.clip(x.max(0) - 1.0, 0, 1)[None] ** 0.7
    y = np.clip(x, 0, 1) ** gamma; y = y * (1 - over) + over
    return (np.transpose(y, (1, 2, 0)) * 255).astype(np.uint8)


def candidates(path, per_pair=3):
    """Top tiles of every test pair by land-cover contrast, visibly clouded (mean opacity 0.35-0.95), saved to an .npz."""
    import pyarrow as pa, pyarrow.parquet as pq, requests
    from huggingface_hub import HfApi
    repo = "khamirdesai/Akash-LISS4-CR"; dec = lambda b: np.load(io.BytesIO(b), allow_pickle=False)
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("data/benchmark/"))
    best = {}
    for f in files:
        b = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/main/{f}", timeout=300,
                         verify=os.environ.get("REQUESTS_CA_BUNDLE", True)).content
        for r in pq.read_table(pa.BufferReader(b)).to_pylist():
            al = dec(r["cloud_opacity"]).astype(np.float32); ma = float(al.mean())
            if not 0.35 <= ma <= 0.95: continue
            y = dec(r["target"]).astype(np.float32)
            nd = (y[2] - y[1]) / (y[2] + y[1] + 1e-6)              # land-cover contrast: rivers, fields, settlements
            tex = float(nd.std())
            best.setdefault(r["pair_name"], []).append((tex, r["tile_index"], dec(r["cloudy"]), y, ma))
            best[r["pair_name"]] = sorted(best[r["pair_name"]], key=lambda c: -c[0])[:per_pair]
        print(f, len(best), flush=True)
    rows = [(p, *c) for p, cs in sorted(best.items()) for c in cs]
    np.savez(path, pair=[r[0] for r in rows], tile_index=[r[2] for r in rows], cloudy=np.stack([r[3] for r in rows]),
             target=np.stack([r[4] for r in rows]), opacity=[r[5] for r in rows])


def pick_tiles(cand, chosen):
    """The hand-picked tiles, one per pair, in the order chosen.json lists them."""
    z = np.load(cand); pair, cl, tg, op = z["pair"], z["cloudy"], z["target"], z["opacity"]   # each read once
    at = {int(i): k for k, i in enumerate(z["tile_index"])}
    return [(str(pair[at[i]]), i, cl[at[i]], tg[at[i]], float(op[at[i]])) for i in json.load(open(chosen))]


def mosaic(out_dir, chosen, cols=8, rows=5, px=160, gap=4):
    cand = os.path.join(out_dir, "mosaic_candidates.npz")
    if not os.path.exists(cand): candidates(cand)
    tiles = pick_tiles(cand, chosen); assert len(tiles) == cols * rows, len(tiles)
    w, h = cols * px + (cols + 1) * gap, rows * px + (rows + 1) * gap
    ims = []
    for _, _, c, y, _ in tiles:
        r = np.asarray(y, np.float32)[[2, 1, 0]].reshape(3, -1)
        lo, hi = np.percentile(r, 1.5, 1)[:, None, None], np.percentile(r, 98.5, 1)[:, None, None]   # target's stretch for both
        ims.append([np.asarray(Image.fromarray(fcc(a, lo, hi)).resize((px, px), Image.LANCZOS), np.float32) for a in (c, y)])
    bg = np.array([246, 245, 241], np.float32)
    dur, hold = 9.0, 1.2                                    # wave to clear, hold, wave back to cloudy
    delay = np.array([[(cx + cy) / (cols + rows - 2) for cx in range(cols)] for cy in range(rows)]).ravel()

    def frame(t):
        f = np.empty((h, w, 3), np.float32); f[:] = bg
        half = dur / 2
        for k, (cl, cr) in enumerate(ims):
            cy, cx = divmod(k, cols); d = delay[k] * 2.2
            s = ease((t - hold - d) / 0.9) if t < half else 1 - ease((t - half - hold - d) / 0.9)
            y0, x0 = gap + cy * (px + gap), gap + cx * (px + gap)
            f[y0:y0 + px, x0:x0 + px] = cl * (1 - s) + cr * s
        return np.clip(f, 0, 255).astype(np.uint8)

    n = int(dur * FPS); out = os.path.join(out_dir, "mosaic")
    encode((frame(i / FPS) for i in range(n)), out, w, h, gif_w=520, gif_fps=12)
    Image.fromarray(frame(dur / 2 - 0.2)).save(out + "_poster.jpg", quality=88)
    json.dump([{"pair": p, "tile_index": int(i), "mean_opacity": round(ma, 3)} for p, i, _, _, ma in tiles],
              open(out + "_tiles.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "hero": hero(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "candidates": candidates(os.path.join(sys.argv[2], "mosaic_candidates.npz"))
    else: mosaic(sys.argv[2], sys.argv[3])
