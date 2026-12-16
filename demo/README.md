# Akash-LISS4-CR platform demo

A map-based platform that shows our cloud removal on real Resourcesat-2A LISS-IV acquisitions over
North-East India. Search a place or click a pin to load the delivered scene at its true coordinates. Look at the four inputs, press **Remove clouds** and swipe between the delivered scene and our product. Then turn on the **trust map** and download the GeoTIFFs. The Benchmark tab compares our output with exact truth.

Paper accepted at ICVGIP 2026 (ACM proceedings) · code, data and weights are public.

**In the browser:** the [demo Space](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Demo) shows the released cascade on twelve benchmark tiles and three real cloudy scenes, for every switch combination, precomputed by [`static/precompute.py`](static/precompute.py). **On your own GeoTIFF:** [`space/`](space) is the full Gradio app; run it with `pip install -r demo/space/requirements.txt gradio==6.33.1 && python demo/space/app.py`.

## Run it live on the laptop (no internet needed)

```
python demo/app.py
```

This serves `demo/site/` on `http://127.0.0.1:8000` and opens the browser. It uses the Python standard library only. You can also double-click `demo/site/index.html`. Leaflet, the basemap, every image and every number are local files.

## The videos

All in `demo/out/`:

| File | What it is |
|---|---|
| `akash_demo.mp4` | the full platform walk-through, 4 min 56 s (8,885 frames), 1920×1080, 30 fps, H.264 High yuv420p, silent, burned-in captions |
| `akash_demo_30s.mp4` | 30.0 s cut: title, Gangtok reveal, trust map, end card |
| `akash_demo.srt` | the captions, timed to the full video |
| `akash_demo_thumbnail.png` | 1920×1080 thumbnail |
| `akash_demo_timeline.json` | frame count, segment marks, captions, and proof that no network request was made |

### Re-record

```
pip install playwright==1.56.0          # Python bindings only; do NOT run "playwright install"
python demo/record.py                   # about 19 min on a 4-core machine
```

How the recording works:

- The page runs its walk-through (`site/rec.js`) on a virtual clock.
- `record.py` advances that clock by 1/30 s per frame and captures the viewport. The frames are piped straight into ffmpeg, so the output is exactly 30 fps with no dropped frames.
- The cursor, clicks, typing and swipes go through the platform's own buttons and handlers.
- Any request that is not to the local server is blocked and logged in the timeline file.

## Where every picture and number comes from

Nothing on the platform is drawn, painted or edited by hand. `demo/build_assets.py` renders and georeferences everything from archived outputs of our pipeline in the project archive.

| On screen | Source |
|---|---|
| Gangtok 27 Jan 2025 and Siliguri 20 Jun 2025, delivered and cloud-free | `showcase/` products of `predict_zip.py`, rendered by `BAH_DEPLOY/make_web_assets.py`. Each before/after pair shares one display stretch. |
| Gangtok 20 m detail window | the same showcase product and the delivered bands, both averaged 4×4. Both go through the stretch that render used for this scene, which was refitted here (r = 0.957). |
| Siliguri river windows (5 m) | raw product pixels from the showcase GeoTIFF, one standard display stretch (1–99.5 %, γ 0.9) |
| Sentinel-1 VV, GLO-30 terrain | the scene's own radar and terrain stores that the pipeline reads (`sar_store`, `dem_store`) |
| Archive clear pass thumbnail | the delivered quicklook of the 04 Dec 2023 acquisition |
| Trust map and its percentages | the pipeline's `*_extrapolation_mask.tif` (0 observed, 1 reconstructed, 2 extrapolated = more than 128 px from clear ground). The percentages are counted from it over the swath. |
| GeoTIFF downloads | windows of the archived product (uint16, scene CRS) and of its trust map |
| Benchmark tiles #2842, #1615, #844, #202, #2140 | re-run here through the shipped R44 stage 1 on the exact-truth test set (blind mode, Sentinel-1 + GLO-30), scored with the archive's metric code |
| 34.95 dB, 0.918, 3,008, 33.07 dB, 249,734, 7.2 TB | the paper's headline numbers |

Checks on the benchmark tiles:

- Every tile's PSNR and SSIM match the stored per-tile benchmark rows to within 1e-5 dB.
- Wherever the gate is shut, output equals input bit for bit. That is the "untouched, bit-exact" figure shown for each tile.

## Know this before the jury asks

**The scene results are map mode.**

- They use one cloud-free archive pass of the same ground as an extra input, plus Sentinel-1 and GLO-30.
- Stage 1 is the R46 texture checkpoint, with the sensitised sweep, then DehazeNet2 and level match.
- The platform lists the archive pass as an input and says "map mode" on every scene.
- The benchmark numbers come from a different configuration: blind mode with the R44 checkpoint, scored against exact truth.

**"Clear pixels bit-exact" holds for the cloud stage, not for the full scene product.**

- The identity gate leaves clear pixels exactly as delivered, and this is verified on the benchmark tiles.
- The scene products then run DehazeNet2 over the whole frame, so their clear pixels are haze-corrected and not bit-exact.

**Zoom levels in the video are chosen.** The scenes are shown at about 55 m, the Gangtok detail at 20 m, and the river windows at 5 m, displayed at about 18 m per screen pixel. At full 5 m the fills show synthetic texture, and the delivered swath edges carry some red-tinted artefacts.

**No processing time is shown or claimed.** The platform displays outputs that were already computed.

**The near-total windows are 100 % "extrapolated".** The trust map says so on screen. The reconstruction there is not to be used quantitatively.

## Rebuild the assets (only if the archive changes)

```
python demo/build_assets.py --scratch <folder holding the downloaded archive files>
```

The script header lists the archive paths it reads.
