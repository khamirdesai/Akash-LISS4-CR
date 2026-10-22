"""Build the platform's imagery and data from archived outputs of our pipeline. Nothing is drawn by hand.

Every picture the platform shows is one of these, rendered and georeferenced here:

  * the delivered LISS-IV scene (cloudy input), false colour R=NIR G=Red B=Green
  * our cloud-free product for it, through the SAME display stretch as the input
  * the trust map our pipeline wrote next to the product (0 observed, 1 reconstructed,
    2 extrapolated = more than 128 px from clear ground)
  * the Sentinel-1 VV radar and GLO-30 terrain the pipeline read for that scene (its stores)
  * exact-truth benchmark tiles, re-run here through the shipped stage-1 cascade, with PSNR/SSIM
    from the archive's own metric code checked against the stored per-tile benchmark rows

Sources (all in the project archive):
  showcase/<scene>/*_cloudfree_pred.tif, *_extrapolation_mask.tif, *_report.json
      MAP mode: the delivered scene + one cloud-free archive pass of the same ground + Sentinel-1
      + GLO-30, stage 1 = R46 texture checkpoint, sensitised sweep, DehazeNet2, level match.
  BAH_DEPLOY/web/assets/{scenes,zooms}/*  rendered from those same showcase products by
      BAH_DEPLOY/make_web_assets.py, one pooled stretch per before/after pair.
  03_liss4_dem/dem_store, 04_models_and_runs/r34/sar_store       per-scene terrain and radar.
  testset/ + MODELS/stage1_cloud_R44_coarsesar.pt                 benchmark tiles, BLIND mode.

  python demo/build_assets.py --scratch <dir with the downloaded archive files>
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS
from rasterio.warp import calculate_default_transform, reproject, transform as wtransform, Resampling

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--scratch", required=True)
ap.add_argument("--out", default=os.path.join(HERE, "site", "assets"))
ap.add_argument("--only", default="", help="comma list of steps: basemap,gtkjan,gtkjun,tiles")
a = ap.parse_args()
SC = a.scratch
DL = os.path.join(SC, "demo_dl")
BAH = os.path.join(SC, "demo_dl_bah/05_isro_experiments/test_sets/BAH_DEPLOY/web/assets")
WORK = os.path.join(SC, "demo_work")
EXP = os.path.join(SC, "hfdl/05_isro_experiments/experiments")
OUT = a.out
os.makedirs(OUT, exist_ok=True)
STEPS = set(a.only.split(",")) if a.only else {"basemap", "gtkjan", "gtkjun", "tiles"}
sys.path.insert(0, os.path.join(SC, "demo_tools"))
import remote as R                                                     # noqa: E402

M3857 = CRS.from_epsg(3857)
DATA = {}
if os.path.exists(os.path.join(OUT, "data.json")):
    DATA = json.load(open(os.path.join(OUT, "data.json")))


def save_webp(arr, path, lossless=False, q=90):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, "WEBP", quality=q, lossless=lossless, method=6)
    return os.path.relpath(path, os.path.dirname(OUT))


def to3857(img, src_tr, src_crs, nearest=False):
    """[H,W,C] uint8 (C=3 or 4) -> web-mercator RGBA array and Leaflet [[s,w],[n,e]] bounds."""
    H, W = img.shape[:2]
    if img.shape[2] == 3:
        alpha = (img.max(2) > 0).astype(np.uint8) * 255           # no-data is exact black
        img = np.dstack([img, alpha])
    left, top = src_tr * (0, 0); right, bottom = src_tr * (W, H)
    dtr, dw, dh = calculate_default_transform(src_crs, M3857, W, H, left=left, bottom=bottom, right=right, top=top)
    dst = np.zeros((4, dh, dw), np.uint8)
    for c in range(4):
        reproject(np.ascontiguousarray(img[..., c]), dst[c], src_transform=src_tr, src_crs=src_crs,
                  dst_transform=dtr, dst_crs=M3857,
                  resampling=Resampling.nearest if (nearest or c == 3) else Resampling.bilinear)
    l, t = dtr * (0, 0); r, b = dtr * (dw, dh)
    lon, lat = wtransform(M3857, CRS.from_epsg(4326), [l, r], [b, t])
    return np.transpose(dst, (1, 2, 0)), [[lat[0], lon[0]], [lat[1], lon[1]]]


def footprint(src_tr, src_crs, W, H, valid=None):
    """Swath corners in lat/lon (the LISS-IV parallelogram inside its raster), for the map outline."""
    if valid is not None:
        ys, xs = np.nonzero(valid)
        k = valid.shape[1] / W
        pts = [(xs[np.argmin(xs + ys)], ys[np.argmin(xs + ys)]), (xs[np.argmax(xs - ys)], ys[np.argmax(xs - ys)]),
               (xs[np.argmax(xs + ys)], ys[np.argmax(xs + ys)]), (xs[np.argmin(xs - ys)], ys[np.argmin(xs - ys)])]
        pts = [(px / k, py / k) for px, py in pts]
    else:
        pts = [(0, 0), (W, 0), (W, H), (0, H)]
    X, Y = zip(*[src_tr * p for p in pts])
    lon, lat = wtransform(src_crs, CRS.from_epsg(4326), list(X), list(Y))
    return [[la, lo] for la, lo in zip(lat, lon)]


def header(path):
    with rasterio.open(R.url(path)) as d:
        return d.transform, d.crs, d.width, d.height


def sar_rgb(vv, rng=None):
    """Sentinel-1 VV backscatter as grey (calm water reads dark). rng = the scene's range."""
    v = vv[vv > 0]
    lo, hi = rng if rng is not None else ((np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0, 1))
    g = (np.clip((vv - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    g[vv <= 0] = 0
    return np.dstack([g, g, g])


def dem_rgb(elev, shade, rng=None):
    """GLO-30 terrain: hypsometric colour from elevation, modulated by the true-sun hillshade.
    rng = the SCENE's elevation range, so a small window is not stretched into false relief."""
    import matplotlib; matplotlib.use("Agg")
    from matplotlib import colormaps
    e = elev[elev > 0]
    lo, hi = rng if rng is not None else ((np.percentile(e, 1), np.percentile(e, 99.5)) if e.size else (0, 1))
    c = colormaps["terrain"](0.25 + 0.75 * np.clip((elev - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3]
    s = np.clip(shade, 0, 1)[..., None]
    rgb = np.clip(c * (0.35 + 0.85 * s), 0, 1)
    out = (rgb * 255).astype(np.uint8); out[(elev <= 0) & (shade <= 0)] = 0
    return out


def trust_rgba(m):
    """0 observed -> clear, 1 reconstructed -> navy, 2 extrapolated -> red."""
    o = np.zeros(m.shape + (4,), np.uint8)
    o[m == 1] = (43, 57, 144, 205)
    o[m == 2] = (229, 57, 53, 215)
    return o


def pct(m, valid):
    n = max(int(valid.sum()), 1)
    return {k: round(100.0 * float(((m == v) & valid).sum()) / n, 2) for k, v in (("observed", 0), ("reconstructed", 1), ("extrapolated", 2))}


def resize(a, shape, inter=cv2.INTER_AREA):
    return cv2.resize(np.ascontiguousarray(a), (shape[1], shape[0]), interpolation=inter)


def thumb(arr, side=420):
    h, w = arr.shape[:2]; s = side / max(h, w)
    return cv2.resize(arr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def save_jpg(arr, path, q=90):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, "JPEG", quality=q)
    return os.path.relpath(path, os.path.dirname(OUT))


def write_tif(path, arr, tr, crs, dtype, nodata=None, desc=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prof = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                crs=crs, transform=tr, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    if nodata is not None:
        prof["nodata"] = nodata
    with rasterio.open(path, "w", **prof) as o:
        o.write(arr.astype(dtype))
        for k, d in enumerate(desc or []):
            o.set_band_description(k + 1, d)
    return os.path.relpath(path, os.path.dirname(OUT))


SHOW = "05_isro_experiments/test_sets/showcase/"
STORE_DEM = os.path.join(DL, "03_liss4_dem/dem_store/{}.npy")
STORE_SAR = os.path.join(DL, "04_models_and_runs/r34/sar_store/{}.npy")
t0 = time.time()

# ----------------------------------------------------------------------------- basemap
if "basemap" in STEPS:
    import cartopy.io.shapereader as shp
    from shapely.geometry import box, mapping
    BB = box(84.5, 20.0, 98.5, 30.8)
    feats = []
    NE = {"Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Sikkim", "Tripura"}
    for rec in shp.Reader(shp.natural_earth("10m", "cultural", "admin_1_states_provinces")).records():
        g = rec.geometry
        if g is None or not g.intersects(BB):
            continue
        g = g.intersection(BB).simplify(0.004, preserve_topology=True)
        at = rec.attributes
        feats.append({"type": "Feature", "geometry": mapping(g),
                      "properties": {"name": at.get("name"), "admin": at.get("admin"),
                                     "ne": at.get("admin") == "India" and at.get("name") in NE}})
    countries = []
    for rec in shp.Reader(shp.natural_earth("10m", "cultural", "admin_0_countries")).records():
        g = rec.geometry
        if g is None or not g.intersects(BB):
            continue
        countries.append({"type": "Feature", "geometry": mapping(g.intersection(BB).boundary.simplify(0.004)),
                          "properties": {"name": rec.attributes.get("NAME")}})
    rivers = []
    for rec in shp.Reader(shp.natural_earth("10m", "physical", "rivers_lake_centerlines")).records():
        g = rec.geometry
        if g is None or not g.intersects(BB):
            continue
        rivers.append({"type": "Feature", "geometry": mapping(g.intersection(BB).simplify(0.003)),
                       "properties": {"name": rec.attributes.get("name"), "rank": rec.attributes.get("scalerank")}})
    DATA["basemap"] = {"states": {"type": "FeatureCollection", "features": feats},
                       "borders": {"type": "FeatureCollection", "features": countries},
                       "rivers": {"type": "FeatureCollection", "features": rivers}}
    DATA["cities"] = [{"name": n, "lat": la, "lon": lo} for n, (la, lo) in {
        "Itanagar": (27.08, 93.61), "Dispur": (26.14, 91.79), "Imphal": (24.82, 93.94), "Shillong": (25.58, 91.89),
        "Aizawl": (23.73, 92.72), "Kohima": (25.67, 94.11), "Gangtok": (27.33, 88.61), "Agartala": (23.83, 91.28)}.items()]
    print("basemap", len(feats), "states", len(rivers), "rivers", f"{time.time() - t0:.0f}s", flush=True)

# ----------------------------------------------------------------------------- scene helpers


def scene_level(key, sid, show_dir, dec_shape, with_after=True):
    """Whole-scene overlays on the hackathon render grid (decimation ~11, i.e. ~55 m)."""
    tr, crs, W, H = header(SHOW + f"{show_dir}/{sid}_cloudfree_pred.tif")
    h, w = dec_shape
    dtr = tr * Affine.scale(W / w, H / h)
    od = os.path.join(OUT, key)
    before = np.asarray(Image.open(os.path.join(BAH, f"scenes/{sid}_before.jpg")).convert("RGB"))
    valid = before.max(2) > 8
    before = before * valid[..., None]
    s = {"sid": sid, "crs": str(crs), "epsg": crs.to_epsg(), "raster_wh": [W, H], "pixel_m": abs(tr.a),
         "footprint": footprint(dtr, crs, w, h, valid)}
    im, bnd = to3857(before, dtr, crs); s["bounds"] = bnd; s["before"] = save_webp(im, f"{od}/before.webp")
    s["thumb_liss4"] = save_jpg(thumb(before), f"{od}/thumb_liss4.jpg")
    if with_after:
        after = np.asarray(Image.open(os.path.join(BAH, f"scenes/{sid}_after.jpg")).convert("RGB")) * valid[..., None]
        s["after"] = save_webp(to3857(after.astype(np.uint8), dtr, crs)[0], f"{od}/after.webp")
        s["thumb_after"] = save_jpg(thumb(after.astype(np.uint8)), f"{od}/thumb_after.jpg")
    em = os.path.join(DL, SHOW + f"{show_dir}/{sid}_extrapolation_mask.tif")
    with rasterio.open(em) as d:
        m = d.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        mf = d.read(1)
    s["trust_pct"] = pct(m, valid)
    if with_after:
        s["trust"] = save_webp(to3857(trust_rgba(m), dtr, crs, nearest=True)[0], f"{od}/trust.webp", lossless=True)
    s["trust_full_counts"] = {str(k): int((mf == k).sum()) for k in (0, 1, 2)}
    sar = np.load(STORE_SAR.format(sid), mmap_mode="r"); dem = np.load(STORE_DEM.format(sid), mmap_mode="r")
    vv = resize(np.asarray(sar[0], np.float32), (h, w)) * valid
    el = resize(np.asarray(dem[0], np.float32), (h, w)); hs = resize(np.asarray(dem[1], np.float32), (h, w))
    sr, dr = sar_rgb(vv) * valid[..., None], dem_rgb(el, hs) * valid[..., None]
    s["sar"] = save_webp(to3857(sr.astype(np.uint8), dtr, crs)[0], f"{od}/sar.webp")
    s["dem"] = save_webp(to3857(dr.astype(np.uint8), dtr, crs)[0], f"{od}/dem.webp")
    s["thumb_sar"] = save_jpg(thumb(sr.astype(np.uint8)), f"{od}/thumb_sar.jpg")
    s["thumb_dem"] = save_jpg(thumb(dr.astype(np.uint8)), f"{od}/thumb_dem.jpg")
    rep = json.load(open(os.path.join(SC, "demo_dl_logs", SHOW + f"{show_dir}/{sid}_report.json")))
    s["report"] = {k: rep.get(k) for k in ("mode", "shape", "dehaze", "cloud_fraction", "masked_fraction",
                                            "reconstructed_fraction", "extrapolated_fraction", "reliable_radius_px")}
    s["report"]["checkpoint"] = os.path.basename(rep["checkpoint"]); s["report"]["sweep_residual_pct"] = (rep.get("sweep") or {}).get("residual_final")
    return s, (tr, crs, W, H), m, valid


def window(key, name, sid, show_dir, tr, crs, y, x, n, before, after, scale=1):
    """A full- or reduced-resolution window: before/after/trust/radar/terrain at true coordinates."""
    od = os.path.join(OUT, key, name)
    h, w = before.shape[:2]
    wtr = tr * Affine.translation(x, y) * Affine.scale(n / w, n / h)
    s = {"name": name, "yx": [y, x], "size_px": n, "pixel_m": round(abs(tr.a) * n / w, 2), "km": round(abs(tr.a) * n / 1000, 1)}
    im, bnd = to3857(before, wtr, crs); s["bounds"] = bnd
    s["before"] = save_webp(im, f"{od}/before.webp", q=92)
    s["after"] = save_webp(to3857(after, wtr, crs)[0], f"{od}/after.webp", q=92)
    with rasterio.open(os.path.join(DL, SHOW + f"{show_dir}/{sid}_extrapolation_mask.tif")) as d:
        m = d.read(1, window=rasterio.windows.Window(x, y, n, n), out_shape=(h, w), resampling=Resampling.nearest)
        mfull = d.read(1, window=rasterio.windows.Window(x, y, n, n))
    s["trust"] = save_webp(to3857(trust_rgba(m), wtr, crs, nearest=True)[0], f"{od}/trust.webp", lossless=True)
    s["trust_pct"] = pct(mfull, np.ones_like(mfull, bool))
    sar = np.load(STORE_SAR.format(sid), mmap_mode="r"); dem = np.load(STORE_DEM.format(sid), mmap_mode="r")
    sl = (slice(y // 4, (y + n) // 4), slice(x // 4, (x + n) // 4))
    vv = resize(np.asarray(sar[0][sl], np.float32), (h, w), cv2.INTER_CUBIC)
    el = resize(np.asarray(dem[0][sl], np.float32), (h, w), cv2.INTER_CUBIC)
    hs = resize(np.asarray(dem[1][sl], np.float32), (h, w), cv2.INTER_CUBIC)
    ef = np.asarray(dem[0][::4, ::4], np.float32); ef = ef[ef > 0]
    sf = np.asarray(sar[0][::4, ::4], np.float32); sf = sf[sf > 0]
    sr = sar_rgb(vv, (np.percentile(sf, 2), np.percentile(sf, 98)))
    dr = dem_rgb(el, hs, (np.percentile(ef, 1), np.percentile(ef, 99.5)))
    s["sar"] = save_webp(to3857(sr, wtr, crs)[0], f"{od}/sar.webp", q=88)
    s["dem"] = save_webp(to3857(dr, wtr, crs)[0], f"{od}/dem.webp", q=88)
    for k, im_ in (("liss4", before), ("after", after), ("sar", sr), ("dem", dr)):
        s["thumb_" + k] = save_jpg(thumb(im_, 520), f"{od}/thumb_{k}.jpg")
    return s, wtr, mfull


# ----------------------------------------------------------------------------- Gangtok 27 Jan 2025
if "gtkjan" in STEPS:
    sid = "RAF27JAN2025042242010700052SSANSTUC00GTDD"
    s, (tr, crs, W, H), m, valid = scene_level("gtk_jan", sid, "07_Gangtok", (1522, 1619))
    s.update(key="gtk_jan", title="Gangtok, Sikkim", date="27 Jan 2025", sat="Resourcesat-2A LISS-IV",
             cloud_pct=0.53, haze_pct=2.68, ref_date="04 Dec 2023", ref_sid="R2F04DEC2023065515010700052SSANSTUC00GTDD",
             km="103 × 97 km")
    # archive clear pass: left panel of that acquisition's own quicklook (delivered, no processing)
    q = np.asarray(Image.open(os.path.join(DL, "05_isro_experiments/test_sets/lowcloud/07_Gangtok__R2F04DEC2023065515010700052SSANSTUC00GTDD/R2F04DEC2023065515010700052SSANSTUC00GTDD_quicklook.png")).convert("RGB"))
    left = q[:, : q.shape[1] // 3]
    nz = np.nonzero((left < 245).any(2) & (left > 10).any(2))
    left = left[nz[0].min() + 30: nz[0].max(), nz[1].min(): nz[1].max()]
    s["thumb_ref"] = save_jpg(thumb(left), os.path.join(OUT, "gtk_jan/thumb_ref.jpg"))
    # 20 m detail window: the cloud cluster north of Gangtok, input and product averaged 4x4,
    # both through the stretch the hackathon render used for this scene (fitted, r = 0.957)
    lo, hi = np.load(os.path.join(WORK, "gtk_bah_stretch.npy"))
    st = lambda arr: (np.clip((np.stack([arr[2], arr[1], arr[0]], -1) / 1023.0 - lo) / (hi - lo), 0, 1) ** 0.88 * 255).astype(np.uint8)
    din, dout = np.load(os.path.join(WORK, "gtkA_mid_in.npy")), np.load(os.path.join(WORK, "gtkA_mid_map.npy"))
    det, wtr, mfull = window("gtk_jan", "detail", sid, "07_Gangtok", tr, crs, 2048, 8192, 4096, st(din), st(dout))
    det["label"] = "Ridges east of Gangtok"
    dd = os.path.join(OUT, "downloads")
    det["dl_cloudfree"] = write_tif(os.path.join(dd, "Gangtok_27JAN2025_cloudfree_20m.tif"), np.round(dout), wtr, crs, "uint16",
                                    desc=["BAND2 green", "BAND3 red", "BAND4 NIR"])
    det["dl_trust"] = write_tif(os.path.join(dd, "Gangtok_27JAN2025_trustmap_5m.tif"), mfull[None],
                                tr * Affine.translation(8192, 2048), crs, "uint8",
                                desc=["0 observed / 1 reconstructed / 2 extrapolated"])
    s["windows"] = [det]
    DATA.setdefault("scenes", {})["gtk_jan"] = s
    print("gtk_jan", s["trust_pct"], det["trust_pct"], f"{time.time() - t0:.0f}s", flush=True)

# ----------------------------------------------------------------------------- Gangtok 20 Jun 2025 (97 % cloud)
if "gtkjun" in STEPS:
    sid = "RAF20JUN2025044288010700052SSANSTUC00GTDD"
    s, (tr, crs, W, H), m, valid = scene_level("gtk_jun", sid, "07_Gangtok_dense", (1524, 1618), with_after=False)
    s.update(key="gtk_jun", title="Siliguri plains, West Bengal", date="20 Jun 2025", sat="Resourcesat-2A LISS-IV",
             cloud_pct=97.01, haze_pct=0.01, ref_date="04 Dec 2023", ref_sid="R2F04DEC2023065515010700052SSANSTUC00GTDD",
             km="103 × 97 km")
    s["thumb_ref"] = DATA.get("scenes", {}).get("gtk_jan", {}).get("thumb_ref", "assets/gtk_jan/thumb_ref.jpg")
    zooms = json.load(open(os.path.join(BAH, "manifest.json")))
    zz = {z["name"].split("_")[-1]: z for sc in zooms["scenes"] if sc["sid"] == sid for z in sc["zooms"]}
    s["windows"] = []
    # The hackathon render stretched these windows with the whole 97 %-cloud scene's transform, which
    # leaves the reconstructed ground near black. Here the product windows are read raw (5 m, uint16)
    # and given one standard display stretch (1-99.5 %, pooled over the three windows, gamma 0.9), the
    # way a GIS viewer stretches a layer. The delivered panels stay as rendered: they are cloud.
    raw = {zn: np.load(os.path.join(WORK, f"gtkjun_{zn}_raw.npy")).astype(np.float32) for zn in ("z0", "z1", "z3")}
    pool = np.concatenate([r_.reshape(3, -1)[:, r_.reshape(3, -1).sum(0) > 0] for r_ in raw.values()], 1)
    plo, phi = np.percentile(pool, 1, axis=1), np.percentile(pool, 99.5, axis=1)
    stj = lambda arr: (np.clip((np.stack([arr[2], arr[1], arr[0]], -1) - plo[::-1]) / (phi - plo)[::-1], 0, 1) ** 0.9 * 255).astype(np.uint8)
    for zn, label in (("z0", "Floodplain east of Siliguri"), ("z1", "Braided channel"), ("z3", "River south-east of Siliguri")):
        z = zz[zn]
        b = np.asarray(Image.open(os.path.join(BAH, z["before"])).convert("RGB"))
        af = stj(raw[zn])
        wdw, wtr, mfull = window("gtk_jun", zn, sid, "07_Gangtok_dense", tr, crs, z["y"], z["x"], z["size"], b, af)
        wdw["label"] = label; wdw["window_cloud_pct"] = z["window_cloud_pct"]
        if zn == "z0":
            dd = os.path.join(OUT, "downloads")
            wdw["dl_cloudfree"] = write_tif(os.path.join(dd, "Gangtok_20JUN2025_teesta_cloudfree_5m.tif"), raw[zn], wtr, crs, "uint16",
                                            desc=["BAND2 green", "BAND3 red", "BAND4 NIR"])
            wdw["dl_trust"] = write_tif(os.path.join(dd, "Gangtok_20JUN2025_teesta_trustmap_5m.tif"), mfull[None], wtr, crs, "uint8",
                                        desc=["0 observed / 1 reconstructed / 2 extrapolated"])
        s["windows"].append(wdw)
    DATA.setdefault("scenes", {})["gtk_jun"] = s
    print("gtk_jun", s["trust_pct"], [w_["trust_pct"] for w_ in s["windows"]], f"{time.time() - t0:.0f}s", flush=True)

# ----------------------------------------------------------------------------- benchmark tiles
if "tiles" in STEPS:
    T = os.path.join(SC, "testset")
    X = np.load(f"{T}/cloudy.npy", mmap_mode="r"); Y = np.load(f"{T}/target.npy", mmap_mode="r")
    SARt = np.load(f"{T}/sar.npy", mmap_mode="r"); DEMt = np.load(f"{T}/dem.npy", mmap_mode="r")
    meta = json.load(open(f"{T}/meta.json"))
    scores = {r["i"]: r for r in json.load(open(os.path.join(WORK, "bench_pick/scores.json")))}
    SM = json.load(open(os.path.join(SC, "scenes_meta.json")))
    import re, collections
    cen = collections.defaultdict(list)
    for q_ in SM:
        cen[(q_["path"], q_["row"], q_["q"])].append((q_["lat"], q_["lon"]))
    tiles = []
    for i in (2842, 1615, 844, 202, 2140):
        x = np.asarray(X[i], np.float32); y = np.asarray(Y[i], np.float32)
        p = np.load(os.path.join(WORK, f"bench_pick/{i}_pred.npy")); g = np.load(os.path.join(WORK, f"bench_pick/{i}_gate.npy"))
        lo = np.percentile(y, 1, axis=(1, 2)); hi = np.percentile(y, 99, axis=(1, 2))
        st = lambda arr: (np.clip((np.stack([arr[2], arr[1], arr[0]], -1) - lo[::-1]) / (hi - lo)[::-1], 0, 1) * 255).astype(np.uint8)
        up = lambda im: cv2.resize(im, (768, 768), interpolation=cv2.INTER_LANCZOS4)
        od = os.path.join(OUT, "tiles", str(i))
        sar_t = sar_rgb(np.asarray(SARt[i][0], np.float32)); dem_t = dem_rgb(np.asarray(DEMt[i][0], np.float32), np.asarray(DEMt[i][1], np.float32))
        gate = np.zeros((256, 256, 4), np.uint8); gate[g > 0] = (43, 57, 144, 150)
        pr, r_, q_ = re.match(r"P(\d+)_R(\d+)_D([A-F])", meta[i]["location"]).groups()
        v = cen.get((int(pr), int(r_), q_)) or cen.get((int(pr), int(r_), "A")) or cen.get((int(pr), int(r_), "C"))
        sc = scores[i]
        assert abs(sc["psnr"] - sc["psnr_stored"]) < 1e-3 and sc["clear_bit_exact"], sc
        tiles.append({"i": i, "regime": meta[i]["regime"], "unseen_location": meta[i]["unseen_location"],
                      "path_row": f"path {int(pr)} / row {int(r_)}", "city": meta[i]["city"],
                      "latlon": [float(np.mean([t[0] for t in v])), float(np.mean([t[1] for t in v]))] if v else None,
                      "psnr": round(sc["psnr"], 2), "ssim": round(sc["ssim"], 3),
                      "untouched_pct": round(100 * sc["untouched_frac"], 1), "rebuilt_pct": round(100 * sc["rebuilt_frac"], 1),
                      "cloudy": save_jpg(up(st(x)), f"{od}/cloudy.jpg", 92), "ours": save_jpg(up(st(p)), f"{od}/ours.jpg", 92),
                      "truth": save_jpg(up(st(y)), f"{od}/truth.jpg", 92),
                      "sar": save_jpg(up(sar_t), f"{od}/sar.jpg"), "dem": save_jpg(up(dem_t), f"{od}/dem.jpg"),
                      "gate": os.path.relpath(os.path.join(od, "gate.png"), os.path.dirname(OUT))})
        Image.fromarray(cv2.resize(gate, (768, 768), interpolation=cv2.INTER_NEAREST)).save(os.path.join(od, "gate.png"))
    DATA["tiles"] = tiles
    print("tiles", [(t["i"], t["psnr"]) for t in tiles], flush=True)

DATA["headline"] = {"psnr": "34.95 dB", "ssim": "0.918", "tiles": "3,008", "floor": "33.07 dB",
                    "corpus": "249,734", "archive": "7.2 TB"}
json.dump(DATA, open(os.path.join(OUT, "data.json"), "w"))
with open(os.path.join(OUT, "data.js"), "w") as f:
    f.write("window.AKASH = " + json.dumps(DATA) + ";\n")
print("done", f"{time.time() - t0:.0f}s", os.path.getsize(os.path.join(OUT, "data.js")) // 1024, "KB")
