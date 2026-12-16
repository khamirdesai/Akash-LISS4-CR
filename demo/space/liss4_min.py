"""liss4_min.py — minimal self-contained runtime for LISS-IV cloud + haze removal.

Everything `infer_laptop.py` needs, with no dependency on the training repo: band assembly,
cloud detection, the two networks, the tiled composite path and the post-processing. Kept
deliberately small and readable so it can be audited.

Design points that are NOT cosmetic:
  * clear pixels are BIT-EXACT copies of the input outside the dilated gate (composite path);
  * tiles are reflect-padded before the net (the FFC bottleneck rings at a tile border) and
    stitched with a cosine feather (no seams);
  * the display path uses the standard FALSE-COLOUR COMPOSITE, R=NIR G=red B=green. LISS-IV
    stores B2/B3/B4 = green/red/NIR, so rendering them in storage order puts NIR in the blue
    channel and every vegetated scene comes out blue instead of the familiar red.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAXV = 1023.0            # LISS-IV Mx is 10-bit (BitsPerPixel=10 in BAND_META.txt)


# ------------------------------------------------------------------ I/O
def _band_key(name):
    u = name.upper()
    for k, i in (("BAND2", 0), ("BAND3", 1), ("BAND4", 2),
                 ("B2", 0), ("B3", 1), ("B4", 2)):
        if k in u:
            return i
    return None


def read_scene(path):
    """-> (uint16 [3,H,W] in B2,B3,B4 order, rasterio profile or None)."""
    import rasterio
    if os.path.isdir(path):
        tifs = glob.glob(os.path.join(path, "**", "*.tif*"), recursive=True)
        byb = {}
        for f in tifs:
            k = _band_key(os.path.basename(f))
            if k is not None and k not in byb:
                byb[k] = f
        if len(byb) == 3:
            arrs, prof = [], None
            for i in (0, 1, 2):
                with rasterio.open(byb[i]) as ds:
                    arrs.append(ds.read(1))
                    if prof is None:
                        prof = ds.profile.copy()
            return np.stack(arrs).astype(np.uint16), prof
        if not tifs:
            return None, None
        path = sorted(tifs)[0]
    with rasterio.open(path) as ds:
        raw = ds.read()
        prof = ds.profile.copy()
    arr = raw[:3] if raw.shape[0] >= 3 else np.repeat(raw[:1], 3, 0)
    return arr.astype(np.uint16), prof


def crop_profile(profile, y0, x0, h, w):
    if profile is None:
        return None
    import rasterio
    from rasterio.windows import Window
    p = profile.copy()
    if p.get("transform") is not None:
        p["transform"] = rasterio.windows.transform(Window(x0, y0, w, h), p["transform"])
    p.update(height=h, width=w)
    return p


def write_geotiff(path, pred_refl, src_u16, profile):
    """Write the prediction back in the INPUT's dtype and grid so it drops into any GIS."""
    import rasterio
    a = np.clip(pred_refl * MAXV, 0, MAXV).astype(np.uint16)
    a = a * (src_u16.max(axis=0, keepdims=True) > 0)          # keep the nodata footprint
    if profile is None:
        p = dict(driver="GTiff", height=a.shape[1], width=a.shape[2], count=3,
                 dtype="uint16", compress="deflate")
    else:
        p = profile.copy()
        p.update(count=3, dtype="uint16", compress="deflate")
        p.pop("nodata", None)
    with rasterio.open(path, "w", **p) as ds:
        ds.write(a)


def refl(u16):
    return (np.asarray(u16, np.float32) / MAXV).clip(0, 1)


def fcc(img):
    """[3,H,W] -> [H,W,3] standard false colour: R=NIR, G=red, B=green."""
    return np.transpose(np.asarray(img)[[2, 1, 0]], (1, 2, 0))


def ndvi(x):
    return float(((x[2] - x[1]) / (x[2] + x[1] + 1e-6)).mean())


# ------------------------------------------------------------------ cloud detection
def cloud_prob(img3, floor=0.30, ramp=0.18, sat_lo=0.45, sat_hi=0.70,
               ndvi_lo=0.22, ndvi_hi=0.40):
    """Cloud probability in [0,1] — a VERBATIM port of liss4_realfix24.detector.

    It must be verbatim, not merely equivalent in spirit. This is the function whose output
    drives the gate, and the gate decides which pixels the network is allowed to touch. Every
    PSNR, halo and detail number in the report was measured with THIS detector; a laptop that
    shipped a different one would produce a different product from the one that was evaluated,
    and the difference would be invisible until someone compared outputs.

    Cloud is bright in ALL bands (min-band floor), spectrally flat (low saturation), and has
    no vegetation signature (low NDVI) — which is what separates it from bright soil
    (red-dominant) and from sun-glint on water (dark in NIR).
    """
    def ss(x, lo, hi):
        return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    g, r, n = [cv2.GaussianBlur(np.ascontiguousarray(b, np.float32), (0, 0), 1.5)
               for b in img3]
    mn = np.minimum(np.minimum(g, r), n)
    mx = np.maximum(np.maximum(g, r), n)
    a = ss(mn, floor, floor + ramp)
    a *= 1 - ss((mx - mn) / (mx + 1e-6), sat_lo, sat_hi)
    a *= 1 - ss((n - r) / (n + r + 1e-6), ndvi_lo, ndvi_hi)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    a = cv2.GaussianBlur(a, (0, 0), 2.0)
    return np.clip(a * 1.35, 0, 1).astype(np.float32)


# ------------------------------------------------------------------ networks
def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class DehazeNet(nn.Module):
    """Estimates transmission t and airlight A, then inverts I = J*t + A*(1-t)."""

    def __init__(self, base=48, t_min=0.25):
        super().__init__()
        self.t_min = t_min
        self.e1, self.e2, self.e3 = _conv(3, base), _conv(base, base * 2), _conv(base * 2, base * 4)
        self.mid = _conv(base * 4, base * 4)
        self.d2 = _conv(base * 4 + base * 2, base * 2)
        self.d1 = _conv(base * 2 + base, base)
        self.t_head = nn.Conv2d(base, 3, 1)
        self.a_head = nn.Sequential(nn.Linear(base * 4, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        m = self.mid(e3)
        A = torch.sigmoid(self.a_head(m.mean((2, 3))))[:, :, None, None]
        u = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d2(torch.cat([u, e2], 1))
        u = F.interpolate(u, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d1(torch.cat([u, e1], 1))
        t = self.t_min + (1.0 - self.t_min) * torch.sigmoid(self.t_head(u))
        return ((x - A * (1.0 - t)) / t).clamp(0, 1), t, A


def load_cloud_net(ckpt, device="cpu"):
    """The stage-1 network. Architecture is imported from the training package if present,
    otherwise reconstructed from the checkpoint's own keys."""
    sd = torch.load(ckpt, map_location="cpu")
    try:
        import crlib_sota as S
        net = S.FusionNet(opt_ch=3, encoder="convnext_small", pretrained=False,
                          cloud_head=True, ffc_blocks=6,
                          sar_skips=any(k.startswith("szip.") for k in sd))
        w = sd.get("sar.blocks.0.0.weight")
        if w is not None and w.shape[1] != net.sar.blocks[0][0].in_channels:
            old = net.sar.blocks[0][0]
            nc = nn.Conv2d(w.shape[1], old.out_channels, old.kernel_size, old.stride,
                           old.padding, bias=old.bias is not None)
            net.sar.blocks[0][0] = nc
        net.load_state_dict(sd, strict=False)
    except ImportError as e:                                        # noqa: BLE001
        raise SystemExit(
            "The stage-1 network definition (crlib_sota.py) must sit beside this script.\n"
            f"Copy it from the project root. Original error: {e}")
    return net.to(device).eval()


LAMBDA = np.array([0.555, 0.650, 0.815], np.float32)      # LISS-IV B2/B3/B4 centres, um
LAM_T = torch.tensor(LAMBDA / LAMBDA[2])


def beta_rel(alpha):
    if torch.is_tensor(alpha):
        lam = LAM_T.to(alpha.device, alpha.dtype).view(1, 3)
        return (lam ** (-alpha.view(-1, 1)))[:, :, None, None]
    return (LAMBDA / LAMBDA[2]) ** (-float(alpha))


def keep_gate(cp, lo=0.35, hi=0.70, eps=1e-3):
    """1 where the pixel is stage 1's reconstruction and must NOT be dehazed."""
    t = ((cp - lo) / (hi - lo)).clamp(0, 1)
    g = t * t * (3 - 2 * t)
    return torch.where(g > 1 - eps, torch.ones_like(g),
                       torch.where(g < eps, torch.zeros_like(g), g))


class DehazeNet2(nn.Module):
    """Stage 2 v2: cloud-guided and Angstrom-constrained.

    Two properties matter at deployment and neither is a training detail:
      * it takes cloud probability, and transmission is forced to 1 inside stage 1's fill, so
        the reconstruction is passed through BIT-EXACT. v1 had no such input and dehazed the
        fill along with everything else, darkening it (measured fill/ground 0.73 -> 0.59).
      * per-band transmission is t_b = exp(-tau * (lambda_b/lambda_NIR)^-alpha) for ONE scalar
        depth map and ONE global exponent, so the band ratios are physical by construction and
        the recovered colour cannot drift the way three free transmission maps can.
    """

    def __init__(self, base=48, tau_max=2.5):
        super().__init__()
        self.tau_max = tau_max
        self.e1, self.e2 = _conv(4, base), _conv(base, base * 2)
        self.e3, self.e4 = _conv(base * 2, base * 4), _conv(base * 4, base * 4)
        self.mid = _conv(base * 4, base * 4)
        self.d3 = _conv(base * 4 + base * 4, base * 4)
        self.d2 = _conv(base * 4 + base * 2, base * 2)
        self.d1 = _conv(base * 2 + base, base)
        self.tau_head = nn.Conv2d(base, 1, 1)
        self.g_head = nn.Sequential(nn.Linear(base * 4, 96), nn.SiLU(), nn.Linear(96, 4))

    def forward(self, x, cp=None, A=None, alpha=None):
        if cp is None:
            cp = torch.zeros_like(x[:, :1])
        e1 = self.e1(torch.cat([x, cp], 1))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        m = self.mid(e4)
        gl = self.g_head(m.mean((2, 3)))
        A = torch.sigmoid(gl[:, :3])[:, :, None, None] if A is None else A
        alpha = (0.4 + 1.8 * torch.sigmoid(gl[:, 3])) if alpha is None else alpha
        u = F.interpolate(m, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d3(torch.cat([u, e3], 1))
        u = F.interpolate(u, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d2(torch.cat([u, e2], 1))
        u = F.interpolate(u, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d1(torch.cat([u, e1], 1))
        tau = self.tau_max * torch.sigmoid(self.tau_head(u)) * (1.0 - keep_gate(cp))
        t = torch.exp(-tau * beta_rel(alpha))
        return ((x - A * (1.0 - t)) / t.clamp(min=1e-3)).clamp(0, 1), t, tau, A, alpha


def load_dehaze_net(ckpt, device="cpu", base=48):
    """Loads either stage-2 generation. v2 is identified by its scalar optical-depth head."""
    sd = torch.load(ckpt, map_location="cpu")
    v2 = "tau_head.weight" in sd
    net = DehazeNet2(base=base) if v2 else DehazeNet(base=base)
    net.load_state_dict(sd)
    net.v2 = v2
    return net.to(device).eval()


# ------------------------------------------------------------------ composite path
def soft_gate(cp, lo=0.04, hi=0.35, eps=1e-3):
    t = ((cp - lo) / (hi - lo)).clip(0, 1)
    g = t * t * (3 - 2 * t)
    return np.where(g < eps, 0.0, g).astype(np.float32)


@torch.no_grad()
def predict_scene(net, r, cp, tile=256, overlap=96, batch=8, device="cpu", dilate=9, pad=16):
    """Tiled, reflect-padded, cosine-feathered. Clear pixels come out bit-exact."""
    C, H, W = r.shape
    stride = max(tile - overlap, 1)
    ys = sorted({min(y, max(H - tile, 0)) for y in range(0, max(H - tile + 1, 1), stride)}
                | {max(H - tile, 0)})
    xs = sorted({min(x, max(W - tile, 0)) for x in range(0, max(W - tile + 1, 1), stride)}
                | {max(W - tile, 0)})
    wy = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(tile) + 0.5) / tile)
    w2 = (np.outer(wy, wy) + 1e-3).astype(np.float32)
    out = np.zeros((3, H, W), np.float32)
    acc = np.zeros((H, W), np.float32)
    k = int(dilate) | 1
    cpd = cv2.dilate(cp, np.ones((k, k), np.uint8)) if k > 1 else cp
    todo = [(y, x) for y in ys for x in xs]
    for i in range(0, len(todo), batch):
        ch = todo[i:i + batch]
        xb = np.stack([r[:, y:y + tile, x:x + tile] for y, x in ch])
        # RAW cloud probability goes to the NETWORK; the DILATED one only opens the gate.
        # r35_core.composite makes exactly this split, and conflating them changes the
        # network's input channel and therefore its output — measured 28 dB between the two
        # products on a real scene before this was fixed, with only 55% of pixels matching.
        cb = np.stack([cp[None, y:y + tile, x:x + tile] for y, x in ch])
        cbd = np.stack([cpd[None, y:y + tile, x:x + tile] for y, x in ch])
        xt = torch.from_numpy(xb).float().to(device)
        ct = torch.from_numpy(cb).float().to(device)
        at = torch.zeros(xt.shape[0], 8, tile, tile, device=device)
        P = (pad,) * 4
        raw = net(F.pad(xt, P, mode="reflect"), F.pad(at, P, mode="reflect"),
                  F.pad(ct, P, mode="reflect"))
        if isinstance(raw, (tuple, list)):
            o, logits = raw[0], (raw[1] if len(raw) > 1 else None)
        else:
            o, logits = raw, None
        o = o[..., pad:-pad, pad:-pad].clamp(0, 1).cpu().numpy()
        # The gate is the UNION of the external detector and the network's own detection head,
        # exactly as r35_core.composite forms it. Without the head term this bundle would
        # composite differently from the evaluated pipeline and quietly produce a different
        # product — the same class of divergence as re-implementing the detector. The head may
        # only ADD cloud, and only where confident (p>0.5, saturating at 0.85), so it can never
        # weaken the clear-pixel guarantee.
        g = soft_gate(cbd)
        if logits is not None:
            p = torch.sigmoid(logits[..., pad:-pad, pad:-pad]).cpu().numpy()
            g = np.maximum(g, soft_gate(p, 0.5, 0.85))
        o = g * o + (1.0 - g) * xb                       # clear pixels = input, exactly
        for b, (y, x) in enumerate(ch):
            out[:, y:y + tile, x:x + tile] += o[b] * w2[None]
            acc[y:y + tile, x:x + tile] += w2
    return (out / np.maximum(acc[None], 1e-6)).astype(np.float32)


@torch.no_grad()
def apply_dehaze(dn, x, cp=None, device="cpu", tile=512, overlap=64, probe=1024):
    """Stage 2 over a whole scene.

    Airlight and the Angstrom exponent are estimated ONCE, on a downsampled view of the whole
    scene, and then held fixed across tiles. They describe the atmosphere, not a 512-px window;
    letting every tile re-estimate them puts a brightness step at each tile boundary, which is
    the one artefact a scene-wide radiometric correction must not introduce. Only the per-pixel
    optical depth is computed locally, which is the part that genuinely is local. Tiles are
    cosine-feathered on top of that, so nothing seams even where depth changes fast.
    """
    v2 = getattr(dn, "v2", False)
    if cp is None:
        cp = np.zeros(x.shape[-2:], np.float32)
    A = al = None
    if v2:
        s = max(1, max(x.shape[-2:]) // probe)
        xs = torch.from_numpy(x[:, ::s, ::s][None]).float().to(device)
        cps = torch.from_numpy(cp[None, None, ::s, ::s]).float().to(device)
        _, _, _, A, al = dn(xs, cps)
    H, W = x.shape[-2:]
    stride = max(tile - overlap, 1)
    ys = sorted({min(y, max(H - tile, 0)) for y in range(0, max(H - tile + 1, 1), stride)}
                | {max(H - tile, 0)})
    xs_ = sorted({min(v, max(W - tile, 0)) for v in range(0, max(W - tile + 1, 1), stride)}
                 | {max(W - tile, 0)})
    th, tw = min(tile, H), min(tile, W)
    wy = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(th) + 0.5) / th)
    wx = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(tw) + 0.5) / tw)
    w2 = (np.outer(wy, wx) + 1e-3).astype(np.float32)
    out = np.zeros_like(x)
    acc = np.zeros((H, W), np.float32)
    for y in ys:
        for xx in xs_:
            c = x[:, y:y + th, xx:xx + tw]
            ct = torch.from_numpy(c[None]).float().to(device)
            if v2:
                cc = torch.from_numpy(cp[None, None, y:y + th, xx:xx + tw]).float().to(device)
                o = dn(ct, cc, A=A, alpha=al)[0]
            else:
                o = dn(ct)[0]
            o = o[0].cpu().numpy()
            out[:, y:y + th, xx:xx + tw] += o * w2[None]
            acc[y:y + th, xx:xx + tw] += w2
    return (out / np.maximum(acc[None], 1e-6)).astype(np.float32)


def fill_ratio(pred, cp):
    m, c = cp > 0.5, cp < 0.1
    if m.sum() < 50 or c.sum() < 50:
        return float("nan")
    return float(pred[:, m].mean() / max(pred[:, c].mean(), 1e-6))



def _soft_gate_np(cp, lo=0.04, hi=0.35, eps=1e-3):
    """numpy twin of r35_core.soft_gate — this file must not import torch-side helpers."""
    import numpy as _np
    t = _np.clip((cp - lo) / (hi - lo), 0.0, 1.0)
    g = t * t * (3 - 2 * t)
    return _np.where(g < eps, 0.0, g).astype(_np.float32)


def chroma_match(pred, cp, sigma=64.0, thr=0.5, max_gain=1.8, reliable_px=128.0, strength=1.0,
                 gate=None, min_gain=1.0):
    """Restore the fill's COLOUR SATURATION to that of the ground around it.

    THE MEASUREMENT THIS IMPLEMENTS
    -------------------------------
    Everything below is referenced to the SAME TILE's own far-clear ground, so seasonal
    difference, sun angle and the QC harmonisation cancel. On genuinely cloudy acquisitions:

        chroma, fill vs own ground     PRED  0.286 / 0.339 = -0.053   (-15.6 %)
                                     TARGET  0.275 / 0.275 =  0.000
        NDVI,   fill vs own ground     PRED  0.283 / 0.331 = -0.048
                                     TARGET  0.267 / 0.268 = -0.001
        band ratio fill/ground         PRED  green 1.066  red 1.088  NIR 1.007
                                     TARGET  green 1.004  red 1.005  NIR 1.006

    Excess in the two visible bands and none in NIR: rendered as the standard false-colour
    composite (R=NIR, G=red, B=green) that washes deep-red vegetation toward pale pink exactly
    where the cloud used to be. It is the most visible defect in the product and no brightness
    metric can see it -- `level_match` corrects per-band MEANS, and the mean of three bands can
    be exactly right while the per-pixel colour CONTRAST is 16 % short. That deficit is
    regression toward the conditional mean, which is what an L2-led reconstruction does when
    evidence runs out.

    WHY THIS IS NOT A COSMETIC HACK. The target's own deficit is 0.000: real ground under a
    cloud has the same saturation as the ground beside it. So matching the fill's chroma to its
    local surroundings is estimating a quantity whose correct value is known, not dialling up a
    slider until it looks nice. And the correction is SELF-LIMITING -- on the exact-GT route the
    measured deficit is already 0.000, the estimated gain comes out ~1.0, and this becomes a
    no-op. It has to: a model that is already right must not be "corrected".

    LUMINANCE IS PRESERVED EXACTLY. The operator scales each pixel's colour away from its own
    band-mean, out = L + s*(pred - L) with L = pred.mean(band), whose band-mean is L again for
    any s. So the +-0.002 interior brightness result stands untouched and this composes with
    `level_match` rather than fighting it.

    Clear pixels are untouched: the correction is weighted by the soft gate, which is exactly
    zero wherever the pixel is clear.
    """
    import numpy as _np
    import cv2 as _cv2
    gt = (_np.zeros_like(cp) if gate is None else _np.clip(gate, 0.0, 1.0)).astype(_np.float32)
    m = (cp > thr).astype(_np.float32)
    if m.max() <= 0:
        return pred
    L = pred.mean(0, keepdims=True)
    mx, mn = pred.max(0), pred.min(0)
    c = (mx - mn) / (mx + mn + 1e-6)                    # per-pixel chroma in [0,1]
    # Same three-region split as level_match: estimate the fill's level from the part of the
    # fill that carries evidence, reference the ground from pixels the network never wrote.
    fw = m
    if reliable_px:
        d_in = _cv2.distanceTransform(m.astype(_np.uint8), _cv2.DIST_L2, 5)
        fw = ((m > 0) & (d_in <= reliable_px)).astype(_np.float32)
        if fw.sum() < 64:
            fw = m
    w = 1.0 - _np.maximum(m, gt)
    k = int(max(3, round(sigma * 3)) // 2 * 2 + 1)
    wb = _cv2.GaussianBlur(w, (k, k), sigma)
    mb = _cv2.GaussianBlur(fw, (k, k), sigma)
    ctx = _cv2.GaussianBlur(c * w, (k, k), sigma) / _np.maximum(wb, 1e-3)
    fil = _cv2.GaussianBlur(c * fw, (k, k), sigma) / _np.maximum(mb, 1e-3)
    # Support guard, for the same reason level_match needs one: where the Gaussian sees almost
    # no clear ground the ratio is a division by noise, and on a fully covered tile there is no
    # surrounding ground to match to. Fading out with local support makes it do nothing there
    # instead of doing harm.
    support = _np.clip(wb / 0.15, 0, 1).astype(_np.float32)
    s = _np.clip(fil / _np.maximum(ctx, 1e-3), 1e-3, None)
    # min_gain=1.0 lets the operator only ever ADD saturation, which sounds safe and is not:
    # the gain is a ratio of two blurred noisy estimates, so on a fill that needs NO correction
    # the noise is rectified and accumulates upward. Measured on exact-GT, where the true
    # deficit is 0.000, that one-sided clamp over-saturates by +0.009 and costs 0.21 dB.
    # Allowing a symmetric band lets the noise cancel instead of accumulate.
    s = _np.clip(1.0 / s, min_gain, max_gain)
    s = 1.0 + strength * (s - 1.0)
    aw = (_np.asarray(_soft_gate_np(cp))
          if gate is None else gt).astype(_np.float32)
    a = aw * support
    g = 1.0 + (s - 1.0) * a                             # gain -> 1 wherever the pixel is clear
    return _np.clip(L + (pred - L) * g[None], 0, 1).astype(pred.dtype)


def level_match(pred, cp, sigma=128.0, thr=0.5, max_gain=0.6, reliable_px=128.0):
    """Match the fill's LOW-FREQUENCY level to the surrounding real ground.

    The reconstruction is systematically darker than its surroundings — measured
    self-referenced against each tile's own far-clear ground, -0.063 reflectance, against a
    clear partner that reads 0.000 at the same distances. That is a DC bias, not a structural
    error, so only the smooth component is corrected and the reconstruction's detail survives.

    The applied correction is weighted by the SOFT GATE, not by the binary mask. Multiplying a
    feathered correction by `cp > 0.5` re-imposes a hard boundary and stamps a visible contour
    ring around every filled region — it was clearly visible in the first end-to-end render.
    The soft gate is smooth AND exactly zero wherever the pixel is clear, so the correction
    fades in without an edge and the identity guarantee on clear pixels still holds exactly.
    """
    m = (cp > thr).astype(np.float32)
    if m.max() <= 0:
        return pred
    w = 1.0 - m
    # Estimate the fill's own level from the part of the fill that carries evidence. Past
    # ~128 px into a cloud the network emits near-black, and letting those pixels into the
    # statistic makes the correction push the WRONG WAY (measured 0.88 -> 0.78 on a real
    # scene). The correction is still applied everywhere inside the gate.
    fw = m
    if reliable_px:
        d_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        fw = ((m > 0) & (d_in <= reliable_px)).astype(np.float32)
        if fw.sum() < 64:
            fw = m
    k = int(max(3, round(sigma * 3)) // 2 * 2 + 1)
    wb = cv2.GaussianBlur(w, (k, k), sigma)
    mb = cv2.GaussianBlur(fw, (k, k), sigma)
    # SUPPORT GUARD. `ctx` is the surrounding clear ground's level; where the Gaussian sees
    # almost no clear ground that estimate is meaningless and the division by wb amplifies
    # whatever noise is there. On exact same-date GT with the cloud covering the WHOLE tile the
    # unguarded version cost 10 dB (30.31 -> 19.98). Fading the correction out with the local
    # clear-ground support makes it self-limiting: on a fully covered region it now does
    # nothing instead of doing harm.
    support = np.clip(wb / 0.15, 0, 1).astype(np.float32)
    apply = soft_gate(cp) * support              # smooth, and exactly 0 on clear pixels
    out = pred.copy()
    for c in range(pred.shape[0]):
        ctx = cv2.GaussianBlur(pred[c] * w, (k, k), sigma) / np.maximum(wb, 1e-3)
        fil = cv2.GaussianBlur(pred[c] * fw, (k, k), sigma) / np.maximum(mb, 1e-3)
        d = np.clip(ctx - fil, -max_gain, max_gain)
        out[c] = np.clip(pred[c] + d * apply, 0, 1)
    return out


def quicklook(path, r, cp, pred, cloud_frac, dehazed=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = max(1, max(r.shape[-2:]) // 1600)
    si, sp, sc = r[:, ::k, ::k], pred[:, ::k, ::k], cp[::k, ::k]
    clear = sc < 0.2
    src = si[:, clear] if clear.sum() > 1000 else si.reshape(3, -1)
    lo, hi = np.percentile(src, 2), np.percentile(src, 98)

    def st(im):
        return np.clip((fcc(im) - lo) / max(hi - lo, 1e-6), 0, 1)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.2))
    for a, (t, im, kw) in zip(ax, [(f"BEFORE — cloud {cloud_frac:.0%}", st(si), {}),
                                   ("CLOUD MASK", sc, {"cmap": "gray"}),
                                   ("AFTER" + (" + dehaze" if dehazed else ""), st(sp), {})]):
        a.imshow(im, **kw); a.set_title(t, fontsize=13); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()
