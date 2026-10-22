"""Score predictions on the Akash-LISS4-CR test set.

    python tools/score.py --root <dataset_root> --pred my_method.npy [--name "My method"]

`my_method.npy` is float [N,3,256,256] in [0,1], one prediction per test tile in test/meta.json
order (G/R/NIR). Every method is given the same cloudy tile, radar, terrain and reference cloud
mask; scoring is per tile and reported overall, by cloud regime, by cloud class, and on the
unseen-location subset. Metric code is identical to the code used for the paper's tables.
"""
import os, json, math, argparse
import numpy as np, torch
import torch.nn.functional as F


def _gauss(win, sigma=1.5):
    g = torch.tensor([math.exp(-(i - win // 2) ** 2 / (2 * sigma ** 2)) for i in range(win)])
    return (g / g.sum()).float()


def ssim(x, y, win=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = _gauss(win).to(x.device)
    k = (g[:, None] @ g[None, :])[None, None].repeat(x.shape[1], 1, 1, 1)
    p = win // 2
    mx = F.conv2d(x, k, padding=p, groups=x.shape[1]); my = F.conv2d(y, k, padding=p, groups=x.shape[1])
    sxx = F.conv2d(x * x, k, padding=p, groups=x.shape[1]) - mx ** 2
    syy = F.conv2d(y * y, k, padding=p, groups=x.shape[1]) - my ** 2
    sxy = F.conv2d(x * y, k, padding=p, groups=x.shape[1]) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean()


def psnr(x, y):
    return 10 * torch.log10(1.0 / (F.mse_loss(x, y) + 1e-9))


def psnr_masked(x, y, m):
    mb = (m > 0.5).float(); npix = mb.sum()
    if float(npix) < 0.005 * m.shape[-1] * m.shape[-2]:
        return torch.tensor(float("nan"))
    d = ((x - y) ** 2 * mb).sum() / (npix * x.shape[1] + 1e-9)
    return 10 * torch.log10(1.0 / (d + 1e-9))


def sam_deg(x, y, m=None):
    num = (x * y).sum(1); den = x.norm(dim=1) * y.norm(dim=1) + 1e-8
    ang = torch.acos((num / den).clamp(-1 + 1e-7, 1 - 1e-7)) * 180 / math.pi
    if m is None:
        return ang.mean()
    mm = m[:, 0]
    return (ang * mm).sum() / (mm.sum() + 1e-8)


def ndvi_mae(x, y, m=None):
    nd = lambda z: (z[:, 2] - z[:, 1]) / (z[:, 2] + z[:, 1] + 1e-6)
    d = (nd(x) - nd(y)).abs()
    if m is None:
        return d.mean()
    mm = m[:, 0]
    return (d * mm).sum() / (mm.sum() + 1e-8)


def detail_ratio(p, t):
    g = lambda z: (z[..., :, 1:] - z[..., :, :-1]).abs().mean((1, 2, 3)) + (z[..., 1:, :] - z[..., :-1, :]).abs().mean((1, 2, 3))
    return g(p) / (g(t) + 1e-9)


def tile_metrics(pred, tgt, cm):
    r = {"psnr": psnr(pred, tgt).item(), "psnr_cloud": psnr_masked(pred, tgt, cm).item(),
         "ssim": ssim(pred, tgt).item(), "sam": sam_deg(pred, tgt).item(),
         "sam_cloud": sam_deg(pred, tgt, cm).item(), "ndvi_cloud": ndvi_mae(pred, tgt, cm).item(),
         "detail": float(detail_ratio(pred, tgt).mean())}
    vis = (cm <= 0.5).float()
    if float(vis.mean()) > 0.02:
        d = (((pred - tgt) ** 2) * vis).sum() / (vis.sum() * pred.shape[1])
        r["psnr_clear"] = float(10 * torch.log10(1.0 / (d + 1e-9)))
    return r


def summarise(rows, meta):
    keys = ("psnr", "psnr_cloud", "psnr_clear", "ssim", "sam", "sam_cloud", "ndvi_cloud", "detail")
    agg = lambda R: {k: float(np.nanmean([r.get(k, np.nan) for r in R])) for k in keys} | {"n": len(R)}
    out = {"all": agg(rows)}
    for field in ("regime", "cloud_class"):
        for v in sorted({m[field] for m in meta}):
            out[f"{field}={v}"] = agg([r for r in rows if meta[r["i"]][field] == v])
    out["unseen_location"] = agg([r for r in rows if meta[r["i"]]["unseen_location"]])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="method"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = os.path.join(a.root, "test")
    Y, M = np.load(f"{d}/target.npy", mmap_mode="r"), np.load(f"{d}/cloudmask.npy", mmap_mode="r")
    meta = json.load(open(f"{d}/meta.json")); P = np.load(a.pred, mmap_mode="r")
    assert P.shape[0] == len(meta), f"expected {len(meta)} predictions, got {P.shape[0]}"
    rows = []
    for i in range(len(meta)):
        p = torch.from_numpy(np.asarray(P[i], np.float32))[None].clamp(0, 1)
        y = torch.from_numpy(np.asarray(Y[i], np.float32))[None]
        m = torch.from_numpy(np.asarray(M[i], np.float32))[None, None]
        r = tile_metrics(p, y, m); r["i"] = i; rows.append(r)
    s = summarise(rows, meta)
    print(json.dumps({a.name: s["all"]}, indent=1))
    if a.out:
        json.dump({"method": a.name, "summary": s, "rows": rows}, open(a.out, "w"))
