"""Reference-free scores on genuine cloud (the real-cloud test subset, test_realcloud/).

    python tools/score_real.py --root <dataset_root> --pred my_method.npy [--name "My method"]

`my_method.npy` is float [N,3,256,256] in [0,1], one output per tile of test_realcloud/meta.json,
produced from `cloudy_u16` (divide by 1023) with `mask` (uint8, divide by 255) as the cloud mask.
Build the tile arrays first with `tools/materialize.py` (from the Hub) or `tools/build_realcloud.py`
(from the archive). Real cloud has no exact
target, so these measures need none:

  seam    mean gradient on a 3-px band around the mask boundary / mean gradient on visible ground
          (1 means no visible seam; above 1, the fill's edge is stronger than the ground's texture)
  chroma  mean chroma (max - min) / (max + min) of the fill / that of the same output's ground more
          than 40 px from the mask (1 means no deficit; the paper's real-cloud chroma test)

The clear partner of the same ground from another date is included (`clear_u16`, harmonised with
`hab`), but it is not a pixel target: on these tiles it agrees with the pixels the mask marks
visible at a median 19.7 dB PSNR, partly because the mask misses grey or shadowed cloud. A score
against it measures agreement with another date, not reconstruction error.
"""
import os, json, argparse
import numpy as np, cv2


def _grad(z):
    g = z.mean(0)
    return np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]


def seam_ratio(out, mask):
    m = (mask > 0.5).astype(np.uint8)
    band = (cv2.dilate(m, np.ones((3, 3), np.uint8)) - cv2.erode(m, np.ones((3, 3), np.uint8)))[:-1, :-1] > 0
    vis = cv2.erode((mask < 0.1).astype(np.uint8), np.ones((5, 5), np.uint8))[:-1, :-1] > 0
    if band.sum() <= 100 or vis.sum() <= 500:
        return float("nan")
    G = _grad(out)
    return float(G[band].mean() / (G[vis].mean() + 1e-6))


def chroma_ratio(out, mask, far_px=40):
    """The paper's chroma test: chroma (max - min) / (max + min) of the fill relative to the SAME output's
    far-clear ground (more than `far_px` from the mask), so season, sun angle and harmonisation cancel."""
    c = (out.max(0) - out.min(0)) / (out.max(0) + out.min(0) + 1e-6)
    m = (mask > 0.5).astype(np.uint8)
    fill = m > 0
    far = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) > far_px
    if fill.sum() < 256 or far.sum() < 256:
        return float("nan")
    return float(c[fill].mean() / (c[far].mean() + 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="method")
    a = ap.parse_args()
    T = os.path.join(a.root, "test_realcloud")
    meta = json.load(open(os.path.join(T, "meta.json")))
    X = np.load(os.path.join(T, "cloudy_u16.npy"), mmap_mode="r"); M = np.load(os.path.join(T, "mask.npy"), mmap_mode="r")
    P = np.load(a.pred, mmap_mode="r")
    assert len(P) == len(meta), f"{len(P)} predictions for {len(meta)} tiles"
    rows = []
    for j in range(len(meta)):
        x = np.clip(np.asarray(X[j], np.float32) / 1023.0, 0, 1); m = np.asarray(M[j], np.float32) / 255.0; o = np.clip(np.asarray(P[j], np.float32), 0, 1)
        rows.append({"i": j, "pair": meta[j]["pair"], "seam": seam_ratio(o, m), "chroma": chroma_ratio(o, m)})
    s = {k: float(np.nanmean([r[k] for r in rows])) for k in ("seam", "chroma")}
    print(f"{a.name}: n={len(rows)}  seam {s['seam']:.2f}  chroma {s['chroma']:.2f}")
    json.dump({"method": a.name, "summary": s, "rows": rows}, open(f"{a.name.replace(' ', '_')}_real.json", "w"))


if __name__ == "__main__":
    main()
