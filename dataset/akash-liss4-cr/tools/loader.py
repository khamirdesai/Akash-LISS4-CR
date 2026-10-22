"""PyTorch loader for Akash-LISS4-CR.

Layout (relative to --root):
  curated/{train,val}/<shard>_{cloudy,clear,alpha,sid,yx,coh,w,hab}.npy   paired tiles, 1024 per shard
      cloudy, clear  uint16 [3,256,256]  LISS-IV B2/B3/B4 (G/R/NIR) 10-bit DN
      alpha          float16 [256,256]   cloud opacity of the cloudy tile, [0,1]
      coh, w         uint8               cross-date coherence flag / sampling weight
      hab            float16 [3,2]       per-band (gain, bias) harmonising the clear partner
                                         into the cloudy date's radiometry
  pool/<batch>/<tier>/pairs_{train,val}/<shard>_*.npy                  extended pool (same fields minus coh/w)
  aux/sar/<scene>.npy   float16 [2, rows/4, cols/4]  Sentinel-1 VV, VH, gamma0 dB in [-25,0] -> [0,1]
  aux/dem/<scene>.npy   float16 [2, rows/4, cols/4]  elevation (stored with 1.5 headroom), hillshade
  test/{cloudy,target,cloudmask,sar,dem}.npy + meta.json                the fixed benchmark
  splits/{train,val,test}.json, splits/real_world_cities.json

Each tile carries its scene id (`sid`) and top-left offset (`yx`) on the 5 m product grid; radar
and terrain are cropped from the per-scene stores at that offset. The crop code below is the
code the released models were trained with.
"""
import os, json
import numpy as np
import cv2
import torch

DOWN = 4                 # aux stores are kept at 20 m (5 m grid / 4)
ELEV_HEADROOM = 1.5      # elevation is stored as (dem - p5) / (p95 - p5) clipped at 1.5


def refl(u16):
    """LISS-IV 10-bit DN -> [0,1]."""
    return np.clip(u16.astype(np.float32) / 1023.0, 0, 1)


def _safe(sid):
    return str(sid).replace("/", "__")


class AuxStore:
    def __init__(self, root):
        self.root, self._c = root, {}

    def _arr(self, kind, sid):
        f = os.path.join(self.root, kind, _safe(sid) + ".npy")
        if not os.path.exists(f):
            return None
        if f not in self._c:
            self._c[f] = np.load(f, mmap_mode="r")
        return self._c[f]

    def tile(self, kind, sid, y, x, size=256):
        a = self._arr(kind, sid)
        if a is None or y < 0:
            return np.zeros((2, size, size), np.float32)
        y0, x0, s = int(y) // DOWN, int(x) // DOWN, size // DOWN
        c = np.asarray(a[:, max(0, y0):y0 + s, max(0, x0):x0 + s], np.float32)
        if c.shape[1] < s or c.shape[2] < s:
            if c.shape[1] == 0 or c.shape[2] == 0:
                return np.zeros((2, size, size), np.float32)
            c = np.pad(c, ((0, 0), (0, s - c.shape[1]), (0, s - c.shape[2])), mode="edge")
        out = np.stack([cv2.resize(c[k], (size, size)) for k in range(2)]).astype(np.float32)
        if kind == "dem":
            out[0] /= ELEV_HEADROOM
            out = np.clip(out, 0, 1)
        return out


class PairedTiles(torch.utils.data.Dataset):
    """Real cloudy tile + other-date clear partner + cloud opacity + radar + terrain."""

    def __init__(self, root, split="train", source="curated"):
        assert split in ("train", "val")
        self.dir = os.path.join(root, source, split)
        self.aux = AuxStore(os.path.join(root, "aux"))
        self.shards = sorted({f.rsplit("_", 1)[0] for f in os.listdir(self.dir) if f.endswith("_clear.npy")})
        self.index = []
        for s in self.shards:
            n = np.load(os.path.join(self.dir, f"{s}_clear.npy"), mmap_mode="r").shape[0]
            self.index += [(s, k) for k in range(n)]
        self._m = {}

    def _f(self, s, f):
        key = (s, f)
        if key not in self._m:
            p = os.path.join(self.dir, f"{s}_{f}.npy")
            self._m[key] = np.load(p, mmap_mode="r") if os.path.exists(p) else None
        return self._m[key]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, k = self.index[i]
        sid = str(self._f(s, "sid")[k]); y, x = (int(v) for v in self._f(s, "yx")[k])
        out = {"cloudy": refl(self._f(s, "cloudy")[k]), "clear": refl(self._f(s, "clear")[k]),
               "sar": self.aux.tile("sar", sid, y, x), "dem": self.aux.tile("dem", sid, y, x),
               "sid": sid, "yx": np.array([y, x])}
        a = self._f(s, "alpha")
        if a is not None:
            out["alpha"] = np.asarray(a[k], np.float32) / (255.0 if a.dtype == np.uint8 else 1.0)
        for f in ("coh", "w", "hab"):
            v = self._f(s, f)
            if v is not None:
                out[f] = np.asarray(v[k], np.float32)
        return {k2: (torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v) for k2, v in out.items()}


class TestSet(torch.utils.data.Dataset):
    """The fixed exact-ground-truth benchmark: real LISS-IV cloud transplanted onto clear tiles."""

    def __init__(self, root):
        d = os.path.join(root, "test")
        self.x, self.y, self.m = (np.load(os.path.join(d, f"{n}.npy"), mmap_mode="r") for n in ("cloudy", "target", "cloudmask"))
        self.sar, self.dem = (np.load(os.path.join(d, f"{n}.npy"), mmap_mode="r") for n in ("sar", "dem"))
        self.meta = json.load(open(os.path.join(d, "meta.json")))

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        t = lambda a: torch.from_numpy(np.asarray(a[i], np.float32))
        return {"cloudy": t(self.x), "target": t(self.y), "cloudmask": t(self.m)[None],
                "sar": t(self.sar), "dem": t(self.dem), "i": i}
