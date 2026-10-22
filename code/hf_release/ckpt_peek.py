"""Read what a PyTorch checkpoint holds (tensor names and shapes, parameter count, scalar fields such as epoch and best
score) from its first few megabytes, without downloading the weights. A .pt file is a zip whose first entry is the
pickled object graph; tensors in it are references to storages stored later in the zip. The pickle is read with a
restricted unpickler that resolves only torch's tensor-rebuild functions and builtin containers, so no code runs."""
import io, pickle, struct, zlib, collections
import requests

URL = "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive/resolve/main/"


class _Ref:
    def __init__(self, shape): self.shape = tuple(shape)


def _rebuild_tensor(storage, offset, size, stride, *a, **k): return _Ref(size)
def _rebuild_param(data, *a, **k): return data
def _ordered_dict(*a, **k): return collections.OrderedDict(*a, **k)


class _Unpickler(pickle.Unpickler):
    ALLOW = {("collections", "OrderedDict"): _ordered_dict, ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
             ("torch._utils", "_rebuild_tensor"): _rebuild_tensor, ("torch._utils", "_rebuild_parameter"): _rebuild_param,
             ("builtins", "set"): set, ("builtins", "frozenset"): frozenset, ("builtins", "slice"): slice, ("builtins", "complex"): complex}

    def find_class(self, module, name):
        if (module, name) in self.ALLOW: return self.ALLOW[(module, name)]
        if module == "torch" and name.endswith("Storage") or (module, name) == ("torch", "device") or module.startswith("numpy"):
            return lambda *a, **k: None
        return lambda *a, **k: f"<{module}.{name}>"          # anything else becomes an inert placeholder

    def persistent_load(self, pid): return None


def _range(path, a, b, session):
    r = session.get(URL + path, headers={"Range": f"bytes={a}-{b}"}, timeout=120); r.raise_for_status(); return r.content


def peek(path, session=None, first=2 << 20):
    s = session or requests.Session()
    head = _range(path, 0, first - 1, s)
    if head[:4] != b"PK\x03\x04": return {"format": "not a zip (legacy pickle)"}
    off = 0
    while head[off:off + 4] == b"PK\x03\x04":
        flags, method = struct.unpack("<HH", head[off + 6:off + 10])
        csize, usize = struct.unpack("<II", head[off + 18:off + 26])
        nlen, xlen = struct.unpack("<HH", head[off + 26:off + 30])
        name = head[off + 30:off + 30 + nlen].decode("utf8", "replace"); start = off + 30 + nlen + xlen
        if name.endswith("data.pkl"):
            if method == 0:                                 # stored: the unpickler stops at the pickle's STOP opcode
                buf = head[start:]
                for _ in range(6):
                    try: return {"format": "zip", "object": _Unpickler(io.BytesIO(buf)).load()}
                    except (EOFError, pickle.UnpicklingError, struct.error, IndexError):
                        more = _range(path, len(head), len(head) + 2 * len(head) - 1, s); head += more; buf = head[start:]
                raise IOError(f"could not read data.pkl of {path}")
            if start + csize > len(head): head = head + _range(path, len(head), start + csize + 1, s)
            return {"format": "zip", "object": _Unpickler(io.BytesIO(zlib.decompress(head[start:start + csize], -15))).load()}
        if flags & 8 or csize in (0, 0xFFFFFFFF): break       # sizes in a data descriptor or zip64: stop scanning
        off = start + csize
    return {"format": "zip (data.pkl not first)"}


def summarize(obj):
    """state dicts found in the object, their parameter counts, and scalar metadata"""
    out = {"scalars": {}, "state_dicts": {}}
    def is_sd(d): return isinstance(d, dict) and d and all(isinstance(v, _Ref) for v in d.values())
    if is_sd(obj): out["state_dicts"]["(root)"] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if is_sd(v): out["state_dicts"][str(k)] = v
            elif isinstance(v, (int, float, str, bool)) and len(str(v)) < 200: out["scalars"][str(k)] = v
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, (int, float, str, bool)) and len(str(vv)) < 200: out["scalars"][f"{k}.{kk}"] = vv
    res = {"scalars": out["scalars"], "state_dicts": {}}
    for k, sd in out["state_dicts"].items():
        n = 0
        for t in sd.values():
            p = 1
            for d in t.shape: p *= d
            n += p
        res["state_dicts"][k] = {"tensors": len(sd), "elements": n, "keys_sample": list(sd)[:3],
                                 "shapes": {kk: list(sd[kk].shape) for kk in sd if kk in ("sar.blocks.0.0.weight", "stem_o.0.weight", "e1.0.weight", "net.inp.weight")},
                                 "has_ffc": any(kk.startswith("ffc.") for kk in sd), "has_szip": any(kk.startswith("szip.") for kk in sd)}
    return res
