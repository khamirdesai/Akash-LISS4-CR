"""Check the archive mirror, khamirdesai/Akash-LISS4-CR-archive, against the original, Earther/research10-archive.

1. Listings: the original's tree minus the excluded files must equal the release listing, and the mirror's tree must
   hold every listed path with the same size and the same LFS sha256 or git blob id.
2. Bytes: every distinct content is streamed from the mirror and hashed (sha256 for LFS files, the git blob hash for
   the rest) and compared with the original's. Contents that verify_tiles.py already hashes (the tile shards and the
   radar and terrain stores the release reads) are skipped here; its results cover them. Resumable.

    python3 -I verify_archive.py <out dir> <listing.json> <excluded.json> <index dir> [threads]"""
import collections, hashlib, json, os, sys, threading, time
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq, requests
from huggingface_hub import HfApi

SRC, MIRROR = "Earther/research10-archive", "khamirdesai/Akash-LISS4-CR-archive"
OUT, LISTING, EXCLUDED, IDX = sys.argv[1:5]
THREADS = int(sys.argv[5]) if len(sys.argv) > 5 else 8
CA = os.environ.get("REQUESTS_CA_BUNDLE", True)
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "verify_archive.log"), "a", buffering=1)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
RES = os.path.join(OUT, "verify_archive.jsonl")
dst_path = lambda p: "_source/" + p if p in ("README.md", ".gitattributes") else p
rows = json.load(open(LISTING)); L = {r["path"]: r for r in rows}
tl = threading.local()


def tree(repo):
    for t in range(10):
        try:
            return {f.path: (f.size, f.lfs.sha256 if f.lfs else None, f.blob_id)
                    for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True) if getattr(f, "size", None) is not None}
        except Exception as e:
            log(f"retry tree {repo}: {type(e).__name__} {str(e)[:160]}"); time.sleep(min(600, 30 * 2 ** t))


rep_path = os.path.join(OUT, "listings.json")
if not os.path.exists(rep_path):
    src, mir = tree(SRC), tree(MIRROR); exc = {e["path"] for e in json.load(open(EXCLUDED))}
    want = {p: (r["size"], r["sha256"], r["blob_id"]) for p, r in L.items()}
    src_kept = {p: v for p, v in src.items() if p not in exc}
    rep = {"source_files": len(src), "excluded": len(exc), "excluded_present_in_source": len(exc & set(src)),
           "release_listing_files": len(want),
           "source_minus_excluded_vs_listing": {"missing": sorted(set(want) - set(src_kept))[:20], "extra": sorted(set(src_kept) - set(want))[:20],
                                                "changed": sorted(p for p in set(want) & set(src_kept) if src_kept[p] != want[p])[:20]},
           "mirror_files": len(mir)}
    miss, diff = [], []
    for p, (size, sha, blob) in want.items():
        m = mir.get(dst_path(p))
        if m is None: miss.append(p)
        elif m[0] != size or (sha and m[1] != sha) or (not sha and m[2] != blob): diff.append(p)
    rep["mirror_vs_listing"] = {"missing": miss[:20], "missing_count": len(miss), "mismatch": diff[:20], "mismatch_count": len(diff),
                                "extra": sorted(set(mir) - {dst_path(p) for p in want})}
    rep["mirror_bytes_by_path"] = sum(r["size"] for r in rows)
    json.dump(rep, open(rep_path, "w"), indent=1); log("listings:", json.dumps(rep)[:2000])

# contents verify_tiles.py hashes
covered = set()
for cfg in ("curated", "pool"):
    d = pq.read_table(os.path.join(IDX, f"{cfg}.parquet"), columns=["archive_shard", "pair_name"]).to_pandas()
    for s in d.archive_shard.unique():
        for k in ["cloudy", "clear", "alpha"] + (["coh", "w", "hab"] if cfg == "curated" else []): covered.add(f"{s}_{k}.npy")
    for n in d.pair_name.unique():
        for st in ("04_models_and_runs/r34/sar_store", "03_liss4_dem/dem_store"): covered.add(f"{st}/{n.replace('/', '__')}.npy")
groups = collections.defaultdict(list)
for r in rows: groups[("sha256:" + r["sha256"]) if r["sha256"] else ("git:" + r["blob_id"])].append(r["path"])
covered_keys = {k for k, ps in groups.items() if any(p in covered for p in ps)}
done = {json.loads(l)["key"] for l in open(RES)} if os.path.exists(RES) else set()
todo = sorted((k for k in groups if k not in covered_keys and k not in done), key=lambda k: -L[groups[k][0]]["size"])
log(f"start: {len(groups)} distinct contents; {len(covered_keys)} hashed by verify_tiles; {len(done)} done; {len(todo)} to hash "
    f"({sum(L[groups[k][0]]['size'] for k in todo) / 1e12:.3f} TB)")


def check(k):
    p = min(groups[k]); r = L[p]; url = f"https://huggingface.co/datasets/{MIRROR}/resolve/main/{quote(dst_path(p), safe='/')}"
    for t in range(12):
        try:
            if not hasattr(tl, "s"): tl.s = requests.Session(); tl.s.verify = CA
            h = hashlib.sha256() if r["sha256"] else hashlib.sha1(b"blob %d\0" % r["size"]); n = 0
            with tl.s.get(url, stream=True, timeout=(30, 300)) as q:
                if q.status_code == 429: time.sleep(int(q.headers.get("Retry-After", 60)) + 1); continue
                q.raise_for_status()
                for c in q.iter_content(1 << 22): h.update(c); n += len(c)
            got = h.hexdigest()
            return {"key": k, "path": p, "paths": len(groups[k]), "size": r["size"], "read": n,
                    "ok": n == r["size"] and got == (r["sha256"] or r["blob_id"])}
        except Exception as e:
            log(f"retry {t + 1} {p}: {type(e).__name__} {str(e)[:160]}"); time.sleep(min(300, 10 * 2 ** t))
    log(f"error {p}: gave up (left for the next run)")


out = open(RES, "a", buffering=1); t0 = time.time(); nb = 0; lock = threading.Lock()
with ThreadPoolExecutor(THREADS) as ex:
    for i, res in enumerate(ex.map(check, todo)):
        if res is None: continue
        with lock: out.write(json.dumps(res) + "\n")
        nb += res["size"]
        if not res["ok"]: log("FAIL", json.dumps(res))
        if i % 200 == 0:
            el = time.time() - t0; log(f"{i + 1}/{len(todo)} contents, {nb / 1e12:.3f} TB, {nb / el / 1e6:.0f} MB/s")
log("all done")
