"""Mirror the whole project archive, Earther/research10-archive, to khamirdesai/Akash-LISS4-CR-archive with every
path kept. Each distinct content (by LFS sha256, or git blob id for small files) is downloaded once and committed
under every path that holds it; the Hub stores repeated content once. Resumable: paths already in the mirror with the
right size are skipped, so the job can be stopped and restarted at any time.

    HF_TOKEN=... python3 -I mirror_archive.py <work dir> <listing.json>

<listing.json> is the source listing (path, size, blob_id, sha256), e.g. from HfApi.list_repo_tree(recursive=True).
The source's own README.md and .gitattributes are kept as _source/README.md and _source/.gitattributes."""
import collections, json, os, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

SRC, DST = "Earther/research10-archive", "khamirdesai/Akash-LISS4-CR-archive"
WORK, LISTING = sys.argv[1], sys.argv[2]
BATCH_BYTES, BATCH_OPS, DL_THREADS = int(os.environ.get("BATCH_GB", "5")) * 10**9, 1500, 8
api = HfApi(token=os.environ["HF_TOKEN"])
LOG = open(os.path.join(WORK, "mirror.log"), "a", buffering=1)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
dst_path = lambda p: "_source/" + p if p in ("README.md", ".gitattributes") else p

rows = json.load(open(LISTING))
groups = collections.defaultdict(list)
for r in rows:
    groups[("sha256:" + r["sha256"]) if r["sha256"] else ("git:" + r["blob_id"])].append(r)
have = {}
if api.repo_exists(DST, repo_type="dataset"):
    have = {f.path: f.size for f in api.list_repo_tree(DST, repo_type="dataset", recursive=True) if getattr(f, "size", None) is not None}
todo = []
for k, g in sorted(groups.items(), key=lambda kv: min(r["path"] for r in kv[1])):
    need = [r for r in g if have.get(dst_path(r["path"])) != r["size"]]
    if need: todo.append((min(g, key=lambda r: r["path"]), need))
total = sum(src["size"] for src, _ in todo); done_bytes = 0; t0 = time.time()
log(f"start: {len(todo)} contents to copy ({total/1e12:.3f} TB), {len(have)} paths already in the mirror")

batches, cur, cur_b = [], [], 0
for item in todo:
    cur.append(item); cur_b += item[0]["size"]
    if cur_b >= BATCH_BYTES or sum(len(n) for _, n in cur) >= BATCH_OPS:
        batches.append(cur); cur, cur_b = [], 0
if cur: batches.append(cur)


def retry(fn, what, tries=8):
    for t in range(tries):
        try: return fn()
        except Exception as e:
            wait = min(600, 15 * 2 ** t); log(f"retry {t + 1}/{tries} {what}: {type(e).__name__}: {str(e)[:300]} (sleep {wait}s)")
            time.sleep(wait)
    raise RuntimeError(f"gave up: {what}")


def fetch(i, batch):
    d = os.path.join(WORK, f"b{i:05d}")
    with ThreadPoolExecutor(DL_THREADS) as ex:
        paths = list(ex.map(lambda it: retry(lambda: hf_hub_download(SRC, it[0]["path"], repo_type="dataset", local_dir=d),
                                             f"download {it[0]['path']}"), batch))
    for (src, _), p in zip(batch, paths):
        assert os.path.getsize(p) == src["size"], f"size mismatch {src['path']}"
    return d, paths


def commit(i, batch, paths):
    ops = [CommitOperationAdd(path_in_repo=dst_path(r["path"]), path_or_fileobj=p) for (_, need), p in zip(batch, paths) for r in need]
    retry(lambda: api.create_commit(DST, ops, repo_type="dataset", num_threads=8,
                                    commit_message=f"Mirror batch {i + 1}/{len(batches)}: {len(ops)} files from {batch[0][0]['path'].split('/')[0]}"),
          f"commit batch {i + 1}")


with ThreadPoolExecutor(1) as pre:
    nxt = pre.submit(fetch, 0, batches[0]) if batches else None
    for i, batch in enumerate(batches):
        d, paths = nxt.result()
        nxt = pre.submit(fetch, i + 1, batches[i + 1]) if i + 1 < len(batches) else None   # download ahead while uploading
        commit(i, batch, paths)
        shutil.rmtree(d, ignore_errors=True)
        done_bytes += sum(src["size"] for src, _ in batch); el = time.time() - t0; rate = done_bytes / el
        log(f"batch {i + 1}/{len(batches)} done: {done_bytes/1e12:.3f}/{total/1e12:.3f} TB, {rate/1e6:.0f} MB/s, "
            f"ETA {(total - done_bytes) / max(rate, 1) / 3600:.1f} h")
log("all done")
