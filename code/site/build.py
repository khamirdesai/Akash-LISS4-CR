"""Build the project page and the data portal from src/ into self-contained static sites.

    python3 -I build.py <out dir> <assets dir> <media dir> <tiles dir> <verify dir> [--docs <repo docs dir>]

<assets dir> holds the figures and scene images, <media dir> the videos from make_media.py, <tiles dir> the
benchmark tile renders, <verify dir> the results of verify_tiles.py / verify_archive.py (run0, run1, arch).
Writes <out>/main and <out>/data (one Space each); with --docs also the GitHub mirror (docs/ and docs/data/)."""
import datetime, glob, json, os, shutil, sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
OUT, ASSETS, MEDIA, TILES, VER = sys.argv[1:6]
DOCS = sys.argv[sys.argv.index("--docs") + 1] if "--docs" in sys.argv else None
PROJECT = "https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR"
read = lambda p: open(os.path.join(SRC, p), encoding="utf-8").read()
TILE_ROWS, CAT = json.load(open(os.path.join(SRC, "tiles.json"))), json.load(open(os.path.join(SRC, "cat.json")))
N_TILES, N_SHARDS, N_FILES, N_CONTENTS, N_COVERED = 2_790_692, 5464, 5476, 38735, 16712


def verify_summary():
    tiles = [json.loads(l) for k in (0, 1) for f in [os.path.join(VER, f"run{k}", "verify_tiles.jsonl")] if os.path.exists(f) for l in open(f)]
    rows = sum(t["rows"] for t in tiles); bad = sum(t["bad_count"] for t in tiles)
    missing = sum(t["missing_rows"] for t in tiles); dup = sum(t["extra_or_dup_rows"] for t in tiles)
    src_bad = sum(len(t["src_hash_bad"]) for t in tiles); rel_bad = sum(len(t["rel_hash_bad"]) for t in tiles)
    qa = {}
    for t in tiles:
        for k, v in t["qa"].items(): qa[k] = qa.get(k, 0) + v
    tiles_done = len(tiles) == N_SHARDS and rows == N_TILES
    lst = json.load(open(os.path.join(VER, "arch", "listings.json")))
    arch = [json.loads(l) for l in open(os.path.join(VER, "arch", "verify_archive.jsonl"))] if os.path.exists(os.path.join(VER, "arch", "verify_archive.jsonl")) else []
    a_fail = sum(not a["ok"] for a in arch); a_bytes = sum(a["size"] for a in arch)
    arch_done = len(arch) == N_CONTENTS - N_COVERED and tiles_done
    hashed = len(arch) + (N_COVERED if tiles_done else 0)
    listing_ok = not (lst["source_minus_excluded_vs_listing"]["missing"] or lst["source_minus_excluded_vs_listing"]["extra"] or
                      lst["source_minus_excluded_vs_listing"]["changed"] or lst["mirror_vs_listing"]["missing_count"] or lst["mirror_vs_listing"]["mismatch_count"])
    clean = not (bad or missing or dup or src_bad or rel_bad or a_fail)
    done = tiles_done and arch_done
    lead = ("Every tile of curated and pool was decoded and compared with the archive it came from, and every byte of the archive was read back and hashed. "
            "Nothing failed." if done and clean else
            f"Running now: {rows:,} of {N_TILES:,} tiles and {hashed:,} of {N_CONTENTS:,} archive contents checked so far, "
            f"{'with no failures' if clean else 'with failures listed below'}.")
    pad = qa.get("radar_edge_padded", 0)
    checks = [
        {"ok": tiles_done and not bad, "title": "Every curated and pool tile matches its source",
         "text": f"{rows:,} of {N_TILES:,} tiles in {N_FILES:,} Parquet files, decoded one by one. Cloudy, clear and cloud opacity equal the archive arrays bit for bit; "
                 f"radar and terrain equal the training crop of the scene's stores; curated's coherence, weight and harmonisation equal the source. Mismatching tiles: {bad}."},
        {"ok": tiles_done and not (missing or dup), "title": "Every row and every field is accounted for",
         "text": f"Pair, location, both dates, cloud class, position, shard and split equal the index for every row, and each of the {N_TILES:,} index rows appears exactly once "
                 f"({missing} missing, {dup} duplicated or extra)."},
        {"ok": tiles_done and not (src_bad or rel_bad), "title": "The bytes are the original's",
         "text": f"The {N_COVERED:,} archive files those tiles are read from hash to the SHA-256 the original archive records, and all {N_FILES:,} Parquet files hash to the SHA-256 the Hub records."},
        {"ok": listing_ok, "title": "The archive mirror is complete",
         "text": f"The original holds {lst['source_files']:,} files. All {lst['release_listing_files']:,} published paths are present with the original size and hash. "
                 f"The other {lst['excluded']} files (1.6 GB: browser profiles, shell histories, assistant and transfer logs, one editor state) were withheld because they held credentials or personal data."},
        {"ok": arch_done and not a_fail, "title": "Every archive byte was read back",
         "text": f"{hashed:,} of {N_CONTENTS:,} distinct contents{', all 4.90 TB,' if arch_done else ''} streamed back from the mirror and hashed again "
                 f"(SHA-256 for large files, the git blob hash for small ones). Failures: {a_fail}."},
        {"ok": True, "title": "The checker catches a one-bit change",
         "text": "Flipping a single bit of one source tile makes exactly that tile fail, so a pass means the arrays are identical, not merely similar."},
        {"ok": True, "title": "The benchmark is what the paper scored",
         "text": "All 3,008 benchmark and 259 real-cloud tiles, downloaded anonymously, equal the arrays the paper scored, bit for bit, with every tile index present once."},
        {"ok": True, "title": "The released models reproduce the paper",
         "text": "The flagship, downloaded from the Hub and re-run on all 3,008 benchmark tiles, scores 34.9462 dB against the paper's 34.9462 dB, with every tile "
                 "within 0.0005 dB of its stored score. The other 11 checkpoints with stored per-tile scores, re-run on four tiles each, match within 0.0001 dB."},
        {"ok": tiles_done, "title": "Value ranges are sane",
         "text": f"No tile exceeds the 10-bit range ({qa.get('cloudy_over_10bit', 0)} cloudy, {qa.get('clear_over_10bit', 0)} clear), no clear tile is empty ({qa.get('clear_all_zero', 0)}), "
                 f"cloud opacity stays in [0, 1] ({qa.get('alpha_out_of_0_1', 0)} outside) and radar and terrain are finite ({qa.get('radar_nonfinite', 0) + qa.get('terrain_nonfinite', 0)} non-finite crops). "
                 + (f"{pad:,} radar crops at scene edges are padded by edge replication, as in training." if pad else "No radar or terrain crop needed edge padding.")},
    ]
    return {"done": done, "clean": clean, "lead": lead, "checks": checks, "rows": rows}


def page(name, script_files, data):
    flag = read("flagship.html") if name == "main" else read("flagship.html").replace('href="#run"', 'href="#use"')
    uses = read("uses.html") if name == "main" else read("uses.html").replace('href="https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data#', 'href="#').replace(' target="_blank" rel="noopener">Choose', '>Choose').replace(' target="_blank" rel="noopener">Loading', '>Loading')
    html = read(f"{name}.html").replace("{{FLAGSHIP}}", flag).replace("{{USES}}", uses).replace("{{CITE}}", CITE).replace("{{STYLE}}", FONT_CSS + read("style.css"))
    ext = ' target="_blank" rel="noopener"'
    for ph, local in (("{{PAPER}}", "#abstract"), ("{{PAPER_EXT}}", PROJECT + "#abstract")):
        html = html.replace(f'href="{ph}"{ext}', f'href="{PAPER_URL}"{ext}' if PAPER_URL else f'href="{local}"' + (ext if local.startswith("http") else ""))
    html = html.replace("{{PAPER_NOTE}}", "PDF" if PAPER_URL else "to appear")
    html = html.replace("{{DOI_PILL}}", f'\n    <a class="pill" href="#cite">Cite · DOI {DOI}</a>' if DOI else "")
    html = html.replace("</head>", JSONLD_TAG + "\n</head>", 1)
    if GSC: html = html.replace("</head>", f'<meta name="google-site-verification" content="{GSC}">\n</head>', 1)
    js = "".join(f"const {k} = {json.dumps(v, ensure_ascii=False)};\n" for k, v in data.items()) + "".join(read(f) + "\n" for f in script_files)
    return html.replace("{{SCRIPT}}", js)


def write_site(d, html, assets, tiles=True):
    os.makedirs(os.path.join(d, "assets"), exist_ok=True)
    shutil.copytree(FONTS, os.path.join(d, "fonts"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("fonts.css"))   # self-hosted, SIL OFL
    open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(html)
    shutil.copy2(os.path.join(SRC, "favicon.svg"), d)
    for src in assets: shutil.copy2(src, os.path.join(d, "assets", os.path.basename(src)))
    if tiles:
        os.makedirs(os.path.join(d, "tiles"), exist_ok=True)
        for f in glob.glob(os.path.join(TILES, "*.jpg")): shutil.copy2(f, os.path.join(d, "tiles"))


FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")   # from make_fonts.py
FONT_CSS = open(os.path.join(FONTS, "fonts.css")).read()
DOI = sys.argv[sys.argv.index("--doi") + 1] if "--doi" in sys.argv else ""     # e.g. 10.57967/hf/1234, once generated
arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else ""
DOIS = {"dataset": DOI, "archive": arg("--archive-doi"), "models": arg("--models-doi")}   # each once generated
PAPER_URL = arg("--paper-url")   # arXiv or ACM DL link once public; until then the buttons point to the abstract
GSC = arg("--gsc")   # Google Search Console HTML-tag verification code, once the property is added
AUTHORS = ["Khamir Desai", "Daksh Rathod", "Harshil Tejot", "Avinash Chouhan", "Rosly B Lyngdoh", "Pankaj Kumar"]   # the dataset DOI's creators
DS_URL = "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR"
JSONLD = {"@context": "https://schema.org/", "@type": "Dataset", "name": "Akash-LISS4-CR",
          "alternateName": ["Akash-LISS4-CR LISS-IV cloud-removal dataset", "LISS-IV multimodal cloud-removal benchmark"],
          "description": ("The first public paired cloud-removal dataset and benchmark for the Resourcesat-2/2A LISS-IV sensor (three VNIR "
                          "bands, 5.8 m) over North-East India, 2012-2026. 2,790,692 co-registered 256 px tiles with Sentinel-1 VV/VH radar "
                          "and Copernicus GLO-30 terrain; a 3,008-tile benchmark with exact same-date ground truth made by transplanting real "
                          "LISS-IV cloud; a 259-tile real-cloud set; an acquisition-disjoint split; and a 4.9 TB archive of raw scenes, "
                          "tile shards and every training run. Accepted at ICVGIP 2026 (ACM)."),
          "url": DS_URL, "sameAs": ["https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data", "https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR"],
          "keywords": ["LISS-IV", "Resourcesat", "cloud removal", "remote sensing", "SAR-optical fusion", "Sentinel-1", "multimodal",
                       "benchmark", "earth observation", "India", "pretraining"],
          "license": "https://www.nrsc.gov.in/nrscnew/termsConditions.php", "isAccessibleForFree": True,
          "creator": [{"@type": "Person", "name": a} for a in AUTHORS],
          "citation": "Desai, K., Rathod, D., Tejot, H., Chouhan, A., Lyngdoh, R. B., Kumar, P. and Mehta, M. Akash-LISS4-CR: A Multimodal "
                      "Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution LISS-IV Imagery. ICVGIP 2026, ACM (to appear).",
          "spatialCoverage": {"@type": "Place", "name": "North-East India", "geo": {"@type": "GeoShape", "box": "21.7 90.9 29.0 95.9"}},
          "temporalCoverage": "2012/2026",
          "distribution": [{"@type": "DataDownload", "encodingFormat": "application/vnd.apache.parquet", "contentUrl": DS_URL + "/tree/main/data"}],
          "includedInDataCatalog": {"@type": "DataCatalog", "name": "Hugging Face", "url": "https://huggingface.co/datasets"}}
if DOI: JSONLD["identifier"] = f"https://doi.org/{DOI}"
JSONLD.update({"version": "1.0", "datePublished": "2026-10-19",
               "subjectOf": [{"@type": "CreativeWork", "name": "Datasheet", "url": DS_URL + "/blob/main/DATASHEET.md"},
                             {"@type": "CreativeWork", "name": "Croissant metadata", "url": DS_URL + "/blob/main/croissant.json", "encodingFormat": "application/ld+json"}]})
if DOI: JSONLD["sameAs"] = [f"https://doi.org/{DOI}"] + JSONLD["sameAs"]
JSONLD_TAG = '<script type="application/ld+json">' + json.dumps(JSONLD, ensure_ascii=False) + "</script>"
CITE = read("cite.html").replace("{{DOI_BIB}}", f"\n  doi          = {{{DOI}}}," if DOI else "").replace(
    "{{DOI_TEXT}}", f'<a href="https://doi.org/{DOI}" target="_blank" rel="noopener">https://doi.org/{DOI}</a>' if DOI else
    f'<a href="{DS_URL}" target="_blank" rel="noopener">{DS_URL}</a>')
V = verify_summary()
caps = json.load(open(os.path.join(MEDIA, "hero_captions.json")))
main_assets = [os.path.join(ASSETS, f) for f in ("fig_stats.png", "fig_bench.jpg", "fig_opacity.png", "fig_sota.jpg", "fig_model.jpg", "fig_gallery.jpg",
               "hero_river_before.jpg", "hero_river_after.jpg", "hero_before.jpg", "hero_after.jpg", "hero_channel_before.jpg", "hero_channel_after.jpg")] + \
              [os.path.join(MEDIA, f) for f in ("hero.mp4", "hero.webm", "hero_poster.jpg", "hero_poster.webp")]
data_assets = [os.path.join(MEDIA, f) for f in ("mosaic.mp4", "mosaic.webm", "mosaic_poster.jpg", "mosaic_poster.webp")] + [os.path.join(ASSETS, "fig_model.jpg")]
for target in [OUT] + ([DOCS] if DOCS else []):
    main = page("main", ["common.js", "main.js"], {"HERO_CAPS": caps, "TILES": TILE_ROWS, "DOIS": DOIS})
    data = page("data", ["common.js", "data.js"], {"TILES": TILE_ROWS, "CAT": CAT, "VERIFY": V, "DOIS": DOIS})
    mdir, ddir = (os.path.join(target, "main"), os.path.join(target, "data")) if target == OUT else (target, os.path.join(target, "data"))
    write_site(mdir, main, main_assets); write_site(ddir, data, data_assets)
    llms = read("llms.txt").replace("{{DOI_LLMS}}", f" DOI: https://doi.org/{DOI}." if DOI else "")
    hosts = (("https://khamirdesai-akash-liss4-cr.static.hf.space/", "https://khamirdesai-akash-liss4-cr-data.static.hf.space/") if target == OUT
             else ("https://khamirdesai.github.io/Akash-LISS4-CR/", "https://khamirdesai.github.io/Akash-LISS4-CR/data/"))
    for d, host in zip((mdir, ddir), hosts):
        open(os.path.join(d, "llms.txt"), "w").write(llms)
        open(os.path.join(d, "robots.txt"), "w").write(f"User-agent: *\nAllow: /\nSitemap: {host}sitemap.xml\n")
        open(os.path.join(d, "sitemap.xml"), "w").write(
            '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url><loc>{host}</loc><lastmod>{datetime.date.today().isoformat()}</lastmod></url>\n"
            f"  <url><loc>{host}llms.txt</loc></url>\n</urlset>\n")
json.dump(V, open(os.path.join(OUT, "verify_summary.json"), "w"), indent=1)
if DOCS: shutil.copy2(os.path.join(MEDIA, "hero.gif"), os.path.join(DOCS, "assets", "hero.gif"))   # README animation
print(json.dumps({"verify_done": V["done"], "clean": V["clean"], "rows": V["rows"]}))
