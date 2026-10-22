# Earther/research10-archive: what the 8.47 TB holds (checked 17 Oct 2026)

Source: the full HF listing of 10 Sep 2026 (80,438 files, 8,466,437,259,813 B, every path, size and content hash),
plus the 6,496 pool and 244 curated tile-position files (`*_yx.npy`, downloaded, sizes match the listing) and the
local per-shard pair lists (`*_meta.json`). A tile is identified by (location, both acquisition dates, y, x).

## Unique content
Identical files counted once give 4,902,113,267,498 B; HF reports `usedStorage` 4,901,982,755,569 B (0.003% apart).

| Category | Files | Unique |
|---|---|---|
| LISS-IV tiles (pool, curated) | 3.183 TB | 2.710 TB |
| Raw NRSC scenes (`01_liss4_raw`; 1.03 TB .tif, 0.30 TB .zip) | 2.947 TB | 1.328 TB |
| Radar + terrain stores (20 m, per scene) | 0.106 TB | 0.070 TB |
| Real-cloud test scenes | 0.057 TB | 0.049 TB |
| Checkpoints, runs, experiments | 0.216 TB | 0.195 TB |
| Model outputs on test scenes | 0.190 TB | 0.186 TB |
| Third-party copies (SEN12MS-CR, MedMNIST, DEM sources) | 0.101 TB | 0.100 TB |
| Duplicates and junk (held-back batches, caches, environments, broken DEM, smoke set) | 1.661 TB | 0.264 TB |
| Code, docs, small files | 0.006 TB | 0.000 TB |
| Exact duplicate copies across all folders | 3.564 TB | – |

## Tiles
- Pool: 3,164,518 tiles listed, **2,843,609 distinct** (314,664 sit in byte-identical shards; 320,909 repeats in all).
  Of the distinct tiles, 297,390 share an acquisition with the 47 benchmark test-pair entries, leaving
  **2,546,219** for release (2.34 TB of cloudy + clear + opacity, plus 83 GB of radar and terrain at 20 m).
  By quality tier before the leak cut (shard level): platinum, gold, silver as in the archive folders.
- `held_back_batches`: 1,301,370 tiles; 2,694 of 2,699 cloudy files are byte-identical to pool files.
- Curated (`patches_v3`): 249,734 listed, **244,473 distinct**: train 166,319, val 62,799 (18 tiles also in train counted there), test-pair 15,355;
  287 pair names but **270 distinct pairs** (15 pairs stored under 2 or 3 names); 53 locations; 97 clear targets.
  Every curated tile is also in the pool. Classes (distinct): platinum 107,193, gold 73,819, silver 63,461.
- Benchmark: 3,008 inputs from 47 pair entries but **46 distinct pairs**: `sorted_b1` and `sorted_b2` both hold
  P110_R53_DB 20DEC2025 vs 01MAY2026 (byte-identical shards), so its 64 targets appear twice, each time under a
  different transplanted cloud. Bootstrap intervals with 46 pairs move by at most 0.02 dB; means are unchanged.
- Leak share of the pair-level split on distinct validation tiles: 62,817 of 78,172 = 80.4% (paper: 80.5%).

## Release sizes (raw arrays; Parquet compression may reduce them)
| Tier | Tiles | Size |
|---|---|---|
| benchmark | 3,008 + 259 real-cloud | ~4.7 GB (+7.8 GB for the 14 aligned scene pairs) |
| mini | ~20k | ~19 GB |
| curated | 244,473 distinct + clear-only tiles + cloud bank | ~0.28 TB |
| pool | 2,546,219 | ~2.42 TB |
