# Distinct counts (17 Oct 2026)

The archive stores some pairs under two or three names and some tiles twice. Every count in the camera-ready
counts each tile once, identified by (location, both acquisition dates, y, x).

- `pool_yx_list.txt`, `curated_yx_list.txt`: the archive paths of every shard's position file, in the order the
  audit reads them. `yx_get.sh <index> <path>` downloads one (26 MB and 2 MB in all); the shards' pair lists are the
  `*_meta.json` files next to them.
- `pixcheck.py`: range-reads sampled repeated tiles from both places the archive stores them and compares the bytes;
  `pixcheck_v3.json`, `pixcheck_pool.json` are its results (curated repeats byte-identical in all three arrays; pool
  repeats in different files share cloudy pixels and opacity, the clear partner's processing differs; controls differ).
- `ci_distinct.py`: every bootstrap interval the paper prints, with the paper's own procedure, grouped by pair name
  (reproduces the old intervals exactly) and by distinct pair (the camera-ready values); results in `ci_distinct.json`.
- `stats_distinct.json`: `make_stats.py` output with distinct counting; `pool_dedup.json`: pool totals.
- `../make_fig_opacity_distinct.py`: Figure 6 with bands over distinct pairs.
