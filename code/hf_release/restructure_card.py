"""Reorder the dataset card into the Hugging Face dataset-card template and add the missing sections.

    python3 -I restructure_card.py <card v1> <out card>"""
import re, sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
yaml_end = s.index("\n---\n", 4) + 5
head, body = s[:yaml_end], s[yaml_end:]
old = "- config_name: pool_index\n  data_files:\n  - split: train\n    path: index/pool.parquet\n"
assert head.count(old) == 1
head = head.replace(old, old + "- config_name: archive_manifest\n  data_files:\n  - split: train\n    path: archive/manifest.parquet\n")

parts = re.split(r"(?m)^## ", body)
intro, sec = parts[0], {}
for p in parts[1:]:
    title, _, rest = p.partition("\n")
    sec[title.strip()] = rest.strip("\n")
need = ["At a glance", "Who it is for", "Configurations", "Quick start", "Fields", "How it was built", "Protocol",
        "Leaderboard (benchmark, 3,008 tiles)", "Verification", "Files", "Limitations", "License and attribution", "Citation"]
assert sorted(sec) == sorted(need), sorted(sec)

a = "[Code (GitHub)](https://github.com/khamirdesai/Akash-LISS4-CR/tree/main) ·"
assert intro.count(a) == 1
intro = intro.replace(a, a + "\n[Datasheet](DATASHEET.md) ·\n[Croissant](croissant.json) ·")

direct, _, board = sec["Who it is for"].partition("**Add your method to the leaderboard:**")
assert board
cite = sec["Citation"].replace("  publisher    = {Hugging Face},\n  doi",
                               "  version      = {1.0},\n  publisher    = {Hugging Face},\n  doi")
assert "version      = {1.0}" in cite
cite += """

APA:

> Desai, K., Rathod, D., Tejot, H., Chouhan, A., Lyngdoh, R. B., & Kumar, P. (2026). *Akash-LISS4-CR: A multimodal
> LISS-IV cloud-removal dataset and benchmark* (Version 1.0) [Data set]. Hugging Face. https://doi.org/10.57967/hf/11073
>
> Desai, K., Rathod, D., Tejot, H., Chouhan, A., Lyngdoh, R. B., Kumar, P., & Mehta, M. (2026). Akash-LISS4-CR: A
> multimodal benchmark and reconstruction cascade for cloud removal in high-resolution LISS-IV imagery. In *Proceedings
> of the 17th Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)*. ACM. To appear."""

files_block = sec["Files"].replace(
    "assets/  (the paper's figures)      LICENSE.md",
    "archive/manifest.parquet           (every archive file: path, bytes, sha256, git_blob)\n"
    "assets/  (the paper's figures)      LICENSE.md   DATASHEET.md   croissant.json")
assert "manifest.parquet" in files_block

T = {k: v for k, v in sec.items()}
new = intro.rstrip() + "\n\n" + f"""## Dataset Details

### Dataset Description

Akash-LISS4-CR is the first public paired corpus for the LISS-IV sensor. It pairs real cloudy acquisitions with clear
acquisitions of the same ground, adds Sentinel-1 radar and GLO-30 terrain to every tile, and scores methods on a fixed
benchmark with exact, same-date targets.

- **Curated by:** Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar
- **Version:** 1.0, released 19 October 2026 · DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073) · revision `8563a37`
- **Modality:** multispectral satellite imagery (green, red, NIR), SAR backscatter and elevation; no text
- **License:** imagery non-commercial under the NRSC terms; Copernicus attribution for radar and terrain; code MIT ([License and attribution](#license-and-attribution))
- **Paper:** *Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for Cloud Removal in High-Resolution
  LISS-IV Imagery*, ICVGIP 2026 (ACM), accepted, to appear

{T["At a glance"]}

### Dataset Sources

- **Repository:** this dataset, plus the [full project archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) (4.90 TB) and the [models](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)
- **Code:** <https://github.com/khamirdesai/Akash-LISS4-CR>
- **Project page:** <https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR>
- **Data portal:** <https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data>

## Uses

### Direct Use

{direct.strip()}

**Add your method to the leaderboard:**{board.rstrip()}

### Out-of-Scope Use

- **Commercial use.** The NRSC terms allow non-commercial use only.
- **Training on test tiles.** Training on `benchmark`, `realcloud` or the `test_pair` split of `curated` invalidates a
  benchmark score.
- **Reconstructions as observations.** Filled pixels are estimates. They should not stand in for observed data in
  decisions; the released model marks them in a trust map.
- **Unvalidated regions.** Results are measured over North-East India only.

## Dataset Structure

### Configurations

{T["Configurations"]}

The `archive_manifest` config lists all 80,275 files of the
[archive](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) with their sizes and SHA-256, so this
dataset's DOI also fixes the archive's exact content.

### Fields

{T["Fields"]}

### Files

{files_block}

## Quick start

{T["Quick start"]}

## Benchmark

### Protocol

{T["Protocol"]}

### Leaderboard (3,008 tiles)

{T["Leaderboard (benchmark, 3,008 tiles)"]}

## Dataset Creation

### Curation Rationale

Cloud removal needs a cloudy input and a clear target of the same ground. Over North-East India the nearest clear pass is a
median of 234 days from a cloudy one, and the two dates misregister by about 600 px, so real temporal pairs cannot give
exact targets. Transplanting real cloud onto clear tiles does, and the `realcloud` config keeps genuine cloud in the test.

### Source Data

#### Data Collection and Processing

{T["How it was built"]}

#### Who are the source data producers?

- **LISS-IV:** National Remote Sensing Centre (NRSC), ISRO: Resourcesat-2 and Resourcesat-2A, distributed through Bhoonidhi.
- **Radar and terrain:** the European Space Agency and the Copernicus programme (Sentinel-1; Copernicus DEM GLO-30).

### Annotations

There are no human annotations. Targets are the clear acquisitions themselves; `cloud_opacity` is the transplanted layer's α;
`regime` follows from α; `cloud_class` is a pairing estimate from the cloudy scene's quicklook; the `realcloud` scoring
mask also uses the paper's reference cloud detector.

#### Personal and Sensitive Information

None. The imagery is 5.8 m satellite data; no person is identifiable and no personal data is included.

## Verification

{T["Verification"]}

## Bias, Risks, and Limitations

{T["Limitations"]}
- One region's land cover, terrain and monsoon climate, and three VNIR bands (no blue, no SWIR).

### Recommendations

Read every score against the mean-colour floor, report intervals over the 46 test pairs, check real-cloud behaviour on
`realcloud`, and validate before using a model outside North-East India.

## Versions and maintenance

| Version | Date | DOI | Revision | Changes |
|---|---|---|---|---|
| 1.0 | 19 Oct 2026 | [10.57967/hf/11073](https://doi.org/10.57967/hf/11073) | `8563a37` | First release: `benchmark`, `realcloud`, `curated`, `pool`, indexes, scorer and tools |

Commits after `8563a37` change the documentation and add the datasheet, the Croissant file and the archive manifest; the
data files are unchanged. The authors maintain the dataset. Corrections are released as new versions with a row in this
table; every earlier revision stays available by its commit, and the repository cannot be deleted while it carries a DOI.

## License and attribution

{T["License and attribution"]}

## Citation

{cite}

## More Information

- [`DATASHEET.md`](DATASHEET.md): answers to the *Datasheets for Datasets* questions (Gebru et al., 2021).
- [`croissant.json`](croissant.json): Croissant metadata with the Responsible AI fields. The Hub also serves its own
  generated Croissant at `https://huggingface.co/api/datasets/khamirdesai/Akash-LISS4-CR/croissant`.

## Dataset Card Authors

Khamir Desai, Daksh Rathod, Harshil Tejot, Avinash Chouhan, Rosly B Lyngdoh, Pankaj Kumar.

## Dataset Card Contact

Open a [discussion](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/discussions) or a
[GitHub issue](https://github.com/khamirdesai/Akash-LISS4-CR/issues). Author emails are on the first page of the paper.
"""
open(out, "w").write(head + "\n" + new.lstrip("\n"))
print("ok", len(new.splitlines()))
