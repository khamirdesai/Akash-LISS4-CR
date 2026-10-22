# Datasheet for Akash-LISS4-CR

Version 1.0 · DOI [10.57967/hf/11073](https://doi.org/10.57967/hf/11073) · repository revision `8563a37` · 19 October 2026

This datasheet follows the questions of Gebru et al., *Datasheets for Datasets* (Communications of the ACM, 2021). The
[dataset card](README.md) has the field-level detail; [`croissant.json`](croissant.json) carries the same answers as
machine-readable Croissant RAI metadata.

## 1. Motivation

**For what purpose was the dataset created?** To train and measure cloud removal for the Resourcesat-2/2A LISS-IV
sensor (green, red, NIR; 5.8 m), which had no public paired corpus. Over North-East India a cloudy scene's nearest clear
acquisition is a median of 234 days away, and only 11% of cloudy scenes have one within 90 days.

**Who created it?** Khamir Desai (Sarvajanik College of Engineering and Technology, Surat), Daksh Rathod, Harshil Tejot
and Pankaj Kumar (Dhirubhai Ambani University, Gandhinagar), and Avinash Chouhan and Rosly B Lyngdoh (North Eastern Space
Applications Centre, Umiam). The companion paper adds Mayuri Mehta (SCET).

**Who funded it?** Not stated in this release.

## 2. Composition

**What do the instances represent?** Each instance is a 256 × 256 px tile of the same ground: a cloudy LISS-IV image,
its clear target, the cloud opacity, Sentinel-1 VV/VH radar and GLO-30 elevation and hillshade, with the pair, both
acquisition dates and the tile's position in the archive.

**How many instances are there?**

| Config | Tiles | Purpose |
|---|---|---|
| `benchmark` | 3,008 | Test set with exact, same-date targets, from 46 test pairs; 576 tiles at 9 locations absent from training |
| `realcloud` | 259 | Tiles under real cloud with a harmonised clear partner, for reference-free scoring |
| `curated` | 244,473 | The paper's training (166,319), validation (62,799) and test-pair (15,355) tiles |
| `pool` | 2,546,219 | Every distinct extended-pool tile (413 pairs, 52 locations) that shares no acquisition with the test pairs |

The source is 581 acquisitions at 66 locations, 21.7–29.0 °N, 90.9–95.9 °E, 2012–2026.

**Is it a sample of a larger set?** The tiers are drawn from the project archive (80,275 files, 4.90 TB), published in
full at [`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive) and
listed with SHA-256 in [`archive/manifest.parquet`](archive/manifest.parquet).

**Is there a label or target?** The target is the clear tile itself. There are no human labels.

**Is information missing?** 9.0% of benchmark tiles have no Sentinel-1 footprint; their radar channels are zeros.

**Are there recommended splits?** Yes. Train and test share no acquisition. A split by pair leaks: in a pair-level split,
80.4% of validation tiles have a ground truth that is also a training target. Never train on `test_pair` tiles.

**Are there errors, noise or redundancies?** Each distinct tile is listed once; the archive stores some pairs under two
names and some tiles twice. Cloud classes are quicklook estimates, not a calibrated cloud product.

**Is it self-contained?** Yes. Every file is on the Hub, and the radar and terrain are included.

**Does it contain confidential or personal data, or data about people?** No. The imagery is 5.8 m satellite data; no
person is identifiable.

## 3. Collection process

**How was the data acquired?** LISS-IV scenes are distributed by NRSC (ISRO) through Bhoonidhi. Sentinel-1 data and the
Copernicus DEM GLO-30 come from the Copernicus programme.

**What mechanisms were used?** Cloudy and clear acquisitions of the same footprint (path, row, sub-scene) were paired.
Radar and terrain were co-registered to every footprint at 20 m.

**Over what timeframe?** Acquisitions span 2012–2026, all twelve months. Pairs acquired before Sentinel-1 (October 2014)
use later Sentinel-1 acquisitions.

**Were ethical reviews conducted?** Not applicable: the data contain no people or personal information.

## 4. Preprocessing, cleaning and labelling

**What was done?**
1. Scenes were tiled at 256 × 256 px on a 5 m grid; optical bands are 10-bit DN scaled by 1/1023.
2. A real LISS-IV cloud layer (opacity α, radiance L) was composited onto a clear tile of the same ground,
   `cloudy = (1 − α)·clear + L`, so the clear tile is an exact, same-date target.
3. Radar is γ⁰ in dB, clipped to [−25, 0] and scaled to [0, 1]. Elevation is rescaled; hillshade uses each scene's own
   sun geometry. Curated tiles carry per-band harmonisation gain and bias.
4. Tiles were de-duplicated so each distinct tile appears once.

**Is the raw data saved?** Yes, in the archive, unchanged.

**Is the software available?** Yes: `tools/build_testset.py`, `tools/build_realcloud.py`, `tools/loader.py` and
`tools/score.py` in this repository, and the full code at <https://github.com/khamirdesai/Akash-LISS4-CR>.

## 5. Uses

**What has it been used for?** The ICVGIP 2026 paper's benchmark: seven methods scored on all 3,008 tiles; the released
cascade reaches 34.95 dB against a 33.07 dB mean-colour floor.

**What else could it be used for?** Training and pretraining on LISS-IV, optical–radar–terrain fusion, SAR-to-optical
translation, cloud detection and opacity estimation, and cross-sensor transfer.

**What should users know?** Read every score against the mean-colour floor, report intervals over test pairs, and check
real-cloud behaviour on `realcloud`. Results come from one region and may not transfer to other climates or land covers.

**What should it not be used for?** Commercial purposes (NRSC terms). Reconstructed pixels are estimates, not
observations, and should not be used as observed data for decisions.

## 6. Distribution

**How is it distributed?** On the Hugging Face Hub as Parquet with arrays stored as `.npy` bytes, loadable with
`datasets.load_dataset`, with DOI 10.57967/hf/11073.

**Under what licence?** LISS-IV imagery: Source: NRSC, ISRO/DOS; non-commercial use with attribution under the
[NRSC terms](https://www.nrsc.gov.in/nrscnew/termsConditions.php). Radar and terrain contain modified Copernicus Sentinel
data and the Copernicus DEM GLO-30. Code: MIT.

**Are there export controls or other restrictions?** None beyond the licences above.

## 7. Maintenance

**Who maintains it?** The authors.

**How can they be contacted?** Through the dataset's
[discussions](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR/discussions) or
[GitHub issues](https://github.com/khamirdesai/Akash-LISS4-CR/issues). Author emails are on the first page of the paper.

**Will it be updated?** Corrections are released as new versions with an entry in the card's changelog. Every earlier
revision stays available by its commit, and the DOI does not change for version 1.0.

**Will older versions remain available?** Yes. The repository cannot be deleted while it carries a DOI.

**Can others contribute?** Yes: new methods join the leaderboard through a discussion with per-tile scores from
`tools/score.py`.
