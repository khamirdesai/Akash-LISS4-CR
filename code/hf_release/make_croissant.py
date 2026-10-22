"""Write croissant.json for the dataset: the Hub's generated Croissant plus citation, version and the Croissant RAI fields.

    python3 -I make_croissant.py <hub croissant.json> <out croissant.json>"""
import json, sys

DOI = "10.57967/hf/11073"
URL = "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR"
AUTHORS = ["Khamir Desai", "Daksh Rathod", "Harshil Tejot", "Avinash Chouhan", "Rosly B Lyngdoh", "Pankaj Kumar"]   # the DOI's creators
CITE = ("@misc{akashliss4cr_dataset, title = {Akash-{LISS4}-{CR}: A Multimodal {LISS-IV} Cloud-Removal Dataset and Benchmark}, "
        "author = {Desai, Khamir and Rathod, Daksh and Tejot, Harshil and Chouhan, Avinash and Lyngdoh, Rosly B and Kumar, Pankaj}, "
        f"year = {{2026}}, version = {{1.0}}, publisher = {{Hugging Face}}, doi = {{{DOI}}}, howpublished = {{\\url{{{URL}}}}}}}")

d = json.load(open(sys.argv[1]))
d["@context"]["rai"] = "http://mlcommons.org/croissant/RAI/"
d["conformsTo"] = [d["conformsTo"], "http://mlcommons.org/croissant/RAI/1.0"] if isinstance(d["conformsTo"], str) else d["conformsTo"]
d.update({
    "name": "Akash-LISS4-CR",
    "description": ("Paired cloudy/clear Resourcesat-2/2A LISS-IV imagery (green, red, NIR; 5.8 m) over North-East India, 2012-2026, "
                    "each tile co-registered with Sentinel-1 VV/VH radar and Copernicus GLO-30 terrain. A 3,008-tile benchmark with exact, "
                    "same-date ground truth made by transplanting real LISS-IV cloud onto clear tiles; 259 real-cloud tiles; 244,473 curated "
                    "and 2,546,219 pool training tiles that share no acquisition with the test pairs. Companion paper accepted at ICVGIP 2026 (ACM)."),
    "identifier": f"https://doi.org/{DOI}",
    "sameAs": [f"https://doi.org/{DOI}", "https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data"],
    "url": URL,
    "version": "1.0.0",
    "datePublished": "2026-10-19",
    "citeAs": CITE,
    "creator": [{"@type": "Person", "name": a} for a in AUTHORS],
    "publisher": {"@type": "Organization", "name": "Hugging Face", "url": "https://huggingface.co"},
    "license": "https://www.nrsc.gov.in/nrscnew/termsConditions.php",
    "isAccessibleForFree": True,
    "isLiveDataset": False,
    "keywords": ["cloud removal", "LISS-IV", "Resourcesat", "remote sensing", "Sentinel-1", "SAR-optical fusion", "DEM",
                 "multimodal", "benchmark", "earth observation", "India"],
    "spatialCoverage": "North-East India, 21.7-29.0 N, 90.9-95.9 E",
    "temporalCoverage": "2012/2026",
    "rai:dataCollection": ("Resourcesat-2/2A LISS-IV scenes distributed by NRSC (ISRO) through Bhoonidhi: 581 acquisitions at 66 locations "
                           "(path/row/sub-scene). Cloudy acquisitions were paired with clear acquisitions of the same footprint. "
                           "Sentinel-1 VV/VH backscatter and the Copernicus GLO-30 DEM were co-registered to every footprint at 20 m."),
    "rai:dataCollectionType": ["Secondary data from public satellite archives", "Automated processing"],
    "rai:dataCollectionTimeframe": ["2012", "2026"],
    "rai:dataCollectionRawData": ("The raw LISS-IV scenes, every tile shard and the radar and terrain stores are published unchanged in "
                                  "https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive; archive/manifest.parquet in this "
                                  "repository lists its 80,275 files with sizes and SHA-256."),
    "rai:dataCollectionMissingData": ("9.0% of benchmark tiles have no Sentinel-1 footprint; their radar channels are zeros. "
                                      "Pairs acquired before Sentinel-1 (October 2014) use later Sentinel-1 acquisitions."),
    "rai:dataPreprocessingProtocol": ("Scenes are tiled at 256 x 256 px on a 5 m grid; optical bands are 10-bit DN scaled by 1/1023; radar is "
                                      "gamma-0 in dB, clipped to [-25, 0] and scaled to [0, 1]; elevation is rescaled and hillshade is computed "
                                      "from each scene's own sun geometry; curated tiles carry per-band harmonisation gain and bias. Each "
                                      "distinct tile is listed once."),
    "rai:dataManipulationProtocol": ("Benchmark inputs are made by cloud transplantation: a real LISS-IV cloud layer (opacity alpha, radiance L) "
                                     "is composited onto a clear tile of the same ground, cloudy = (1 - alpha) * clear + L, so the clear tile is "
                                     "an exact, same-date target."),
    "rai:dataAnnotationProtocol": ("No human annotation. Targets are the clear acquisitions themselves; cloud opacity is the transplanted layer's "
                                   "alpha; regime (thin, ordinary, opaque) follows from alpha; cloud_class is a pairing estimate from the "
                                   "cloudy scene's quicklook."),
    "rai:machineAnnotationTools": ["The paper's reference cloud detector, for the real-cloud scoring mask"],
    "rai:dataUseCases": ("Validated: benchmarking cloud removal on LISS-IV with optical, radar and terrain inputs under the paper's protocol "
                         "(acquisition-disjoint split, mean-colour floor, intervals over test pairs). Also intended: training (curated), "
                         "pretraining (pool) and other LISS-IV research. Not validated: operational mapping outside North-East India."),
    "rai:dataBiases": ("Geographic: one region, North-East India, with its land cover, terrain and monsoon climate. Sensor: three VNIR bands, "
                       "no blue or SWIR. Temporal: acquisitions are uneven across years and seasons."),
    "rai:dataLimitations": ("Transplanted cloud cannot reveal defects that appear only under real cloud (use the realcloud config). Radar and "
                            "terrain are at 20 m. Cloud classes are quicklook estimates, not a calibrated cloud product. Non-commercial use "
                            "only (NRSC terms)."),
    "rai:dataSocialImpact": ("Cloud-free LISS-IV supports monitoring of floods, agriculture and forests in a persistently cloudy region. "
                             "Reconstructed pixels are estimates, not observations; the released model marks them in a trust map, and they "
                             "should not be used as observed data for decisions."),
    "rai:personalSensitiveInformation": "None. The imagery is 5.8 m satellite data; no person is identifiable and no personal data is included.",
    "rai:dataReleaseMaintenancePlan": ("Maintained by the authors. Version 1.0 is DOI 10.57967/hf/11073 (repository revision 8563a37). "
                                       "Corrections are released as new versions with a changelog in the dataset card; earlier revisions stay "
                                       "available by commit. Issues: the dataset's Hugging Face discussions or GitHub issues at "
                                       "https://github.com/khamirdesai/Akash-LISS4-CR."),
})
json.dump(d, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[2])
