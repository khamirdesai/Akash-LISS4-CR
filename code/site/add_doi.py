"""Insert the dataset DOI into the dataset BibTeX entry of one or more cards.

    python3 -I add_doi.py 10.57967/hf/NNNN <README.md> [<README.md> ...]"""
import sys
doi, cards = sys.argv[1], sys.argv[2:]
for p in cards:
    s = open(p).read()
    a = "  publisher    = {Hugging Face},\n  howpublished"
    if f"doi          = {{{doi}}}" in s: continue
    assert s.count(a) == 1, p
    s = s.replace(a, "  publisher    = {Hugging Face},\n  doi          = {" + doi + "},\n  howpublished")
    s = s.replace("**please cite both the dataset and the paper**.", f"**please cite both the dataset (DOI [{doi}](https://doi.org/{doi})) and the paper**.", 1)
    open(p, "w").write(s); print("doi added:", p)
