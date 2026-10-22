"""Write the verification table into the dataset card from build.py's verify_summary.json.

    python3 -I fill_card.py <card template README.md> <verify_summary.json> <out README.md>"""
import json, sys
tpl, ver, out = sys.argv[1:4]
V = json.load(open(ver))
rows = ["| Check | Result |", "|---|---|"] + [f"| **{c['title']}** | {'✓ ' if c['ok'] else 'Running: '}{c['text']} |" for c in V["checks"]]
lead = V["lead"] + ("" if V["done"] else " This table is updated when the run finishes; the "
                    "[data portal](https://huggingface.co/spaces/khamirdesai/Akash-LISS4-CR-Data#verify) shows the same checks.")
s = open(tpl).read(); assert "{{VERIFY_TABLE}}" in s
open(out, "w").write(s.replace("{{VERIFY_TABLE}}", lead + "\n\n" + "\n".join(rows)))
