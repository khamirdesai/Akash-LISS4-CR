"""Self-host the three web fonts (OFL): fetch Google Fonts' CSS and the woff2 files it names, keep the Latin and Greek
subsets, and write fonts/fonts.css with same-origin URLs. Run once; build.py copies fonts/ next to each page."""
import os, re, sys, requests
FAMILIES = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400"
            "&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap")
KEEP = ("latin", "latin-ext", "greek")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"   # asks for woff2
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
get = lambda u: requests.get(u, headers={"User-Agent": UA}, timeout=60, verify=os.environ.get("REQUESTS_CA_BUNDLE", True))
css = get(FAMILIES).text
blocks, names = [], {}   # one file per source URL: a variable font serves several weights
for subset, face in re.findall(r"/\* ([\w-]+) \*/\s*(@font-face \{.*?\})", css, re.S):
    if subset not in KEEP: continue
    fam = re.search(r"font-family: '([^']+)'", face).group(1).replace(" ", "")
    style = re.search(r"font-style: (\w+)", face).group(1); wght = re.search(r"font-weight: ([\d ]+)", face).group(1).replace(" ", "-")
    url = re.search(r"url\((\S+?)\)", face).group(1)
    if url not in names:
        names[url] = f"{fam}-{style}-{wght}-{subset}.woff2"
        open(os.path.join(out, names[url]), "wb").write(get(url).content)
    name = names[url]
    blocks.append(f"/* {subset} */\n" + face.replace(url, "fonts/" + name))   # the CSS is inlined in the page
open(os.path.join(out, "fonts.css"), "w").write("\n".join(blocks) + "\n")
print(len(names), "files,", sum(os.path.getsize(os.path.join(out, n)) for n in names.values()) // 1024, "KiB")
