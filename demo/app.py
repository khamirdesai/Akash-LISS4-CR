"""Akash-LISS4-CR platform: launch the live demo on this laptop (fully offline).

  python demo/app.py              # serves demo/site on http://127.0.0.1:8000 and opens the browser
  python demo/app.py --port 8080 --no-browser

No internet is needed: the basemap, Leaflet, every image and every number are local files.
Opening demo/site/index.html directly in a browser also works.
"""
import argparse, functools, http.server, os, threading, webbrowser

SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Quiet, directory=SITE))
url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
print(f"Akash-LISS4-CR platform running at {url}  (Ctrl+C to stop)", flush=True)
if not a.no_browser:
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
