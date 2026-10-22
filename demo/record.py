"""Record the platform demo, frame by frame, straight into H.264.

The page runs its scripted walk-through (site/rec.js) on a virtual clock. For each output frame this
script advances that clock by 1/30 s, captures the 1920x1080 viewport and pipes it to ffmpeg, so the
video is exactly 30 fps with no dropped frames, whatever the machine. Every request that is not to the
local server is blocked and logged: the demo needs no network.

  python demo/record.py                 # -> demo/out/akash_demo.mp4 (+ _30s.mp4, .srt, _thumbnail.png)
  python demo/record.py --max-seconds 20   # quick test

Chromium: the preinstalled one is used (PLAYWRIGHT_BROWSERS_PATH); nothing is downloaded.
"""
import argparse, base64, functools, http.server, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(HERE, "site")
OUT = os.path.join(HERE, "out")
ap = argparse.ArgumentParser()
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--max-seconds", type=float, default=600)
ap.add_argument("--name", default="akash_demo")
ap.add_argument("--crf", type=int, default=17)
ap.add_argument("--skip-video", action="store_true", help="only redo the cut, SRT and thumbnail")
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

from playwright.sync_api import sync_playwright  # noqa: E402


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=SITE))
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
blocked = []


def open_page(p, query):
    b = p.chromium.launch(args=["--force-color-profile=srgb", "--hide-scrollbars"])
    ctx = b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    ctx.route("**/*", lambda r: r.continue_() if r.request.url.startswith("http://127.0.0.1") or r.request.url.startswith("data:")
              else (blocked.append(r.request.url), r.abort()))
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.goto(BASE + query)
    pg.wait_for_function("window.REC && window.App")
    pg.evaluate("App.ready")
    return b, pg, ctx.new_cdp_session(pg), errs


def srt_time(ms):
    ms = int(round(ms)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


mp4 = os.path.join(OUT, f"{a.name}.mp4")
meta_p = os.path.join(OUT, f"{a.name}_timeline.json")
with sync_playwright() as p:
    if not a.skip_video:
        b, pg, cdp, errs = open_page(p, "?rec=1")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps), "-c:v", "mjpeg",
                               "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
                               "-r", str(a.fps), "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
        pg.evaluate("REC.start()")
        dt = 1000.0 / a.fps
        n, t0 = 0, time.time()
        while True:
            st = pg.evaluate(f"REC.tick({dt})")
            shot = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 93, "optimizeForSpeed": True})
            ff.stdin.write(base64.b64decode(shot["data"]))
            n += 1
            if n % 300 == 0:
                print(f"  {n / a.fps:6.1f} s of video  ({time.time() - t0:5.0f} s wall)", flush=True)
            if st["done"] or n >= a.max_seconds * a.fps:
                break
        ff.stdin.close(); ff.wait()
        if st.get("err"):
            print("SCRIPT ERROR:", st["err"]); sys.exit(1)
        marks, srt = pg.evaluate("REC.marks"), pg.evaluate("REC.srt()")
        json.dump({"fps": a.fps, "frames": n, "seconds": n / a.fps, "marks_ms": marks, "captions": srt, "page_errors": errs,
                   "blocked_requests": blocked}, open(meta_p, "w"), indent=1)
        with open(os.path.join(OUT, f"{a.name}.srt"), "w") as f:
            for k, c in enumerate(srt, 1):
                f.write(f"{k}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n\n")
        print(f"video: {n} frames = {n / a.fps:.1f} s in {time.time() - t0:.0f} s wall; page errors {len(errs)}; blocked {len(blocked)}")
        b.close()

    # thumbnail
    b, pg, cdp, errs = open_page(p, "?rec=1")
    pg.evaluate("REC.thumb()")
    for _ in range(600):
        if pg.evaluate("REC.tick(50)")["done"]:
            break
    pg.screenshot(path=os.path.join(OUT, f"{a.name}_thumbnail.png"))
    b.close()

# 30-second cut: title, scene A reveal, trust map, end card -- spans taken from the recorded timeline
meta = json.load(open(meta_p))
mk = {k: v / 1000.0 for k, v in meta["marks_ms"].items()}
if not all(k in mk for k in ("title", "reveal", "trust", "end")):
    print("timeline incomplete (test run?): no 30 s cut"); srv.shutdown(); sys.exit(0)
spans = [(mk["title"], mk["title"] + 4.0), (mk["reveal"] + 0.4, mk["reveal"] + 12.4),
         (mk["trust"] + 0.6, mk["trust"] + 7.6), (mk["end"] + 0.2, mk["end"] + 7.2)]
cmd = ["ffmpeg", "-y", "-loglevel", "error"]
for s_, e_ in spans:                       # seek each span as its own input: low memory, frame-exact
    cmd += ["-ss", f"{s_:.3f}", "-t", f"{e_ - s_:.3f}", "-i", mp4]
cmd += ["-filter_complex", "".join(f"[{i}:v]" for i in range(len(spans))) + f"concat=n={len(spans)}:v=1:a=0[out]",
        "-map", "[out]", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-r", "30",
        "-movflags", "+faststart", os.path.join(OUT, f"{a.name}_30s.mp4")]
subprocess.run(cmd, check=True)
print("30 s cut spans:", [(round(s, 2), round(e, 2)) for s, e in spans])
srv.shutdown()
