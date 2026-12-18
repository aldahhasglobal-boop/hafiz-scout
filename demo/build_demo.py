"""Build the DEV entry demo (GIF + MP4) from REAL artefacts only:
- terminal text copied verbatim from the 18 Dec run (evidence/run-20261218-terminal.txt) and the 17 Dec summary quoted in the write-up
- Sentry screenshots app/screenshots/02 (before) and 04 (after)
- the coverage-guard excerpt from hafiz_scout/agent.py
Nothing is simulated; pacing is sped up (a real run takes 2-4 min). Usage: python3 demo/build_demo.py"""
import json, subprocess, sys, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

APP = Path(__file__).resolve().parents[1]
OUT = APP / "demo"
W, H = 1280, 720
BG, FG, DIM, GRN, RED, YEL, CYA = (18, 16, 26), (230, 230, 235), (140, 140, 160), (120, 220, 140), (255, 110, 110), (250, 210, 110), (120, 200, 255)
MONO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
MONO_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 19)
TITLE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
SUB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
FPS = 10

def run_output():
    return (APP / "evidence" / "run-20261218-terminal.txt").read_text().rstrip().splitlines()

def term(lines, header):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 38], fill=(40, 36, 52))
    for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        d.ellipse([16 + i * 24, 12, 30 + i * 24, 26], fill=c)
    d.text((110, 9), header, font=SUB, fill=DIM)
    y = 56
    for text, col, bold in lines:
        for part in (textwrap.wrap(text, 104) or [""]):
            d.text((24, y), part, font=MONO_B if bold else MONO, fill=col); y += 27
    return im

def card(title, sub, col=FG):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((70, 250), title, font=TITLE, fill=col)
    y = 320
    for s in sub:
        d.text((70, y), s, font=SUB, fill=DIM); y += 34
    return im

def shot(path, caption, col):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    s = Image.open(path).convert("RGB"); s.thumbnail((W - 40, H - 90))
    im.paste(s, ((W - s.width) // 2, 20))
    d.rectangle([0, H - 62, W, H], fill=(40, 36, 52)); d.text((24, H - 48), caption, font=SUB, fill=col)
    return im

frames = []
def hold(im, sec): frames.extend([im] * int(sec * FPS))
def typed(lines, header, per_line=0.35, end=3.0):
    for i in range(1, len(lines) + 1):
        hold(term(lines[:i], header), per_line)
    hold(term(lines, header), end)

hold(card("Hafiz Scout + Sentry Agent Tracing", ["Local agent (qwen3:8b on Ollama) audits exported docs for Saudi/GCC personal data.",
     "The model only ever sees masked values.  Real runs, real traces; pacing sped up."]), 3.5)
before = [("$ python3 -m hafiz_scout demo-export        # run of 17 Dec, before the fix", GRN, True), ("tracing: on", DIM, False),
          ("The file `hr/onboarding-new-hires.md` contains real personal data ...", FG, False),
          ("No other files in the folder contained personal data.", YEL, True), ("", FG, False),
          ("# looks done. The trace says otherwise:", DIM, False)]
typed(before, "terminal - before")
hold(shot(APP / "screenshots" / "02-before-fix-waterfall.png",
          "Before: 21 spans. The model scanned 2 of 5 files; the last scan_file spans are the fallback, after its summary.", RED), 6)
hold(card("support/ticket-4471.txt (National ID + payment card)", ["was never opened by the model.  Its 'all clear' was unverified.",
     "Fix: a coverage guard between the model and the summary."], RED), 4)
src = (APP / "hafiz_scout" / "agent.py").read_text().splitlines()
start = next(i for i, l in enumerate(src) if "missing, pending = audit.unscanned()" in l)
code = [("# hafiz_scout/agent.py - coverage guard (model replied without a tool call)", DIM, False)] + \
       [(l[12:], CYA if "span" in l else FG, False) for l in src[start:start + 16]]
typed(code, "agent.py", per_line=0.12, end=5)
after = [("$ python3 -m hafiz_scout demo-export        # real run of 18 Dec, after the fix", GRN, True)] + \
        [(l, FG, False) for l in run_output()] + [("", FG, False), ("# 12 turns, 4.23 min, 1 coverage nudge, 0 fallback files", DIM, False)]
typed(after, "terminal - after", per_line=0.45, end=5)
hold(shot(APP / "screenshots" / "04-after-fix-waterfall.png",
          "After: 36 spans, one hafiz.coverage_guard span, then the model scans the files it skipped. 5 of 5 judged.", GRN), 6)
hold(card("The trace is the evidence.", ["Count the scan_file spans, compare with hafiz.files.",
     "An unverified 'all clear' can no longer reach a human."], GRN), 3.5)

tmp = OUT / "frames"; tmp.mkdir(exist_ok=True)
for f in tmp.glob("*.png"): f.unlink()
last, idx = None, 0
# write unique frames with durations via ffmpeg concat
lst = []
for f in frames:
    if f is last: lst[-1][1] += 1; continue
    p = tmp / f"{idx:04d}.png"; f.save(p); lst.append([p, 1]); last = f; idx += 1
(tmp / "list.txt").write_text("".join(f"file '{p.name}'\nduration {n / FPS}\n" for p, n in lst) + f"file '{lst[-1][0].name}'\n")
mp4, gif = OUT / "hafiz-scout-demo.mp4", OUT / "hafiz-scout-demo.gif"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-vsync", "vfr",
                "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(mp4)], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                "fps=6,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                str(gif)], check=True)
print(json.dumps({"frames": len(frames), "seconds": len(frames) / FPS, "mp4_kb": mp4.stat().st_size // 1024, "gif_kb": gif.stat().st_size // 1024}))
