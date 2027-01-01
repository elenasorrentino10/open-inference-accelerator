"""Join the frames recorded by gif.mjs into an optimised GIF (shared adaptive palette). Needs Pillow.

Usage: python demo/gif.py <frames-folder> <output.gif>
"""
import json
import sys
from pathlib import Path

from PIL import Image

WIDTH, COLOURS, MAX_MB = 900, 64, 5

folder, output = Path(sys.argv[1]), Path(sys.argv[2])
durations = json.loads((folder / "durations.json").read_text(encoding="utf8"))
frames = []
for name, _ in durations:
    im = Image.open(folder / name).convert("RGB")
    frames.append(im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS))
# One palette for all frames, built from the busiest frame, avoids colour flicker between frames.
palette = frames[-1].quantize(colors=COLOURS, method=Image.Quantize.MEDIANCUT)
frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
output.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(output, save_all=True, append_images=frames[1:], duration=[d for _, d in durations],
               loop=0, optimize=True, disposal=1)
mb = output.stat().st_size / 1e6
print(f"{output}: {len(frames)} frames, {sum(d for _, d in durations) / 1000:.1f} s, {mb:.2f} MB")
if mb > MAX_MB:
    sys.exit(f"GIF is {mb:.1f} MB, over the {MAX_MB} MB budget")
