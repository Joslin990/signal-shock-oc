"""Re-run after painting: converts textures/*.png -> addon/materials/signalshock/*.vtf
and textures/arc/*.png (ARC equipment, tools/paint_arc.py) -> addon/materials/signalshock/arc/*.vtf"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from vtflib import write_vtf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "textures"
DST = ROOT / "addon/materials/signalshock"

for sub in ("", "arc"):
    for png in sorted((TEX / sub).glob("*.png")):
        hdr_file = TEX / "original" / sub / f"{png.stem}.hdr"
        hdr = hdr_file.read_bytes() if hdr_file.exists() else b""
        img = Image.open(png).convert("RGB")
        w, h = img.size
        if w & (w - 1) or h & (h - 1):
            raise SystemExit(f"{png.name}: size {w}x{h} must be a power of two (e.g. 1024, 2048)")
        (DST / sub).mkdir(parents=True, exist_ok=True)
        write_vtf(DST / sub / f"{png.stem}.vtf", np.asarray(img), hdr)
        print(f"built {sub + '/' if sub else ''}{png.stem}.vtf ({w}x{h})")
