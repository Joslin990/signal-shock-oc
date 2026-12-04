"""One-time setup: builds the Signal Shock addon from the extracted CGI 501st pack.

- copies trooper.mdl (+vvd/vtx/phy) as models/signalshock/signalshock.mdl
- patches the model's internal name and material folder -> materials/signalshock/
- copies every trooper .vmt into materials/signalshock/
- localises the recolourable textures and exports them as PNGs in textures/
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from vtflib import read_vtf, write_vtf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "_source_501st"
ADDON = ROOT / "addon"
TEX = ROOT / "textures"

SRC_MDL = SRC / "models/jajoff/sps/cgi501/tc13j"
SRC_MAT = SRC / "materials/jajoff/sps/cgi501/trooper"
DST_MDL = ADDON / "models/signalshock"
DST_MAT = ADDON / "materials/signalshock"

OLD_NAME = b"jajoff/sps/cgi501/tc13j/trooper.mdl"
NEW_NAME = b"signalshock/signalshock.mdl"
OLD_CDMAT = b"jajoff\\sps\\cgi501\\trooper\\"
NEW_CDMAT = b"signalshock\\"

# textures that carry the armour colours -> made local + exported for painting
PAINTABLE = ["armor", "helmet", "pauldron"]


def patch_fixed(buf, old, new, where=None):
    i = buf.find(old) if where is None else where
    if i < 0 or buf[i:i + len(old)] != old:
        raise SystemExit(f"could not find {old!r} in model")
    assert len(new) <= len(old)
    buf[i:i + len(old)] = new + b"\0" * (len(old) - len(new))


def main():
    DST_MDL.mkdir(parents=True, exist_ok=True)
    DST_MAT.mkdir(parents=True, exist_ok=True)
    TEX.mkdir(exist_ok=True)

    # --- model
    for ext in [".vvd", ".dx80.vtx", ".dx90.vtx", ".sw.vtx", ".phy"]:
        shutil.copyfile(SRC_MDL / f"trooper{ext}", DST_MDL / f"signalshock{ext}")
    mdl = bytearray((SRC_MDL / "trooper.mdl").read_bytes())
    patch_fixed(mdl, OLD_NAME + b"\0" * (64 - len(OLD_NAME)), NEW_NAME.ljust(64, b"\0"), where=12)
    patch_fixed(mdl, OLD_CDMAT + b"\0", NEW_CDMAT + b"\0")
    if mdl.find(OLD_CDMAT) >= 0:
        raise SystemExit("model still references the old material folder")
    (DST_MDL / "signalshock.mdl").write_bytes(mdl)
    print("model ->", DST_MDL / "signalshock.mdl")

    # --- materials: copy every vmt (they keep pointing at the 501st textures)
    for vmt in SRC_MAT.glob("*.vmt"):
        shutil.copyfile(vmt, DST_MAT / vmt.name)

    # --- paintable textures: local VTF + PNG
    for name in PAINTABLE:
        vmt = DST_MAT / f"{name}.vmt"
        txt = vmt.read_text(encoding="latin-1")
        txt = re.sub(r'("\$baseTexture"\s+")[^"]+(")', rf"\1signalshock\\{name}\2", txt, flags=re.I)
        vmt.write_text(txt, encoding="latin-1")
        rgb, hdr = read_vtf(SRC_MAT / f"{name}.vtf")
        png = TEX / f"{name}.png"
        orig = TEX / "original" / f"{name}.png"
        orig.parent.mkdir(exist_ok=True)
        Image.fromarray(rgb).save(orig)
        if not png.exists():
            Image.fromarray(rgb).save(png)
        (TEX / "original" / f"{name}.hdr").write_bytes(hdr)
        write_vtf(DST_MAT / f"{name}.vtf", np.asarray(Image.open(png).convert("RGB")), hdr)
        print("texture ->", png)


if __name__ == "__main__":
    main()
