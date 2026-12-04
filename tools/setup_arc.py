"""ARC equipment: a local copy of Jajoff's ARC trooper (CGI 501st pack) used only for its gear (safe to re-run).

- copies arc.mdl (+vvd/vtx/phy) as models/signalshock/signalshock_arc.mdl, internal name and material folder
  patched -> materials/signalshock/arc/
- copies the ARC VMTs there; the trooper's own body, helmet and head materials get "$no_draw", so bonemerged onto
  the Signal Shock model (lua/autorun/client/signalshock_gear.lua) only the ARC gear draws: kama, gauntlets, shin
  guards, chest plate, pauldrons, ammo pauldron, pistol pouches (+ pistols), ARC backpack
- the recoloured gear materials point at local textures painted by tools/paint_arc.py (textures/arc/*.png)
- the stock belt: the body has it removed (reshape_helmet.REMOVE_BELT, so the tactical kit's battle belt / plate carrier
  sit on a plain waist band), and the ARC model draws it instead: in its .vvd every "armor" vertex except the belt's
  (its UV islands lying in the waist slab, minus the band, same rule as reshape_helmet.belt_keys) is collapsed to a point
  inside the body, and its armor material uses our painted armour texture. So the belt with its box pouches is only
  worn with the ARC gear.
usage: python tools/setup_arc.py
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mdlmesh  # noqa: E402
import reshape_helmet as RH  # noqa: E402
import uv_islands  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC_MDL = ROOT / "_source_501st/models/jajoff/sps/cgi501/tc13j"
SRC_MAT = ROOT / "_source_501st/materials/jajoff/sps/cgi501/arc"
DST_MDL = ROOT / "addon/models/signalshock"
DST_MAT = ROOT / "addon/materials/signalshock/arc"

OLD_NAME = b"jajoff/sps/cgi501/tc13j/arc.mdl"
NEW_NAME = b"signalshock/signalshock_arc.mdl"
OLD_CDMAT = b"jajoff\\sps\\cgi501\\arc\\"
NEW_CDMAT = b"signalshock\\arc\\"

# the ARC trooper's own body / helmet / head: drawn by our model instead
HIDDEN = ["suit", "helmet", "helmet2", "helmet3", "hvisor", "face", "hair", "visor", "helmet_stuff",
          "shade", "helmet_plate"]
# gear materials with local, recoloured textures (tools/paint_arc.py)
PAINTED = ["armor_arc", "pauldron", "cama", "gunpouches"]
BODY_TEX = {"armor": r"signalshock\armor"}   # drawn with the body's own painted texture (only the belt is left)


def keys(pos, uv):
    return [tuple(r) for r in np.concatenate([pos.reshape(-1, 3).round(4), uv.reshape(-1, 2).round(5)], 1)]


def belt_only(mdl):
    """Collapse every vertex of the ARC model's "armor" mesh except the stock belt's (pouches, back plate, details;
    not the band, which the body keeps)."""
    a = mdlmesh.load(mdl)["armor"]
    comp = uv_islands.islands(a)
    belt = []
    for k in range(comp.max() + 1):
        q = a["pos"][comp == k].reshape(-1, 3)
        if q[:, 2].min() >= RH.BELT_Z[0] and q[:, 2].max() <= RH.BELT_Z[1] and np.abs(q[:, 0]).max() <= RH.BELT_X:
            belt.append(k)
    band = max(belt, key=lambda k: (comp == k).sum())
    keep = set().union(*(keys(a["pos"][comp == k], a["uv"][comp == k]) for k in belt if k != band))
    drop = set(keys(a["pos"], a["uv"])) - keep
    vvd = mdl.with_suffix(".vvd")
    buf = bytearray(vvd.read_bytes())
    vstart, tstart, V, T = RH.vvd_arrays(bytes(buf))
    hide = np.array([k in drop for k in keys(V[:, 4:7], V[:, 10:12])])
    V[hide, 4:7] = RH.BELT_HIDE
    buf[vstart:vstart + V.nbytes] = V.astype(np.float32).tobytes()
    vvd.write_bytes(buf)
    print(f"ARC armor: kept the belt ({len(belt) - 1} uv islands, {len(keep)} vertices), collapsed {hide.sum()} vertices")


def patch_fixed(buf, old, new, where=None):
    i = buf.find(old) if where is None else where
    if i < 0 or buf[i:i + len(old)] != old:
        raise SystemExit(f"could not find {old!r} in model")
    assert len(new) <= len(old)
    buf[i:i + len(old)] = new + b"\0" * (len(old) - len(new))


def main():
    DST_MAT.mkdir(parents=True, exist_ok=True)
    for ext in [".vvd", ".dx80.vtx", ".dx90.vtx", ".sw.vtx", ".phy"]:
        shutil.copyfile(SRC_MDL / f"arc{ext}", DST_MDL / f"signalshock_arc{ext}")
    mdl = bytearray((SRC_MDL / "arc.mdl").read_bytes())
    patch_fixed(mdl, OLD_NAME.ljust(64, b"\0"), NEW_NAME.ljust(64, b"\0"), where=12)
    patch_fixed(mdl, OLD_CDMAT + b"\0", NEW_CDMAT + b"\0")
    if mdl.find(OLD_CDMAT) >= 0:
        raise SystemExit("model still references the old material folder")
    (DST_MDL / "signalshock_arc.mdl").write_bytes(mdl)
    print("model ->", DST_MDL / "signalshock_arc.mdl")
    belt_only(DST_MDL / "signalshock_arc.mdl")

    for vmt in SRC_MAT.glob("*.vmt"):
        name = vmt.stem.lower()
        s = vmt.read_text(encoding="latin-1")
        if name in PAINTED:
            s = re.sub(r'("\$baseTexture"\s+")[^"]+(")', rf"\1signalshock\\arc\\{name}\2", s, flags=re.I)
        if name in BODY_TEX:
            s = re.sub(r'("\$baseTexture"\s+")[^"]+(")', lambda m: m.group(1) + BODY_TEX[name] + m.group(2), s, flags=re.I)
        if name in HIDDEN and "$no_draw" not in s:
            i = s.index("{") + 1
            s = s[:i] + '\n\t"$no_draw" "1"' + s[i:]
        (DST_MAT / vmt.name).write_text(s, encoding="latin-1")
    print(f"materials -> {DST_MAT} (hidden: {', '.join(HIDDEN)}; painted: {', '.join(PAINTED)})")


if __name__ == "__main__":
    main()
