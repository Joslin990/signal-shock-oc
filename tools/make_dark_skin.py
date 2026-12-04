"""Second skin (skin 1): black armour instead of white, grey instead of red, a glowing red visor lens.

- textures: every painted armour texture gets a *_dark copy made from the finished one, so the design (splatter, skull,
  chest lines, Republic cog, weathering) is identical: white paint -> black paint, red paint -> grey, the dark
  undersuit / greebles / black details unchanged (the gauntlet's indicator lights too).
    textures/{armor,helmet,pauldron,visor,shade}.png -> textures/*_dark.png
    textures/arc/{armor_arc,pauldron,cama,gunpouches}.png -> textures/arc/*_dark.png
  plus textures/hvisor_dark.png, the visor lens: red glass with a hex grid overlay (lens_hex.png), drawn self-illuminated ($selfillum, hvisor_dark.vmt);
  signalshock_gear.lua puts a small red light behind it, inside the helmet, shining out through the visor.
- materials: a *_dark.vmt next to each material (same settings, the dark texture)
- models: skin family 1 of signalshock.mdl and signalshock_arc.mdl maps each material to its *_dark one. Both models
  came with Jajoff's three families (1/2 = his alternative 501st helmets helmet2/helmet3, unused by us): family 1 is
  rewritten, family 2 dropped, so the Skin slider offers 0 = white, 1 = black. New texture entries are appended at the
  end of the .mdl (texture array + skin table relocated there, header offsets/length updated); meshes, bodygroups and
  everything else are untouched. Safe to re-run (also after setup_arc.py, which rewrites the ARC model).
The ARC gear follows the body's skin (signalshock_gear.lua). The tactical kit has no skin: it is black already.
usage: python tools/make_dark_skin.py && python tools/build_textures.py
"""
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import paint_arc as PA  # noqa: E402
import paint_body as PB  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "textures"
MAT = ROOT / "addon/materials/signalshock"
MDL = ROOT / "addon/models/signalshock"

BLACK = np.array([40, 40, 43], np.float32)    # the black paint (on the body's white: lum ~158 -> this)
GREY = np.array([84, 84, 88], np.float32)      # the grey paint (on the helmet's red)
LENS = np.array([235, 16, 8], np.float32)     # visor lens, self-illuminated: this red at the rim ...
LENS_HOT = np.array([255, 120, 80], np.float32)   # ... hotter in the middle, as if lit from behind the glass
REF_HEX = ROOT / "textures/reference/lens_hex.png"   # hex grid overlaid on the lens (user's picture)
LENS_UV = (0.3757, 0.2034, 0.6050, 0.3192)        # the lens' UV box (Hvisor mesh), u0 v0 u1 v1
HEX_CROP = 0.55                                    # fraction of the picture's width spread across the lens
HEX_CELL = 0.4                                     # cell brightness (fraction of the lens glow)
HEX_LINE_HOT = 0.5                                 # lines pushed this far toward LENS_HOT

# (material name in the model, texture folder ('' or 'arc'), texture name or None if it keeps its own texture)
BODY = [("armor", "", "armor"), ("helmet", "", "helmet"), ("pauldron", "", "pauldron"), ("visor", "", "visor"),
        ("shade", "", "shade"), ("Hvisor", "", None)]
ARC = [("armor", "", "armor"), ("armor_arc", "arc", "armor_arc"), ("pauldron", "arc", "pauldron"),
       ("cama", "arc", "cama"), ("gunpouches", "arc", "gunpouches")]


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def darken(img, protect=None):
    """White paint -> black paint, red paint -> grey, keeping each paint's shading, wear and edges."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = img @ np.array([0.3, 0.5, 0.2], np.float32)
    redness = r - (g + b) / 2
    # red by hue, not amount, so the darkest shaded reds (AO, worn paint) turn grey too
    w_red = smooth(redness / np.maximum(r, 1), 0.2, 0.45) * smooth(r, 5, 14)
    sat = img.max(-1) - img.min(-1)
    w_white = smooth(lum, 50, 95) * smooth(-sat, -40, -20) * (1 - w_red)
    if protect is not None:
        w_red, w_white = w_red * ~protect, w_white * ~protect
    white_lum = np.median(lum[w_white > 0.95]) if (w_white > 0.95).any() else 158.0
    red_lum = np.median(lum[w_red > 0.95]) if (w_red > 0.95).any() else 33.0
    blk = BLACK * np.clip(lum / white_lum, 0.4, 1.3)[..., None]
    gry = GREY * np.clip(lum / red_lum, 0.45, 1.6)[..., None]
    Wr, Ww = w_red[..., None], w_white[..., None]
    out = img * (1 - Wr - Ww) + gry * Wr + blk * Ww
    print(f"  white -> black {(w_white > 0.5).mean() * 100:.0f}%, red -> grey {(w_red > 0.5).mean() * 100:.0f}%")
    return out


def hex_overlay(n, yy, xx):
    """Glowing hex grid (textures/reference/lens_hex.png, the user's picture) laid over the lens' UV box: the central
    HEX_CROP of the picture spans the lens' width, square texels; 0 in the cells .. 1 on the lines."""
    from PIL import ImageFilter
    # blurred a touch so the resampled lines stay smooth
    sm = np.asarray(Image.open(REF_HEX).convert("L").filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32)
    S = sm.shape[0]
    u0, v0, u1, v1 = LENS_UV
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    scale = S * HEX_CROP / (u1 - u0)                       # picture pixels per UV unit
    px = np.clip(((xx - cu) * scale + S / 2).astype(int), 0, S - 1)
    py = np.clip(((yy - cv) * scale + S / 2).astype(int), 0, S - 1)
    k = sm[py, px] / max(sm.max(), 1)
    return np.clip(k / np.percentile(k[(xx > u0) & (xx < u1) & (yy > v0) & (yy < v1)], 99.5), 0, 1)


def lens_texture(n=2048):
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    # backlit: an even glow over the whole lens, hottest along the middle of the eye slit (the T's crossbar: UV v
    # 0.273..0.319, centre 0.296; v runs up the helmet) and fading toward its rims and down the stem
    v_mid, v_half = 0.296, 0.03
    hot = 0.45 * np.exp(-((yy - v_mid) / v_half) ** 2)
    base = LENS * (1 - hot[..., None]) + LENS_HOT * hot[..., None]
    # hex grid overlay: the cells dimmed, the lines glowing hot
    k = hex_overlay(n, yy, xx)[..., None]
    out = base * (HEX_CELL + (1 - HEX_CELL) * k) + (LENS_HOT - base) * HEX_LINE_HOT * k
    return np.clip(out, 0, 255)


def make_textures():
    for folder in ("", "arc"):
        names = {t for _, f, t in BODY + ARC if f == folder and t}
        for t in sorted(names):
            src = TEX / folder / f"{t}.png"
            img = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
            protect = None
            if (folder, t) == ("", "armor") and PB.UNSTRIPED.exists():
                src = PB.UNSTRIPED            # the white skin's knee stripes stay off the black one
                img = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
            if (folder, t) == ("arc", "armor_arc"):
                S = img.shape[0]
                yy, xx = np.mgrid[0:S, 0:S] / S
                u0, v0, u1, v1 = PA.LIGHTS_UV
                protect = (xx >= u0) & (xx <= u1) & (yy >= v0) & (yy <= v1)
            print(f"{folder + '/' if folder else ''}{t}_dark.png")
            Image.fromarray(np.clip(darken(img, protect), 0, 255).astype(np.uint8)).save(TEX / folder / f"{t}_dark.png")
            hdr = TEX / "original" / folder / f"{t}.hdr"
            if hdr.exists():
                shutil.copyfile(hdr, TEX / "original" / folder / f"{t}_dark.hdr")
    Image.fromarray(lens_texture().astype(np.uint8)).save(TEX / "hvisor_dark.png")
    shutil.copyfile(TEX / "original/helmet.hdr", TEX / "original/hvisor_dark.hdr")


def make_vmts(folder, entries):
    d = MAT / folder
    for name, tfolder, tex in entries:
        n = name.lower()
        if n == "hvisor":
            (d / "hvisor_dark.vmt").write_text('''"VertexLitGeneric"
{
	"$baseTexture" "signalshock\\hvisor_dark"
	$nocull 1
	$surfaceprop Glass
	"$selfillum" "1"
	$phong 1
		$phongexponent "8"
		$phongboost "2"
		$phongfresnelranges "[0 0.7 1]"
	"$phongexponenttexture" "jajoff\\sps\\cgishared\\exp"
	"$bumpmap" "jajoff\\sps\\cgishared\\MISC_BUMP"
}
''', encoding="latin-1")
            continue
        s = (d / f"{n}.vmt").read_text(encoding="latin-1")
        path = "signalshock\\" + (tfolder + "\\" if tfolder else "") + f"{tex}_dark"
        import re
        s = re.sub(r'("\$baseTexture"\s+")[^"]+(")', lambda m: m.group(1) + path + m.group(2), s, flags=re.I)
        s = s.replace('\t"$no_draw" "1"\n', "")
        (d / f"{n}_dark.vmt").write_text(s, encoding="latin-1")
    print(f"materials -> {d} ({', '.join(e[0].lower() + '_dark' for e in entries)})")


def cstr(b, o):
    return b[o:b.index(b"\0", o)].decode("latin-1")


def add_skin(mdl, entries):
    """Skin family 1 = family 0 with each listed material swapped for its *_dark one; families beyond 1 dropped."""
    b = bytearray(mdl.read_bytes())
    nt, ti = struct.unpack_from("<ii", b, 204)
    nsr, nsf, si = struct.unpack_from("<iii", b, 220)
    names = [cstr(b, ti + 64 * i + struct.unpack_from("<i", b, ti + 64 * i)[0]) for i in range(nt)]
    fam0 = list(struct.unpack_from(f"<{nsr}h", b, si))
    new = [n for n in (e[0] + "_dark" for e in entries) if n.lower() not in [x.lower() for x in names]]
    allnames = names + new
    lower = [x.lower() for x in allnames]
    swap = {lower.index(e[0].lower()): lower.index(e[0].lower() + "_dark") for e in entries}
    fam1 = [swap.get(t, t) for t in fam0]
    # append: texture array, its name strings, skin table (2 families)
    tpl = bytes(b[ti:ti + 64])
    while len(b) % 4:
        b.append(0)
    new_ti = len(b)
    b += b"\0" * (64 * len(allnames))
    for i, n in enumerate(allnames):
        so = len(b)
        b += n.encode("latin-1") + b"\0"
        e = new_ti + 64 * i
        b[e:e + 64] = tpl if i >= nt else b[ti + 64 * i:ti + 64 * i + 64]
        struct.pack_into("<i", b, e, so - e)
    while len(b) % 4:
        b.append(0)
    new_si = len(b)
    b += struct.pack(f"<{nsr}h", *fam0) + struct.pack(f"<{nsr}h", *fam1)
    struct.pack_into("<ii", b, 204, len(allnames), new_ti)
    struct.pack_into("<iii", b, 220, nsr, 2, new_si)
    struct.pack_into("<i", b, 76, len(b))
    mdl.write_bytes(bytes(b))
    print(f"{mdl.name}: skin 1 = {', '.join(f'{allnames[k]}->{allnames[v]}' for k, v in swap.items())} "
          f"({len(new)} textures added, {nsf} -> 2 families)")


def main():
    make_textures()
    make_vmts("", BODY)
    make_vmts("arc", ARC)
    add_skin(MDL / "signalshock.mdl", BODY)
    add_skin(MDL / "signalshock_arc.mdl", ARC)


if __name__ == "__main__":
    main()
