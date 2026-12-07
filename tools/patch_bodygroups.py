"""Repurpose body model bodygroups as selectors for the gear model (safe to re-run).

The gear (models/signalshock/signalshock_gear.mdl) is a separate, bonemerged model, so bodygroup menus that act on
the player can't reach its bodygroups. Instead the player model's own "backpack" bodygroup (Jajoff's four packs) is
used as the selector, and lua/autorun/client/signalshock_gear.lua picks the pack from it, with every loadout:
    0 = standard pack (the loadout's own: ARC backpack with the ARC gear, rucksack with the tactical kit, none with no
    loadout), 1 = rucksack, 2 = assault pack, 3 = ARC backpack, 4 = none

The "helmet attachments II" bodygroup (Jajoff's sun visor "shade" / helmet plate) is renamed "headwear": with the helmet
off it picks the gear's headwear: 0 = none, 1 = black patrol cap, 2 = black beret (flash + crest pin); with the helmet on,
1 = Jajoff's sun visor itself (its own mesh, painted like the helmet; the lua hides it with the helmet off).

The "chest attachments I" bodygroup (unused Jajoff chest pieces) is renamed "loadout": 0 = ARC gear (the recoloured
ARC equipment, models/signalshock/signalshock_arc.mdl, see setup_arc.py), 1 = tactical kit (plate carrier, belt rig,
holster, thigh pouch, shoulder patches: signalshock_gear.mdl), 2 = tactical kit without the plate carrier, 3 = tactical
kit with only the plate carrier (no belt, holster or thigh pouch), 4 = none. Its own meshes are pointed at the skin slot of
"helmet_plate" (drawn with $no_draw, in every skin family), so they draw nothing. Their own materials
(gunpouches/guns/ammo/armor_gunner) are shared with Jajoff's other options ("gunpouch R"/"gunpouch L", "chest" 3,
"chest attachments II"), so they must stay visible: hiding them blanked those options in every bodygroup menu.

Every other option gets a readable name (LABELS): bodygroup menus label options by submodel name, and an empty name
shows as a blank entry, or is skipped, in some of them.

- Jajoff's packs are hidden through their materials ("$no_draw" in backpack/backpack_arc/jetpack/backpack_marine.vmt;
  nothing else on the model uses those four).
- The submodels are only renamed, and the loadout meshes' material index changed (a skin slot the model already has). The model's structure must NOT be changed: each mesh carries a global meshid and
  the engine sizes its mesh tables by counting meshes, so zeroing a submodel's meshes or cutting the bodygroup's
  model count makes later meshes index past the end -> Gmod crashes while loading the model.
usage: python tools/patch_bodygroups.py
"""
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
MAT = ROOT / "addon/materials/signalshock"
# (current name(s) of the group, new group name or None, option names, materials hidden with $no_draw)
GROUPS = [(("backpack",), None, ["standard pack", "rucksack", "assault pack", "ARC backpack", "none"],
           ["backpack", "backpack_arc", "jetpack", "backpack_marine"]),
          (("helmet attachments II", "patrol cap", "headwear"), "headwear", ["none", "sun visor / patrol cap", "beret"],
           ["helmet_plate"]),
          (("chest attachments I", "loadout"), "loadout",
           ["ARC gear", "tactical kit", "tactical kit, no vest", "tactical kit, vest only", "none"],
           [])]
# groups only relabelled: (group name, option names); the counts must match the model
LABELS = [("model", ["body"]),
          ("helmet", ["helmet", "bare head"]),
          ("helmet attachments I", ["none", "commander visor", "forehead plate"]),
          ("hair", ["bald", "style 1", "style 2", "style 3", "style 4", "style 5", "style 6"]),
          ("cama", ["none", "kama"]),
          ("gunpouch R", ["none", "pistol pouch"]),
          ("gunpouch L", ["none", "pistol pouch"]),
          ("chest", ["none", "strap", "suspenders", "gunner chest plate"]),
          ("chest attachments II", ["none", "ammo pauldron L", "ammo pauldron R", "chest pouches", "leg ammo"]),
          ("pauldron base", ["none", "pauldron collar"]),
          ("pauldron left", ["none", "pauldron"]),
          ("pauldron right", ["none", "pauldron"])]
BLANK_GROUP, BLANK_FROM, BLANK_MAT = "loadout", 1, "helmet_plate"   # loadout options 1.. draw with this ($no_draw)
SHOW = ["gunpouches", "guns", "ammo", "armor_gunner"]               # shared materials: must not be $no_draw
MODEL_SIZE = 148                      # mstudiomodel_t
MESH_SIZE = 116                       # mstudiomesh_t


def cstr(b, o):
    return b[o:b.index(b"\0", o)].decode(errors="replace")


def rename_options(names, new_name, options):
    b = bytearray(MDL.read_bytes())
    numbp, bpidx = struct.unpack_from("<ii", b, 232)
    for bp in range(numbp):
        bo = bpidx + bp * 16
        nameoff, nummodels, base, modelidx = struct.unpack_from("<iiii", b, bo)
        cur = cstr(b, bo + nameoff)
        if cur not in names:
            continue
        if nummodels != len(options):
            raise SystemExit(f"'{cur}' has {nummodels} options, expected {len(options)} - model already altered?")
        for mi, name in enumerate(options):
            mo = bo + modelidx + mi * MODEL_SIZE
            b[mo:mo + 64] = name.encode().ljust(64, b"\0")
        if new_name and cur != new_name:                # in place: the new name is shorter, padded with NULs
            o = bo + nameoff
            if len(new_name) > len(cur):
                raise SystemExit(f"new name '{new_name}' longer than '{cur}'")
            b[o:o + len(cur)] = new_name.encode().ljust(len(cur), b"\0")
        MDL.write_bytes(b)
        print(f"'{new_name or cur}' options: {', '.join(f'{i}={n}' for i, n in enumerate(options))}")
        return
    raise SystemExit(f"no bodygroup {names} in {MDL}")


def hide_materials(hide):
    for name in hide:
        p = MAT / f"{name}.vmt"
        s = p.read_text()
        if "$no_draw" not in s:
            i = s.index("{") + 1
            s = s[:i] + '\n\t"$no_draw" "1"' + s[i:]
            p.write_text(s)
        print("hidden:", p.name)


def find_group(b, name):
    numbp, bpidx = struct.unpack_from("<ii", b, 232)
    for bp in range(numbp):
        bo = bpidx + bp * 16
        if cstr(b, bo + struct.unpack_from("<i", b, bo)[0]) == name:
            return bo
    raise SystemExit(f"no bodygroup '{name}' in {MDL}")


def blank_meshes(group, first, mat):
    """Point every mesh of the group's options first.. at skin slot `mat` (a $no_draw material)."""
    b = bytearray(MDL.read_bytes())
    numtex, texidx = struct.unpack_from("<ii", b, 204)
    tex = [cstr(b, texidx + i * 64 + struct.unpack_from("<i", b, texidx + i * 64)[0]).lower() for i in range(numtex)]
    numref, numfam, skinidx = struct.unpack_from("<iii", b, 220)
    refs = [r for r in range(numref)
            if all(tex[struct.unpack_from("<h", b, skinidx + (f * numref + r) * 2)[0]] == mat for f in range(numfam))]
    if not refs:
        raise SystemExit(f"no skin slot drawing '{mat}' in every skin family")
    bo = find_group(b, group)
    _, nummodels, _, modelidx = struct.unpack_from("<iiii", b, bo)
    n = 0
    for mi in range(first, nummodels):
        mo = bo + modelidx + mi * MODEL_SIZE
        nummeshes, meshidx = struct.unpack_from("<ii", b, mo + 72)
        for k in range(nummeshes):
            struct.pack_into("<i", b, mo + meshidx + k * MESH_SIZE, refs[0])
            n += 1
    MDL.write_bytes(b)
    print(f"'{group}' options {first}..{nummodels - 1}: {n} meshes drawn with '{mat}'")


def show_materials(names):
    for name in names:
        p = MAT / f"{name}.vmt"
        s = p.read_text()
        t = "".join(l for l in s.splitlines(keepends=True) if "$no_draw" not in l)
        if t != s:
            p.write_text(t)
        print("visible:", p.name)


if __name__ == "__main__":
    for names, new_name, options, hide in GROUPS:
        rename_options(names, new_name, options)
        hide_materials(hide)
    for name, options in LABELS:
        rename_options((name,), None, options)
    blank_meshes(BLANK_GROUP, BLANK_FROM, BLANK_MAT)
    show_materials(SHOW)
