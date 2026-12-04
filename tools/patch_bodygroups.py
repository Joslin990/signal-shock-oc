"""Repurpose body model bodygroups as selectors for the gear model (safe to re-run).

The gear (models/signalshock/signalshock_gear.mdl) is a separate, bonemerged model, so bodygroup menus that act on
the player can't reach its bodygroups. Instead the player model's own "backpack" bodygroup (Jajoff's four packs) is
used as the selector, and lua/autorun/client/signalshock_gear.lua copies its value to the gear:
    0 = rucksack, 1 = assault pack, 2..4 = none

The "helmet attachments II" bodygroup (Jajoff's sun visor "shade" / helmet plate) is renamed "headwear": with the helmet
off it picks the gear's headwear: 0 = none, 1 = black patrol cap, 2 = black beret (flash + crest pin); with the helmet on,
1 = Jajoff's sun visor itself (its own mesh, painted like the helmet; the lua hides it with the helmet off).

The "chest attachments I" bodygroup (unused Jajoff chest pieces) is renamed "loadout": 0 = ARC gear (the recoloured
ARC equipment, models/signalshock/signalshock_arc.mdl, see setup_arc.py), 1 = tactical kit (plate carrier, belt rig,
wrist computer, shoulder patches: signalshock_gear.mdl), 2..4 = none. Its own meshes are hidden through their materials
(gunpouches/guns/ammo/armor_gunner; the ARC model has its own copies in materials/signalshock/arc/).

- Jajoff's packs are hidden through their materials ("$no_draw" in backpack/backpack_arc/jetpack/backpack_marine.vmt;
  nothing else on the model uses those four).
- The submodels are only renamed. The model's structure must NOT be changed: each mesh carries a global meshid and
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
GROUPS = [(("backpack",), None, ["rucksack", "assault pack", "none", "none", "none"],
           ["backpack", "backpack_arc", "jetpack", "backpack_marine"]),
          (("helmet attachments II", "patrol cap", "headwear"), "headwear", ["none", "sun visor / patrol cap", "beret"],
           ["helmet_plate"]),
          (("chest attachments I", "loadout"), "loadout", ["ARC gear", "tactical kit", "none", "none", "none"],
           ["gunpouches", "guns", "ammo", "armor_gunner"])]
MODEL_SIZE = 148                      # mstudiomodel_t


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


if __name__ == "__main__":
    for names, new_name, options, hide in GROUPS:
        rename_options(names, new_name, options)
        hide_materials(hide)
