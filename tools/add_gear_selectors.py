"""Add the "extras" selector bodygroup to the body model (safe to re-run).

The gear (models/signalshock/signalshock_gear.mdl) is a separate client-side model bonemerged by the lua, so bodygroup
menus that act on the player (server bodygroupers such as Closetter, the Playermodel menu) only see the body model's
bodygroups. This adds one bodygroup to the body model, every option blank (no meshes), purely as a selector:
lua/autorun/client/signalshock_gear.lua reads it and shows or hides the small gear pieces (EXTRAS there).
    0 = all (the default, so the look doesn't change), 1 = no shoulder patches, 2 = no wrist computer,
    3 = no kama straps, 4 = none
The tactical kit's big pieces (vest / belt / holster / thigh pouch) are picked by the "loadout" options instead
(patch_bodygroups.py), so the menus list one extra bodygroup, not one per piece.

How: the new bodyparts and their blank submodels are appended to the end of the .mdl and of every .vtx (dx80, dx90,
sw), and each file's bodypart table is rewritten at its end with the old entries (offsets recomputed) plus the new ones.
Nothing else moves and no mesh, vertex or mesh id is added, so the mesh tables the engine sizes from the model stay as
they are (see the warning in patch_bodygroups.py). Blank submodels are written the way studiomdl writes them: no
meshes, vertex/tangent index = the running total, one LOD per .vtx LOD with no meshes. The checksum is unchanged.
Run after setup_addon.py (it copies the model again); patch_bodygroups.py can run before or after. To change the
selectors, start again from _backup_model/signalshock.pre_gearselect.* (copy it over the .mdl and .vtx files, run
patch_bodygroups.py, then this): an already-added group is never replaced.
usage: python tools/add_gear_selectors.py
"""
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "addon/models/signalshock/signalshock"
VTX = ["dx80", "dx90", "sw"]
# (body bodygroup, option names); the lua maps the options to gear pieces (EXTRAS in signalshock_gear.lua)
NEW = [("extras", ["all", "no shoulder patches", "no wrist computer", "no kama straps", "none"])]
MODEL_SIZE, VERT_SIZE, TANGENT_SIZE = 148, 48, 16


def cstr(b, o):
    return b[o:b.index(b"\0", o)].decode(errors="replace")


def pad4(b):
    b.extend(b"\0" * (-len(b) % 4))


def patch_mdl(path, new):
    b = bytearray(path.read_bytes())
    numbp, bpidx = struct.unpack_from("<ii", b, 232)
    old = []                                  # (absolute name offset, nummodels, base, absolute model offset)
    vend = tend = 0
    for bp in range(numbp):
        bo = bpidx + bp * 16
        no, nm, base, mi = struct.unpack_from("<iiii", b, bo)
        old.append((bo + no, nm, base, bo + mi))
        for k in range(nm):
            mo = bo + mi + k * MODEL_SIZE
            nv, vi, ti = struct.unpack_from("<iii", b, mo + 80)
            vend, tend = max(vend, vi + nv * VERT_SIZE), max(tend, ti + nv * TANGENT_SIZE)
    total = 1
    for _, nm, _, _ in old:
        total *= nm
    pad4(b)
    names, models = [], []                    # absolute offsets of the new groups' names and submodel blocks
    for g, opts in new:
        names.append(len(b))
        b.extend(g.encode() + b"\0")
    for g, opts in new:
        pad4(b)
        models.append(len(b))
        for o in opts:
            m = bytearray(MODEL_SIZE)
            m[0:64] = o.encode().ljust(64, b"\0")
            struct.pack_into("<iii", m, 80, 0, vend, tend)        # numvertices, vertexindex, tangentsindex
            b.extend(m)
    pad4(b)
    table = len(b)
    entries = list(old)
    for (g, opts), na, mo in zip(new, names, models):
        entries.append((na, len(opts), total, mo))
        total *= len(opts)
    if total >= 2 ** 31:
        raise SystemExit(f"{total} bodygroup combinations do not fit the 32-bit body value")
    for i, (na, nm, base, mo) in enumerate(entries):
        eo = table + i * 16
        b.extend(struct.pack("<iiii", na - eo, nm, base, mo - eo))
    struct.pack_into("<ii", b, 232, len(entries), table)
    struct.pack_into("<i", b, 76, len(b))                         # studiohdr_t.length
    path.write_bytes(b)
    return total


def patch_vtx(path, new):
    b = bytearray(path.read_bytes())
    numlods = struct.unpack_from("<i", b, 20)[0]
    numbp, bpo = struct.unpack_from("<ii", b, 28)
    old = []                                  # (nummodels, absolute model offset)
    for bp in range(numbp):
        o = bpo + bp * 8
        nm, mo = struct.unpack_from("<ii", b, o)
        old.append((nm, o + mo))
    pad4(b)
    entries = list(old)
    for g, opts in new:
        mo = len(b)
        lod0 = mo + len(opts) * 8
        for k in range(len(opts)):                                  # ModelHeader_t: numLODs, lodOffset
            lo = lod0 + k * numlods * 12
            b.extend(struct.pack("<ii", numlods, lo - (mo + k * 8)))
        for k in range(len(opts) * numlods):                        # ModelLODHeader_t: no meshes
            b.extend(struct.pack("<iif", 0, 0, 0.0))
        entries.append((len(opts), mo))
    table = len(b)
    for i, (nm, mo) in enumerate(entries):
        b.extend(struct.pack("<ii", nm, mo - (table + i * 8)))
    struct.pack_into("<ii", b, 28, len(entries), table)
    path.write_bytes(b)


def groups(path):
    b = path.read_bytes()
    numbp, bpidx = struct.unpack_from("<ii", b, 232)
    return [cstr(b, bpidx + i * 16 + struct.unpack_from("<i", b, bpidx + i * 16)[0]) for i in range(numbp)]


if __name__ == "__main__":
    mdl = BASE.with_suffix(".mdl")
    have = groups(mdl)
    new = [(g, o) for g, o in NEW if g not in have]
    if not new:
        print("selector bodygroups already there:", ", ".join(g for g, _ in NEW))
        raise SystemExit
    if len(new) != len(NEW):
        raise SystemExit(f"only some selector bodygroups are present ({len(NEW) - len(new)} of {len(NEW)})")
    for v in VTX:
        p = Path(f"{BASE}.{v}.vtx")
        if struct.unpack_from("<i", p.read_bytes(), 28)[0] != len(have):
            raise SystemExit(f"{p.name}: bodypart count differs from the .mdl")
    total = patch_mdl(mdl, new)
    for v in VTX:
        patch_vtx(Path(f"{BASE}.{v}.vtx"), new)
    print(f"added {', '.join(g for g, _ in new)} ({total} bodygroup combinations)")
