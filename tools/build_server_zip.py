"""Server package: workshop/signal_shock_server.zip with the addon as a ready-to-drop folder for a server admin:
    signal_shock/            <- addon/ (addon.json, lua/, models/, materials/), minus addon.json's "ignore" patterns
    INSTALL.txt              <- install notes for the admin (SERVER_INSTALL below)
Usage: python tools/build_server_zip.py"""
import fnmatch
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, ZIP = ROOT / "addon", ROOT / "workshop" / "signal_shock_server.zip"
FOLDER = "signal_shock"

SERVER_INSTALL = """Signal Shock playermodel - server install
==========================================

1. Stop the server (or plan a restart).
2. Delete the old folder garrysmod/addons/signal_shock if it is there, then copy the
   signal_shock folder from this zip into garrysmod/addons/ so that this file exists:
       garrysmod/addons/signal_shock/addon.json
3. Required Workshop content (add to the server's Workshop collection if it is not already in it):
       2827780281  [Jajon] CGI 501st Legion pack (animations and shared textures)
4. DarkRP: give a job the model, in darkrpmodification (lua/darkrp_customthings/jobs.lua), e.g.
       model = { "models/signalshock/signalshock.mdl" },
   DarkRP sets the playermodel from the job; players can't pick it from the Playermodel menu.
5. Downloads for players: the addon makes players download the Workshop pack above, and offers the
   model's own files from the server (sv_allowdownload 1). If the server uses FastDL (sv_downloadurl),
   upload signalshock_fastdl.zip's contents to the FastDL root as well, replacing the old files; an old
   FastDL copy that doesn't match the server's files makes players see an ERROR model.
6. Restart the server.

Bodygroups (all set on the player, so any bodygroup menu, e.g. Closetter, can change them):
    loadout        0 = ARC gear (default), 1 = tactical kit, 2 = tactical kit without the vest,
                   3 = tactical kit with only the vest, 4 = none
    backpack       0 = standard pack (ARC backpack with the ARC gear, rucksack with the tactical kit),
                   1 = rucksack, 2 = assault pack, 3 = ARC backpack, 4 = none  (every loadout)
    headwear       0 = none, 1 = sun visor (helmet on) / patrol cap (helmet off), 2 = beret (helmet off)
    helmet         0 = helmet, 1 = bare head;  hair: 0 = bald, 1-6 = styles
    extras         0 = all, 1 = no shoulder patches (tactical kit), 2 = no wrist computer (every loadout),
                   3 = no kama straps (ARC gear), 4 = none
    plus Jajoff's own pieces: helmet attachments I, cama, gunpouch R/L, chest, chest attachments II, pauldrons
Skins: 0 = white, 1 = black.
The gear is drawn on each player's own screen by lua/autorun/client/signalshock_gear.lua, so it needs this
addon's lua to reach players too (it does when the addon is installed as above).
"""


def ignored(rel, patterns):
    name = rel.split("/")[-1]
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in patterns)


def main():
    patterns = json.loads((SRC / "addon.json").read_text()).get("ignore", [])
    ZIP.parent.mkdir(exist_ok=True)
    n = size = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(SRC.rglob("*")):
            rel = p.relative_to(SRC).as_posix()
            if not p.is_file() or (rel != "addon.json" and ignored(rel, patterns)):
                continue
            z.write(p, f"{FOLDER}/{rel}")
            n, size = n + 1, size + p.stat().st_size
        z.writestr("INSTALL.txt", SERVER_INSTALL.replace("\n", "\r\n"))
    print(f"{n} files, {size / 2**20:.1f} MB -> {ZIP.stat().st_size / 2**20:.1f} MB: {ZIP}")


if __name__ == "__main__":
    main()
