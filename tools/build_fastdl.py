"""FastDL bundle: bz2-compresses every file signalshock_resources.lua offers as a download (models/signalshock,
materials/signalshock; no .sw.vtx) into workshop/fastdl/ and workshop/signalshock_fastdl.zip, at the paths the FastDL
host needs. Usage: python tools/build_fastdl.py"""
import bz2
import pathlib
import shutil
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC, OUT, ZIP = ROOT / "addon", ROOT / "workshop" / "fastdl", ROOT / "workshop" / "signalshock_fastdl.zip"

shutil.rmtree(OUT, ignore_errors=True)
n = raw = comp = 0
for top in ("models/signalshock", "materials/signalshock"):
    for p in sorted((SRC / top).rglob("*")):
        if not p.is_file() or p.name.endswith(".sw.vtx"):
            continue
        d = OUT / (str(p.relative_to(SRC)) + ".bz2")
        d.parent.mkdir(parents=True, exist_ok=True)
        data = p.read_bytes()
        c = bz2.compress(data, 9)
        assert bz2.decompress(c) == data
        d.write_bytes(c)
        n, raw, comp = n + 1, raw + len(data), comp + len(c)
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
    for f in sorted(OUT.rglob("*.bz2")):
        z.write(f, f.relative_to(OUT).as_posix())
print(f"{n} files, {raw / 2**20:.1f} MB -> {comp / 2**20:.1f} MB bz2: {ZIP}")
