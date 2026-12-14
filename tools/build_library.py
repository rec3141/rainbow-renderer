#!/usr/bin/env python3
"""
build_library.py — download hyperspectral scenes from their original sources and convert them for the
renderer: library/<collection>/<scene>.hsb.gz, a normal-colour thumbnail <scene>.jpg, and
library/manifest.json for the gallery.

  python tools/build_library.py                  # all collections
  python tools/build_library.py --only foster2015 --jobs 4
  python tools/build_library.py --limit 3        # first 3 scenes of each collection (quick test)

Already-built scenes are skipped, so it can be re-run to resume. Downloads go to a cache folder
(default .cache/) and are deleted after conversion unless --keep.
"""
import argparse, concurrent.futures as cf, glob, io, json, os, shutil, sys, time, urllib.request, zipfile
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hsb

UA = {"User-Agent": "rainbow-renderer library builder (northinglab.com)"}

# ---------------------------------------------------------------- collections
COLLECTIONS = {
    "foster2015": {
        "title": "Natural scenes, Portugal (Foster, Amano & Nascimento)",
        "description": "Outdoor scenes around Braga and Minho, northern Portugal: flowers, gardens, ruins, forests, walls. "
                       "Spectral radiance, 33 bands from 400 to 720 nm, about 1340 × 1020 pixels.",
        "credit": "Nascimento, S.M.C., Amano, K. & Foster, D.H. (2016) Spatial distributions of local illumination color "
                  "in natural scenes. Vision Research 120, 39–44.",
        "license": "CC BY 4.0",
        "source": "https://figshare.manchester.ac.uk/articles/dataset/Hyperspectral_Images_for_Local_Illumination_in_Natural_Scenes_2015/32147119",
    },
    "cave": {
        "title": "Objects in the lab (CAVE, Columbia University)",
        "description": "Studio scenes of everyday objects: beads, feathers, paints, flowers, toys. "
                       "Reflectance, 31 bands from 400 to 700 nm, 512 × 512 pixels.",
        "credit": "Yasuma, F., Mitsunaga, T., Iso, D. & Nayar, S.K. (2010) Generalized Assorted Pixel Camera: "
                  "postcapture control of resolution, dynamic range and spectrum. IEEE Trans. Image Processing 19(9).",
        "license": "Research use; see source",
        "source": "https://www.cs.columbia.edu/CAVE/databases/multispectral/",
    },
}

# CAVE scenes whose archives resolve at the usual address; the two scenes of a person's face are left out
CAVE_SCENES = ["balloons", "beads", "cd", "chart_and_stuffed_toy", "clay", "cloth", "egyptian_statue", "feathers",
               "flowers", "glass_tiles", "hairs", "jelly_beans", "oil_painting", "paints", "pompoms", "sponges",
               "stuffed_toys", "superballs", "thread_spools", "watercolors"]


def nice(name):
    return name.replace("_", " ").replace("Grafitti", "Graffiti").strip().capitalize() if name.islower() else name.replace("_", " ").replace("Grafitti", "Graffiti")


def fetch(url, dest, tries=3):
    for k in range(tries):
        try:
            tmp = dest + ".part"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def scenes_foster2015():
    with urllib.request.urlopen(urllib.request.Request("https://api.figshare.com/v2/articles/32147119", headers=UA), timeout=60) as r:
        art = json.load(r)
    return [{"id": f["name"][:-4], "url": f["download_url"], "bytes": f["size"]} for f in art["files"] if f["name"].endswith(".zip")]


def scenes_cave():
    return [{"id": n, "url": f"https://www.cs.columbia.edu/CAVE/databases/multispectral/zip/{n}_ms.zip"} for n in CAVE_SCENES]


def load_foster(zpath, work):
    import scipy.io as sio
    with zipfile.ZipFile(zpath) as z:
        mats = [m for m in z.namelist() if m.lower().endswith(".mat")]
        z.extract(mats[0], work)
    path = os.path.join(work, mats[0])
    # the cube is usually 'hsi', but some scenes name it differently: take the largest 3-D array
    names = [(n, sh) for n, sh, _ in sio.whosmat(path) if len(sh) == 3]
    if not names:
        raise RuntimeError(f"no 3-D array in {mats[0]}: {sio.whosmat(path)}")
    var = max(names, key=lambda t: int(np.prod(t[1])))[0]
    cube = sio.loadmat(path, variable_names=[var])[var]
    return cube.astype(np.float32), np.arange(400, 400 + 10 * cube.shape[2], 10, dtype=float)


def load_cave(zpath, work):
    with zipfile.ZipFile(zpath) as z:
        z.extractall(work)
    files = sorted(f for f in glob.glob(os.path.join(work, "**", "*_ms_*.png"), recursive=True))
    if len(files) != 31:
        raise RuntimeError(f"expected 31 band PNGs, found {len(files)}")
    bands = []
    for f in files:
        a = np.asarray(Image.open(f)).astype(np.float32)
        bands.append(a[..., 0] if a.ndim == 3 else a)
    return np.stack(bands, -1), np.arange(400, 701, 10, dtype=float)


LOADERS = {"foster2015": (scenes_foster2015, load_foster), "cave": (scenes_cave, load_cave)}


def build_one(coll, sc, root, cache, keep):
    out_dir = os.path.join(root, coll)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, sc["id"] + ".hsb.gz")
    meta_path = os.path.join(out_dir, sc["id"] + ".json")
    if os.path.exists(out) and os.path.exists(meta_path):
        return json.load(open(meta_path)), "skipped"
    zpath = os.path.join(cache, f"{coll}__{sc['id']}.zip")
    if not os.path.exists(zpath):
        fetch(sc["url"], zpath)
    work = os.path.join(cache, f"{coll}__{sc['id']}")
    os.makedirs(work, exist_ok=True)
    try:
        cube, wl = LOADERS[coll][1](zpath, work)
        info = COLLECTIONS[coll]
        shape, bright, wl = hsb.pack(cube, wl, out, {"name": nice(sc["id"]), "collection": coll,
                                                     "source": info["credit"], "license": info["license"]})
        rgb = hsb.preview(shape, bright, wl)
        im = Image.fromarray(rgb)
        im.thumbnail((480, 480), Image.LANCZOS)
        im.save(os.path.join(out_dir, sc["id"] + ".jpg"), quality=86)
        meta = {"id": sc["id"], "title": nice(sc["id"]), "file": f"{coll}/{sc['id']}.hsb.gz", "thumb": f"{coll}/{sc['id']}.jpg",
                "width": int(shape.shape[1]), "height": int(shape.shape[0]), "bands": int(shape.shape[2]),
                "wl": [float(wl[0]), float(wl[-1])], "bytes": os.path.getsize(out)}
        json.dump(meta, open(meta_path, "w"))
        if not keep and os.path.exists(zpath):
            os.remove(zpath)                      # keep the download if conversion failed, for a retry
        return meta, "built"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def write_manifest(root):
    cols = []
    for coll, info in COLLECTIONS.items():
        metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, coll, "*.json")))]
        if metas:
            cols.append({"id": coll, **info, "scenes": sorted(metas, key=lambda m: m["title"])})
    json.dump({"generated": time.strftime("%Y-%m-%d"), "collections": cols}, open(os.path.join(root, "manifest.json"), "w"), indent=1)
    return sum(len(c["scenes"]) for c in cols)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="library"); ap.add_argument("--cache", default=".cache")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=3); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True)
    tasks = []
    for coll in (a.only or COLLECTIONS):
        scs = LOADERS[coll][0]()
        tasks += [(coll, s) for s in scs[: a.limit or None]]
    print(f"{len(tasks)} scenes to check", flush=True)
    done = failed = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(build_one, c, s, a.out, a.cache, a.keep): (c, s["id"]) for c, s in tasks}
        for fu in cf.as_completed(futs):
            c, i = futs[fu]
            try:
                meta, how = fu.result(); done += 1
                print(f"[{done + failed}/{len(tasks)}] {how:7s} {c}/{i}  {meta['width']}x{meta['height']}x{meta['bands']}  {meta['bytes'] / 1e6:.1f} MB", flush=True)
            except Exception as e:
                failed += 1
                print(f"[{done + failed}/{len(tasks)}] FAILED  {c}/{i}: {e}", flush=True)
    n = write_manifest(a.out)
    print(f"manifest: {n} scenes; {failed} failed", flush=True)


if __name__ == "__main__":
    main()
