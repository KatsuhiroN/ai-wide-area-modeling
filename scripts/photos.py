r"""Which file belongs to which COLMAP image.  Used by setup_project.py; the result is stored in project.json, all other tools ask Project.photo_path().

The photos need not lie beside the COLMAP files.  Spirula Studio writes down where it read them, and that is followed, in this order:
  1. --images DIR
  2. config.json of the run (image_dir: a name inside the dataset, or a path anywhere on the computer)
  3. .spirula-dataset.json in the dataset folder (folders.image_dir; written when Spirula built the dataset)
  4. config.json of the other runs in <dataset>/outputs
  5. <dataset>/images, then the dataset folder itself (COLMAP names such as "images/a.jpg")
The COLMAP name is a path below that folder ("cam0/0001.jpg"), so sub-folders need nothing special.  When a name is not there (folder moved, sorted
into sub-folders afterwards, other extension or case), the folders are searched and the file is taken whose path agrees with the name best, counted from
the end; other folder names on both sides are no match.  Two equally good files are never guessed between: such an image is reported and left out.

  python photos.py <project.json> [--images DIR]        check every link again, or link to photos that were moved
  python photos.py <project.json> --exposure STOPS      show OpenEXR photos brighter (exr.py); nothing is written but this number
"""
import sys, os, glob, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".jxl", ".heic", ".avif", ".exr"}
SKIP = {"outputs", "sparse", "masks", "mask", "depths", "depth", "normals", "normal", "dense", "stereo"}       # never photos, but often the same file names

def flat(name):
    """COLMAP name -> file name without folders and extension: "cam0/0001.jpg" -> "cam0__0001" """
    return os.path.splitext(name)[0].replace("\\", "/").strip("/").replace("/", "__").replace(":", "")

def read_json(p):
    try: j = json.load(open(p, encoding="utf-8-sig"))
    except (OSError, ValueError): return {}
    return j if isinstance(j, dict) else {}

def folders(datasets, config=None, given=None):
    """[(folder, where that is written)] that exist, best first.  datasets: the folder the run was trained on, then the COLMAP folder"""
    if given: return [(os.path.abspath(given), "--images")] if os.path.isdir(given) else sys.exit("--images: no such folder: " + given)
    base = []
    for d in filter(None, datasets):
        d = os.path.abspath(d); base.append(d)
        while os.path.basename(d).isdigit() or os.path.basename(d).lower() in ("sparse", "colmap"): d = os.path.dirname(d); base.append(d)      # <dataset>/sparse/0 was given
    L = []; at = lambda b, d: os.path.normpath(os.path.join(b, d))                                    # an absolute path stays what it is
    if (config or {}).get("image_dir"): L += [(at(b, config["image_dir"]), "config.json of the run") for b in base]
    for b in base:
        r = (read_json(os.path.join(b, ".spirula-dataset.json")).get("folders") or {}).get("image_dir")
        if r: L.append((at(b, r), ".spirula-dataset.json"))
    for b in base:
        for c in sorted(glob.glob(os.path.join(glob.escape(b), "outputs", "*", "config.json")), key=os.path.getmtime, reverse=True):
            d = read_json(c).get("image_dir")
            if d: L.append((at(b, d), os.path.relpath(c, b)))
    L += [(at(b, "images"), "default") for b in base] + [(b, "dataset folder") for b in base]; out, seen = [], set()
    for d, why in L:
        k = os.path.normcase(d)
        if k not in seen and os.path.isdir(d): seen.add(k); out.append((d, why))
    return out

def _parts(p): return [q.lower() for q in p.replace("\\", "/").split("/") if q not in ("", ".")]
def _index(top):
    """stem of the file name -> [path] of the photos below a folder"""
    I = {}
    for d, sub, files in os.walk(top):
        sub[:] = [s for s in sub if s.lower() not in SKIP and not s.startswith(".")]
        for f in files:
            s, e = os.path.splitext(f)
            if e.lower() in EXT: I.setdefault(s.lower(), []).append(os.path.join(d, f))
    return I

def _score(name, path):
    """how many folders agree, counted from the end; then whether the extension agrees"""
    a, b = _parts(name), _parts(path); n = 0
    while n + 1 < min(len(a), len(b)) and a[-2 - n] == b[-2 - n]: n += 1
    return n, a[-1] == b[-1]

def link(names, dirs):
    """-> (main folder, {name: path} for the images that are not simply <main folder>/<name>, [names without a file], [names with several equal files])"""
    names = list(names); D = [d for d, _ in dirs]
    if not D: return None, {}, names, []
    has = {d: {n for n in names if os.path.isfile(os.path.join(d, n))} for d in D}
    main = next((d for d in D if 2 * len(has[d]) >= len(names)), None) or max(D, key=lambda d: len(has[d]))
    extra, lost, twice, I = {}, [], [], {}
    for n in names:
        if n in has[main]: continue
        p = next((os.path.join(d, n) for d in D if n in has[d]), None)
        for d in D if p is None else ():
            if d not in I: I[d] = _index(d)
            c = I[d].get(os.path.splitext(_parts(n)[-1])[0], []); c = [q for q in c if _score(n, q)[0] or len(_parts(n)) == 1 or len(_parts(os.path.relpath(q, d))) == 1]       # cam1/0001 is not cam0/0001
            best = max((_score(n, q) for q in c), default=None); c = [q for q in c if _score(n, q) == best]
            if len(c) > 1: twice.append(n)
            if c: p = c[0]; break
        if p is None: lost.append(n)
        elif n not in twice[-1:]: extra[n] = os.path.normpath(p)
    used = {}
    for n, p in extra.items(): used.setdefault(os.path.normcase(p), []).append(n)
    taken = {os.path.normcase(os.path.join(main, n)) for n in has[main]}
    for p, L in used.items():                                                                         # one file cannot be two images
        if len(L) > 1 or p in taken: twice += L; [extra.pop(n) for n in L]
    return main, extra, lost, twice

def report(names, dirs, main, extra, lost, twice):
    if main is None: print("photos: no folder found -> give --images DIR"); return
    n = len(list(names)); print("photos: %d of %d found | %s (%s)%s" % (n - len(lost) - len(twice), n, main, next(w for d, w in dirs if d == main), ", %d of them elsewhere" % len(extra) if extra else ""))
    for what, L in (("no file", lost), ("several files fit equally well", twice)):
        if L: print("  WARNING: %s for %d images (%s%s) -> give --images DIR" % (what, len(L), ", ".join(L[:3]), ", ..." if len(L) > 3 else ""))

def main():
    from project import Project
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("project"); ap.add_argument("--images"); ap.add_argument("--exposure", type=float); a = ap.parse_args(); P = Project(a.project); ns = P.names()
    if a.exposure is not None: import exr; P.cfg["exr"] = dict(P.exr, stops=a.exposure); P.save(); exr.check([P.photo_path(n) for n in ns], P.cfg["exr"]); print("wrote", P.path); return
    if P.cfg.get("lens"): sys.exit("the photos of this project were straightened from other files: run setup_project.py again with --images DIR")
    if a.images:
        dirs = [(os.path.abspath(a.images), "--images")]; r = link(ns, dirs); report(ns, dirs, *r)
        if len(r[2]) + len(r[3]) == len(ns): sys.exit("nothing changed")
        P.cfg.update(images_dir=r[0], photo_files=r[1]); P.save(); print("wrote", P.path); return
    lost = [n for n in ns if not os.path.isfile(P.photo_path(n))]; print("photos: %d of %d are there" % (len(ns) - len(lost), len(ns))); [print("  missing:", n, "->", P.photo_path(n)) for n in lost[:10]]

if __name__ == "__main__": main()
