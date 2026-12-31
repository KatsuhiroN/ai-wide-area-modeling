r"""Lenses of COLMAP: distorted, fisheye and 360 degree photos -> ordinary pinhole photos with exact poses.  Needs OpenCV (cv2).

Spirula Studio trains on such photos as they are; Blender's camera and the tools here want straight lines.  setup_project.py calls this by itself:
  - a lens up to 120 degrees     -> one straightened photo of the same name, the same focal length, cut so that no edge is empty
  - wider (fisheye, 360 degrees) -> up to six faces of 90 degrees, <name>_front / _right / _back / _left / _top / _bottom (the names pano_cam.py reads);
                                    a face is cut to the part the lens saw and left out when that is less than a tenth
  - photos without distortion    -> used where they are, not copied
Written to <project_dir>/pinhole: images/, sparse/0/ (COLMAP text), lens.json.  A second run only makes what is missing; other lens numbers: all again.

  from lens import forward
  uv, ok = forward(cam, X)     # directions in camera axes (x right, y down, z forward) -> pixels of the ORIGINAL photo; ok = the lens can see it
"""
import os, json, shutil, functools, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
import colmap_io as ci
FACES = dict(front=(0, 0), right=(90, 0), back=(180, 0), left=(270, 0), top=(0, 90), bottom=(0, -90))                 # turn to the right, tilt up
FISH = {"SIMPLE_FISHEYE", "FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "OPENCV_FISHEYE", "THIN_PRISM_FISHEYE", "RAD_TAN_THIN_PRISM_FISHEYE"}
WIDE = 60.0                                                                                                      # degrees from the axis: more needs faces

def is_pinhole(cam):
    """no distortion, or less than a third of a pixel anywhere on the edge of the photo"""
    m = cam["model"]
    if m in ("SIMPLE_PINHOLE", "PINHOLE"): return True
    if m == "EQUIRECTANGULAR" or m in FISH: return False
    fx, fy, cx, cy = ci.intrinsics(cam); w, h = cam["width"], cam["height"]; s = np.linspace(0, 1, 101); o = s * 0
    p = np.concatenate([np.stack(q, -1) for q in ((s * w, o), (s * w, o + h), (o, s * h), (o + w, s * h))])
    with np.errstate(invalid="ignore"): d = np.abs(_map(cam, np.c_[(p[:, 0] - cx) / fx, (p[:, 1] - cy) / fy, np.ones(len(p))]) - p).max()
    return bool(d < 1 / 3)

def _map(cam, X):
    """the formulas of COLMAP (sensor/models.h)"""
    X = np.asarray(X, float); x, y, z = X[..., 0], X[..., 1], X[..., 2]; m, k = cam["model"], ci.extra(cam); fx, fy, cx, cy = ci.intrinsics(cam); rho = np.hypot(x, y)
    if m == "EQUIRECTANGULAR": return np.stack([(np.arctan2(x, z) / (2 * np.pi) + .5) * cam["width"], (np.arctan2(y, np.hypot(x, z)) / np.pi + .5) * cam["height"]], -1)
    if m == "EUCM": q = k[0] * np.sqrt(k[1] * rho ** 2 + z ** 2) + (1 - k[0]) * z; q = np.where(q > 1e-9, q, np.nan); u, v = x / q, y / q
    elif m in ("SIMPLE_DIVISION", "DIVISION"): q = z ** 2 - 4 * k[0] * rho ** 2; g = 2 / (z + np.sqrt(np.where(q >= 0, q, np.nan))); u, v = x * g, y * g
    else:
        if m in FISH: g = np.where(rho > 1e-12, np.arctan2(rho, z) / np.maximum(rho, 1e-12), 1 / np.where(np.abs(z) > 1e-12, np.abs(z), 1)); u, v = x * g, y * g
        else: q = np.where(z > 1e-9, z, np.nan); u, v = x / q, y / q
        r2 = u * u + v * v; tx = ty = 0.0; f = 1.0
        if m in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"): f = 1 + k[0] * r2
        elif m in ("RADIAL", "RADIAL_FISHEYE"): f = 1 + r2 * (k[0] + r2 * k[1])
        elif m == "OPENCV_FISHEYE": f = 1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3])))
        elif m == "FOV": r = np.sqrt(r2); w = k[0]; f = np.where(r > 1e-9, np.arctan(2 * r * np.tan(w / 2)) / np.maximum(r * w, 1e-12), 2 * np.tan(w / 2) / w) if abs(w) > 1e-9 else 1.0
        elif m in ("OPENCV", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            k1, k2, p1, p2 = k[:4]; f = 1 + r2 * (k1 + r2 * k2)
            if m == "FULL_OPENCV": f = (f + k[4] * r2 ** 3) / (1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])))
            if m == "THIN_PRISM_FISHEYE": f = f + r2 ** 3 * (k[4] + r2 * k[5]); tx, ty = k[6] * r2, k[7] * r2
            tx = tx + 2 * p1 * u * v + p2 * (r2 + 2 * u * u); ty = ty + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
        elif m == "RAD_TAN_THIN_PRISM_FISHEYE":
            f = 1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * (k[4] + r2 * k[5]))))); u, v = u * f, v * f; f = 1.0; r2 = u * u + v * v
            q = 2 * (u * k[6] + v * k[7]); tx = u * q + k[6] * r2 + r2 * (k[8] + r2 * k[9]); ty = v * q + k[7] * r2 + r2 * (k[10] + r2 * k[11])
        elif m not in ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_FISHEYE", "FISHEYE"): raise SystemExit("camera model %s is not known here" % m)
        u, v = u * f + tx, v * f + ty
    return np.stack([fx * u + cx, fy * v + cy], -1)

@functools.lru_cache(maxsize=None)
def _limit(key):
    """angle from the axis up to which the picture still grows outwards: beyond it the polynomial folds back and means nothing"""
    cam = dict(model=key[0], width=key[1], height=key[2], params=list(key[3]))
    if cam["model"] == "EQUIRECTANGULAR": return np.pi + 1
    t = np.radians(np.arange(0, 180, .1)); a = np.radians(np.arange(0, 360, 15))[:, None]; X = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t) * np.ones_like(a)], -1)
    with np.errstate(invalid="ignore", over="ignore"): r = np.linalg.norm(_map(cam, X) - _map(cam, [[0, 0, 1.]]), axis=-1); bad = ~(np.diff(r, axis=1) > 0)
    return float(t[np.where(bad.any(1), bad.argmax(1), len(t) - 1).min()])

def forward(cam, X):
    X = np.asarray(X, float); t = np.arctan2(np.hypot(X[..., 0], X[..., 1]), X[..., 2]); lim = _limit((cam["model"], cam["width"], cam["height"], tuple(cam["params"])))
    with np.errstate(invalid="ignore", over="ignore"): uv = _map(cam, X); e = 1e-6; ok = (t <= lim) & (uv[..., 0] >= -e) & (uv[..., 1] >= -e) & (uv[..., 0] <= cam["width"] + e) & (uv[..., 1] <= cam["height"] + e)
    return uv, ok

def turn(face):
    """columns = axes of the face (x right, y down, z forward) in the axes of the photo"""
    a, e = np.radians(FACES[face]); f = np.array([np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)]); r = np.array([np.cos(a), 0, -np.sin(a)]); return np.stack([r, np.cross(f, r), f], 1)

def plan(cam):
    """pinhole cameras that together show what the lens sees: [(face or None, axes 3x3, camera dict)]"""
    if is_pinhole(cam): return []
    fx, fy, *_ = ci.intrinsics(cam); wide = True
    if cam["model"] != "EQUIRECTANGULAR":
        t = np.radians(np.arange(0, 180, .1)); reach = []
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ok = forward(cam, np.stack([np.sin(t) * d[0], np.sin(t) * d[1], np.cos(t)], -1))[1]; reach.append(t[(len(t) if ok.all() else ok.argmin()) - 1])
        wide = np.degrees(max(reach)) > WIDE
    g = 1e-3; e = np.array([[0, 0, 1.], [g, 0, 1], [0, g, 1]]); c = _map(cam, e); fx, fy = float(np.linalg.norm(c[1] - c[0]) / g), float(np.linalg.norm(c[2] - c[0]) / g)        # pixels per radian in the middle
    if not wide:
        E = np.tan(reach); s = np.linspace(-1, 1, 401); lo, hi = 0.0, 1.0
        def full(k):
            x0, x1, y0, y1 = -E[1] * k, E[0] * k, -E[3] * k, E[2] * k; x, y = x0 + (s + 1) / 2 * (x1 - x0), y0 + (s + 1) / 2 * (y1 - y0); o = np.ones_like(s)
            return forward(cam, np.concatenate([np.stack(p, -1) for p in ((x, o * y0, o), (x, o * y1, o), (o * x0, y, o), (o * x1, y, o))]))[1].all()
        for _ in range(30): m = (lo + hi) / 2; lo, hi = (m, hi) if full(m) else (lo, m)
        k = 1.0 if full(1.0) else lo; x0, y0 = np.ceil(-E[1] * k * fx + 1e-6), np.ceil(-E[3] * k * fy + 1e-6); w, h = int(np.floor(E[0] * k * fx - x0)), int(np.floor(E[2] * k * fy - y0))
        return [(None, np.eye(3), dict(model="PINHOLE", width=w, height=h, params=[fx, fy, float(-x0), float(-y0)]))]
    f = max(fx, fy); n = 2 * int(np.ceil(f)); q = (np.arange(200) + .5) / 200 * n; U, V = np.meshgrid(q, q); out = []
    for face in FACES:
        R = turn(face); ok = forward(cam, np.stack([(U - n / 2) / f, (V - n / 2) / f, np.ones_like(U)], -1) @ R.T)[1]
        if ok.mean() < .1: continue
        i, j = np.nonzero(ok.any(1))[0], np.nonzero(ok.any(0))[0]; s = n / 200; x0, x1, y0, y1 = int(max(0, (j[0] - 1) * s)), int(min(n, (j[-1] + 2) * s)), int(max(0, (i[0] - 1) * s)), int(min(n, (i[-1] + 2) * s))
        out.append((face, R, dict(model="PINHOLE", width=x1 - x0, height=y1 - y0, params=[f, f, n / 2 - x0, n / 2 - y0])))
    return out

def maps(cam, R, c, size):
    """for cv2.remap: where each pixel of pinhole camera c lies in the photo of that size (pixel centres at integers)"""
    fx, fy, cx, cy = c["params"]; U, V = np.meshgrid((np.arange(c["width"]) + .5 - cx) / fx, (np.arange(c["height"]) + .5 - cy) / fy); uv, ok = forward(cam, np.stack([U, V, np.ones_like(U)], -1) @ R.T)
    uv = np.where(ok[..., None], uv * [size[0] / cam["width"], size[1] / cam["height"]] - .5, -9.0).astype(np.float32); return uv[..., 0], uv[..., 1], ok

def pinhole(cams, imgs, photo_path, sparse, out, workers=None):
    """photos and COLMAP files of the pinhole version in <out> (OpenEXR photos stay OpenEXR, with all their brightness).  -> {image name: path} of all its photos, or None if nothing is distorted"""
    plans = {k: plan(c) for k, c in cams.items() if k in {i["camera_id"] for i in imgs.values()}}
    if not any(plans.values()): return None
    try: import cv2
    except ImportError: raise SystemExit("the photos have a distorted, fisheye or 360 degree lens: straightening them needs OpenCV (pip install opencv-python)")
    import exr
    raw = any(exr.is_exr(photo_path(n)) for n in imgs); raw and exr.need()
    sd, idir = os.path.join(out, "sparse", "0"), os.path.join(out, "images"); os.makedirs(sd, exist_ok=True); stamp = os.path.join(out, "lens.json")
    now = {str(k): [c["model"], c["width"], c["height"], list(c["params"])] for k, c in cams.items()}
    try: same = json.load(open(stamp, encoding="utf-8")) == now
    except (OSError, ValueError): same = False
    if not same:
        if os.path.exists(stamp): shutil.rmtree(idir, ignore_errors=True)                             # made by an earlier run with other lens numbers
        elif os.path.isdir(idir) and os.listdir(idir): raise SystemExit("%s was not made by this script: move it away first" % idir)
        json.dump(now, open(stamp, "w", encoding="utf-8"))
    C, I, files, jobs, cid = {}, [], {}, [], {}
    for k, pl in plans.items():
        for face, R, c in pl or [(None, np.eye(3), dict(cams[k], model="PINHOLE", params=list(ci.intrinsics(cams[k]))))]: cid[k, face] = len(C) + 1; C[len(C) + 1] = c
    for n in sorted(imgs):
        im = imgs[n]; k = im["camera_id"]; src = photo_path(n); Q = ci.rotation(im); t = np.asarray(im["t"], float); s, e = os.path.splitext(n)
        for face, R, c in plans[k] or [(None, np.eye(3), None)]:
            m = n if face is None else "%s_%s%s" % (s, face, e); I.append((R.T @ Q, R.T @ t, cid[k, face], m))
            files[m] = src if c is None else os.path.join(idir, *m.replace("\\", "/").split("/"))
            if c is not None and src and os.path.isfile(src) and not (same and os.path.exists(files[m]) and os.path.getmtime(files[m]) >= os.path.getmtime(src)): jobs.append((k, face, R, c, src, files[m]))
    if len(files) != len(I): raise SystemExit("two photos would get the same name when they are cut into faces")
    lock, lut, order, sizes = threading.Lock(), {}, [], {}
    def table(k, face, R, c, size):
        with lock:                                                                                    # large tables: keep a dozen
            if (k, face, size) not in lut:
                if len(order) >= 12: lut.pop(order.pop(0))
                lut[k, face, size] = maps(cams[k], R, c, size); order.append((k, face, size))
            return lut[k, face, size]
    def work(L):
        hdr = exr.is_exr(L[0][4])
        try: a, prim = exr.load(L[0][4]) if hdr else (exr.imread(L[0][4], turn=False), None)                         # COLMAP does not turn photos by their EXIF either
        except ValueError as x: return "%s (%s)" % (L[0][4], x)
        if a is None: return L[0][4]
        if hdr: a = np.clip(np.nan_to_num(a, nan=0.0, posinf=65504.0), 0, 65504) ** np.float32(1 / 2.2)                # like display values: no dark rings around lamps
        for k, face, R, c, src, dst in L:
            u, v, ok = table(k, face, R, c, a.shape[1::-1]); b = cv2.remap(a, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP if cams[k]["model"] == "EQUIRECTANGULAR" else cv2.BORDER_REPLICATE); b[~ok] = 0
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if hdr: exr.save(dst + ".part.exr", np.maximum(b, 0) ** np.float32(2.2), prim); os.replace(dst + ".part.exr", dst); continue
            e = os.path.splitext(dst)[1]; q, z = cv2.imencode(e, b, [cv2.IMWRITE_JPEG_QUALITY, 96] if e.lower() in (".jpg", ".jpeg") else [])
            with open(dst + ".part", "wb") as f: f.write(z.tobytes())
            os.replace(dst + ".part", dst)
    by = {}
    for j in jobs: by.setdefault(j[4], []).append(j)
    bad = []; print("straightening %d photos -> %d pictures in %s" % (len(by), len(jobs), idir), flush=True)
    with ThreadPoolExecutor(workers or min(4 if raw else 8, os.cpu_count() or 1)) as ex:
        for i, r in enumerate(ex.map(work, by.values()), 1):
            if r: bad.append(r)
            if i % 200 == 0: print("  %d / %d" % (i, len(by)), flush=True)
    if bad: print("  WARNING: %d photos cannot be read: %s" % (len(bad), ", ".join(bad[:3])))
    from spirula import quat
    with open(os.path.join(sd, "cameras.txt"), "w", encoding="utf-8") as f: f.writelines("%d PINHOLE %d %d %s\n" % (k, c["width"], c["height"], " ".join("%.12g" % v for v in c["params"])) for k, c in C.items())
    with open(os.path.join(sd, "images.txt"), "w", encoding="utf-8") as f: f.writelines("%d %s %s %d %s\n\n" % (i, " ".join("%.12g" % v for v in quat(R)), " ".join("%.12g" % v for v in t), k, n) for i, (R, t, k, n) in enumerate(I, 1))
    for e in (".bin", ".txt", ".ply"):
        p = os.path.join(sparse, "points3D" + e); q = os.path.join(sd, "points3D" + e)
        if os.path.exists(p): shutil.copyfile(p, q)
        elif os.path.exists(q): os.remove(q)
    return files
