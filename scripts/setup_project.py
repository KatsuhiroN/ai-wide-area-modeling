r"""Create project.json from a COLMAP folder and, if there is one, the 3DGS that Spirula Studio trained on it.

usage: python setup_project.py <project_dir> [--sfm DIR] [--splat RUN_FOLDER_OR_PLY] [--up auto|cameras|ground|x,y,z]
                               [--ref view|<slot 1-5>|<image name>] [--scale M_PER_UNIT | --cam-height-m 1.6]
                               [--images PHOTO_DIR] [--shared BLENDER_SHARED_DIR] [--exe spirula.exe] [--exposure STOPS]

What it does
  1. Splats (--splat, usually <dataset>/outputs/<run>): the newest .ply, the dataset it was trained on (= --sfm if that is not given)
     and the shift and scale Spirula trained in (scene_transform.json: ply = s * R @ raw + t).  Without --splat only COLMAP is used.
  2. Checks that the splats lie where the COLMAP points are (if not: another dataset, or a model moved in the editor
     -> stop and investigate).
     Photos: found from what Spirula wrote down (config.json, .spirula-dataset.json), also in another place than the COLMAP files and
     in sub-folders, and linked to the COLMAP image names (photos.py); --images only when they were moved since.
     OpenEXR photos are read directly (exr.py, needs OpenImageIO); --exposure shows dark ones brighter in the pictures the tools make.
     Distorted, fisheye and 360 degree photos are straightened into <project_dir>/pinhole (lens.py); everything after that uses those.
  3. Up direction: mean "up" (-y) of all training cameras as a prior, refined by a RANSAC plane through sparse points
     BELOW the cameras (floor / ground / table). SfM frames are usually tilted (20 deg was seen), so never assume raw z is up.
  4. Model frame: origin on that plane under the reference camera (nearest training camera to the view the user saved last
     in Spirula with Ctrl+1 .. Ctrl+5; without one the first image), +Y = horizontal direction of that view, Z up, metres.
  5. Scale: --scale if known, otherwise camera height above the plane = --cam-height-m (default 1.6 m, handheld /
     head height). This is a guess: confirm it with known dimensions (pick3d.py measures distances) and
     update with `python setup_project.py <dir> --rescale <m_per_unit> "<reason>"`.
"""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colmap_io, photos, lens, exr

ap = argparse.ArgumentParser()
ap.add_argument("project_dir"); ap.add_argument("--sfm"); ap.add_argument("--up", default="auto"); ap.add_argument("--ref", default="view")
ap.add_argument("--scale", type=float); ap.add_argument("--cam-height-m", type=float, default=1.6); ap.add_argument("--shared", default="")
ap.add_argument("--splat"); ap.add_argument("--images"); ap.add_argument("--exe"); ap.add_argument("--exposure", type=float, default=0.0); ap.add_argument("--rescale", nargs=2, metavar=("M_PER_UNIT", "REASON"))
a = ap.parse_args()
os.makedirs(a.project_dir, exist_ok=True); PJ = os.path.join(a.project_dir, "project.json")

if a.rescale:
    from project import Project
    P = Project(PJ); P.set_scale(float(a.rescale[0]), a.rescale[1]); print("scale ->", P.S, "m/unit")
    if os.path.exists(os.path.join(P.dir, "dense_idx.npz")): print("the dense cloud still has the old scale: run  python export_points.py %s dense  again" % PJ)
    sys.exit()

def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)

# ---- 1. splats of Spirula Studio ------------------------------------------------------------------------------
splat = None; views = []
if a.splat:
    from spirula import Splat, is_plain
    splat = Splat(a.splat); views = splat.saved_views()
    print("splats: %s\n  trained on %s, ply = %.6g * R @ raw + %s, %d saved views" % (splat.ply, splat.dataset or "unknown", splat.scale, splat.t.round(4).tolist(), len(views)))
    if not splat.has_transform: print("  WARNING: no scene_transform.json beside the splats -> taken as COLMAP coordinates")

sfm = a.sfm or (splat.sfm if splat else None)
if not sfm: sys.exit("give --sfm (COLMAP folder)" + (": the run does not name a dataset that exists here" if splat else " or --splat (run folder of Spirula Studio)"))
sparse = colmap_io.find_sparse(sfm)
cams, imgs, _ = colmap_io.read_model(sparse, with_points=False)
print("COLMAP: %s  %d images, %d camera models" % (sparse, len(imgs), len(cams)))
dirs = photos.folders([splat.dataset if splat else None, sfm], splat.config if splat else None, a.images); found = photos.link(imgs, dirs); photos.report(imgs, dirs, *found)
images_dir, photo_files, lens_cfg = found[0] or os.path.join(sfm, "images"), found[1], None; gone = set(found[2] + found[3])
color = exr.settings(splat.config if splat else None, a.exposure); exr.check([photo_files.get(n) or os.path.join(images_dir, n) for n in imgs if n not in gone], color)
bent = sorted({cams[i["camera_id"]]["model"] for i in imgs.values() if not lens.is_pinhole(cams[i["camera_id"]])})
if bent:
    if len(gone) == len(imgs): sys.exit("the photos have a %s lens and must be straightened first, but none was found: give --images DIR" % ", ".join(bent))
    print("lens: %s" % ", ".join(bent)); out = os.path.join(os.path.abspath(a.project_dir), "pinhole")
    files = lens.pinhole(cams, imgs, lambda n: None if n in gone else photo_files.get(n) or os.path.join(images_dir, n), sparse, out)
    lens_cfg = dict(models=bent, sparse_dir=sparse, images_dir=images_dir); sparse = os.path.join(out, "sparse", "0"); images_dir = os.path.join(out, "images")
    photo_files = {n: p for n, p in files.items() if p and os.path.normpath(p) != os.path.normpath(os.path.join(images_dir, n))}; old = imgs; cams, imgs, _ = colmap_io.read_model(sparse, with_points=False)
    if a.ref in old and a.ref not in imgs: a.ref = "%s_front%s" % os.path.splitext(a.ref)
names = sorted(imgs); C = np.array([colmap_io.cam_center(imgs[n]) for n in names])
D = np.array([colmap_io.cam_axes(imgs[n])[1] for n in names])          # camera "down"

pts = colmap_io.read_points(sparse)["xyz"]

# ---- 2. consistency splats <-> COLMAP --------------------------------------------------------------------------
if splat and is_plain(splat.ply):
    X = splat.to_raw(colmap_io.read_ply(splat.ply, fields=())["xyz"]); X = X[:: max(1, len(X) // 200000)]
    (a0, a1, a2), (b0, b1, b2) = (np.percentile(v, [10, 50, 90], axis=0) for v in (X, pts))
    size = np.linalg.norm(b2 - b0); off = np.linalg.norm(a1 - b1) / size; ratio = np.linalg.norm(a2 - a0) / size
    print("splats vs COLMAP points: centres %.2f of the scene size apart, size ratio %.2f" % (off, ratio))
    if off > 0.5 or not 0.33 < ratio < 3: print("  WARNING: the splats do not lie on the COLMAP points -> other dataset, or moved in the editor; check before use")

# ---- 3. up direction ------------------------------------------------------------------------------------------
prior = unit(-D.mean(0)); strength = np.linalg.norm(D.mean(0))
print("camera-up prior", prior.round(4), "consistency %.2f (1 = all cameras level)" % strength)
rng = np.random.default_rng(0)
P = pts[rng.choice(len(pts), min(len(pts), 200000), replace=False)]
up, plane_d, cam_h = prior, None, None
if a.up not in ("auto", "cameras", "ground"):
    up = unit([float(v) for v in a.up.split(",")])
elif a.up != "cameras":
    Cs = C[:: max(1, len(C) // 400)]
    # horizontal nearest camera (w.r.t. prior) for each point, in chunks
    e1 = unit(np.cross(prior, [1, 0, 0] if abs(prior[0]) < 0.9 else [0, 1, 0])); e2 = np.cross(prior, e1)
    Ph, Ch = np.c_[P @ e1, P @ e2], np.c_[Cs @ e1, Cs @ e2]
    near = np.empty(len(P), int); dist = np.empty(len(P))
    for i in range(0, len(P), 20000):
        dd = ((Ph[i:i + 20000, None, :] - Ch[None, :, :]) ** 2).sum(-1); near[i:i + 20000] = dd.argmin(1); dist[i:i + 20000] = np.sqrt(dd.min(1))
    dh = (Cs[near] - P) @ prior                                           # >0: point below its nearest camera
    step = np.median(np.linalg.norm(np.diff(C[:: max(1, len(C) // 400)], axis=0), axis=1)) + 1e-9
    ext = np.linalg.norm(C.max(0) - C.min(0)); rad = max(0.05 * ext, 5 * step)
    cand = P[(dh > 0) & (dist < rad)]
    best = (0, None)
    tau = 0.004 * ext
    if len(cand) > 300:
        for _ in range(600):
            s = cand[rng.choice(len(cand), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-12: continue
            n = unit(n); n = n if n @ prior > 0 else -n
            if n @ prior < np.cos(np.radians(30)): continue
            k = int((np.abs((cand - s[0]) @ n) < tau).sum())
            if k > best[0]: best = (k, (n, s[0] @ n))
    if best[1] is not None and best[0] > 500:
        n, d0 = best[1]; inl = cand[np.abs(cand @ n - d0) < tau]
        for it in range(3):                    # refit, tightening the band to ~15 % of the camera height
            c0 = inl.mean(0); w, V = np.linalg.eigh(np.cov((inl - c0).T)); n = unit(V[:, 0]); n = n if n @ prior > 0 else -n
            d0 = float(c0 @ n); tau = 0.15 * float(np.median(C @ n - d0))
            inl = cand[np.abs(cand @ n - d0) < tau]
        up, plane_d = n, d0
        print("ground plane: %d inliers of %d below-camera points, tilt vs camera prior %.1f deg" % (len(inl), len(cand), np.degrees(np.arccos(min(1, n @ prior)))))
    elif a.up == "ground":
        sys.exit("no ground plane found; use --up cameras or --up x,y,z")
    else:
        print("no reliable ground plane -> using the camera prior")
if plane_d is None:                                                         # ground height from the lowest points below cameras
    hp = P @ up; plane_d = float(np.percentile(hp[hp < np.median(C @ up)], 5)) if (hp < np.median(C @ up)).any() else float(hp.min())
cam_h_all = C @ up - plane_d; cam_h = float(np.median(cam_h_all))
print("camera height above ground: median %.4g units (10-90%% %.4g .. %.4g)" % (cam_h, *np.percentile(cam_h_all, [10, 90])))

# ---- 4. reference view & model frame -------------------------------------------------------------------------
view = max(views, key=lambda v: v["time"]) if a.ref == "view" and views else next((v for v in views if a.ref == str(v["slot"])), None)
if view is None and a.ref != "view" and a.ref not in imgs: sys.exit("--ref: no saved view and no image of this name: " + a.ref)
if view:
    eye, fwd = view["eye"], -view["rot"][:, 2]
    ref = names[int(np.argmin(np.linalg.norm(C - eye, axis=1)))]
else:
    ref = a.ref if a.ref in imgs else names[0]; eye = colmap_io.cam_center(imgs[ref]); fwd = colmap_io.cam_axes(imgs[ref])[2]
Cref = colmap_io.cam_center(imgs[ref])
y = fwd - (fwd @ up) * up
if np.linalg.norm(y) < 1e-3: y = np.cross(up, colmap_io.cam_axes(imgs[ref])[0])     # looking straight up/down
y = unit(y - (y @ up) * up); x = np.cross(y, up); R = np.stack([x, y, up])
origin = Cref - (Cref @ up - plane_d) * up

# ---- 5. scale -------------------------------------------------------------------------------------------------
if a.scale: S, src = a.scale, "given (--scale)"
else: S, src = a.cam_height_m / cam_h, "ASSUMED camera height %.2f m above ground (verify with known dimensions)" % a.cam_height_m

cfg = dict(sfm_dir=sfm, sparse_dir=sparse, images_dir=images_dir, photo_files=photo_files, lens=lens_cfg, exr=color, shared_dir=a.shared,
           splat=splat.cfg(a.exe) if splat else None,
           frame=dict(R=R.tolist(), origin_raw=origin.tolist(), up_raw=up.tolist(), up_method=a.up, ref_camera=ref,
                      ground_d=plane_d, note="model = S * R @ (raw - origin_raw); Z up, metres"),
           scale=dict(m_per_unit=S, source=src), camera_height_units=cam_h)
json.dump(cfg, open(PJ, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
Cm = S * (C - origin) @ R.T
print("reference camera", ref, "| scale %.4g m/unit (%s)" % (S, src))
print("cameras in model frame (m): x %.1f..%.1f  y %.1f..%.1f  z %.2f..%.2f" % (Cm[:, 0].min(), Cm[:, 0].max(), Cm[:, 1].min(), Cm[:, 1].max(), *np.percentile(Cm[:, 2], [5, 95])))
print("wrote", PJ)
from spirula import newest_dense
d = newest_dense(splat.dataset if splat else None, sfm)
print("dense cloud: %s" % ("%s  -> python export_points.py %s dense" % (d, PJ) if d else "none (Spirula Studio can make one: spirula dense <dataset>)"))
