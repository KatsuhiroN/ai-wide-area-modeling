r"""Point clouds in the model frame (metres, Z up) for analysis and for Blender (diff checks, reference display).

usage: python export_points.py <project.json> sfm  [--box x0,y0,z0,x1,y1,z1] [--max N] [--name sfm]
       python export_points.py <project.json> 3dgs [--ply other.ply] [--min-opacity 0.5] [--max-scale 0.3]
                               [--box ...] [--max N] [--name gs]
       python export_points.py <project.json> dense [--ply other.ply] [--box ...] [--name dense]
sfm, 3dgs: writes <project_dir>\points_<name>.npz (xyz float32 metres, rgb uint8) and, if the Blender shared folder is set,
points_<name>.npy (N x 6 float32: xyz, rgb/255) there for bl_point_diff.py / bl_points.py.

dense: writes <project_dir>\<name>_xyz.npy / _rgb.npy / _idx.npz, all points, ready for cloud_slice.py and cloud_model.py.

dense: the dense cloud of Spirula Studio (`spirula dense`), the newest one in <dataset>/dense. Surfaces for measuring; it has no normals.
       Run it again after --rescale. For a project straightened with up_drift.py the points are straightened too.
sfm  : COLMAP points3D - triangulated, no floaters, but sparse and empty on smooth / textureless surfaces.
3dgs : Gaussian centres of the Spirula Studio run in project.json (packed and Y-up files are converted first). Dense, but full of
       floaters: filter by opacity and size (--min-opacity, --max-scale in metres), and still distrust anything
       not seen from the ground-level cameras (above, behind objects).
"""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from project import Project
import colmap_io

ap = argparse.ArgumentParser(); ap.add_argument("project"); ap.add_argument("src", choices=["sfm", "3dgs", "dense"])
ap.add_argument("--box"); ap.add_argument("--max", type=int); ap.add_argument("--name")
ap.add_argument("--ply")
ap.add_argument("--min-opacity", type=float, default=0.5); ap.add_argument("--max-scale", type=float, default=0.3)
a = ap.parse_args(); P = Project(a.project); name = a.name or {"3dgs": "gs"}.get(a.src, a.src)

def dense():
    """in parts, because these clouds reach 10^8 points"""
    from spirula import Splat, newest_dense
    import cloud_slice
    Q, flat = P, None; st = P.cfg.get("straightened")
    if st:                                                                      # the cloud belongs to the frame before up_drift.py
        from up_drift import Surface
        if not os.path.exists(st["source"]): sys.exit("the project before straightening is needed: " + st["source"])
        Q = Project(st["source"]); flat = Surface(**st["surface"]).flat
    run = Q.splat.get("path"); ds = Splat(run).dataset if run and os.path.exists(run) else None
    ply = a.ply or newest_dense(ds, Q.cfg["sfm_dir"]) or sys.exit("no dense cloud in %s: make one in Spirula Studio (spirula dense <dataset>), or give --ply" % os.path.join(ds or Q.cfg["sfm_dir"], "dense"))
    n, parts = colmap_io.ply_chunks(ply); out = os.path.join(P.dir, name); b = [float(v) for v in a.box.split(",")] if a.box else None; m = 0; see = []
    print("dense cloud: %s  %d points" % (ply, n))
    for k in ("xyz", "rgb", "nrm", "rng"):                                      # an older cloud of this name may have had normals
        if os.path.exists("%s_%s.npy" % (out, k)): os.remove("%s_%s.npy" % (out, k))
    if os.path.exists(out + "_idx.npz"): os.remove(out + "_idx.npz")
    with open(out + "_xyz.tmp", "wb") as fx, open(out + "_rgb.tmp", "wb") as fc:
        for X, C in parts:
            see.append(X[:: max(1, n // 200000)]); X = Q.to_model(X); C = np.full((len(X), 3), 200, np.uint8) if C is None else C
            if flat: X = P.to_model(flat(X)[0])
            if b: k = np.all((X >= b[:3]) & (X <= b[3:]), axis=1); X, C = X[k], C[k]
            fx.write(X.astype("<f4").tobytes()); fc.write(C.tobytes()); m += len(X)
    if m:
        for k, t in (("xyz", "<f4"), ("rgb", "u1")):
            s = np.memmap("%s_%s.tmp" % (out, k), t, "r", shape=(m, 3)); np.save("%s_%s.npy" % (out, k), s); del s
    for k in ("xyz", "rgb"): os.remove("%s_%s.tmp" % (out, k))
    if not m: sys.exit("no points in this box")
    (a0, a1, a2), (b0, b1, b2) = (np.percentile(v, [10, 50, 90], axis=0) for v in (np.concatenate(see), Q.points_raw()["xyz"]))
    size = np.linalg.norm(b2 - b0); off = np.linalg.norm(a1 - b1) / size; ratio = np.linalg.norm(a2 - a0) / size
    print("dense vs COLMAP points: centres %.2f of the scene size apart, size ratio %.2f" % (off, ratio))
    if off > 0.5 or not 0.33 < ratio < 3: print("  WARNING: the dense cloud does not lie on the COLMAP points -> made before the poses were solved again, or another dataset; check before use")
    cloud_slice.index(out); X = np.load(out + "_xyz.npy", mmap_mode="r")
    print("%d points -> %s_xyz.npy  bbox (m) %s .. %s" % (m, out, X.min(0).round(1).tolist(), X.max(0).round(1).tolist()))

if a.src == "dense":
    if a.max: ap.error("--max is for sfm and 3dgs; thin a dense cloud with cloud_model.py voxels")
    dense(); sys.exit()
a.max = a.max or 2000000

if a.src == "sfm":
    d = P.points_raw(); X, C = P.to_model(d["xyz"]), d["rgb"]
else:
    from spirula import export_plain, is_plain
    ply = a.ply or P.splat.get("ply") or sys.exit("no splats: give --ply, or run setup_project.py with --splat")
    if not is_plain(ply): ply = export_plain(ply, os.path.join(P.dir, "model_sh0.ply"), P.splat.get("exe"))
    g = colmap_io.read_ply(ply)
    X, C = P.to_model(P.ply_to_raw(g["xyz"])), g["rgb"]
    keep = np.ones(len(X), bool)
    if "opacity" in g: keep &= 1 / (1 + np.exp(-g["opacity"])) >= a.min_opacity
    if "scale_0" in g:
        smax = np.exp(np.max(np.c_[g["scale_0"], g["scale_1"], g["scale_2"]], axis=1)) * P.S / P.sp
        keep &= smax <= a.max_scale
    print("3DGS: %d gaussians, %d after opacity >= %.2f and size <= %.2f m" % (len(X), keep.sum(), a.min_opacity, a.max_scale))
    X, C = X[keep], C[keep]
if a.box:
    b = [float(v) for v in a.box.split(",")]; m = np.all((X >= b[:3]) & (X <= b[3:]), axis=1); X, C = X[m], C[m]
if len(X) > a.max:
    i = np.random.default_rng(0).choice(len(X), a.max, replace=False); X, C = X[i], C[i]
np.savez_compressed(os.path.join(P.dir, "points_%s.npz" % name), xyz=X.astype(np.float32), rgb=C)
sh = P.cfg.get("shared_dir")
if sh and os.path.isdir(sh):
    np.save(os.path.join(sh, "points_%s.npy" % name), np.c_[X, C / 255.0].astype(np.float32))
print("%d points -> points_%s  bbox (m) %s .. %s" % (len(X), name, X.min(0).round(1).tolist(), X.max(0).round(1).tolist()))
