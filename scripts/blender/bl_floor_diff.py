r"""Heights of floors, steps, kerbs and terraces: model against point cloud, as a plan. Finds the step that is one tread too far back, the floor
that is 30 cm too high, the terrace that was levelled away. bl_point_diff.py measures distances to the nearest face and passes over these:
a point on a wrong step is still close to SOME face.

    FLOORDIFF = {"points": r"...\points.npy", "box": [x0, y0, x1, y1], "z": [zlow, ztop], "step": 0.05, "tol": 0.04, "out": r"...\floor"}
    p = SH + r"\bl_floor_diff.py"; exec(compile(open(p, encoding="utf-8").read(), p, "exec"), globals())
or in the background:  blender -b --factory-startup scene.blend -P bl_bg.py -- bl_floor_diff.py FLOORDIFF @cfg.json

points: (N, 3 or more) npy in the model frame (export_points.py) or an npz with "xyz". A cell counts when its points lie in ONE level layer
(half of a table edge, a bush or a step edge do not), so a dense cloud is needed: about 5 points per cell; raise "step" for a sparse one.
Rays go down from "reach" (0.6 m) above the cloud, so roofs and lintels above are not in the way.
"skip": regular expression of object names left out (scattered leaves, grass, helpers). They are hidden for the test and put back.
        A big "(hole)" where a floor surely exists: the expression caught the floor too ("moss" also matches a mossy paving).
result: share of cells within tol, the median difference per object, patches (object, area, middle, difference: + = model too high), holes
        (floor in the cloud, nothing in the model). With "out": <out>.png (blue = model too low, red = too high, black = hole, white = fits,
        grey = not measured; +y up) and <out>.npz (cloud, model, x0, y0, step)
Leaves lie on real floors: a cloud 1-3 cm above the paving everywhere is litter, not an error. Look for patches with straight edges.
"""
import bpy, re, os, numpy as np
from mathutils import Vector
cfg = globals()["FLOORDIFF"]; x0, y0, x1, y1 = [float(v) for v in cfg["box"]]; zl, zt = [float(v) for v in cfg["z"]]; st, tol, reach = float(cfg.get("step", .05)), float(cfg.get("tol", .04)), float(cfg.get("reach", .6))
nx, ny = int(round((x1 - x0) / st)), int(round((y1 - y0) / st)); A = np.load(cfg["points"], mmap_mode="r"); A = A["xyz"] if hasattr(A, "files") else A; parts = []
for i in range(0, len(A), 4000000):
    a = np.asarray(A[i:i + 4000000, :3], np.float64); parts.append(a[(a[:, 0] >= x0) & (a[:, 0] < x0 + nx * st) & (a[:, 1] >= y0) & (a[:, 1] < y0 + ny * st) & (a[:, 2] >= zl) & (a[:, 2] <= zt)])
P = np.concatenate(parts)
if len(P) < 50: raise RuntimeError("%d points of the cloud in the box: wrong frame, box or heights?" % len(P))
key = np.minimum(((P[:, 1] - y0) / st).astype(int), ny - 1) * nx + np.minimum(((P[:, 0] - x0) / st).astype(int), nx - 1); o = np.lexsort((P[:, 2], key)); key, z = key[o], P[o, 2]; u, s, c = np.unique(key, return_index=True, return_counts=True)
C = np.full(nx * ny, np.nan); ok = (c >= int(cfg.get("min_points", 5))) & (z[s + (c * 9) // 10] - z[s + c // 10] < cfg.get("layer", .05)); C[u[ok]] = z[(s + c // 2)[ok]]; C = C.reshape(ny, nx)
sc = bpy.context.scene; skip = re.compile(cfg["skip"], re.I) if cfg.get("skip") else None; hid = [ob for ob in sc.objects if skip and skip.search(ob.name) and not ob.hide_viewport]; M = np.full((ny, nx), np.nan); W = np.full((ny, nx), -1); names = []
try:
    for ob in hid: ob.hide_viewport = True
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); down = Vector((0, 0, -1))
    for j, i in np.argwhere(np.isfinite(C)):
        hit, p, _, _, ob, _ = sc.ray_cast(dg, Vector((x0 + (i + .5) * st, y0 + (j + .5) * st, C[j, i] + reach)), down, distance=reach + cfg.get("below", 1.5))
        if hit: names.append(ob.name) if ob.name not in names else None; M[j, i] = p.z; W[j, i] = names.index(ob.name)
finally:
    for ob in hid: ob.hide_viewport = False
have = np.isfinite(C); hole = have & ~np.isfinite(M); D = M - C; d = np.where(np.isfinite(D), D, 0); bad = (np.abs(d) > tol) | hole; mean3 = lambda a: sum(np.roll(np.roll(a.astype(float), q, 0), r, 1) for q in (-1, 0, 1) for r in (-1, 0, 1)) / 9; bad &= mean3(bad) > .5
seen, L = np.zeros((ny, nx), bool), []
for j, i in np.argwhere(bad):                                                                   # connected patches of the same sign
    if seen[j, i]: continue
    sg, todo, cells = (2 if hole[j, i] else np.sign(d[j, i])), [(j, i)], []; seen[j, i] = True
    while todo:
        a, b = todo.pop(); cells.append((a, b))
        for q, r in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if 0 <= q < ny and 0 <= r < nx and bad[q, r] and not seen[q, r] and (2 if hole[q, r] else np.sign(d[q, r])) == sg: seen[q, r] = True; todo.append((q, r))
    if len(cells) * st * st < cfg.get("min_area", .03): continue
    g = np.array(cells); w = W[g[:, 0], g[:, 1]]; n = "(hole)" if sg == 2 else names[np.bincount(w[w >= 0]).argmax()]; L.append(dict(object=n, m2=round(len(g) * st * st, 2), at=[round(float(x0 + (g[:, 1].mean() + .5) * st), 2), round(float(y0 + (g[:, 0].mean() + .5) * st), 2), round(float(np.nanmedian(C[g[:, 0], g[:, 1]])), 2)], diff=None if sg == 2 else round(float(np.median(d[g[:, 0], g[:, 1]])), 3), size=[round(float(np.ptp(g[:, 1]) + 1) * st, 2), round(float(np.ptp(g[:, 0]) + 1) * st, 2)]))
L.sort(key=lambda t: -t["m2"]); per = {}
for k, n in enumerate(names):
    v = D[(W == k) & np.isfinite(D)]
    if len(v) >= 20: per[n] = [round(float(np.median(v)), 3), len(v)]
result = {"cells": int(have.sum()), "measured_share": round(float(have.mean()), 2), "within_tol": round(float((np.abs(D[np.isfinite(D)]) <= tol).sum() / max(have.sum(), 1)), 3), "holes_m2": round(float(hole.sum() * st * st), 2), "median_per_object": dict(sorted(per.items(), key=lambda t: -abs(t[1][0]))[:25]), "patches": L[:int(cfg.get("list", 30))]}
if cfg.get("out"):
    out = os.path.splitext(cfg["out"])[0]; np.savez_compressed(out + ".npz", cloud=C, model=M, x0=x0, y0=y0, step=st); t = np.clip(d / (4 * tol), -1, 1)[..., None]; I = np.where(t > 0, np.array([1, 1, 1]) * (1 - t) + np.array([.8, .05, .05]) * t, np.array([1, 1, 1]) * (1 + t) - np.array([.05, .15, .85]) * t); I[~have] = .55; I[hole] = 0; k = max(1, 900 // max(nx, ny)); I = np.repeat(np.repeat(I, k, 0), k, 1); px = np.ones((I.shape[0], I.shape[1], 4), np.float32); px[..., :3] = I
    im = bpy.data.images.new("_floor", I.shape[1], I.shape[0]); im.pixels.foreach_set(px.ravel()); im.filepath_raw = out + ".png"; im.file_format = "PNG"; im.save(); bpy.data.images.remove(im); result["image"] = out + ".png"
