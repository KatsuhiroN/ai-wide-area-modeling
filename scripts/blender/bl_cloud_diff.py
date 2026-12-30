r"""Dense cloud against the built model, fine enough to find a ceiling that is 5 cm too high.  Start it with bl_bg.py (several parts at the same time).

  python cloud_model.py voxels <prefix> v.npz x0,x1,y0,y1,z0,z1
  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_cloud_diff.py CLOUD "{\"mode\": \"dist\", \"voxels\": \"v.npz\", \"part\": \"0/4\"}"        (0/4 .. 3/4 in parallel)
  python cloud_model.py list v.npz
  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_cloud_diff.py CLOUD "{\"mode\": \"tris\", \"box\": [x0,x1,y0,y1,z0,z1], \"out\": \"tris.npz\"}"      -> python cloud_model.py section ... --tris tris.npz

dist: for every voxel the vector to the nearest surface and the material there -> v_part0.npz ...      tris: the triangles of the model inside the box.
Only what a render would show counts: hidden objects (the prototypes of instances at the origin!) are left out; modifiers are applied, scattered instances (grass, leaves) are not included
("skip": "regex" leaves out more objects, "max": .6 = largest distance looked for)."""
import bpy, os, re, numpy as np
from mathutils.bvhtree import BVHTree
_c = globals()["CLOUD"]; _sk = re.compile(_c["skip"]) if _c.get("skip") else None
def triangles(lo, hi):
    dg = bpy.context.evaluated_depsgraph_get(); V_, F_, M_, off, names = [], [], [], 0, {}
    for o in bpy.context.view_layer.objects:
        if o.type not in ("MESH", "CURVE", "SURFACE", "FONT") or o.hide_render or not o.visible_get() or (_sk and _sk.search(o.name)): continue
        e = o.evaluated_get(dg); me = e.to_mesh()
        if me is None or not me.polygons: e.to_mesh_clear(); continue
        W = np.array(o.matrix_world); V = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        if (V.max(0) >= lo).all() and (V.min(0) <= hi).all():
            me.calc_loop_triangles(); T = np.empty(len(me.loop_triangles) * 3, "i4"); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3); mi = np.empty(len(T), "i4"); me.loop_triangles.foreach_get("material_index", mi); tv = V[T]; s = ((tv.max(1) >= lo) & (tv.min(1) <= hi)).all(1)
            if s.any(): T, mi = T[s], mi[s]; u, iv = np.unique(T, return_inverse=True); V_.append(V[u]); F_.append(iv.reshape(-1, 3) + off); off += len(u); ms = [q.name if q else "-" for q in me.materials] or ["-"]; g = np.array([names.setdefault(n, len(names)) for n in ms]); M_.append(g[np.minimum(mi, len(g) - 1)])
        e.to_mesh_clear()
    if not F_: raise RuntimeError("no visible faces in this box")
    return np.concatenate(V_).astype("f4"), np.concatenate(F_), np.concatenate(M_), np.array(sorted(names, key=names.get))
if _c["mode"] == "tris":
    b = np.array(_c["box"], float); V, F, M, N = triangles(b[::2], b[1::2]); np.savez(_c["out"], T=V[F], M=M, N=N); result = {"triangles": len(F), "materials": len(N), "out": _c["out"]}
else:
    k, n = [int(v) for v in str(_c.get("part", "0/1")).split("/")]; f = _c["voxels"]; X = np.load(f)["X"]; I = np.array_split(np.argsort(X[:, 0]), n)[k]; Q = X[I]; mx = float(_c.get("max", .6)); V, F, M, N = triangles(Q.min(0) - mx, Q.max(0) + mx); B = BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True); O = np.zeros((len(Q), 4), "f4"); mt = np.full(len(Q), "-", "U40")
    for i, p in enumerate(Q.tolist()):
        c, _, j, d = B.find_nearest(p, mx)
        if c is None: O[i, 3] = mx
        else: O[i] = (c[0] - p[0], c[1] - p[1], c[2] - p[2], d); mt[i] = N[M[j]]
    np.savez(f[:-4] + "_part%d.npz" % k, I=I, O=O, M=mt); result = {"part": k, "voxels": len(Q), "triangles": len(F), "median": round(float(np.median(O[:, 3])), 4), "over 3.5 cm": round(float((O[:, 3] > .035).mean()), 3)}
