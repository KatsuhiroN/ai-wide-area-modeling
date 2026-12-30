r"""Find z-fighting candidates: faces of visible meshes that face the SAME way, lie in the same plane (within tol)
and overlap. Opposite-facing coincident faces (a box sitting on another) are not reported.

Run inside Blender:
    COPLANAR = {"skip": ["Trees", "Hedges"], "tol": 0.004, "min_overlap": 0.02, "examples": 4}
    p = SH + r"\bl_coplanar.py"; exec(compile(open(p, encoding="utf-8").read(), p, "exec"), globals())
result: {"faces_checked", "pairs": [{"a", "b", "area", "examples": [[area, normal, centre], ...]}, ...]}
Each example is the overlap rectangle's area (m^2), the shared normal and the overlap centre (world). Many hits are
hidden (inside walls, under roofs); judge from the centre/normal whether the face can be seen, then fix those by
moving one surface off the other (1 cm is enough at building scale) or by not generating the hidden duplicate.

More options (the default run is unchanged):
    "only": ["Walls", "Roofs"]   check just these collections (leave plants out: leaves are slow and do not matter)
    "exact": True                the real overlap of the triangles (the default compares bounding rectangles, which also reports sloping or
                                 L-shaped faces that only come near each other), and whether there is free space in front of it.
                                 Pairs carry "open_area" and are sorted by it; name = object/material, same object + same material is not
                                 reported. "min_area" (0.001 m2) and "tol" (0.0008 m here) are its limits, "gap" (0.05 m) the free space
"""
import bpy, numpy as np
from collections import defaultdict

cfg = globals().get("COPLANAR", {})
only = {o.name for c in cfg["only"] for o in bpy.data.collections[c].all_objects} if cfg.get("only") else None
skip = set(cfg.get("skip", [])); tol = cfg.get("tol", 0.004); mino = cfg.get("min_overlap", 0.02); nex = cfg.get("examples", 4)
dg = bpy.context.evaluated_depsgraph_get(); recs = []
for o in bpy.data.objects:
    if o.type != 'MESH' or o.name in skip or not o.visible_get() or (only is not None and o.name not in only) or cfg.get("exact"): continue
    oe = o.evaluated_get(dg); me = oe.to_mesh(); M = o.matrix_world; R = M.to_3x3()
    co = np.array([tuple(M @ v.co) for v in me.vertices])
    for f in me.polygons:
        if f.area < 0.01: continue
        n = (R @ f.normal).normalized(); vs = co[list(f.vertices)]
        recs.append((o.name, tuple(round(c, 3) for c in n), float(np.dot(tuple(n), vs[0])), vs.min(0), vs.max(0)))
    oe.to_mesh_clear()
buck = defaultdict(list)
for i, r in enumerate(recs): buck[(r[1], round(r[2] / (tol * 1.25)))].append(i)
pairs = defaultdict(list)
for ids in buck.values():
    for a in range(len(ids)):
        ra = recs[ids[a]]; ax = int(np.argmax(np.abs(ra[1])))
        for b in range(a + 1, len(ids)):
            rb = recs[ids[b]]
            if abs(ra[2] - rb[2]) > tol: continue
            lo = np.maximum(ra[3], rb[3]); hi = np.minimum(ra[4], rb[4]); ov = np.delete(hi - lo, ax)
            if ov.min() > mino:
                pairs[tuple(sorted((ra[0], rb[0])))].append((round(float(ov[0] * ov[1]), 3), ra[1], [round(float(c), 2) for c in (lo + hi) / 2]))
out = []
for k, v in sorted(pairs.items(), key=lambda t: -sum(e[0] for e in t[1])):
    out.append({"a": k[0], "b": k[1], "area": round(sum(e[0] for e in v), 2), "examples": sorted(v, key=lambda e: -e[0])[:nex]})
result = {"faces_checked": len(recs), "pairs": out[:cfg.get("max_pairs", 30)]}

def clip2(S, C):
    """area and centre of the overlap of two triangles in 2D (C counter-clockwise)"""
    for i in range(3):
        a, b = C[i], C[(i + 1) % 3]; o_, s_ = [], [(b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) for q in S]
        for j in range(len(S)):
            p, q, u, v = S[j], S[(j + 1) % len(S)], s_[j], s_[(j + 1) % len(S)]
            if u >= 0: o_.append(p)
            if (u >= 0) != (v >= 0): o_.append(p + (q - p) * u / (u - v))
        S = o_
        if len(S) < 3: return 0.0, None
    S = np.array(S); x, y = S[:, 0], S[:, 1]; return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2, S.mean(0)
if cfg.get("exact"):
    from mathutils import Vector
    tol = cfg.get("tol", .0008); mina = cfg.get("min_area", .001); gap = cfg.get("gap", .05); PT, NT, NM, names_ = [], [], [], []
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.name in skip or not o.visible_get() or (only is not None and o.name not in only): continue
        oe = o.evaluated_get(dg); me = oe.to_mesh(); me.calc_loop_triangles(); nt = len(me.loop_triangles)
        if nt:
            V = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", V); M = np.array(o.matrix_world); V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; I = np.empty(nt * 3, int); me.loop_triangles.foreach_get("vertices", I); mi = np.empty(nt, int); me.loop_triangles.foreach_get("material_index", mi)
            P = V[I.reshape(-1, 3)]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * (np.sign(np.linalg.det(M[:3, :3])) or 1); a = np.linalg.norm(n, axis=1) / 2; k = a > max(mina, 1e-9); base = len(names_); names_ += ["%s/%s" % (o.name, m.name if m else "-") for m in me.materials] or [o.name + "/-"]
            PT.append(P[k]); NT.append(n[k] / (2 * a[k, None])); NM.append(base + np.clip(mi[k], 0, len(names_) - base - 1))
        oe.to_mesh_clear()
    P, N, K = np.concatenate(PT), np.concatenate(NT), np.concatenate(NM); D = (N * P[:, 0]).sum(1); buck = defaultdict(list); found = defaultdict(dict)
    for i, (r, lo_, hi_) in enumerate(zip(map(tuple, np.round(N, 1)), np.round((D - tol) / .004), np.round((D + tol) / .004))):
        for e in {lo_, hi_}: buck[(r, e)].append(i)
    for (r, e), ids in buck.items():
        ids = np.array(ids)
        if len(np.unique(K[ids])) < 2: continue
        ax = int(np.argmax(np.abs(r))); ot = [q for q in range(3) if q != ax]; L, U = P[ids].min(1)[:, ot], P[ids].max(1)[:, ot]
        for a in range(len(ids) - 1):
            i = ids[a]; J = ids[a + 1:]
            for j in J[(K[J] != K[i]) & (U[a + 1:] - .005 > L[a]).all(1) & (L[a + 1:] + .005 < U[a]).all(1) & (N[J] @ N[i] > .9998)]:
                A_, B_ = P[i][:, ot], P[j][:, ot]; u, v = B_[1] - B_[0], B_[2] - B_[0]; ar, c = clip2(list(A_), B_ if u[0] * v[1] - u[1] * v[0] > 0 else B_[::-1]); ar /= abs(N[i][ax])
                if ar < mina: continue
                w = np.zeros(3); w[ot] = c; w[ax] = (D[i] - N[i][ot] @ c) / N[i][ax]
                if abs(w[ax] - (D[j] - N[j][ot] @ c) / N[j][ax]) > tol: continue
                free = not bpy.context.scene.ray_cast(dg, Vector(w + N[i] * .002), Vector(N[i]), distance=gap)[0]; found[tuple(sorted((names_[K[i]], names_[K[j]])))][tuple(sorted((int(i), int(j))))] = (round(float(ar), 4), free, [round(float(q), 2) for q in N[i]], [round(float(q), 2) for q in w])
    out = [{"a": k[0], "b": k[1], "area": round(sum(e[0] for e in v.values()), 3), "open_area": round(sum(e[0] for e in v.values() if e[1]), 3), "examples": [[e[0], e[2], e[3]] for e in sorted(v.values(), key=lambda e: (-e[1], -e[0]))[:nex]]} for k, v in found.items()]
    result = {"faces_checked": len(P), "pairs": sorted(out, key=lambda t: (-t["open_area"], -t["area"]))[:cfg.get("max_pairs", 30)]}
