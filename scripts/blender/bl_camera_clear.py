r"""Is anything of the model in the way where the camera really was? Every frame position is a proof that the place was empty: a face within
r of it is a misplaced wall, a branch, a grass blade or a plant from a scatter. Run after every change of plants or walls.

    CAMCLEAR = {"centres": r"...\centres.json", "r": 0.16, "skip": ["Helpers"], "examples": 4}
    p = SH + r"\bl_camera_clear.py"; exec(compile(open(p, encoding="utf-8").read(), p, "exec"), globals())
centres: {"name": [x, y, z], ...} in the model frame (python pano_cam.py P.json frames --json centres.json), or a cameras.json
result: {"cameras", "instances", "blocked": [{"object", "cameras", "examples": [[camera, distance, [x, y, z]], ...]}, ...]}
Everything that will be RENDERED is tested, instances of particle / geometry-nodes scatters included, also when it is switched off in the
viewport (the visibility flags are set for the test and put back). Collections in "skip" and objects hidden for rendering are left out.
A camera inside a big closed solid, farther than r from its faces, is not found: a completely grey comparison picture shows that.
"""
import bpy, json
from collections import defaultdict
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
cfg = globals()["CAMCLEAR"]; R_ = float(cfg.get("r", .16)); C_ = json.load(open(cfg["centres"], encoding="utf-8")) if isinstance(cfg["centres"], str) else cfg["centres"]
C_ = {c["stem"]: c["loc"] for c in C_} if isinstance(C_, list) else C_; names = list(C_); P_ = [Vector(C_[n]) for n in names]; kd = KDTree(len(P_)); [kd.insert(p, i) for i, p in enumerate(P_)]; kd.balance()
vl = bpy.context.view_layer; saved = []
def put(o, a, v):
    if getattr(o, a) != v: saved.append((o, a, getattr(o, a))); setattr(o, a, v)
def layers(l):
    yield l
    for c in l.children: yield from layers(c)
bad, n_inst, trees = defaultdict(dict), 0, {}
try:
    for l in layers(vl.layer_collection):
        if l.collection.name in cfg.get("skip", []): put(l, "exclude", True)
        elif not l.exclude: put(l, "hide_viewport", False); (put(l.collection, "hide_viewport", l.collection.hide_render) if l is not vl.layer_collection else None)
    hid = [o for o in vl.objects if o.hide_get(view_layer=vl)]; [o.hide_set(False, view_layer=vl) for o in hid]
    for o in vl.objects:
        put(o, "hide_viewport", o.hide_render)
        for m in o.modifiers: put(m, "show_viewport", m.show_render)
    vl.update(); dg = bpy.context.evaluated_depsgraph_get()
    for it in dg.object_instances:
        o = it.object
        if o.type != "MESH" or not len(o.data.polygons): continue
        n_inst += 1; M = it.matrix_world; k = o.data.as_pointer()
        if k not in trees: b = [Vector(v) for v in o.bound_box]; c = sum(b, Vector()) / 8; trees[k] = [c, max((v - c).length for v in b), None]
        c, rad, tr = trees[k]; near = kd.find_range(M @ c, rad * max(M.to_scale()) + R_)
        if not near: continue
        if tr is None: me = o.data; tr = trees[k][2] = BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
        I = M.inverted_safe(); s = max(I.to_scale())
        for p, i, _ in near:
            h = tr.find_nearest(I @ p, R_ * s)
            if h[0] is None: continue
            q = M @ h[0]; d = (q - p).length
            nm = (it.parent.original.name + " > " if it.is_instance and it.parent else "") + o.original.name
            if d < R_ and d < bad[nm].get(names[i], (9,))[0]: bad[nm][names[i]] = (round(d, 3), [round(v, 2) for v in q])
finally:
    for o, a, v in reversed(saved): setattr(o, a, v)
    [o.hide_set(True, view_layer=vl) for o in hid]; vl.update()
result = {"cameras": len(names), "instances": n_inst, "blocked": [{"object": k, "cameras": len(v), "examples": [[n, *e] for n, e in sorted(v.items(), key=lambda t: t[1][0])[:cfg.get("examples", 4)]]} for k, v in sorted(bad.items(), key=lambda t: -len(t[1])) if v]}
