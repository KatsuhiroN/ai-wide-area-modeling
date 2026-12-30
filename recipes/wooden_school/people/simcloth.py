"""blender -b --factory-startup -P simcloth.py -- ids=0,1  : drapes the garments of the characters of people.CAST from the rest pose into their working pose
-> work/cloth/<id>.npz (final vertices of every part, in the body frame)"""
import bpy, sys, os, time, struct, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as h, garments as G, people as PP
OUT = os.path.join(h.HERE, "work", "cloth"); os.makedirs(OUT, exist_ok=True)
def pc2(path, X): open(path, "wb").write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, X.shape[1], 0.0, 1.0, X.shape[0]) + X.astype("<f4").tobytes())
def ob(n, P, F): me = bpy.data.meshes.new(n); me.from_pydata(np.asarray(P).tolist(), [], np.asarray(F).tolist()); o = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(o); return o
def cache(o, path): m = o.modifiers.new("mc", "MESH_CACHE"); m.cache_format = "PC2"; m.filepath = path; m.frame_start = 1; m.time_mode = "FRAME"; m.play_mode = "SCENE"; m.interpolation = "LINEAR"; return m
REC = "rec=1" in sys.argv                                                    # rec=1: keep every frame (for the film) in anim_<id>_<pose>.npz, the final drape is not touched
def run(key, NF=44, SET=26):
    cid, pose = key.split("_")
    S = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; c = PP.Char(cid, pose); B = c.B; end = NF + SET; S.frame_start, S.frame_end = 1, end; tm = os.path.join(OUT, "tmp%s_" % key)
    rigs = []
    for i in range(end): t = min(i / (NF - 1), 1); t = t * t * (3 - 2 * t); rigs.append(PP.between(c, t))
    col = ob("body", B.T, G.TF - G.TI[0]); X = np.stack([r.skin(B.T - B.N * .001, B.W) for r in rigs]); pc2(tm + "body.pc2", X); cache(col, tm + "body.pc2"); m = col.modifiers.new("col", "COLLISION"); col.collision.thickness_outer = .003; col.collision.thickness_inner = .02; col.collision.cloth_friction = 12
    if c.seated:                                                             # the bench rises into its place under the pupil
        zs = c.seat; bw = .6 if c.child else .17; b = ob("bench", [[x, y, z] for z in (-.05, 0) for x, y in ((-bw, -.13), (bw, -.13), (bw, .13), (-bw, .13))], [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]); b.modifiers.new("col", "COLLISION"); b.collision.thickness_outer = .003; b.collision.thickness_inner = .04
        for f, z in ((1, -.6), (NF - 12, -.6), (NF + 6, zs - .002)): b.location.z = z; b.keyframe_insert("location", index=2, frame=f)
    objs = []
    for k, p in enumerate(c.parts):
        if not p["sim"]: continue
        o = ob(p["name"], p["P"], p["F"]); X = np.stack([r.skin(p["P"], p["W"]) for r in rigs]); pc2(tm + "g%d.pc2" % k, X); cache(o, tm + "g%d.pc2" % k); g = o.vertex_groups.new(name="pin")
        for i in np.nonzero(p["pin"] > .01)[0]: g.add([int(i)], float(p["pin"][i]), "REPLACE")
        m = o.modifiers.new("cloth", "CLOTH"); s = m.settings; s.quality = 7; s.mass = p.get("mass", .20); s.air_damping = 2.0; st = p.get("stiff", 1.0); s.tension_stiffness = s.compression_stiffness = 25 * st; s.shear_stiffness = 8 * st; s.bending_stiffness = .35 * st; s.tension_damping = s.compression_damping = 15; s.shear_damping = 8; s.bending_damping = .6; s.vertex_group_mass = "pin"; s.pin_stiffness = 3.0; s.shrink_min = -.07 if k == 0 and c.c["garment"] in ("uniform", "sailor") else 0.0; cs = m.collision_settings; cs.collision_quality = 4; cs.distance_min = .004; cs.use_self_collision = p.get("selfcol", False); cs.self_distance_min = .003; cs.self_friction = 4; m.point_cache.frame_start = 1; m.point_cache.frame_end = end; objs.append((k, o))
    rec = []
    for f in range(1, end + 1):
        S.frame_set(f)
        if REC: dg = bpy.context.evaluated_depsgraph_get(); rec.append([np.array([v.co[:] for v in o.evaluated_get(dg).data.vertices], np.float32) for _, o in objs])
    if REC: np.savez(os.path.join(OUT, "anim_%s.npz" % key), **{"p%d" % k: np.stack([r[i] for r in rec]) for i, (k, _) in enumerate(objs)}); [os.remove(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.startswith("tmp%s_" % key)]; return "recorded"
    dg = bpy.context.evaluated_depsgraph_get(); d = {}
    for k, o in objs: e = o.evaluated_get(dg).to_mesh(); q = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", q); d["p%d" % k] = q.reshape(-1, 3); o.evaluated_get(dg).to_mesh_clear()
    np.savez(os.path.join(OUT, "%s.npz" % key), **d); [os.remove(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.startswith("tmp%s_" % key)]; return {k: v.shape for k, v in d.items()}
if __name__ == "__main__":
    A = dict(a.split("=", 1) for a in sys.argv[sys.argv.index("--") + 1:])
    for i in A["ids"].split(","): t = time.time(); print("cloth", i, run(i), "%.1f s" % (time.time() - t), flush=True)
