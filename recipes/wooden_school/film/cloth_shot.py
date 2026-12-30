"""blender -b --factory-startup -P cloth_shot.py -- out=DIR gpu=0 w= h= spp= mode=sim|people [f=0,60 | part=0/2]
The clothes of four figures: cut and sewn standing upright, then draped by the cloth simulation into the sitting / pointing pose (sim);
the finished, dressed figures at the same place (people).  Only clothes are shown until the figure is finished."""
import bpy, sys, os, time, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(H)); sys.path[:0] = [os.path.join(R, "restored", "blender"), os.path.join(R, "blender")]; A = dict(a.split("=", 1) for a in sys.argv[sys.argv.index("--") + 1:])
import env; from env import *
import mats; mats.build_all()
import rest_mats, people_mats, people_build as PB, people as PP, scene as SC, mathutils as mu
[bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; rest_mats.build(); people_mats.build(); S = bpy.context.scene; SC.setup(int(A.get("spp", 48)), int(A.get("w", 1920)), int(A.get("h", 1080))); D = [d for d in bpy.context.preferences.addons["cycles"].preferences.devices if d.type == "OPTIX"]; [setattr(d, "use", i == int(A.get("gpu", 0))) for i, d in enumerate(D)]
W = bpy.data.worlds.new("w"); S.world = W; W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.55, .62, .75, 1); W.node_tree.nodes["Background"].inputs[1].default_value = .10
for n, l, e, s, c in (("key", (-2.6, -3.4, 3.4), 210, 2.0, (1, .93, .84)), ("rim", (2.8, 2.2, 2.9), 170, 1.2, (.80, .90, 1)), ("fill", (3.0, -3.0, 1.4), 35, 2.5, (1, 1, 1))): d = bpy.data.lights.new(n, "AREA"); d.energy = e; d.size = s; d.color = c; o = bpy.data.objects.new(n, d); o.location = l; o.rotation_euler = mu.Vector((-l[0], -l[1], .7 - l[2])).to_track_quat("-Z", "Y").to_euler(); S.collection.objects.link(o)
mats.simple("s_floor", (.050, .046, .043), .55, .1, 6.0, .02); mats.simple("s_cloth", (.56, .52, .45), .9, .06, 60.0, .02); mats.simple("s_box", (.12, .085, .055), .6, .15, 8.0, .05)
b = Bag("floor"); u = np.linspace(0, 1, 24); X = np.array([[[x, 2.6 + 1.6 * np.sin(q * np.pi / 2) if q > 0 else 2.6, 1.6 * (1 - np.cos(q * np.pi / 2))] for q in u] for x in (-14, 14)]); grid_surface(b, "s_floor", X); quad(b, "s_floor", np.array([[-14, -9, 0], [14, -9, 0], [14, 2.6, 0], [-14, 2.6, 0]], float)); quad(b, "s_floor", np.array([[-14, 4.2, 1.6], [14, 4.2, 1.6], [14, 4.2, 9], [-14, 4.2, 9]], float)); SC.emit(b, "f")
CH = [("t2_organ", -1.22, 66), ("p19_listen", -.40, 14), ("p14_listen", .40, -10), ("t1_point", 1.16, -62)]; L = []
for key, x, yaw in CH:
    cid, pose = key.split("_"); c = PP.CAST[cid]; c["yaw"] = yaw; [c.update({k: (x, 0, 0)}) for k in ("seat", "at") if c.get(k) is not None]; ch = PP.Char(cid, pose); M = ch.place(); g = ch.c["garment"]; tn = ch.c["tone"]
    if ch.seated: z = ch.seat; bb = Bag(key + "_box"); w, d = .24, .15; P = np.array([[sx * w, sy * d + .02, zz] for zz in (z - .45, z - .004) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ M[:3, :3].T + M[:3, 3]; [quad(bb, "s_box", P[f]) for f in ([4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7])]; box = SC.emit(bb, "f")
    else: box = []
    if A.get("mode", "sim") == "people": q_ = PB.Person(cid, pose); L.append((None, q_, None, box)); [setattr(q_.stick, "hide_render", True) for _ in [0] if hasattr(q_, "stick")]; continue      # no stick over the children here
    Z_ = np.load(os.path.join(PP.CLOTH, "anim_%s.npz" % key)); mt = dict(uniform="p_uni%d" % tn, suit="p_suit", kimono=("p_kb%d" if ch.c["sex"] == "male" else "p_kg%d") % tn, sailor="p_blouse", hakama="p_haori")[g]
    for k, p in enumerate(ch.parts):
        if "p%d" % k not in Z_: continue
        X = Z_["p%d" % k] @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32); me = bpy.data.meshes.new(key + str(k)); me.from_pydata(X[0].tolist(), [], np.asarray(p["F"]).tolist()); uv = me.uv_layers.new(); uv.data.foreach_set("uv", np.asarray(p["uv"], np.float32).ravel()); me.materials.append(bpy.data.materials["s_cloth"]); me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); o = bpy.data.objects.new(key + str(k), me); S.collection.objects.link(o); m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = .0025; m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1; L.append((X, None, me, box if k == 0 else []))
N = 224; cam = SC.cam(); im = S.render.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"; im.exr_codec = "DWAA"; im.color_mode = "RGB"; O = os.path.abspath(A["out"]); os.makedirs(O, exist_ok=True); sim = A.get("mode", "sim") == "sim"
E = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)))
if "f" in A: I = [int(v) for v in A["f"].split(",")]
else: a, n = [int(v) for v in A.get("part", "0/1").split("/")]; I = [i for i in (range(0, 140) if sim else range(114, N)) if (i // 12) % n == a]
for i in I:
    f = os.path.join(O, "H_cloth%s_%04d.exr" % ("" if sim else "P", i)); t0 = time.time()
    if os.path.exists(f) and "f" not in A: continue
    u = np.clip((i - 14) / 104, 0, 1) * 69; q = i / N; SC.aim(cam, [.55 - .9 * q, -5.0 + .35 * q, 1.18], -6.0 + 9 * q, -4.0, 41)
    for X, p, me, box in L:
        if p: p.update(i / 24.0, blink=E(1 - abs(((i / 24.0 + p.c.R.random() * 0 + hash(p.c.id) % 7 * .5) % 3.3) - .09) / .09)); continue
        a = int(u); w = u - a; Y = X[a] * (1 - w) + X[min(a + 1, len(X) - 1)] * w; me.vertices.foreach_set("co", Y.astype(np.float32).ravel()); me.update()
        for o in box: o.location.z = 0 if not sim else -.6 * (1 - E((u - 30) / 18))
    S.render.filepath = f + ".part.exr"; bpy.ops.render.render(write_still=True); os.replace(f + ".part.exr", f); print("film cloth", A.get("mode", "sim"), i, "%.1f s" % (time.time() - t0), flush=True)
