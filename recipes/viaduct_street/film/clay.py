"""The building chapter as a clay model: 4,900 parts fly in along the route.  blender -b --factory-startup -P making/clay.py -- build | still f1,f2,.. | render a b [step]
   build -> making/data/clay.blend"""
import bpy, sys, os, json, math, time; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools"]; os.chdir(M)
import numpy as np; from plan import BAR, PIER_S, PIER_T, sm; import route as R; from mathutils import Vector, Matrix
A = sys.argv[sys.argv.index("--") + 1:]; BL = H + "/data/clay.blend"; rg = np.random.default_rng(11); NB = 12
COL = dict(ground=(.115, .12, .13), pier=(.62, .60, .57), deck=(.56, .55, .53), street=(.60, .60, .60), bld=(.40, .41, .43), far=(.24, .25, .27), cars=(.66, .66, .67), tree=(.30, .36, .25), bush=(.26, .32, .21))
def way(s): return float(np.interp(s, [-150] + PIER_S + [900], [.2] + PIER_T + [6.9]))                                    # bar at which the construction front passes station s (southwards)
def back(s): return float(np.interp(s, [-150, 0, 120, 300, 520, 737, 900], [11.15, 10.9, 10.35, 9.5, 8.45, 7.35, 6.9]))   # the way back north
def when(o):
    """bar at which the part arrives, flight time in bars, where it comes from"""
    L, s, l, r = o["layer"], o["s"], o["lat"], rg.uniform; sz = max(o["hi"][2] - o["lo"][2], .1); lay = L
    if L == "ground" and o["hi"][2] > 5: L = "bld"                                                                        # lots on a roof come with their building
    if L == "ground": d = abs(l); return way(s) - 1.0 + min(d, 120) * .0035 + r(0, .12), .55, "sink"
    if L == "pier": k = o["key"][1]; return PIER_T[k], (.62 if k < 3 else .45), "drop"
    if L == "deck": return way(s) + .42 + .06 * (l > 0) + r(0, .05), .40, "deck"
    if L == "street": return min(back(s), 11.0) - .55 + r(0, .35), .45, "fall"
    if L in ("bld", "far"): t = (back(s) - 1.35 - min(abs(l), 200) * .0016 + r(0, .25)) if L == "bld" else 6.2 + r(0, 1.2); return max(t, 6.3), .85 if sz > 12 else .6, "rise"
    if L == "cars": return min(back(s), 11.0) - .12 + r(0, .45), .40, "fall"
    return min(back(s), 10.95) + .05 + r(0, .55), .75, "grow"
def build():
    D = json.load(open(H + "/data/parts.json")); Z = np.load(H + "/data/parts.npz"); RZ = np.load(H + "/data/raw.npz"); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; mats = {}
    def clay(nm, two=False):
        m = bpy.data.materials.new(nm); m.use_nodes = True; nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); oi = nt.nodes.new("ShaderNodeObjectInfo"); b.inputs["Roughness"].default_value = .75; mc = nt.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"; nt.links.new(oi.outputs["Color"], mc.inputs[6]); mc.inputs[7].default_value = (1, .20, .008, 1); nt.links.new(mc.outputs[2], b.inputs["Base Color"]); mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "SUBTRACT"; mu.inputs[0].default_value = 1; nt.links.new(oi.outputs["Alpha"], mu.inputs[1]); nt.links.new(mu.outputs[0], mc.inputs[0]); me_ = nt.nodes.new("ShaderNodeMath"); me_.operation = "MULTIPLY"; me_.inputs[1].default_value = .22; nt.links.new(mu.outputs[0], me_.inputs[0]); nt.links.new(me_.outputs[0], b.inputs["Emission Strength"]); b.inputs["Emission Color"].default_value = (1, .16, .004, 1); m.cycles.emission_sampling = "NONE"; return m
    MC = clay("clay"); cl = bpy.data.collections.new("parts"); sc.collection.children.link(cl); T = []
    def mesh(nm, V, l, t, s):
        me = bpy.data.meshes.new(nm); me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel()); me.loops.add(len(l)); me.loops.foreach_set("vertex_index", l.astype(np.int32)); me.polygons.add(len(t)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(t)[:-1]].astype(np.int32)); me.polygons.foreach_set("use_smooth", s); me.update(calc_edges=True); me.materials.append(MC); return me
    items = []
    for i, o in enumerate(D["parts"]):
        if o["layer"] == "far" and max(np.abs(np.array(o["c"][:2]))) > 1500: continue
        c = np.array(o["c"]); c[2] = o["lo"][2]; me = mesh("p%d" % i, Z["v%d" % i] - c, Z["l%d" % i], Z["t%d" % i], Z["s%d" % i]); ob = bpy.data.objects.new("%s_%d" % (o["layer"], i), me); ob.location = c; cl.objects.link(ob); items.append((ob, o))
    CM = {}
    for i, o in enumerate(D["cars"]):
        k = o["k"]; CM[k] = CM.get(k) or mesh("car%d" % k, RZ["v%d" % k], RZ["l%d" % k], RZ["t%d" % k], RZ["s%d" % k]); ob = bpy.data.objects.new("cars_%d" % i, CM[k]); ob.matrix_world = Matrix(o["M"]); cl.objects.link(ob); c = (np.array(o["lo"]) + o["hi"]) / 2; s, l = R.inv(c[None, :2]); o.update(layer="cars", s=float(s[0]), lat=float(l[0])); items.append((ob, o))
    ev = []
    for ob, o in items:
        t, dt, kind = when(o); t = max(t, .02); L = o["layer"]; f1 = t * BAR; f0 = math.floor(f1 - dt * BAR) + .5; z = ob.location.z; h = o["hi"][2] - o["lo"][2]; base = np.array(COL[L]) * rg.uniform(.93, 1.07); K = np.linspace(0, 1, 9 if kind in ("drop", "rise") else 7); ob["land"] = f1; X = []
        if kind == "drop": Y = 46 * (1 - K ** 2.2)
        elif kind in ("fall", "deck"): Y = (17 if kind == "fall" else 24) * (1 - K ** 1.8)
        elif kind == "sink": Y = -9 * (1 - K) ** 2 * (1 if o["layer"] == "ground" else 1)
        elif kind == "rise": Y = -(max(o["hi"][2], h) + 2.0) * (1 - K) ** 3
        else: Y = None
        ob.rotation_mode = "XYZ"; ac = bpy.data.actions.new(ob.name); ob.animation_data_create(); ob.animation_data.action = ac
        def curve(path, idx, fr, val, ip="LINEAR"):
            fc = ac.fcurve_ensure_for_datablock(ob, path, index=idx); fc.keyframe_points.add(len(fr)); fc.keyframe_points.foreach_set("co", np.c_[fr, val].astype(np.float32).ravel()); fc.keyframe_points.foreach_set("interpolation", np.full(len(fr), {"CONSTANT": 0, "LINEAR": 1}[ip], np.int32)) if False else [setattr(q, "interpolation", ip) for q in fc.keyframe_points]; fc.update()
        F = f0 + K * (f1 - f0)
        if Y is not None: curve("location", 2, np.r_[f0 - 40, f0 - .01, F], np.r_[-400, -400, z + Y]); [setattr(q, "interpolation", "CONSTANT") for q in list(ac.fcurve_ensure_for_datablock(ob, "location", index=2).keyframe_points)[:2]]
        else:
            curve("location", 2, [f0 - 40, f0], [-400, z], "CONSTANT"); q = np.linspace(0, 1, 8); e = 1 - (1 - q) ** 3 + .10 * np.sin(q * math.pi) * (1 - q); [curve("scale", a, f0 + q * (f1 - f0), np.maximum(e, .002) * (1 if a < 2 else 1)) for a in range(3)]
        if kind in ("fall", "deck") and L != "cars": curve("rotation_euler", 2, F, rg.choice([-1, 1]) * rg.uniform(.08, .35) * (1 - K) ** 1.4)
        w = 1.0 if L in ("pier", "deck") else .85 if L in ("street", "cars") else .10 if L == "ground" else .5 if L != "far" else .2                       # glow of a part that has just arrived
        curve("color", 3, [f0, f1 - 1, f1 + 2, f1 + 22, f1 + 40], [1 - .45 * w, 1 - .85 * w, 1 - .9 * w, 1 - .2 * w, 1]); ob.color = (*base, 1)
        ev.append(dict(layer=L, t=round(t, 4), s=round(o["s"], 1), lat=round(o["lat"], 1), n=o.get("n") if isinstance(o.get("n"), int) else 1, h=round(h, 2), k=o["key"][1] if L == "pier" else None))
    tw = bpy.data.collections.new("twins"); sc.collection.children.link(tw)                                                # a mesh with two users is instanced; one with a single user would be baked and rebuilt in every frame
    for k, me in enumerate([m for m in bpy.data.meshes if m.users == 1]): ob = bpy.data.objects.new("twin%d" % k, me); ob.location = (0, 0, -900); ob.scale = (.001,) * 3; tw.objects.link(ob)
    json.dump(ev, open(H + "/data/events.json", "w"))
    # floor, light, camera
    me = bpy.data.meshes.new("floor"); me.from_pydata([(-4000, -4000, 0), (4000, -4000, 0), (4000, 4000, 0), (-4000, 4000, 0)], [], [(0, 1, 2, 3)]); fl = bpy.data.objects.new("floor", me); fl.location.z = -1.4; sc.collection.objects.link(fl); m = bpy.data.materials.new("floor"); m.use_nodes = True; nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); b.inputs["Roughness"].default_value = .95; g = nt.nodes.new("ShaderNodeNewGeometry"); tx = []
    val = None
    for st, w, a in ((10, .05, .5), (50, .11, 1.0)):                                                                      # a survey grid of 10 m and 50 m
        for ax in (0, 1): sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], sp.inputs[0]); pp = nt.nodes.new("ShaderNodeMath"); pp.operation = "PINGPONG"; pp.inputs[1].default_value = st / 2; nt.links.new(sp.outputs[ax], pp.inputs[0]); lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = w; nt.links.new(pp.outputs[0], lt.inputs[0]); ml = nt.nodes.new("ShaderNodeMath"); ml.operation = "MULTIPLY"; ml.inputs[1].default_value = a; nt.links.new(lt.outputs[0], ml.inputs[0]); tx.append(ml)
    val = tx[0]
    for q in tx[1:]: mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"; nt.links.new(val.outputs[0], mx.inputs[0]); nt.links.new(q.outputs[0], mx.inputs[1]); val = mx
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.inputs[6].default_value = (.016, .019, .024, 1); mix.inputs[7].default_value = (.10, .115, .135, 1); nt.links.new(val.outputs[0], mix.inputs[0]); nt.links.new(mix.outputs[2], b.inputs["Base Color"]); me.materials.append(m)
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND"); bg.inputs[0].default_value = (.36, .44, .56, 1); bg.inputs[1].default_value = .62
    lp = w.node_tree.nodes.new("ShaderNodeLightPath"); b2 = w.node_tree.nodes.new("ShaderNodeBackground"); b2.inputs[0].default_value = (.010, .013, .017, 1); ms = w.node_tree.nodes.new("ShaderNodeMixShader"); wo = next(n for n in w.node_tree.nodes if n.type == "OUTPUT_WORLD"); w.node_tree.links.new(lp.outputs["Is Camera Ray"], ms.inputs[0]); w.node_tree.links.new(bg.outputs[0], ms.inputs[1]); w.node_tree.links.new(b2.outputs[0], ms.inputs[2]); w.node_tree.links.new(ms.outputs[0], wo.inputs[0])
    su = bpy.data.lights.new("sun", "SUN"); su.energy = 3.6; su.angle = .05; su.color = (1, .93, .84); so = bpy.data.objects.new("sun", su); so.rotation_euler = Vector((.62, .38, -.60)).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(so)
    ca = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", ca); sc.collection.objects.link(co); sc.camera = co; ca.clip_end = 6000; ca.clip_start = .3
    bpy.ops.wm.save_as_mainfile(filepath=BL, compress=False); print("CLAY built", len(items), "parts, verts %.1f M" % (sum(len(m.vertices) for m in bpy.data.meshes) / 1e6))
# camera in route coordinates: bar, eye (s, lateral, z), aim (s, lateral, z), field of view
CAM = [(0.0, -66, -36, 14, 2, 4, 6, 56), (1.0, -56, -38, 16, 14, 3, 8, 56), (2.0, -18, -43, 20, 66, 2, 8, 56), (3.0, 40, -47, 24, 128, 1, 8, 56), (4.0, 116, -51, 28, 212, 1, 8, 57), (5.0, 222, -57, 34, 335, 1, 7, 57), (6.0, 398, -65, 42, 545, 0, 5, 58), (6.6, 540, -70, 50, 668, 0, 3, 58),
       (7.3, 742, -70, 56, 690, 0, 2, 59), (8.0, 800, -34, 48, 610, 0, 3, 60), (9.0, 650, -27, 36, 440, 0, 4, 60), (10.0, 445, -30, 30, 240, 2, 5, 60), (11.0, 262, -36, 30, 70, 0, 6, 60), (12.0, 172, -40, 34, 0, 2, 5, 60)]
def camera(sc, t):
    from plan import spline
    q = spline(CAM, t); p = [np.append(R.P(np.array([q[i]]), np.array([q[i + 1]]))[0], q[i + 2]) for i in (0, 3)]; return Vector(p[0]), Vector(p[1] - p[0]).to_track_quat("-Z", "Y"), math.radians(q[6])
def cam_keys(sc):
    co = sc.camera; co.rotation_mode = "QUATERNION"; last = None
    for f in range(-1, NB * BAR + 2):
        l, r, a = camera(sc, f / BAR)
        if last is not None and last.dot(r) < 0: r.negate()
        last = r; co.location, co.rotation_quaternion, co.data.angle = l, r, a; co.keyframe_insert("location", frame=f); co.keyframe_insert("rotation_quaternion", frame=f); co.data.keyframe_insert("lens", frame=f)
MB = os.environ.get('MB', '1') == '1'
def opts(sc, spp=48, w=1920, h=1080):
    sc.render.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.refresh_devices(); [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]; c = sc.cycles; c.device = "GPU"; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_use_gpu = True; c.max_bounces = 4; c.diffuse_bounces = 3; c.glossy_bounces = 1; c.caustics_reflective = c.caustics_refractive = False; c.use_light_tree = False; r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100; r.use_persistent_data = True; r.use_motion_blur = MB; r.motion_blur_shutter = .32; r.motion_blur_position = 'CENTER'; r.image_settings.file_format = "JPEG"; r.image_settings.quality = 95; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = .35
if __name__ == "__main__":
    if A[0] == "build": build(); sys.exit()
    if A[0] == "time":
        bpy.ops.wm.open_mainfile(filepath=BL); sc = bpy.context.scene; opts(sc, 48, 1920, 1080); cam_keys(sc); T = []; sc.render.filepath = H + "/t/clay/tm_"
        for f in eval(os.environ.get('TF', '(500, 501, 502, 503)')): t = time.time(); sc.frame_set(f); t1 = time.time(); bpy.ops.render.render(write_still=False); T.append((round(t1 - t, 2), round(time.time() - t1, 2)))
        print("CLAY loop", T); 
        if os.environ.get("TF"): sys.exit()
        sc.frame_start, sc.frame_end = 510, 515; W = []; bpy.app.handlers.render_post.append(lambda *a: W.append(time.time())); t = time.time(); bpy.ops.render.render(animation=True); print("CLAY anim", np.diff([t] + W).round(2).tolist()); sys.exit()
    bpy.ops.wm.open_mainfile(filepath=BL); sc = bpy.context.scene; still = A[0] == "still"; opts(sc, 48 if still else 72, *((960, 540) if still else (1920, 1080))); cam_keys(sc); OUT_ = 0; F = [int(v) for v in A[1].split(",")] if still else range(int(A[1]), int(A[2]), int(A[3]) if len(A) > 3 else 1); O = H + ("/t/clay" if still else "/fr/clay"); os.makedirs(O, exist_ok=True); t0 = time.time()
    for f in F:
        p = O + "/%04d.jpg" % f
        if os.path.exists(p) and not still: continue
        t = time.time(); sc.frame_set(f); sc.frame_set(f); tmp = O + "/_%d_%04d.jpg" % (os.getpid(), f); sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, p); print("CLAY %d %.1f s" % (f, time.time() - t), flush=True)
    print("CLAY done %.0f s" % (time.time() - t0))
