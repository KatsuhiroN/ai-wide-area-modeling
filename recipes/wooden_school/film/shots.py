"""blender -b --factory-startup X.blend -P shots.py -- shot=R4_back out=DIR gpu=0 w=1920 h=1080 spp=32 [u=0,.5,1 | part=0/2] [clay=1]
Linear pictures (EXR, half float) of a film shot; frames that exist are left out, so a stopped run goes on where it was.  part=i/n: blocks of 12 frames shared among n processes."""
import sys, os, json, time, bpy, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(H)); sys.path[:0] = [os.path.join(R, "restored", "blender"), os.path.join(R, "blender")]
A = dict(a.split("=", 1) for a in sys.argv[sys.argv.index("--") + 1:] if "=" in a); SH = A["shot"]; FPS = 24.0; P = json.load(open(os.path.join(R, "film", "work", "paths.json")))[SH]; O = os.path.abspath(A["out"]); os.makedirs(O, exist_ok=True)
import env, scene; from env import *
s = bpy.context.scene; s.timeline_markers.clear(); scene.setup(int(A.get("spp", 32)), int(A.get("w", 1920)), int(A.get("h", 1080))); s.cycles.adaptive_threshold = float(A.get("thr", .03))
D = [d for d in bpy.context.preferences.addons["cycles"].preferences.devices if d.type == "OPTIX"]
for i, d in enumerate(D): d.use = i == int(A.get("gpu", 0))
RUIN = "ruin" in os.path.basename(bpy.data.filepath)
if not RUIN: scene.light(sun=2.6, sky=1.25)
if A.get("clay"):
    m = bpy.data.materials.new("clay"); b = m.node_tree.nodes.get("Principled BSDF"); b.inputs["Base Color"].default_value = (.55, .55, .56, 1); b.inputs["Roughness"].default_value = .85; ao = m.node_tree.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = .35; g = m.node_tree.nodes.new("ShaderNodeMath"); g.operation = "MULTIPLY_ADD"; m.node_tree.links.new(ao.outputs["AO"], g.inputs[0]); g.inputs[1].default_value = .50; g.inputs[2].default_value = .10; m.node_tree.links.new(g.outputs[0], b.inputs["Base Color"]); s.view_layers[0].material_override = m
def mem(tag):
    if not A.get("mem"): return
    import ctypes, ctypes.wintypes as w
    class Q(ctypes.Structure): _fields_ = [("cb", w.DWORD), ("f", w.DWORD)] + [(x, ctypes.c_size_t) for x in ("pws", "ws", "a", "b", "c", "d", "pf", "ppf")]
    p = Q(); p.cb = ctypes.sizeof(p); ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(p), p.cb); print("film mem %-10s ws %.1f  commit %.1f  peak commit %.1f GB" % (tag, p.ws / 2 ** 30, p.pf / 2 ** 30, p.ppf / 2 ** 30), flush=True)
def room():
    """free commit memory of the computer in GB (other programs work here too)"""
    import ctypes
    class Q(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(x, ctypes.c_uint64) for x in ("tp", "ap", "tc", "ac", "tv", "av", "x")]
    q = Q(); q.n = ctypes.sizeof(q); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q)); return q.ac / 2 ** 30
class Petals:
    """a few petals on their way down below every cherry tree: slow, hardly any wind"""
    def __init__(q, per=150):
        import rest_site as RS; r = np.random.default_rng(9); o = bpy.data.objects["ground_near"]; from mathutils.bvhtree import BVHTree; bv = BVHTree.FromPolygons([tuple(v.co) for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons]); X = []
        for x, y, h, rad in RS.TREES: a, d = r.uniform(0, 6.28, per), rad * 1.15 * np.sqrt(r.random(per)); X.append(np.c_[x + d * np.cos(a), y + d * np.sin(a), np.full(per, h * .72)])
        X = np.vstack(X); n = len(X); q.X = X; q.z0 = np.array([(bv.ray_cast((x, y, 30.0), (0, 0, -1))[0] or [0, 0, -.55])[2] for x, y, _ in X]); q.ph = r.random(n); q.v = r.uniform(.34, .52, n); q.f = r.uniform(.5, 1.1, (n, 2)); q.p = r.uniform(0, 6.28, (n, 5)); q.w = r.uniform(.8, 2.2, (n, 3)) * r.choice([-1, 1], (n, 3)); q.am = r.uniform(.05, .16, (n, 2))
        V = np.array([(-.007, 0, .001), (-.002, .0055, .002), (.006, .0035, .0005), (.0068, 0, 0), (.006, -.0035, .0005), (-.002, -.0055, .002)]) * 1.35; q.V = V; me = bpy.data.meshes.new("petals_air"); me.from_pydata(np.zeros((n * 6, 3)).tolist(), [], [tuple(range(i * 6, i * 6 + 6)) for i in range(n)]); me.materials.append(bpy.data.materials["n_sakura"]); q.o = bpy.data.objects.new("petals_air", me); s.collection.objects.link(q.o); q.me = me
    def update(q, t):
        hh = q.X[:, 2]; u = (q.ph + q.v * (t + 40) / hh) % 1.0; tt = u * hh / q.v; c = np.c_[q.X[:, 0] + .10 * tt + q.am[:, 0] * np.sin(6.28 * q.f[:, 0] * tt + q.p[:, 0]), q.X[:, 1] - .05 * tt + q.am[:, 1] * np.sin(6.28 * q.f[:, 1] * tt + q.p[:, 1]), q.z0 + .006 + hh * (1 - u) + .03 * np.sin(6.28 * 2 * q.f[:, 0] * tt + q.p[:, 0])]
        a = q.p[:, 2:] + q.w * tt[:, None]; ca, sa = np.cos(a), np.sin(a); Z0 = np.zeros(len(a)); I = Z0 + 1; rx = np.array([[I, Z0, Z0], [Z0, ca[:, 0], -sa[:, 0]], [Z0, sa[:, 0], ca[:, 0]]]).transpose(2, 0, 1); ry = np.array([[ca[:, 1], Z0, sa[:, 1]], [Z0, I, Z0], [-sa[:, 1], Z0, ca[:, 1]]]).transpose(2, 0, 1); rz = np.array([[ca[:, 2], -sa[:, 2], Z0], [sa[:, 2], ca[:, 2], Z0], [Z0, Z0, I]]).transpose(2, 0, 1)
        q.me.vertices.foreach_set("co", (c[:, None] + np.einsum("nij,kj->nki", rz @ ry @ rx, q.V)).astype(np.float32).ravel()); q.me.update()
pet = Petals() if not RUIN and SH in ("R1_gate", "R2_front", "R4_back", "R7_organ", "R8_class") else None
def slim():
    """memory: plants that no picture of the shot shows are left out (near ones stay for their shade), copies far behind get fewer, larger leaves.  Fixed for the whole shot, so nothing pops."""
    import math; from mathutils import Vector; Q = P[::8] + [P[-1]]; C = np.array([p[:3] for p in Q]); thin = {}; k = [0, 0, 0]; bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    for o in list(bpy.data.objects):
        if o.type != "MESH" or not any(m.type == "NODES" and m.node_group and m.node_group.name == "Scatter" for m in o.modifiers) or o.hide_render: continue
        b = np.array([o.matrix_world @ Vector(c) for c in o.evaluated_get(dg).bound_box]); lo, hi = b.min(0) - .6, b.max(0) + .6; far = np.linalg.norm(np.maximum(np.maximum(lo - C, C - hi), 0), axis=1).min()
        X = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 7), np.linspace(lo[1], hi[1], 7), np.linspace(lo[2], hi[2], 5), indexing="ij"), -1).reshape(-1, 3); see = False
        for p in Q:
            y, e = math.radians(p[3]), math.radians(p[4]); f = np.array([math.sin(y) * math.cos(e), math.cos(y) * math.cos(e), math.sin(e)]); r = np.array([math.cos(y), -math.sin(y), 0]); u = np.cross(r, f); d = X - np.array(p[:3]); z = d @ f; h = math.tan(math.radians(p[5]) / 2) * 1.12
            if ((z > 0) & (abs(d @ r) < h * z + .3) & (abs(d @ u) < h * 9 / 16 * z + .3)).any(): see = True; break
        ug = o.name.startswith("ug_")
        if not see and far > (4 if ug else 18): o.hide_render = o.hide_viewport = True; k[0] += 1; continue
        k[1] += 1
        if ug and far > 13:
            if o.data.name not in thin:
                m = o.data.copy(); n = len(m.vertices); i = np.zeros(n, bool); m.attributes["inst"].data.foreach_get("value", i); g = np.zeros(n, np.float32); m.attributes["scl"].data.foreach_get("value", g); i &= np.random.default_rng(5).random(n) < .42; m.attributes["inst"].data.foreach_set("value", i); m.attributes["scl"].data.foreach_set("value", g * 1.45); thin[o.data.name] = m
            o.data = thin[o.data.name]; k[2] += 1
    print("film slim: left out %d, kept %d, thinned %d" % tuple(k), flush=True)
if not RUIN and A.get("slim", "1") == "1": slim()
E = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))); L = None
KIND = "read" if A.get("state") == "3" else dict(R4_back="read", R5_faces="read", R6_hands="class", R7_organ="class", R8_class="class").get(SH)
if KIND and A.get("people", "1") == "1":
    import people_scene as LS; L = LS.Lesson(KIND, organ=SH in ("R7_organ", "R8_class") and SH == "R7_organ")
    if A.get("slim", "1") == "1":                                             # pupils farther than 3.6 m from every camera of the shot: body one subdivision less, fewer and thicker hairs
        C = np.array([p[:3] for p in P[::8] + [P[-1]]]); far = 0
        for k_, p_ in L.P.items():
            if np.linalg.norm(C - (np.array(p_.M[:3, 3], float) + [0, 0, .9]), axis=1).min() < 3.6: continue
            far += 1
            for o in [o for o in bpy.data.objects if o.name.startswith(k_ + "_")]:
                if o.type == "MESH":
                    for m in o.modifiers:
                        if m.type == "SUBSURF" and "skin" in o.name: m.levels = m.render_levels = max(0, m.render_levels - 1)
                elif o.type == "CURVES" and len(o.data.curves) > 3000:
                    d = o.data; X = np.empty(len(d.points) * 3, np.float32); d.attributes["position"].data.foreach_get("vector", X); X = X.reshape(-1, 3); r = np.empty(len(X), np.float32); d.attributes["radius"].data.foreach_get("value", r); Z = np.array([c.points_length for c in d.curves]); q = np.random.default_rng(3).random(len(Z)) < .42; w = np.repeat(q, Z)
                    c = bpy.data.hair_curves.new(d.name + "_far"); c.add_curves([int(v) for v in Z[q]]); c.attributes["position"].data.foreach_set("vector", X[w].ravel()); (c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set("value", r[w] * 1.5); [c.materials.append(m) for m in d.materials]; o.data = c
        print("film slim: %d pupils far away" % far, flush=True)
    if SH == "R6_hands": L.raise_hands({"p04": (1.6, 99), "p13": (1.9, 99), "p21": (2.3, 99), "p26": (2.05, 99), "p09": (2.9, 99), "p35": (3.3, 99), "p17": (2.6, 6.6), "p30": (3.7, 99), "p01": (4.2, 99)})
    if SH == "R8_class": L.raise_hands({"p13": (.8, 5.6), "p26": (1.3, 5.9)})
def lesson(t):
    # columns of the text on the board (x 30.43): right to left, one line about 1.2 - 1.5 s; the stick goes down along the line that is read
    Y = [5.42, 5.12, 4.80, 4.46]; line = [0.0, 1.2, 2.7, 4.2, 6.0]; u = t % 6.0; i = int(np.searchsorted(line, u, "right") - 1); f = (u - line[i]) / (line[i + 1] - line[i]); j = (i + 1) % 4; go = E((f - .80) / .20); y = Y[i] * (1 - go) + Y[j] * go; z = (1.52 - .34 * E(f / .75)) * (1 - go) + 1.52 * go
    if SH in ("R4_back", "R5_faces"): return dict(aim=LS.aim_board(L.T, y, z), yaw=-44 + 4 * np.sin(t * .5), pitch=0)
    return dict(aim=LS.aim_board(L.T, 4.80, 1.34 + .02 * np.sin(t * .9)), yaw=-54 + 4 * np.sin(t * .45), pitch=2, mouth=.35 * abs(np.sin(t * 7.1)) * (np.sin(t * 1.3) > -.2))
ST = int(A.get("state", -1))                                                 # H_room: 0 empty room in clay, 1 empty room, 2 furniture, 3 the class
if ST >= 0:
    for o in bpy.data.objects:
        if o.name.startswith(("furn_", "deskthings_")): o.hide_render = ST < 2
im = s.render.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"; im.exr_codec = "DWAA"; im.color_mode = "RGB"; n = len(P); s.render.use_persistent_data = A.get('persist', '1') == '1'
if "u" in A: I = [int(round(float(u) * (n - 1))) for u in A["u"].split(",")]
else: a, b = [int(v) for v in A.get("part", "0/1").split("/")]; I = [i for i in range(n) if (i // 12) % b == a and i % int(A.get("step", 1)) == 0 and float(A.get("from", 0)) * FPS - 1 <= i <= float(A.get("to", 999)) * FPS + 1]
for o in bpy.data.objects:
    if o.type in A.get('drop', '').split(','): o.hide_render = o.hide_viewport = True
if A.get('hide'):
    import re; H_ = [o for o in bpy.data.objects if re.search(A['hide'], o.name)]; print('film hide', len(H_))
    for o in H_: o.hide_render = o.hide_viewport = True
if A.get('nosss'):
    for m in bpy.data.materials:
        for q in (m.node_tree.nodes if m.node_tree else []):
            if q.type == 'BSDF_PRINCIPLED': q.inputs['Subsurface Weight'].default_value = 0; [m.node_tree.links.remove(l) for l in list(q.inputs['Subsurface Weight'].links)]
cam = scene.cam(); mem('scene')
for i in I:
    f = os.path.join(O, "%s%s_%04d.exr" % (A.get("name", SH), ("_clay" if A.get("clay") else "") + ("s%d" % ST if ST >= 0 else ""), i))
    if os.path.exists(f) and os.path.getsize(f) > 10000 and "u" not in A: continue
    if room() < float(A.get('keep', 6)): print('film stop: only %.1f GB of memory free, frame %d left for later' % (room(), i), flush=True); os._exit(3)
    t0 = time.time(); t = i / FPS; scene.aim(cam, *([P[i][:3]] + P[i][3:6])); pet and pet.update(t); L and L.update(t, speak=SH != "R8_class", tact=lesson(t)); t1 = time.time(); s.render.filepath = f + ".part.exr"; bpy.ops.render.render(write_still=True); os.replace(f + ".part.exr", f); print("film %s %d  scene %.1f s  render %.1f s" % (SH, i, t1 - t0, time.time() - t1), flush=True); mem('rendered')
