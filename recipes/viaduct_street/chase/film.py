"""Builds one shot of the film in the opened base scene and renders frames of it.
blender -b chase/base.blend -P chase/film.py -- <out dir> <shots a,b,c or all> <width> <spp> <frame step> [part/parts]     (env: SMOKE=0, HAZE, EV)"""
import bpy, sys, os, math, time, glob; sys.path[:0] = ["chase", "blender", "tools"]; import numpy as np, scene, look, shots as SH, cars as FC, nodes, props, crew
from mathutils import Matrix, Vector
s = bpy.context.scene; FILM = {"hero": "hero", "pc1": "pc1", "pc2": "pc2"}
KIND = dict(t_sedan=("sedan", "silver"), t_van=("van", "white"), t_lorry=("box4", "white"), t_suv=("suv2", "gun"), t_hatch=("hatch", "blue"), t_first=("prius", "black"), e_wagon=("wagon", "wine"), e_box=("box4", "cream"), e_alph=("alph", "pearl"), e_taxi=("hiace", "silver"), e_prius=("prius", "white"), w_kvan=("kvan", "white"), lorry=("tank", "blue"), q_mini=("mini", "red"), q_van=("hiace", "white"), q_hatch=("hatch", "silver"), q_kbox=("kbox", "sky"), q_sedan=("sedan", "black"), q_lor=("box4", "white"))
# ---------------------------------------------------------------- animation data
def curves(o, name, chans, frames):
    """chans = [(data path, index, values)] -> one action with linear keys"""
    a = bpy.data.actions.new(name); sl = a.slots.new(o.id_type, o.name); cb = a.layers.new("L").strips.new(type="KEYFRAME").channelbag(sl, ensure=True); n = len(frames)
    for path, ix, v in chans:
        fc = cb.fcurves.new(path, index=ix); fc.keyframe_points.add(n); co = np.empty(2 * n, np.float32); co[0::2] = frames; co[1::2] = v; fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", np.ones(n, np.int32)); fc.update(); fc.extrapolation = "CONSTANT"
    ad = o.animation_data_create(); ad.action = a; ad.action_slot = sl; return a
def hum(fr): return (np.asarray(fr) % 2) * 2.5e-4            # objects that carry keys but stand still would be rebuilt by Cycles for every frame (static transform applied): a quarter of a millimetre keeps them "moving"
def clear():
    for c in (bpy.data.objects, bpy.data.cameras, bpy.data.lights):
        for o in c:
            if o.animation_data: o.animation_data_clear()
    for a in list(bpy.data.actions): bpy.data.actions.remove(a)
def lr(loc=None, rot=None): return [("location", i, loc[:, i]) for i in range(3)] * (loc is not None) + [("rotation_euler", i, rot[:, i]) for i in range(3)] * (rot is not None)
# ---------------------------------------------------------------- traffic: the static vehicles of the model, wheels cut out so that they can turn
_P = {}
def proto(kind):
    if kind in _P: return _P[kind]
    import vehicles as v; me = v.template(kind); n = len(me.vertices); V = np.empty(3 * n, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); m = len(me.polygons); mi = np.empty(m, np.int32); me.polygons.foreach_get("material_index", mi); names = [q.name if q else "" for q in me.materials]; ty = [i for i, q in enumerate(names) if q == "tyre"]
    L = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", L); st = np.empty(m, np.int32); me.polygons.foreach_get("loop_start", st); ct = np.empty(m, np.int32); me.polygons.foreach_get("loop_total", ct); fi = np.repeat(np.arange(m), ct); tv = np.unique(L[np.isin(mi, ty)[fi]]); Q = V[tv]; Q = Q[Q[:, 2] < 1.2]; cen = []; left = np.ones(len(Q), bool)
    while left.any():                                                           # wheels = clusters of tyre points along x on each side
        q0 = Q[left]; x0 = q0[0]; sel = left & (np.sign(Q[:, 1]) == np.sign(x0[1])); 
        for _ in range(4): c = (Q[sel, 0].min() + Q[sel, 0].max()) / 2 if _ else x0[0]; sel = left & (np.sign(Q[:, 1]) == np.sign(x0[1])) & (np.abs(Q[:, 0] - c) < .56)
        g = Q[sel]; R_ = (g[:, 2].max() - g[:, 2].min()) / 2; cen.append((float((g[:, 0].min() + g[:, 0].max()) / 2), float((g[:, 1].min() + g[:, 1].max()) / 2), float(g[:, 2].min() + R_), float(R_), float(np.ptp(g[:, 1]) / 2))); left &= ~sel
    cx = np.zeros((m, 3)); np.add.at(cx, fi, V[L]); cx /= ct[:, None]; far = np.zeros(m); lab = np.full(m, -1)
    for k, (x, y, z, R_, w) in enumerate(cen):
        d = np.hypot(V[L][:, 0] - x, V[L][:, 2] - z); ok = (d < R_ * 1.015) & (np.abs(V[L][:, 1] - y) < w + .05); bad = np.zeros(m, bool); np.logical_or.at(bad, fi, ~ok); lab[~bad] = k
    def sub(mask, name, off):
        w = me.copy(); w.name = name; import bmesh; b = bmesh.new(); b.from_mesh(w); b.faces.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.faces[i] for i in np.flatnonzero(~mask)], context="FACES"); bmesh.ops.translate(b, verts=b.verts, vec=[-o for o in off]); b.to_mesh(w); b.free(); return w
    body = sub(lab < 0, "tr_%s_body" % kind, (0, 0, 0)); wh = [(sub(lab == k, "tr_%s_w%d" % (kind, k), c[:3]), c) for k, c in enumerate(cen) if (lab == k).any()]; xf = max(c[0] for c in cen)
    for w in [body]:
        for i, q in enumerate(w.materials):
            if q and q.name in ("car_tail", "tail_lit"): w.materials[i] = bpy.data.materials["traffic_tail"]
            if q and q.name in ("lamp_drl", "car_lamp"): w.materials[i] = bpy.data.materials["traffic_head"]
    _P[kind] = (body, wh, xf); return _P[kind]
def traffic(name):
    kind, col = KIND[name]; import vehicles as v; body, wh, xf = proto(kind); C = scene.coll("Traffic"); r = bpy.data.objects.new(name, None); C.objects.link(r); b = bpy.data.objects.new(name + "_body", None); b.parent = r; C.objects.link(b); o = bpy.data.objects.new(name + "_mesh", body); o.color = (*v.PAINT[col], 1); o.parent = b; C.objects.link(o); W_ = []
    for k, (me, c) in enumerate(wh): w = bpy.data.objects.new("%s_w%d" % (name, k), me); w.parent = r; w.location = c[:3]; C.objects.link(w); W_.append((w, 0 if c[0] > xf - .3 else 2, c))
    return dict(root=r, body=b, parts=[o], wheels=W_)
def filmcar(name):
    n = {"hero": "hero", "pc1": "pc1", "pc2": "pc2"}[name]; r = bpy.data.objects[n]; b = bpy.data.objects[n + "_body"]; P_ = [o for o in b.children if o.type == "MESH"]; W_ = [(o, 0 if "_w0" in o.name else 2, (o.location.x, o.location.y, o.location.z)) for o in r.children if "_w" in o.name]; return dict(root=r, body=b, parts=P_, wheels=W_)
CARS = {}; OFF = []
def beacon(t, ph): u = (t * 1.9 + ph) % 1.0; return np.exp(-((u - .25) / .11) ** 2) + .7 * np.exp(-((u - .55) / .07) ** 2)
def carkeys(name, q, t, fr, sh):
    A = lambda k: SH.D["%s__%s" % (name, k)]; I = lambda k: np.interp(t, SH.T, A(k)); p = np.stack([np.interp(t, SH.T, A("p")[:, i]) for i in range(3)], 1); r = np.radians; p[:, 2] += hum(fr)
    curves(q["root"], name, lr(p, np.stack([r(I("gr")), -r(I("gp")), r(90 - I("h"))], 1)), fr); curves(q["body"], name + "_b", lr(np.stack([0 * t, 0 * t, I("he")], 1), np.stack([-r(I("br")), -r(I("bp")), 0 * t], 1)), fr); w = A("w"); st = -r(I("st"))
    for o, ax, c in q["wheels"]: k = ax + (0 if c[1] > 0 else 1); curves(o, o.name, [("rotation_euler", 1, np.interp(t, SH.T, w[:, k])), ("rotation_euler", 2, st if ax == 0 else 0 * st)], fr)
    br = I("brake"); f = np.arange(len(t)) - 1; hd = np.ones(len(t)) if "ignite" not in sh or name != "hero" else np.where(f < sh["ignite"], .0, np.where((f - sh["ignite"]) % 7 < 2, .35, 1.0) * (f < sh["ignite"] + 9) + (f >= sh["ignite"] + 9)); hd = np.where(t < -5.4, 0, hd) if name == "hero" else hd; on = np.ones(len(t)) if "siren" not in sh else (f >= sh["siren"]).astype(float); on = np.where(t < -3.3, 0, on)
    for o in q["parts"]:
        if name[:2] == "pc" or name == "hero": z = 0 * br; ch = [("color", 0, br), ("color", 1, hd), ("color", 2, on * beacon(t, 0) if name[:2] == "pc" else z), ("color", 3, on * beacon(t, .5) if name[:2] == "pc" else z)]
        else: ch = [("pass_index", 0, np.round(br))]
        curves(o, o.name, ch, fr)
    if name[:2] == "pc":
        for sg in (1, -1):
            ln = name + "_glow%d" % sg; L = bpy.data.objects.get(ln)
            if not L: L = bpy.data.objects.new(ln, bpy.data.lights.new(ln, "POINT")); L.data.color = (1.0, .035, .02); L.data.shadow_soft_size = .12; L.parent = q["body"]; L.location = (-.42, sg * .50, 1.66); s.collection.objects.link(L)
            curves(L.data, ln, [("energy", 0, on * beacon(t, 0 if sg > 0 else .5) * 240)], fr); L.visible_volume_scatter = bool(sh.get("air", True) and os.environ.get("AIR", "1") == "1")      # air=False: the haze does not catch the beacon (red noise in a dark shot)
        for o in q["parts"]: o.visible_volume_scatter = bool(sh.get("air", True) and os.environ.get("AIR", "1") == "1")
def camera(sh, t, fr):
    n = len(t); c = bpy.data.objects.get("film_cam") or bpy.data.objects.new("film_cam", bpy.data.cameras.new("film_cam"))
    if c.name not in s.collection.objects: s.collection.objects.link(c)
    s.camera = c; rng = np.random.default_rng(sum(map(ord, sh["name"]))); g = np.exp(-(np.arange(-9, 10) / 2.2) ** 2 / 2); g /= np.sqrt((g ** 2).sum()); g2 = np.exp(-(np.arange(-30, 31) / 9.) ** 2 / 2); g2 /= np.sqrt((g2 ** 2).sum()); nz = lambda: np.convolve(rng.normal(0, 1, n + 18), g, "valid") * .6 + np.convolve(rng.normal(0, 1, n + 60), g2, "valid") * .8; a = sh["shake"]; E, Q, F, D_ = [], [], [], []; prev = None
    for i in range(n):
        q = float(np.clip((i - 1) / max(sh["n"] - 1, 1), 0, 1)); e, l, f, ro = sh["cam"](t[i], q, i - 1); e, l = np.array(e, float), np.array(l, float); E.append(e); F.append(f); fw = Vector(l - e).normalized(); rt = fw.cross(Vector((0, 0, 1))).normalized(); up = rt.cross(fw); M = Matrix((rt, up, -fw)).transposed(); M = M @ Matrix.Rotation(math.radians(ro), 3, "Z"); eu = M.to_euler("XYZ", prev) if prev else M.to_euler("XYZ"); prev = eu; Q.append(eu[:]); D_.append(float(np.linalg.norm(np.array(SH.car(sh["focus"][0], t[i], *sh["focus"][1:])) - e)) if sh["focus"] else 30.0)
    E, Q, F, D_ = map(np.array, (E, Q, F, D_))
    if sh["name"] in ("cross", "chaseair", "parallel", "follow", "escape", "front"): g3 = np.exp(-(np.arange(-15, 16) / 5.) ** 2 / 2); g3 /= g3.sum(); E[:, 2] = np.convolve(np.pad(E[:, 2], 15, "edge"), g3, "valid")          # no steps where the ground below the camera changes (kerbs)
    tele = np.clip(F / 45, .12, 1.3); E = E + np.stack([nz(), nz(), nz()], 1) * .011 * a; Q = Q + np.stack([nz(), nz() * .6, nz()], 1) * math.radians(.17) * a * tele[:, None]
    floor = np.array([SH.gz(*e[:2]) for e in E]) + .16; E[:, 2] = np.maximum(E[:, 2], floor); c.data.sensor_fit = "HORIZONTAL"; c.data.sensor_width = 24.9; c.data.clip_start = .05; c.data.clip_end = 3000; lens = 24.9 / 2 / np.tan(np.radians(F) / 2); c.data.dof.use_dof = True; c.data.dof.aperture_fstop = sh["fstop"]; c.data.dof.aperture_ratio = 1.33; curves(c, "cam", lr(E, Q), fr); curves(c.data, "camd", [("lens", 0, lens), ("dof.focus_distance", 0, D_)], fr); return E
def build(i, smoke=None):
    sh = SH.S[i]; k, t = SH.times(sh); fr = k.astype(np.float32); clear(); E = camera(sh, t, fr); mid = E.mean(0)[:2]; vis = []
    for n in SH.NAMES:
        p = SH.D[n + "__p"]; d = min(np.hypot(*(np.array([np.interp(q, SH.T, p[:, 0]), np.interp(q, SH.T, p[:, 1])]) - mid)) for q in t[::8]); near = d < 260 and n not in sh.get('hide', ())
        if n not in CARS:
            if not near: continue
            CARS[n] = filmcar(n) if n in FILM else traffic(n)
        for o in [CARS[n]["root"], CARS[n]["body"], *CARS[n]["parts"], *[w[0] for w in CARS[n]["wheels"]]]: o.hide_render = bool(not near)
        if near: carkeys(n, CARS[n], t, fr, sh); vis.append(n)
        else: CARS[n]["root"].location = (0, 0, -60)
    for o in OFF: o.hide_render = False
    OFF.clear()
    for pre in sh.get("off", ()):
        for o in s.objects:
            if o.name.startswith(pre) and not o.hide_render: o.hide_render = True; OFF.append(o)
    props.keys(curves, sh, t, fr, i); s.frame_start, s.frame_end = 0, sh["n"] - 1; vol(i, sh); look.light(yaw=sh.get("sun", (None,))[0], el=sh.get("sun", (0, None))[1]); look.haze(sh.get("haze", float(os.environ.get("HAZE", ".0011")))); s.view_settings.exposure = float(os.environ.get("EV", ".55")) + sh.get("ev", 0); return vis
def vol(i, sh):
    o = bpy.data.objects.get("smoke"); d = os.path.abspath("chase/vdb/%s_0000.vdb" % sh["name"])
    if o: v = o.data; bpy.data.objects.remove(o); bpy.data.volumes.remove(v)
    if not glob.glob(d[:-9] + "_*.vdb") or os.environ.get("SMOKE") == "0": return
    v = bpy.data.volumes.new("smoke"); v.filepath = d; v.is_sequence = True; v.frame_duration = sh["n"] + 2; v.frame_start = 0; v.frame_offset = 0; v.sequence_mode = "EXTEND"; v.materials.append(bpy.data.materials["tyre_smoke"]); o = bpy.data.objects.new("smoke", v); s.collection.objects.link(o)
def materials():
    FC.led("traffic_tail", (1.0, .03, .012), [("index", 24.0)], (.42, .012, .010)); FC.led("traffic_head", (1.0, .95, .88), [("one", 9.0)], (.6, .61, .62))
    m, t = nodes.mk("tyre_smoke"); g = t.n("VolumePrincipled"); g.inputs["Color"].default_value = (.965, .962, .96, 1); g.inputs["Density"].default_value = .80; g.inputs["Density Attribute"].default_value = "density"; g.inputs["Anisotropy"].default_value = .35; o = t.n("OutputMaterial"); t.put(o.inputs["Volume"], g.outputs[0])
def settings(w, spp):
    scene.setup(spp, w, int(round(w * 804 / 1920 / 2)) * 2); s.render.fps = 24; f = s.render.image_settings; f.media_type = "IMAGE"; f.file_format = "OPEN_EXR"; f.color_mode = "RGB"; f.color_depth = "16"; f.exr_codec = "DWAA"; s.render.use_motion_blur = True; s.render.motion_blur_shutter = .5; s.render.use_persistent_data = True; c = s.cycles; c.max_bounces = 7; c.diffuse_bounces = 3; c.glossy_bounces = 3; c.transparent_max_bounces = 24; c.transmission_bounces = 4; c.volume_bounces = 3; c.sample_clamp_indirect = 5.0; c.adaptive_threshold = float(os.environ.get("ADAPT", ".02")); look.light(); look.haze(float(os.environ.get("HAZE", ".0016"))); s.view_settings.exposure = float(os.environ.get("EV", ".55"))
if __name__ == "__main__":
    A = sys.argv[sys.argv.index("--") + 1:]; out, which, w, spp, step = os.path.abspath(A[0]), A[1], int(A[2]), int(A[3]), int(A[4]); os.makedirs(out, exist_ok=True); part, parts = map(int, (A[5] if len(A) > 5 else "0/1").split("/")); import vehicles as v; v.materials(); nodes.calibrate("data/matgain.json"); FC.materials(); materials(); settings(w, spp); props.setup(); crew.setup(); t0 = time.time(); TT = [t0]; bpy.app.handlers.render_post.append(lambda *a: (TT.append(time.time()), print("FRAME %d %.1f s" % (s.frame_current, TT[-1] - TT[-2]), flush=True))); names = [q["name"] for q in SH.S]
    todo = range(len(SH.S)) if which == "all" else [names.index(q) if q in names else int(q) - 1 for q in which.split(",")]
    for j, i in enumerate(todo):
        sh = SH.S[i]; todo_f = list(range(0, sh["n"], step)); m = len(todo_f); todo_f = todo_f[m * part // parts:m * (part + 1) // parts]; fr_ = list(map(int, os.environ.get("FR", "0:99999").split(":"))); todo_f = [f for f in todo_f if fr_[0] <= f <= fr_[1] and not os.path.exists("%s/%02d_%s_%04d.exr" % (out, i + 1, sh["name"], f))]
        if not todo_f: continue
        if os.environ.get('MAXF'): todo_f = todo_f[:int(os.environ['MAXF'])]
        vis = build(i); TT.append(time.time()); print("FILM %s built %.0f s, cars %s" % (sh["name"], time.time() - t0, " ".join(vis)), flush=True); a, b = todo_f[0], todo_f[-1]; s.frame_start, s.frame_end, s.frame_step = a, b, step; s.render.use_overwrite = False; s.render.filepath = "%s/%02d_%s_" % (out, i + 1, sh["name"]); bpy.ops.render.render(animation=True); print("FILM %s done %.0f s (%d frames)" % (sh["name"], time.time() - t0, len(todo_f)), flush=True)
    print("FILM all done", flush=True)
