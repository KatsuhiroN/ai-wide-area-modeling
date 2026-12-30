r"""The model as a plain solid ("clay") sequence: Workbench, one grey for everything, clear glass as a thin film, no textures, no bump, no scene light.
What it shows is geometry only, for comparison films (photo | render | solid) and for finding forms that were only painted on.

  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_solid.py SEQ @shot.json
SEQ = the keys of bl_seq.py (out, name, frames, part, path, shot, size, hide) and
       "clear": "glass_cl|bulb"      regex of the materials drawn as a thin film (10 %); frosted glass stays solid
       "grey": [.62, .615, .60], "background": [.055, .06, .068], "aa": "16", "group": 120
       "depth": dir, "depth_name": "shot01"      frames of bl_sheet.py with "depth" for the same path: scattered instances (grass, leaves, gravel) that no frame of the
                                      group can see are left out.  Case: 2.6 million instances, 3 times faster, at most 0.012 % of the pixels different
       "keep": "Far|Woods"            collections whose instances are never left out: single instances that are large (whole trees), whose foot may be hidden
Writes <name>_0001.png ...; finished pictures are left out when it is started again.  part i/n = every n-th group; Workbench hardly uses the GPU for such
scenes, so 3 or 4 processes side by side pay off.  The light is fixed to the world (key from above, side fill, a weak one from below): Blender's own
studio lights leave floors and ceilings nearly black.  Fine geometry flickers when the camera moves: smooth it with steady.py (--depth)."""
import bpy, os, re, json, math, time, numpy as np
from mathutils import Matrix
_c = globals()["SEQ"]; s = bpy.context.scene; r = s.render; out = os.path.abspath(_c["out"]); os.makedirs(out, exist_ok=True); name = _c.get("name", "f"); part, n_ = [int(v) for v in str(_c.get("part", "0/1")).split("/")]; PW, PH = _c.get("size", [1920, 1080]); P = json.load(open(_c["path"], encoding="utf-8")); P = P[_c["shot"]] if isinstance(P, dict) else P; a, b = _c.get("frames", [1, len(P)]); b = min(b, a + len(P) - 1); GRP = int(_c.get("group", 120)); pic = lambda f: os.path.join(out, "%s_%04d.png" % (name, f))
def rot(yaw, pitch): y, e = math.radians(yaw), math.radians(pitch); f = np.array([math.sin(y) * math.cos(e), math.cos(y) * math.cos(e), math.sin(e)]); q = np.array([math.cos(y), -math.sin(y), 0]); return np.stack([q, np.cross(q, f), -f], 1)
if _c.get("hide"):
    for o in bpy.data.objects:
        if re.search(_c["hide"], o.name): o.hide_render = True
s.animation_data_clear()                                                          # an exposure keyed per camera in the .blend would make the pictures pump
r.engine = "BLENDER_WORKBENCH"; r.resolution_x, r.resolution_y, r.resolution_percentage = PW, PH, 100; r.use_persistent_data = True; r.film_transparent = False; r.use_compositing = r.use_sequencer = False; r.use_motion_blur = False
cl = re.compile(_c["clear"]) if _c.get("clear") else None; grey = _c.get("grey", [.62, .615, .60])
for m in bpy.data.materials: m.diffuse_color = (*grey, .10 if cl and cl.search(m.name) else 1.0); m.metallic = 0; m.roughness = .55
d = s.display; h = d.shading; h.light = "STUDIO"; h.color_type = "MATERIAL"; h.show_specular_highlight = False; h.show_cavity = True; h.cavity_type = "BOTH"; h.cavity_ridge_factor = .6; h.cavity_valley_factor = 1.0; h.curvature_ridge_factor = .7; h.curvature_valley_factor = .8; h.show_shadows = False; h.show_object_outline = False; h.show_backface_culling = False; h.use_dof = False; h.show_xray = False; h.use_world_space_lighting = True; h.studiolight_rotate_z = 0
ps = bpy.context.preferences.system; ps.use_studio_light_edit = True; ps.light_ambient = (.13, .135, .15)
for l, (v, e, sm) in zip(ps.solid_lights, (((-.40, -.55, .85), .74, .10), ((.85, .30, .30), .30, .30), ((-.10, .25, -1.0), .26, .40), ((-.75, .60, .10), .10, .30))): k = math.sqrt(sum(q * q for q in v)); l.use = True; l.direction = (v[0] / k, v[2] / k, -v[1] / k); l.diffuse_color = (e, e, e); l.specular_color = (0, 0, 0); l.smooth = sm      # the axes of these lights are x, z, -y of the world
d.render_aa = str(_c.get("aa", "16")); d.matcap_ssao_distance = .25; d.matcap_ssao_attenuation = 1.0; d.matcap_ssao_samples = 32; s.view_settings.view_transform = "Standard"; s.view_settings.look = "None"; s.view_settings.exposure = 0; s.view_settings.gamma = 1; w = s.world or bpy.data.worlds.new("w"); s.world = w; w.color = _c.get("background", [.055, .06, .068])
cd = bpy.data.cameras.new("Solid"); o = bpy.data.objects.new("Solid", cd); s.collection.objects.link(o); s.timeline_markers.clear(); s.camera = o; cd.sensor_fit = "HORIZONTAL"; cd.clip_start, cd.clip_end = .04, float(_c.get("far", 10000)); o.rotation_mode = "QUATERNION"; last = None
for f in range(a, b + 1):
    x, y, z, yaw, pitch, hf = P[f - a][:6]; k = Matrix(rot(yaw, pitch).tolist()).to_quaternion(); k.negate() if last is not None and k.dot(last) < 0 else None; last = k.copy(); o.location = (x, y, z); o.rotation_quaternion = k; cd.lens = cd.sensor_width / 2 / math.tan(math.radians(hf) / 2); o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f); cd.keyframe_insert("lens", frame=f)
im = r.image_settings; im.media_type = "IMAGE"; im.file_format = "PNG"; im.color_mode = "RGB"; im.color_depth = "8"; im.compression = 15; groups = [list(range(q, min(b, q + GRP - 1) + 1)) for q in range(a, b + 1, GRP)][part::n_]
if _c.get("depth"):
    import OpenImageIO as oiio; from concurrent.futures import ThreadPoolExecutor
    dn = _c.get("depth_name", name); st = 4; pm = bpy.data.meshes.new("Visible"); po = bpy.data.objects.new("Visible", pm); s.collection.objects.link(po); po.hide_render = True; g = bpy.data.node_groups.new("Cull", "GeometryNodeTree"); g.interface.new_socket("G", in_out="INPUT", socket_type="NodeSocketGeometry"); g.interface.new_socket("G", in_out="OUTPUT", socket_type="NodeSocketGeometry"); L = g.links.new
    def nn(ty, **k):
        q = g.nodes.new(ty)
        for i, v in k.items(): setattr(q, i, v)
        return q
    gi, go, oi, px, dl, cp, sc, at, pp, ds = nn("NodeGroupInput"), nn("NodeGroupOutput"), nn("GeometryNodeObjectInfo", transform_space="RELATIVE"), nn("GeometryNodeProximity", target_element="POINTS"), nn("GeometryNodeDeleteGeometry", domain="INSTANCE"), nn("ShaderNodeMath", operation="GREATER_THAN"), nn("ShaderNodeMath", operation="MULTIPLY_ADD"), nn("ShaderNodeCombineXYZ"), nn("GeometryNodeInputPosition"), nn("ShaderNodeVectorMath", operation="DISTANCE")
    oi.inputs["Object"].default_value = po; L(oi.outputs["Geometry"], px.inputs[0]); L(pp.outputs[0], ds.inputs[0]); L(at.outputs[0], ds.inputs[1]); L(ds.outputs["Value"], sc.inputs[0]); sc.inputs[1].default_value = .03; sc.inputs[2].default_value = .7; L(px.outputs["Distance"], cp.inputs[0]); L(sc.outputs[0], cp.inputs[1]); L(gi.outputs[0], dl.inputs["Geometry"]); L(cp.outputs[0], dl.inputs["Selection"]); L(dl.outputs[0], go.inputs[0])      # keep what lies within .7 m + 3 % of the distance of a visible point
    kp = re.compile(_c.get("keep", r"$^")); INS = [q for q in s.objects if any(m.type == "NODES" for m in q.modifiers) and not any(kp.search(c.name) for c in q.users_collection)]
    for q in INS: q.modifiers.new("Cull", "NODES").node_group = g
    def seen(f):
        p = os.path.join(_c["depth"], "%s_%04d.exr" % (dn, f))
        if not os.path.exists(p): return None
        D = oiio.ImageBuf(p).get_pixels(oiio.FLOAT)[..., 3]; hh, ww = D.shape; D = D[st // 2::st, st // 2::st]; x, y, z, yaw, pitch, hf = P[f - a][:6]; k = math.tan(math.radians(hf) / 2) * 2 / ww; X, Y = np.meshgrid((np.arange(st // 2, ww, st) + .5 - ww / 2) * k, (hh / 2 - np.arange(st // 2, hh, st) - .5) * k); V = np.stack([X, Y, -np.ones_like(X)], -1); V /= np.linalg.norm(V, axis=-1, keepdims=True); m = D > 0; Q = (V[m] @ rot(yaw, pitch).T) * D[m][:, None] + (x, y, z); c = 2.0 ** np.ceil(np.log2(np.maximum(.10, .015 * D[m])))[:, None]; return np.concatenate([(np.floor(Q / c) + .5) * c, c], 1)
    def cull(B):
        F = sorted({max(a, B[0] - 2), *range(B[0], B[-1] + 1, 3), min(b, B[-1] + 2)})
        with ThreadPoolExecutor(8) as ex: A = list(ex.map(seen, F))
        ok = all(q is not None for q in A); Q = np.unique(np.concatenate(A).astype(np.float32), axis=0)[:, :3] if ok else np.zeros((0, 3), np.float32); pm.clear_geometry(); pm.vertices.add(len(Q)); pm.vertices.foreach_set("co", Q.ravel()); pm.update(); e = np.mean([P[f - a][:3] for f in B], 0)
        for i in range(3): at.inputs[i].default_value = float(e[i])
        for q in INS: q.modifiers["Cull"].show_render = ok
        return len(Q) if ok else "depth frames missing: everything drawn"
def wrote(sc, *_):
    f = sc.frame_current; p = tmp + "%04d.png" % f
    if os.path.exists(p): os.replace(p, pic(f))
bpy.app.handlers.render_write.append(wrote); done = skipped = 0; t00 = time.time()
for B in groups:
    todo = [f for f in B if not os.path.exists(pic(f))]; skipped += len(B) - len(todo)
    if not todo: continue
    t0 = time.time(); q = cull(B) if _c.get("depth") else "-"; tmp = os.path.join(out, "_part_%s_" % name); r.filepath = tmp + "####"; cut = [i for i in range(1, len(todo)) if todo[i] != todo[i - 1] + 1]
    for i, j in zip([0] + cut, cut + [len(todo)]): s.frame_start, s.frame_end, s.frame_step = todo[i], todo[j - 1], 1; bpy.ops.render.render(animation=True)      # one animation per gapless run: single frames would load the scene every time
    done += len(todo); print("SOLID %s %d-%d (%d)  visible points %s  %.2f s per frame" % (name, todo[0], todo[-1], len(todo), q, (time.time() - t0) / len(todo)), flush=True)
result = {"rendered": done, "already there": skipped, "missing": sum(not os.path.exists(pic(f)) for B in groups for f in B), "seconds": round(time.time() - t00), "out": out}
