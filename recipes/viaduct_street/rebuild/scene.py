"""Bags -> Blender objects, light, camera, render"""
import json, bpy, json, math, os, numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = {int(k): v for k, v in json.load(open(os.path.join(HERE, "frames.json"))).items()}
def coll(name):
    c = bpy.data.collections.get(name)
    if not c: c = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c)
    return c
def make_mesh(name, V, L, T, UV, R=None, S=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(T)); st = np.r_[0, np.cumsum(T)[:-1]]; me.polygons.foreach_set("loop_start", st.astype(np.int32))
    try: me.polygons.foreach_set("loop_total", T.astype(np.int32))
    except Exception: pass
    uv = me.uv_layers.new(name="uv"); uv.data.foreach_set("uv", UV.astype(np.float32).ravel())
    for nm, A in (("rnd", R), ("sp", S)):
        if A is not None: a = me.attributes.new(nm, "FLOAT_VECTOR", "FACE"); a.data.foreach_set("vector", np.ascontiguousarray(A, np.float32).ravel())
    me.update(calc_edges=True); me.validate(clean_customdata=False); me.set_sharp_from_angle(angle=math.radians(38)); return me
SMOOTH = ("tube",)
def undefined(name): m = bpy.data.materials.new(name); m['undef'] = 1; return m
def emit(bag, colname, smooth=()):
    c = coll(colname); out = []
    for mat in bag.d:
        V, L, T, UV, R, S = bag.arrays(mat); me = make_mesh("%s_%s" % (bag.name, mat), V, L, T, UV, R, S); m = bpy.data.materials.get(mat)
        if m is None: m = bpy.data.materials.new(mat); m['undef'] = 1                                            # filled in when the module that defines it runs; build.py checks at the end
        me.materials.append(m); o = bpy.data.objects.new(me.name, me); c.objects.link(o); out.append(o)
        if mat in smooth: me.polygons.foreach_set("use_smooth", np.ones(len(T), bool))
    return out
def gpu():
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    bpy.context.scene.cycles.device = "GPU"
def setup(spp=96, w=950, h=700):
    s = bpy.context.scene; s.render.engine = "CYCLES"; gpu(); s.cycles.samples = spp; s.cycles.use_denoising = True; s.cycles.denoiser = "OPENIMAGEDENOISE"; s.cycles.use_adaptive_sampling = True; s.cycles.adaptive_threshold = 0.02; s.cycles.max_bounces = 10; s.cycles.diffuse_bounces = 6; s.cycles.glossy_bounces = 4; s.cycles.transparent_max_bounces = 48; s.cycles.transmission_bounces = 6; s.cycles.sample_clamp_indirect = 6.0; s.cycles.caustics_reflective = False; s.cycles.caustics_refractive = False
    try: s.cycles.denoising_use_gpu = True
    except Exception: pass
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100; s.render.image_settings.file_format = "PNG"; s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.render.film_transparent = False; s.unit_settings.system = "METRIC"; s.render.use_persistent_data = True
def cam(name="shot"):
    s = bpy.context.scene; o = bpy.data.objects.get(name)
    if not o: cd = bpy.data.cameras.new(name); o = bpy.data.objects.new(name, cd); s.collection.objects.link(o)
    s.camera = o; o.data.clip_start = 0.02; o.data.clip_end = 3000; return o
def aim(o, c, yaw, pitch, hfov):
    a, e = math.radians(yaw), math.radians(pitch); f = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))); r = Vector((math.cos(a), -math.sin(a), 0)); u = r.cross(f); o.matrix_world = Matrix(((r.x, u.x, -f.x, c[0]), (r.y, u.y, -f.y, c[1]), (r.z, u.z, -f.z, c[2]), (0, 0, 0, 1))); o.data.sensor_fit = "HORIZONTAL"; o.data.angle = math.radians(hfov)
RAW = False
try: KEYS = json.load(open(os.path.join(HERE, "work", "keys.json")))
except Exception: KEYS = {}
CAM_Z = 0.0
def shoot(spec, out, exposure=0.0, mat=None, step=5):
    """spec = frame:yaw:pitch:fov[:ev], the same as tools/look.py.  Linear render -> tone.py (camera-like local tone mapping); RAW = plain AgX.
    mat = file for the map of materials (index pass of the same render, every step-th pixel), for tools/matcal.py"""
    import tone, OpenImageIO as oiio
    e = spec.split(":"); f, y, p, v = [float(q) for q in e[:4]]; ev = float(e[4]) if len(e) > 4 else exposure; s = bpy.context.scene; im = s.render.image_settings; aim(cam(), FR[int(f)]["c"] if f < 9000 else json.load(open(os.path.join(HERE, "tools", "free.json")))[str(int(f))], y, p, v)
    if RAW: s.view_settings.exposure = ev; s.render.filepath = out; bpy.ops.render.render(write_still=True); return
    q = out[:-4] + ".exr"; names = [m.name for m in bpy.data.materials]
    if mat:
        for k, m in enumerate(bpy.data.materials): m.pass_index = k + 1
        s.view_layers[0].use_pass_material_index = True; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"
    else: im.file_format = "OPEN_EXR"; im.color_depth = "16"
    s.render.film_transparent = True; s.cycles.film_transparent_glass = True; im.color_mode = "RGBA"
    s.render.filepath = q; bpy.ops.render.render(write_still=True)
    if mat: im.media_type = "IMAGE"
    im.file_format = "PNG"; im.color_depth = "8"; B = [oiio.ImageBuf(q, k, 0) for k in range(oiio.ImageBuf(q).nsubimages)]; a = np.concatenate([b.get_pixels(oiio.FLOAT) for b in B], -1); ch = [c.split(".")[-2:] for b in B for c in b.spec().channelnames]; x = np.stack([a[..., next(i for i, c in enumerate(ch) if c[-1] == k and (len(c) == 1 or c[0] in ("Combined", "") or len(ch) <= 4))] for k in "RGBA"], -1).astype(np.float64); al = x[..., 3]; x = x[..., :3]; t = KEYS.get(":".join(e[:4])); sk = tone.skypic(x.shape[1], x.shape[0], y, p, v, KEYS.get(":".join(e[:4]) + "|sky") or (.258, .539, .783), os.path.join(HERE, "data", "clouds.exr"))
    s.render.film_transparent = False; r = tone.tone(x, ev=ev, alpha=al, sky=sk, **(tone.match(x, np.array(t), al, sk, KEYS.get(":".join(e[:4]) + "|lum")) if t else {})); o = oiio.ImageOutput.create(out); o.open(out, oiio.ImageSpec(r.shape[1], r.shape[0], 3, "uint8")); o.write_image(np.ascontiguousarray(np.round(np.clip(r, 0, 1) * 255).astype(np.uint8))); o.close()
    if mat:
        i = next(i for i, c in enumerate(ch) if any("IndexMA" in q or "Material Index" in q for q in c)); h, w = a.shape[:2]; M = np.round(a[..., i]).astype(np.int16)[step // 2::step, step // 2::step] - 1; M[np.isin(M, [k for k, n in enumerate(names) if n.startswith("glass")])] = -1; np.savez(mat, m=M[:h // step, :w // step], names=np.array(names), step=step)
SUN_YAW, SUN_EL = 20.0, 67.0
def light(sun=4.4, sky=1.05, soft=.55, neutral=(.95, .45), lift=(1.15, .82)):
    """August noon: clear sun, blue sky (colour read from the photos, nearly the same at every height), cumulus computed as volumes (cloudgen.py -> data/clouds.exr), haze at the horizon.
    The light on the scene is the same sky made whiter towards the horizon (haze, bright surroundings) and left blue overhead: measured from the colour of shaded
    ground against shaded piers in the photos (work/ratio.py)"""
    from nodes import NT
    s = bpy.context.scene; w = bpy.data.worlds.get("sky") or bpy.data.worlds.new("sky"); s.world = w; w.use_nodes = True; w.node_tree.nodes.clear(); t = NT(w.node_tree); a = math.radians(SUN_YAW); e = math.radians(SUN_EL); sd = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))
    d = t.n("TexCoord").outputs["Generated"]; g = t.sep(d); z = t.m("MAXIMUM", g[2], 0.0); base = t.mix(t.step(z, .10, .95), (.285, .60, 1.10), (.205, .440, .90)); base = t.mix(t.m("POWER", t.sub(1.0, t.m("MINIMUM", z, 1.0)), 10.0), base, (.58, .83, 1.10))
    u = t.m("MULTIPLY_ADD", t.m("ARCTAN2", g[0], g[1]), 1 / (2 * math.pi), .5); v = t.m("MULTIPLY_ADD", t.m("ARCSINE", t.m("MINIMUM", z, 1.0)), 2 / math.pi * .996, .002); im = t.n("TexImage"); im.image = bpy.data.images.get("clouds.exr") or bpy.data.images.load(os.path.join(HERE, "data", "clouds.exr")); im.interpolation = "Cubic"; t.put(im.inputs[0], t.comb(u, v, 0.0)); al = im.outputs["Alpha"]
    hz = t.m("SQRT", t.sub(1.0001, t.mul(z, z))); ce = t.m("DIVIDE", t.add(t.mul(g[0], .999), t.mul(g[1], .044)), hz); al = t.mul(al, t.sub(1.0, t.step(ce, .45, .68)))      # hardly a cloud between headings 35 and 115 in the photos
    dn = t.n("VectorMath", operation="DOT_PRODUCT"); t.put(dn.inputs[0], d); dn.inputs[1].default_value = sd; gd = t.m("MAXIMUM", dn.outputs["Value"], 0.0)
    far = t.step(z, .015, .20); cc = t.vscale(im.outputs["Color"], t.mul(1.75, al)); cc = t.mix(far, t.vscale((1.05, 1.22, 1.38), al), cc); fade = t.mul(t.step(z, .004, .06), t.add(.62, t.mul(far, .38))); col = t.vadd(t.vscale(base, t.sub(1.0, t.mul(al, fade))), t.vscale(cc, fade))
    gl = t.add(t.mul(t.m("POWER", gd, 700.0), 30.0), t.add(t.mul(t.m("POWER", gd, 60.0), .9), t.mul(t.m("POWER", gd, 9.0), .20))); col = t.mix(1.0, col, t.comb(gl, t.mul(gl, .985), t.mul(gl, .95)), "ADD"); col = t.mix(t.step(g[2], -.002, -.05), col, (.20, .20, .19))
    lum = t.add(t.add(t.mul(t.sep(col)[0], .2126), t.mul(t.sep(col)[1], .7152)), t.mul(t.sep(col)[2], .0722)); up = t.step(z, .15, .65); lit = t.vscale(t.mix(t.add(neutral[0], t.mul(up, neutral[1] - neutral[0])), col, t.vscale((.965, 1.0, 1.065), lum)), t.add(lift[0], t.mul(up, lift[1] - lift[0]))); lp = t.n("LightPath"); gls = t.vscale(t.mix(.45, col, t.vscale((1.0, 1.0, 1.0), lum)), .42); col = t.mix(lp.outputs["Is Camera Ray"], t.mix(lp.outputs["Is Glossy Ray"], lit, gls), col)      # the photos compress the bright sky: mirrored on glass and paint it is much darker than the sky itself
    b = t.n("Background"); t.put(b.inputs[0], col); b.inputs[1].default_value = sky; o = t.n("OutputWorld"); t.put(o.inputs[0], b.outputs[0]); so = bpy.data.objects.get("Sun")
    if not so: so = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); s.collection.objects.link(so)
    so.data.energy = sun; so.data.angle = math.radians(soft); so.data.color = (1.0, .977, .905); so.rotation_mode = "QUATERNION"; so.rotation_quaternion = Vector(sd).to_track_quat("Z", "Y")
