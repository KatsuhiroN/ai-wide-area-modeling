"""Bags -> Blender objects, light, camera"""
import bpy, math, os, numpy as np
from mathutils import Matrix, Vector
HERE = os.environ.get("SITE", os.getcwd())                                                        # project folder with work/ (zones, figs, trees, plants)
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
    me.update(calc_edges=True); me.validate(clean_customdata=False); me.set_sharp_from_angle(angle=math.radians(43)); return me
SMOOTH = ("tube",)
def emit(bag, colname, smooth=()):
    c = coll(colname); out = []
    for mat in bag.d:
        V, L, T, UV, R, S = bag.arrays(mat); me = make_mesh("%s_%s" % (bag.name, mat), V, L, T, UV, R, S); m = bpy.data.materials.get(mat)
        if m is None: print("!! material missing", mat)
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
SUN_YAW, SUN_EL = 239.5, 41.0
def light(sun=3.2, sky=1.0, soft=1.6):
    """afternoon sun (heading 239.5 deg, 41 deg up: from the glare in 12 panoramas) through thin cirrus; the cirrus pattern is procedural"""
    from nodes import NT
    s = bpy.context.scene; w = bpy.data.worlds.get("sky") or bpy.data.worlds.new("sky"); s.world = w; w.use_nodes = True; w.node_tree.nodes.clear(); t = NT(w.node_tree)
    d = t.n("TexCoord").outputs["Generated"]; g = t.sep(d); z = t.m("MAXIMUM", g[2], 0.0); base = t.mix(t.step(z, 0.0, 0.75), (.33, .56, .84), (.062, .215, .53)); base = t.mix(t.step(z, 0.0, .16, .75, 0.0), base, (.58, .73, .88)); pz = t.add(t.m("MAXIMUM", g[2], 0.02), .16); q0 = t.m("DIVIDE", g[0], pz); q1 = t.m("DIVIDE", g[1], pz)
    a = math.radians(SUN_YAW); e = math.radians(SUN_EL); rx = t.add(t.mul(q0, .80), t.mul(q1, .60)); ry = t.sub(t.mul(q1, .80), t.mul(q0, .60)); v = t.comb(t.mul(rx, .60), t.mul(ry, 1.0), 0.0); n = t.noise(v, 1.15, 9.0, .60, 1.1); n2 = t.noise(t.comb(t.mul(rx, 1.3), t.mul(ry, 3.0), 3.0), 1.5, 7.0, .66, .8); n3 = t.noise(t.comb(q0, q1, 7.0), .55, 4.0, .55); cl = t.step(t.add(t.mul(n, .72), t.add(t.mul(n2, .30), t.mul(n3, .25))), .53, .86)
    dn = t.n("VectorMath", operation="DOT_PRODUCT"); t.put(dn.inputs[0], d); dn.inputs[1].default_value = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)); gd = t.m("MAXIMUM", dn.outputs["Value"], 0.0); cloud = t.mix(t.m("POWER", gd, 5.0), (.80, .87, .97), (1.7, 1.66, 1.58)); col = t.mix(t.mul(cl, .78), base, cloud); gl = t.m("MINIMUM", t.add(t.mul(t.m("POWER", gd, 90.0), 1.2), t.add(t.mul(t.m("POWER", gd, 14.0), .42), t.mul(t.m("POWER", gd, 4.0), .10))), 1.0); col = t.mix(gl, col, (3.0, 2.9, 2.75)); col = t.mix(t.step(g[2], 0.0, -0.02), col, (.16, .15, .13))
    lum = t.m("ADD", t.m("ADD", t.mul(t.sep(col)[0], .2126), t.mul(t.sep(col)[1], .7152)), t.mul(t.sep(col)[2], .0722)); lit_ = t.mix(.25, col, t.vscale((1.05, 1.0, .925), lum)); lp = t.n("LightPath"); col = t.mix(t.m("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"]), lit_, col)      # the thin cloud makes the light on the ground nearly neutral
    b = t.n("Background"); t.put(b.inputs[0], col); b.inputs[1].default_value = sky; o = t.n("OutputWorld"); t.put(o.inputs[0], b.outputs[0])
    so = bpy.data.objects.get("Sun")
    if not so: so = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); s.collection.objects.link(so)
    so.data.energy = sun; so.data.angle = math.radians(soft); so.data.color = (1.0, .93, .82); so.rotation_euler = (math.radians(90 - SUN_EL), 0, math.radians(180 - SUN_YAW + 0))
    v = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))); so.rotation_mode = "QUATERNION"; so.rotation_quaternion = v.to_track_quat("Z", "Y")
