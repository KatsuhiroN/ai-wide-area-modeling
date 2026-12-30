r"""Smallest use of the reference code in this folder: a pair of stone fences, a hexagonal lantern, steps, a copper hip roof with eaves,
a straw rope and a bronze lantern -> meshes with procedural materials -> a picture. Shows how the parts are called; the numbers are examples.
  blender -b --factory-startup -P demo.py -- <out.png>
The real scene has one function per part (stairs, gate, hall ...), each filling a Bag at measured places; a Bag becomes one mesh per material."""
import bpy, sys, os, math, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, mats, mats_base, stonework as S, hallparts as H
from core import Bag; from temple import HipRoof, flatroof, hip_ridge, eaves, box
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True); mats_base.base(); mats.site(); s = bpy.context.scene
def emit(bag, at=(0, 0, 0)):
    for mat in bag.d:
        V, L, T, UV, R, Q = bag.arrays(mat); me = bpy.data.meshes.new(mat); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(T)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(T)[:-1]].astype(np.int32)); me.uv_layers.new(name="uv").data.foreach_set("uv", UV.astype(np.float32).ravel())
        for nm, A in (("rnd", R), ("sp", Q)): me.attributes.new(nm, "FLOAT_VECTOR", "FACE").data.foreach_set("vector", np.ascontiguousarray(A, np.float32).ravel())
        me.update(calc_edges=True); me.validate(clean_customdata=False); me.set_sharp_from_angle(angle=math.radians(40)); m = bpy.data.materials.get(mat)
        if m is None: print("!! material missing", mat)
        me.materials.append(m); o = bpy.data.objects.new(bag.name + "_" + mat, me); o.location = at; s.collection.objects.link(o)
F = S.L2W((0, 0), 0); flat = lambda x, y: 0.0; b = Bag("demo")
box(b, "gr_slab", -5, 5, -4.5, 5, -.2, 0); S.steps(b, "gr_step", F, [1.2, 1.5, 1.8], [.16, .32, .48], -1.6, 1.6)
for q in (-1, 1): S.balustrade(b, [(q * 1.9, -2.2), (q * 1.9, 1.0)], flat, h=1.10, kerb=(.24, .17), slat=(.178, .09), rail=(.215, .16), txt=-1)
S.kasuga(b, F, -3.4, -.6, 0.0, 12); H.bronze_lantern(b, (3.3, -.6, 0.0))
for x in (-1.7, 1.7):
    for y in (2.1, 3.9): box(b, "gate_post", x - .11, x + .11, y - .11, y + .11, .48, 3.0)
T = Bag("roof"); R = HipRoof(2.7, 1.9, 3.05, [(0, 0), (.6, .20), (1.2, .48), (1.9, .90)], lift=.14, lam=1.4, p=2.0)     # built round the origin
for sl in R.slopes(): flatroof(T, R, sl, "cu_roof", c=.18, step=.006); eaves(T, R, sl, .9)
for c in ((-1, -1), (1, -1), (-1, 1), (1, 1)): hip_ridge(T, "cu_kasa", R.hip(c, .06, 1.85), w=.12, h=.10, end=False)
box(b, "gr_step", -2.3, 2.3, 1.8, 4.6, 0, .48)
x = np.linspace(-1.75, 1.75, 60); H.rope(b, np.column_stack([x, np.full(60, 1.95), 2.55 - .16 * (1 - (x / 1.75) ** 2)]), .05)
emit(b); emit(T, (0, 3.0, 0)); print("demo", b.count(), T.count(), sorted(set(b.d) | set(T.d)))
s.world = bpy.data.worlds.new("w"); s.world.use_nodes = True; g = s.world.node_tree.nodes["Background"]; g.inputs[0].default_value = (.55, .68, .90, 1); g.inputs[1].default_value = .9
l = bpy.data.lights.new("sun", "SUN"); l.energy = 3.5; l.angle = .01; o = bpy.data.objects.new("sun", l); o.rotation_euler = (math.radians(48), 0, math.radians(-35)); s.collection.objects.link(o)
c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); c.data.lens = 26; c.location = (1.6, -7.2, 2.0); c.rotation_euler = (Vector((0, .8, 1.55)) - c.location).to_track_quat("-Z", "Y").to_euler(); s.collection.objects.link(c); s.camera = c
s.render.engine = "CYCLES"; s.cycles.samples = 48; s.cycles.use_denoising = True; s.render.resolution_x, s.render.resolution_y = 1200, 800; s.view_settings.view_transform = "AgX"
try:
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices(); s.cycles.device = "GPU"
    for d in p.devices: d.use = d.type == "OPTIX"
except Exception: pass                                                                     # no such GPU: the processor draws it
s.render.filepath = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.abspath("demo.png"); s.render.image_settings.file_format = "PNG"; bpy.ops.render.render(write_still=True)
