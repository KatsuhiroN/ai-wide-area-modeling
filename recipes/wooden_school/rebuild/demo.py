r"""Smallest use of the reference code in this folder: one measured wall -> meshes with the weathered materials -> a picture.
  blender -b --factory-startup -P demo.py -- <out.png>
The real scene has about 30 such walls in data files (read from plane_rect.py pictures), and one function per part (roof, floors, hut ...)
that fills a Bag; a Bag becomes one mesh per material. warp.py holds the measured lean and sag of ONE building: replace it for another."""
import bpy, sys, os, math, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, dsl, walls, mats
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True); mats.build_all(); s = bpy.context.scene
def emit(bag):
    """same as scene.emit of the case: one mesh per material, attributes rnd (per piece) and sp for the materials"""
    for mat in bag.d:
        V, L, T, UV, R, S = bag.arrays(mat); me = bpy.data.meshes.new(mat); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(T)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(T)[:-1]].astype(np.int32)); me.uv_layers.new(name="uv").data.foreach_set("uv", UV.astype(np.float32).ravel())
        for nm, A in (("rnd", R), ("sp", S)): me.attributes.new(nm, "FLOAT_VECTOR", "FACE").data.foreach_set("vector", np.ascontiguousarray(A, np.float32).ravel())
        me.update(calc_edges=True); me.validate(clean_customdata=False); me.set_sharp_from_angle(angle=math.radians(43)); me.materials.append(bpy.data.materials[mat]); s.collection.objects.link(bpy.data.objects.new(mat, me))
w = dsl.Wall("demo", "E", "x", 0.0, out=1)                                              # runs along x at y = 0; heights in metres
w.posts([0, 1.82, 3.64], -.1, 3.0).rail(0, 3.64, .85, .95).rail(0, 3.64, 1.95, 2.07).rail(0, 3.64, 2.9, 3.0)
w.sash(.07, .92, .95, 1.95, 2, 3, "cc/cd/.c").sash(.90, 1.75, .95, 1.95, 2, 3, "cc/fx/cs", n=.04)   # panes from the top row: c clear, d dirty, x cracked, s shards, . none; boards missing: (from, to, course)
w.wains(.07, 1.75, 0, .85, 1, w=.24, miss=(3,)).clap(1.89, 3.57, 0, 1.95, 1, miss=((2.4, 3.3, 3),)).plaster(1.89, 3.57, 2.07, 2.9, 0).plaster(.07, 1.75, 2.07, 2.9, 0)
b = core.Bag("demo"); walls.WB(b, w).build(); emit(b); print("demo", b.count(), sorted(b.d))
s.world = bpy.data.worlds.new("w"); s.world.use_nodes = True; s.world.node_tree.nodes["Background"].inputs[0].default_value = (.75, .8, .9, 1); sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); sun.data.energy = 2.5; sun.rotation_euler = (math.radians(-50), 0, math.radians(30)); s.collection.objects.link(sun)
c = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); c.location = (.8, 6.4, 1.6); c.rotation_mode = "QUATERNION"; c.rotation_quaternion = (Vector((1.82, 0, 1.45)) - c.location).to_track_quat("-Z", "Y"); s.collection.objects.link(c); s.camera = c
s.render.engine = "CYCLES"; s.cycles.samples = 48; s.render.resolution_x, s.render.resolution_y = 900, 700; s.render.filepath = os.path.abspath(sys.argv[-1]); bpy.ops.render.render(write_still=True)
