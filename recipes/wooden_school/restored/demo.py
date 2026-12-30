r"""Smallest use of this folder: the damaged demo wall and the same wall renewed, a desk, a clock and an organ, a cherry tree -> one picture
  blender -b --factory-startup -P demo.py -- <out.png>
Left: the ruin as measured; right: the same data through renew().  furn.build() and rest_rooms / rest_roof hold the layout of ONE school (numbers of that site)."""
import bpy, sys, os, math, copy, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env, dsl, walls, mats, scene, rest_mats, renew, furn, sakura; from env import *; from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True); mats.build_all(); rest_mats.build(); s = bpy.context.scene
def wall(x):
    w = dsl.Wall("demo%d" % x, "E", "x", 0.0, out=1); w.posts([x, x + 1.82, x + 3.64], -.1, 3.0).rail(x, x + 3.64, .85, .95).rail(x, x + 3.64, 1.95, 2.07).rail(x, x + 3.64, 2.9, 3.0)
    w.sash(x + .07, x + .92, .95, 1.95, 2, 3, "cc/cd/.c").sash(x + .90, x + 1.75, .95, 1.95, 2, 3, "cc/fx/cs", n=.04)
    w.wains(x + .07, x + 1.75, 0, .85, 1, w=.24, miss=(3,)).clap(x + 1.89, x + 3.57, 0, 1.95, 1, miss=((x + 2.4, x + 3.3, 3),)).plaster(x + 1.89, x + 3.57, 2.07, 2.9, 0).plaster(x + .07, x + 1.75, 2.07, 2.9, 0); return w
a, c = wall(0), wall(-4.2); renew.renew(c)                                       # the camera looks along -y: +x is on the left
b = Bag("ruin"); walls.WB(b, a).build(); scene.emit(b, "Ruin"); n = Bag("new"); renew.WB(n, c).build()
furn.desk(n, (-1.3, 1.5), 0.0, rot=80); furn.organ(n, (-3.2, 1.2, 0.0), 180); furn.clock(n, (-3.3, .06, 2.45), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]))
g = 14.0; quad(n, "n_earth", np.array([[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]], float)); rest_mats.rename(n); scene.emit(n, "New"); sakura.parts(); sakura.sakura(0, -1.0, -5.5, 0.0, 6.2, 3.7)
s.world = bpy.data.worlds.new("w"); s.world.use_nodes = True; s.world.node_tree.nodes["Background"].inputs[0].default_value = (.62, .76, .95, 1); sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); sun.data.energy = 3.0; sun.data.angle = .05; sun.rotation_euler = (math.radians(-48), 0, math.radians(28)); s.collection.objects.link(sun)
c = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); c.location = (-.3, 9.2, 1.9); c.data.lens = 30; c.rotation_mode = "QUATERNION"; c.rotation_quaternion = (Vector((-.3, 0, 2.0)) - c.location).to_track_quat("-Z", "Y"); s.collection.objects.link(c); s.camera = c
print("demo ok", b.count(), n.count(), sorted(n.d)); s.render.engine = "CYCLES"; s.cycles.samples = 48; s.render.resolution_x, s.render.resolution_y = 1200, 750; s.view_settings.view_transform = "AgX"; s.render.filepath = os.path.abspath(sys.argv[-1]); bpy.ops.render.render(write_still=True)
