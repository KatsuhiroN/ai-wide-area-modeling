r"""Smallest use of the code in this folder: one invented, dressed person -> a picture.
  set PEOPLE_DIR=<work folder>          (caches and draped clothes; default .\people_work)
  python masks.py                       (once; needs numpy and Pillow and the data of the MPFB add-on)
  blender -b --factory-startup -P demo.py -- <out.png> [t1_point | p14_listen | ...]          (<person>_<pose>, see CAST and Char.pose in people.py)
Order: human.py body + rig -> people.py measures, garments, pose -> simcloth.py drapes the garments from the rest pose into the working pose
-> people_build.py collars, belts, buttons, skin that can be seen, hair -> update(t).  Only the finished, dressed person is ever drawn."""
import bpy, sys, os, math, numpy as np
sys.dont_write_bytecode = True; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "rebuild")]
from mathutils import Vector
A = sys.argv[sys.argv.index("--") + 1:]; key = A[1] if len(A) > 1 else "t1_point"; cid, pose = key.split("_")
import people as PP, simcloth
if not os.path.exists(os.path.join(PP.CLOTH, key + ".npz")): print("draped", simcloth.run(key), flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
import mats; mats.build_all()                                                 # the node helpers and wood colours of ../rebuild
import people_mats, people_build as PB
people_mats.build()
for n in ("n_book1", "n_book2", "n_page", "n_print", "n_pencil", "n_bamboo"):   # things in the hands: plain colours here
    if n not in bpy.data.materials: people_mats.simple(n, dict(n_page=(.6, .56, .45), n_print=(.5, .47, .38), n_bamboo=(.35, .22, .10)).get(n, (.08, .10, .14)))
c = PP.CAST[cid]; c["yaw"] = 20; [c.update({k: (0, 0, 0)}) for k in ("seat", "at") if c.get(k) is not None]; p = PB.Person(cid, pose); p.update(1.0)
s = bpy.context.scene
def box(n, lo, hi):
    me = bpy.data.meshes.new(n); me.from_pydata([(x, y, z) for z in (lo[2], hi[2]) for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))], [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]); o = bpy.data.objects.new(n, me); s.collection.objects.link(o); return o
seat = c.get("seat") is not None; box("floor", (-4, -4, -.05), (4, 4, 0)); seat and box("bench", (-.25, -.13, 0), (.25, .17, p.c.seat - .004))
s.world = bpy.data.worlds.new("w"); s.world.use_nodes = True; s.world.node_tree.nodes["Background"].inputs[0].default_value = (.7, .8, 1, 1); s.world.node_tree.nodes["Background"].inputs[1].default_value = .5
for l, e, z in (((-2.6, -3.0, 3.0), 160, 2.0), ((2.6, 2.2, 2.6), 90, 1.4)): d = bpy.data.lights.new("L", "AREA"); d.energy = e; d.size = z; o = bpy.data.objects.new("L", d); o.location = l; o.rotation_euler = (Vector((0, 0, .8)) - Vector(l)).to_track_quat("-Z", "Y").to_euler(); s.collection.objects.link(o)
z = .62 if seat else .9; cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); cam.location = (-.9, -2.7 if seat else -3.6, z + .35); cam.rotation_euler = (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = 50; s.collection.objects.link(cam); s.camera = cam
s.render.engine = "CYCLES"; s.cycles.samples = 48; s.render.resolution_x = s.render.resolution_y = 800; s.render.filepath = os.path.abspath(A[0]); bpy.ops.render.render(write_still=True); print("wrote", A[0])
