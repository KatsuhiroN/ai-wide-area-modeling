r"""Smallest use of the parts in this folder: one side of a tatami room (posts, lintel boards, shoji, fusuma, openwork transom, dado) with plain materials.
  python ranma.py <dir>                                                   the height map of the transom (once)
  blender -b --factory-startup -P demo.py -- <out.png> [<dir>/r_d.png]
The numbers are those of the house in RECIPE.md; for another house read the rows of every kind of door again (scripts/plane_rect.py)."""
import bpy, sys, os, math, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *; from ranma import relief
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; A = sys.argv[sys.argv.index("--") + 1:]
COL = dict(tim=(.20, .095, .045), plw=(.62, .57, .47), plg=(.20, .24, .16), lacq=(.0125, .0115, .0108), kumi=(.30, .16, .08), kumi_n=(.30, .18, .10), fusuma=(.62, .58, .50), wains=(.14, .06, .03), bd_or=(.26, .10, .04), ranma=(.26, .11, .04), ranma_bd=(.22, .09, .035), tatami=(.36, .27, .15), heri=(.06, .05, .045), pull_br=(.10, .07, .04), pull_sh=(.02, .02, .02))
def material(n):
    m = bpy.data.materials.new(n); m.use_nodes = True; t = m.node_tree; o = next(q for q in t.nodes if q.type == "OUTPUT_MATERIAL"); p = next(q for q in t.nodes if q.type == "BSDF_PRINCIPLED"); p.inputs["Base Color"].default_value = (*COL.get(n, (.3, .3, .3)), 1); p.inputs["Roughness"].default_value = .22 if n == "lacq" else .6
    if n.startswith("paper"):                                                                    # paper of a shoji: half of the light goes through.  Never one-sided and never "emission"
        d, l, x = t.nodes.new("ShaderNodeBsdfDiffuse"), t.nodes.new("ShaderNodeBsdfTranslucent"), t.nodes.new("ShaderNodeMixShader"); c = (.52, .44, .32, 1) if n == "paper_ln" else (.80, .75, .64, 1); d.inputs[0].default_value = l.inputs[0].default_value = c; x.inputs[0].default_value = .55; t.links.new(d.outputs[0], x.inputs[1]); t.links.new(l.outputs[0], x.inputs[2]); t.links.new(x.outputs[0], o.inputs[0])
    if n.startswith("glass"): g = t.nodes.new("ShaderNodeBsdfTransparent"); r = t.nodes.new("ShaderNodeBsdfGlossy"); r.inputs["Roughness"].default_value = .02; x = t.nodes.new("ShaderNodeMixShader"); x.inputs[0].default_value = .08; t.links.new(g.outputs[0], x.inputs[1]); t.links.new(r.outputs[0], x.inputs[2]); t.links.new(x.outputs[0], o.inputs[0])
    return m
def emit(bag):
    for n in bag.d:
        V, L, T, UV, R, S = bag.arrays(n); me = bpy.data.meshes.new(n); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(T)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(T)[:-1]].astype(np.int32)); me.uv_layers.new(name="uv").data.foreach_set("uv", UV.astype(np.float32).ravel()); me.update(calc_edges=True); me.validate(); me.set_sharp_from_angle(angle=math.radians(43)); me.materials.append(material(n)); s.collection.objects.link(bpy.data.objects.new(n, me))
b = Bag("room"); K = 1.818; H, C = 1.757, 2.70                                                   # bay, underside of the lintel, ceiling (floor = top of the tatami = 0)
# a corner post belongs to one wall only and rails are 5 mm thinner than the posts: faces in one plane turn black or flicker
n = Wall(b, "y", 2 * K); [n.post(k * K, -.05, C) for k in range(3)]; N = ("y", 2 * K, -1)              # garden side: four shoji on two tracks, plaster above
[shoji_a(b, N, .06 + k * .885, .06 + (k + 1) * .885 + .03, .018 if k % 2 else -.018) for k in range(4)]; nageshi(b, N, .05, 2 * K - .05, H, H + .16); n.rail(0, 2 * K, H, H + .06, .10); n.fill(0, 2 * K, H + .06, C)
e = Wall(b, "x", 2 * K); [e.post(k * K, -.05, C) for k in range(2)]; E = ("x", 2 * K, -1); nageshi(b, E, .05, 2 * K - .05, H, H + .16); e.rail(0, 2 * K, H, H + .06, .10)      # partition: fusuma, above them the transom between two rails
[fusuma(b, E, .06 + k * .885, .06 + (k + 1) * .885 + .03, .016 if k % 2 else -.016, pulls=[.06 + k * .885 + (.10 if k % 2 else .82)]) for k in range(4)]; e.rail(0, 2 * K, 2.05, 2.096, .10); e.rail(0, 2 * K, 2.53, 2.59, .10); e.fill(0, 2 * K, H + .06, 2.05); e.fill(0, 2 * K, 2.59, C)
if len(A) > 1:
    for c in (K / 2, 1.5 * K):
        p0, p1, q0, q1 = c - .685, c + .685, 2.217, 2.421; [wb(b, "ranma_bd", E, *q, -.014, .014, .0015) for q in ((p0 - .10, p0, 2.166, 2.46), (p1, p1 + .10, 2.166, 2.46), (p0, p1, 2.166, q0), (p0, p1, q1, 2.46))]; relief(b, E, p0, p1, q0, q1, 0.0, A[1], depth=.0136, base=.0012, cell=.003, rim=(.05, .003))
w = Wall(b, "x", 0.0, pos="plg"); [w.post(k * K, -.05, C) for k in range(2)]; w.fill(0, 2 * K, 0, C); w.wains(1, .06, 2 * K - .06, 0, .62, 4); box(b, "plw", 0, 2 * K, 0, 2 * K, C, C + .02)
for x0, x1, y0, y1 in ((0, .5, 0, 1), (.5, 1, 0, 1), (0, 1, 1, 1.5), (0, 1, 1.5, 2), (1, 2, 0, .5), (1, 2, .5, 1), (1, 1.5, 1, 2), (1.5, 2, 1, 2)):                             # eight mats, the long cloth edges in black
    X0, X1, Y0, Y1 = (q * 2 * K / 2 for q in (x0, x1, y0, y1)); box(b, "tatami", X0 + .001, X1 - .001, Y0 + .001, Y1 - .001, -.05, 0, .003); lx = X1 - X0 > Y1 - Y0
    for q in (((X0, X1, Y0, Y0 + .03), (X0, X1, Y1 - .03, Y1)) if lx else ((X0, X0 + .03, Y0, Y1), (X1 - .03, X1, Y0, Y1))): box(b, "heri", *q, -.01, .0015, .0005)
emit(b); print("demo", b.count(), sorted(b.d))
s.world = bpy.data.worlds.new("w"); s.world.use_nodes = True; s.world.node_tree.nodes["Background"].inputs[0].default_value = (.75, .85, 1, 1); s.world.node_tree.nodes["Background"].inputs[1].default_value = 3
q = bpy.data.objects.new("Next room", bpy.data.lights.new("Next room", "AREA")); q.data.energy = 60; q.data.size = 2; q.location = (2 * K + 1.6, K, 2.3); q.rotation_euler = (0, math.radians(90), 0); s.collection.objects.link(q)
c = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); c.location = (.45, .25, 1.45); c.data.lens = 20; c.rotation_mode = "QUATERNION"; c.rotation_quaternion = (Vector((2.9, 2.75, 1.30)) - c.location).to_track_quat("-Z", "Y"); s.collection.objects.link(c); s.camera = c
s.render.engine = "CYCLES"; s.cycles.samples = 64; s.cycles.use_denoising = True; s.render.resolution_x, s.render.resolution_y = 1000, 750; s.view_settings.exposure = 1.0; s.render.filepath = os.path.abspath(A[0]); bpy.ops.render.render(write_still=True)
