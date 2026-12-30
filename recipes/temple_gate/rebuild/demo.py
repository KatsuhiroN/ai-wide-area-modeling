r"""Smallest use of the reference code in this folder: a hipped and a gabled tile roof with rafters, bracket sets and railings, and some plants.
  blender -b --factory-startup -P demo.py -- <out folder> [temple] [plants] [statue]          (about half a minute each; statue: run kannon.py first)
The real scene has one module per building that measures out the parts of temple.py and fills an LBag (local frame of the building, with the
slight tilt of the survey); a Bag becomes one mesh per material (scene.emit).  core.py is the one of recipes/wooden_school/rebuild."""
import bpy, sys, os, time, numpy as np
sys.dont_write_bytecode = True; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.append(os.path.join(H, "..", "..", "wooden_school", "rebuild"))
A = sys.argv[sys.argv.index("--") + 1:]; out = os.path.abspath(A[0]); what = A[1:] or ["temple", "plants"]; os.makedirs(out, exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True)
import scene, mats; from core import *; from temple import *
from flora import *
t0 = time.time(); mats.build_all()
def ground(name, mat, x, y=0): b = LBag(name); slab(b, mat, [(x - 14, y - 14), (x + 14, y - 14), (x + 14, y + 14), (x - 14, y + 14)], -.2, 0); scene.emit(b, name)
if "temple" in what:
    ground("yard", "asphalt", 4); b = LBag("t"); R = HipRoof(5.4, 4.0, 4.05, [(0, 0), (1, .38), (2, .86), (3, 1.45), (4, 2.2)], lift=.42, lam=3.2, p=2.3, gx=3.4)                                     # half sizes at the eaves, height, slope profile (distance from the eave, rise)
    for sl in R.slopes(): hongawara(b, R, sl, w=.29, r=.07, c=.32); zt, zb = eaves(b, R, sl, 1.75, capm="gofun_dirty", tip="gate_dark")                                                             # round and flat tiles; two tiers of rafters
    for s in ((-1, -1), (1, -1), (-1, 1), (1, 1)): hip_ridge(b, "cu_brown", R.hip(s, .15), endm="cu_dark", gold="gold"); hip_rafter(b, R, s, 1.75, zt, zb)
    zr = float(R.z(0, 0)); sweep(b, "cu_brown", [(-3.5, 0, zr - .05), (0, 0, zr - .05), (3.5, 0, zr - .05)], ridge_prof(.36, .62, 5, .09)); [onigawara(b, "cu_dark", (s * 3.52, 0, zr), (s, 0, 0), .5, .6, gold="gold") for s in (-1, 1)]
    for x in (-3.68, -1.28, 1.28, 3.68): tube(b, "gate_post", [(x, -2.1, 0), (x, -2.1, 2.9)], .2, 20); bracket(b, (x, -2.1, 2.9), (0, -1), 1.0, 1); nose(b, "gate_wood", (x + .2, -2.1, 2.6), (1, 0), .4, .24, .14)
    kaerumata(b, "gate_wood", (0, -2.1, 2.95), (1, 0), .8, .32, .08, "gofun"); koryo(b, "gate_wood", (-1.1, -2.1, 2.7), (1.1, -2.1, 2.7)); picket_fence(b, (-3.5, -2.1), (-1.5, -2.1), 0.1, 1.05); kouran(b, [(-6, -2), (-6, -4), (-3, -4)], .5, white="gofun"); giboshi_post(b, "hall_brown", (-6, -4.6, 0)); lattice(b, "lattice_br", 1.6, 3.4, .1, 2.2, -2.1, 14, 3)
    c = LBag("u", 0, (9.5, 0, 0)); G = GableRoof(3, 2.6, 2.6, [(0, 0), (1.3, .62), (2.6, 1.15)]); [sangawara(c, G, sl) for sl in G.slopes()]; z2 = float(G.z(0, 0)); sweep(c, "kawara_dk", [(-3, 0, z2 - .03), (0, 0, z2 - .03), (3, 0, z2 - .03)], ridge_prof(.28, .30, 4, .07)); onigawara(c, "kawara_dk", (-3.05, 0, z2), (-1, 0, 0), .4, .4, horns=1); box(c, "plaster_yel", -2.4, 2.4, -2, 2, 0, 2.7)
    [scene.emit(q, "temple") for q in (b, c)]
if "plants" in what:
    X = 40; ground("lawn", "lawn", X); library()
    shrub("maki", "p", "maki", [(X + rr(-.6, .6), rr(-.6, .6), 1 + .45 * i, *[rr(.35, .55)] * 2, rr(.24, .32)) for i in range(5)], 330, (.8, 1.15), core=.80); shrub("azalea", "p", "azalea", [(X + 2, 0, .3, .6, .6, .45)], 900, ground=0); hedge("hedge", "p", "hedge", (X - 6, X - 2, 1.0, 1.7, 0, 1.4), 420)      # clipped shapes = ellipsoids (padfit.py) clothed with twigs round a dark core
    tree("bare", "p", [[(X + 5, 3, 0), (X + 5, 3.1, 1.6), (X + 5.1, 3, 2.6)], [(X + 5.1, 3, 2.6), (X + 4.4, 3.1, 3.7), (X + 4.2, 3.3, 4.8)], [(X + 5.1, 3, 2.6), (X + 5.7, 2.9, 3.8), (X + 6.2, 2.7, 5.2)]], crown((X + 5, 3, 5), (2.6, 2.6, 2.2), 240, 9), .16, "bark_keyaki", "bare", per=2, flat=0, spread=.5, up=.3, hold=.78, seg=.32, jit=.013, bend=.16, rtip=.0032, expo=2.2)                    # real scene: crown() replaced by the points of treecloud.py
    tree("plum", "p", [[(X - 3, 4, 0), (X - 2.8, 4, 1.2), (X - 3.1, 4.1, 1.9)]], crown((X - 3, 4, 2.9), (1.8, 1.8, 1.0), 200, 9), .13, "bark_plum", "plum", per=2, flat=0, spread=.7, up=.4)
    g = RNG.uniform((X - 5, -5), (X + 6, 2), (16000, 2)); scatter("turf", "p", "turf", np.c_[g, np.zeros(len(g))], upright(len(g)), RNG.uniform(.8, 1.4, len(g)))
if "statue" in what:
    ground("plaza", "granite", 80); q = np.load(os.path.join(scene.HERE, "work", "figs", "kannon2.npz")); me = bpy.data.meshes.new("statue"); me.from_pydata((q["V"] + [80, 0, 0]).tolist(), [], q["F"].tolist()); me.materials.append(bpy.data.materials["bronze"]); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); bpy.context.scene.collection.objects.link(bpy.data.objects.new("statue", me))
print("## built %.0f s" % (time.time() - t0)); scene.setup(48, 1200, 750); scene.light(); cam = scene.cam(); s = bpy.context.scene; s.view_settings.exposure = 0.4
for n, p, yaw, pitch, fov in [v for v in (("temple", (1, -13, 2.2), 0, 8, 65), ("temple_eaves", (-4.5, -7, 1.6), 25, 28, 60), ("plants", (41, -6.5, 1.7), 8, 5, 75), ("statue", (80, -5.2, 1.5), 0, -1, 50)) if v[0].split("_")[0] in what]:
    scene.aim(cam, p, yaw, pitch, fov); s.render.filepath = os.path.join(out, n + ".png"); bpy.ops.render.render(write_still=True); print("##", s.render.filepath, "%.0f s" % (time.time() - t0))
