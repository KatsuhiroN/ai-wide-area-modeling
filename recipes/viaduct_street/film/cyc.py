"""Finished model along the path: blender -b --factory-startup -P anim/cyc.py -- a:b[:step] [k:n]    -> anim/cyc/%04d.exr (linear, transparent sky), toned by tones.py.   Same pipeline as making/day.py (tiles in one picture, plants out of sight removed); k:n = share of the shots"""
import sys, os, math, json, time; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/making", M + "/blender", M + "/tools"]; os.chdir(M); import numpy as np, bpy, scene, day
C = json.load(open(H + "/cams.json")); SH = np.array(C["shot"]); FI = [np.nonzero(SH == n)[0] for n in range(SH.max() + 1)]
day.SH = {"s%d" % n: (len(i),) for n, i in enumerate(FI)}
def pose(nm, k): i = int(FI[int(nm[1:])][min(k, len(FI[int(nm[1:])]) - 1)]); return np.array(C["cam"][i][3]), C["hd"][i], C["pt"][i], C["fov"]
day.pose = pose
if __name__ == "__main__" and "cyc.py" in " ".join(sys.argv):
    A = sys.argv[sys.argv.index("--") + 1:]; q = [int(v) for v in A[0].split(":")]; F = range(q[0], q[1] + 1, q[2] if len(q) > 2 else 1); spp = int(os.environ.get("SPP", 64)); nc, nr = map(int, os.environ.get("TILES", "4x2").split("x")); O = os.path.abspath(os.environ.get("OUT", H + "/cyc")); os.makedirs(O, exist_ok=True); todo = [f for f in F if not os.path.exists(O + "/%04d.exr" % f)]; shots = sorted({int(SH[f - 1]) for f in todo}); W, HH = C["w"], C["h"]
    if len(A) > 1: k, n = map(int, A[1].split(":")); shots = shots[k::n]
    for n in shots:
        t0 = time.time(); bpy.ops.wm.open_mainfile(filepath=M + "/work/scene.blend"); __import__("nodes").calibrate(M + "/data/matgain.json"); scene.setup(spp, W, HH); scene.light(); s = bpy.context.scene; nm = "s%d" % n; day.cull(nm); vis = __import__("vis"); vis.thin(*vis.load(n), trees=True); im = s.render.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"; im.color_mode = "RGBA"; im.exr_codec = "DWAA"; s.render.film_transparent = True; c = s.cycles; c.film_transparent_glass = True; c.max_bounces = 7; c.diffuse_bounces = 4; c.glossy_bounces = 3; c.transparent_max_bounces = 32; c.adaptive_threshold = .03
        i0 = int(FI[n][0]); L = [f - 1 - i0 for f in todo if SH[f - 1] == n]; T = O + "/_tmp%d" % n; os.makedirs(T + "/" + nm, exist_ok=True); print("R4 cyc shot %d, %d frames, ready after %.0f s" % (n, len(L), time.time() - t0), flush=True)
        for j in range(0, len(L), nc * nr):
            t = time.time(); B = L[j:j + nc * nr]; day.sheet(s, B, nc, W, HH, T, nm); [os.replace(T + "/%s/%04d.exr" % (nm, k), O + "/%04d.exr" % (k + i0 + 1)) for k in B]; print("R4 cyc %d-%d %.1f s, per frame %.2f s" % (B[0] + i0 + 1, B[-1] + i0 + 1, time.time() - t, (time.time() - t) / len(B)), flush=True)
    print("R4 cyc done")
