"""Which places does a shot see?  blender -b --factory-startup -P anim/vis.py -- shot,shot,..   -> anim/vis/s%d.npz (P = visible places, d = distance to the camera), from the position pass of 24 small pictures of the finished model.
thin(P, d) then removes the plants that stand behind something: used by cyc.py and solid.py"""
import sys, os, json, time; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/making", M + "/blender", M + "/tools"]; os.chdir(M); import numpy as np, bpy, bmesh, scene, day, cyc; C, SH, FI = cyc.C, cyc.SH, cyc.FI
def visible(n):
    """places seen in the shot: position pass of 24 small pictures"""
    import OpenImageIO as oiio
    s = bpy.context.scene; W, HH, nc = 237, 324, 6; scene.setup(1, W, HH); s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False; s.cycles.max_bounces = 0; s.cycles.transparent_max_bounces = 24; s.view_layers[0].use_pass_position = True; im = s.render.image_settings; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"
    L = np.unique(np.linspace(0, len(FI[n]) - 1, 24).round().astype(int)).tolist(); got = {}; p0 = oiio.ImageBuf
    import OpenImageIO
    class Grab(Exception): pass
    O = H + "/vis"; e = O + "/s%d/_sheet_%d.exr" % (n, os.getpid()); os.makedirs(O + "/s%d" % n, exist_ok=True); org = OpenImageIO.ImageBuf
    def ib(*a): raise Grab()
    OpenImageIO.ImageBuf = ib
    try: day.sheet(s, L, nc, W, HH, O, "s%d" % n)
    except Grab: pass
    OpenImageIO.ImageBuf = org; k = org(e).nsubimages; P = None
    for i in range(k):
        b = org(e, i, 0); ch = b.spec().channelnames; ix = [j for c in "XYZ" for j, nme in enumerate(ch) if nme.endswith("Position." + c)]
        if len(ix) == 3: P = b.get_pixels(oiio.FLOAT)[..., ix]
    G = 8; w, h = W + 2 * G, HH + 2 * G; pts = []; dist = []
    for j, k in enumerate(L):
        t = P[(j // nc) * h + G:(j // nc) * h + G + HH, (j % nc) * w + G:(j % nc) * w + G + W].reshape(-1, 3); t = t[np.abs(t).sum(1) > 1e-6]; pts.append(t); dist.append(np.linalg.norm(t - np.array(C["cam"][FI[n][k]][3]), axis=1))
    im.media_type = "IMAGE"; os.remove(e); os.rmdir(O + "/s%d" % n); s.view_layers[0].use_pass_position = False; return np.concatenate(pts), np.concatenate(dist)
key = lambda I: (I[:, 0].astype(np.int64) + 40000) * 160001 ** 1 * 4001 + (I[:, 1].astype(np.int64) + 40000) * 4001 + I[:, 2].astype(np.int64) + 1000
def thin(P, d, trees=False):
    """keeps plant points whose cell (or a neighbour) holds a visible place: cells .5 m near the camera, 1.5 m beyond 40 m, 5 m beyond 140 m.  trees=True: every tree stays (shadows)"""
    N27 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]); K = []
    for lo, hi, c in ((0, 44, .5), (36, 150, 1.5), (130, 1e9, 5.0)): I = np.unique(np.floor(P[(d >= lo) & (d < hi)] / c).astype(np.int64), axis=0); K.append((c, np.unique(np.concatenate([key(I + o) for o in N27])) if len(I) else np.zeros(0, np.int64)))
    n0 = n1 = 0
    for o in list(bpy.data.collections["Plants"].all_objects) + list(bpy.data.collections["garden"].all_objects):
        if o.type != "MESH" or not any(m.type == "NODES" for m in o.modifiers): continue
        me = o.data; n = len(me.vertices); v = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", v); W = np.array(o.matrix_world); X = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]; k = np.zeros(n, bool); n0 += n
        if trees and me.polygons: n1 += n; continue
        for c, Q in K: k |= np.isin(key(np.floor(X / c)), Q)
        if not k.any(): bpy.data.objects.remove(o); continue
        if me.polygons: n1 += n; continue                                                                                # a tree with its trunk: whole or not at all
        n1 += int(k.sum())
        if not k.all():
            if me.users > 1: me = o.data = me.copy()
            b = bmesh.new(); b.from_mesh(me); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[i] for i in np.nonzero(~k)[0]], context="VERTS"); b.to_mesh(me); b.free()
    print("R5 plants %.2f M -> %.2f M" % (n0 / 1e6, n1 / 1e6), flush=True)
def far(n, R=35.0, e=1.6):
    """solid display only: tufts and twigs (a few pixels large) beyond R metres become fewer with the distance, always the same ones"""
    X0 = np.array([C["cam"][i][3] for i in FI[n][::6]]); n0 = n1 = 0; g = np.random.default_rng(5)
    for o in list(bpy.data.collections["Plants"].all_objects) + list(bpy.data.collections["garden"].all_objects):
        if o.type != "MESH" or o.data.polygons or not any(m.type == "NODES" for m in o.modifiers): continue
        me = o.data; m = len(me.vertices); v = np.empty(m * 3, np.float32); me.vertices.foreach_get("co", v); W = np.array(o.matrix_world); X = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]; d = np.full(m, 1e9)
        for c in X0: d = np.minimum(d, np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]))
        k = g.random(m) < (R / np.maximum(d, 1)) ** e; n0 += m; n1 += int(k.sum())
        if k.all(): continue
        if not k.any(): bpy.data.objects.remove(o); continue
        if me.users > 1: me = o.data = me.copy()
        b = bmesh.new(); b.from_mesh(me); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[i] for i in np.nonzero(~k)[0]], context="VERTS"); b.to_mesh(me); b.free()
    print("R5 far plants %.2f M -> %.2f M" % (n0 / 1e6, n1 / 1e6), flush=True)
def load(n): z = np.load(H + "/vis/s%d.npz" % n); return z["P"], z["d"]
if __name__ == "__main__" and "vis.py" in " ".join(sys.argv):
    for n in map(int, sys.argv[sys.argv.index("--") + 1].split(",")):
        if os.path.exists(H + "/vis/s%d.npz" % n): continue
        t0 = time.time(); bpy.ops.wm.open_mainfile(filepath=M + "/work/scene.blend"); scene.setup(1, 237, 324); day.cull("s%d" % n); P, d = visible(n); np.savez(H + "/vis/s%d.npz" % n, P=P.astype(np.float32), d=d.astype(np.float32)); print("R7 shot %d %d places %.0f s" % (n, len(P), time.time() - t0), flush=True)
