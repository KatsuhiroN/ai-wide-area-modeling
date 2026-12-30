r"""Film of 3DGS with a moving camera: find and tame the splats that lie over the whole picture like a veil.

What you see: along a path near the ground the picture turns hazy or tinted and clears again from one frame to the next.  Cause: long, half transparent
splats on the ground.  Seen from close by, the renderer spreads them over the whole picture (the perspective is linearised at the centre of the splat),
and they vanish at once when their centre falls behind the camera.
Test used here: a splat whose centre lies well below the camera cannot be seen above the horizon.  Its mean cover of the part of the picture above the
horizon is its "veil"; the largest value along the path counts.

  python splat_veil.py find  <splats.ply> <lfs_path.json> <veil.npz> --scale <metres per unit of the .ply> [--size 1920x1080] [--every 1]
  python splat_veil.py write <splats.ply> <veil.npz> <out.ply> [--veil .01] [--thin .12] [--long .60]
        a COPY of the splats (the original is only read): splats over --veil are made transparent when their opacity is below --thin, else only
        shortened to --long metres.  Taking the opaque ones away as well leaves blotches on the pavement.

--every 3 is quick but misses about half of them: use every frame for the real run.
lfs_path.json comes from lfs_path.py make (or LichtFeld's own camera path; then give --size).  The camera may not be rolled.  Needs numpy and scipy; about
a minute per 1000 frames and 15 M splats.  Afterwards render the film again and compare the brightness from frame to frame (frames_check.py --pops):
the pulsing must drop, and pavement, kerbs and walls must look the same as before.  What is left - smears, soft spots - is what the training gave."""
import sys, os, shutil, argparse, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def table(p, mode="r"):
    with open(p, "rb") as f: h = f.read(20000)
    if b"end_header\n" not in h or b"binary_little_endian" not in h: sys.exit("not a binary little-endian .ply: " + p)
    e = h.index(b"end_header\n") + 11; L = [l.split() for l in h[:e].decode("ascii", "replace").split("\n")]; n = [l[-1] for l in L if l and l[0] == "property"]
    if any(l[1] not in ("float", "float32") for l in L if l and l[0] == "property"): sys.exit("all properties must be float (a 3DGS .ply)")
    N = next(int(l[2]) for l in L if l[:2] == ["element", "vertex"]); return n, np.memmap(p, "<f4", mode, e, (N, len(n)))

def find(a):
    from scipy.spatial import cKDTree
    from lfs_path import load
    P, Rc, tv, J = load(a.args[1]); w, h = J.get("made_for", {}).get("size") or map(int, a.size.split("x")); P, Rc, tv = P[::a.every], Rc[::a.every], tv[::a.every]; th = tv * w / h
    e, v = np.linalg.eigh(np.einsum("nij,nkj->ik", Rc[:, :, :1], Rc[:, :, :1])); up = v[:, 0] * np.sign((Rc[:, :, 1] @ v[:, 0]).sum())                               # all camera x axes are level -> the vertical
    if np.abs(Rc[:, :, 0] @ up).max() > .02: sys.exit("the camera is rolled in some frames (up to %.1f deg): not supported" % np.degrees(np.arcsin(np.abs(Rc[:, :, 0] @ up).max())))
    n, A = table(a.args[0]); S = np.array(A[:, [n.index(k) for k in "x y z opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()]]); sg = np.exp(S[:, 4:7]); op = 1 / (1 + np.exp(-S[:, 3])); m = a.scale
    g = np.nonzero((sg.max(1) * m > .06) & (op > .01))[0]; g = g[cKDTree(P).query(S[g, :3], workers=8)[0] * m < 5]; T = cKDTree(S[g, :3]); q = S[g, 7:11].astype(float); q /= np.linalg.norm(q, axis=1, keepdims=True); W, x, y, z = q.T
    Q = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - W * z), 2 * (x * z + W * y), 2 * (x * y + W * z), 1 - 2 * (x * x + z * z), 2 * (y * z - W * x), 2 * (x * z - W * y), 2 * (y * z + W * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3) * sg[g][:, None, :] * m; X, o = S[g, :3].astype(float), op[g]
    nx, ny = (6, 10) if h > w else (10, 6); U, V = np.meshgrid(((np.arange(nx) + .5) / nx - .5) * w, ((np.arange(ny) + .5) / ny - .5) * h); uv = np.stack([U.ravel(), V.ravel()], 1); print("%d of %d splats are long enough and near the path" % (len(g), len(S)), flush=True)
    def one(b):
        best = np.zeros((len(g), 2), np.float32)
        for k in range(b, len(P), 8):
            f = w / 2 / th[k]; i = np.array(T.query_ball_point(P[k], 5 / m), int)
            if not len(i): continue
            c = (X[i] - P[k]) @ Rc[k] * m; dz = (X[i] - P[k]) @ up * m; zz = np.maximum(-c[:, 2], 1e-6); j = (c[:, 2] < -.2) & (dz < -.7) & (np.abs(c[:, 0]) / zz < 3 * w / 2 / f) & (np.abs(c[:, 1]) / zz < 3 * h / 2 / f); i, c = i[j], c[j]          # well below the camera; farther out the renderer drops them
            if not len(i): continue
            Z = -c[:, 2]; M = Rc[k].T @ Q[i]; D = np.zeros((len(i), 2, 3)); D[:, 0, 0] = f / Z; D[:, 0, 2] = f * c[:, 0] / Z ** 2; D[:, 1, 1] = f / Z; D[:, 1, 2] = f * c[:, 1] / Z ** 2; L = D @ M; I = np.linalg.inv(L @ L.transpose(0, 2, 1) + np.eye(2) * .3)
            d = uv[None] * [1, -1] - np.stack([f * c[:, 0] / Z, f * c[:, 1] / Z], 1)[:, None]; al = o[i, None] * np.exp(-.5 * np.einsum("npa,nab,npb->np", d, I, d)); sky = np.c_[uv[:, 0] / f, -uv[:, 1] / f, -np.ones(len(uv))] @ (Rc[k].T @ up) > .03
            if not sky.any(): continue
            t = al[:, sky].mean(1); u = t > best[i, 0]; best[i[u], 0] = t[u]; best[i[u], 1] = Z[u]
        return best
    with ThreadPoolExecutor(8) as ex: R = np.stack(list(ex.map(one, range(8))))
    B = R[R[:, :, 0].argmax(0), np.arange(len(g))]; np.savez(a.args[2], i=g, veil=B[:, 0], depth=B[:, 1], op=o, sig=sg[g].max(1) * m, scale=m)
    for c in (.005, .01, .03): k = B[:, 0] > c; print("veil > %.3f: %6d splats" % (c, k.sum()) + ("; opacity %s, longest sigma %s m (10 / 50 / 90 %%)" % (np.percentile(o[k], [10, 50, 90]).round(2), np.percentile(sg[g][k].max(1) * m, [10, 50, 90]).round(2)) if k.any() else ""))

def write(a):
    src, vz, out = a.args
    if os.path.exists(out): sys.exit("exists already: " + out)
    V = np.load(vz); k = V["veil"] > a.veil; thin = k & (V["op"] < a.thin); q, b = V["i"][thin], V["i"][k & ~thin]; shutil.copyfile(src, out); n, B = table(out, "r+"); c = n.index("opacity"); B[q, c] = -20; top = np.log(a.long / float(V["scale"])); cut = 0
    for s in ("scale_0", "scale_1", "scale_2"): c = n.index(s); v = np.array(B[b, c]); cut += int((v > top).sum()); B[b, c] = np.minimum(v, top)
    B.flush(); print("%d splats made transparent, %d shortened, of %d -> %s" % (len(q), len(b), len(B), out))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["find", "write"]); ap.add_argument("args", nargs=3); ap.add_argument("--scale", type=float); ap.add_argument("--size", default="1920x1080"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--veil", type=float, default=.01); ap.add_argument("--thin", type=float, default=.12); ap.add_argument("--long", type=float, default=.60); a = ap.parse_args()
    if a.what == "find" and not a.scale: ap.error("--scale is needed (metres per unit of the .ply; project.json scale.m_per_unit when it belongs to the same SfM)")
    globals()[a.what](a)
