"""Surface of clipped plants for the leaf generator: thinned cloud points with smoothed normals; the sides no camera saw are closed with ellipsoids.
 cut(spec) -> X, N.   spec: dict(c=[x, y], r=radius, z=[z0, z1], poly=outline (optional), s=spacing of the twigs, n=pads, rr=[rmin, rmax], back=True, green=True)
 python plantcloud.py plants.json [names...] -> work/plants/<name>.npz     plants.json: {"name": spec}; environment: see dc.py"""
import sys, os, json, numpy as np; from scipy.spatial import cKDTree
import dc, padfit
def thin(P, s, rng):
    """greedy thinning on a jittered grid: one point per cell, then too close neighbours dropped"""
    k = np.floor(P / s).astype(np.int64); key = (k[:, 0] << 42) ^ (k[:, 1] << 21) ^ k[:, 2]; o = rng.permutation(len(P)); _, i = np.unique(key[o], return_index=True); i = o[i]; t = cKDTree(P[i]); pr = t.query_pairs(s * .62, output_type="ndarray"); drop = np.zeros(len(i), bool)
    for a, b in pr:
        if not drop[a]: drop[b] = True
    return i[~drop]
def green(C, amt=0):
    r, g, b = C[:, 0].astype(int), C[:, 1].astype(int), C[:, 2].astype(int); return (g + 6 >= b + amt) & (np.maximum(r, g) > b + 4)
def cut(q):
    rng = np.random.default_rng(3); cx, cy = q["c"]; r = q["r"]; z0, z1 = q["z"]; P, C, N = dc.box(cx - r, cx + r, cy - r, cy + r, z0, z1, True); m = np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r
    if "poly" in q:
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wooden_school", "rebuild")); from core import inside; m &= inside(q["poly"], P[:, 0], P[:, 1])
    if q.get("green", True): m &= green(C, q.get("amt", 0))
    P, N = P[m].astype(float), N[m].astype(float)
    if len(P) > 700000: i = rng.choice(len(P), 700000, False); P, N = P[i], N[i]
    t = cKDTree(P); d, nb = t.query(P, 14, workers=-1); s = q.get("s", .055); dens = d[:, -1] < q.get("dens", .055); M = N[nb].mean(1); l = np.linalg.norm(M, axis=1); ok = dens & (l > .35); P, N = P[ok], M[ok] / l[ok, None]; i = thin(P, s, rng); X, N1 = P[i], N[i]; ns = len(X); pads = []
    if q.get("back", True):
        pads = q.get("pads") or padfit.fit(cx, cy, r, z0, z1, q.get("n", 8), *q.get("rr", [.15, .8]))[0]
        if pads:
            E = []; F = []
            for p in pads:
                A = 4 * np.pi * (np.prod(p[3:]) ** (2 / 3)); k = int(A / s ** 2 * 1.4); d = rng.normal(0, 1, (k, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); E.append(np.array(p[:3]) + d * p[3:]); g = d / p[3:]; F.append(g / np.linalg.norm(g, axis=1, keepdims=True))
            E, F = np.vstack(E), np.vstack(F); inside = np.zeros(len(E), bool)
            for p in pads: inside |= (((E - p[:3]) / np.array(p[3:])) ** 2).sum(1) < .90
            t = cKDTree(X); far = t.query(E)[0] > q.get("gap", .14); ok = far & ~inside & (E[:, 2] > z0) & (np.hypot(E[:, 0] - cx, E[:, 1] - cy) < r); E, F = E[ok], F[ok]
            if len(E): i = thin(E, s, rng); X, N1 = np.vstack([X, E[i]]), np.vstack([N1, F[i]])
    return X, N1, ns, pads
if __name__ == "__main__":
    J = json.load(open(sys.argv[1], encoding="utf-8"))
    for nm in sys.argv[2:] or list(J): X, N, ns, pads = cut(J[nm]); np.savez_compressed(dc.out("work", "plants", nm + ".npz"), X=X.astype(np.float32), N=N.astype(np.float32), ns=ns, pads=np.array(pads)); print("%-14s seen %5d  closed %5d  pads %d" % (nm, ns, len(X) - ns, len(pads)), flush=True)
