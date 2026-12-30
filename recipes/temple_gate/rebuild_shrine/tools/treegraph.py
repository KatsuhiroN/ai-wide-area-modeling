"""Branches from the splat: every vegetation point is joined to the tree base with the cheapest chain of short hops (shortest path over the neighbour graph).
 python treegraph.py N|S  -> work/trees/<name>.npz  P (nodes), par, w (tips above), L (leaf points), C (their colours)      rest points -> work/trees/rest_<N|S>.npz"""
import sys, numpy as np, json, time; from scipy.spatial import cKDTree; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import dijkstra
from gsmap import load; from gnd import height; import trees
t0 = time.time(); half = sys.argv[1]; Y0, Y1 = dict(S=(-24, 71), N=(68, 178))[half]; B = load(-48, 40, Y0, Y1, -8, 75, .22, .45); X = B[:, :3].astype(float); h = X[:, 2] - height(X[:, 0], X[:, 1])
def inside(P, x, y):
    P = np.array(P, float); r = np.zeros(len(x), bool); j = len(P) - 1
    for i in range(len(P)): a, b = P[i], P[j]; c = ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0]); r ^= c; j = i
    return r
C = B[:, 7:10]; mx, mn = C.max(1), C.min(1); blown = (mn > .80); keep = (h > .12) & ~blown
for P, z0, z1 in trees.NO: keep &= ~(inside(P, X[:, 0], X[:, 1]) & (X[:, 2] > z0) & (X[:, 2] < z1))
X, C, h = X[keep], C[keep], h[keep]; v = .075; k = np.floor(X / v).astype(np.int64); _, i = np.unique((k[:, 0] + 2000) * 10 ** 9 + (k[:, 1] + 2000) * 10 ** 4 + k[:, 2] + 200, return_index=True); X, C, h = X[i], C[i], h[i]
d = cKDTree(X).query(X, 9, workers=-1)[0][:, -1]; m = d < .42; X, C, h = X[m], C[m], h[m]; n0 = len(X); print("points", n0, "%.0f s" % (time.time() - t0), flush=True)
ST = [np.array(s) for s in json.load(open("../work/trees/stems.json"))]; names = [n for n, q in trees.T.items() if Y0 - 2 < q["b"][0][1] < Y1 + 2]; A = []; src = []; own = []; tl = []
for n in names:                                                                              # centre line of the trunk: strong chain that the paths prefer
    for b in trees.T[n]["b"]:
        g = float(height(np.array([b[0]]), np.array([b[1]]))[0]); c = [s for s in ST if np.hypot(*(s[0, :2] - b)) < .32 and len(s) >= 5]; c = max(c, key=len) if c else None; P = [(b[0], b[1], g - .05)]
        if c is not None: P += [tuple(q[:3]) for q in c if q[2] > g + .4]
        else: P += [(b[0], b[1], g + 1.2)]
        P = np.array(P); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.arange(0, s[-1] + .01, .12); Q = np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1)
        if len(Q) > 8:
            for _ in range(6): Q[1:-1] = .5 * Q[1:-1] + .25 * (Q[:-2] + Q[2:])
        tl.append((n0 + sum(len(a) for a in A), len(Q), trees.T[n]["r"])); src.append(tl[-1][0]); own.append(n); A.append(Q)
V = np.vstack([X] + A); tr = cKDTree(X); D, J = tr.query(X, 11, workers=-1); I = np.repeat(np.arange(n0), 10); J, D = J[:, 1:].ravel(), D[:, 1:].ravel(); up = V[J, 2] - V[I, 2]; m = D < .75; I, J, D, up = I[m], J[m], D[m], up[m]; w = D * (1 + (D / .10) ** 1.1); R_, C_, W_ = [I, J], [J, I], [w, w]
for a, n, r in tl:
    i = np.arange(a, a + n - 1); e = np.linalg.norm(V[i] - V[i + 1], axis=1) * .25; R_ += [i, i + 1]; C_ += [i + 1, i]; W_ += [e, e]; q = tr.query_ball_point(V[a:a + n], r * 1.35 + .10)
    for j, u in enumerate(q):
        if u: u = np.array(u); e = np.linalg.norm(X[u] - V[a + j], axis=1) * .6 + .02; R_ += [np.full(len(u), a + j), u]; C_ += [u, np.full(len(u), a + j)]; W_ += [e, e]
    e = cKDTree(X).query(V[a + n - 1], 6); R_ += [np.full(6, a + n - 1), e[1]]; C_ += [e[1], np.full(6, a + n - 1)]; W_ += [e[0], e[0]]
G = csr_matrix((np.concatenate(W_), (np.concatenate(R_), np.concatenate(C_))), (len(V),) * 2); print("graph", G.nnz, "%.0f s" % (time.time() - t0), flush=True)
dist, pred, so = dijkstra(G, True, src, return_predecessors=True, min_only=True); print("paths %.0f s" % (time.time() - t0), flush=True); S = {s: i for i, s in enumerate(src)}; so = np.array([S.get(s, -1) for s in so]); lim = 60; ok = np.isfinite(dist) & (dist < lim); ok[:n0] &= h > .3
np.savez("../work/trees/seg_%s.npz" % half, X=X.astype(np.float32), C=C.astype(np.float32), h=h.astype(np.float32), so=np.where(ok, so, -1)[:n0].astype(np.int16), dist=dist[:n0].astype(np.float32), own=np.array(own))
np.savez(r"../work/paths_%s.npz" % half, V=V.astype(np.float32), pred=pred.astype(np.int32), dist=dist.astype(np.float32), src=np.array(src), own=np.array(own), so=np.where(ok, so, -1).astype(np.int16), n0=n0)
for i, n in enumerate(own): m = (so[:n0] == i) & ok[:n0]; q = X[m]; c = np.median(C[m], 0) * 255 if m.any() else np.zeros(3); m.any() and print("%-6s n %6d  x %5.1f..%5.1f y %5.1f..%5.1f z %4.1f..%4.1f  cost %.0f  rgb %s" % (n, m.sum(), *np.percentile(q[:, 0], [2, 98]), *np.percentile(q[:, 1], [2, 98]), *np.percentile(q[:, 2], [2, 98]), np.median(dist[:n0][m]), c.astype(int)))
