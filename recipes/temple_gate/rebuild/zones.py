"""Ground: per-zone height fields from the dense cloud.
 zones.json: [{"n": name, "m": material, "p": [[x, y], ...], "h": step above/below or absent, "fit": "plane" | "smooth" (default), "sig": smoothing (m), "add": offset, "z": fixed height}]; later zones cut earlier ones; "wall": true = bed behind a wall, keeps its height
 python zones.py zones.json  -> work/zones.npz + zones_out.json (outlines, holes), read by ground.py; environment: see dc.py"""
import sys, json, os, numpy as np, cv2
from scipy import ndimage as ndi
from shapely.geometry import Polygon, MultiPolygon; from shapely.ops import unary_union
import dc
B = (-40., 40., -42., 110.); R = .10                                                             # x0, x1, y0, y1 of the ground, cell (m)
def lowgrid():
    f = dc.out("work", "low.npz")
    if os.path.exists(f): return np.load(f)["Z"]
    nx, ny = int((B[1] - B[0]) / R), int((B[3] - B[2]) / R); Z = np.full((ny, nx), np.nan, np.float32); st = 8
    for x in np.arange(B[0], B[1], st):
        for y in np.arange(B[2], B[3], st):
            P, C, N = dc.box(x, x + st, y, y + st, -3, 3.5, True); m = np.abs(N[:, 2]) > .75; P = P[m]
            if len(P) < 50: continue
            i = ((P[:, 0] - B[0]) / R).astype(int); j = ((P[:, 1] - B[2]) / R).astype(int); k = j * nx + i; o = np.lexsort((P[:, 2], k)); k, z = k[o], P[o, 2]; u, s, c = np.unique(k, return_index=True, return_counts=True); ok = c >= 4; Z.ravel()[u[ok]] = z[s[ok] + (c[ok] * .25).astype(int)]
    np.savez_compressed(f, Z=Z); return Z
def fill(Z, W, sig):
    """normalised convolution with growing radius"""
    out = np.zeros_like(Z); done = np.zeros(Z.shape, bool); s = sig / R; Z0 = np.where(W > 0, Z, 0)
    for _ in range(9):
        a = ndi.gaussian_filter(Z0 * W, s, truncate=3); b = ndi.gaussian_filter(W.astype(np.float32), s, truncate=3); ok = (b > .02) & ~done; out[ok] = a[ok] / b[ok]; done |= ok
        if done.all(): break
        s *= 1.8
    out[~done] = np.median(Z[W > 0]) if (W > 0).any() else 0; return out
def main():
    Z = lowgrid(); ny, nx = Z.shape; L = json.load(open(sys.argv[1], encoding="utf-8")); P = [Polygon(z["p"]).buffer(0) for z in L]; out, G, Ms = [], [], []; rng = np.random.default_rng(0)
    for i, z in enumerate(L):
        cut = [P[j] for j in range(i + 1, len(L)) if P[j].intersects(P[i]) and not L[j].get("over")]; g = P[i].difference(unary_union(cut)) if cut else P[i]; g = [q for q in (g.geoms if hasattr(g, "geoms") else [g]) if q.geom_type == "Polygon" and q.area > .01]
        if not g: print("!! empty", z["n"]); continue
        x0, y0, x1, y1 = unary_union(g).bounds; a, b = max(0, int((x0 - B[0]) / R) - 3), min(nx, int((x1 - B[0]) / R) + 4); c, d = max(0, int((y0 - B[2]) / R) - 3), min(ny, int((y1 - B[2]) / R) + 4); S = Z[c:d, a:b]; M = np.zeros(S.shape, np.uint8)
        for q in g:
            f = lambda r: np.round((np.array(r.coords)[:, :2] - [B[0] + a * R, B[2] + c * R]) / R * 16 - 8).astype(np.int32); cv2.fillPoly(M, [f(q.exterior)], 1, shift=4); [cv2.fillPoly(M, [f(r)], 0, shift=4) for r in q.interiors]
        E = cv2.erode(M, np.ones((3, 3), np.uint8)); E = E if E.sum() > 12 else M; W = (E > 0) & np.isfinite(S); X, Y = np.meshgrid(B[0] + (np.arange(a, b) + .5) * R, B[2] + (np.arange(c, d) + .5) * R)
        if "z" in z: T = np.full(S.shape, float(z["z"]), np.float32)
        elif W.sum() < 6: T = np.zeros(S.shape, np.float32); print("!! no points", z["n"])
        else:
            v = S[W]; k = np.c_[X[W], Y[W], np.ones(W.sum())]; w = np.ones(len(v)); lin = abs(np.ptp(k[:, 0])) > .5 and abs(np.ptp(k[:, 1])) > .5
            for _ in range(25): A = k if lin else k[:, 2:]; q = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)[0]; r = v - A @ q; sg = max(.02, 1.5 * np.median(np.abs(r))); w = np.where(r > 0, np.exp(-(r / sg) ** 2 / 2), np.exp(-(r / (3 * sg)) ** 2 / 2)) + 1e-4
            pl = (np.c_[X.ravel(), Y.ravel(), np.ones(X.size)] @ q if lin else np.full(X.size, q[0])).reshape(X.shape)
            if z.get("fit") == "plane": T = pl
            else:
                D = S - pl; sig = z.get("sig", .45); W1 = W & (np.abs(D) < z.get("tol", .8)); low = fill(np.nan_to_num(D), W1.astype(np.float32), sig * 2)
                for _ in range(4): e = np.where(W1, D - low, 0); w = W1 * np.where(e > 0, np.exp(-(e / .05) ** 2 / 2), np.exp(-(e / .12) ** 2 / 2)); low = fill(np.nan_to_num(D), w.astype(np.float32) + 1e-6 * W1, sig)
                T = pl + low
        if "slope" in z: q = z["slope"]; yy, xx = np.mgrid[0:T.shape[0], 0:T.shape[1]]; T = q[0] + q[1] * (B[0] + (a + .5 + xx) * R - q[3]) + q[2] * (B[2] + (c + .5 + yy) * R - q[4])
        T = T + z.get("add", 0); G.append(T.astype(np.float32)); Ms.append((a, b, c, d, M > 0)); r_ = lambda c_: [[round(float(x), 3), round(float(y), 3)] for x, y in list(c_)[:-1]]; out.append(dict(n=z["n"], m=z["m"], o=[B[0] + (a + .5) * R, B[2] + (c + .5) * R], polys=[[r_(q.exterior.coords)] + [r_(h.coords) for h in q.interiors] for q in g], step=z.get("step", .5), up=z.get("up", 0)))
        print("%-16s %-12s area %7.1f  z %.2f..%.2f" % (z["n"], z["m"], sum(q.area for q in g), T[M > 0].min(), T[M > 0].max()))
    # soil and lawn run down to just above the paving next to them (no bare step at the kerb); beds behind walls stay as they are
    C = np.full((ny, nx), np.nan, np.float32); own = np.full((ny, nx), -1)
    for i, (a, b, c, d, m) in enumerate(Ms): C[c:d, a:b][m] = G[i][m] + out[i]["up"]; own[c:d, a:b][m] = i
    for i, (a, b, c, d, m) in enumerate(Ms):
        if not out[i]["m"].startswith(("soil", "lawn")) or L[i].get("wall"): continue
        p = 12; a0, b0, c0, d0 = max(0, a - p), min(nx, b + p), max(0, c - p), min(ny, d + p); I = own[c0:d0, a0:b0] == i; hard = ~I & np.array([not o["m"].startswith(("soil", "lawn", "straw")) for o in out] + [False])[own[c0:d0, a0:b0]]
        if not hard.any(): continue
        dist, ix = ndi.distance_transform_edt(~hard, return_indices=True); hN = C[c0:d0, a0:b0][ix[0], ix[1]][c - c0:d - c0, a - a0:b - a0]; dist = dist[c - c0:d - c0, a - a0:b - a0] * R; T = G[i]; t = hN + .03; e = T - t; k = (e > 0) & (e < .32) & (dist < .7); u = np.clip((dist - .10) / .55, 0, 1); T[k] = (t + e * u * u * (3 - 2 * u))[k]
    a, b, c, d, m = Ms[0]; O = np.isfinite(C) & (own != 0); dist, ix = ndi.distance_transform_edt(~O, return_indices=True); hN = C[ix[0], ix[1]][c:d, a:b]; dist = dist[c:d, a:b] * R; T = G[0]; t = hN + .015; e = T - t; u = np.clip((dist - .20) / 1.6, 0, 1); k = (e > 0) & (dist < 1.8); T[k] = (t + e * u * u * (3 - 2 * u))[k]
    np.savez_compressed(dc.out("work", "zones.npz"), **{"g%d" % i: g for i, g in enumerate(G)}); json.dump(out, open(dc.out("work", "zones_out.json"), "w"))
if __name__ == "__main__": main()
