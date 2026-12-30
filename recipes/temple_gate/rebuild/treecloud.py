"""Crown points for the tree generator (plants.tree): thinned dense-cloud points inside the crown of every tree.
 python treecloud.py trees.py [names] -> work/trees/<name>.npz (A = tips the branches grow to, B = extra points for evergreen crowns); environment: see dc.py
trees.py holds T = {name: dict(...)}, two examples of the site:
 "cherry": dict(trunks=[[(4.82, -4.7, .3), (5.0, -4.9, 1.0), (5.3, -5.05, 1.6), (5.85, -5.4, 2.6)], [(5.85, -5.4, 2.6), (5.65, -6.6, 3.9), (5.6, -8.0, 5.4)]], r=.135,
                box=[(3.3, 7.8, -8.9, -3.4, 2.9, 5.2)], n=700, s=.24, part="bare_red", bark="bark_cherry")        trunk and main limbs as polylines read from two elevations
 "loquat": dict(trunks=[...], r=.10, box=[...], col=lambda r, g, b: g > r + 2, fill=dict(s=.17, n=2500), n=500, s=.24, part="camellia", bark="bark_grey")
box = x0, x1, y0, y1, z0, z1 of the crown (no roof, no neighbour in it), s = cell per tip, n = most tips, cmin = least points per cell, dens = largest distance to
the k-th neighbour, no = boxes to leave out, hull = dict(axis, z0, z1, rmax, n): closed crown when the cloud has holes"""
import sys, os, numpy as np; from scipy.spatial import cKDTree; import dc
def run(nm, q):
    rng = np.random.default_rng(5); A = []
    for (x0, x1, y0, y1, z0, z1) in q["box"]:
        P, C = dc.box(x0, x1, y0, y1, z0, z1); f = q.get("col"); P = P.astype(float)
        if f: r, g, b = [C[:, i].astype(int) for i in range(3)]; P = P[f(r, g, b)]
        A.append(P)
    P = np.vstack(A); 
    if len(P) > 500000: P = P[rng.choice(len(P), 500000, False)]
    k = q.get("k", 10); d = cKDTree(P).query(P, k + 1, workers=-1)[0][:, -1]; P = P[d < q.get("dens", .12)]; s = q.get("s", .32)
    for x in q.get("no", []): P = P[~((P[:, 0] > x[0]) & (P[:, 0] < x[1]) & (P[:, 1] > x[2]) & (P[:, 1] < x[3]) & (P[:, 2] > x[4]) & (P[:, 2] < x[5]))]
    g = np.floor(P / s).astype(np.int64); key = (g[:, 0] + 5000) * 10 ** 8 + (g[:, 1] + 5000) * 10 ** 4 + g[:, 2]; o = rng.permutation(len(P)); u, i, c = np.unique(key[o], return_index=True, return_counts=True); i = i[c >= q.get("cmin", 3)]; A = P[o[i]]; n = q["n"]
    if len(A) > n: A = A[rng.choice(len(A), n, False)]
    B = A[:0]
    if "fill" in q: f = q["fill"]; g = np.floor(P / f["s"]).astype(np.int64); key = (g[:, 0] + 5000) * 10 ** 8 + (g[:, 1] + 5000) * 10 ** 4 + g[:, 2]; o = rng.permutation(len(P)); u, i, c = np.unique(key[o], return_index=True, return_counts=True); i = i[c >= 2]; B = P[o[i]]; B = B[rng.choice(len(B), f["n"], False)] if len(B) > f["n"] else B; print("   fill cells", len(i), "kept", len(B))
    if "hull" in q:                                                                                    # closed crown: radius per height and direction, gaps of the cloud filled from the neighbours
        f = q["hull"]; (ax, ay), z0, z1, rm = f["axis"], f["z0"], f["z1"], f["rmax"]; dz, K = .6, 14; nz = int((z1 - z0) / dz); d = P[:, :2] - (ax, ay); r = np.hypot(*d.T); m = r < rm; iz = ((P[:, 2] - z0) / dz).astype(int); ia = ((np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * K).astype(int) % K; R = np.full((nz, K), np.nan)
        for i in range(nz):
            for j in range(K):
                t = r[m & (iz == i) & (ia == j)]
                if len(t) > 12: R[i, j] = np.percentile(t, 86)
        S = np.array([np.nanmedian(x) if np.isfinite(x).sum() > 3 else np.nan for x in R]); ok = np.isfinite(S); S = np.interp(np.arange(nz), np.nonzero(ok)[0], S[ok]); R = np.where(np.isfinite(R), np.maximum(R, .75 * S[:, None]), .92 * S[:, None]); R = .5 * R + .25 * (np.roll(R, 1, 1) + np.roll(R, -1, 1)); print("   hull radius by height", np.round(S, 1))
        c = rng.choice(nz * K, f["n"], p=(R / R.sum()).ravel()); i, j = c // K, c % K; al = (j + rng.random(len(c))) / K * 2 * np.pi; zz = z0 + (i + rng.random(len(c))) * dz; rr = R[i, j] * np.sqrt(rng.uniform(.40, 1, len(c))) * (1 + .10 * np.sin(2 * np.pi * zz / 1.7 + 2 * al)); B = np.vstack([B, np.column_stack([ax + rr * np.cos(al), ay + rr * np.sin(al), zz - .10 * rr])])
    np.savez(dc.out("work", "trees", nm + ".npz"), A=A.astype(np.float32), B=B.astype(np.float32)); print("%-10s cloud %7d cells %5d kept %5d  z %.1f..%.1f" % (nm, len(P), len(i), len(A), A[:, 2].min(), A[:, 2].max()), flush=True)
if __name__ == "__main__": T = {}; exec(open(sys.argv[1], encoding="utf-8").read(), T); [run(n, T["T"][n]) for n in (sys.argv[2:] or T["T"])]
