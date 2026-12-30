"""Clipped shrubs -> ellipsoids.  Every surface point votes for the centres p - n r; the best supported blobs are refined as axis-parallel ellipsoids.
 python padfit.py name cx cy r z0 z1 [nmax] [rmin rmax] -> prints the pads, appends work/pads.json, pictures views/pad_<name>_x/_y.png (environment: see dc.py)"""
import sys, os, json, numpy as np; from scipy import ndimage as ndi; from scipy.optimize import least_squares; from scipy.spatial import cKDTree
import dc
def fit(cx, cy, r, z0, z1, nmax=14, rmin=.14, rmax=.75, poly=None, green=True):
    P, C, N = dc.box(cx - r, cx + r, cy - r, cy + r, z0, z1, True); m = (np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r) & (np.abs(np.linalg.norm(N, axis=1) - 1) < .2); P, N, C = P[m], N[m], C[m]
    if len(P) > 160000: i = np.random.default_rng(0).choice(len(P), 160000, False); P, N, C = P[i], N[i], C[i]
    t = cKDTree(P); nb = t.query(P, 12, workers=-1)[1]; N = N[nb].mean(1); q = np.linalg.norm(N, axis=1); ok = q > .55; P, N = P[ok], N[ok] / q[ok, None]; left = np.ones(len(P), bool); vs = .05; org = np.array([cx - r - 1, cy - r - 1, z0 - 1]); sh = np.array([(2 * r + 2) / vs, (2 * r + 2) / vs, (z1 - z0 + 2) / vs]).astype(int) + 1; out = []; tot = len(P)
    for k in range(nmax):
        best = (0,)
        for R in np.arange(rmin, rmax, .06):
            g = np.floor((P[left] - N[left] * R - org) / vs).astype(int); g = g[np.all((g >= 0) & (g < sh), 1)]; H = np.zeros(sh, np.float32); np.add.at(H, tuple(g.T), 1); H = ndi.gaussian_filter(H, 1.3); j = np.unravel_index(H.argmax(), H.shape); s = H[j] / R ** .9
            if s > best[0]: best = (s, R, org + (np.array(j) + .5) * vs, H[j])
        if best[0] == 0: break
        c, R = best[2], best[1]; p = np.r_[c, R, R, R * .85]
        for it in range(4):
            d = (P - p[:3]) / p[3:]; rho = np.linalg.norm(d, axis=1); sel = left & (np.abs(rho - 1) < (.35 if it == 0 else .22)) & ((d / rho[:, None] * N).sum(1) > .45)
            if sel.sum() < 80: break
            Q = P[sel]; Q = Q[:: max(1, len(Q) // 3000)]; f = lambda v: np.r_[(np.linalg.norm((Q - v[:3]) / v[3:], axis=1) - 1) * v[3:].mean() * 1.0, .10 * (v[3] - v[4]) * np.ones(20) * .5, .05 * (v[3:] - R)]; p = least_squares(f, p, loss="soft_l1", f_scale=.03, bounds=(np.r_[c - .5, .08, .08, .08], np.r_[c + .5, 1.3 * rmax, 1.3 * rmax, 1.2 * rmax])).x
        d = (P - p[:3]) / p[3:]; rho = np.linalg.norm(d, axis=1); used = left & (rho < 1.16); n = int(used.sum())
        if n < max(150, .008 * tot): left &= ~used; continue
        left &= ~used; out.append([round(float(v), 3) for v in p]); 
        if left.sum() < .06 * tot: break
    return out, 1 - left.mean()
if __name__ == "__main__":
    a = sys.argv; name = a[1]; v = [float(x) for x in a[2:7]]; n = int(a[7]) if len(a) > 7 else 14; rr = [float(x) for x in a[8:10]] if len(a) > 9 else [.14, .75]; o, cov = fit(*v, n, *rr); print(name, "covered %.2f" % cov); [print("  ", x) for x in o]
    from PIL import Image, ImageDraw; ims = []; cx, cy, r, z0, z1 = v; px = max(2 * r, z1 - z0) / 600
    for view, A, i in (("y-", (cx - r, cx + r, z0, z1, cy - r, cy + r), 0), ("x+", (cy - r, cy + r, z0, z1, cx - r, cx + r), 1)):               # the ellipsoids drawn over two elevations of the cloud
        f = dc.out("views", "pad_%s_%s.png" % (name, "xy"[i])); dc.cloud_slice.draw(dc.cloud(), f, view, *A, px); I = Image.open(f).convert("RGB"); k = (I.width - 44) / (A[1] - A[0]); d = ImageDraw.Draw(I)
        for q in o: X, Y = 44 + (q[i] - A[0]) * k, (z1 - q[2]) * k; d.ellipse([X - q[3 + i] * k, Y - q[5] * k, X + q[3 + i] * k, Y + q[5] * k], outline=(255, 0, 0), width=2)
        I.save(f)
    f = dc.out("work", "pads.json"); J = json.load(open(f)) if os.path.exists(f) else {}; J[name] = o; json.dump(J, open(f, "w"), indent=0)
