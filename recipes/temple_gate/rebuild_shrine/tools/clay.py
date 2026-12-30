"""Sculpting by formula: ellipsoids, capsules, lofts, boxes, broken stones, spiral locks, joined smoothly in a voxel grid (signed distance), then a mesh.
For statues, guardian lions, bronze figures: a point cloud is too noisy for them. Needs scikit-image.   c = Clay(lo, hi, .006); c.ell(centre, radii, k); c.cap(a, b, ra, rb, k); V, F = c.mesh()"""
import numpy as np
from skimage.measure import marching_cubes
def rot(rx=0, ry=0, rz=0):
    a, b, c = np.radians([rx, ry, rz]); X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Z @ Y @ X
class Clay:
    def __init__(s, lo, hi, vox):
        s.lo = np.array(lo, float); s.v = vox; s.n = np.ceil((np.array(hi) - s.lo) / vox).astype(int) + 1; s.f = np.full(s.n, .3, np.float32); s.R = np.eye(3); s.t = np.zeros(3); s.stack = []
    def push(s, t=(0, 0, 0), R=None):
        s.stack.append((s.R, s.t)); s.t = s.R @ np.array(t, float) + s.t; s.R = s.R @ (np.eye(3) if R is None else R); return s
    def pop(s): s.R, s.t = s.stack.pop()
    def _box(s, pts, pad):
        a = np.clip(np.floor((np.min(pts, 0) - pad - s.lo) / s.v).astype(int), 0, s.n - 1); b = np.clip(np.ceil((np.max(pts, 0) + pad - s.lo) / s.v).astype(int) + 1, 1, s.n); sl = tuple(slice(i, j) for i, j in zip(a, b))
        g = np.stack(np.meshgrid(*[s.lo[k] + s.v * np.arange(a[k], b[k]) for k in range(3)], indexing="ij"), -1).astype(np.float32); return sl, g
    def _mix(s, sl, d, k, mode):
        f = s.f[sl]
        if f.size == 0: return
        if mode == "sub": d = -d; h = np.clip(.5 - .5 * (d - f) / k, 0, 1); s.f[sl] = f * h + d * (1 - h) + k * h * (1 - h) if False else np.maximum(f, d) + np.maximum(k - np.abs(f - d), 0) ** 2 / (4 * k)
        else: s.f[sl] = np.minimum(f, d) - np.maximum(k - np.abs(f - d), 0) ** 2 / (4 * k)
    def ell(s, c, r, k=.03, R=None, mode="add"):
        r = np.broadcast_to(np.array(r, float), 3); C = s.R @ np.array(c, float) + s.t; Q = s.R @ (np.eye(3) if R is None else R); m = r.max(); sl, g = s._box(np.array([C]), m + k + .02); p = (g - C.astype(np.float32)) @ Q.astype(np.float32); q = np.linalg.norm(p / r, axis=-1); g2 = np.linalg.norm(p / r ** 2, axis=-1) + 1e-6; s._mix(sl, q * (q - 1) / g2, k, mode)
    def cap(s, a, b, ra, rb=None, k=.03, mode="add"):
        rb = ra if rb is None else rb; A = (s.R @ np.array(a, float) + s.t).astype(np.float32); B = (s.R @ np.array(b, float) + s.t).astype(np.float32); sl, g = s._box(np.array([A, B]), max(ra, rb) + k + .02); e = B - A; h = np.clip(((g - A) @ e) / (e @ e + 1e-9), 0, 1); s._mix(sl, np.linalg.norm(g - A - h[..., None] * e, axis=-1) - (ra + (rb - ra) * h), k, mode)
    def loft(s, S, k=.012, fold=(0, 0.0, 0.0), ph=0.0, tw=0.0, p=2.0, mode="add"):
        """upright body from elliptic sections (z, cx, cy, rx, ry); fold = (number, amplitude at the foot, at the top) of vertical folds"""
        S = np.array(sorted(S), float); lo = np.array([(S[:, 1] - S[:, 3]).min(), (S[:, 2] - S[:, 4]).min(), S[0, 0]]); hi = np.array([(S[:, 1] + S[:, 3]).max(), (S[:, 2] + S[:, 4]).max(), S[-1, 0]]); sl, g = s._box(np.array([lo, hi]), k + .03); z = np.clip(g[..., 2], S[0, 0], S[-1, 0]); from scipy.interpolate import PchipInterpolator as PI; f = PI(S[:, 0], S[:, 1:])(z).astype(np.float32); x, y = g[..., 0] - f[..., 0], g[..., 1] - f[..., 1]; q = (np.abs(x / f[..., 2]) ** p + np.abs(y / f[..., 3]) ** p) ** (1 / p); t = np.arctan2(y / f[..., 3], x / f[..., 2]); u = (z - S[0, 0]) / (S[-1, 0] - S[0, 0])
        if fold[0]: q = q / (1 + (fold[1] * (1 - u) + fold[2] * u) * (.65 * np.sin(fold[0] * t + ph + tw * u) + .35 * np.sin(fold[0] * 1.7 * t + 2.1 * ph + 3 * u)))
        d = (q - 1) * np.minimum(f[..., 2], f[..., 3]); e = np.maximum(S[0, 0] - g[..., 2], g[..., 2] - S[-1, 0]) + .004; s._mix(sl, np.where((d > 0) & (e > 0), np.hypot(d, e), np.maximum(d, e)).astype(np.float32), k, mode)
    def sleeve(s, a, b, ra, rb, wr=.004, n=4.0, ph=0.0, k=.014):
        """limb in cloth: capsule with slanting creases"""
        A = np.array(a, np.float32); B = np.array(b, np.float32); sl, g = s._box(np.array([A, B]), max(ra, rb) + k + .02); e = B - A; L = np.linalg.norm(e); d = e / L; u = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (0, 1., 0)); u /= np.linalg.norm(u); w = np.cross(d, u); p = g - A; h = np.clip((p @ e) / (L * L), 0, 1); q = p - h[..., None] * e; t = np.arctan2(q @ w.astype(np.float32), q @ u.astype(np.float32)); w_ = np.sin(6.283 * n * h ** 1.25 + 2.6 * np.sin(t + ph) + ph) * (.35 + .65 * np.sin(t * 1.0 + 1.7 * ph + 2.0 * h) ** 2); r = ra + (rb - ra) * h + wr * (1.1 * np.sign(w_) * np.abs(w_) ** 1.5 + .45 * np.sin(6.283 * n * 1.9 * h - 3.1 * np.sin(t - ph) + 2 * ph) * np.cos(t + 3 * h)); s._mix(sl, np.linalg.norm(q, axis=-1) - r, k, "add")
    def rbox(s, c, ax, half, r=.006, k=.004, mode="add"):
        """box with rounded edges; ax = unit axes as rows"""
        C = np.array(c, float); X = np.array(ax, float); h = np.array(half, float) - r; pts = np.array([C + (X * h[:, None] * np.array(q)[:, None]).sum(0) for q in ((i, j, l) for i in (-1, 1) for j in (-1, 1) for l in (-1, 1))]); sl, g = s._box(pts, r + k + .01); q = np.abs((g - C.astype(np.float32)) @ X.T.astype(np.float32)) - h.astype(np.float32); s._mix(sl, np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r, k, mode)
    def poly(s, c, r, k=.015, R=None, n=9, g=None):
        """convex broken stone: intersection of n half spaces around c"""
        r = np.broadcast_to(np.array(r, float), 3); C = s.R @ np.array(c, float) + s.t; Q = s.R @ (np.eye(3) if R is None else R); sl, q = s._box(np.array([C]), r.max() * 1.25 + k + .02); p = ((q - C.astype(np.float32)) @ Q.astype(np.float32)) / r.astype(np.float32); D = g.normal(size=(n, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True); D = np.concatenate([D, np.eye(3), -np.eye(3)]); h = g.uniform(.62, 1.0, len(D)); d = np.max(p @ D.T.astype(np.float32) - h.astype(np.float32), axis=-1) * float(np.min(r)); s._mix(sl, d, k, "add")
    def conv(s, c, planes, lo, hi, r=.03, k=.03, warp=0.0, seed=0):
        """convex block around c from planes ((azimuth, tilt of the normal above the horizon, distance, height of the point the distance is measured at) ...), corners rounded by r"""
        C = np.array(c, float); sl, g = s._box(np.array([lo, hi], float), k + .02); p = g - C.astype(np.float32); d = np.full(p.shape[:3], -9., np.float32)
        if warp: q = g.reshape(-1, 3).astype(float); w = np.stack([noise(q, 5.0, seed + i) * warp + noise(q, 13.0, seed + 9 + i) * warp * .45 for i in range(3)], 1).reshape(p.shape).astype(np.float32); p = p + w
        for az, ti, h, z0 in planes:
            a, e = np.radians(az), np.radians(ti); n = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); o = n @ (np.array([np.sin(a) * h, np.cos(a) * h, z0 - C[2]])); q = (p @ n.astype(np.float32)) - np.float32(o); m = np.maximum(r - np.abs(d - q), 0); d = np.maximum(d, q) + m * m / (4 * r)
        s._mix(sl, d, k, "add")
    def path(s, P, r0, r1=None, k=.012, mode="add"):
        r1 = r0 if r1 is None else r1; n = len(P) - 1
        for i in range(n): s.cap(P[i], P[i + 1], r0 + (r1 - r0) * i / n, r0 + (r1 - r0) * (i + 1) / n, k, mode)
    def curl(s, c, n, r, w=None, turns=1.5, hand=1, k=.006, lift=.35, up=(0, 0, 1), cush=False):
        """spiral lock lying on the surface at c with normal n"""
        w = w or r * .26; n = np.array(n, float); n /= np.linalg.norm(n); cush and s.ell(np.array(c, float) - n * r * .72, r * 1.05, .014); u = np.cross(up, n); u /= np.linalg.norm(u) + 1e-9; v = np.cross(n, u); m = 13; P = []
        for i in range(m + 1):
            q = i / m; a = hand * (2 * np.pi * turns * q + .6); R = r * (1 - .86 * q); P.append(np.array(c, float) + (u * np.cos(a) + v * np.sin(a)) * R + n * (lift * r * q))
        s.path(P, w, w * .8, k)
    def mesh(s, faces=None):
        V, F, N, _ = marching_cubes(s.f, 0., spacing=(s.v,) * 3); return V + s.lo, F[:, ::-1]
def noise(P, f, seed=0):
    r = np.random.default_rng(seed); o = 0
    for i in range(6): d = r.normal(size=3); d /= np.linalg.norm(d); o = o + np.sin(P @ d * f * (1 + .35 * i) + r.uniform(0, 6))
    return o / 6
