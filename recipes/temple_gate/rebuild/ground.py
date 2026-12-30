"""Ground from work/zones_out.json + zones.npz: one triangulated sheet per zone with its own height field; sides where a zone stands above its neighbour"""
import bpy, json, os, numpy as np, scene
from mathutils import Vector; from mathutils.geometry import delaunay_2d_cdt
from core import *
_z = None
def zones():
    global _z
    if _z is None: q = np.load(os.path.join(scene.HERE, "work", "zones.npz")); L = json.load(open(os.path.join(scene.HERE, "work", "zones_out.json"))); _z = [(l, q["g%d" % i]) for i, l in enumerate(L)]
    return _z
def samp(l, G, x, y, R=.10):
    i = np.clip((np.asarray(x, float) - l["o"][0]) / R, 0, G.shape[1] - 1.001); j = np.clip((np.asarray(y, float) - l["o"][1]) / R, 0, G.shape[0] - 1.001); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; a1, b1 = np.minimum(a + 1, G.shape[1] - 1), np.minimum(b + 1, G.shape[0] - 1); return (G[b, a] * (1 - u) + G[b, a1] * u) * (1 - v) + (G[b1, a] * (1 - u) + G[b1, a1] * u) * v + l["up"]
def height(x, y, default=0.0, names=None):
    """ground height at points; the last zone that contains the point wins"""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)); z = np.full(x.shape, np.nan)
    for l, G in zones():
        if names and not any(l["n"].startswith(n) for n in names): continue
        for p in l["polys"]:
            m = inside(p[0], x, y)
            for h in p[1:]: m &= ~inside(h, x, y)
            if m.any(): z[m] = samp(l, G, x[m], y[m])
    if np.isnan(z).any():
        bad = np.isnan(z); D = np.full(bad.sum(), 1e9); q = np.full(bad.sum(), default)
        for l, G in zones():
            for p in l["polys"]: o = np.array(p[0]); d = np.linalg.norm(np.stack([x[bad], y[bad]], 1)[:, None] - o[None], axis=2).min(1); k = d < D; q[k] = samp(l, G, x[bad][k], y[bad][k]); D[k] = d[k]
        z[bad] = np.where(D < 6, q, default)
    return z
def gz(x, y, **k): return float(height(x, y, **k)[0])
def dens(P, s):
    P = np.asarray(P, float); o = []
    for i in range(len(P)): a, b = P[i], P[(i + 1) % len(P)]; n = max(1, int(np.ceil(np.linalg.norm(b - a) / s))); o += [a + (b - a) * k / n for k in range(n)]
    return np.array(o)
def sheet(bag, l, G):
    s = l["step"]; rng = np.random.default_rng(1)
    for p in l["polys"]:
        R = [dens(r, s * .8) for r in p]; V = [q for r in R for q in r]; E = []; k = 0
        for r in R: E += [(k + i, k + (i + 1) % len(r)) for i in range(len(r))]; k += len(r)
        o = np.array(p[0]); lo, hi = o.min(0), o.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], s), np.arange(lo[1], hi[1], s)), -1).reshape(-1, 2) + rng.uniform(-.2, .2, (len(np.arange(lo[0], hi[0], s)) * len(np.arange(lo[1], hi[1], s)), 2)) * s
        if len(g):
            m = inside(p[0], g[:, 0], g[:, 1])
            for h in p[1:]: m &= ~inside(h, g[:, 0], g[:, 1])
            g = g[m]; B = np.array(V)
            if len(g): d = np.concatenate([np.linalg.norm(g[i:i + 500, None] - B[None], axis=2).min(1) for i in range(0, len(g), 500)]); g = g[d > s * .35]
        W = [Vector((float(a), float(b))) for a, b in V] + [Vector((float(a), float(b))) for a, b in g]; r = delaunay_2d_cdt(W, E, [], 0, 1e-5); Q = np.array([tuple(v) for v in r[0]]); T = np.array(r[2]); c = Q[T].mean(1); m = inside(p[0], c[:, 0], c[:, 1])
        for h in p[1:]: m &= ~inside(h, c[:, 0], c[:, 1])
        T = T[m]; a, b, c_ = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]; cr = (b[:, 0] - a[:, 0]) * (c_[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c_[:, 0] - a[:, 0]); T = T[np.abs(cr) > 1e-8]; cr = cr[np.abs(cr) > 1e-8]; T[cr < 0] = T[cr < 0][:, ::-1]; z = samp(l, G, Q[:, 0], Q[:, 1]); bag.add(l["m"], np.column_stack([Q, z]), T, Q, (.5, .5, .5))
        for r_ in R:                                                                                                        # skirt: closes the step to lower neighbours
            zt = samp(l, G, r_[:, 0], r_[:, 1]); n = len(r_); A = np.column_stack([r_, zt]); D = np.column_stack([r_, zt - .30]); i = np.arange(n); j = (i + 1) % n; L = np.r_[0, np.cumsum(np.linalg.norm(np.roll(r_, -1, 0) - r_, axis=1))]; bag.add(l["m"], np.vstack([A, D]), np.stack([i, i + n, j + n, j], 1), np.stack([np.stack([L[:-1], zt], 1), np.stack([L[:-1], zt - .3], 1), np.stack([L[1:], zt[j] - .3], 1), np.stack([L[1:], zt[j]], 1)], 1).reshape(-1, 2), (.5, .5, .5))
def build():
    b = Bag("ground")
    for l, G in zones(): sheet(b, l, G)
    scene.emit(b, "Ground"); return b
