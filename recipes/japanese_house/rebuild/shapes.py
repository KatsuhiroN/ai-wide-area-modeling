"""Solid shapes that fill a Bag (core.py of recipes/wooden_school/rebuild): extruded outlines, swept profiles, boxes with the grain along the longest side, bodies of revolution."""
import os, sys, numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wooden_school", "rebuild"))
import core
from core import *
Z = np.array([0, 0, 1.0])
def extrude(bag, mat, poly, O, ex, ey, t, edge=None, rnd=None, cap=True, bevel=0.0):
    """flat shape (poly in metres, counter-clockwise in ex, ey) with thickness t, centred on O; edge = {index of the edge: material}"""
    poly = np.asarray(poly, float); O, ex, ey = np.asarray(O, float), unit(ex), unit(ey); n = np.cross(ex, ey); m = len(poly); rnd = RNG.random(3) if rnd is None else rnd
    area = .5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area < 0: poly = poly[::-1]; edge = {(m - 2 - i) % m: v for i, v in (edge or {}).items()}
    P = O + poly[:, :1] * ex + poly[:, 1:] * ey; A, B = P + n * t / 2, P - n * t / 2
    if cap: bag.add(mat, np.vstack([A, B]), [list(range(m)), list(range(m, 2 * m))[::-1]], np.vstack([poly, poly[::-1]]), rnd)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1))]; g = {}
    for i in range(m): g.setdefault((edge or {}).get(i, mat), []).append(i)
    for mt, idx in g.items():
        V, F, U = [], [], []
        for q, i in enumerate(idx): j = (i + 1) % m; V += [A[i], B[i], B[j], A[j]]; F.append([4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3]); U += [(L[i], 0), (L[i], t), (L[i + 1], t), (L[i + 1], 0)]
        bag.add(mt, V, F, U, rnd)

def sweep(bag, mat, path, prof, uvs=1.0, ends=True, closed=True, up=Z, rnd=None, scale=None, twist_up=False):
    """profile (side, up) swept along a polyline; the side direction stays horizontal"""
    path, prof = np.asarray(path, float), np.asarray(prof, float); T = np.gradient(path, axis=0); S = np.cross(T, up); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    if twist_up: N = np.cross(S, T); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    else: N = np.broadcast_to(np.asarray(up, float), S.shape)
    k = np.ones(len(path)) if scale is None else np.asarray(scale, float); q = np.vstack([prof, prof[:1]]) if closed else prof; X = path[:, None] + S[:, None] * (q[None, :, :1] * k[:, None, None]) + N[:, None] * (q[None, :, 1:] * k[:, None, None])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; C = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; uv = np.stack(np.meshgrid(L, C, indexing="ij"), -1); rnd = RNG.random(3) if rnd is None else rnd
    area = .5 * np.sum(prof[:, 0] * np.roll(prof[:, 1], -1) - np.roll(prof[:, 0], -1) * prof[:, 1]); grid_surface(bag, mat, X, uv, rnd, flip=area > 0)
    if ends and closed: m = len(prof); e = [list(range(m)), list(range(m, 2 * m))[::-1]]; e = e if area < 0 else [f[::-1] for f in e]; bag.add(mat, np.vstack([X[0, :m], X[-1, :m]]), e, np.vstack([prof, prof]), rnd)

def arc(cx, cy, r, a0, a1, n): a = np.radians(np.linspace(a0, a1, n)); return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in a]
def box(bag, mat, x0, x1, y0, y1, z0, z1, ch=.004, rnd=None, axis=None):
    """axis-parallel box, grain along the longest side"""
    d = np.array([x1 - x0, y1 - y0, z1 - z0]); c = np.array([x0 + x1, y0 + y1, z0 + z1]) / 2; k = int(np.argmax(d)) if axis is None else axis; e = np.eye(3); p, q = c - e[k] * d[k] / 2, c + e[k] * d[k] / 2; N = e[2] if k != 2 else e[1]; o = [i for i in range(3) if i != k and e[i] @ N < .5][0]; bar(bag, mat, p, q, d[o], d[int(np.argmax(N))], N=N, ch=min(ch, .2 * min(d)), rnd=rnd)
def disc(bag, mat, c, n, r, t=.01, m=16, rnd=None): n = unit(n); tube(bag, mat, [np.asarray(c, float) - n * .001, np.asarray(c, float) + n * t], r, m, rnd)
def lathe(bag, mat, c, prof, m=24, rnd=None, squash=1.0, lobes=0, lob=0.0, phase=0.0, axis=None):
    """body of revolution: prof = [(r, z), ...] from the bottom up; lobes = petals round the edge"""
    prof = np.asarray(prof, float); a = np.arange(m + 1) * 2 * np.pi / m; r = prof[:, :1] * (1 + lob * np.abs(np.sin(lobes * a[None] / 2 + phase))) if lobes else np.repeat(prof[:, :1], m + 1, 1); X = np.stack([r * np.cos(a), r * np.sin(a) * squash, np.repeat(prof[:, 1:], m + 1, 1)], -1)
    if axis is not None: U, V, N = frame(axis); X = X[..., :1] * V + X[..., 1:2] * N + X[..., 2:] * U
    X = X + np.asarray(c, float); X[:, -1] = X[:, 0]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; uv = np.stack([np.repeat(L[:, None], m + 1, 1), a[None] * np.maximum(prof[:, :1], .02)], -1); grid_surface(bag, mat, X, uv, rnd, flip=True)

