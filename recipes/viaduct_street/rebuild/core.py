"""Geometry kernel: every part is an own piece of wood / glass / tile, written into one buffer per material.
UV = metres, u along the grain, v across it.  Face attribute "rnd" = random triple of the part (tone, offset, age), "sp" = (end grain,
damage, extra)."""
import numpy as np
RNG = np.random.default_rng(56)
def rr(a, b): return float(RNG.uniform(a, b))
class Bag:
    def __init__(s, name): s.name = name; s.d = {}
    def add(s, mat, V, F, UV, rnd=None, sp=(0, 0, 0)):
        """V (n,3); F list of index lists or (m,k) array; UV (n,2) per vertex or list per corner (sum k, 2)"""
        V = np.asarray(V, float); b = s.d.setdefault(mat, dict(V=[], L=[], T=[], UV=[], R=[], S=[], n=0))
        if isinstance(F, np.ndarray): L = F.reshape(-1); T = np.full(len(F), F.shape[1])
        else: L = np.concatenate([np.asarray(f, int) for f in F]); T = np.array([len(f) for f in F])
        UV = np.asarray(UV, float)
        if len(UV) == len(V) and len(UV) != len(L): UV = UV[L]
        elif len(UV) == len(V) and len(UV) == len(L): pass
        rnd = RNG.random(3) if rnd is None else np.asarray(rnd, float); m = len(T)
        R = np.broadcast_to(rnd, (m, 3)); S = np.broadcast_to(np.asarray(sp, float), (m, 3))
        b["V"].append(V); b["L"].append(L + b["n"]); b["T"].append(T); b["UV"].append(UV); b["R"].append(R); b["S"].append(S); b["n"] += len(V)
    def arrays(s, mat):
        b = s.d[mat]; return [np.concatenate(b[k]) for k in ("V", "L", "T", "UV", "R", "S")]
    def count(s): return sum(b["n"] for b in s.d.values()), sum(sum(len(t) for t in b["T"]) for b in s.d.values())

def unit(v): v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)
def frame(U, N=None):
    """orthonormal (U, V, N) from the length direction and an approximate thickness direction"""
    U = unit(U); N = np.array([0, 0, 1.0]) if N is None else np.asarray(N, float); N = N - U * (N @ U)
    if np.linalg.norm(N) < 1e-6: N = np.array([1.0, 0, 0]) - U * U[0]
    N = unit(N); return U, np.cross(N, U), N

def bar(bag, mat, p, q, w, t, N=None, ch=None, seg=None, bow=0.0, twist=0.0, rnd=None, sp=(0, 0, 0), warp=None, taper=1.0, rag=(0, 0), wear=0.0):
    """squared timber / board from p to q, width w (V), thickness t (N), small chamfers, optional bow and ragged ends"""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p)
    if L < 1e-4: return
    U, V, N = frame(q - p, N); ch = min(0.0035, 0.18 * min(w, t)) if ch is None else ch; k = max(1, int(round(L / (seg or 0.9)))) if (seg or L > 1.4 or bow or twist) else 1
    hw, ht = w / 2, t / 2; sec = np.array([(-hw + ch, -ht), (hw - ch, -ht), (hw, -ht + ch), (hw, ht - ch), (hw - ch, ht), (-hw + ch, ht), (-hw, ht - ch), (-hw, -ht + ch)]); m = 8
    ts = np.linspace(0, 1, k + 1); P = []; uvv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sec, sec[:1]]), axis=0), axis=1))]
    for i, s in enumerate(ts):
        c = p + (q - p) * s + N * bow * 4 * s * (1 - s); a = twist * (s - 0.5); S = sec * (1 + (taper - 1) * s)
        if wear: S = S * (1 + RNG.normal(0, wear, S.shape))
        if a: S = S @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        r = c + S[:, :1] * V + S[:, 1:] * N
        if i == 0 and rag[0]: r = r + U * RNG.uniform(0, rag[0], (m, 1))
        if i == k and rag[1]: r = r - U * RNG.uniform(0, rag[1], (m, 1))
        P.append(r)
    P = np.vstack(P); F, uv = [], []
    for i in range(k):
        for j in range(m):
            j2 = (j + 1) % m; F.append((i * m + j, (i + 1) * m + j, (i + 1) * m + j2, i * m + j2)[::-1]); u0, u1 = ts[i] * L, ts[i + 1] * L
            uv += [(u0, uvv[j + 1]), (u1, uvv[j + 1]), (u1, uvv[j]), (u0, uvv[j])]
    n = len(F); rnd = RNG.random(3) if rnd is None else rnd
    if warp is not None: P = warp(P)
    bag.add(mat, P, np.array(F), np.array(uv), rnd, sp)
    E = np.vstack([P[:m], P[-m:]]); uvE = np.vstack([sec, sec])
    bag.add(mat, E, [list(range(m))[::-1], [m + j for j in range(m)]], uvE[np.r_[np.arange(m)[::-1], m + np.arange(m)]], rnd, (1, sp[1], sp[2]))

def rr_(a, b): return a + (b - a) * RNG.random()
def plank(bag, mat, p, q, w, t, N, rag0=0.0, rag1=0.0, cup=0.0, bow=0.0, twist=0.0, nv=None, rnd=None, sp=(0, 0, 0), warp=None, edge=0.0, cut0=None, cut1=None, seg=0.5):
    """thin board as a grid: both faces, edges, broken ends (rag = depth of the splinters, m), cupping, bow, twist, chewed edges"""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p)
    if L < 0.02: return
    U, V, N = frame(q - p, N); nv = nv or (7 if (rag0 or rag1) else (3 if (cup or edge) else 1)); nu = max(1, int(round(L / seg))) if (bow or twist or edge or L > 1.0) else 1
    if rag0 or rag1: nu = max(nu, 3)
    vs = np.linspace(-w / 2, w / 2, nv + 1); us = np.linspace(0, 1, nu + 1)
    def ends(r):
        if not r: return np.zeros(nv + 1)
        if nv >= 20:
            x = vs / w + .5; e = sum(a * np.interp(x, np.linspace(0, 1, f + 1), RNG.random(f + 1)) for f, a in ((2, .55), (5, .32), (11, .22), (nv, .16)))
            for _ in range(2): e += .45 * np.exp(-((x - RNG.random()) / rr_(.02, .06)) ** 2)
            return r * np.clip(e - .25, 0, 1.4)
        e = RNG.random(nv + 1) ** 2 * r; e += np.interp(vs, [-w / 2, w / 2], RNG.uniform(0, r * 0.8, 2)); return e
    e0, e1 = ends(rag0) if cut0 is None else np.asarray(cut0), ends(rag1) if cut1 is None else np.asarray(cut1)
    A = us[:, None] * (L - e0 - e1)[None] + e0[None]; B = np.broadcast_to(vs, A.shape).copy()
    if edge:
        k = RNG.random(nu + 1) ** 3 * edge; k2 = RNG.random(nu + 1) ** 3 * edge; B[:, 0] += k; B[:, -1] -= k2
    C = cup * (1 - (2 * B / w) ** 2) + bow * 4 * (A / L) * (1 - A / L) + twist * (A / L - 0.5) * B
    X = p + A[..., None] * U + B[..., None] * V + C[..., None] * N; top = (X + N * t / 2).reshape(-1, 3); bot = (X - N * t / 2).reshape(-1, 3); uv = np.stack([A, B], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij"); a = (i * (nv + 1) + j).ravel(); b = a + nv + 1; c = b + 1; d = a + 1; n = len(top)
    rnd = RNG.random(3) if rnd is None else rnd
    F = np.vstack([np.stack([a, b, c, d], 1), np.stack([a, d, c, b], 1) + n]); ring = []
    ring += [(k * (nv + 1), (k + 1) * (nv + 1)) for k in range(nu)][::-1]; ring = [(b, a) for a, b in ring]                                                    # v- edge
    ring = [(k * (nv + 1), (k + 1) * (nv + 1)) for k in range(nu)]; e2 = [((k + 1) * (nv + 1) + nv, k * (nv + 1) + nv) for k in range(nu)]
    e3 = [(k + 1, k) for k in range(nv)]; e4 = [(nu * (nv + 1) + k, nu * (nv + 1) + k + 1) for k in range(nv)]
    P = np.vstack([top, bot]); G = np.array([(y, x, x + n, y + n) for x, y in ring + e2]); H = np.array([(y, x, x + n, y + n) for x, y in e3 + e4])
    if warp is not None: P = warp(P)
    UV = np.vstack([uv, uv]); bag.add(mat, P, np.vstack([F, G]), UV[np.vstack([F, G]).reshape(-1)], rnd, sp); bag.add(mat, P, H, UV[H.reshape(-1)] , rnd, (1, sp[1], sp[2]))

def quad(bag, mat, P4, uv=None, rnd=None, sp=(0, 0, 0)):
    P4 = np.asarray(P4, float); uv = uv if uv is not None else [(0, 0), (np.linalg.norm(P4[1] - P4[0]), 0), (np.linalg.norm(P4[1] - P4[0]), np.linalg.norm(P4[3] - P4[0])), (0, np.linalg.norm(P4[3] - P4[0]))]
    bag.add(mat, P4, [list(range(len(P4)))], np.asarray(uv, float), rnd, sp)

def tube(bag, mat, pts, r, m=10, rnd=None, cap=True, sp=(0, 0, 0), squash=1.0):
    """continuous tube along a polyline, radius r (number or one per point)"""
    pts = np.asarray(pts, float); n = len(pts); r = np.broadcast_to(np.asarray(r, float), (n,)); T = np.gradient(pts, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    a = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0]); N = np.cross(T[0], a); N /= np.linalg.norm(N); P = []; ang = np.arange(m) * 2 * np.pi / m; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for i in range(n):
        N = N - T[i] * (N @ T[i]); N /= np.linalg.norm(N) + 1e-12; B = np.cross(T[i], N); P.append(pts[i] + r[i] * (np.cos(ang)[:, None] * N + squash * np.sin(ang)[:, None] * B))
    P = np.vstack(P); i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij"); i, j = i.ravel(), j.ravel(); j2 = (j + 1) % m; F = np.stack([i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j], 1)
    c = 2 * np.pi / m; uv = np.stack([np.stack([L[i], j * c * r[i]], 1), np.stack([L[i], (j + 1) * c * r[i]], 1), np.stack([L[i + 1], (j + 1) * c * r[i + 1]], 1), np.stack([L[i + 1], j * c * r[i + 1]], 1)], 1).reshape(-1, 2)
    rnd = RNG.random(3) if rnd is None else rnd; bag.add(mat, P, F, uv, rnd, sp)
    if cap: bag.add(mat, np.vstack([P[:m], P[-m:]]), [list(range(m))[::-1], [m + k for k in range(m)]], np.vstack([np.stack([np.cos(ang), np.sin(ang)], 1) * r[0], np.stack([np.cos(ang), np.sin(ang)], 1) * r[-1]])[np.r_[np.arange(m)[::-1], m + np.arange(m)]], rnd, (1, 0, 0))

def grid_surface(bag, mat, X, uv=None, rnd=None, flip=False, thick=0.0, N=None):
    """X (nu, nv, 3) -> quads"""
    nu, nv = X.shape[:2]; i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij"); a = (i * nv + j).ravel(); F = np.stack([a, a + nv, a + nv + 1, a + 1], 1); F = F[:, ::-1] if flip else F
    if uv is None: uv = np.stack([np.linalg.norm(X - X[:1], axis=-1), np.linalg.norm(X - X[:, :1], axis=-1)], -1)
    uv = uv.reshape(-1, 2); P = X.reshape(-1, 3); bag.add(mat, P, F, uv[F.reshape(-1)], rnd)
    if thick and N is not None: bag.add(mat, P + np.asarray(N) * thick, F[:, ::-1], uv[F[:, ::-1].reshape(-1)], rnd)

def inside(poly, x, y):
    poly = np.asarray(poly, float); x, y = np.asarray(x, float), np.asarray(y, float); r = np.zeros(x.shape, bool); n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if y0 == y1: continue
        r ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r
def subtract(a0, a1, cuts):
    """interval minus intervals"""
    r = [(a0, a1)]
    for c0, c1 in cuts:
        n = []
        for s, e in r:
            if c1 <= s or c0 >= e: n.append((s, e)); continue
            if c0 > s: n.append((s, c0))
            if c1 < e: n.append((c1, e))
        r = n
    return r
