"""Floors, ceilings and what lies on them; positions read from the rectified floor / ceiling photos (work/r/fl_*, ce_*)."""
import numpy as np
from core import *
import warp as WP
UP = np.array([0, 0, 1.0])
def clip_line(polys, p, q, n=60):
    """parts of the segment p-q outside the polygons -> [(t0, t1, cut0, cut1)]"""
    t = np.linspace(0, 1, n); X = p[None] + (q - p)[None] * t[:, None]; bad = np.zeros(n, bool)
    for po in polys: bad |= inside(po, X[:, 0], X[:, 1])
    r = []; i = 0
    while i < n:
        if bad[i]: i += 1; continue
        j = i
        while j + 1 < n and not bad[j + 1]: j += 1
        if j > i: r.append((t[i], t[j], i > 0, j < n - 1))
        i = j + 1
    return r
class FL:
    def __init__(s, bag): s.b = bag
    def boards(s, box, ax, w, joints, zf, mat, holes=(), t=0.018, joist=0.45, nails=True, lift=(), joists=True, var=0.012, jmat="old"):
        """box x0,y0,x1,y1; ax = direction of the boards; joints = butt joints along the boards (alternating); lift = ((centre across, a0, a1, dz, tilt), ...)"""
        x0, y0, x1, y1 = box; (a0, a1), (c0, c1) = ((x0, x1), (y0, y1)) if ax == "x" else ((y0, y1), (x0, x1)); k = max(1, int(round((c1 - c0) / w))); w2 = (c1 - c0) / k; edges = np.linspace(c0, c1, k + 1); edges[1:-1] += RNG.normal(0, var, k - 1)
        P = lambda a, c, dz=0.0: np.array([a, c, 0.0]) if ax == "x" else np.array([c, a, 0.0])
        Z = lambda p: float(zf(p[0], p[1]))
        for i in range(k):
            c = (edges[i] + edges[i + 1]) / 2; wd = edges[i + 1] - edges[i]; js = [a0] + [j + rr(-.01, .01) for q, j in enumerate(joints) if (q + i) % 2 == 0] + [a1]; js = sorted(js)
            for b0, b1 in zip(js[:-1], js[1:]):
                p, q = P(b0 + 0.001, c), P(b1 - 0.001, c)
                for t0, t1, h0, h1 in clip_line(holes, p, q):
                    u, v = p + (q - p) * t0, p + (q - p) * t1; dz0 = dz1 = 0.0
                    for lc, l0, l1, dz, tl in lift:
                        if abs(lc - c) < wd * 0.6 and b0 < (l0 + l1) / 2 < b1: dz0, dz1 = dz - tl, dz + tl
                    u[2], v[2] = Z(u) - t / 2 + dz0, Z(v) - t / 2 + dz1; fl = .08 if mat == "floor" else 1.0; g = (0.0008 + 0.0028 * RNG.random() ** 3) * (.38 if mat == "floor" else 1)
                    n = max(1, int(np.linalg.norm(v - u) / 1.2)); prev = u                                            # follow the settled floor
                    plank(s.b, mat, u, v, wd - g, t, UP, rag0=rr(0.08, 0.3) if h0 else 0, rag1=rr(0.08, 0.3) if h1 else 0, cup=rr(-0.0008, 0.0012) * fl, bow=float(np.clip(Z((u + v) / 2) - (Z(u) + Z(v)) / 2, -.03, .03)) + rr(-.0006, .001) * fl, twist=rr(-.0025, .0025) * fl)
                    if nails:
                        for a in np.arange(np.ceil((b0 + .05) / joist) * joist, b1, joist):
                            for da in (-wd * .32, wd * .32):
                                X = P(a + rr(-.006, .006), c + da + rr(-.005, .005))
                                if any(inside(h, np.array([X[0]]), np.array([X[1]]))[0] for h in holes): continue
                                X[2] = Z(X) + 0.0012 + dz0; g6 = np.arange(6) * np.pi / 3; quad(s.b, "nail", X + 0.0035 * np.stack([np.cos(g6), np.sin(g6), 0 * g6], 1), uv=np.zeros((6, 2)))
        if joists:
            for a in np.arange(a0 + 0.05, a1, joist): p, q = P(a, c0), P(a, c1); p[2], q[2] = Z(p) - t - 0.03, Z(q) - t - 0.03; bar(s.b, jmat, p, q, 0.055, 0.06, N=UP, wear=0.04, seg=0.8)
            for c in np.arange(c0 + 0.45, c1, 0.91): p, q = P(a0, c), P(a1, c); p[2], q[2] = Z(p) - t - 0.115, Z(q) - t - 0.115; tube(s.b, jmat, [p + (q - p) * f + RNG.normal(0, .008, 3) for f in np.linspace(0, 1, 7)], 0.05, 10)
    def ceil(s, box, ax, w, zf, mat, battens, holes=(), bmat="beam", bt=(0.034, 0.030), rot=()):
        """board ceiling: boards along ax, thin battens below, across them; rot = polygons with rotten (darker) wood"""
        x0, y0, x1, y1 = box; (a0, a1), (c0, c1) = ((x0, x1), (y0, y1)) if ax == "x" else ((y0, y1), (x0, x1)); k = max(1, int(round((c1 - c0) / w))); w2 = (c1 - c0) / k; P = lambda a, c: np.array([a, c, 0.0]) if ax == "x" else np.array([c, a, 0.0]); Z = lambda p: float(zf(p[0], p[1]))
        for i in range(k):
            c = c0 + (i + 0.5) * w2; js = [a0] + ([(a0 + a1) / 2 + rr(-.5, .5)] if a1 - a0 > 3.7 else []) + [a1]
            for b0, b1 in zip(js[:-1], js[1:]):
                p, q = P(b0, c), P(b1, c)
                for t0, t1, h0, h1 in clip_line(holes, p, q):
                    u, v = p + (q - p) * t0, p + (q - p) * t1; m = (u + v) / 2; u[2], v[2] = Z(u) + 0.008, Z(v) + 0.008 + rr(-.002, .004); mm = "ply_rot" if any(inside(r, np.array([m[0]]), np.array([m[1]]))[0] for r in rot) else mat
                    plank(s.b, mm, u, v, w2 + 0.012, 0.007, UP, rag0=rr(.1, .4) if h0 else 0, rag1=rr(.1, .4) if h1 else 0, bow=float(np.clip(Z(m) - (Z(u) + Z(v)) / 2, -.05, .05)), cup=rr(-.002, .004), twist=rr(-.012, .012))
        for a in battens:
            p, q = P(a, c0), P(a, c1)
            for t0, t1, h0, h1 in clip_line(holes, p, q):
                u, v = p + (q - p) * t0, p + (q - p) * t1; n = max(1, int(np.linalg.norm(v - u) / 0.9)); T = np.linspace(0, 1, n + 1); X = [u + (v - u) * f for f in T]
                for x in X: x[2] = Z(x) - bt[1] / 2 - 0.002
                r = RNG.random(3)
                for x, y in zip(X[:-1], X[1:]): bar(s.b, bmat, x, y, bt[0], bt[1], N=UP, rnd=r, rag=(0, 0.04 if h1 else 0))
    def edge(s, pts, zf, mat="beam", w=0.05, h=0.045):
        for p, q in zip(pts[:-1], pts[1:]):
            p, q = np.array([*p, 0.0]), np.array([*q, 0.0]); n = max(1, int(np.linalg.norm(q - p) / 1.0)); X = [p + (q - p) * f for f in np.linspace(0, 1, n + 1)]
            for x in X: x[2] = float(zf(x[0], x[1])) - h / 2 + 0.004
            r = RNG.random(3)
            for x, y in zip(X[:-1], X[1:]): bar(s.b, mat, x, y, w, h, N=UP, rnd=r)
    # ---------------------------------------------------------------- loose things
    def stick(s, p, q, w=0.03, t=0.02, mat="old", z=None, dz=(0, 0), zf=None, rag=(0, 0), wear=0.02):
        p, q = np.array([p[0], p[1], 0.0]), np.array([q[0], q[1], 0.0]); zf = zf or WP.floorW; p[2] = (float(zf(p[0], p[1])) if z is None else z) + t / 2 + 0.002 + dz[0]; q[2] = (float(zf(q[0], q[1])) if z is None else z) + t / 2 + 0.002 + dz[1]; bar(s.b, mat, p, q, w, t, N=UP + RNG.normal(0, .06, 3), wear=wear, rag=rag, seg=0.5)
    def plankf(s, p, q, w=0.2, t=0.015, mat="old", z=None, dz=(0, 0), zf=None, rag=(0, 0), **k):
        p, q = np.array([p[0], p[1], 0.0]), np.array([q[0], q[1], 0.0]); zf = zf or WP.floorW; p[2] = (float(zf(p[0], p[1])) if z is None else z) + t / 2 + 0.002 + dz[0]; q[2] = (float(zf(q[0], q[1])) if z is None else z) + t / 2 + 0.002 + dz[1]; plank(s.b, mat, p, q, w, t, UP + RNG.normal(0, .03, 3), rag0=rag[0], rag1=rag[1], bow=k.pop("bow", rr(0, .006)), edge=k.pop("edge", 0.006), **k)
    def flake(s, c, r, mat, z=None, zf=None, t=0.006, n=7, tilt=0.12, elong=1.0):
        """broken flat piece (plaster, glass, tile, board): irregular polygon with thickness"""
        zf = zf or WP.floorW; a = np.sort(RNG.uniform(0, 2 * np.pi, n)); R = r * RNG.uniform(0.55, 1.1, n); th = rr(0, np.pi); x, y = R * np.cos(a) * elong, R * np.sin(a); X, Y = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th); g = RNG.normal(0, tilt, 2); zz = X * g[0] + Y * g[1]; zz -= zz.min(); z0 = (float(zf(c[0], c[1])) if z is None else z) + 0.002
        top = np.stack([c[0] + X, c[1] + Y, z0 + zz + t], 1); bot = top - [0, 0, t]; F = [list(range(n)), list(range(n, 2 * n))[::-1]] + [[i, i + n, (i + 1) % n + n, (i + 1) % n][::-1] for i in range(n)]; L = np.concatenate([np.array(f) for f in F]); P = np.vstack([top, bot]); s.b.add(mat, P, F, (P[:, :2] - c[:2])[L])
    def box(s, c, size, mat, rot=0.0, tilt=0.0, z=None, open=False, th=0.012):
        """box (open crate) made of boards; c = (x, y, z of the bottom)"""
        w, d, h = size; r = np.radians(rot); U = np.array([np.cos(r), np.sin(r), 0]); V = np.array([-np.sin(r), np.cos(r), 0]); Wz = unit(UP + tilt * U); c = np.array(c, float); U = unit(U - Wz * (U @ Wz))
        for o in (-1, 1): plank(s.b, mat, c - U * w / 2 + V * o * (d / 2 - th / 2) + Wz * h / 2, c + U * w / 2 + V * o * (d / 2 - th / 2) + Wz * h / 2, h, th, V); plank(s.b, mat, c - V * (d / 2 - th) + U * o * (w / 2 - th / 2) + Wz * h / 2, c + V * (d / 2 - th) + U * o * (w / 2 - th / 2) + Wz * h / 2, h, th, U)
        plank(s.b, mat, c - U * (w / 2 - th) + Wz * th / 2, c + U * (w / 2 - th) + Wz * th / 2, d - 2 * th, th, Wz)
        if not open: plank(s.b, mat, c - U * w / 2 + Wz * (h + th / 2), c + U * w / 2 + Wz * (h + th / 2), d, th, Wz)
    def table(s, c, size, mat, rot=0.0, th=0.03, leg=0.06, rail=0.08, shelf=None, brace=False, boards=1, M=None):
        """c = centre on the floor, size = (w, d, h)"""
        w, d, h = size; T = M or tf(c, rot); U, V, Z = T(1, 0, 0) - T(0, 0, 0), T(0, 1, 0) - T(0, 0, 0), T(0, 0, 1) - T(0, 0, 0)
        for i in range(boards): y = -d / 2 + (i + .5) * d / boards; plank(s.b, mat, T(-w / 2, y, h - th / 2), T(w / 2, y, h - th / 2), d / boards - .002, th, Z, edge=0.003)
        lx, ly = w / 2 - leg * 1.0, d / 2 - leg * 1.0
        for i in (-1, 1):
            for j in (-1, 1): bar(s.b, mat, T(i * lx, j * ly, 0), T(i * lx, j * ly, h - th), leg, leg, N=V, wear=.02)
            bar(s.b, mat, T(i * lx, -ly, h - th - rail / 2), T(i * lx, ly, h - th - rail / 2), rail, 0.022, N=U)
            bar(s.b, mat, T(i * lx, -ly, 0.12), T(i * lx, ly, 0.12), 0.045, 0.025, N=U)
        for j in (-1, 1): bar(s.b, mat, T(-lx, j * ly, h - th - rail / 2), T(lx, j * ly, h - th - rail / 2), rail, 0.022, N=V)
        if shelf: bar(s.b, mat, T(-lx, 0, shelf), T(lx, 0, shelf), 0.05, 0.03, N=V)
        if brace:
            for j in (-1, 1): bar(s.b, mat, T(-lx, j * ly, 0.15), T(lx, j * ly, h - 0.15), 0.05, 0.022, N=V)
    def chair(s, c, rot, mat, M=None, seat=True, back=True, sc=1.0, slats=4, smat=None):
        """school chair: seat 0.33 x 0.32 at 0.33 m, posts to 0.62 m, one back rail; without seat only the frame is left"""
        T = M or tf(c, rot, sc); V = T(0, 1, 0) - T(0, 0, 0); U = T(1, 0, 0) - T(0, 0, 0); Z = T(0, 0, 1) - T(0, 0, 0); w, d, h, H = .33, .30, .33, .62; l = .034 * sc
        for i in (-1, 1):
            bar(s.b, mat, T(i * w / 2, -d / 2, 0), T(i * w / 2, -d / 2, h), l, l, N=V, wear=.03); bar(s.b, mat, T(i * w / 2, d / 2, 0), T(i * w / 2, d / 2 + .03, H if back else h), l, l, N=V, wear=.03)
            for z in (.09, h - .03): bar(s.b, mat, T(i * w / 2, -d / 2, z), T(i * w / 2, d / 2, z), .03 * sc, .018 * sc, N=U)
        for y in (-d / 2, d / 2): bar(s.b, mat, T(-w / 2, y, h - .03), T(w / 2, y, h - .03), .035 * sc, .018 * sc, N=V)
        bar(s.b, mat, T(-w / 2, 0, .09), T(w / 2, 0, .09), .03 * sc, .018 * sc, N=V)
        if back: bar(s.b, mat, T(-w / 2, d / 2 + .028, H - .05), T(w / 2, d / 2 + .028, H - .05), .045 * sc, .018 * sc, N=V)
        if seat:
            for k in range(slats): y = -d / 2 - .02 + (k + .5) * (d + .04) / slats; plank(s.b, mat, T(-w / 2 - .02, y, h + .008), T(w / 2 + .02, y, h + .008), ((d + .04) / slats - .004) * sc, .014 * sc, Z)
        if smat: X = np.array([[T(x, y, h - .06 - .05 * np.cos(x * 9) + rr(-.02, .02)) for y in np.linspace(-.12, .12, 5)] for x in np.linspace(-.14, .14, 5)]); grid_surface(s.b, smat, X)
def chair2(b, c, rot, mat):
    """the chair of f458: flat back posts to 0.64 m, two back rails, slatted seat and slatted shelf below"""
    T = tf(c, rot); O = T(0, 0, 0); U, V, Z = T(1, 0, 0) - O, T(0, 1, 0) - O, T(0, 0, 1) - O; w, d = .385, .24
    for i in (-1, 1):
        bar(b, mat, T(i * w / 2, d / 2, 0), T(i * w / 2, d / 2 + .02, .625), .050, .034, N=V, wear=.02); tube(b, mat, [T(i * w / 2, d / 2 + .003, .622), T(i * w / 2, d / 2 + .037, .622)], .025, 14); bar(b, mat, T(i * w / 2, -d / 2, 0), T(i * w / 2, -d / 2, .335), .038, .038, N=V, wear=.02)
        for z in (.135, .325): bar(b, mat, T(i * w / 2, -d / 2, z), T(i * w / 2, d / 2, z), .036, .020, N=U)
    for z, h in ((.565, .048), (.345, .045), (.115, .036)): y = d / 2 + .02 * z / .62; bar(b, mat, T(-w / 2, y, z), T(w / 2, y, z), h, .020, N=V, wear=.01)
    for z, h in ((.322, .034), (.115, .034)): bar(b, mat, T(-w / 2, -d / 2, z), T(w / 2, -d / 2, z), h, .020, N=V, wear=.01)
    for k in range(5): y = -d / 2 - .03 + (k + .5) * (d + .03) / 5; plank(b, mat, T(-w / 2 - .022, y, .352), T(w / 2 + .022, y, .352), (d + .03) / 5 - .005, .015, Z, edge=.003)
    for k in range(4): y = -d / 2 + .02 + (k + .5) * (d - .04) / 4; plank(b, mat, T(-w / 2, y, .150), T(w / 2, y, .150), .034, .013, Z, edge=.003)
def tf(c, rot=0.0, sc=1.0, tx=0.0, ty=0.0):
    """local -> world: rotation about z, then tilt about x / y (degrees)"""
    r, a, b = np.radians([rot, tx, ty]); Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); R = Rz @ Ry @ Rx * sc; c = np.array(c, float); return lambda x, y, z: c + R @ np.array([x, y, z], float)
