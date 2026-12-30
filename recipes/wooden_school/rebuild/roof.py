"""Tiled roofs of both buildings: every tile is a piece of its own, laid on a height field = plane of the slope + sag measured on the cloud."""
import os, numpy as np
from core import *
import warp as WP
from floors import clip_line, UP
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def blur(A, W, k):
    """normalised box blur, three passes"""
    for _ in range(3):
        for ax in (0, 1):
            for X in (A, W):
                c = np.cumsum(np.concatenate([np.zeros_like(np.take(X, [0], ax)).repeat(k + 1, ax), X, np.zeros_like(np.take(X, [0], ax)).repeat(k, ax)], ax), ax); n = X.shape[ax]; X[...] = np.take(c, np.arange(2 * k + 1, 2 * k + 1 + n), ax) - np.take(c, np.arange(n), ax)
    return A / np.maximum(W, 1e-9), W
class Roof:
    """hip roof given by the four eave lines; gx = distance of the gable from the end eave (0: plain hip roof)"""
    def __init__(s, x0, x1, y0, y1, z0, k, gx=0.0):
        s.x0, s.x1, s.y0, s.y1, s.z0, s.k, s.gx = x0, x1, y0, y1, z0, k, gx; s.half = (y1 - y0) / 2; s.res = None
        f = os.path.join(HERE, "work", "roof_z.npz")                             # measured heights of the roof from above: Z (rows along y, nan = nothing seen), x0, y0, cell size q
        if not os.path.exists(f): s.g = (x0 - 1.0, y0 - 1.0, 1.0); s.res = np.zeros((int(y1 - y0) + 4, int(x1 - x0) + 4)); return        # none here: straight roof
        d = np.load(f); Z = d["Z"].astype(float); q = float(d["q"]); gx0, gy0 = float(d["x0"]), float(d["y0"]); ny, nx = Z.shape; X, Y = np.meshgrid(gx0 + (np.arange(nx) + .5) * q, gy0 + (np.arange(ny) + .5) * q); R = Z - .025 - s.plane(X, Y); ok = np.isfinite(R) & (np.abs(R) < .22) & (X > x0) & (X < x1) & (Y > y0 + s.half + .15) & (Y < y1 - .1); A = np.where(ok, R, 0.0); W = ok.astype(float); A, W = blur(A, W, 3); m = W > W.max() * .02; s.res = np.where(m, np.clip(A, -.14, .14), 0.0); s.g = (gx0, gy0, q)
    def d(s, x, y):
        a = np.minimum(y - s.y0, s.y1 - y); e = np.minimum(x - s.x0, s.x1 - x); return np.where((e < s.gx) | (s.gx == 0), np.minimum(a, e), a) if s.gx else np.minimum(a, e)
    def plane(s, x, y): return s.z0 + s.k * s.d(np.asarray(x, float), np.asarray(y, float))
    end = False
    def z(s, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); z = s.plane(x, y) if not s.end else s.z0 + s.k * np.minimum(x - s.x0, s.x1 - x); gx0, gy0, q = s.g; ny, nx = s.res.shape; ym = np.where(y < s.y0 + s.half, s.y0 + s.y1 - y, y); fx, fy = np.clip((x - gx0) / q - .5, 0, nx - 1.001), np.clip((ym - gy0) / q - .5, 0, ny - 1.001); i, j = fx.astype(int), fy.astype(int); u, v = fx - i, fy - j; R = s.res; r = (R[j, i] * (1 - u) + R[j, i + 1] * u) * (1 - v) + (R[j + 1, i] * (1 - u) + R[j + 1, i + 1] * u) * v; return z + r * np.where(y < s.y0 + s.half, .5, 1.0)
    def slopes(s):
        """(name, corner of the eave line, along, up, length, depth limit as function of the distance along)"""
        Lx, Ly = s.x1 - s.x0, s.y1 - s.y0; h = s.half; g = s.gx
        def lim(L, gab): 
            def f(u):
                e = np.minimum(u, L - u); return np.minimum(np.where(e < gab, e, h) if gab else e, h)
            return f
        endlim = lambda u: np.minimum(np.minimum(u, Ly - u), g + .27 if g else h)
        return [("yard", (s.x1, s.y1), (-1, 0), (0, -1), Lx, lim(Lx, g)), ("hill", (s.x0, s.y0), (1, 0), (0, 1), Lx, lim(Lx, g)), ("west", (s.x0, s.y1), (0, -1), (1, 0), Ly, endlim), ("east", (s.x1, s.y0), (0, 1), (-1, 0), Ly, endlim)]
SS = np.array([0, .06, .18, .34, .50, .64, .73, .775, .82, .88, .94, .985, 1.03]); SH = np.array([.016, .006, -.001, -.004, -.002, .005, .014, .031, .043, .047, .042, .027, .006])
def tiles(b, mat, R, sl, w, c, holes=(), flip=False, jit=1.0, slip=.004, ball=True):
    """interlocking pan tiles: lower edge raised on the course below, front lip, rounded eave ends"""
    name, O, U, D, L, lim = sl; O, U, D = np.array(O, float), np.array(U, float), np.array(D, float); nc = int(round(L / w)); w = L / nc; dm = float(np.max(lim(np.linspace(0, L, 400)))); nr = int(np.ceil(dm / c)); ov = c * 1.28; ss = 1 - SS[::-1] if flip else SS; sh = SH[::-1] if flip else SH; m = len(ss); V, F, UV, RN = [], [], [], []; n0 = 0; nh = np.array([0, 0, 1.0])
    for r in range(nr):
        d0 = r * c - (.035 if r == 0 else 0)
        for i in range(nc):
            uc = (i + .5) * w; l0 = float(lim(np.array([uc]))[0])
            if d0 > l0 - .02 and d0 > float(np.max(lim(np.array([i * w, (i + 1) * w])))) - .02: continue
            p = O + U * uc + D * (d0 + c / 2); hit = any(inside(h, np.array([p[0] + rr(-.05, .05)]), np.array([p[1] + rr(-.05, .05)]))[0] for h in holes)
            if hit: continue
            near = any(np.min(np.hypot(*(np.asarray(h) - p).T)) < .45 for h in holes); j = jit * (5 if near else 1); off = rr(-.004, .004) * j; dd = rr(-.004, .004) * j - (rr(.02, .09) if RNG.random() < slip * (12 if near else 1) and (r > 0 or near) else 0); rot = rr(-.012, .012) * j; lift = rr(0, .006) * j; g = []
            for t, dz in ((0.0, .024), (.45, .0135), (1.0, 0.0)):
                u = uc + (ss - .5) * w + off - rot * t * ov; dv = d0 + dd + t * ov + rot * (ss - .5) * w; u2 = np.clip(u, 0, L); lm = lim(u2); dv = np.minimum(dv, np.maximum(lm, 0) + .02); q = O[None] + U[None] * u2[:, None] + D[None] * dv[:, None]; g.append(np.stack([q[:, 0], q[:, 1], R.z(q[:, 0], q[:, 1]) + sh + dz + lift], 1))
            top = np.vstack(g); th = .015 if r else .024; lip = g[0] - nh * th - np.r_[D, 0] * -.002; vv = np.vstack([top, lip]); a = np.arange(m - 1); f = [np.stack([a, a + 1, a + 1 + m, a + m], 1), np.stack([a, a + 1, a + 1 + m, a + m], 1) + m, np.stack([a + 1, a, a + 3 * m, a + 1 + 3 * m], 1)]; f = np.vstack(f); f = f[:, ::-1] if (np.cross(np.r_[U, 0], np.r_[D, 0])[2] < 0) else f; uvv = np.vstack([np.stack([ss * w, np.full(m, t * ov)], 1) for t in (0, .45, 1.0, -.02)]); V.append(vv); F.append(f + n0); UV.append(uvv[f.reshape(-1)]); RN.append(np.tile(RNG.random(3), (len(f), 1))); n0 += len(vv)
            if r == 0 and ball: k = int(np.argmax(sh)); pc = g[0][k]; e = -np.r_[D, 0.0]; R0 = .034; tube(b, "tile_end", [pc - e * .03 + [0, 0, -.028], pc + e * .012 + [0, 0, -.030], pc + e * .026 + [0, 0, -.031], pc + e * .036 + [0, 0, -.032]], [R0, R0, R0 * .82, R0 * .35], 12)
    V, F, UV, RN = np.vstack(V), np.vstack(F), np.vstack(UV), np.vstack(RN); T = np.full(len(F), 4); s = b.d.setdefault(mat, dict(V=[], L=[], T=[], UV=[], R=[], S=[], n=0)); s["V"].append(V); s["L"].append(F.reshape(-1) + s["n"]); s["T"].append(T); s["UV"].append(UV); s["R"].append(RN); s["S"].append(np.zeros((len(F), 3))); s["n"] += len(V)
def ridge(b, mat, pts, courses=3, w0=.26, r=.070, seg=.25, h0=0.0, hc=.026, gap=()):
    """ridge: stacked flat tiles, each course a little narrower, round cover tiles with collars on top; pts = polyline of the line below the ridge"""
    pts = np.asarray(pts, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; at = lambda s: np.array([np.interp(s, L, pts[:, k]) for k in range(3)]); n = max(1, int(round(L[-1] / seg))); q = L[-1] / n
    for i in range(n):
        s0, s1 = i * q, (i + 1) * q; mid = (s0 + s1) / 2 / L[-1]
        if any(a <= mid <= c for a, c in gap): continue
        a, e = at(s0), at(s1); U, V, N = frame(e - a, UP)
        for k in range(courses): o = N * (h0 + (k + .5) * hc); jx = V * rr(-.004, .004); bar(b, mat, a + o + jx + U * .001, e + o + jx - U * .001, w0 - .022 * k, hc - .004, N=N, ch=.003)
        ho = h0 + courses * hc; ang = np.linspace(-.12, np.pi + .12, 11); jr = rr(-.004, .004)
        def ring(s, rad): p = a + (e - a) * s + N * (ho + jr); return np.array([p + rad * (np.cos(t) * V + np.sin(t) * N * .92) for t in ang])
        X = np.array([ring(0, r * .55), ring(0, r + .013), ring(.13, r + .013), ring(.15, r), ring(.6, r * 1.0), ring(1.04, r * .97)]); grid_surface(b, mat, X, flip=True)
def oni(b, mat, p, d, w=.34, h=.36, ball=True, th=.075):
    """ridge end tile: shouldered plate with a boss, facing direction d"""
    d = unit(np.r_[d, 0.0]); s = np.array([-d[1], d[0], 0]); ol = np.array([(-.5, -.12), (.5, -.12), (.52, .22), (.38, .45), (.30, .80), (.16, 1.0), (-.16, 1.0), (-.30, .80), (-.38, .45), (-.52, .22)]) * [w, h]; n = len(ol); V = [np.array(p) + s * x + UP * z + d * o for o in (-th / 2, th / 2) for x, z in ol]; b.add(mat, V, [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)], np.zeros((6 * n, 2)))
    c = np.array(p) + UP * h * .45 + d * th / 2; tube(b, mat, [c, c + d * .02, c + d * .032], [w * .25, w * .235, w * .12], 16)
    if ball: tube(b, mat, [np.array(p) + UP * h * .93 - d * .16, np.array(p) + UP * h * .95 + d * .08, np.array(p) + UP * h * .95 + d * .105], [.078, .078, .05], 14)
def carp(b, R, sl, holes, mat="sheath", bw=.20, dz=-.030, rf=.455, below=.075, eave=.10):
    """sheathing boards along the eaves and rafters below them"""
    name, O, U, D, L, lim = sl; O, U, D = np.array(O, float), np.array(U, float), np.array(D, float); dm = float(np.max(lim(np.linspace(0, L, 400)))); n = int(np.ceil((dm - eave) / bw)); P = lambda u, d: O + U * u + D * d
    for i in range(n):
        d = eave + (i + .5) * bw; us = np.linspace(0, L, 801); ok = lim(us) >= d - bw * .3
        if not ok.any(): continue
        u0, u1 = us[ok][0], us[ok][-1]; js = sorted([u0, u1] + [x for x in np.arange(u0 + rr(.8, 3.6), u1 - .3, 3.64)])
        for a, c in zip(js[:-1], js[1:]):
            p, q = np.r_[P(a + .002, d), 0], np.r_[P(c - .002, d), 0]
            for t0, t1, h0, h1 in clip_line(holes, p, q, 90):
                x, y = p + (q - p) * t0, p + (q - p) * t1; k = max(1, int(np.linalg.norm(y - x) / 1.2)); X = [x + (y - x) * f for f in np.linspace(0, 1, k + 1)]; rnd = RNG.random(3)
                for e in X: e[2] = float(R.z(e[0], e[1])) + dz
                nn = unit(np.r_[-D * R.k, 1.0])
                for m, (e, g) in enumerate(zip(X[:-1], X[1:])): plank(b, mat, e, g, bw - .004, .012, nn, rag0=rr(.08, .35) if (h0 and m == 0) else 0, rag1=rr(.08, .35) if (h1 and m == k - 1) else 0, rnd=rnd)
    for u in np.arange(rf / 2, L, rf):
        l = float(lim(np.array([u]))[0])
        if l < .25: continue
        p, q = np.r_[P(u, .12), 0], np.r_[P(u, l), 0]
        for t0, t1, h0, h1 in clip_line(holes, p, q, 60):
            if (h0 or h1) and RNG.random() < .35: t0, t1 = max(0, t0 - rr(0, .12)), min(1, t1 + rr(0, .12))
            x, y = p + (q - p) * t0, p + (q - p) * t1
            for e in (x, y): e[2] = float(R.z(e[0], e[1])) + dz - .012 - .03
            bar(b, "old" if (h0 or h1) else mat, x, y, .045, .058, N=UP, seg=1.0, rag=(.05 if h0 else 0, .08 if h1 else 0), wear=.02)
def eaves(b, wall, out, zf, a0, a1, ax, sgn, mats, holes=(), bw=.24, fh=.17, kaya=.055, dmg=(), lift=0.0, tight=False):
    """soffit boards across the eave, fascia, tilting fillet above it.  wall / out: coordinate of the wall face and of the fascia"""
    ms, mf, mk = mats; P = lambda a, c, z: np.array([a, c, z]) if ax == "x" else np.array([c, a, z]); n = int((a1 - a0) / bw); w = (a1 - a0) / n
    for i in range(n):
        a = a0 + (i + .5) * w; c = (wall + out) / 2; p = P(a, c, 0)
        if any(inside(h, np.array([p[0]]), np.array([p[1]]))[0] for h in holes): continue
        z = float(zf(a)) + lift; plank(b, ms, P(a, wall, z + .012 + rr(0, .003)), P(a, out, z + .012 + rr(0, .003)), w - (.002 if tight else rr(.002, .008)), .010, UP, twist=rr(-.01, .01), cup=rr(0, .003))
    L = np.arange(a0 - (.0), a1 + 1.0, 1.82); L = np.r_[L[L < a1 - .4], a1]; o = P(0, 1.0, 0) - P(0, 0, 0)
    for u, v in zip(L[:-1], L[1:]):
        for t0, t1, h0, h1 in clip_line([[(q[0], q[1]) for q in h] for h in holes], P(u, out - sgn * .05, 0), P(v, out - sgn * .05, 0), 40):
            x, y = u + (v - u) * t0, u + (v - u) * t1; zx, zy = float(zf(x)) + lift, float(zf(y)) + lift; rg = (.12 if h0 else 0, .12 if h1 else 0); plank(b, mf, P(x, out, zx + fh / 2 - .015), P(y, out, zy + fh / 2 - .015), fh, .026, o, rag0=rg[0], rag1=rg[1], edge=.008); bar(b, mk, P(x, out + sgn * .035, zx + fh - .015 + kaya / 2), P(y, out + sgn * .035, zy + fh - .015 + kaya / 2), .085, kaya, N=UP, wear=.03, seg=.6, rag=rg)
            bar(b, mf, P(x, wall + sgn * .02, zx - .012), P(y, wall + sgn * .02, zy - .012), .04, .035, N=UP)
def hipline(R, c, d, d0, d1, up=.03, n=12):
    """points on the ridge line over a hip: from the corner c, direction d (45 deg)"""
    t = np.linspace(d0, d1, n); x, y = c[0] + d[0] * t, c[1] + d[1] * t; return np.stack([x, y, R.z(x, y) + up], 1)
HOLES_W = [[(2.85, 1.78), (2.88, .15), (3.75, -.05), (4.02, -.35), (4.1, -1.0), (5.1, -1.0), (5.2, -.2), (5.02, .6), (5.12, 1.75), (4.2, 1.95)], [(6.78, .25), (7.3, .12), (7.82, .3), (7.75, 1.0), (7.45, 1.38), (7.05, 1.3), (6.85, .9)]]
NW = [(-.35, 8.62), (-.05, 7.95), (.45, 7.45), (.75, 7.35), (.62, 7.72), (.10, 8.25)]
def west(b):
    R = Roof(-.65, 26.85, -.70, 8.85, 3.405, .607); T = "tile_w"
    for sl in R.slopes(): hs = HOLES_W if sl[0] == "hill" else ([NW] if sl[0] == "west" else ()); tiles(b, T, R, sl, .246, .1495, hs, flip=False, slip=.006 if sl[0] != "hill" else .012); carp(b, R, sl, hs)
    h = R.half; ym = (R.y0 + R.y1) / 2; xs = np.linspace(R.x0 + h, R.x1 - h, 40); ridge(b, T, np.stack([xs, np.full(40, ym), R.z(xs, np.full(40, ym)) + .012], 1), 5, .30, .072, .262, hc=.034); [oni(b, T, (x, ym, float(R.z(np.array([x - d * .1]), np.array([ym]))[0]) + .02), (d, 0), .26, .29, False, .10) for x, d in ((R.x0 + h - .02, -1), (R.x1 - h + .02, 1))]
    for c, d, g in (((R.x0, R.y1), (1, -1), ((0, .16),)), ((R.x0, R.y0), (1, 1), ()), ((R.x1, R.y1), (-1, -1), ()), ((R.x1, R.y0), (-1, 1), ())): ridge(b, T, hipline(R, c, d, .22, h - .1), 2, .24, .066, .255, gap=g, hc=.030); 
    for c, d in (((R.x0, R.y0), (1, 1)), ((R.x1, R.y1), (-1, -1)), ((R.x1, R.y0), (-1, 1))): p = hipline(R, c, d, .17, .5, .0, 2)[0]; oni(b, T, p, (-d[0], -d[1]), .22, .17, False)
    # broken corner: rotten boards and slipped tiles
    for i in range(9): p = np.array([rr(-.3, .3), rr(7.9, 8.6), 0]); q = p + [rr(.2, .5), rr(-.5, -.2), 0]; p[2], q[2] = float(R.z(p[0], p[1])) + rr(-.02, .04), float(R.z(q[0], q[1])) + rr(-.02, .05); bar(b, "old", p, q, rr(.04, .10), rr(.02, .05), N=UP, wear=.12, rag=(.1, .1), seg=.12)
    z = WP.eaveW; M = ("eave", "fascia", "fascia"); eaves(b, 8.235, 8.70, z, -.50, 26.70, "x", 1, M); eaves(b, -.035, -.55, z, -.50, 26.70, "x", -1, ("eave_dark", "ext_black", "fascia"), holes=[HOLES_W[0]], tight=True); [quad(b, "gap", [[u, -.52, float(z(u)) + .040], [v, -.52, float(z(v)) + .040], [v, -.04, float(z(v)) + .040], [u, -.04, float(z(u)) + .040]]) for u, v in [*zip(np.linspace(-.48, 3.9, 6)[:-1], np.linspace(-.48, 3.9, 6)[1:]), *zip(np.linspace(5.2, 26.6, 24)[:-1], np.linspace(5.2, 26.6, 24)[1:])]]; eaves(b, -.035, -.50, lambda a: 3.315, -.55, 8.70, "y", -1, ("clap_green", "ext_green", "fascia")); eaves(b, 26.435, 26.70, lambda a: 3.22, -.55, 8.70, "y", 1, M)
    # roof carpentry that shows through the holes: tie beams (logs), posts, purlins
    for x in (.0, 2.75, 4.6, 6.4, 8.25, 10.0, 11.85, 13.7, 15.5, 17.3, 19.5, 21.8, 24.1, 26.35): t = np.linspace(-.02 if x != 4.6 else .1, 8.2, 12); tube(b, "beam", np.stack([np.full(12, x), t, 3.34 + .12 * np.sin((t + .1) / 8.4 * np.pi)], 1), .10, 12); [bar(b, "beam", [x, y, 3.4], [x, y, float(R.z(np.array([x]), np.array([y]))[0]) - .20], .10, .10, N=[1, 0, 0]) for y in (1.4, 2.8, 4.08, 5.4, 6.8) if 1.0 < x < 25.5]
    for y in (1.4, 2.8, 4.08, 5.4, 6.8): e = min(y + .7, 8.85 - y); xs = np.linspace(R.x0 + e, R.x1 - e, 14); tube(b, "beam", np.stack([xs, np.full(14, y), R.z(xs, np.full(14, y)) - .155], 1), .055, 10)
    # broken rafters, hanging sheathing in the big hole
    for p, q, w, t in (((4.0, 1.1, 3.55), (3.0, .1, 3.02), .06, .06), ((4.3, 1.15, 3.6), (4.9, .6, 3.25), .06, .05), ((4.1, 1.9, 4.75), (4.08, -.45, 3.42), .05, .06), ((3.6, .2, 3.35), (4.7, .1, 2.9), .14, .012), ((4.6, .3, 3.5), (5.1, -.4, 3.15), .16, .012), ((3.1, -.3, 3.25), (4.2, -.55, 3.12), .15, .02)): bar(b, "old", p, q, w, t, N=UP, wear=.06, rag=(.05, .12), seg=.3)
    for i in range(16): x, y = rr(5.0, 5.25), rr(-.6, .3); p = np.array([x, y, 3.32 + .607 * (y + .7) * .0 + rr(-.08, .06)]); bar(b, "sheath", p, p + [rr(-.75, -.2), rr(-.1, .1), rr(-.22, .02)], rr(.02, .1), .012, N=UP, rag=(.05, .1), seg=.15)
    return R
def east(b):
    for c_, a_, tl in (((29.70, 8.80, 3.70), .1, .30), ((29.52, 8.86, 3.655), -.35, .16)):                 # broken eave tiles, lifted over the gutter
        u = unit(np.array([np.cos(a_), np.sin(a_), 0.0])); v = unit(np.array([-np.sin(a_), np.cos(a_), -.592 + tl])); w = np.cross(u, v); ss = np.linspace(-.5, .5, 9); X = np.array([[np.array(c_) + u * s_ * .25 + v * t + w * (.022 * np.cos(s_ * 5.2)) for s_ in ss] for t in (-.13, .0, .12 + 0 * rr(0, 1))]); grid_surface(b, "tile_e", X); grid_surface(b, "tile_e", X - w * .014, flip=True)
    R = Roof(27.75, 43.85, .30, 9.05, 3.475, .592, gx=1.66); T = "tile_e"
    for sl in R.slopes(): R.end = sl[0] in ("west", "east"); tiles(b, T, R, sl, .261, .183, (), slip=.003); carp(b, R, sl, ()); R.end = False
    ym = (R.y0 + R.y1) / 2; xs = np.linspace(R.x0 + R.gx + .02, R.x1 - R.gx - .02, 30); zr = R.z(xs, np.full(30, ym)); ridge(b, T, np.stack([xs, np.full(30, ym), zr + .01], 1), 3, .28, .075, .262, hc=.032)
    for x, d in ((xs[0] - .05, -1), (xs[-1] + .05, 1)): oni(b, T, (x, ym, float(zr[0]) + .06), (d, 0), .34, .27, True)
    for ex, d in ((R.x0, 1), (R.x1, -1)):
        gx = ex + d * R.gx
        for sy, y in ((-1, R.y1), (1, R.y0)):
            t = np.linspace(R.gx - .12, R.half - .16, 14)
            for ox, cs, r in ((.055, 0, .062), (.33, 2, .066)): X = np.full(14, gx + d * ox); Y = y + sy * t; ridge(b, T, np.stack([X, Y, R.z(np.full(14, gx + d * .3), Y) + (.035 if cs == 0 else .02)], 1), cs, .23, r, .24, hc=.028)
            q = np.array([gx + d * .33, y + sy * (R.gx - .16)]); oni(b, T, (q[0], q[1], float(R.z(np.array([q[0]]), np.array([q[1]]))[0]) + .02), (0, -sy), .22, .19, False)
            nw = d == 1 and sy == -1; ridge(b, T, hipline(R, (ex, y), (d, sy), .30, R.gx + (-.36 if nw else .02), .02), 2, .24, .068, .25, hc=.030)
            if nw:                                                                                      # the upper end came apart: slipped cover and flat tiles lie on the slope
                hp = hipline(R, (ex, y), (d, sy), R.gx - .36, R.gx + .05, 0, 5); hd = unit(hp[-1] - hp[0]); hs = unit(np.cross(UP, hd)); hn = np.cross(hd, hs)
                def cover(c, ang, tilt, r=.070, l=.25):
                    u = unit(hd * np.cos(ang) + hs * np.sin(ang) + hn * tilt); v = unit(np.cross(hn, u)); w = np.cross(u, v); th = np.linspace(0, np.pi, 9); X = np.array([c + u * q + rr_ * (np.cos(t) * v + np.sin(t) * w) for q, rr_ in ((0, r + .012), (.03, r + .012), (.035, r), (l, r * .97)) for t in th]).reshape(4, 9, 3); grid_surface(b, T, X, flip=True); grid_surface(b, T, X * 1.0 - w * .012)
                cover(hp[1] + hn * .075, .25, .10); cover(hp[2] + hn * .055 + hs * .10, 1.0, -.05); cover(hp[0] + hn * .05 - hs * .24, -.8, -.12); cover(hp[3] + hn * .03 - hs * .05, 1.7, .05)
                for q, o, a_, h in ((.05, .02, .15, .020), (.16, -.06, .5, .038), (.27, .09, -.6, .020), (.10, -.21, 1.1, .030), (.36, -.10, 1.5, .022)): c_ = hp[0] + hd * q + hs * o + hn * h; u = hd * np.cos(a_) + hs * np.sin(a_) + hn * rr(-.12, .12); bar(b, T, c_ - u * .12, c_ + u * .12, .20, .018, N=hn, ch=.003)
            oni(b, T, hipline(R, (ex, y), (d, sy), .25, .5, .0, 2)[0], (-d, -sy), .24, .20, False)
            # barge boards and the timber behind them
            t = np.linspace(R.gx - .22, R.half, 8); Y = y + sy * t; Z = R.z(np.full(8, gx + d * .3), Y)
            for i in range(7): a, c = np.array([gx + d * .06, Y[i], Z[i] - .15]), np.array([gx + d * .06, Y[i + 1], Z[i + 1] - .15]); bar(b, "ext_pink", a, c, .20, .035, N=[1, 0, 0], ch=.004); bar(b, "ext_pink", a + [-d * .02, 0, .085], c + [-d * .02, 0, .085], .05, .05, N=[1, 0, 0])
        # gable wall: plaster triangle, two rails, posts
        xw = gx + d * .30; zb = 4.52; yk = lambda z: (z - R.z0) / R.k; P = [[xw, R.y0 + yk(zb), zb], [xw, R.y1 - yk(zb), zb], [xw, ym, float(zr[0]) - .05]]; b.add("plaster_white", P, [[0, 1, 2] if d < 0 else [2, 1, 0]], np.zeros((3, 2)))
        for z0, w, t in ((4.62, .11, .06), (4.80, .07, .05), (4.90, .035, .09)): bar(b, "ext_pink", [xw - d * t / 2, R.y0 + yk(z0) + .05, z0], [xw - d * t / 2, R.y1 - yk(z0) - .05, z0], w, t, N=[1, 0, 0])
        plank(b, "plaster_white", [xw - d * .012, R.y0 + yk(4.72), 4.715], [xw - d * .012, R.y1 - yk(4.72), 4.715], .07, .01, [1, 0, 0])
    z = lambda a: 3.18; M = ("soffit_pink", "fascia_e", "fascia_e")
    eaves(b, 8.235, 8.86, z, 27.95, 43.65, "x", 1, M, tight=True, bw=.23, holes=[[(29.42, 8.2), (29.68, 8.2), (29.68, 8.66), (29.42, 8.66)]]); eaves(b, .965, .49, z, 27.95, 43.65, "x", -1, M, tight=True, bw=.23); eaves(b, 28.365, 27.94, z, .49, 8.86, "y", -1, M, tight=True, bw=.23); eaves(b, 43.235, 43.66, z, .49, 8.86, "y", 1, M, tight=True, bw=.23)
    bar(b, "ext_pink", [27.80, 8.925, 3.50], [43.80, 8.925, 3.50], .045, .10, N=UP, seg=1.8); bar(b, "ext_pink", [27.80, .425, 3.50], [43.80, .425, 3.50], .045, .10, N=UP, seg=1.8); gutter(b, [(27.70, 9.035), (43.9, 9.035)], 3.475, -.035); gutter(b, [(27.70, .315), (43.9, .315)], 3.475, -.03); gutter(b, [(27.72, .30), (27.72, 9.05)], 3.42, -.02); gutter(b, [(43.88, .30), (43.88, 9.05)], 3.42, -.02)
    for x, y, wx, wy in ((28.02, 9.045, 28.36, 8.30), (28.05, .305, 28.56, .74), (43.5, 9.045, 43.24, 8.30), (43.5, .305, 43.24, .74)): tube(b, "pipe_rust" if wy < 2 else "tin_gutter", [[x, y, 3.38], [x, y, 3.28], [(x + wx) / 2, (y + wy) / 2, 3.12], [wx, wy, 2.98], [wx, wy, 2.8], [wx, wy, 1.0], [wx, wy, -.45]], .032, 12); [tube(b, "pipe_rust" if wy < 2 else "tin_gutter", [[wx, wy, h], [wx, wy, h + .03]], .038, 12) for h in (2.75, 1.6, .5)]
    for x in np.linspace(29.6, 42.0, 8): bar(b, "beam", [x, 1.0, 3.45], [x, 8.2, 3.45], .15, .2, N=UP)
    return R
def gutter(b, pts, z, fall=-.03, r=.036, mat="tin_gutter"):
    p, q = np.array([*pts[0], z]), np.array([*pts[1], z + fall]); n = int(np.linalg.norm(q - p) / .6); U, V, N = frame(q - p, UP); ang = np.linspace(np.pi, 2 * np.pi, 9); X = np.array([[p + (q - p) * t + (r * np.cos(a)) * V + (r * np.sin(a)) * N + N * (.004 * np.sin(t * 40) - .030 * np.exp(-((t - .10) / .05) ** 2)) for a in ang] for t in np.linspace(0, 1, n + 1)]); grid_surface(b, mat, X, flip=False); X2 = X * 1.0; grid_surface(b, mat, X2 - N * .002, flip=True)
    for s in (0, -1): b.add(mat, X[s], [list(range(9))], np.zeros((9, 2)))
    for t in np.arange(.45, np.linalg.norm(q - p), .91): c = p + U * t; tube(b, "metal_rust", [c + (r + .004) * (np.cos(a) * V + np.sin(a) * N) + N * (fall * t / np.linalg.norm(q - p)) for a in np.linspace(np.pi * .98, 2.02 * np.pi, 9)], .004, 5)
