"""Parts of Japanese temple buildings: roofs (hon-gawara, san-gawara), ridges, eaves, bracket sets, carved profiles, railings, fences.
Everything is written into a Bag in the local frame of the building (x right, y depth, z up); LBag turns it into the model frame."""
import numpy as np
from core import *
Z = np.array([0, 0, 1.0])

class LBag(Bag):
    """bag with a local frame: rot degrees (counter-clockwise) about (cx, cy, cz); tilt = (dz/dx, dz/dy) in the local frame (drift of the survey)"""
    def __init__(s, name, rot=0.0, c=(0, 0, 0), tilt=(0, 0)):
        super().__init__(name); t = np.radians(rot); s.tilt = np.array([tilt[0], tilt[1], 0.0]); s.R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]); s.c = np.asarray(c, float)
    def add(s, mat, V, F, UV, rnd=None, sp=(0, 0, 0)): super().add(mat, s.w(V), F, UV, rnd, sp)
    def w(s, V): V = np.asarray(V, float); V = V + (V @ s.tilt)[..., None] * Z; return V @ s.R.T + s.c

def rows(bag, mat, X, uv, rnd=None, flip=False):
    """X (k, nu, nv, 3): k separate grids with one random triple each"""
    k, nu, nv = X.shape[:3]; i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij"); a = (i * nv + j).ravel(); f = np.stack([a, a + nv, a + nv + 1, a + 1], 1); f = f[:, ::-1] if flip else f
    F = (f[None] + (np.arange(k) * nu * nv)[:, None, None]).reshape(-1, 4); r = RNG.random((k, 3)) if rnd is None else np.broadcast_to(rnd, (k, 3)); bag.add(mat, X.reshape(-1, 3), F, np.broadcast_to(uv, X.shape[:3] + (2,)).reshape(-1, 2)[F.reshape(-1)], np.repeat(r, len(f), 0))

# ------------------------------------------------------------------ profiles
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

# ------------------------------------------------------------------ roof surfaces
class HipRoof:
    """height field of a hipped roof.  hx, hy: half size at the eave edge; z0: height of the tile bed at the middle of the eaves;
    prof: heights over z0 for the distance from the eave (d, h); lift, lam, p: upturned corners; gx: |x| of the gable (0: hips up to the ridge)
    dmax: the slope ends there (skirt roof against a wall)"""
    def __init__(s, hx, hy, z0, prof, lift=.3, lam=3.0, p=2.2, gx=0.0, dmax=None, sx=None):
        s.hx, s.hy, s.z0, s.lift, s.lam, s.p, s.gx, s.dmax = hx, hy, z0, lift, lam, p, gx, dmax; q = np.asarray(prof, float); s.pd, s.ph = q[:, 0], q[:, 1]; s.sprof = None if sx is None else np.asarray(sx, float)
        k = np.polyfit(s.pd, s.ph, min(3, len(q) - 1)); s.poly = k; s.off = np.polyval(k, 0) - s.ph[0]
    def h(s, d): return np.polyval(s.poly, d) - s.off
    def ab(s, x, y): return s.hx - np.abs(x), s.hy - np.abs(y)
    def z(s, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); b, a = s.ab(x, y); main = (b >= s.hx - s.gx - 1e-6) if s.gx else np.zeros(np.broadcast(x, y).shape, bool); d = np.where(main, a, np.minimum(a, b)); m = np.maximum(a, b); return s.z0 + s.h(d) + s.lift * np.maximum(0, 1 - m / s.lam) ** s.p * np.clip(1 - np.maximum(d, 0) / (1.2 * s.lam), 0, 1)
    def n(s, x, y, e=.02): zx = (s.z(x + e, y) - s.z(x - e, y)) / (2 * e); zy = (s.z(x, y + e) - s.z(x, y - e)) / (2 * e); v = np.stack([-zx, -zy, np.ones_like(zx)], -1); return v / np.linalg.norm(v, axis=-1, keepdims=True)
    def slopes(s, which="SNWE"):
        """(name, corner, along, inwards, length, limit(u))"""
        hx, hy, g = s.hx, s.hy, s.hx - s.gx; top = min(hy, s.dmax or 1e9)
        def main(L):
            def f(u): e = np.minimum(u, L - u); return np.minimum(np.where(e < g, e, top) if s.gx else e, top)
            return f
        def side(L):
            def f(u): e = np.minimum(u, L - u); return np.minimum(e, min(g - .03 if s.gx else hx, s.dmax or 1e9))
            return f
        al = dict(S=("S", (-hx, -hy), (1, 0), (0, 1), 2 * hx, main(2 * hx)), N=("N", (hx, hy), (-1, 0), (0, -1), 2 * hx, main(2 * hx)), W=("W", (-hx, hy), (0, -1), (1, 0), 2 * hy, side(2 * hy)), E=("E", (hx, -hy), (0, 1), (-1, 0), 2 * hy, side(2 * hy))); return [al[k] for k in which]
    def eave(s, sl, d=0.0, n=61, dz=0.0, trim=0.0):
        """line parallel to the eave at the distance d (d < 0: outside)"""
        name, O, U, D, L, lim = sl; O, U, D = np.array(O, float), np.array(U, float), np.array(D, float); t = d + trim; u = np.linspace(t, L - t, n); q = O + U * u[:, None] + D * d; return np.column_stack([q, s.z(q[:, 0], q[:, 1]) + dz])
    def hip(s, sxy, d0=0.0, d1=None, n=30, dz=0.0):
        """hip line of the corner sxy = (+-1, +-1) from the distance d0 to d1"""
        d1 = d1 if d1 is not None else (s.hx - s.gx if s.gx else min(s.hx, s.hy)); d1 = min(d1, s.dmax or 1e9); d = np.linspace(d0, d1, n); x, y = sxy[0] * (s.hx - d), sxy[1] * (s.hy - d); return np.column_stack([x, y, s.z(x, y) + dz])

class GableRoof:
    """two slopes meeting at the ridge (along x); hx = half length, hy = half span at the eaves; mukuri = belly of a convex slope"""
    def __init__(s, hx, hy, z0, prof, lift=0.0, lam=3.0, p=2.0): s.hx, s.hy, s.z0, s.lift, s.lam, s.p, s.gx = hx, hy, z0, lift, lam, p, hx; q = np.asarray(prof, float); s.poly = np.polyfit(q[:, 0], q[:, 1], min(3, len(q) - 1)); s.off = np.polyval(s.poly, 0) - q[0, 1]
    def h(s, d): return np.polyval(s.poly, d) - s.off
    def z(s, x, y): x, y = np.asarray(x, float), np.asarray(y, float); d = s.hy - np.abs(y); return s.z0 + s.h(d) + s.lift * np.maximum(0, 1 - (s.hx - np.abs(x)) / s.lam) ** s.p
    n = HipRoof.n; eave = HipRoof.eave
    def slopes(s, which="SN"): L = 2 * s.hx; f = lambda u: np.full(np.shape(u), s.hy); al = dict(S=("S", (-s.hx, -s.hy), (1, 0), (0, 1), L, f), N=("N", (s.hx, s.hy), (-1, 0), (0, -1), L, f)); return [al[k] for k in which]

def slope_axes(sl): name, O, U, D, L, lim = sl; return np.array(O, float), np.array(U, float), np.array(D, float), L, lim
def surf(R, sl, u, d, dn=0.0):
    """points of the slope: u along the eave, d up the slope (arrays), dn along the normal"""
    O, U, D, L, lim = slope_axes(sl); u, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(d, float)); x, y = O[0] + U[0] * u + D[0] * d, O[1] + U[1] * u + D[1] * d; P = np.stack([x, y, R.z(x, y)], -1); return P + R.n(x, y) * np.asarray(dn)[..., None] if np.any(dn) else P

def crest(bag, mat, c, n, r, up=Z, t=.012):
    """plum blossom crest (five petals and the centre) on a disc: the mark of the end tiles"""
    n = unit(n); a = unit(np.cross(up, n)); b = np.cross(n, a); c = np.asarray(c, float); rnd = RNG.random(3)
    for k in range(5): t_ = np.pi / 2 + k * 2 * np.pi / 5; p = c + (a * np.cos(t_) + b * np.sin(t_)) * r * .50; tube(bag, mat, [p, p + n * t, p + n * t * 1.35], [r * .27, r * .25, r * .14], 9, rnd)
    tube(bag, mat, [c, c + n * t * 1.2], r * .17, 8, rnd)

def hongawara(bag, R, sl, w=.27, r=.072, c=.30, over=.06, rib="cu_green", pan="cu_pan", end="cu_dark", endr=None, depth=.028, crests=True, step=.007, half=False, lift0=.018, top=0.0, m=9, pan_c=None, ends=True, skip=None, umin=None, umax=None):
    """roof of round ribs over flat pans: every tile course shows as a small step.  over = projection over the eave edge
    skip(u, d) -> True where the slope is covered by another roof (rib or pan is cut at the first such course)"""
    O, U, D, L, lim = slope_axes(sl); n = int(round(L / w)); w = L / n; endr = endr or r * 1.16; pc = pan_c or c; D3 = np.r_[D, 0]; U3 = np.r_[U, 0]
    ur = (np.arange(n + 1)) * w if half else (np.arange(n) + .5) * w; ang = np.linspace(-15, 195, m); up_ = np.where(np.sin(np.radians(ang)) < 0, 0, np.sin(np.radians(ang)))
    for u in ur:                                                                                                              # ribs
        if (umin is not None and u < umin) or (umax is not None and u > umax): continue
        l = float(lim(np.array([u]))[0]) - top
        if l < .10: continue
        k = max(1, int(np.ceil((l + over) / c))); d0 = -over + np.arange(k) * c; d1 = np.minimum(d0 + c, l)
        if skip is not None:
            ok = ~np.array([bool(skip(u, (a + b) / 2)) for a, b in zip(d0, d1)]); d0, d1 = d0[ok], d1[ok]; k = len(d0)
            if not k: continue
        ds = np.stack([d0, d0 + .012, d0 + .8 * c * 0 + (d1 - d0) * .5 + 0 * d0, d1], 1); rs = np.array([r + step * .4, r + step, r + step * .5, r]); X = []
        for q in range(4): base = surf(R, sl, np.full((k, m), u) + (np.cos(np.radians(ang)) * rs[q])[None], np.repeat(ds[:, q:q + 1], m, 1), 0.0); nn = R.n(base[..., 0], base[..., 1]); X.append(base + nn * (lift0 + np.sin(np.radians(ang)) * rs[q])[None, :, None])
        X = np.stack(X, 1); uv = np.stack([np.repeat(ds[:, :, None], m, 2), np.broadcast_to(ang / 57.3 * r + u, (k, 4, m))], -1); rows(bag, rib, X, uv, flip=False)
        if ends and (skip is None or ok[0]):                                                                                    # round end tile
            p0 = surf(R, sl, np.array([u]), np.array([-over]))[0]; nn = R.n(p0[0], p0[1]); cc = p0 + nn * (lift0 + r * .30); dn = surf(R, sl, np.array([u]), np.array([-over - .05]))[0] - p0; ax = unit(dn); rd = RNG.random(3); tube(bag, end, [cc - ax * .03, cc + ax * .016, cc + ax * .020], [endr, endr, endr * .92], 18, rd, cap=False); a = np.arange(18) * 2 * np.pi / 18; e1 = U3; e2 = np.cross(ax, U3); ringp = lambda rr_, o: cc + ax * o + rr_ * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
            V = np.vstack([ringp(endr * .92, .020), ringp(endr * .80, .020), ringp(endr * .76, .009), [cc + ax * .009]]); q_ = 18; F = [[i, (i + 1) % q_, q_ + (i + 1) % q_, q_ + i] for i in range(q_)] + [[q_ + i, q_ + (i + 1) % q_, 2 * q_ + (i + 1) % q_, 2 * q_ + i] for i in range(q_)] + [[2 * q_ + i, 2 * q_ + (i + 1) % q_, 3 * q_] for i in range(q_)]
            bag.add(end, V, F, np.zeros((len(V), 2)), rd)
            if crests: crest(bag, end, cc + ax * .008, ax, endr * .78, np.cross(U3, ax) * -1 if np.cross(U3, ax)[2] < 0 else np.cross(U3, ax))
    ss = np.linspace(-.5, .5, 7); prof = -depth * (1 - (2 * ss) ** 2); up0 = np.arange(n) * w if not half else (np.arange(n) + .5) * w; cen = (np.arange(n + 1)) * w if not half else (np.arange(n) + .5) * w
    for u in cen:                                                                                                             # pans between the ribs
        if (umin is not None and u < umin) or (umax is not None and u > umax): continue
        uu = np.clip(u + ss * w, 0, L); lm = lim(uu) - top; l = float(lm.max())
        if l < .05: continue
        k = max(1, int(np.ceil((l + over * .75) / pc))); d0 = -over * .75 + np.arange(k) * pc; d1 = d0 + pc
        if skip is not None:
            ok = ~np.array([bool(skip(u, (a + b) / 2)) for a, b in zip(d0, d1)]); first = ok[0]; d0, d1 = d0[ok], d1[ok]; k = len(d0)
            if not k: continue
        else: first = True
        X = []
        for q, (dd, o) in enumerate(((d0, step - .022), (d0, step + .003), (d1, 0.0))): dq = np.minimum(np.repeat(dd[:, None], 7, 1), lm[None]); X.append(surf(R, sl, np.broadcast_to(uu, (k, 7)), dq, np.broadcast_to(prof + o, (k, 7))))
        X = np.stack(X, 1); uv = np.stack([np.stack([np.repeat(x[:, None], 7, 1) for x in (d0 - .02, d0, d1)], 1), np.broadcast_to(uu, (k, 3, 7))], -1); rows(bag, pan, X, uv)
        if first: a = surf(R, sl, uu, np.full(7, -over * .75), prof + step + .003); b = surf(R, sl, uu, np.full(7, -over * .75 + .004), prof * 1.3 - .052); grid_surface(bag, end, np.stack([b, a]), rnd=RNG.random(3))

def underside(bag, R, sl, mat, d0, d1, dz, n=60, flip=True):
    """closing surface below the roof between the distances d0 and d1"""
    O, U, D, L, lim = slope_axes(sl); u = np.linspace(0, 1, n); ds = np.linspace(d0, d1, 8); X = np.stack([np.stack([surf(R, sl, t + (L - 2 * t) * u, np.full(n, t))[:, k] for k in range(3)], -1) for t in ds]); X[..., 2] += dz; grid_surface(bag, mat, X, flip=flip)

SGP = np.array([[0, .012], [.05, .003], [.16, -.004], [.32, -.007], [.48, -.004], [.62, .003], [.72, .013], [.78, .030], [.84, .041], [.90, .043], [.96, .034], [1.0, .012]])
def sangawara(bag, R, sl, w=.275, c=.235, over=.05, mat="kawara", end="kawara_dk", step=.020, ball=True, top=0.0, hump=1.0, skip=None):
    """interlocking wave tiles, one piece each"""
    O, U, D, L, lim = slope_axes(sl); n = int(round(L / w)); w = L / n; s, h = SGP[:, 0], SGP[:, 1] * hump; m = len(s); dm = float(np.max(lim(np.linspace(0, L, 300)))) - top; k = int(np.ceil((dm + over) / c)); X, uv = [], []
    for j in range(k):
        d0 = -over + j * c; ok = np.array([float(np.max(lim(np.clip(np.array([i, i + .5, i + 1]) * w, 0, L)))) - top > d0 + .02 and not (skip is not None and skip((i + .5) * w, d0 + c / 2)) for i in range(n)]); I = np.nonzero(ok)[0]
        if not len(I): continue
        u = (I[:, None] + s[None]) * w + RNG.normal(0, .0018, (len(I), 1)); u = np.clip(u, 0, L); lm = lim(u) - top; jd = RNG.normal(0, .002, (len(I), 1)); g = []
        for dd, o in ((d0, step - .020), (d0, step), (d0 + c * 1.04, 0.0)): g.append(surf(R, sl, u, np.minimum(np.full(u.shape, dd) + jd, np.maximum(lm, -over)), h[None] + o + 0 * u))
        X.append(np.stack(g, 1)); uv.append(np.stack([np.stack([np.full(u.shape, d0 - .02), np.full(u.shape, d0), np.full(u.shape, d0 + c)], 1), np.repeat(u[:, None], 3, 1)], -1))
        if j == 0:
            for i in I:
                uu = (i + s) * w; a = surf(R, sl, uu, np.full(m, -over), h + step); b = surf(R, sl, uu, np.full(m, -over + .003), h - .045 + step); rd = RNG.random(3); grid_surface(bag, end, np.stack([b, a]), rnd=rd)
                if ball: p = surf(R, sl, np.array([(i + .87) * w]), np.array([-over]), np.array([.022 + step]))[0]; q = unit(p - surf(R, sl, np.array([(i + .87) * w]), np.array([-over + .06]), np.array([.022 + step]))[0]); tube(bag, end, [p - q * .04, p + q * .012, p + q * .018], [.044, .044, .034], 12, rd)
    X, uv = np.concatenate(X), np.concatenate(uv); rows(bag, mat, X, uv)

def flatroof(bag, R, sl, mat, c=.18, step=.004, over=.03, seg=.6, n=None, top=0.0, joint=.45):
    """sheet metal in horizontal courses with standing joints"""
    O, U, D, L, lim = slope_axes(sl); l = float(np.max(lim(np.linspace(0, L, 200)))) - top; k = int(np.ceil((l + over) / c)); nj = int(np.ceil(L / joint)); X, uv = [], []
    for j in range(k):
        d0 = -over + j * c; e = np.clip((np.arange(nj + 2) - (.5 if j % 2 else 0)) * joint, 0, L); u = np.stack([e[:-1], (e[:-1] + e[1:]) / 2, e[1:]], 1); u = u[u[:, 2] - u[:, 0] > .02]
        for g_ in ((R.hx - R.gx, L - R.hx + R.gx) if getattr(R, "gx", 0) and sl[0] in "SN" else ()):                         # sheets end at the line of the gable
            h_ = (u[:, 0] < g_ - .002) & (u[:, 2] > g_ + .002); a_, b_ = u[h_, 0], u[h_, 2]; u = np.vstack([u[~h_]] + [np.stack([p, (p + q) / 2, q], 1) for p, q in ((a_, a_ * 0 + g_ - 1e-4), (b_ * 0 + g_ + 1e-4, b_))]) if h_.any() else u
        lm = lim(u) - top; keep = lm.max(1) > d0 + .01; u, lm = u[keep], lm[keep]
        if len(u): X.append(np.stack([surf(R, sl, u, np.minimum(np.full(u.shape, dd), np.maximum(lm, -over)), np.full(u.shape, o)) for dd, o in ((d0, -.004), (d0, step), (d0 + c * 1.02, 0.0))], 1)); uv.append(np.stack([np.stack([np.full(u.shape, d0 - .01), np.full(u.shape, d0), np.full(u.shape, d0 + c)], 1), np.repeat(u[:, None], 3, 1)], -1))
    rows(bag, mat, np.concatenate(X), np.concatenate(uv))

# ------------------------------------------------------------------ ridges
def ridge_prof(w, h, courses=4, cap=.075, lip=.014, taper=.02):
    """stacked ridge: courses of flat tiles that step in and out, round cap"""
    r = []; z = 0.0; H = h - cap * .9
    for k in range(courses): t = w / 2 - taper * k / max(1, courses); a = H * k / courses; b = H * (k + 1) / courses; r += [(t, a + .004), (t, a + (b - a) * .42), (t - lip, a + (b - a) * .46), (t - lip, b)]
    top = arc(0, H, cap, 0, 180, 9); return r + [(max(cap, .01), H + .002)] + top[1:-1] + [(-max(cap, .01), H + .002)] + [(-x, y) for x, y in r[::-1]]
def onigawara(bag, mat, p, d, w=.40, h=.42, t=.09, gold=None, horns=3, hr=.05, hl=.22, crestr=.10):
    """ridge end: shouldered plate with a crest, round rolls (kyo-no-maki) on top; d = facing direction"""
    d = unit(d); s = np.cross(Z, d); s = unit(s); p = np.asarray(p, float); ol = np.array([(-.50, -.10), (.50, -.10), (.56, .06), (.46, .22), (.40, .42), (.33, .60), (.30, .86), (-.30, .86), (-.33, .60), (-.40, .42), (-.46, .22), (-.56, .06)]) * [w, h]; extrude(bag, mat, ol, p, s, Z, t); extrude(bag, mat, ol * [.80, .74] + [0, h * .05], p + d * t * .62, s, Z, t * .4)
    c = p + Z * h * .40 + d * (t * .82); disc(bag, mat, c, d, crestr * 1.15, .010, 18); crest(bag, gold or mat, c + d * .008, d, crestr, Z, .014)
    if horns:
        dirs = [0] if horns == 1 else np.linspace(-1, 1, horns)
        for k in dirs: a = k * .30; q = p + Z * h * .84 + s * k * w * .24; ax = unit(d * np.cos(.35) + Z * np.sin(.35)); tube(bag, mat, [q - ax * hl * .45, q + ax * hl * .52, q + ax * hl * .56], [hr, hr, hr * .8], 14)
def small_end(bag, mat, p, d, w=.22, h=.26, gold=None, horn=True, t=.07):
    d = unit([d[0], d[1], 0]); s = np.cross(Z, d); p = np.asarray(p, float); ol = np.array([(-.5, -.15), (.5, -.15), (.56, .10), (.40, .34), (.32, .70), (.18, .95), (-.18, .95), (-.32, .70), (-.40, .34), (-.56, .10)]) * [w, h]; extrude(bag, mat, ol, p, s, Z, t); c = p + Z * h * .40 + d * t * .5; tube(bag, mat, [c, c + d * .016], w * .30, 14); crest(bag, gold or mat, c + d * .014, d, w * .25, Z, .010)
    if horn: q = p + Z * h * .93; tube(bag, mat, [q - d * .10, q + d * .02 + Z * .015, q + d * .055 + Z * .035, q + d * .07 + Z * .07, q + d * .068 + Z * .10], [.034, .028, .024, .020, .018], 10)
def shishiguchi(bag, mat, p, d, w=.44, h=.66, t=.12, gold=None):
    """box-like ridge end: stepped shoulders, slanting face with chevrons and three short rolls on top"""
    d = unit(d); s = np.cross(Z, d); p = np.asarray(p, float); ol = np.array([(-.5, 0), (.5, 0), (.5, .10), (.42, .10), (.42, .58), (.34, .66), (.34, .90), (.0, 1.0), (-.34, .90), (-.34, .66), (-.42, .58), (-.42, .10), (-.5, .10)]) * [w, h]; extrude(bag, mat, ol, p, s, Z, t)
    for k in range(3):
        z = h * (.60 + .09 * k)
        for e in (-1, 1): bar(bag, mat, p + d * (t / 2 + .006) + s * e * w * .30 + Z * z, p + d * (t / 2 + .006) + Z * (z + .05), .016, .014, N=d)
    for k in (-1, 0, 1): q = p + s * k * w * .24 + Z * h * (.93 + (.05 if k == 0 else 0)); ax = unit(d + Z * .22); tube(bag, mat, [q - ax * .12, q + ax * .13, q + ax * .145], [.038, .038, .030], 12)
    c = p + d * (t / 2 + .004) + Z * h * .33; crest(bag, gold or mat, c, d, w * .26, Z, .016)
def hip_ridge(bag, mat, path, w=.17, h=.17, courses=2, cap=.062, end=True, endm=None, gold=None, tail=.0, ends=(.24, .26)):
    path = np.asarray(path, float); sweep(bag, mat, path, ridge_prof(w, h, courses, cap)); d = path[0] - path[1]
    if end: small_end(bag, endm or mat, path[0] + unit([d[0], d[1], 0]) * .02 + Z * .02, d, ends[0], ends[1], gold)

# ------------------------------------------------------------------ eaves
def eaves(bag, R, sl, wall, wood="gate_dark", tip=None, pitch=.165, rw=.062, rh=.075, two=.50, t0=.10, board="gate_dark", drop=.0, k1=.36, k2=.20, edge="gate_wood", edge_h=.10, soffit=None, wall_z=None, fly=True, capm=None, inset=.08, hipw=.13, hiph=.16, hipm=None, corner=(True, True), umin=None, umax=None, skip=None, edge2=None, off=0.0, sheath=None):
    """rafters in two tiers with the boards over them.  wall = distance from the eave edge to the purlin; k1, k2 = rise of the lower and the upper tier per metre inwards;
    the underside follows the lifted corners.  returns soffit(d, m)"""
    O, U, D, L, lim = slope_axes(sl); ed = R.z0 + drop
    def lift(m): return R.lift * np.maximum(0, 1 - np.asarray(m, float) / R.lam) ** R.p
    zt = lambda d, m: ed - t0 - edge_h + k2 * np.asarray(d) + lift(m) * np.clip(1 - np.asarray(d) / (1.2 * R.lam), 0, 1)                      # top of the flying rafters
    dm = two * wall; zb = lambda d, m: zt(dm, m) - rh * 1.25 + k1 * (np.asarray(d) - dm) + 0 * m                                               # top of the base rafters
    n = int(round(L / pitch)); us = (np.arange(n) + .5) * L / n; P = lambda u, d, z: np.r_[O + U * u + D * d, z]
    for u in us:
        if (umin is not None and u < umin) or (umax is not None and u > umax) or (skip is not None and skip(u)): continue
        e = min(u, L - u); m_ = lambda d: max(e, d)
        if fly:
            d1 = min(dm + .05, e)
            if d1 > inset + .10:
                p, q = P(u, inset, float(zt(inset, e)) - rh / 2), P(u, d1, float(zt(d1, max(e, d1))) - rh / 2); bar(bag, wood, p, q, rw, rh, N=Z, ch=.002)
                if capm: ax = unit(p - q); bar(bag, capm, p + ax * .001, p + ax * .006, rw * 1.02, rh * 1.02, N=Z, ch=.001)
        d0 = dm - .16 if fly else inset; d1 = min(wall + .06, e)
        if d1 > d0 + .06:
            p, q = P(u, d0, float(zb(d0, e)) - rh / 2), P(u, d1, float(zb(d1, max(e, d1))) - rh / 2); bar(bag, wood, p, q, rw, rh * 1.1, N=Z, ch=.002)
            if capm and tip: ax = unit(p - q); bar(bag, tip, p + ax * .001, p + ax * .005, rw * 1.02, rh * 1.12, N=Z, ch=.001)
    uu = np.linspace(0, 1, 81)
    def strip(da, db, za, zb_, mat, up=True):
        a = [];
        for d, zf in ((da, za), (db, zb_)): u = d + (L - 2 * d) * uu if umin is None else umin + (umax - umin) * uu; e = np.minimum(u, L - u); q = O + U * u[:, None] + D * d; a.append(np.column_stack([q, zf(d, np.maximum(e, d))]))
        grid_surface(bag, mat, np.stack(a), flip=not up)
    if fly: strip(off + .02, dm + .02, lambda d, m: zt(d, m) + .004, lambda d, m: zt(d, m) + .004, sheath or board, False); strip(dm - .10, wall + .10, lambda d, m: zb(d, m) + .004, lambda d, m: zb(d, m) + .004, board, False)
    else: strip(.02, wall + .10, lambda d, m: zb(d, m) + .004, lambda d, m: zb(d, m) + .004, board, False)
    zf = zt if fly else zb
    def rail(d, w, h, dz, mat, zz):
        u = d + (L - 2 * d) * uu if umin is None else umin + (umax - umin) * uu; e = np.minimum(u, L - u); q = O + U * u[:, None] + D * d; sweep(bag, mat, np.column_stack([q, zz(d, np.maximum(e, d)) + dz]), [(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    rail(off + .045, .075, edge_h * .62, .0, edge, zf); rail(off + .020, .10, edge_h * .40, edge_h * .62, edge2 or edge, zf)
    if fly: rail(dm - .11, .07, .06, .004, board, zb)
    return zt, zb
def hip_rafter(bag, R, sxy, wall, zt, zb, two=.5, w=.13, h=.17, mat="gate_dark", white="gofun", inset=-.02, cap=True, white2=None, sleeve=0.0):
    """diagonal rafter under the hip"""
    dm = two * wall; P = lambda d, z: np.array([sxy[0] * (R.hx - d), sxy[1] * (R.hy - d), z]); a, b = P(inset + .02, float(zt(max(inset + .02, 0), max(inset + .02, 0))) - h * .45), P(dm + .1, float(zt(dm + .1, dm + .1)) - h * .5); bar(bag, mat, a, b, w, h, N=Z); c, d = P(dm - .22, float(zb(dm - .22, dm - .22)) - h * .75), P(wall + .15, float(zb(wall + .15, wall + .15)) - h * .7); bar(bag, mat, c, d, w, h, N=Z)
    if cap:
        for p, q, wm in ((a, b, white), (c, d, white2 or white)): ax = unit(p - q); bar(bag, wm, p, p + ax * .008, w * 1.01, h * 1.01, N=Z, ch=.002)
    if sleeve: ax = unit(a - b); bar(bag, white, a - ax * sleeve, a + ax * .007, w * 1.05, h * 1.05, N=Z, ch=.002)

# ------------------------------------------------------------------ bracket sets
def masu(bag, mat, c, w=.17, h=.12, d=None, white=None, rnd=None):
    """bearing block: square above, curved in below; c = centre of the foot"""
    d = d or w; c = np.asarray(c, float); hw, hd = w / 2, d / 2; S = [(1.0, h), (1.0, h * .48), (.93, h * .30), (.80, h * .12), (.74, 0)]; V = []
    for k, z in S: V += [c + [x * hw * k, y * hd * k, z] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F0, F1 = [], []
    for i in range(4):
        for j in range(4): a, b = 4 * i + j, 4 * i + (j + 1) % 4; (F0 if i == 0 else F1).append([a, a + 4, b + 4, b])
    rnd = RNG.random(3) if rnd is None else rnd; uv = np.random.default_rng(1).random((20, 2)) * .1; bag.add(mat, V, F0 + [[0, 1, 2, 3][::1]] + [[19, 18, 17, 16]], uv, rnd); bag.add(white or mat, V, F1, uv, rnd)
def arm_poly(L, h, e=.55):
    """outline of a bracket arm: straight top, ends cut square above and curved in below"""
    H = L / 2; c = h * 1.05; b = [(-H, h), (-H, h * e)] + [(-H + c * (1 - np.cos(t)), h * e * (1 - np.sin(t))) for t in np.linspace(.35, np.pi / 2, 5)]; return b + [(-x, y) for x, y in b[::-1]]
def hijiki(bag, mat, c, d, L=.7, w=.10, h=.12, white="gofun_dirty", rnd=None):
    """bracket arm along d, centre of the foot at c; the cut ends are white"""
    p = arm_poly(L, h); n = len(p); half = n // 2; edge = {0: white, half - 2 + 0: mat, n - 2: white}; edge = {i: white for i in (0, n - 2)}; extrude(bag, mat, p, c, np.r_[d[0], d[1], 0], Z, w, edge, rnd)
NOSE = [(0, 0), (0, .20), (.10, .205), (.20, .19), (.27, .20), (.33, .175), (.355, .13), (.335, .085), (.29, .065), (.25, .075), (.225, .055), (.235, .02), (.20, -.012), (.15, -.015), (.115, .012), (.09, .0), (.06, -.012)]
def nose(bag, mat, p, d, L=.36, h=.20, w=.13, white="gofun"):
    """carved beam end (kibana): the rim of the profile is white"""
    q = np.array(NOSE) * [L / .355, h / .20]; n = len(q); extrude(bag, mat, q, p, np.r_[d[0], d[1], 0], Z, w, {i: white for i in range(3, n - 1)})
FIST = [(0, 0), (0, .12), (.10, .12), (.155, .135), (.185, .11), (.165, .075), (.135, .07), (.140, .035), (.110, .0), (.06, -.004)]
def fist(bag, mat, p, d, L=.18, h=.13, w=.09, white="gofun"):
    q = np.array(FIST) * [L / .185, h / .13]; n = len(q); extrude(bag, mat, q, p, np.r_[d[0], d[1], 0], Z, w, {i: white for i in range(3, n - 2)})
def bracket(bag, p, out, sc=1.0, steps=1, mat="gate_wood", white="gofun", dirty="gofun_dirty", corner=False, reach=.36, daito=.30, inner=True):
    """bracket set on a pillar head at p: large block, crossed arms, small blocks, one or two steps outwards; returns height of the top"""
    o = np.array([out[0], out[1], 0.0]); a = np.array([-out[1], out[0], 0.0]); p = np.asarray(p, float); H = .13 * sc; m = .165 * sc; z = p[2]; masu(bag, mat, p, daito * sc, .17 * sc, white=dirty); z += .17 * sc - .055 * sc; dirs = [(o, a)] + ([(a * k, o) for k in ()] if not corner else [])
    c = np.r_[p[:2], z]; hijiki(bag, mat, c, a, .86 * sc, .095 * sc, H, white)
    for k in (-1, 0, 1): masu(bag, mat, c + a * k * .33 * sc + Z * H, m, .105 * sc, white=dirty)
    r = reach * sc
    for q in range(1, steps + 1):
        e = c + Z * (q - 1) * (H + .105 * sc); L = r * q; bar(bag, mat, e - o * (.30 * sc if inner else 0) + Z * H / 2, e + o * (L - .05 * sc) + Z * H / 2, .095 * sc, H, N=Z); fist(bag, mat, e + o * (L - .06 * sc), o, .15 * sc, H, .095 * sc, white); tip = e + o * L; masu(bag, mat, tip + Z * H - o * .02, m, .105 * sc, white=dirty); u = tip + Z * (H + .105 * sc); hijiki(bag, mat, u, a, .80 * sc, .09 * sc, H, white)
        for k in (-1, 0, 1): masu(bag, mat, u + a * k * .31 * sc + Z * H, m * .95, .10 * sc, white=dirty)
        hijiki(bag, mat, c + Z * q * (H + .105 * sc), a, 1.16 * sc, .09 * sc, H, white)
        for k in (-1, 0, 1): masu(bag, mat, c + Z * (q * (H + .105 * sc) + H) + a * k * .48 * sc, m * .95, .10 * sc, white=dirty)
    top = c[2] + (steps + 1) * (H + .105 * sc); e = c + Z * (steps * (H + .105 * sc)); bar(bag, mat, e + Z * H / 2, e + o * (r * steps + .05 * sc) + Z * H / 2, .085 * sc, H * .9, N=Z); fist(bag, mat, e + o * (r * steps + .04 * sc), o, .17 * sc, H, .085 * sc, white); return top
KAERU = [(-.50, 0), (-.50, .05), (-.40, .075), (-.33, .16), (-.36, .25), (-.28, .34), (-.16, .33), (-.10, .40), (.10, .40)]
def kaerumata(bag, mat, c, d, w=.75, h=.30, t=.07, white=None, boss=True):
    """frog-leg strut"""
    q = np.array(KAERU + [(-x, y) for x, y in KAERU[::-1][1:]] ) * [w, h / .40]; d3 = np.r_[d[0], d[1], 0]; edge = {i: white for i in range(1, 7)} | {len(q) - 2 - i: white for i in range(1, 7)} if white else None; extrude(bag, mat, q, c, d3, Z, t, edge)
    if boss:
        n = np.cross(d3, Z)
        for s in (-1, 1): p = np.asarray(c, float) + Z * h * .42 + n * s * t / 2; tube(bag, mat, [p, p + n * s * .025, p + n * s * .035], [h * .24, h * .20, h * .08], 14)
def spiral(bag, mat, c, ex, ey, r=.12, turns=1.6, th=.012, tail=.25, sgn=1):
    """carved tendril (relief on beams and gable ornaments)"""
    t = np.linspace(0, 1, 26); a = sgn * turns * 2 * np.pi * t; R = r * (1 - .86 * t); ex, ey = unit(ex), unit(ey); q = [np.asarray(c, float) + ex * (rr_ * np.cos(b)) + ey * (rr_ * np.sin(b)) for rr_, b in zip(R, a)]; q = [q[0] + (-ey if sgn > 0 else ey) * tail * k + ex * .25 * tail * k * k for k in (1.0, .66, .33)] + q; tube(bag, mat, q, np.linspace(th * .5, th, len(q)), 6)
def koryo(bag, mat, p, q, h=.34, w=.20, sag=.035, white=None, relief=True):
    """rainbow beam: slightly arched, cut in below the ends, carved tendrils near the ends"""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; t = np.linspace(0, 1, 25); top = [(L * s, h * .5 + sag * np.sin(np.pi * s)) for s in t]; bot = [(L * s, -h * .5 + sag * np.sin(np.pi * s) + (.045 * np.clip(1 - np.abs(s - .5) * 2 / .80, 0, .12) / .12 if .1 < s < .9 else 0)) for s in t[::-1]]; extrude(bag, mat, bot[::-1] + top[::-1], p, d, Z, w)
    if relief:
        n = np.cross(d, Z)
        for s in (-1, 1):
            for e in (-1, 1): c = p + d * (L * (.5 + e * .37)) + n * s * w / 2; spiral(bag, mat, c, d * e, Z, h * .26, 1.4, .010, h * .5, s * e)
def gangyo(bag, mat, p, q, r=.085, squar=False, w=.17, h=.19):
    if squar: bar(bag, mat, p, q, w, h, N=Z)
    else: tube(bag, mat, [p, q], r, 14)

# ------------------------------------------------------------------ rails, fences, doors
def picket(bag, mat, p, h=1.0, w=.075, d=.055, head=.20, ex=(1, 0, 0)):
    """square stake with a carved head: neck, collar and pointed ball"""
    p = np.asarray(p, float); ex = unit(ex); ey = np.cross(Z, ex); prof = [(w / 2, 0), (w / 2, h - head), (w * .42, h - head + .012), (w * .30, h - head + .035), (w * .30, h - head * .62), (w * .46, h - head * .56), (w * .50, h - head * .38), (w * .40, h - head * .20), (w * .20, h - head * .08), (.003, h)]
    X = np.array([[p + ex * (r * np.cos(a) * (1.15 if i < 2 else 1)) * k + ey * (r * np.sin(a)) * k * (d / w * 1.1 if i < 2 else 1) + Z * z for a, k in zip(np.arange(9) * np.pi / 4 + np.pi / 8, [1] * 9)] for i, (r, z) in enumerate(prof)]); L = np.array([z for r, z in prof]); uv = np.stack([np.repeat(L[:, None], 9, 1), np.broadcast_to(np.arange(9) * w * .4, (len(prof), 9))], -1); grid_surface(bag, mat, X, uv, RNG.random(3), flip=True)
def picket_fence(bag, p, q, z0, h=1.0, rail_z=(.12, .72), n=None, pitch=.115, mat="gate_grey", rail="gate_grey", rw=.11, rh=.13, head=.20, w=.075):
    p, q = np.array([*p, z0], float), np.array([*q, z0], float); L = np.linalg.norm(q - p); d = (q - p) / L; n = n or int(round(L / pitch)); nn = np.cross(d, Z)
    for i in range(n): picket(bag, mat, p + d * L * (i + .5) / n, h * rr(.995, 1.005), w, .055, head, d)
    for z, t in zip(rail_z, (rh, rh * .85)): bar(bag, rail, p + Z * z, q + Z * z, rw, t, N=Z)
def kouran(bag, pts, z0, h=.62, post=.9, mat="hall_brown2", top="hall_brown2", tr=.032, w=.075, white=None, ext=.18, closed=False, posth=None, capm=None, over=(True, True), base=True):
    """railing with three rails; the round top rail runs over the corners"""
    pts = [np.array([*p, z0], float) for p in pts]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]; L = np.linalg.norm(b - a); d = (b - a) / L; e0, e1 = (ext if (i > 0 or over[0]) else 0), (ext if (i < len(pts) - 2 or over[1]) else 0)
        A, B = a - d * e0, b + d * e1; tube(bag, top, [A + Z * h, B + Z * h], tr, 12); bar(bag, mat, a - d * e0 * .6 + Z * h * .60, b + d * e1 * .6 + Z * h * .60, w * .62, .045, N=Z); base and bar(bag, mat, a - d * e0 * .8 + Z * .05, b + d * e1 * .8 + Z * .05, w, .085, N=Z)
        if white: [disc(bag, white, x + Z * h, s * d, tr * 1.03, .004, 12) for x, s in ((A, -1), (B, 1))]
        n = max(1, int(round(L / post)))
        for k in range(n + 1): c = a + d * L * k / n; bar(bag, mat, c + Z * .05, c + Z * (h * .60), w * .85, w * .85, N=d); masu(bag, mat, c + Z * h * .62, w * 1.25, h * .32, w * .9)
def giboshi_post(bag, mat, p, h=1.0, r=.085, cap="cu_dark", sq=False):
    """newel with an onion-shaped metal cap"""
    p = np.asarray(p, float); (bar(bag, mat, p, p + Z * h * .74, 2 * r, 2 * r, N=np.array([0, 1.0, 0])) if sq else tube(bag, mat, [p, p + Z * h * .74], r, 18)); z = h * .74; q = [(r * 1.06, z - .03), (r * 1.10, z), (r * 1.06, z + .02), (r * .74, z + .035), (r * .70, z + .055), (r * .98, z + .075), (r * 1.02, z + .085), (r * .78, z + .105), (r * .92, z + .13), (r * 1.05, z + .165), (r * .92, z + .205), (r * .55, z + .24), (r * .20, z + .265), (.002, z + .295)]; lathe(bag, cap, p, q, 18)
def lattice(bag, mat, x0, x1, z0, z1, y, nx, nz, t=.018, d=.02, frame_=.05, fm=None, vert_front=True):
    """lattice in the plane y = const: nx vertical and nz horizontal bars in a frame"""
    fm = fm or mat; f = frame_
    if f: box(bag, fm, x0, x1, y - d, y + d, z0, z0 + f); box(bag, fm, x0, x1, y - d, y + d, z1 - f, z1); box(bag, fm, x0, x0 + f, y - d, y + d, z0 + f, z1 - f); box(bag, fm, x1 - f, x1, y - d, y + d, z0 + f, z1 - f)
    for i in range(nx): x = x0 + f + (x1 - x0 - 2 * f) * (i + 1) / (nx + 1); box(bag, mat, x - t / 2, x + t / 2, y - d * (.7 if vert_front else .2), y + d * .2, z0 + f, z1 - f, .002)
    for i in range(nz): z = z0 + f + (z1 - z0 - 2 * f) * (i + 1) / (nz + 1); box(bag, mat, x0 + f, x1 - f, y - d * .15, y + d * .65, z - t / 2, z + t / 2, .002)
def slab(bag, mat, poly, z0, z1, side=None, uv0=(0, 0)):
    """flat polygon with sides (ground plates, platforms); poly counter-clockwise"""
    p = np.asarray(poly, float); a = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); p = p if a > 0 else p[::-1]; n = len(p); T = np.column_stack([p, np.full(n, z1)]); B = np.column_stack([p, np.full(n, z0)]); bag.add(mat, T, [list(range(n))], p); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]; V, F, U = [], [], []
    for i in range(n): j = (i + 1) % n; V += [B[i], B[j], T[j], T[i]]; F.append([4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]); U += [(L[i], z0), (L[i + 1], z0), (L[i + 1], z1), (L[i], z1)]
    bag.add(side or mat, V, F, U)

def verge(bag, xv, s, ys, zf, tile="cu_green", white="hall_white", board="hall_brown2", h=.24, r=.08, wh=.09, t0=.06, horn=True, tip="hall_soffit", soffit=None, inw=.5):
    """side edge of a lean-to roof at x = xv facing s: tile roll with an upturned horn at the eave, white strip, barge board; ys from the eave inwards, zf(y) = tile bed"""
    ys = np.asarray(ys, float); z = np.array([float(zf(y)) for y in ys]); P = np.column_stack([np.full(len(ys), xv), ys, z]); tube(bag, tile, P + [s * .0, 0, .035], r, 14); d = unit(P[0] - P[1])
    if horn: q = P[0] + Z * .04; tube(bag, tile, [q - d * .25, q + d * .06, q + d * .20 + Z * .03, q + d * .30 + Z * .08], [r * 1.05, r * 1.05, r * .92, r * .80], 14); tube(bag, "cu_dark", [q + d * .30 + Z * .08, q + d * .305 + Z * .082], r * .80, 14)
    n = len(ys); strip = lambda a, b, m, o, th: extrude(bag, m, [(y, k - a) for y, k in zip(ys, z)] + [(y, k - b) for y, k in zip(ys[::-1], z[::-1])], (xv - s * (o + th / 2), 0, 0), (0, 1, 0), Z, th)
    strip(-.0, t0, "cu_dark", .0, .10); strip(t0, t0 + wh, white, .01, .09); strip(t0 + wh, t0 + wh + h, board, .05, .07); p = np.array([xv - s * .085, ys[0] - .004 * np.sign(ys[1] - ys[0]), z[0] - t0 - wh]); bar(bag, tip, p + Z * .02, p - Z * (h + .05), .085, .05, N=(0, 1, 0))
def pendant(bag, mat, c, s, w=.50, h=.50, edge="hall_white", ex=(0, 1, 0)):
    """carved board hanging from a barge board, white edges"""
    o = np.array([(-.50, 0), (.50, 0), (.48, -.16), (.36, -.24), (.40, -.36), (.27, -.44), (.29, -.60), (.16, -.68), (.13, -.86), (0, -1.0), (-.13, -.86), (-.16, -.68), (-.29, -.60), (-.27, -.44), (-.40, -.36), (-.36, -.24), (-.48, -.16)]) * [w, h]; n = len(o); extrude(bag, mat, o, c, ex, Z, .06, {i: edge for i in range(1, n)}); nn = np.cross(unit(ex), Z)
    for k in (-1, 1): [spiral(bag, edge, np.asarray(c, float) + nn * k * .031 + np.asarray(ex) * a * w * .22 - Z * h * .28, np.asarray(ex) * a, Z, w * .13, 1.3, .010, .08, k * a) for a in (-1, 1)]
