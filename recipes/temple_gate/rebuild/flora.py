"""Plant parts of this site, clipped shapes clothed with twigs, bare trees."""
import numpy as np, bpy
import plants as PL
from plants import *
def spray(n=16, l=.09, w=.011, L=.10, cone=1.15, curl=.12, fold=.18, k=0, prof=((.25, .85), (.68, .80)), droop=0.0, tip=True):
    """shoot along +x with leaves all round (podocarpus, pine-like shrubs)"""
    m = M(); stem(m, [(0, 0, 0), (L * .5, 0, .004), (L, 0, 0)], .0035, .002, 1, 4)
    for i in range(n):
        t = (i + rr(0, .8)) / n; a = 2.4 * i + rr(-.4, .4); e = cone * (1.05 - .75 * t) * rr(.8, 1.15); d = np.array([np.cos(e), np.sin(e) * np.cos(a), np.sin(e) * np.sin(a) - droop]); leaf(m, (L * t, 0, 0), d, l * rr(.72, 1.12), w * rr(.85, 1.1), [np.sin(e) * -1, np.cos(a), np.sin(a)], fold, curl, k, prof=prof)
    return m
def fan(L=.32, n=6, k=11, l=.024, w=.0062, droop=.15, a0=.85, rise=.25, body=.5):
    """flat branched spray with two rows of small leaves (torreya, cypress): cheap diamonds"""
    m = M(); P = lambda s: np.array([L * s, .05 * L * np.sin(3 * s), L * (rise * s - droop * s * s) * .5]); stem(m, [P(s) for s in np.linspace(0, 1, 5)], .0032, .0010, 1, 3)
    def row(o, d, ln, q, dr):
        d = unit(d); side = unit(np.cross(Z, d)); up = np.cross(d, side)
        for i in range(q):
            t = (i + .5) / q; c = o + d * ln * t - Z * dr * ln * t * t
            for sg in (-1, 1): f = unit(d * body + side * sg + up * rr(-.25, .35)); e = c + f * l * rr(.8, 1.15) * (1.1 - .45 * t); h = (c + e) / 2; v = unit(np.cross(f, up)) * w / 2; m.add([c, h - v, e, h + v], [(0, 1, 2, 3)], 0)
    row(P(.12), P(1) - P(.12), L * .9, k + 4, droop * .5)
    for i in range(n): s = .10 + .78 * i / n; sg = 1 if i % 2 else -1; a = sg * a0 * rr(.75, 1.2); ln = L * rr(.42, .62) * (1.15 - .55 * s); d = np.array([np.cos(a), np.sin(a), rr(-.15, .25)]); o = P(s); stem(m, [o, o + unit(d) * ln * .6], .0016, .0008, 1, 3); row(o, d, ln, k, droop)
    return m
def bush(n=22, l=.026, w=.013, L=.06, k=0): return spray(n, l, w, L, 1.35, .15, .25, k, ((.28, .85), (.66, .92)))
def needles(n=60, l=.075, L=.05):
    m = M(); stem(m, [(0, 0, 0), (L, 0, 0)], .004, .003, 1, 4)
    for i in range(n): t = rr(0, 1); a = rr(0, 6.28); e = rr(.25, 1.15); d = np.array([np.cos(e), np.sin(e) * np.cos(a), np.sin(e) * np.sin(a)]); s = unit(np.cross(d, [0, .3, 1])) * .0011; o = np.array([L * t, 0, 0]); q = l * rr(.8, 1.1); m.add([o - s, o + s, o + d * q + s * .5, o + d * q - s * .5], [(0, 1, 2, 3)], 0)
    return m
def hinoki_spray(L=.34, n=13, droop=.55):
    """feathery hanging spray"""
    m = M(); P = lambda s: np.array([L * s, .03 * np.sin(4 * s), -droop * L * s * s]); stem(m, [P(s) for s in np.linspace(0, 1, 5)], .003, .001, 1, 3)
    for i in range(n):
        s = .08 + .92 * i / n; a = (1 if i % 2 else -1) * rr(.45, .95); l = L * rr(.28, .5) * (1.15 - .6 * s); d = np.array([np.cos(a), np.sin(a), rr(-.4, .05)]); o = P(s); c = lambda t: o + d * l * t - Z * droop * 1.3 * l * t * t
        for q in range(8):
            t0 = q / 8
            for sg in (-1, 1): b, u, v = basis(d, Z, rr(-.7, .7)); p, e, f = c(t0), c(min(1.1, t0 + .22)) + sg * u * rr(.012, .024) - Z * rr(0, .012), c(min(1, t0 + .14)); m.add([p, e, f], [(0, 1, 2)], 0)
    return m
def bare_twig(L=.42, n=5, r=.0022, sub=2, droop=0.0, spread=.75, k=0, bud=False):
    """leafless twig with side shoots"""
    m = M()
    def br(o, d, l, r, lev):
        q = [o]; e = unit(d)
        for i in range(4): e = unit(e + RNG.normal(0, .14, 3) + Z * (.05 - droop)); q.append(q[-1] + e * l / 4)
        stem(m, q, r, r * .45, k, 3)
        if lev:
            for i in range(n if lev == sub else 3): t = rr(.2, 1); j = min(3, int(t * 4)); p = q[j] + (q[j + 1] - q[j]) * (t * 4 - j); a = unit(q[j + 1] - q[j]); s = unit(np.cross(a, RNG.normal(0, 1, 3))); br(p, a * np.cos(spread) + s * np.sin(spread) * rr(.7, 1.2), l * rr(.35, .65), r * .62, lev - 1)
    br(np.zeros(3), np.array([1.0, 0, 0]), L, r, sub); return m
def flower_twig(L=.35, n=16, r=.011, droop=0.0, thick=.0024):
    """plum twig with small five-petalled flowers (material 2)"""
    m = bare_twig(L, 5, thick, 1, droop); V = np.vstack(m.V)
    for i in range(n):
        o = V[RNG.integers(len(V))]; d = unit(RNG.normal(0, 1, 3)); b, u, v = basis(d); s = r * rr(.6, 1.15)
        for q in range(5): a = q * 1.2566; c = np.cos(a) * u + np.sin(a) * v; t = -np.sin(a) * u + np.cos(a) * v; m.add([o + d * .003, o + d * .006 + c * s * .6 + t * s * .42, o + d * .008 + c * s * 1.1, o + d * .006 + c * s * .6 - t * s * .42], [(0, 1, 2, 3)], 2)
    return m
def strap(n=26, h=.42, w=.022, lean=1.0): return tuft(n, h, w, lean, .05, 5, 2, 1.2, .35)
def yucca(n=95, l=.56, w=.034):
    m = M()
    for i in range(n): a = 2.4 * i; e = 1.45 - 1.75 * (i / n) ** .8; d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); leaf(m, d * .04, d, l * rr(.8, 1.1), w, Z, .22, .10, 0, prof=((.25, .95), (.7, .7)))
    return m
def ball_mesh(name, V, F, mat, col): import scene; me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V).tolist(), [], [tuple(int(i) for i in f) for f in F]); me.materials.append(bpy.data.materials[mat]); me.polygons.foreach_set("use_smooth", [True] * len(F)); o = bpy.data.objects.new(name, me); scene.coll(col).objects.link(o); return o
def library():
    if "bare_fine" in LIB: return
    A = lib; TB = "twigbark"
    A("maki", [lambda: spray(20, .085, .0095, .09) for _ in range(6)], ["leaf_maki", TB]); A("maki_s", [lambda: spray(24, .060, .0078, .075) for _ in range(5)], ["leaf_maki", TB])
    for nm, mt in (("azalea", "leaf_azalea"), ("azalea_red", "leaf_azalea_red"), ("azalea_grn", "leaf_azalea_grn"), ("boxw", "leaf_ever"), ("bush_dark", "leaf_dark"), ("bush_yel", "leaf_yel")): A(nm, [lambda: bush(24, .024, .012, .055) for _ in range(5)], [mt, TB])
    A("hedge", [lambda: bush(20, .040, .019, .08) for _ in range(6)], ["leaf_hedge", TB]); A("camellia", [lambda: twig(.20, 10, .075, .036, .2, 1.0, 0, .2, .2) for _ in range(5)], ["leaf_camellia", TB]); A("ever", [lambda: twig(.28, 14, .070, .030, .25, .95, 0, .2, .2, side=2) for _ in range(5)], ["leaf_ever", TB]); A("dark", [lambda: twig(.28, 16, .070, .028, .3, .95, 0, .2, .2, side=3) for _ in range(5)], ["leaf_dark", TB]); A("ivy", [lambda: ivy_leaf(.055) for _ in range(4)], ["leaf_ivy"])
    A("pine", [lambda: needles() for _ in range(5)], ["leaf_pine", TB]); A("kaya", [lambda: fan(.32, 6, 10, .026, .0080, .20) for _ in range(6)], ["leaf_kaya", TB]); A("hinoki", [lambda: fan(.26, 7, 9, .017, .0085, .70, .75, .05, 1.3) for _ in range(6)], ["leaf_hinoki", TB]); A("hinoki_dk", [lambda: fan(.26, 7, 9, .017, .0085, .45, .8, .10, 1.3) for _ in range(6)], ["leaf_hinoki_dk", TB])
    A("bare", [lambda: bare_twig(.50, 6, .0026, 2) for _ in range(7)], ["twig_grey"]); A("bare_red", [lambda: bare_twig(.42, 7, .0020, 2) for _ in range(7)], ["twig_red"]); A("bare_fine", [lambda: bare_twig(.55, 6, .0021, 2, spread=.55) for _ in range(7)], ["twigbark"]); A("bare_dark", [lambda: bare_twig(.38, 7, .0026, 2, spread=.95) for _ in range(7)], ["bark_plum"]); A("plum", [lambda: flower_twig(.36, 13, .0095) for _ in range(7)], ["bark_plum", "bark_plum", "petal_plum"]); A("weep", [lambda: flower_twig(.55, 26, .0095, .75, .0018) for _ in range(7)], ["bark_plum", "bark_plum", "petal_plum"]); A("cherrybud", [lambda: flower_twig(.45, 10, .008) for _ in range(6)], ["twigbark", "twigbark", "petal_pink"])
    A("strap", [lambda: strap() for _ in range(5)], ["leaf_iris", "leaf_grass"]); A("strap_dry", [lambda: strap(20, .30, .012, 1.4) for _ in range(5)], ["leaf_iris", "blade_dry"]); A("grass", [lambda: tuft(14, .10, .004, .8, .03, 3, 2) for _ in range(6)], ["leaf_grass", "blade_dry"]); A("yucca", [yucca, yucca], ["leaf_yucca"]); A("turf", [lambda: tuft(26, .052, .0030, 1.3, .05, 2, 2, 1.0, .5) for _ in range(8)], ["blade_dry", "blade_dry"]); A("turf_g", [lambda: tuft(20, .055, .0032, 1.1, .05, 2, 2, 1.0, .5) for _ in range(6)], ["leaf_grass", "blade_dry"]); A("leaf_l", [lambda: dead_leaf(.060, .034) for _ in range(6)], ["litter"])
def pads(P, n, ground=None, amp=.05, inner=.0):
    """points and normals on the union of ellipsoids P = [(cx, cy, cz, rx, ry, rz), ...], n per square metre"""
    P = np.asarray(P, float); X, N = [], []
    for k, (cx, cy, cz, a, b, c) in enumerate(P):
        A = 4 * np.pi * ((((a * b) ** 1.6 + (a * c) ** 1.6 + (b * c) ** 1.6) / 3) ** (1 / 1.6)); m = int(A * n * 1.5); d = RNG.normal(0, 1, (m, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); g = d / [a, b, c]; w = np.linalg.norm(g, axis=1); d = d[RNG.random(m) < w / w.max()]; p = d * [a, b, c]; q = d / [a, b, c]; q /= np.linalg.norm(q, axis=1, keepdims=True); s = p + [cx, cy, cz]; keep = np.ones(len(p), bool)
        for j, (x, y, z, e, f, h) in enumerate(P):
            if j != k: keep &= (((s - [x, y, z]) / [e, f, h]) ** 2).sum(1) > .93
        X.append(s[keep]); N.append(q[keep])
    X, N = np.vstack(X), np.vstack(N); X = X + N * (RNG.normal(0, amp * .5, (len(X), 1)) + amp * np.sin(X[:, :1] * 9 + 1.7 * X[:, 1:2] * 5) * .5); m = X[:, 2] > ground if ground is not None else np.ones(len(X), bool); return X[m], N[m]
def rbox(x0, x1, y0, y1, z0, z1, n, r=.10, amp=.035):
    """points and normals on a clipped hedge (no bottom)"""
    X, N = [], []; f = [((x0, y0, z1), (x1 - x0, 0, 0), (0, y1 - y0, 0), (0, 0, 1)), ((x0, y0, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), (0, -1, 0)), ((x0, y1, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), (0, 1, 0)), ((x0, y0, z0), (0, y1 - y0, 0), (0, 0, z1 - z0), (-1, 0, 0)), ((x1, y0, z0), (0, y1 - y0, 0), (0, 0, z1 - z0), (1, 0, 0))]
    for o, u, v, q in f: m = int(np.linalg.norm(u) * np.linalg.norm(v) * n); s = RNG.random((m, 2)); X.append(np.array(o) + s[:, :1] * np.array(u) + s[:, 1:] * np.array(v)); N.append(np.tile(np.array(q, float), (m, 1)))
    X, N = np.vstack(X), np.vstack(N); lo, hi = np.array([x0 + r, y0 + r, -99]), np.array([x1 - r, y1 - r, z1 - r]); c = np.clip(X, lo, hi); d = X - c; l = np.linalg.norm(d, axis=1, keepdims=True); N = np.where(l > 1e-6, d / np.maximum(l, 1e-6), N); X = c + N * np.minimum(l, r); return X + N * (RNG.normal(0, amp * .6, (len(X), 1)) + amp * .5 * np.sin(X[:, :1] * 5 + X[:, 1:2] * 7 + X[:, 2:] * 6)), N
def clothe(name, col, part, X, N, scl=(.8, 1.2), out=.8, up=.25, sink=.03):
    """twigs on a surface: pointing outwards and a little upwards"""
    n = len(X); D = N * out + RNG.normal(0, .42, (n, 3)) + [0, 0, up]; q = N[:, 2] * .35 + .45 + RNG.normal(0, .18, n); P = X - N * sink; me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set("co", P.astype(np.float32).ravel()); o = bpy.data.objects.new(name, me); import scene; scene.coll(col).objects.link(o); return attach(o, part, P, eul(D, Z + RNG.normal(0, .3, (n, 3))), RNG.uniform(*scl, n), RNG.integers(0, LIB[part][1], n), 0, np.clip(q, 0, 1))
def core_pads(name, col, P, mat="plant_core", k=.86, seg=14):
    """dark inside of clipped shrubs"""
    V, F, n = [], [], 0; t = np.linspace(0, np.pi, seg // 2 + 1); a = np.arange(seg) * 2 * np.pi / seg
    for cx, cy, cz, rx, ry, rz in P:
        for u in t: V += [(cx + rx * k * np.sin(u) * np.cos(b), cy + ry * k * np.sin(u) * np.sin(b), cz + rz * k * np.cos(u)) for b in a]
        for i in range(len(t) - 1): F += [(n + i * seg + j, n + (i + 1) * seg + j, n + (i + 1) * seg + (j + 1) % seg, n + i * seg + (j + 1) % seg) for j in range(seg)]
        n = len(V)
    return ball_mesh(name, V, F, mat, col)
def shrub(name, col, part, P, n=420, scl=(.8, 1.2), ground=None, amp=.04, core=.88, cmat="plant_core", **k): X, N = pads(P, n, ground, amp); core_pads(name + "_in", col, P, cmat, core); return clothe(name, col, part, X, N, scl, **k)
def hedge(name, col, part, b, n=420, scl=(.8, 1.2), r=.12, amp=.04, xf=None):
    X, N = rbox(*b, n, r, amp); x0, x1, y0, y1, z0, z1 = b; s = .07; V = np.array([(x, y, z) for z in (z0, z1 - s) for x, y in ((x0 + s, y0 + s), (x1 - s, y0 + s), (x1 - s, y1 - s), (x0 + s, y1 - s))], float)
    if xf is not None: X = X @ xf[0].T + xf[1]; N = N @ xf[0].T; V = V @ xf[0].T + xf[1]
    ball_mesh(name + "_in", V, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], "plant_core", col); return clothe(name, col, part, X, N, scl)
