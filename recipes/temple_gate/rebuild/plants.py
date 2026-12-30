"""Plant parts (leaves, twigs, tufts, fronds) as small meshes, trees grown towards points in the crown, scattering by geometry nodes."""
import bpy, numpy as np
from mathutils import Matrix
import core
from core import *
Z = np.array([0, 0, 1.0])
class M:
    """small mesh collector with material slots"""
    def __init__(s): s.V, s.F, s.K, s.n = [], [], [], 0
    def add(s, V, F, k=0): V = np.asarray(V, float).reshape(-1, 3); s.V.append(V); s.F += [tuple(int(i) + s.n for i in f) for f in F]; s.K += [k] * len(F); s.n += len(V)
    def mesh(s, name, mats, smooth=False):
        me = bpy.data.meshes.new(name); me.from_pydata(np.vstack(s.V).tolist(), [], s.F); me.polygons.foreach_set("material_index", s.K)
        for m in mats: me.materials.append(bpy.data.materials[m])
        if smooth: me.polygons.foreach_set("use_smooth", [True] * len(s.F))
        me.update(); return me
def basis(d, up=Z, roll=0.0):
    d = unit(d); s = np.cross(up, d); s = unit(s) if np.linalg.norm(s) > 1e-4 else np.array([0, 1.0, 0]); n = np.cross(d, s); c, q = np.cos(roll), np.sin(roll); return d, s * c + n * q, n * c - s * q
def leaf(m, p, d, L, w, n=Z, fold=.25, curl=.15, k=0, roll=0.0, prof=((.22, .72), (.62, .85))):
    d, s, n = basis(d, n, roll); p = np.asarray(p, float); (t1, w1), (t2, w2) = prof; c = lambda t: p + d * L * t - n * curl * L * t * t; e = lambda t, a, o: c(t) + s * o * w * a / 2 + n * fold * w * a / 2; V = [c(0), e(t1, w1, -1), c(t1), e(t1, w1, 1), e(t2, w2, -1), c(t2), e(t2, w2, 1), c(1)]; m.add(V, [(0, 2, 1), (0, 3, 2), (1, 2, 5, 4), (2, 3, 6, 5), (4, 5, 7), (5, 6, 7)], k)
def stem(m, pts, r0, r1, k=1, q=4):
    pts = np.asarray(pts, float); n = len(pts); T = np.gradient(pts, axis=0); V = []
    for i in range(n): d, s, u = basis(T[i]); r = r0 + (r1 - r0) * i / max(1, n - 1); V += [pts[i] + r * (np.cos(a) * s + np.sin(a) * u) for a in np.arange(q) * 2 * np.pi / q]
    m.add(V, [(i * q + j, i * q + (j + 1) % q, (i + 1) * q + (j + 1) % q, (i + 1) * q + j) for i in range(n - 1) for j in range(q)], k)
def twig(L=.30, n=14, l=.08, w=.035, droop=.3, spread=.9, two=0, curl=.15, fold=.25, prof=((.22, .72), (.62, .85)), side=0, flat=0.0):
    m = M(); t = np.linspace(0, 1, 6); P = lambda s: np.array([L * s, .04 * L * np.sin(3 * s), -droop * L * s * s]); stem(m, [P(s) for s in t], .0035, .0012); br = [(P, 1.0, 0.0)]
    for k in range(side): s0 = .25 + .6 * k / max(1, side); a = (1 if k % 2 else -1) * rr(.6, 1.0); o = P(s0); dd = np.array([np.cos(a), np.sin(a), rr(-.1, .25)]); LL = L * rr(.35, .6); br.append(((lambda s, o=o, dd=dd, LL=LL: o + dd * LL * s - Z * droop * LL * s * s), .8, a)); stem(m, [br[-1][0](s) for s in (0, .5, 1)], .002, .0008, 1, 3)
    for Q, sc, a0 in br:
        for i in range(n if a0 == 0 else max(4, n // 2)):
            s = .12 + .88 * (i + rr(0, .5)) / n if a0 == 0 else .2 + .8 * (i + rr(0, .5)) / max(4, n // 2); a = a0 + (1 if i % 2 else -1) * spread * rr(.7, 1.2) * (1.1 - .7 * s); d = np.array([np.cos(a), np.sin(a), rr(-.35, .35) * (1 - flat)]); leaf(m, Q(min(s, 1)), d, l * rr(.7, 1.15) * sc, w * rr(.8, 1.1) * sc, Z + RNG.normal(0, .35 * (1 - flat), 3), fold, curl)
    return m
def maple_twig(L=.35, n=16, l=.055):
    m = M(); P = lambda s: np.array([L * s, .03 * np.sin(4 * s), -.12 * L * s * s]); stem(m, [P(s) for s in np.linspace(0, 1, 5)], .003, .001)
    for i in range(n):
        s = .15 + .85 * i / n; a = (1 if i % 2 else -1) * rr(.5, 1.3) * (1.2 - .8 * s); c = P(s) + np.array([np.cos(a), np.sin(a), 0]) * rr(.03, .14); nn = unit(Z + RNG.normal(0, .22, 3)); d0, s0, _ = basis([np.cos(a), np.sin(a), 0], nn); V = [c]
        for j in range(11): t = (j / 10 - .5) * 4.6; R = l * (1.0 if j % 2 == 0 else .42) * (1.15 - .32 * abs(t)); V.append(c + R * (np.cos(t) * d0 + np.sin(t) * s0) - nn * R * .15)
        m.add(V, [(0, j, j + 1) for j in range(1, 11)], 0)
    return m
def sugi_twig(L=.42, n=11, droop=.5):
    """cedar spray: side shoots clothed with short needles, drawn as thin crossed blades"""
    m = M(); P = lambda s: np.array([L * s, 0, -droop * L * s * s]); stem(m, [P(s) for s in np.linspace(0, 1, 5)], .004, .0015, 1, 3)
    for i in range(n):
        s = .1 + .9 * i / n; a = (1 if i % 2 else -1) * rr(.5, .9); l = L * rr(.30, .55) * (1.15 - .6 * s); d = np.array([np.cos(a), np.sin(a), rr(-.35, .1)]); o = P(s); c = lambda t: o + d * l * t - Z * droop * l * t * t * 1.2
        for q in range(7):
            t0 = q / 7; b, u, v = basis(d, Z, rr(0, 6.28))
            for sg in (-1, 1): p = c(t0); e = c(min(1.12, t0 + .24)) + sg * u * rr(.018, .030); f = c(min(1, t0 + .17)); m.add([p, e, f], [(0, 1, 2)], 0)
    return m
def hiba_fan(L=.26, k=3):
    """flat fern-like spray of a cypress, tips drooping"""
    m = M()
    def br(o, a, l, lev, z):
        d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0]); w = (.0065, .0055, .0045)[lev]; n = 5; c = lambda t: o + d * l * t + Z * (z - .35 * l * t * t); m.add([c(0) - s * w, c(0) + s * w, c(.55) + s * w * .9, c(1.0), c(.55) - s * w * .9], [(0, 4, 3, 2, 1)], 0)
        if lev < 2:
            for i in range(1, n + 1):
                for sg in (-1, 1): t = i / (n + .6); br(c(t) - Z * 0, a + sg * .75, l * (.50 if lev == 0 else .42) * (1.1 - .55 * t), lev + 1, 0)
    br(np.zeros(3), 0, L, 0, 0); return m
def blossom_twig(L=.35, n=9):
    """double cherry: hanging bunches of pink pompoms, bronze young leaves"""
    m = M(); P = lambda s: np.array([L * s, .02 * np.sin(5 * s), -.1 * L * s]); stem(m, [P(s) for s in np.linspace(0, 1, 4)], .004, .0015)
    for i in range(n):
        o = P(.15 + .85 * i / n)
        for j in range(4):
            c = o + RNG.normal(0, .035, 3) - Z * rr(.02, .07)
            for q in range(7): d = unit(RNG.normal(0, 1, 3)); b, u, v = basis(d); r = rr(.012, .020); m.add([c + d * .008 + u * r, c + d * .012 + v * r, c + d * .008 - u * r, c + d * .012 - v * r], [(0, 1, 2, 3)], 2)
        if i % 2: a = rr(0, 6.28); leaf(m, o, [np.cos(a), np.sin(a), .2], .07, .028, k=0)
    return m
def tuft(n=12, h=.14, w=.0045, lean=.6, base=.015, seg=3, k=2, curl=1.0, vary=.4):
    m = M()
    for i in range(n):
        a = rr(0, 6.28); H = h * rr(1 - vary, 1 + vary * .6); l = lean * rr(.3, 1.2); o = np.array([rr(-base, base), rr(-base, base), 0]); d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0]); V = []
        for j in range(seg + 1): t = j / seg; th = l * (t if curl else 1) * (1 + curl * t * .6); V.append(o + d * H * np.sin(th) * t + Z * H * t * np.cos(th * .85)); 
        V = np.array(V); W = [w * (1 - (j / seg) ** 2 * .9) / 2 for j in range(seg + 1)]; X = np.vstack([V - s * np.array(W)[:, None], V + s * np.array(W)[:, None]]); q = seg + 1; m.add(X, [(j, j + 1, q + j + 1, q + j) for j in range(seg)], int(RNG.random() * k) if k > 1 else 0)
    return m
def clump(n=200, h=1.3, w=.007, base=.16, a0=(.0, .55), bend=(.5, 2.0), seg=7, k=3):
    """tussock of long dead blades: upright at the foot, bending over towards the tip"""
    m = M()
    for i in range(n):
        a = rr(0, 6.28); H = h * rr(.45, 1.1); f0 = rr(*a0); f1 = rr(*bend); q = rr(0, 1) ** .5 * base; o = np.array([q * np.cos(a + rr(-.5, .5)), q * np.sin(a + rr(-.5, .5)), 0]); d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0]); kink = rr(.35, .8) if RNG.random() < .3 else 2; V = [o]
        for j in range(seg): t = (j + .5) / seg; e = min(2.75, f0 + f1 * t ** 1.6 + (.9 if t > kink else 0)); V.append(V[-1] + (d * np.sin(e) + Z * np.cos(e) + s * .10 * np.sin(5 * t + a)) * H / seg)
        V = np.array(V); V[:, 2] = np.maximum(V[:, 2], .015 + .03 * rr(0, 1)); W = np.array([w * (1 - (j / seg) ** 3 * .85) / 2 for j in range(seg + 1)]); X = np.vstack([V - s * W[:, None], V + s * W[:, None]]); u = seg + 1; m.add(X, [(j, j + 1, u + j + 1, u + j) for j in range(seg)], int(RNG.integers(k)))
    return m
def drape(n=300, h=1.2, w=.0055, base=.2, a0=(.0, .8), bend=(1.3, 3.1), seg=9, k=3, wander=1.5):
    """tussock whose dead blades hang over one another in all directions: the heading of every blade turns along its length"""
    m = M()
    for i in range(n):
        a = rr(0, 6.28); H = h * rr(.40, 1.1); f0 = rr(*a0); f1 = rr(*bend); q = rr(0, 1) ** .5 * base; V = [np.array([q * np.cos(a), q * np.sin(a), 0])]; wa = RNG.normal(0, .5) * wander; kink = rr(.35, .85) if RNG.random() < .45 else 2; S = []
        for j in range(seg + 1):
            t = min(1, (j + .5) / seg); e = min(2.7, f0 + f1 * t ** 1.5 + (.8 if t > kink else 0)); az = a + wa * t ** 1.4 + (.7 * wa if t > kink else 0); d = np.array([np.cos(az), np.sin(az), 0]); S.append(np.array([-d[1], d[0], 0]))
            if j < seg: V.append(V[-1] + (d * np.sin(e) + Z * np.cos(e)) * H / seg)
        V = np.array(V); V[:, 2] = np.maximum(V[:, 2], .012 + .05 * rr(0, 1)); S = np.array(S); W = np.array([w * (1 - (j / seg) ** 3 * .85) / 2 for j in range(seg + 1)]); X = np.vstack([V - S * W[:, None], V + S * W[:, None]]); u = seg + 1; m.add(X, [(j, j + 1, u + j + 1, u + j) for j in range(seg)], int(RNG.integers(k)))
    return m
def reed(h=1.5, plume=True, n=90):
    """dead stalk with a fluffy reddish head (last year's goldenrod)"""
    m = M(); b = rr(-.12, .12); c = lambda t: np.array([b * h * t * t, .03 * np.sin(3 * t), h * t]); stem(m, [c(t) for t in np.linspace(0, 1, 7)], .0045, .0015, 0, 4)
    for i in range(16): t = rr(.15, .7); a = rr(0, 6.28); leaf(m, c(t), [np.cos(a), np.sin(a), -.7], rr(.05, .10), .010, k=0, curl=.6)
    if plume:
        for i in range(30):
            t = .64 + .36 * i / 30; a = rr(0, 6.28); l = .19 * (1.05 - (t - .64) / .36) + .025; d = np.array([np.cos(a), np.sin(a), .45]); o = c(t); e = o + d * l - Z * .3 * l; stem(m, [o, (o + e) / 2 + Z * .02, e], .0012, .0006, 0, 3)
            for j in range(int(5 + 60 * l)): p = o + (e - o) * rr(.15, 1.05) + RNG.normal(0, .008, 3) - Z * .02 * rr(0, 1); q = unit(RNG.normal(0, 1, 3)); u = unit(RNG.normal(0, 1, 3)); r = rr(.004, .009); m.add([p + q * r, p + u * r, p - q * r, p - u * r], [(0, 1, 2, 3)], 1)
    return m
def frond(L=.45, n=18, w=.16, arch=.5, lw=.018, tip=.25, v=0.0, k=0, rise=1.0):
    """pinnate leaf: rib and leaflets on both sides"""
    m = M(); c = lambda t: np.array([L * t * (1 - .15 * t), 0, L * (rise * .55 * t - arch * t * t)]); stem(m, [c(t) for t in np.linspace(0, 1, 7)], .004, .001, 1, 3)
    for i in range(n):
        t = .12 + .88 * i / n; W = w * np.sin(np.pi * min(1, (t * .92 + .10))) ** .7; d0 = unit(c(min(1, t + .02)) - c(t - .02))
        for sg in (-1, 1): d = unit(np.array([0, sg, 0]) + d0 * tip + Z * v); leaf(m, c(t), d, max(.01, W) * rr(.92, 1.05), lw, np.cross(d0, [0, 1, 0]) * -1 if False else Z, .1, .12, k, prof=((.12, .95), (.6, .75)))
    return m
def rosette(fr, n, tilt=(.2, 1.0), sc=(.7, 1.1), nk=2):
    m = M()
    for i in range(n):
        f = fr[RNG.integers(len(fr))]; a = 2.4 * i + rr(-.3, .3); e = rr(*tilt); s = rr(*sc); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[np.cos(e), 0, -np.sin(e)], [0, 1, 0], [np.sin(e), 0, np.cos(e)]])
        V = np.vstack(f.V) @ R.T * s; b = m.n; m.V.append(V); m.n += len(V); m.F += [tuple(q + b for q in t) for t in f.F]; m.K += f.K
    return m
def cycas(n=80, nd=60, L=(1.15, 1.5), trunk_=1.9, skirt=.75, low=0.0):
    """sago palm, crown at the origin: rachis bending down in its own plane, stiff narrow leaflets in a V, dead fronds hanging over the trunk
    n green and nd dead fronds; low = share of the fronds that lie nearly level (suckers at the ground)"""
    m = M()
    def fr(o, a, e0, bend, l, w, k, lw, v, sweep, mat, wild=0.0):
        K = 13; t = np.linspace(0, 1, K); e = e0 - bend * t ** 1.25; az_ = a + sweep * t ** 1.5; D = np.stack([np.cos(e) * np.cos(az_), np.cos(e) * np.sin(az_), np.sin(e)], 1); P = o + np.vstack([[0, 0, 0], np.cumsum((D[1:] + D[:-1]) / 2 * l / (K - 1), 0)]); S = np.stack([-np.sin(az_), np.cos(az_), 0 * t], 1); ro = rr(-.35, .35) * (1 + wild); N = np.cross(D, S); S2 = S * np.cos(ro) + N * np.sin(ro); N2 = np.cross(D, S2); stem(m, list(P), .0065, .0016, 1 if mat == 0 else 2, 3)
        for i in range(k):
            u = .13 + .87 * (i + .5) / k; f = u * (K - 1); j = min(int(f), K - 2); g_ = f - j; c = P[j] * (1 - g_) + P[j + 1] * g_; d, s_, n_ = D[j], S2[j], N2[j]; W = w * (np.sin(np.pi * min(1, .16 + u * .80)) ** .55) * rr(.90, 1.05); an = np.radians(28 + 34 * u + (rr(-22, 30) if wild else 0))
            for sg in (-1, 1): q = unit((s_ * sg * np.cos(an) + d * np.sin(an)) * np.cos(v) + n_ * np.sin(v) + (RNG.normal(0, .22 * wild, 3) if wild else 0)); leaf(m, c, q, W, lw, n_, .12, .10 + .5 * wild, mat, prof=((.10, .95), (.65, .70)))
    for i in range(n):
        q = (i + .5) / n; lv = RNG.random() < low; e0 = np.radians(80 - 84 * q ** .62 + rr(-8, 8)) if not lv else np.radians(rr(0, 32)); bend = np.radians(30 + 62 * q + rr(-12, 16)) if not lv else np.radians(rr(28, 66)); fr(np.array([rr(-.04, .04), rr(-.04, .04), -.10 * q]), 2.4 * i + rr(-.25, .25), e0, bend, rr(*L) * (.62 + .38 * min(1, q * 2.5)), .150, 84, .0062, np.radians(24 - 14 * q), rr(-.22, .22), 0)
    for i in range(nd):
        z0 = -.12 - skirt * RNG.random() ** 1.5; fr(np.array([0, 0, z0]), 2.4 * i + rr(-.3, .3), np.radians(rr(-30, 12)), np.radians(rr(48, 88)), rr(*L) * rr(.55, .95), .115, 66, .0052, np.radians(rr(-15, 25)), rr(-.35, .35), 2, .55)
    J, A = 40, 26; h, a = np.meshgrid(np.linspace(-trunk_, .05, J), np.arange(A) * 2 * np.pi / A, indexing="ij"); sp_ = np.sin(5 * a + h * 34) * np.sin(-8 * a + h * 34); r = .165 * (1 + .16 * sp_ + .10 * RNG.normal(0, 1, h.shape) * .5) * (1 + .18 * np.clip(-h - .9, 0, 1)); X = np.stack([r * np.cos(a), r * np.sin(a), h], -1).reshape(-1, 3); m.add(X, [(j * A + i, j * A + (i + 1) % A, (j + 1) * A + (i + 1) % A, (j + 1) * A + i) for j in range(J - 1) for i in range(A)], 3); return m
def dead_leaf(l=.075, w=.036, curl=.35, fold=.5): m = M(); leaf(m, [-l / 2, 0, .004], [1, rr(-.2, .2), .05], l, w, Z, fold, curl, 0); return m
def ivy_leaf(l=.06):
    m = M(); o = [(0, 0), (.25, .45), (.05, .75), (.55, .55), (1.0, 0), (.55, -.55), (.05, -.75), (.25, -.45)]; m.add([(l * x, l * y * .8, .01 * abs(y)) for x, y in o], [(0, 1, 4), (1, 2, 3), (1, 3, 4), (0, 4, 7), (4, 5, 7), (5, 6, 7)], 0); return m
def jasmine_leaf():
    m = M(); L, w, cu, fo = rr(.050, .078), rr(.029, .042), rr(.05, .32), .20; T = (0, .10, .24, .40, .56, .72, .87, 1.0); H = (0, .50, .88, 1.0, .92, .68, .32, 0); V = [(.006 + L * t, sg * h * w / 2, -cu * L * t * t + fo * abs(sg) * h * w / 2) for t, h in zip(T, H) for sg in (-1, 0, 1)]
    m.add(V, [(3 * i + k, 3 * i + 3 + k, 3 * i + 4 + k, 3 * i + 1 + k) for i in range(7) for k in (0, 1)], 0); return m
def iris_flower():
    m = M(); h = rr(.34, .46); stem(m, [(0, 0, 0), (.01, 0, h * .5), (.03, .01, h)], .003, .002, 1, 4)
    for k in range(6): a = k * np.pi / 3 + rr(-.1, .1); d = np.array([np.cos(a), np.sin(a), .35 if k % 2 else .05]); leaf(m, (.03, .01, h), d, rr(.030, .038), .024 if k % 2 == 0 else .015, fold=.1, curl=.5)
    return m
def round_leaf(r=.11, h=.28): m = M(); a = np.linspace(.22, 6.06, 17); q = rr(-.25, .25); H = lambda f, t: h - f * f * r * .25 + q * f * r * np.cos(t); m.add([(0, 0, h)] + [(f * r * (1.12 - .12 * np.cos(t)) * np.cos(t) + .15 * r, f * r * np.sin(t), H(f, t)) for f in (.55, 1.0) for t in a], [(0, i, i + 1) for i in range(1, 17)] + [(i, i + 17, i + 18, i + 1) for i in range(1, 17)], 0); stem(m, [(-.04, 0, 0), (-.01, 0, h * .6), (0, 0, h)], .004, .003, 1, 4); return m
def far_cedar(h=12.0, r=2.1, n=20):
    m = M()
    for i in range(n):
        t = i / n; R = r * min(1, (1 - t) * 1.9) ** .75 * rr(.85, 1.1) * (.55 + .45 * min(1, t * 5)) + .10; z = h * (.10 + .90 * t); k = 12; a0 = rr(0, 6)
        for j in range(k): a = a0 + j * 2 * np.pi / k + rr(-.15, .15); q = rr(.55, 1.12); w = rr(.22, .42); e = z - rr(.1, .8); m.add([(R * .15 * np.cos(a), R * .15 * np.sin(a), z + h / n * 1.5), (R * q * np.cos(a - w), R * q * np.sin(a - w), e + rr(0, .3)), (R * q * 1.18 * np.cos(a), R * q * 1.18 * np.sin(a), e - .25), (R * q * np.cos(a + w), R * q * np.sin(a + w), e + rr(0, .3))], [(0, 1, 2), (0, 2, 3)], 0)
    return m
def far_broad(h=8.0, r=3.2, n=1250):
    m = M(); C = [np.array([rr(-.5, .5) * r, rr(-.5, .5) * r, h * rr(.42, .78)]) for _ in range(9)]
    for i in range(n): c = C[i % 9]; d = unit(RNG.normal(0, 1, 3) + [0, 0, .4]); p = c + d * r * rr(.38, .55); b, u, v = basis(d + RNG.normal(0, .3, 3)); s = rr(.10, .22); m.add([p + u * s, p + v * s * .7, p - u * s, p - v * s * .7], [(0, 1, 2, 3)], 0)
    return m
def mid_broad(h=5.0, r=2.2, n=2600, s=(.05, .11)):
    m = M(); stem(m, [(0, 0, 0), (.05, .03, h * .4), (.1, 0, h * .8)], .07, .02, 1, 5); C = np.array([[rr(-.62, .62) * r, rr(-.62, .62) * r, h * rr(.22, .80)] for _ in range(16)])
    for i in range(n): d = unit(RNG.normal(0, 1, 3) + [0, 0, .35]); p = C[i % 16] + d * r * .42 * rr(.6, 1.05) * [1, 1, .8]; b, u, v = basis(d + RNG.normal(0, .5, 3)); q = rr(*s); m.add([p + u * q, p + v * q * .5, p - u * q, p - v * q * .5], [(0, 1, 2, 3)], 0)
    return m
def fine_tree(h=7.0, r=3.0, n=9000, s=(.032, .070), nb=36, lo=.20, sq=.46):
    """broad-leaved tree or shrub for 25-90 m: many small pointed leaves on overlapping domes"""
    m = M(); stem(m, [(0, 0, 0), (.08, .05, h * .35), (.15, 0, h * .75)], .012 * h, .02, 1, 6); a = RNG.uniform(0, 6.283, nb); q = np.sqrt(RNG.random(nb)) * .68; t = RNG.uniform(lo, .84, nb); q *= np.sqrt(np.clip(1 - ((t - .42) / .52) ** 2, .12, 1)) * 1.15; C = np.stack([np.cos(a) * q * r, np.sin(a) * q * r, h * t], 1); rb = r * RNG.uniform(.26, .42, nb)
    for i in range(n): j = i % nb; d = unit(RNG.normal(0, 1, 3) + [0, 0, .30]); p = C[j] + d * rb[j] * rr(.70, 1.08) * [1, 1, .72]; b, u, v = basis(d + RNG.normal(0, .55, 3)); e = rr(*s); m.add([p + u * e * 1.25, p + v * e * sq, p - u * e, p - v * e * sq], [(0, 1, 2, 3)], 0)
    return m
def bamboo_dead(n=15, L=9.0):
    """dead bamboo: pale culms fallen over each other, mostly to one side (+x)"""
    m = M()
    for i in range(n):
        a = RNG.normal(0, .75); e = np.radians(min(88, abs(RNG.normal(38, 24)) + 4)); l = L * rr(.55, 1.15); o = np.array([rr(-1.8, 1.8), rr(-1.8, 1.8), -.3]); d = np.array([np.cos(a), np.sin(a), 0]); sag = rr(.0, .16)
        P = [o + d * l * t * np.cos(e) + Z * (l * t * np.sin(e) - sag * l * t * t * np.cos(e)) for t in np.linspace(0, 1, 5)]; stem(m, P, rr(.020, .040), .010, 0, 4)
        for k in range(3): t = rr(.55, .95); q = o + d * l * t * np.cos(e) + Z * (l * t * np.sin(e) - sag * l * t * t * np.cos(e)); c = a + rr(-1.2, 1.2); stem(m, [q, q + np.array([np.cos(c), np.sin(c), rr(-.2, .7)]) * rr(.5, 1.3)], .010, .004, 0, 3)
    return m
def cedar_tall(h=24.0, r=3.9, n=10000):
    """plantation cedar: bare trunk below, lumpy dark crown above"""
    m = M(); stem(m, [(0, 0, -1), (.05, 0, h * .4), (0, .05, h * .97)], .22, .03, 1, 7); t0 = rr(.20, .32); nb = 34; tb = t0 + (.985 - t0) * RNG.random(nb) ** .85; ab = RNG.uniform(0, 6.283, nb); R = r * np.clip((1 - ((tb - t0) / (1.0 - t0)) ** 1.9) ** .8 + .04, 0, 1) * np.clip((tb - t0) / .07 + .45, 0, 1); C = np.stack([np.cos(ab) * R * .55, np.sin(ab) * R * .55, tb * h], 1); rb = R * .55 + .25
    for i in range(n): j = i % nb; d = unit(RNG.normal(0, 1, 3) + [0, 0, .25]); p = C[j] + d * rb[j] * rr(.7, 1.1) * [1, 1, 1.25]; b, u, v = basis(d + RNG.normal(0, .5, 3)); e = rr(.12, .24); m.add([p + u * e * 1.4, p + v * e * .55, p - u * e, p - v * e * .55], [(0, 1, 2, 3)], 0)
    return m
def dead_thicket(h=3.0, n=30):
    """leafless pale stems that lean over each other"""
    m = M()
    for i in range(n):
        a, b_ = rr(0, 6.283), rr(0, 6.283); o = np.array([np.cos(b_), np.sin(b_), 0]) * rr(0, .9); l = h * rr(.55, 1.15); e = rr(.10, 1.05); d = np.array([np.cos(a), np.sin(a), 0]); P = [o + d * l * np.sin(e) * t ** 1.35 + Z * l * np.cos(e * t) * t for t in np.linspace(0, 1, 6)]; stem(m, P, rr(.010, .020), .004, 0, 4)
        for k in range(4): j = int(rr(2, 5)); c = a + rr(-1.3, 1.3); w = l * rr(.15, .38); stem(m, [P[j], P[j] + np.array([np.cos(c), np.sin(c), rr(.2, 1.1)]) * w * .5, P[j] + np.array([np.cos(c), np.sin(c), rr(.1, .8)]) * w], .006, .002, 0, 3)
    return m
def bamboo_far(h=9.0, n=620):
    m = M(); stem(m, [(0, 0, 0), (.1, 0, h * .6), (.9, 0, h)], .04, .01, 1, 4)
    for i in range(n): t = rr(.3, 1); c = np.array([.9 * max(0, (t - .55) / .45) ** 1.6, 0, h * t]) + RNG.normal(0, .42 * (1.15 - t * .6), 3); a = rr(0, 6.28); leaf(m, c, [np.cos(a), np.sin(a), -1.1], rr(.22, .46), .055, k=0)
    return m
# ------------------------------------------------------------------ library, scatter
LIB = {}
def hidden():
    c = bpy.data.collections.get("Plant parts")
    if not c: c = bpy.data.collections.new("Plant parts"); bpy.context.scene.collection.children.link(c); bpy.context.view_layer.layer_collection.children["Plant parts"].exclude = True
    return c
def lib(name, makers, mats, smooth=False):
    """variants of a plant part -> collection of objects"""
    c = bpy.data.collections.new("lib_" + name); hidden().children.link(c)
    for i, f in enumerate(makers): c.objects.link(bpy.data.objects.new("%s_%02d" % (name, i), f().mesh("%s_%02d" % (name, i), mats, smooth)))
    LIB[name] = (c, len(makers)); return c
def gn_tree():
    g = bpy.data.node_groups.get("Scatter")
    if g: return g
    g = bpy.data.node_groups.new("Scatter", "GeometryNodeTree"); I = g.interface; I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); I.new_socket("Parts", in_out="INPUT", socket_type="NodeSocketCollection"); I.new_socket("Keep", in_out="INPUT", socket_type="NodeSocketBool"); I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); n = g.nodes; L = g.links; gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput"); ci = n.new("GeometryNodeCollectionInfo"); ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True; ip = n.new("GeometryNodeInstanceOnPoints"); ip.inputs["Pick Instance"].default_value = True
    def at(nm, ty): a = n.new("GeometryNodeInputNamedAttribute"); a.data_type = ty; a.inputs["Name"].default_value = nm; return next(o for o in a.outputs if o.enabled and o.name == "Attribute")
    L.new(gi.outputs["Parts"], ci.inputs["Collection"]); sep = n.new("GeometryNodeSeparateGeometry"); sep.domain = "POINT"; L.new(gi.outputs["Geometry"], sep.inputs["Geometry"]); L.new(at("inst", "BOOLEAN"), sep.inputs["Selection"]); L.new(sep.outputs[0], ip.inputs["Points"]); L.new(ci.outputs[0], ip.inputs["Instance"]); L.new(at("kind", "INT"), ip.inputs["Instance Index"]); e = n.new("FunctionNodeEulerToRotation"); L.new(at("rot", "FLOAT_VECTOR"), e.inputs[0]); L.new(e.outputs[0], ip.inputs["Rotation"]); L.new(at("scl", "FLOAT"), ip.inputs["Scale"]); j = n.new("GeometryNodeJoinGeometry"); sw = n.new("GeometryNodeSwitch"); sw.input_type = "GEOMETRY"; L.new(gi.outputs["Keep"], sw.inputs["Switch"]); L.new(gi.outputs["Geometry"], sw.inputs["True"]); L.new(sw.outputs[0], j.inputs[0]); L.new(ip.outputs[0], j.inputs[0]); L.new(j.outputs[0], go.inputs[0]); return g
def attach(o, part, P, rot, scl, kind, nbase=0, tint=None):
    """vertices nbase.. of the mesh are the instance points"""
    me = o.data; n = len(me.vertices)
    for nm, ty, A, k in (("inst", "BOOLEAN", np.r_[np.zeros(nbase), np.ones(n - nbase)].astype(bool), "value"), ("kind", "INT", np.r_[np.zeros(nbase), kind].astype(np.int32), "value"), ("scl", "FLOAT", np.r_[np.zeros(nbase), scl].astype(np.float32), "value"), ("tint", "FLOAT", np.r_[np.zeros(nbase), RNG.random(n - nbase) if tint is None else tint].astype(np.float32), "value"), ("rot", "FLOAT_VECTOR", np.vstack([np.zeros((nbase, 3)), rot]).astype(np.float32), "vector")): a = me.attributes.new(nm, ty, "POINT"); a.data.foreach_set(k, A.ravel())
    md = o.modifiers.new("Scatter", "NODES"); md.node_group = gn_tree(); ids = {s.name: s.identifier for s in md.node_group.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT"}; I = md.properties.inputs; getattr(I, ids["Parts"]).value = LIB[part][0]; getattr(I, ids["Keep"]).value = nbase > 0; o["part"] = part; o["nbase"] = nbase; return o
def scatter(name, col, part, P, rot, scl, kind=None):
    import scene
    P = np.asarray(P, float); n = len(P)
    if not n: return None
    kind = RNG.integers(0, LIB[part][1], n) if kind is None else kind; me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set("co", P.astype(np.float32).ravel()); o = bpy.data.objects.new(name, me); scene.coll(col).objects.link(o); return attach(o, part, P, np.asarray(rot, float).reshape(n, 3), np.broadcast_to(np.asarray(scl, float), (n,)), kind)
def upright(n, tilt=.12): return np.stack([RNG.normal(0, tilt, n), RNG.normal(0, tilt, n), RNG.uniform(0, 2 * np.pi, n)], 1)
def eul(D, up=None, roll=None):
    """euler angles that turn +X into D with the local Z near up"""
    D = D / np.linalg.norm(D, axis=1, keepdims=True); U = np.broadcast_to(Z if up is None else up, D.shape); S = np.cross(U, D); q = np.linalg.norm(S, axis=1, keepdims=True); S = np.where(q > 1e-4, S / np.maximum(q, 1e-9), [0, 1.0, 0]); N = np.cross(D, S)
    if roll is not None: c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]; S, N = S * c + N * s, N * c - S * s
    return np.stack([np.arctan2(S[:, 2], N[:, 2]), -np.arcsin(np.clip(D[:, 2], -1, 1)), np.arctan2(D[:, 1], D[:, 0])], 1)
# ------------------------------------------------------------------ trees
def grow(trunks, att, r0, seg=.3, fall=1.2, bend=.35, rtip=.004, expo=2.3, jit=.035, minr=.0025, thin=1.0, stiff=.25, smooth=14, turn=.9):
    """trunks: polylines; att: points the crown reaches.  Every point is joined to the nearest part of the tree -> paths, tips, radii"""
    N = [np.zeros(3)]; I_ = np.zeros((400000, 3)); par = [-1]; paths = []; P = np.zeros((400000, 3)); n = 0; par = np.full(400000, -1, int); tr = []
    for t in trunks:
        t = np.asarray(t, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]; k = max(2, int(L[-1] / seg)); s = np.linspace(0, L[-1], k + 1); Q = np.stack([np.interp(s, L, t[:, i]) for i in range(3)], 1); Q[1:-1] += RNG.normal(0, jit * stiff, (k - 1, 3)); i0 = n; j = -1
        if n: dj = np.linalg.norm(P[:n] - Q[0], axis=1); j = int(np.argmin(dj)) if dj.min() < .7 else -1
        P[n:n + k + 1] = Q; I_[n + 1:n + k + 1] = unit(np.diff(Q, axis=0)); I_[n] = I_[n + 1]; par[n] = j; par[n + 1:n + k + 1] = np.arange(n, n + k); n += k + 1; paths.append(np.r_[j, np.arange(i0, n)] if j >= 0 else np.arange(i0, n)); tr.append((i0, n))
    T = P[:n].copy(); dd = np.min(np.linalg.norm(att[:, None] - T[None], axis=2), 1); tips = []
    zmin = min(t[0][2] for t in trunks)
    for a in att[np.argsort(dd)]:
        W_ = a - P[:n]; d = np.linalg.norm(W_, axis=1); d = d * (1 + turn * np.maximum(0, .55 - np.einsum("ij,ij->i", W_, I_[:n]) / np.maximum(d, 1e-6))) + fall * np.maximum(0, P[:n, 2] - a[2] + .15 * np.linalg.norm(P[:n, :2] - a[:2], axis=1)) + 3.0 * np.maximum(0, zmin + .9 - P[:n, 2]); j = int(np.argmin(d)); p = P[j]; L = np.linalg.norm(a - p)
        if L < .06: continue
        k = max(1, int(round(L / seg))); q = par[j]; dj = unit(p - P[q]) if q >= 0 else Z; c = p + dj * min(L, .9) * bend * max(0.0, .5 + .5 * float(dj @ (a - p)) / L) ** 1.5 + (a - p) * .25; s = np.linspace(0, 1, k + 1)[1:, None]; Q = (1 - s) ** 2 * p + 2 * s * (1 - s) * c + s * s * a
        if k > 1: Q[:-1] += RNG.normal(0, jit, (k - 1, 3)) * min(1, L)
        P[n:n + k] = Q; I_[n:n + k] = unit(np.diff(np.vstack([p, Q]), axis=0)); par[n] = j; par[n + 1:n + k] = np.arange(n, n + k - 1); paths.append(np.r_[j, np.arange(n, n + k)]); n += k; tips.append(n - 1)
    w = np.zeros(n); w[tips] = 1.0
    for i in range(n - 1, -1, -1):
        if par[i] >= 0: w[par[i]] += w[i]
    kids = [[] for _ in range(n)]
    for i in range(n):
        if par[i] >= 0: kids[par[i]].append(i)
    n0 = tr[-1][1]; mc = np.full(n, -1); own = np.zeros(n, bool)                                      # main child: the trunk goes on, else the heaviest and straightest
    for a_, b_ in tr: mc[a_:b_ - 1] = np.arange(a_ + 1, b_)
    for i in range(n):
        if mc[i] >= 0 or not kids[i]: continue
        d0 = P[i] - P[par[i]] if par[i] >= 0 else Z; mc[i] = max(kids[i], key=lambda c_: w[c_] ** .5 * (1.2 + float(unit(P[c_] - P[i]) @ unit(d0))))
    ix = np.array([i for i in range(n0, n) if mc[i] >= 0 and par[i] >= 0], int)                       # smooth limbs: relax the chain, branches follow
    for _ in range(smooth): P[ix] += .5 * (.5 * (P[par[ix]] + P[mc[ix]]) - P[ix])
    head = [i for i in range(n0, n) if par[i] >= 0 and (mc[par[i]] != i or par[i] < n0)]; paths = paths[:len(trunks)]
    for h_ in head:
        q = [par[h_], h_]
        while mc[q[-1]] >= 0: q.append(mc[q[-1]])
        paths.append(np.array(q))
    r = np.maximum(minr, rtip * np.maximum(w, .6) ** (1 / expo)); b = r[tr[0][0]]; f = r0 / b; r = np.maximum(minr, r * (1 + (f - 1) * np.clip((r - rtip) / (b - rtip + 1e-9), 0, 1) ** thin)); return P[:n], par[:n], r, paths, np.array(tips), len(trunks)
def vnoise(K, n, seg):
    """random values on a (around x along) grid -> smooth lookup, periodic around"""
    T = RNG.random((n + 3, K))
    def f(l, a): x = np.clip(l / seg, 0, n + 1.99); i = x.astype(int); u = x - i; u = u * u * (3 - 2 * u); y = (a / (2 * np.pi) % 1) * K; j = y.astype(int) % K; v = y - np.floor(y); v = v * v * (3 - 2 * v); k = (j + 1) % K; return (T[i, j] * (1 - v) + T[i, k] * v) * (1 - u) + (T[i + 1, j] * (1 - v) + T[i + 1, k] * v) * u
    return f
def dense(P, R, seg):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = max(3, int(L[-1] / seg)); s = np.linspace(0, L[-1], k + 1); t = np.linspace(0, 1, k + 1); g = lambda A: np.interp(s, L, A); Q = np.stack([g(P[:, i]) for i in range(3)], 1); w = max(1, int(.22 / seg)); ker = np.ones(2 * w + 1) / (2 * w + 1)
    for i in range(3): e = np.pad(Q[:, i], w, mode="reflect", reflect_type="odd"); Q[:, i] = np.convolve(e, ker, "valid")
    return Q, g(R), s
def trunk(b, mat, P, R, m=30, seg=.05, rough=.16, strips=0, stripmat=None, root=True, vs=1.0, flute=0.0):
    """trunk with vertical furrows (radial displacement), root flare lobes and, for cypress, hanging strips of bark"""
    P, R, L = dense(np.asarray(P), np.asarray(R), seg); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.array([1.0, 0, 0]); a = np.arange(m + 1) * 2 * np.pi / m; f1 = vnoise(13, int(L[-1] / (.55 * vs)) + 2, .55 * vs); f2 = vnoise(27, int(L[-1] / (.22 * vs)) + 2, .22 * vs); f3 = vnoise(5, int(L[-1] / (.9 * vs)) + 2, .9 * vs); X = np.zeros((n, m + 1, 3)); F = []
    for i in range(n):
        N = N - T[i] * (N @ T[i]); N /= np.linalg.norm(N); B = np.cross(T[i], N); l = np.full(m + 1, L[i]); r1, r2, r3 = f1(l, a), f2(l, a + .1 * np.sin(L[i] * 2)), f3(l, a); d = 1 + flute * (.55 * np.cos(2 * a + .5 + .10 * L[i]) + .35 * np.cos(3 * a + 2.1 - .16 * L[i]) + .32 * np.abs(np.cos(3.5 * a + 1.2 + .12 * L[i])) - .2 + .14 * np.cos(9 * a + .3 * L[i])) + rough * (np.abs(r1 - .5) * 1.6 - .4 + (r2 - .5) * .9) + .16 * (r3 - .5) + root * .35 * np.exp(-L[i] / (R[0] * 1.6)) * (r1 - .4); d = d * (1 + 1.1 * np.exp(-L[i] / .28) * np.clip(np.cos(5 * a + 1.0) + .35, 0, 1.2)) if flute and root else d; X[i] = P[i] + (R[i] * d)[:, None] * (np.cos(a)[:, None] * N + np.sin(a)[:, None] * B); F.append((N.copy(), B))
    X[:, -1] = X[:, 0]; UV = np.stack([np.repeat(L[:, None], m + 1, 1), a[None] * R.max() * np.ones((n, 1))], -1); grid_surface(b, mat, X, uv=UV, flip=True)
    for _ in range(strips):
        i = RNG.integers(2, max(3, n - 12)); t0 = rr(0, 6.28); w = rr(.012, .045); l = rr(.12, .50); down = RNG.random() < .55; k = 5; off = rr(.03, .15); W = []
        for q in range(k + 1):
            s = q / k; j = int(np.clip(i + (l * s / seg), 0, n - 1)); N, B = F[j]; o = off * ((1 - s) if down else s) ** 2 + .004; c = lambda t: P[j] + (R[j] * 1.04 + o) * (np.cos(t) * N + np.sin(t) * B); dt = w / R[j] * (1 - .5 * ((1 - s) if down else s)); W.append([c(t0 - dt / 2 + .1 * s), c(t0 + dt / 2 + .1 * s)])
        grid_surface(b, stripmat or mat, np.array(W), rnd=RNG.random(3))
def fan(base, n, h, r, el=(.45, 1.45), droop=.0):
    """limbs that rise from a low fork and spread like a fan"""
    o = np.asarray(base, float); out = []
    for i in range(n): a = 2.4 * i + rr(-.3, .3); e = rr(*el); L = rr(.75, 1.05); d0 = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); d1 = np.array([np.cos(a) * r, np.sin(a) * r, h * np.sin(e)]) * L; out.append([o + [0, 0, rr(-.5, .5)]] + [o + d0 * s * h * .30 * (1 - s) + d1 * s * (.55 + .45 * s) - Z * droop * s ** 3 for s in (.2, .4, .6, .8, 1.0)])
    return out
def tree(name, col, trunks, att, r0, bark, part, per=2, scl=(.8, 1.2), flat=.5, spread=.7, up=0.0, back=1, m=8, flare=1.45, link=True, strips=0, rough=.16, vs=1.6, hold=.0, flute=0.0, **k):
    """trunk and branches as continuous tubes + twig instances at the ends"""
    import scene
    P, par, r, paths, tips, nt = grow(trunks, np.asarray(att, float), r0, **k); b = Bag(name)
    t0 = paths[0]; e0 = P[t0[-1]]; fork = any(len(q) and np.linalg.norm(P[q[0]] - e0) < 1.0 for q in paths[1:nt]); hold = hold if fork else 0
    for i, q in enumerate(paths):
        if 0 < i < nt and fork and np.linalg.norm(P[q[0]] - e0) < 1.0:                                                       # limbs rise from inside the trunk
            k_ = list(t0).index(q[0]) if q[0] in t0 else len(t0) - 1; dn = [j_ for j_ in t0[:k_] if np.linalg.norm(P[j_] - P[q[0]]) < 2.2 * r0]; q = np.r_[dn, q].astype(int)
        R = r[q].copy(); inner = 0 < i < nt and fork and np.linalg.norm(P[q[0]] - e0) > .8 * r0
        if i < nt:
            h = np.linalg.norm(P[q] - P[q[0]], axis=1)
            if i == 0: R = np.maximum(R, R[0] * np.linspace(1, hold, len(R))); R = R * (1 + (flare - 1) * np.exp(-h / (r0 * 2.2))); R = R * (np.interp(h, [h.max() - 1.6 * r0, h.max()], [1, .55]) if fork else 1)
            else:
                if inner: R = R * np.interp(np.arange(len(R)), [0, 6, 12], [.62, .85, 1])
                R[0] = min(R[0] * .92, R[1] * 1.12); u = np.linspace(0, 1, len(R)); R = np.minimum(R, np.interp(u, [0, .55, 1], [R[0] * 1.02, R[0] * .72, max(R[0] * .16, .006)]))
        else: R[0] = min(R[0], R[1] * 1.12)
        mm = m if R.max() > .03 else (6 if R.max() > .012 else 4); mm = max(mm, 12) if R.max() > .10 else mm
        if i < nt and R[0] > .085 and len(q) > 4: trunk(b, bark, P[q], R, m=30 if not flute else 64, rough=rough, strips=strips, root=i == 0, vs=vs, flute=flute); continue
        tube(b, bark, P[q], R, mm, cap=R.max() > .02)
    V, L, T, UV, Rn, S = b.arrays(bark); nb = len(V); me = scene.make_mesh(name, V, L, T, UV); me.polygons.foreach_set("use_smooth", np.ones(len(T), bool)); C, D = [], []
    for t in tips:
        i = t
        for s in range(back + 1):
            if par[i] < 0: break
            d = P[i] - P[par[i]]; C.append(np.repeat(P[i][None], per, 0)); D.append(np.repeat(unit(d)[None], per, 0)); i = par[i]
    C, D = np.vstack(C), np.vstack(D); n = len(C); D = D + RNG.normal(0, spread, (n, 3)) * [1, 1, 1 - flat] + [0, 0, up]; D[:, 2] *= (1 - flat * .6); C = C + RNG.normal(0, .02, (n, 3)); me.materials.append(bpy.data.materials[bark]); me.vertices.add(n); co = np.vstack([V, C]).astype(np.float32); me.vertices.foreach_set("co", co.ravel()); me.update(); o = bpy.data.objects.new(name, me)
    if link: scene.coll(col).objects.link(o)
    q = (C - C.mean(0)) / (C.std(0) * 1.7 + 1e-6); tint = np.clip(np.linalg.norm(q, axis=1) * .55 + q[:, 2] * .30 + RNG.normal(0, .10, n), 0, 1); return attach(o, part, C, eul(D, Z + RNG.normal(0, .25 * (1 - flat), (n, 3))), RNG.uniform(*scl, n), RNG.integers(0, LIB[part][1], n), nb, tint)
def crown(c, r, n, blobs=9, br=.45, shell=.55, zmin=None, zs=1.0):
    """points in an ellipsoidal crown made of overlapping clumps"""
    c, r = np.asarray(c, float), np.asarray(r, float); d = RNG.normal(0, 1, (blobs, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); B = d * RNG.uniform(.35, .72, (blobs, 1)); i = RNG.integers(0, blobs, n); e = RNG.normal(0, 1, (n, 3)); e /= np.linalg.norm(e, axis=1, keepdims=True); p = B[i] + e * br * RNG.uniform(shell, 1, (n, 1)); p = p / np.maximum(1, np.linalg.norm(p, axis=1, keepdims=True)); p = c + p * r
    return p[p[:, 2] > zmin] if zmin is not None else p
def cone(x, y, z0, z1, r, n, pw=.85, r1=.15, whorl=.45, under=0.0):
    """conical crown: points mostly near the mantle, in whorls"""
    t = RNG.random(n) ** 1.25; t = np.where((t < .18) & (RNG.random(n) < under), RNG.uniform(.18, 1, n), t); z = z0 + (z1 - z0) * t; z = np.round((z - z0) / whorl) * whorl + z0 + RNG.normal(0, .08, n); R = (r * (1 - t) ** pw + r1) * np.sqrt(RNG.uniform(.12, 1, n)); a = RNG.uniform(0, 2 * np.pi, n); a = np.round(a / .7) * .7 + z * 1.7 + RNG.normal(0, .18, n); return np.stack([x + R * np.cos(a), y + R * np.sin(a), z - R * .12], 1)
