"""what is fixed to the piers: plinths, manhole covers, number plates, drain pipes with clamps, guards and lids, ladders, stair towers, earthquake cables.
Positions: data/pierdet_in.py"""
import math, os, numpy as np
from core import Bag, bar, tube, RNG
import scene, viaduct as VI, street as ST
R = VI.R; PF = VI.PF; PR = VI.PR; PS = VI.PS; V = VI.V; UP = np.array([0, 0, 1.0]); G5 = (.5, .5, .5); D = {}; exec(open(os.path.join(scene.HERE, "data", "pierdet_in.py"), encoding="utf-8").read(), D)
class Fr:
    def __init__(s, n): f = PF[n]; a = math.radians(f["ang"]); s.u = np.array([math.cos(a), math.sin(a), 0]); s.v = np.array([-math.sin(a), math.cos(a), 0]); s.c = np.array([*f["c"], 0.0]); s.h = f["D"] / 2; s.n = n
    def p(s, u, v, z): return s.c + s.u * u + s.v * v + UP * z
    def ground(s, u, v): q = s.p(u, v, 0); a, l = R.inv(q[None, :2]); return ST.gz(float(a[0]), float(l[0]))
def legs(n, z=3.0):
    """u intervals of the legs at height z from the silhouette rings"""
    X = []
    for r in PR[n]["rings"]:
        q = np.array(r, float)
        for a, b in zip(q, np.roll(q, -1, 0)):
            if (a[1] > z) != (b[1] > z): X.append(a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]))
    X = sorted(X); return list(zip(X[::2], X[1::2]))
def frustum(b, m, f, x0, x1, z0, z1, e0, e1, ch=.0):
    """block around a leg: half size grows by e0 at z0 and by e1 at z1"""
    q = lambda e, z: [f.p(x0 - e, -f.h - e, z), f.p(x1 + e, -f.h - e, z), f.p(x1 + e, f.h + e, z), f.p(x0 - e, f.h + e, z)]; P = np.array(q(e0, z0) + q(e1, z1)); W, d = x1 - x0 + 2 * e0, 2 * f.h + 2 * e0; F = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]; uv = []; u = 0
    for w in (W, d, W, d): uv += [(u, z0), (u + w, z0), (u + w, z1), (u, z1)]; u += w
    b.add(m, P, F, np.array(uv + [(0, 0), (W, 0), (W, d), (0, d)]), G5)
def plinths(b):
    for n, T in D["PLINTH"].items():
        f = Fr(n); L = legs(n)
        for (x0, x1), (zt, zb, zf) in zip(L, T):
            e = .25 if n not in ("P6", "P8", "P9") else .20
            if zf: fl = D["FLARE"][n]; frustum(b, "plinth", f, x0, x1, zf, zt - .025, e, e); frustum(b, "plinth", f, x0, x1, zb, zf, e + fl, e)
            else: frustum(b, "plinth", f, x0, x1, zb, zt - .025, e, e)
            frustum(b, "plinth", f, x0, x1, zt - .025, zt, e, e - .025); frustum(b, "rubber", f, x0, x1, zt - .02, zt + .055, .022, .022); frustum(b, "pier", f, x0, x1, zt + .055, zt + .062, .010, .002)
def oval(w, h, k=10):
    """stadium outline, w wide, h high"""
    r = w / 2; a = np.linspace(0, np.pi, k); return np.array([(r * math.cos(t), h / 2 - r + r * math.sin(t)) for t in a] + [(-r * math.cos(t), -h / 2 + r - r * math.sin(t)) for t in a])
def hole(b, n, sd, u, z, kind):
    f = Fr(n); N = f.v * sd; X = f.u; o = f.p(u, sd * f.h, z); q = lambda P, d: o + np.outer(P[:, 0], X) + np.outer(P[:, 1], UP) + N * d
    def plate(m, P, d0, d1): A = np.vstack([q(P, d0), q(P, d1)]); k = len(P); F = [tuple(range(k, 2 * k))] + [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]; F = F if sd < 0 else [t[::-1] for t in F]; b.add(m, A, F, np.full((sum(map(len, F)), 2), .7), G5)
    if kind == "screw":
        plate("pier", oval(.62, .86), .0, .006); a = oval(.55, .79, 5)
        for p in a[::1]: c = o + X * p[0] + UP * p[1]; tube(b, "steel_dark", np.array([c, c + N * .018]), .012, 8, rnd=G5)
        return
    if kind == "frame":
        c = np.array([(x * .47 + sx * .0, y * .66) for x, y, sx in ((-1, -.85, 0), (-.8, -1, 0), (.8, -1, 0), (1, -.85, 0), (1, .85, 0), (.8, 1, 0), (-.8, 1, 0), (-1, .85, 0))])[::-1]; plate("pier", c, 0, .05); o = o + N * .05
        q = lambda P, d: o + np.outer(P[:, 0], X) + np.outer(P[:, 1], UP) + N * d
    plate("rubber", oval(.64, .88), .0, .004); plate("pier" if kind == "frame" else "steel", oval(.60, .84), .0, .014)
    for y in (-.20, .20): c = o - X * .27 * sd + UP * y; bar(b, "steel", c - X * .12 * sd + N * .025, c + X * .13 * sd + N * .025, .05, .022, N=N, rnd=G5); tube(b, "steel", np.array([c - X * .06 * sd + N * .03 - UP * .05, c - X * .06 * sd + N * .03 + UP * .05]), .018, 8, rnd=G5)
    c = o + X * .27 * sd; bar(b, "steel", c - X * .10 * sd + N * .028, c + X * .13 * sd + N * .028, .035, .018, N=N, rnd=G5); tube(b, "galv", np.array([c - UP * .09 + N * .05, c - UP * .09 + N * .075, c + UP * .09 + N * .075, c + UP * .09 + N * .05]), .009, 6, rnd=G5)
NUMZ = dict(P1=(4.20, 4.10), P2=(3.92, 3.99), P3=(3.45, 3.44), P4=(3.71, 3.70), P5=(3.95, 3.95), P6=(3.94, 3.96), P7=(4.50, 4.46), P8=(4.50, 4.13), P9=(4.64, 4.23))      # heights of the numbers on the western / eastern leg, cast from 25 photos on the built piers
def numbers(b):
    for n, L in D["NUM"].items():
        f = Fr(n); lg = legs(n) if n != "P11w" else []
        for (x0, x1), k in zip(lg, L):
            g = D["PLINTH"][n][list(L).index(k)][1] if n in D["PLINTH"] else f.ground((x0 + x1) / 2, f.h + .5)
            if n in NUMZ: zn = {0: NUMZ[n][0], len(L) - 1: NUMZ[n][1]}.get(list(L).index(k), sum(NUMZ[n]) / 2)
            else: zn = g + {"P11": 1.88, "P12": 1.5}.get(n, 3.25)
            for sd in (1, -1):                                                                     # the lateral faces of the leg carry the same plate; the western ones of some piers also the maker's plates
                if n in ("P10", "P11", "P11w", "P12", "P12w"): break
                N = f.u * sd; X = np.cross(UP, N); o = f.p((x1 if sd > 0 else x0) + .002 * sd, 0, zn); b.add("white_film", np.array([o - X * .21 - UP * .055, o + X * .21 - UP * .055, o + X * .21 + UP * .055, o - X * .21 + UP * .055]), [(0, 1, 2, 3)], np.zeros((4, 2)), G5); ST.text(b, "ink", "北西-%04d" % k, o - UP * .035 + N * .002, X, UP, .075, .38, "C")
                if sd * (1 if f.u[0] > 0 else -1) < 0 and x0 == min(q[0] for q in lg) if f.u[0] > 0 else x1 == max(q[1] for q in lg):
                    for cx, cy, w, h in {"P8": ((-.21, -.29, .33, .25), (.42, -.26, .74, .34)), "P9": ((-.21, -.29, .33, .25), (.42, -.26, .74, .34)), "P1": ((.03, .48, .33, .25),), "P2": ((.02, .79, .33, .25), (.0, 1.42, .33, .25), (.0, 2.0, .33, .25)), "P5": ((.02, 1.30, .33, .25),)}.get(n, ()):
                        c = o + X * cx + UP * cy; rg = np.random.default_rng(int(w * 1000)); H_ = lambda x0_, x1_, y_, t_: bar(b, "print_gy", c + X * x0_ + UP * y_ + N * .0012, c + X * x1_ + UP * y_ + N * .0012, t_, .0008, N=N, ch=0, rnd=G5); V_ = lambda x_, y0_, y1_, t_: bar(b, "print_gy", c + X * x_ + UP * y0_ + N * .0012, c + X * x_ + UP * y1_ + N * .0012, t_, .0008, N=N, ch=0, rnd=G5)     # printed straight on the paint: thin frame, rows, dashes of small type
                        rows = max(6, int(h / .036)); ys = np.linspace(-h / 2, h / 2, rows + 1); [H_(-w / 2, w / 2, y_, .0035 if i_ in (0, rows) else .0016) for i_, y_ in enumerate(ys)]; vs = [-w / 2, -w / 2 + .10, w * .22, w / 2] if w > .5 else [-w / 2, w / 2]; [V_(x_, ys[0], ys[-1], .0035 if i_ in (0, len(vs) - 1) else .0016) for i_, x_ in enumerate(vs)]
                        for y_ in (ys[:-1] + ys[1:]) / 2:
                            x_ = -w / 2 + .02
                            while x_ < w / 2 - .05: q_ = float(rg.uniform(.012, .05)); H_(x_, min(x_ + q_, w / 2 - .02), y_, .008); x_ += q_ + float(rg.choice([.007, .012, .05]))
            for sd in (1, -1):
                if n == "P7" and k == L[-1 if f.u[0] < 0 else 0] and (f.v * sd)[1] > 0: continue                       # none on the northern face (frame 1040)
                N = f.v * sd; X = np.cross(UP, N); uc = (x0 + x1) / 2 - .12 * sd; near = [q[2][-1][0] for q in D["PIPE"] + D["PIPED"] if q[0] == n and q[1] == sd and q[2][-1][1] == "g" and abs(q[2][-1][0] - uc) < .42]; uc = near[0] - .47 if near else uc; o = f.p(uc, sd * (f.h + .002), zn); b.add("white_film", np.array([o - X * .21 - UP * .055, o + X * .21 - UP * .055, o + X * .21 + UP * .055, o - X * .21 + UP * .055]), [(0, 1, 2, 3)], np.zeros((4, 2)), G5); ST.text(b, "ink", "北西-%04d" % k, o - UP * .035 + N * .002, X, UP, .075, .38, "C")
def arcpath(P, r=.32, k=5):
    """round the corners of a polyline with quadratic arcs"""
    P = [np.asarray(p, float) for p in P]; out = [P[0]]
    for a, c, e in zip(P[:-2], P[1:-1], P[2:]):
        d0, d1 = a - c, e - c; l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1); q = min(r, l0 * .45, l1 * .45); A, B = c + d0 / l0 * q, c + d1 / l1 * q; out += [(1 - t) ** 2 * A + 2 * t * (1 - t) * c + t * t * B for t in np.linspace(0, 1, k)]
    return np.array(out + [P[-1]])
def clamp(b, c, T, N, r, m="steel"):
    """pipe clamp: band, two bolted ears, stand-off to the face; T along the pipe, N outwards"""
    X = np.cross(T, N); X /= np.linalg.norm(X); tube(b, m, np.array([c - T * .03, c + T * .03]), r + .007, 14, rnd=G5, cap=True); bar(b, m, c - X * (r + .055), c + X * (r + .055), .06, .022, N=N, rnd=G5); bar(b, m, c - N * (r + .02), c - N * (r + .10), .06, .05, N=T, rnd=G5)
    for s in (-1, 1): tube(b, "galv", np.array([c + X * s * (r + .035) - N * .03, c + X * s * (r + .035) + N * .035]), .010, 6, rnd=G5)
def pipes(b):
    top = {n: T for n, T in D["PLINTH"].items()}
    for L, m, r, off, st in ((D["PIPE"], "pipe_beige", .096, .20, 1.05), (D["PIPED"], "pipe_grey", .085, .20, 1.0), (D["CONDUIT"], "steel", .032, .10, 1.2)):
        for n, sd, path in L:
            f = Fr(n); N = f.v * sd; foot = path[-1][1] == "g"; pts = []; lg = legs(n) if n != "P11w" else []
            for u, z in path[:-1] if foot else path: pts.append(f.p(u, sd * (f.h + off), z))
            if foot:
                u = path[-1][0]; g = f.ground(u, sd * (f.h + .75)); T = [t for (x0, x1), t in zip(lg, top.get(n, [])) if x0 - .4 < u < x1 + .4]
                if T: zt, zb, zf = T[0]; e = .25 + D["FLARE"].get(n, 0) * (zf is not None); pts += [f.p(u, sd * (f.h + off), zt + .55), f.p(u, sd * (f.h + .25 + r + .03), zt + .10)] + ([f.p(u, sd * (f.h + .25 + r + .03), zf + .05), f.p(u, sd * (f.h + e + r + .02), g + .25)] if zf else []) + [f.p(u, sd * (f.h + (e if zf else .25) + r + .03 + .02), g + .10), f.p(u, sd * (f.h + e + r + .05), g - .02)]
                else: pts += [f.p(u, sd * (f.h + off), g - .02)]
            A = arcpath(pts, .30 if r > .05 else .12); tube(b, m, A, r, 18 if r > .05 else 10, rnd=G5); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
            for q in np.arange(.5, s[-1] - .3, st):
                i = min(np.searchsorted(s, q, "right") - 1, len(A) - 2); t = (A[i + 1] - A[i]) / (s[i + 1] - s[i] + 1e-9)
                if s[i + 1] - s[i] > .5: c = A[i] + t * (q - s[i]); (clamp(b, c, t, N, r, m if r > .05 else "steel") if abs((c - f.c) @ f.v * sd - f.h - off) < .03 or r > .05 else None)
            if r > .05:            # sockets on the long straight parts
                for q in np.arange(2.0, s[-1] - 1, 3.9): i = min(np.searchsorted(s, q, "right") - 1, len(A) - 2); t = (A[i + 1] - A[i]) / (s[i + 1] - s[i] + 1e-9); c = A[i] + t * (q - s[i]); tube(b, m, np.array([c - t * .06, c + t * .06]), r + .012, 18, rnd=G5)
            if foot and r > .05 and m == "pipe_beige" or n == "P5" and sd < 0 and path[-1][0] > -14.6 and foot:
                e = .25 + D["FLARE"].get(n, 0) + r + .30; c = f.p(u, sd * (f.h + e), g); X = f.u; h = .58; w = .36; k = .10; G = arcpath([c - X * w - UP * .05, c - X * w + UP * h, c + X * w + UP * h, c + X * w - UP * .05], .14, 6); tube(b, "guard_grey", G, .030, 12, rnd=G5); [bar(b, "conc", c + X * s * w - UP * .05, c + X * s * w + UP * .012, .26, .26, N=X, rnd=G5) for s in (-1, 1)]
                c = f.p(u, sd * (f.h + e + .52), f.ground(u, sd * (f.h + e + .52))); bar(b, "conc", c - X * .38 + UP * .002, c + X * .38 + UP * .002, .82, .02, N=UP, ch=.002, rnd=G5); bar(b, "lid_sq", c - X * .29 + UP * .008, c + X * .29 + UP * .008, .64, .02, N=UP, ch=.002, rnd=G5); bar(b, "rubber", c - X * .10 + UP * .019, c + X * .10 + UP * .019, .035, .003, N=UP, ch=.0005, rnd=G5)
    # round column P11w: pipe on the curved face
    f = Fr("P11w"); a = math.radians(28); q = lambda r, z: f.p(1.08 + r * math.sin(a), -r * math.cos(a), z); g = f.ground(1.6, -1.8); A = arcpath([f.p(-4.7, -1.45, 10.2), f.p(-4.7, -1.45, 9.35), f.p(-4.3, -1.45, 9.15), f.p(.8, -1.45, 8.75), q(1.43, 8.3), q(1.43, .95 + g * 0), q(1.75, .62), q(1.75, g)], .3); tube(b, "steel_col", A, .096, 18, rnd=G5)
    for z in np.arange(1.6, 8, 1.05): clamp(b, q(1.43, z), UP, np.array([*(q(2, 0) - q(1, 0))[:2], 0]), .096, "steel_col")
def ladder(b, n, sd, u, z0, z1, cage=True, w=.20):
    f = Fr(n); N = f.v * sd; o = lambda x, d, z: f.p(u + x, sd * (f.h + d), z)
    for s in (-1, 1): bar(b, "steel_dark", o(s * w, .20, z0), o(s * w, .20, z1), .055, .010, N=f.u, ch=.001, rnd=G5)
    for z in np.arange(z0 + .15, z1, .30): tube(b, "steel_dark", np.array([o(-w, .20, z), o(w, .20, z)]), .010, 6, rnd=G5)
    for z in np.arange(z0 + .3, z1, 1.5): [bar(b, "steel_dark", o(s * w, .0, z), o(s * w, .22, z), .06, .010, N=UP, ch=.001, rnd=G5) for s in (-1, 1)]
    if cage:
        a = np.linspace(-.18, np.pi + .18, 13); H = lambda z: np.array([o(.36 * math.cos(t), .30 + .52 * max(0, math.sin(t)), z) for t in a])
        zz = np.arange(z0 + .35, z1, .75)
        for z in zz: tube(b, "steel_dark", H(z), .013, 5, rnd=G5)
        for i in (2, 4, 6, 8, 10): tube(b, "steel_dark", np.array([H(zz[0])[i], H(zz[-1])[i]]), .011, 5, rnd=G5)
def cables(b):
    """earthquake restraint: bracket on the pier beam, black cable with sleeves, box under the bottom flange 4.5 m from the pier"""
    for n, sd, g, o, z in D["CABLE"]:
        f = Fr(n); s0 = PS[n]; s = s0 - sd * 4.6 - .0; low = {"A_l1": ("A_bot", 0), "A_r1": ("A_bot", .15), "B_w1": ("B_bot", 0), "B_wr": ("B_bot", .2), "M_w3": ("B_bot", .2), "M_w4": ("B_bot", .3), "C_w1": ("C_bot", 0)}[g]; fair = n == "P6" and sd < 0
        lat = float(V[g](min(s, s0) if fair else s)) + o; zb = float((V["G_bot"] if g[0] == "A" else V["F_bot"])(s)) + .10 if fair else float(V[low[0]](s)) + low[1]; q = R.P(s, lat); B = np.array([*q, zb]); lt0 = float(V[g](s0)) + o; p = R.P(s0, lt0) - np.array(PF[n]["c"]); u = float(p @ f.u[:2]); A = f.p(u, sd * (f.h + .30), z); T = R.tang(s); T = np.array([T[0], T[1], 0]); E = np.array([-T[1], T[0], 0]); N = f.v * sd
        for x in (-.13, .13): bar(b, "steel", f.p(u + x, sd * f.h, z), f.p(u + x, sd * (f.h + .42), z), .34, .022, N=f.u, ch=.002, rnd=G5)
        bar(b, "steel", f.p(u, sd * (f.h + .012), z - .28), f.p(u, sd * (f.h + .012), z + .28), .46, .024, N=N, ch=.003, rnd=G5); bar(b, "steel", f.p(u - .16, sd * (f.h + .33), z), f.p(u + .16, sd * (f.h + .33), z), .22, .04, N=N, ch=.003, rnd=G5)
        k = .30 if not fair else -.10; C = B - UP * k; d = -T * sd; W = .17
        for x in (-W, W): Q = np.array([C + E * x + d * a + UP * h for a, h in ((-.30, .30 if not fair else .1), (-.30, .02), (-.16, -.14), (.30, -.14), (.42, .02), (.42, .30 if not fair else .1))]); O = E * .011; b.add("steel", np.vstack([Q - O, Q + O]), [tuple(range(6)), tuple(range(11, 5, -1))] + [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i)[::-1] for i in range(6)], np.full((36, 2), .7), G5)
        bar(b, "steel", C - E * W + d * -.12, C + E * W + d * -.12, .26, .03, N=d, ch=.002, rnd=G5); bar(b, "steel", C - E * W + d * .13 - UP * .14, C + E * W + d * .13 - UP * .14, .45, .016, N=UP, ch=.002, rnd=G5)
        if fair:
            Z = float((V["G_bot"] if g[0] == "A" else V["F_bot"])(s)) - .004; b.add("void", np.array([[*R.P(s + a, lat + c), Z] for a, c in ((-1.0, -.45), (1.0, -.45), (1.0, .45), (-1.0, .45))]), [(0, 1, 2, 3)], np.zeros((4, 2)), G5)
        P0, P1 = A + N * .05, C + d * -.10; t = np.linspace(0, 1, 9)[:, None]; P = P0 + (P1 - P0) * t - UP * .10 * 4 * t * (1 - t); tube(b, "black_plastic", P, .034, 10, rnd=G5); [tube(b, "black_plastic", np.array([e0, e0 + (e1 - e0) / np.linalg.norm(e1 - e0) * .45]), [.060, .040], 10, rnd=G5) for e0, e1 in ((P0, P1), (P1, P0))]
def tower(b, n, x0, x1, v0, v1, z0, z1, openside, door, foot=True):
    """steel stair tower on the south face (v < 0) of a leg: posts, ring beams, vertical louvre bars, zigzag stairs, mesh at the foot; openside = sign of u without louvres"""
    f = Fr(n); p = lambda x, v, z: f.p(x, -v, z); m = "tower"; h = 2.02; nz = int((z1 - z0) / h); ZL = z0 + np.arange(nz + 1) * h; z1 = ZL[-1] + 1.3
    for x in (x0, x1):
        for v in (v0, (v0 + v1) / 2, v1): bar(b, m, p(x, v, z0 - .3), p(x, v, z1), .20, .20, N=f.u, ch=.012, rnd=G5)
    for z in list(ZL[1:]) + [z1 - .12]:
        for x in (x0, x1): bar(b, m, p(x, v0, z - .12), p(x, v1, z - .12), .20, .11, N=f.u, ch=.004, rnd=G5)
        for v in (v0, v1): bar(b, m, p(x0, v, z - .12), p(x1, v, z - .12), .20, .11, N=f.v, ch=.004, rnd=G5)
    # louvre bars outside of the posts, fixed to the ring beams with bolts
    def lv(P, Q, out):
        L = np.linalg.norm(Q - P); d = (Q - P) / L; k = int(L / .165); 
        for i in range(k + 1): c = P + d * (L - k * .165) / 2 + d * .165 * i + out * .16; bar(b, m, c, c + UP * (z1 - z0 - .10), .042, .055, N=out, ch=.004, seg=9, rnd=G5)
        for z in ZL[1:]: bar(b, m, P + out * .125 + UP * (z - z0 - .30), Q + out * .125 + UP * (z - z0 - .30), .075, .02, N=out, ch=.002, rnd=G5); bar(b, m, P + out * .125 + UP * (z - z0 - .30 + 1.0), Q + out * .125 + UP * (z - z0 + .70), .075, .02, N=out, ch=.002, rnd=G5)
    xo = x0 if openside > 0 else x1; lv(p(x0, v0, z0 + .10), p(x0, v1, z0 + .10), -f.u); lv(p(x1, v0, z0 + .10), p(x1, v1, z0 + .10), f.u); lv(p(x0, v1, z0 + .10), p(x1, v1, z0 + .10), -f.v)
    if foot:
        A, B = (p(xo, v0 + .1, z0 + .1), p(xo, v1, z0 + .1)); o = f.u * (-1 if openside > 0 else 1) * .225; L = np.linalg.norm(B - A); b.add("net_stair", np.array([A + o, B + o, B + o + UP * 2.2, A + o + UP * 2.2]), [(0, 1, 2, 3)], np.array([(0, 0), (L, 0), (L, 2.2), (0, 2.2)]), G5); [bar(b, m, A + o + (B - A) * k, A + o + (B - A) * k + UP * 2.2, .05, .05, N=f.u, rnd=G5) for k in (0, .33, .66, 1)]; [bar(b, m, A + o + UP * z, B + o + UP * z, .05, .05, N=f.u, rnd=G5) for z in (0.02, 2.2)]
    xm = (x0 + x1) / 2; W = (x1 - x0) / 2 - .16; a, e = v0 + 1.05, v1 - 1.05
    for i in range(nz):
        x = (x0 + .12 + W / 2) if i % 2 == 0 else (x1 - .12 - W / 2); va, ve = (a, e) if i % 2 == 0 else (e, a); za, ze = ZL[i], ZL[i + 1]; S = p(x, va, za); T = p(x, ve, ze)
        for s in (-1, 1): bar(b, m, S + f.u * s * W / 2 - UP * .08, T + f.u * s * W / 2 - UP * .08, .24, .012, N=f.u, ch=.001, rnd=G5)
        k = 10
        for j in range(1, k): c = S + (T - S) * j / k; bar(b, "stair_tread", c - f.u * W / 2, c + f.u * W / 2, .27, .03, N=UP, ch=.002, rnd=G5)
        for s in (-1, 1):
            for hh in (1.05, .55): tube(b, m, np.array([S + f.u * s * W / 2 + UP * hh, T + f.u * s * W / 2 + UP * hh]), .019, 8, rnd=G5)
            for j in range(0, 5): c = S + (T - S) * j / 4 + f.u * s * W / 2; bar(b, m, c - UP * .05, c + UP * 1.05, .035, .035, N=f.u, rnd=G5)
        vl0, vl1 = (e, v1 - .1) if i % 2 == 0 else (v0 + .1, a); c0, c1 = p(xm, vl0, ze - .02), p(xm, vl1, ze - .02); bar(b, "stair_tread", c0, c1, x1 - x0 - .15, .05, N=UP, ch=.002, rnd=G5); vo = v1 - .12 if i % 2 == 0 else v0 + .12
        for hh in (1.05, .55): tube(b, m, np.array([p(x0 + .12, vo, ze + hh), p(x1 - .12, vo, ze + hh)]), .019, 8, rnd=G5)
    return z1
def overhang(b):
    """slanted louvred soffit under the upper shaft of the tower at P0, which stands 1.25 m further out"""
    f = Fr("P0"); p = lambda x, v, z: f.p(x, -v, z)
    for v in (1.68, 6.72): bar(b, "tower", p(11.62, v, 10.6), p(12.85, v, 13.0), .20, .11, N=f.v, ch=.004, rnd=G5); bar(b, "tower", p(9.2, v, 13.12), p(12.85, v, 13.12), .24, .14, N=f.v, ch=.004, rnd=G5)
    for k in np.linspace(0, 1, 16): bar(b, "tower", p(11.62 + 1.23 * k, 1.6, 10.6 + 2.4 * k), p(11.62 + 1.23 * k, 6.9, 10.6 + 2.4 * k), .10, .045, N=UP, ch=.003, rnd=G5)
def build():
    b = Bag("pd"); plinths(b); [hole(b, *h) for h in D["HOLE"]]; numbers(b); pipes(b); [ladder(b, *l) for l in D["LADDER"]]; cables(b)
    tower(b, "P0", 9.2, 11.5, 1.68, 6.72, 1.0, 13.4, -1, None); tower(b, "P0", 10.35, 12.75, 1.68, 6.72, 13.2, 19.4, -1, None, False); overhang(b); tower(b, "P1", -13.03, -10.85, 1.68, 6.9, .1, 22.2, 1, None)
    scene.emit(b, "pierdet"); return b
