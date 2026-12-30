"""Wall and fitting kit.  A wall = (axis, at, s): axis 'x' = plane x = at (a runs along y), 'y' = plane y = at (a runs along x); offsets o are measured from the plane towards side s.
A fitting (sliding door, shoji, fusuma, sash) = frame + rows from the bottom to the top; what lies between the rows becomes rails.  Rows and bars are read from the rectified photos (plane_rect.py).
The functions at the end (fusuma, shoji_a, sarasa, itado ...) are the doors of ONE house, as examples of how such a description reads: measure your own rows.
materials: names only; the caller defines them (demo.py has plain ones)."""
import numpy as np
from shapes import *
import core
def rnd3(): return core.RNG.random(3)
def wb(b, mat, W, a0, a1, z0, z1, o0, o1, ch=.003, rnd=None):
    ax, at, s = W; p, q = sorted((at + s * o0, at + s * o1)); a0, a1 = sorted((a0, a1)); (box(b, mat, p, q, a0, a1, z0, z1, ch, rnd) if ax == "x" else box(b, mat, a0, a1, p, q, z0, z1, ch, rnd))
def wp(W, a, z, o=0.0): ax, at, s = W; return np.array([at + s * o, a, z]) if ax == "x" else np.array([a, at + s * o, z])
def wn(W): return np.array([W[2], 0, 0.]) if W[0] == "x" else np.array([0, W[2], 0.])
def wa(W): return np.array([0, 1., 0]) if W[0] == "x" else np.array([1., 0, 0])
def flip(W): return (W[0], W[1], -W[2])
def wq(b, mat, W, a0, a1, z0, z1, o, rnd=None):
    P = [wp(W, a, z, o) for a, z in ((a0, z0), (a1, z0), (a1, z1), (a0, z1))]; n = np.cross(P[1] - P[0], P[3] - P[0]); k = n @ wn(W) > 0; quad(b, mat, P if k else P[::-1], uv=[(a0, z0), (a1, z0), (a1, z1), (a0, z1)] if k else [(a0, z1), (a1, z1), (a1, z0), (a0, z0)], rnd=rnd)
def wpoly(b, mat, W, pts, t, o=0.0, rnd=None, bevel=0.0): extrude(b, mat, pts, wp(W, 0, 0, o), wa(W), Z, t, rnd=rnd, bevel=bevel)
def rrect(a0, a1, z0, z1, r, n=4):
    P = []
    for ca, cz, t0 in ((a1 - r, z0 + r, -90), (a1 - r, z1 - r, 0), (a0 + r, z1 - r, 90), (a0 + r, z0 + r, 180)): P += arc(ca, cz, r, t0, t0 + 90, n)
    return P
def ring(b, mat, W, a0, a1, z0, z1, r, o0, o1, w=.012, n=4):
    """frame with rounded inner corners, w wide outside the opening"""
    I, O = np.array(rrect(a0, a1, z0, z1, r, n)), np.array(rrect(a0 - w, a1 + w, z0 - w, z1 + w, max(r * .25, .002), n)); m = len(I)
    for o in (o0, o1):
        A, B = np.array([wp(W, *p, o) for p in I]), np.array([wp(W, *p, o) for p in O]); F = [(k, (k + 1) % m, m + (k + 1) % m, m + k) for k in range(m)]; out = (1 if o == max(o0, o1) else -1) * wn(W); nrm = np.cross(A[1] - A[0], B[0] - A[0]); F = F if nrm @ out > 0 else [f[::-1] for f in F]; b.add(mat, np.vstack([A, B]), F, np.vstack([I, O]))
    for Q, sg in ((I, 1), (O, -1)):
        A, B = np.array([wp(W, *p, o0) for p in Q]), np.array([wp(W, *p, o1) for p in Q]); c = A.mean(0); F = [(k, (k + 1) % m, m + (k + 1) % m, m + k) for k in range(m)]; nrm = np.cross(A[1] - A[0], B[0] - A[0]); F = F if (nrm @ (c - A[0])) * sg > 0 else [f[::-1] for f in F]; b.add(mat, np.vstack([A, B]), F, np.vstack([Q, Q]))
# ---------------------------------------------------------------- partition pieces
class Wall:
    """partition of thickness t: posts and rails stand proud of the plaster (shinkabe); neg / pos = plaster on the - and + side of the axis"""
    def __init__(s, b, ax, at, wood="tim", neg="plw", pos="plw", t=.105, rec=.016, woodn=None): s.b, s.ax, s.at, s.wood, s.neg, s.pos, s.t, s.rec, s.woodn = b, ax, at, wood, neg, pos, t, rec, woodn; s.W = (ax, at, 1)
    def _two(s, a0, a1, z0, z1, h, mat, o=0.0, ch=.003):
        if s.woodn and not mat: wb(s.b, s.woodn, s.W, a0, a1, z0, z1, o - h, o - .001, ch); wb(s.b, s.wood, s.W, a0, a1, z0, z1, o, o + h, ch)
        else: wb(s.b, mat or s.wood, s.W, a0, a1, z0, z1, o - h, o + h, ch)
    def post(s, a, z0, z1, w=.105, t=None, mat=None): s._two(a - w / 2, a + w / 2, z0, z1, (t or s.t) / 2, mat, 0.0, .004)
    def rail(s, a0, a1, z0, z1, t=None, mat=None, o=0.0): s._two(a0, a1, z0, z1, (t or s.t) / 2, mat, o)
    def face(s, sg, mat, a0, a1, z0, z1, d, t=.02): """board on one side (sg = +1 / -1), its face d away from the axis"""; wb(s.b, mat, s.W, a0, a1, z0, z1, sg * (d - t), sg * d, .002)
    def fill(s, a0, a1, z0, z1, neg=None, pos=None):
        h = s.t / 2 - s.rec
        for m, sg in ((neg or s.neg, -1), (pos or s.pos, 1)):
            if m: wb(s.b, m, s.W, a0, a1, z0, z1, 0, sg * h, .0005)
    def wains(s, sg, a0, a1, z0, z1, n=2, mat="wains", rail=None, rh=.055, sw=.055, d=None):
        """panelled dado: thin boards between stiles, a rail on top"""
        d = d if d is not None else s.t / 2 - .012; r = rail or s.wood; W = s.W if sg > 0 else flip(s.W); c = np.linspace(a0, a1, n + 1); [uprights(s.b, mat, W, u, v, z0, z1 - rh, d, d + .012, .42) for u, v in zip(c[:-1], c[1:])]; s.face(sg, r, a0, a1, z1 - rh, z1, d + .024, .03)
        for k in range(1, n): a = a0 + (a1 - a0) * k / n; s.face(sg, r, a - sw / 2, a + sw / 2, z0, z1 - rh, d + .019, .022)
def nageshi(b, W, a0, a1, z0=1.775, z1=1.935, d=.0525, t=.022, mat="tim"):
    """lintel board on the face of the wall: bevelled top"""
    e = W[2]; P = np.array([(0, z0), (t, z0), (t, z1 - .012), (t * .55, z1), (0, z1)]); ax = wa(W); L = a1 - a0; m = len(P); A = np.array([wp(W, a0, z, d + o) for o, z in P]); B = np.array([wp(W, a1, z, d + o) for o, z in P]); V = np.vstack([A, B]); r = rnd3(); F, U = [], []; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]
    for k in range(m):
        j = (k + 1) % m; f = [k, j, m + j, m + k]; u = [(0, c[k]), (0, c[k + 1]), (L, c[k + 1]), (L, c[k])]; F.append(f); U += u
    n0 = np.cross(V[F[1][1]] - V[F[1][0]], V[F[1][3]] - V[F[1][0]]) @ wn(W)
    if n0 < 0: F = [f[::-1] for f in F]; U = sum([U[4 * k:4 * k + 4][::-1] for k in range(m)], [])
    b.add(mat, V, F, np.array(U), r); b.add(mat, V, [list(range(m)) if n0 < 0 else list(range(m))[::-1], [m + k for k in range(m)][::-1] if n0 < 0 else [m + k for k in range(m)]], np.vstack([P, P]), r, (1, 0, 0))
# ---------------------------------------------------------------- fittings
def lattice_bars(b, W, a0, a1, z0, z1, va, hz, o, mat="kumi", w=.0075, d=.010, face=1, glue=0.0):
    """bars of a shoji; glue = distance to the paper behind: there the bars show through from the back as tan lines"""
    r = rnd3()
    if glue:
        p = o - face * (glue + .0003); B = (W[0], W[1], -W[2] * face); q = -face * p                      # plane seen from the back of the paper, offsets towards the viewer
        for a in va: wq(b, "paper_ln", B, a - w * .55, a + w * .55, z0, z1, q, r)
        for z in hz: wq(b, "paper_ln", B, a0, a1, z - w * .55, z + w * .55, q + .0001, r)
    for a in va: wb(b, mat, W, a - w / 2, a + w / 2, z0, z1, o, o + face * d, .001, r)
    for z in hz: wb(b, mat, W, a0, a1, z - w / 2, z + w / 2, o + face * .0006, o + face * (d - .0014), .001, r)
def pull_fl(b, W, a, z, o, r=.0455):
    """round finger pull of the big fusuma: bronze dish with a beaded lip and a rim of small pierced petals"""
    n = wn(W); c = wp(W, a, z, o); lathe(b, "pull_br", c, [(0, .0004), (r * .60, .0004), (r * .655, .0010), (r * .69, .0042), (r * .73, .0052), (r * .77, .0040), (r * .79, .0014)], 40, axis=n); A = wa(W); k = 20; t = np.linspace(0, 2 * np.pi, 9); disc(b, "pull_sh", wp(W, a, z, o + .0006), n, r * .615, .0002, 30)
    for i in range(k): q = 2 * np.pi * (i + .5) / k; ca, cz = a + r * .872 * np.cos(q), z + r * .872 * np.sin(q); e = np.array([np.cos(q), np.sin(q)]); s_ = np.array([-e[1], e[0]]); tube(b, "pull_br", [wp(W, ca + r * (.125 * np.cos(u) * e[0] + .118 * np.sin(u) * s_[0]), cz + r * (.125 * np.cos(u) * e[1] + .118 * np.sin(u) * s_[1]), o + .0016) for u in t], .00125, 5, cap=False)
def pull(b, W, a, z, o, r=.026, mat="iron_dk", sq=False):
    if sq: k = .0045; [wb(b, mat, W, *q, o - .001, o + .0032, .001) for q in ((a - r, a + r, z - r, z - r + k), (a - r, a + r, z + r - k, z + r), (a - r, a - r + k, z - r, z + r), (a + r - k, a + r, z - r, z + r))]; wb(b, "pull_in", W, a - r + k * .5, a + r - k * .5, z - r + k * .5, z + r - k * .5, o - .001, o + .0006, .0002); wb(b, "black_in", W, a - r * .42, a + r * .42, z - r * .42, z + r * .42, o, o + .0009, .0003); return
    n = wn(W); c = wp(W, a, z, o); lathe(b, mat, c, [(r * .72, -.001), (r * .74, .0015), (r * .9, .003), (r, .0025), (r, 0)], 20, axis=n); disc(b, "black_in", c, n, r * .73, .0008, 18)
def upright(b, mat, W, a0, a1, z0, z1, o0, o1, rnd=None, front=None):
    """thin panel with the grain running upwards"""
    r = rnd3() if rnd is None else rnd; A = wa(W); n = wn(W)
    for o, k in ((o1, 1), (o0, -1)):
        V = np.array([wp(W, a0, z0, o), wp(W, a1, z0, o), wp(W, a1, z1, o), wp(W, a0, z1, o)]); c = np.cross(V[1] - V[0], V[2] - V[0]) @ n * k; b.add(front if front and k > 0 else mat, V, [[0, 1, 2, 3] if c > 0 else [3, 2, 1, 0]], np.array([(z0, -(a1 - a0) / 2), (z0, (a1 - a0) / 2), (z1, (a1 - a0) / 2), (z1, -(a1 - a0) / 2)]), r)
def uprights(b, mat, W, a0, a1, z0, z1, o0, o1, w=.31):
    """panel glued up from two or three wide boards, figure upwards"""
    n = max(1, round((a1 - a0) / w)); c = np.linspace(a0, a1, n + 1); c[1:-1] += core.RNG.normal(0, .03, n - 1); [upright(b, mat, W, u, v, z0, z1, o0, o1) for u, v in zip(c[:-1], c[1:])]
def door(b, W, a0, a1, rows, o=0.0, z0=.005, z1=1.765, fr="lacq", stile=.042, top=.042, bot=.05, th=.030, face=1, kumi="kumi", edge=None):
    """rows: (z0, z1, kind, ...).  kinds: board mat | paper mat | shoji nx nz | bars pitch hz [pane (a, w, z0, z1)] | frost n [mullion mat] | slats pitch dark-rails | glass va hz | itado battens pane"""
    h = th / 2; R = lambda *k, **q: wb(b, *k, **q); r = rnd3(); al, ar = a0 + stile, a1 - stile
    R(fr, W, a0, al, z0, z1, o - h, o + h, .002, rnd=r); R(fr, W, ar, a1, z0, z1, o - h, o + h, .002, rnd=r); zz = z0; rows = sorted(rows, key=lambda q: q[0])
    for q in rows + [(z1, z1, None)]:
        if q[0] - zz > .004: R(fr, W, al, ar, zz, q[0], o - h + .0015, o + h - .0015, .002, rnd=r)
        zz = q[1]
    for q in rows:
        y0, y1, k = q[:3]; q = q[3:]
        if k == "shoji" or k == "bars":                                                                      # slim inner frame that holds the bars
            e = .0095 if k == "shoji" else .0105 if q[0] < .04 else .0060; fs = (1, -1) if face == 0 else (face,)
            for fc in fs: p0, p1 = o - fc * .0050, o + fc * .0052; [R(kumi, W, *g, min(p0, p1), max(p0, p1), .0012, rnd=r) for g in ((al - .001, al + e, y0, y1), (ar - e, ar + .001, y0, y1), (al + e, ar - e, y0 - .001, y0 + e), (al + e, ar - e, y1 - e, y1 + .001))]
        if k == "board": uprights(b, q[0] if q else "keyaki", W, al - .003, ar + .003, y0 - .003, y1 + .003, o - .004, o + .004)
        elif k == "paper": R(q[0] if q else "fusuma", W, al - .003, ar + .003, y0 - .003, y1 + .003, o - h + .005, o + h - .005, .0005)
        elif k == "shoji":
            nx, nz = q[:2]; wq(b, "paper", W, al, ar, y0, y1, o - face * .006); lattice_bars(b, W, al, ar, y0, y1, [al + (ar - al) * i / nx for i in range(1, nx)], [y0 + (y1 - y0) * i / nz for i in range(1, nz)], o - face * .005, kumi, q[2] if len(q) > 2 else .0075, face=face, glue=.001)
        elif k == "bars" and face == 0:
            p, hz = q[:2]; n = max(2, round((ar - al) / p)); wq(b, "paper", W, al, ar, y0, y1, o); [lattice_bars(b, W, al, ar, y0, y1, [al + (ar - al) * i / n for i in range(1, n)], hz, o + fc * .001, kumi, .0040 if p < .0445 else .0044 if .05 < p < .06 else .006, face=fc) for fc in (1, -1)]
        elif k == "bars":
            p, hz = q[:2]; n = max(2, round((ar - al) / p)); va = [al + (ar - al) * i / n for i in range(1, n)]; pn = q[2] if len(q) > 2 else None
            if pn:
                pa, pw, p0, p1, gl = pn; pa = a0 + (a1 - a0) * pa; l, m = pa - pw / 2, pa + pw / 2
                for (u0, u1, v0, v1) in ((al, l, y0, y1), (m, ar, y0, y1), (l, m, y0, p0), (l, m, p1, y1)):
                    wq(b, "paper", W, u0, u1, v0, v1, o - face * .006); lattice_bars(b, W, u0, u1, v0, v1, [a for a in va if u0 < a < u1], [z for z in hz if v0 < z < v1], o - face * .005, kumi, .0040 if p < .0445 else .0044 if .05 < p < .06 else .006, face=face, glue=.001)
                for u0, u1, v0, v1 in ((l, l + .018, p0, p1), (m - .018, m, p0, p1), (l, m, p0, p0 + .018), (l, m, p1 - .018, p1)): R(fr, W, u0, u1, v0, v1, o - h * .7, o + h * .7, .002, rnd=r)
                for u in (l - .007, m + .007): R("kumi_or", W, u - .006, u + .006, p0, p1, o - face * .004, o + face * h * .5, .001)
                R(gl, W, l + .018, m - .018, p0 + .018, p1 - .018, o - .0015, o + .0015, .0003)
            else: wq(b, "paper", W, al, ar, y0, y1, o - face * .006); lattice_bars(b, W, al, ar, y0, y1, va, hz, o - face * .005, kumi, .0040 if p < .0445 else .0044 if .05 < p < .06 else .006, face=face, glue=.001)
        elif k in ("frost", "frostless"):
            n = q[0]; mm = q[1] if len(q) > 1 else fr; mw = .022 if mm == fr else .012; k == "frost" and R(q[2] if len(q) > 2 else "frost", W, al, ar, y0, y1, o - .0015, o + .0015, .0003)
            for i in range(1, n): a = al + (ar - al) * i / n; R(mm, W, a - mw / 2, a + mw / 2, y0, y1, o - h * .7, o + h * .7, .002)
            if mm != fr:
                for u0, u1, v0, v1 in ((al, al + .012, y0, y1), (ar - .012, ar, y0, y1), (al, ar, y0, y0 + .012), (al, ar, y1 - .012, y1)): R(mm, W, u0, u1, v0, v1, o - h * .6, o + h * .6, .001)
            else:
                for i in range(n):
                    u0, u1 = al + (ar - al) * i / n + (mw / 2 if i else 0), al + (ar - al) * (i + 1) / n - (mw / 2 if i < n - 1 else 0)
                    ring(b, fr, W, u0 + .003, u1 - .003, y0 + .003, y1 - .003, .016, o - h * .5, o + h * .5, .004)
        elif k == "slats":
            p, dk = q; n = max(3, round((ar - al) / p)); c = rnd3()
            R("slat_red2", W, al, ar, y0, y1, o - .003, o + .003, .0005)
            for sgn in (-1, 1):
                for i in range(n): a = al + (ar - al) * (i + .5) / n; tube(b, "slat_red", [wp(W, a, y0, o + sgn * .0068), wp(W, a, y1, o + sgn * .0068)], p * .235, 12, c, cap=False)
                for z in dk: R("slat_dk", W, al, ar, z - .016, z + .016, o + sgn * .003, o + sgn * .0052, .001)
        elif k == "glass":
            va, hz = q[:2]; bm = q[2] if len(q) > 2 else fr; bw = q[3] if len(q) > 3 else .018; R("glass_cl", W, al, ar, y0, y1, o - .0012, o + .0012, .0003)
            for a in va: a = al + (ar - al) * a; R(bm, W, a - bw / 2, a + bw / 2, y0, y1, o - h * .75, o + h * .75, .002)
            for z in hz: R(bm, W, al, ar, z - bw / 2, z + bw / 2, o - h * .7, o + h * .7, .002)
        elif k == "itado":
            bt, pn = q; zs = [y0] + [b_ for b_ in bt] + [y1]
            l, m, p0, p1 = pn; l, m = a0 + (a1 - a0) * l, a0 + (a1 - a0) * m; cs = sorted([al - .003, ar + .003, l, m] + [al + (ar - al) * core.RNG.uniform(.28, .36)] * (l - al > .4)); rs = [rnd3() for _ in cs]
            for i, (u, v) in enumerate(zip(cs[:-1], cs[1:])):                                                       # upright boards, the figure runs through behind the battens
                for (s0, s1) in (((y0, p0), (p1, y1)) if u >= l - 1e-6 and v <= m + 1e-6 else ((y0, y1),)): upright(b, "keyaki", W, u, v, s0, s1, o - .006, o + .006, rs[i], front="keyaki_dk")
            for sgn in (-1, 1):
                for z in bt:
                    for u0, u1 in ([(al, l), (m, ar)] if p0 < z < p1 else [(al, ar)]): R(fr, W, u0, u1, z - .008, z + .008, o + sgn * .005, o + sgn * .015, .002)
            for u0, u1, v0, v1 in ((l, l + .022, p0, p1), (m - .022, m, p0, p1), (l, m, p0, p0 + .022), (l, m, p1 - .022, p1)): R(fr, W, u0, u1, v0, v1, o - h, o + h, .002)
            R("frost", W, l + .02, m - .02, p0 + .02, p1 - .02, o - .0085, o + .0085, .0003); [rcorners(b, W if sg_ > 0 else flip(W), l + .022, m - .022, p0 + .022, p1 - .022, sg_ * o + .0088, .017, fr) for sg_ in (1, -1)]
# ---- the kinds of doors of this house (z of the rows as read)
def fusuma(b, W, a0, a1, o=0.0, z1=1.765, z0=.005, pulls=None, zp=.82, fr="lacq", sq=False, stile=.034, mat="fusuma", tr=.034, br=.036, petal=False):
    door(b, W, a0, a1, [(z0 + br, z1 - tr, "paper", mat)], o, z0, z1, fr, stile, th=.026); PL = pull_fl if petal else lambda *q: pull(*q, sq=sq)
    for a in (pulls or []): PL(b, W, a, zp, o + .0085); PL(b, flip(W), a, zp, -o + .0085)
def fus_window(b, W, a0, a1, o=0.0, face=1):
    """fusuma with a lattice window: slender bars, between them short stouter ones, on both faces"""
    door(b, W, a0, a1, [(.06, .605, "paper", "fusuma"), (.645, 1.145, "none"), (1.205, 1.725, "paper", "fusuma")], o, stile=.042); al, ar = a0 + .042, a1 - .042; n = 13; p = (ar - al) / n; wq(b, "paper", W, al, ar, .645, 1.145, o)
    for fc in (1, -1):
        lattice_bars(b, W, al, ar, .645, 1.145, [al + p * i for i in range(1, n)], [.785, .99], o + fc * .001, "kumi_or", .006, .009, fc); r = rnd3()
        for i in range(n): a = al + p * (i + .5); wb(b, "kumi_bn", W, a - .0045, a + .0045, .725, 1.045, o + fc * .0015, o + fc * .0115, .001, r)
    ring(b, "lacq", W, a0 + .044, a1 - .044, .647, 1.143, .022, o - .012, o + .012, .004)
def rcorners(b, W, a0, a1, z0, z1, o, r=.024, mat="lacq"):
    """fillets that round the corners of a papered field"""
    for ca, cz, sa, sz in ((a0, z0, 1, 1), (a1, z0, -1, 1), (a0, z1, 1, -1), (a1, z1, -1, -1)):
        t = np.linspace(0, np.pi / 2, 7); wpoly(b, mat, W, [(ca, cz)] + [(ca + sa * r * (1 - np.cos(q)), cz + sz * r * (1 - np.sin(q))) for q in t[::-1]], .0035, o)
def shoji_a(b, W, a0, a1, o=0.0, face=1):
    """engawa shoji: paper lattice, a glass pane in the middle band with small sliding shoji behind, board at the foot"""
    al, ar = a0 + .036, a1 - .036; w = ar - al; l, m = al + w * .240, ar - w * .240; Z0, Z1 = .610, 1.071; HZ = [.726, .841, .953]; door(b, W, a0, a1, [(.066, .276, "board", "bd_or"), (.347, .582, "shoji", 4, 2, .0062), (Z0, Z1, "none"), (1.100, 1.705, "shoji", 4, 5, .0062)], o, stile=.038, face=face, kumi="kumi_n"); [rcorners(b, W, al + .004, ar - .004, .070, .272, o + s_ * .0085) for s_ in (1, -1)]
    for u0, u1 in ((al, l), (m, ar)): wq(b, "paper", W, u0, u1, Z0, Z1, o - face * .006); lattice_bars(b, W, u0, u1, Z0, Z1, [], HZ, o - face * .005, "kumi_n", .0062, face=face, glue=.001)
    for u0, u1, v0, v1 in ((l, l + .02, Z0, Z1), (m - .02, m, Z0, Z1)): wb(b, "lacq", W, u0, u1, v0, v1, o - .012, o + .012, .002)
    c = (l + m) / 2; wb(b, "glass_cl", W, l + .02, m - .02, Z0, Z1, o + face * .003, o + face * .006, .0003); [(wq(b, "paper_bl", W, u0, u1, Z0, Z1, o - face * .010), lattice_bars(b, W, u0, u1, Z0, Z1, [], HZ, o - face * .009, "kumi_n", .0058, face=face, d=.006)) for u0, u1 in ((l + .02, c - .008), (c + .008, m - .02))]; [wb(b, "kumi_n", W, c + s_ * .0085 - .0028, c + s_ * .0085 + .0028, Z0, Z1, *sorted((o - face * .010, o - face * .002)), .001) for s_ in (-1, 1)]; ring(b, "lacq", W, l + .02, m - .02, Z0 + .002, Z1 - .002, .028, o - .009, o + .009, .004)
SZ = [1.700, 1.475, 1.245, 1.115, 1.075, 1.035, .775, .53, .49, .355]
def sarasa(b, W, a0, a1, o=0.0, face=1, board="wains_dk", pane=.5, fr="lacq", pw=.335, gl="frost"): door(b, W, a0, a1, [(.045, .285, "board", board), (.31, 1.73, "bars", .0465, SZ, (pane, pw, .55, 1.062, gl))], o, face=face, fr=fr, stile=.036)
def corr_glass(b, W, a0, a1, o=0.0, face=1): door(b, W, a0, a1, [(.055, .235, "board", "keyaki_lt"), (.315, .58, "frost", 1), (.63, 1.205, "frost", 2), (1.25, 1.735, "shoji", 4, 4)], o, stile=.038, face=face)
def corr_board(b, W, a0, a1, o=0.0, face=1): door(b, W, a0, a1, [(.11, .665, "board", "keyaki"), (.715, .99, "frost", 1), (1.045, 1.73, "shoji", 4, 6)], o, stile=.04, face=face)
def itado(b, W, a0, a1, o=0.0, face=1, pc=.5): w = a1 - a0; door(b, W, a0, a1, [(.055, 1.745, "itado", [.10, .285, .485, .52, .70, .885, .935, .97, 1.135, 1.335, 1.375, 1.56, 1.725], (pc - .195 / w, pc + .195 / w, .525, 1.15))], o, z1=1.795, stile=.038, th=.034)
def red_door(b, W, a0, a1, o=0.0): door(b, W, a0, a1, [(.075, .31, "board", "bd_fig"), (.36, .625, "slats", .0166, []), (.665, .865, "frostless", 2, "red_lac"), (.905, 1.735, "slats", .0166, [1.17, 1.4535])], o, z1=1.80, stile=.040, th=.034)
def shoji_4(b, W, a0, a1, o=0.0, face=1): door(b, W, a0, a1, [(.065, .28, "board", "bd_burl"), (.335, .59, "shoji", 5, 3), (.645, .885, "frost", 2, "red_lac", "frost_b"), (.885, 1.145, "shoji", 5, 3), (1.18, 1.44, "shoji", 5, 3), (1.475, 1.735, "shoji", 5, 3)], o, z1=1.775, face=face)
def dark_shoji(b, W, a0, a1, o=0.0, face=0): door(b, W, a0, a1, [(.06, .59, "board", "bd_blk"), (.64, 1.13, "bars", .0317, [.768, .886, 1.003]), (1.175, 1.725, "board", "bd_blk")], o, face=face, stile=.050)
def framed(b, W, a0, a1, z0, z1, mat, fr="tim_lt", rw=.055, o=.006, mold=.016):
    """one-board panel in a moulded frame (dado of the entrance): board back at o, bevelled bead along its edge"""
    upright(b, mat, W, a0, a1, z0, z1, o - .004, o); r = rnd3()
    for q in ((a0, a0 + mold, z0, z1), (a1 - mold, a1, z0, z1), (a0 + mold, a1 - mold, z0, z0 + mold), (a0 + mold, a1 - mold, z1 - mold, z1)): wb(b, fr, W, *q, o, o + .009, .006, r)
def swap(b, f, to):
    """runs f(bag) and renames materials, e.g. swap(b, lambda t: shoji_a(t, ...), {"paper": "paper_garden"}): paper lit by the lawn needs its own, cooler sheet"""
    t = Bag("t"); f(t)
    for m in t.d: V, L, T, UV, R, S = t.arrays(m); q = b.d.setdefault(to.get(m, m), dict(V=[], L=[], T=[], UV=[], R=[], S=[], n=0)); [q[k].append(v) for k, v in zip(("V", "L", "T", "UV", "R", "S"), (V, L + q["n"], T, UV, R, S))]; q["n"] += len(V)
def dark_shoji2(b, W, a0, a1, o=0.0, face=1): door(b, W, a0, a1, [(.03, .235, "board", "red_board"), (.265, .555, "bars", .0412, [.302, .528]), (.58, .735, "frost", 2), (.765, 1.720, "bars", .0412, [.992, 1.235, 1.480])], o, face=face)
def glassdoor(b, W, a0, a1, o=0.0, n=2): door(b, W, a0, a1, [(.085, .515, "board", "keyaki_or"), (.565, 1.745, "glass", [i / n for i in range(1, n)] if n > 1 else [.5], [.925])], o, z1=1.79, stile=.042, th=.034)
