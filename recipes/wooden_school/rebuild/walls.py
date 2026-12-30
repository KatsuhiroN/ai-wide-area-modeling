"""Measured wall descriptions (data/*.py) -> parts.  Wall coordinates: a along, n across, z up."""
import numpy as np
from mathutils.geometry import delaunay_2d_cdt
from mathutils import Vector
from core import *
import warp as WP
PLA = ("plaster", "mud", "paper")
EXT = {"w_yard": "ext", "w_hill": "ext_black", "w_x0": "ext_green", "w_x26": "ext_grey", "w_dm09": "ext_black", "w_dm18": "ext_black", "w_d24c": "ext_black", "e_yard": "ext_pinkw", "e_hill": "ext_pink", "e_hill2": "ext_pink", "e_x28": "ext_pink", "e_x43": "ext_pink", "e_jog": "ext_pink"}
INNER = ("post", "post_end", "frame", "board", "beam", "sill", "post_red", "post_old", "post_grey", "frame_red", "rail_red", "base", "sill_grey")
class WB:
    """builder of one wall"""
    def split(s, mat, n, d):
        """outside walls: the outer part of a timber is weathered differently -> [(material, centre across, thickness)]"""
        o = s.w.out; e = EXT.get(s.w.name)
        if not o or not e or mat not in INNER or d < .03 or n * o + d / 2 < .02: return [(mat, n, d)]
        a = d * .45; return [(mat, n - o * a / 2, d - a), (e, n + o * (d - a) / 2, a)]
    def __init__(s, bag, w): s.b, s.w = bag, w
    def P(s, a, n, z):
        a, n, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(n, float), np.asarray(z, float)); c = s.w.c + n
        return np.stack([a, c, z], -1) if s.w.ax == "x" else np.stack([c, a, z], -1)
    @property
    def A(s): return np.array([1.0, 0, 0]) if s.w.ax == "x" else np.array([0, 1.0, 0])
    @property
    def N(s): return np.array([0, 1.0, 0]) if s.w.ax == "x" else np.array([1.0, 0, 0])
    def warp(s, sag=True): return (lambda X: WP.wall(X, s.w, sag))
    def build(s):
        for k, a in s.w.e: getattr(s, "k_" + k)(**a)
        s.stops()
    def stops(s):
        """thin stop strips in the slits between a window and the post / rail next to it (sliding windows sit in grooves, no light gets past them)"""
        po = [a for k, a in s.w.e if k == "post" and a["w"] > .02]; ra = [a for k, a in s.w.e if k == "rail"]; Q = lambda a, n, z: s.P(a, n, z)
        for k, a in s.w.e:
            if k != "sash" or abs(a["lean"]) > .4 or abs(a["rot"]) > .4 or abs(a["n"]) > .06: continue
            a0, a1, z0, z1 = a["a0"], a["a1"], a["z0"], a["z1"]; zm = (z0 + z1) / 2; am = (a0 + a1) / 2; nn = np.array([0, 1.0, 0]) if s.w.ax == "x" else np.array([1.0, 0, 0])
            for sg, e in ((-1, a0), (1, a1)):
                F = [(p["a"] - sg * p["w"] / 2, p) for p in po if p["z0"] < zm < p["z1"] and .004 < (p["a"] - sg * p["w"] / 2 - e) * sg < .06 and p["d"] > .05]
                if F: f, p = min(F, key=lambda q: abs(q[0] - e)); bar(s.b, p["mat"], Q((e + f) / 2, 0, z0 - .01), Q((e + f) / 2, 0, z1 + .01), abs(f - e) + .008, .05, N=nn, ch=.001)
            for sg, e in ((-1, z0), (1, z1)):
                F = [(r["z0"] if sg > 0 else r["z1"], r) for r in ra if r["a0"] < am < r["a1"] and .003 < ((r["z0"] if sg > 0 else r["z1"]) - e) * sg < .06 and r["d"] > .05]
                if F: f, r = min(F, key=lambda q: abs(q[0] - e)); bar(s.b, r["mat"], Q(a0 - .02, 0, (e + f) / 2), Q(a1 + .02, 0, (e + f) / 2), abs(f - e) + .008, .05, N=nn, ch=.001)
    # ------------------------------------------------------------------ timbers
    def k_post(s, a, z0, z1, w, d, n, mat):
        if w < 0.01: return
        for mat, n, d in s.split(mat, n, d):
            if mat == "post_worn" and w > .05:                              # rotten posts on the hill side: long grooves, split edges, thinner at the sills
                na, nz_ = 57, max(8, int((z1 - z0) / .03)); t = np.linspace(0, 1, na); per = t * 4; k = np.floor(np.minimum(per, 3.9999)).astype(int); f = per - k; cx = np.array([-.5, .5, .5, -.5, -.5]); cy = np.array([-.5, -.5, .5, .5, -.5]); sx = cx[k] + (cx[k + 1] - cx[k]) * f; sy = cy[k] + (cy[k + 1] - cy[k]) * f; Z = np.linspace(z0, z1, nz_)
                coarse = RNG.normal(0, 1, (int((z1 - z0) / .45) + 3, na)); coarse[:, -1] = coarse[:, 0]; zi = (Z - z0) / .45; q = zi.astype(int); r = (zi - q)[:, None]; r = r * r * (3 - 2 * r); G = coarse[q] * (1 - r) + coarse[q + 1] * r; edge = np.minimum(f, 1 - f); ed = np.exp(-(edge / .07) ** 2)
                rot = .35 + .9 * np.exp(-((Z - .62) / .22) ** 2) + .5 * np.exp(-((Z - z0) / .5) ** 2) + .25 * RNG.random(nz_); dep = (np.clip(np.abs(G) - .25, 0, 2) * .0045 + ed * (.003 + .009 * np.clip(G, 0, 2))) * rot[:, None]; dep *= .38; dep[:, -1] = dep[:, 0]
                X = np.empty((nz_, na, 3)); wp_ = s.warp(False)
                for ii in range(nz_):
                    kx, ky = 1 - 2 * dep[ii] / w, 1 - 2 * dep[ii] / d
                    for jj in range(na): X[ii, jj] = s.P(a + sx[jj] * w * kx[jj], n + sy[jj] * d * ky[jj], Z[ii])
                X = X if wp_ is None else np.asarray(wp_(X.reshape(-1, 3))).reshape(X.shape); c0 = X[nz_ // 2].mean(0); v = np.cross(X[nz_ // 2, 1] - X[nz_ // 2, 0], X[nz_ // 2 + 1, 0] - X[nz_ // 2, 0]); uv = np.stack(np.broadcast_arrays(Z[:, None], (t * 2 * (w + d))[None]), -1)
                grid_surface(s.b, mat, X, uv=uv, flip=float(v @ (X[nz_ // 2, 0] - c0)) > 0); continue
            bar(s.b, mat, s.P(a, n, z0), s.P(a, n, z1), d if s.w.ax == "y" else w, w if s.w.ax == "y" else d, N=np.array([0, 1.0, 0]), seg=0.6, wear=0.012, warp=s.warp(False))
    def k_rail(s, a0, a1, z0, z1, d, n, mat, tilt=0.0, gaps=()):
        for b0, b1 in subtract(a0, a1, gaps):
            if b1 - b0 < 0.02: continue
            zc = (z0 + z1) / 2
            for m2, n2, d2 in s.split(mat, n, d): bar(s.b, m2, s.P(b0, n2, zc + tilt * (b0 - a0)), s.P(b1, n2, zc + tilt * (b1 - a0)), z1 - z0, d2, N=s.N, seg=0.6, wear=0.008 if min(z1 - z0, d2) > 0.05 else 0, warp=s.warp(z0 > 1.2))
    def k_beam(s, p, q, w, h, mat):
        P0, P1 = s.P(*p), s.P(*q); bar(s.b, mat, P0, P1, w, h, N=s.N, seg=0.5, wear=0.03, warp=s.warp(False), rag=(0.02, 0.03))
    def k_pegs(s, a0, a1, step, z, n):
        o = np.sign(n) or 1
        for a in np.arange(a0, a1, step): tube(s.b, "old", [s.P(a, n + 0.01 * -o, z), s.P(a, n + 0.045 * o, z + 0.012)], 0.009, 8)
    # ------------------------------------------------------------------ sashes
    def k_sash(s, a0, a1, z0, z1, nx, ny, panes, n, lean, rot, mat, panel, vcut=(), inmat=None, bars=0, rows=None, pan=()):
        if mat == "sash" and inmat is None and s.w.out and s.w.name in EXT: mat, inmat = "sash_g" if s.w.name == "w_x0" else "sash_w", "sash"
        """lean: degrees, top out along +n;  rot: degrees in the plane"""
        W, H = a1 - a0, z1 - z0; st, tr, br, mu, t = 0.043, 0.042, 0.062, 0.017, 0.030; out = s.w.out or 1; lr, rr_ = np.radians(lean), np.radians(rot); base = np.array([(a0 + a1) / 2, z0]); rnd = RNG.random(3)
        wp = s.warp(False)
        def M(X):                                                                                      # local (a, n, z) from the sash's bottom centre -> world
            X = np.asarray(X, float); x, m, z = X[..., 0], X[..., 1], X[..., 2]; x2 = x * np.cos(rr_) - z * np.sin(rr_); z2 = x * np.sin(rr_) + z * np.cos(rr_); return s.P(base[0] + x2, n + m * np.cos(lr) + z2 * np.sin(lr), base[1] + z2 * np.cos(lr) - m * np.sin(lr))
        def stick(p, q, w, tt=t, m=0.0, vert=False):
            P0, P1 = M((p[0], m, p[1])), M((q[0], m, q[1])); nn = M((0, 1, 0.0)) - M((0, 0, 0.0)); r2 = (rnd * 0.6 + RNG.random(3) * 0.4)
            if inmat and tt > 0.012:
                for o, mm in ((out, mat), (-out, inmat)): bar(s.b, mm, P0 + nn * o * tt / 4, P1 + nn * o * tt / 4, w, tt / 2, N=nn, rnd=r2, warp=wp, ch=0.0015)
            else: bar(s.b, mat, P0, P1, w, tt, N=nn, rnd=r2, warp=wp, ch=0.002)
        x0, x1 = -W / 2, W / 2; zb = panel if panel else 0
        stick((x0 + st / 2, 0), (x0 + st / 2, H), st); stick((x1 - st / 2, 0), (x1 - st / 2, H), st)
        stick((x0 + st, H - tr / 2), (x1 - st, H - tr / 2), tr); stick((x0 + st, br / 2), (x1 - st, br / 2), br)
        if panel:
            stick((x0 + st, zb), (x1 - st, zb), 0.055); k = max(1, bars + 1)
            for i in range(k):
                u0 = x0 + st + (W - 2 * st) * i / k; u1 = x0 + st + (W - 2 * st) * (i + 1) / k
                for o, mm in (((out, mat), (-out, inmat or mat))): P0, P1 = M(((u0 + u1) / 2, 0.004 * o, br)), M(((u0 + u1) / 2, 0.004 * o, zb - 0.027)); plank(s.b, mm, P0, P1, u1 - u0 - 0.001, 0.007, M((0, 1, 0.0)) - M((0, 0, 0.0)), warp=wp)
                if i: stick((u0, br), (u0, zb - 0.027), 0.022, 0.022)
        lo = zb + 0.0275 if panel else br; hi = H - tr
        R = np.array([z - z0 for z in rows]) if rows else np.linspace(hi, lo, ny + 1); R = np.r_[hi, R[1:-1], lo]; Cx = np.linspace(x0 + st, x1 - st, nx + 1); rowsP = panes.split("/"); g = lambda r, c: rowsP[r][c] if r < len(rowsP) and c < len(rowsP[r]) else "c"
        cut = dict(vcut)
        for c in range(1, nx):
            zlo = cut.get(c - 1, None); zlo = lo if zlo is None else max(lo, zlo - z0)
            r_ok = [r for r in range(ny) if not (g(r, c - 1) == "-" and g(r, c) == "-")]
            if zlo > lo: stick((Cx[c], zlo), (Cx[c], hi), mu, 0.020); continue
            for r in r_ok: stick((Cx[c], R[r + 1]), (Cx[c], R[r]), mu, 0.020)
        for r in range(1, ny):
            for c in range(nx):
                if g(r, c) == "-" and g(r - 1, c) == "-": continue
                stick((Cx[c], R[r]), (Cx[c + 1], R[r]), mu, 0.020)
        for r in range(ny):
            for c in range(nx):
                k = g(r, c); q = [(Cx[c], R[r + 1]), (Cx[c + 1], R[r + 1]), (Cx[c + 1], R[r]), (Cx[c], R[r])]; s.pane(k, q, M, wp, mat)
    def pane(s, k, q, M, wp, mat):
        mats = dict(c="glass", f="glass_frost", d="glass_dirty", x="glass", g="glass_green", o="glass_orange", s="glass"); q = np.array(q)
        def poly(P, m, dn=0.0, tl=0.0):
            P = np.asarray(P); nn = RNG.normal(0, tl, 2) if tl else (0, 0); c = P.mean(0); X = np.stack([P[:, 0], dn + (P[:, 0] - c[0]) * nn[0] + (P[:, 1] - c[1]) * nn[1], P[:, 1]], 1); quad(s.b, m, wp(M(X)), uv=P)
        if k in ".-": return
        if k in "wh":
            z0, z1 = q[0][1], q[2][1]; xm = (q[0][0] + q[1][0]) / 2
            if k == "w": plank(s.b, "board", M((xm, 0, z0)), M((xm, 0, z1)), q[1][0] - q[0][0], 0.008, M((0, 1, 0)) - M((0, 0, 0)), warp=wp); return
            c = q.mean(0); r = 0.075; ang = np.arange(20) * 2 * np.pi / 20; ring = c + r * np.stack([np.cos(ang), np.sin(ang)], 1); V = [Vector(v) for v in list(q) + list(ring)]; E = [(i, (i + 1) % 4) for i in range(4)] + [(4 + i, 4 + (i + 1) % 20) for i in range(20)]
            v2, _, f2, *_ = delaunay_2d_cdt(V, E, [], 1, 1e-5); v2 = np.array([tuple(v) for v in v2]); f2 = [list(f) for f in f2 if np.linalg.norm(v2[list(f)].mean(0) - c) > r * 0.9]
            s.b.add("board", wp(M(np.stack([v2[:, 0], 0 * v2[:, 0], v2[:, 1]], 1))), f2, v2[:, ::-1]); return
        if k == "x":
            c = q.mean(0) + RNG.normal(0, 0.18, 2) * (q[2] - q[0]); e = []
            for i in range(4): a, b = q[i], q[(i + 1) % 4]; e += [a, a + (b - a) * rr(0.25, 0.75)] if RNG.random() < 0.7 else [a]
            e = np.array(e); drop = RNG.integers(len(e)) if RNG.random() < 0.35 else -1
            for i in range(len(e)):
                if i != drop: poly([c, e[i], e[(i + 1) % len(e)]], "glass", rr(-.001, .001), 0.012)
            return
        if k == "s":
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]; m = (q.mean(0) - (a + b) / 2)
                for _ in range(RNG.integers(1, 3)): t0 = rr(0, 0.6); t1 = t0 + rr(0.2, 0.4); poly([a + (b - a) * t0, a + (b - a) * min(t1, 1), (a + (b - a) * (t0 + t1) / 2) + m * rr(0.15, 0.6)], "glass", 0, 0.01)
            return
        poly(q, mats[k], 0.0, 0.004)
    # ------------------------------------------------------------------ boards
    def k_wains(s, a0, a1, z0, z1, side, w, batten, mat, miss, warp=0.25, nails=0, over=0, horiz=0, n=None):
        N = s.N * side; off = n if n is not None else side * (0.082 if over else 0.050); L = a1 - a0; wp = s.warp(False)
        if horiz or not w:
            m = max(1, int(round(L / 0.9))) if not horiz else 1
            if horiz:
                zs = np.arange(z0, z1, horiz)
                for z in zs: plank(s.b, mat, s.P(a0, off, z + horiz / 2), s.P(a1, off, min(z + horiz / 2, z1)), min(horiz, z1 - z) - 0.004, 0.006, N, warp=wp, rnd=(0.5, 0.5, 0.5))
                quad(s.b, "gap", wp(s.P([a0, a1, a1, a0], off - side * 0.004, [z0, z0, z1, z1]))); return
            plank(s.b, mat, s.P(a0, off, (z0 + z1) / 2), s.P(a1, off, (z0 + z1) / 2), z1 - z0, 0.006, N, warp=wp); return
        k = max(1, int(round(L / w))); w2 = L / k
        for i in range(max(k, 2)):                                                               # backing follows the sag of the wall like the boards
            u0, u1 = a0 + L * i / max(k, 2), a0 + L * (i + 1) / max(k, 2)
            for v0, v1 in ((z0, (z0 + z1) / 2), ((z0 + z1) / 2, z1)): quad(s.b, "gap", wp(s.P([u0, u1, u1, u0], off - side * 0.012, [v0, v0, v1, v1])))
        for i in range(k):
            if i in miss: continue
            a = a0 + (i + 0.5) * w2; wv = rr(0.3, 1) * warp; P0, P1 = s.P(a, off, z0 + rr(0, 0.002)), s.P(a + rr(-.002, .002) * warp, off, z1)
            plank(s.b, mat, P0, P1, w2 - (0.002 + 0.004 * RNG.random() ** 2), 0.011, N, cup=rr(-0.004, 0.006) * wv, bow=rr(-0.004, 0.008) * wv, twist=rr(-0.05, 0.05) * wv, warp=wp)
            if nails:
                for z in (z0 + 0.04, z1 - 0.04) + (((z0 + z1) / 2,) if z1 - z0 > 0.9 else ()):
                    for da in (-w2 * 0.32, w2 * 0.32): s.nail(a + da + rr(-.004, .004), off + side * 0.0075, z + rr(-.006, .006), side, wp)
        if batten:
            for i in range(k + 1): a = np.clip(a0 + i * w2, a0 + batten / 2, a1 - batten / 2); bar(s.b, mat, s.P(a, off + side * 0.0095, z0), s.P(a, off + side * 0.0095, z1), 0.009 if s.w.ax == "y" else batten, batten if s.w.ax == "y" else 0.009, N=np.array([0, 1.0, 0]), ch=0.002, warp=wp)
    def nail(s, a, n, z, side, wp, r=0.0032):
        ang = np.arange(6) * np.pi / 3; quad(s.b, "nail", wp(s.P(a + r * np.cos(ang), n, z + r * np.sin(ang))), uv=np.zeros((6, 2)))
    def k_clap(s, a0, a1, z0, z1, side, exp, mat, miss=(), n=None, rough=0.25, skip=()):
        off = n if n is not None else side * 0.078
        if n is not None and np.sign(n) != side: off = n if abs(n) > 0.02 else side * 0.03
        k = int(np.ceil((z1 - z0) / exp - 0.15)); wp = s.warp(True); th = 0.013
        for r in range(k):
            zb = z0 + r * exp; zt = min(zb + exp + 0.018, z1 + 0.01); zc = zb + exp / 2; cuts = [(c[0], c[1]) for c in skip if len(c) < 4 or (c[2] < zc < c[3])]; gone = [(m[0], m[1]) for m in miss if m[2] == r]
            for b0, b1 in subtract(a0, a1, cuts + gone):
                if b1 - b0 < 0.04: continue
                br0, br1 = [any(abs(b - g) < 0.01 for m in gone for g in m) for b in (b0, b1)]; x = b0
                while x < b1 - 0.01:
                    L = rr(1.7, 3.7); y = b1 if b1 - x < L * 1.25 else x + L; d = rough * RNG.random() ** 1.5; bot, top = off + side * (0.012 + 0.010 * min(1.0, rough) + 0.006 * d * RNG.random()), off
                    P0 = s.P(x + 0.0008, (bot + top) / 2, (zb + zt) / 2 + rr(-.003, .003) * (0.4 + rough)); P1 = s.P(y - 0.0008, (bot + top) / 2 + rr(0, .010) * d * side, (zb + zt) / 2 + rr(-.004, .004) * (0.4 + rough) - 0.02 * d ** 3)
                    V = s.P(0, bot, zb) - s.P(0, top, zt); Nn = unit(np.cross(s.A, V)); Nn = Nn * np.sign(Nn @ (s.N * side))
                    plank(s.b, mat, P0, P1, zt - zb, th, Nn, rag0=(0.05 + 0.22 * rough) if (br0 and x == b0) else 0, rag1=(0.05 + 0.22 * rough) if (br1 and y == b1) else 0, edge=0.010 * d if rough > 0.6 else 0, bow=rr(0, 0.008) * d, cup=0.002 * d, warp=wp, sp=(0, d, 0)); x = y
    def k_board(s, a0, a1, z0, z1, n, t, mat, rot=0, a_frac=1.0, split=1, stain=0, peel=0):
        W, H = (a1 - a0) * a_frac, z1 - z0; wp = s.warp(False); cr, sr = np.cos(np.radians(rot)), np.sin(np.radians(rot)); ca, cz = (a0 + a0 + W) / 2, (z0 + z1) / 2
        def Q(x, z): return s.P(ca + x * cr - z * sr, n, cz + x * sr + z * cr)
        if split > 1 or H > W:
            for i in range(split): x = -W / 2 + (i + 0.5) * W / split; plank(s.b, mat, Q(x, -H / 2), Q(x, H / 2), W / split - 0.002, t, s.N, warp=wp, sp=(0, 0, max(stain, peel)))
        else: plank(s.b, mat, Q(-W / 2, 0), Q(W / 2, 0), H, t, s.N, warp=wp, sp=(0, 0, max(stain, peel)))
    # ------------------------------------------------------------------ plaster with its damage
    def k_plaster(s, a0, a1, z0, z1, side, mat, base, hole, th, n, over=(), overmat=None, lath=(), crack=(), jag=0.012):
        if n == 0 and side: n, th = side * 0.018, 0.052
        wp = s.warp(True); f = side or 1; nf, nb = n + f * th / 2, n - f * th / 2
        def jagged(p):
            p = np.asarray(p, float); o = []
            for i in range(len(p)):
                a, b = p[i], p[(i + 1) % len(p)]; L = np.linalg.norm(b - a); k = max(1, int(L / 0.035)); edge = all(abs(q[0] - e) < 0.004 for q in (a, b) for e in (a0,)) or all(abs(q[0] - a1) < 0.004 for q in (a, b)) or all(abs(q[1] - z0) < 0.004 for q in (a, b)) or all(abs(q[1] - z1) < 0.004 for q in (a, b)); d = unit([-(b - a)[1], (b - a)[0]])
                for j in range(k): o.append(a + (b - a) * j / k + (0 if (edge or j == 0) else RNG.normal(0, jag * 0.6)) * d)
            o = np.array(o); o[:, 0] = o[:, 0].clip(a0, a1); o[:, 1] = o[:, 1].clip(z0, z1); return o
        reg = [("base", jagged(p)) for p in base] + [("over", jagged(p)) for p in over] + [("lath", jagged(p)) for p in lath] + [("hole", jagged(p)) for p in hole]
        nx, nz = max(1, int((a1 - a0) / 0.7)), max(1, int((z1 - z0) / 0.7)); V = []; E = []
        bd = [(x, z0) for x in np.linspace(a0, a1, nx + 1)[:-1]] + [(a1, z) for z in np.linspace(z0, z1, nz + 1)[:-1]] + [(x, z1) for x in np.linspace(a1, a0, nx + 1)[:-1]] + [(a0, z) for z in np.linspace(z1, z0, nz + 1)[:-1]]
        V += bd; E += [(i, (i + 1) % len(bd)) for i in range(len(bd))]; V += [(x, z) for x in np.linspace(a0, a1, nx + 1)[1:-1] for z in np.linspace(z0, z1, nz + 1)[1:-1]]
        for _, p in reg: m = len(V); V += [tuple(q) for q in p]; E += [(m + i, m + (i + 1) % len(p)) for i in range(len(p))]
        v2, _, f2, *_ = delaunay_2d_cdt([Vector(v) for v in V], E, [], 1, 1e-6); v2 = np.array([tuple(v) for v in v2]); f2 = np.array([list(q) for q in f2]); c = v2[f2].mean(1); cls = np.zeros(len(f2), int); names = ["top", "base", "over", "lath", "hole"]
        for k, p in reg: m = inside(p, c[:, 0], c[:, 1]); cls[m] = np.maximum(cls[m], names.index(k)) if k != "over" else np.where(cls[m] == 0, 2, cls[m])
        depth = {0: nf, 1: nf - f * 0.007, 2: nf - f * 0.0015, 3: nf - f * 0.030, 4: nb}; mt = {0: mat, 1: "mud_tan" if mat not in ("mud_tan", "mud_grey") else mat, 2: overmat or "mud_tan", 3: "gap"}; rnd = RNG.random(3); sides = (f,) if side else (1, -1)
        for o in sides:
            sg = 1 if o == f else -1
            for k in range(4):
                F = f2[cls == k]
                if len(F) == 0: continue
                dd = depth[k] if sg == 1 else (2 * n - depth[k]); u, inv = np.unique(F, return_inverse=True); P = v2[u]; bag_m = mt[k]
                s.b.add(bag_m, wp(s.P(P[:, 0], dd, P[:, 1])), inv.reshape(F.shape), P, rnd)
        F = f2[cls != 4]
        if side and len(F): u, inv = np.unique(F, return_inverse=True); P = v2[u]; s.b.add("mud_back", wp(s.P(P[:, 0], nb, P[:, 1])), inv.reshape(F.shape), P, rnd)
        ed = {}                                                                                           # rims between regions of different depth
        for t, k in zip(f2, cls):
            for i in range(3): e = (int(t[i]), int(t[(i + 1) % 3])); ed.setdefault((min(e), max(e)), []).append(k)
        rim = [(e, k) for e, k in ed.items() if len(k) == 2 and k[0] != k[1]]
        for (i, j), k in rim:
            d0, d1 = depth[k[0]], depth[k[1]]
            if abs(d0 - d1) > 0.003:
                L = np.linalg.norm(v2[i] - v2[j]); s.b.add("mud_tan" if max(k) != 2 else mat, wp(s.P([v2[i][0], v2[j][0], v2[j][0], v2[i][0]], [d0, d0, d1, d1], [v2[i][1], v2[j][1], v2[j][1], v2[i][1]])), [[0, 1, 2, 3]], np.array([(0, 0), (L, 0), (L, abs(d0 - d1)), (0, abs(d0 - d1))]), rnd)
        for p in lath:
            p = np.asarray(p); lo, hi = p.min(0), p.max(0)
            for x in np.arange(lo[0], hi[0], 0.042):
                zz = np.linspace(lo[1], hi[1], 24); m = inside(p, np.full(24, x), zz)
                if m.sum() > 2: bar(s.b, "bamboo", s.P(x + rr(-.004, .004), nf - f * 0.017, zz[m].min()), s.P(x + rr(-.006, .006), nf - f * 0.017, zz[m].max()), 0.013, 0.005, N=s.N, ch=0.001, warp=wp)
            for z in np.arange(lo[1], hi[1], 0.050):
                xx = np.linspace(lo[0], hi[0], 24); m = inside(p, xx, np.full(24, z))
                if m.sum() > 2: bar(s.b, "bamboo", s.P(xx[m].min(), nf - f * 0.011, z + rr(-.004, .004)), s.P(xx[m].max(), nf - f * 0.011, z + rr(-.006, .006)), 0.013, 0.005, N=s.N, ch=0.001, warp=wp)
        for p in crack:
            p = np.asarray(p, float); q = []
            for a, b in zip(p[:-1], p[1:]): k = max(2, int(np.linalg.norm(b - a) / 0.05)); q += [a + (b - a) * j / k + RNG.normal(0, 0.007, 2) for j in range(k)]
            q = np.array(q + [p[-1]]); w = np.interp(np.arange(len(q)), [0, len(q) * 0.4, len(q) - 1], [0.0006, 0.0024, 0.0004]); d = np.gradient(q, axis=0); d = np.stack([-d[:, 1], d[:, 0]], 1); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            l, r = q + d * w[:, None], q - d * w[:, None]; X = np.vstack([l, r]); m = len(q); s.b.add("gap", wp(s.P(X[:, 0], nf + f * 0.0006, X[:, 1])), np.array([(i, i + 1, m + i + 1, m + i) for i in range(m - 1)]), X)
    # ------------------------------------------------------------------ others
    def k_found(s, a0, a1, z0, z1, d, stones=0, conc=0):
        if stones:
            for r, (b0, b1) in enumerate(((z0, (z0 + z1) / 2), ((z0 + z1) / 2, z1))):
                x = a0 - rr(0, 0.2)
                while x < a1: L = rr(0.35, 0.75); bar(s.b, "stone", s.P(x + 0.006, 0, (b0 + b1) / 2), s.P(min(x + L, a1), 0, (b0 + b1) / 2), b1 - b0 - 0.008, d + rr(-.03, .02), N=s.N, ch=0.02, wear=0.04); x += L
        else:
            bar(s.b, "found" if s.w.name == "w_x0" else "concrete", s.P(a0, 0, (z0 + z1) / 2 - 0.2), s.P(a1, 0, (z0 + z1) / 2 - 0.2), z1 - z0 + 0.4, d, N=s.N, ch=0.006, seg=0.5, wear=0.004)
    def k_box(s, lo, hi, mat, clad=0):
        a0, n0, z0 = lo; a1, n1, z1 = hi; wp = s.warp(False)
        for n in (n0 + 0.006, n1 - 0.02): bar(s.b, mat, s.P(a0, n, (z0 + z1) / 2), s.P(a1, n, (z0 + z1) / 2), z1 - z0, 0.012, N=s.N, warp=wp)
        for a in (a0 + 0.008, a1 - 0.008): quad(s.b, mat, wp(s.P(a, [n0, n1 - .02, n1 - .02, n0], [z0, z0, z1, z1])))
        if clad: s.k_clap(a0, a1, z0, z1, 1, clad, mat, n=n1 - 0.005)
    def k_stubs(s, a0, a1, z0, z1, n):
        x = a0; wp = s.warp(False)
        while x < a1:
            w = rr(0.03, 0.09)
            if RNG.random() < 0.72: plank(s.b, "old", s.P(x + w / 2, n + rr(-.01, .01), z1 + 0.05), s.P(x + w / 2 + rr(-.02, .02), n + rr(-.02, .02), z0 + rr(0, 0.6) ** 2 * (z1 - z0)), w, 0.009, s.N, rag1=0.09, warp=wp)
            x += w + rr(0.004, 0.05) * (RNG.random() < 0.6)
        bar(s.b, "old", s.P(a0, n - np.sign(n or 1) * -0.03, (z0 + z1) / 2), s.P(a1, n - np.sign(n or 1) * -0.03, (z0 + z1) / 2), 0.05, 0.03, N=s.N, wear=0.05, seg=0.4)
    def k_closet(s, a0, a1, z0, z1, depth, shelves, div, mat):
        wp = s.warp(False); q = lambda *c: quad(s.b, mat, wp(s.P(*c)))
        q([a0, a1, a1, a0], depth, [z0, z0, z1, z1]); q(a0, [0, depth, depth, 0], [z0, z0, z1, z1]); q(a1, [0, depth, depth, 0], [z0, z0, z1, z1]); q([a0, a1, a1, a0], [0, 0, depth, depth], z0); q([a0, a1, a1, a0], [0, 0, depth, depth], z1)
        for d in div: bar(s.b, mat, s.P(d, 0, (z0 + z1) / 2), s.P(d, depth, (z0 + z1) / 2), z1 - z0, 0.012, N=s.A, warp=wp)
        for b0, b1, z in shelves: bar(s.b, "board", s.P(b0, depth / 2, z), s.P(b1, depth / 2, z), abs(depth), 0.018, N=np.array([0, 0, 1.0]), warp=wp)
    def k_corrugated(s, a0, a1, z0, z1, n, tilt, mat):
        u = np.linspace(a0, a1, int((a1 - a0) / 0.008)); z = np.linspace(z0, z1, 6); Uu, Z = np.meshgrid(u, z, indexing="ij"); X = s.P(Uu, n + 0.009 * np.sin((Uu - a0) / 0.076 * 2 * np.pi) + tilt * (Z - z0) + 0.01 * np.sin(Uu * 5 + Z * 3), Z)
        grid_surface(s.b, mat, X, uv=np.stack([Uu, Z], -1))
    def k_door(s, a0, a1, z0, z1, n, mat, pane=None, ajar=0.0, hinge=None, knob=0):
        h = a0 if hinge is None else hinge; c, d = np.cos(np.radians(ajar)), np.sin(np.radians(ajar)); wp = s.warp(False); nn = s.N * c - s.A * d
        Q = lambda a, z, m=0.0: s.P(h + (a - h) * c - m * d, n + (a - h) * d + m * c, z); W = a1 - a0
        if pane:
            p0, p1, q0, q1 = pane
            for x0, x1, b0, b1 in ((a0, p0, z0, z1), (p1, a1, z0, z1), (p0, p1, z0, q0), (p0, p1, q1, z1)): plank(s.b, mat, Q((x0 + x1) / 2, b0), Q((x0 + x1) / 2, b1), x1 - x0, 0.034, nn, warp=wp, rnd=(0.5, 0.5, 0.5))
            quad(s.b, "glass_frost", wp(np.array([Q(p0, q0), Q(p1, q0), Q(p1, q1), Q(p0, q1)])))
        else: plank(s.b, mat, Q((a0 + a1) / 2, z0), Q((a0 + a1) / 2, z1), W, 0.032, nn, warp=wp)
        if knob:
            for o in (1, -1): tube(s.b, "metal", [Q(a1 - 0.06, 0.75, 0.016 * o), Q(a1 - 0.06, 0.75, 0.05 * o), Q(a1 - 0.06, 0.75, 0.075 * o)], [0.010, 0.024, 0.018], 12)
    def k_blackboard(s, a0, a1, z0, z1, n):
        wp = s.warp(False); bar(s.b, "blackboard", s.P(a0, n, (z0 + z1) / 2), s.P(a1, n, (z0 + z1) / 2), z1 - z0, 0.016, N=s.N, warp=wp, rnd=(0.5, 0.5, 0.5))
        for z in (z0, z1): bar(s.b, "frame", s.P(a0 - 0.03, n + 0.008, z), s.P(a1 + 0.03, n + 0.008, z), 0.04, 0.035, N=s.N, warp=wp)
        for a in (a0, a1): bar(s.b, "frame", s.P(a, n + 0.008, z0), s.P(a, n + 0.008, z1), 0.035, 0.035, N=np.array([0, 1.0, 0]), warp=wp)
        bar(s.b, "frame", s.P(a0, n + 0.045, z0 - 0.02), s.P(a1, n + 0.045, z0 - 0.02), 0.07, 0.015, N=np.array([0, 0, 1.0]), warp=wp)
    def k_cornice(s, a0, a1, z, d, mat):
        """boxed canopy over the windows: board soffit, fascia, sloping red tin on top"""
        o = np.sign(d); D = abs(d); wp = s.warp(False); f0 = 0.09
        x = a0
        while x < a1: L = min(rr(1.6, 2.4), a1 - x); bar(s.b, mat, s.P(x, o * D, z + 0.025), s.P(x + L, o * D, z + 0.025), 0.085, 0.022, N=s.N, warp=wp); bar(s.b, "tin_red", s.P(x, o * (D + .016), z + 0.062), s.P(x + L, o * (D + .016), z + 0.062), 0.034, 0.012, N=s.N, warp=wp); x += L
        n = int((a1 - a0) / .30); w = (a1 - a0) / n
        for i in range(n): x = a0 + (i + .5) * w; plank(s.b, "soffit_pink", s.P(x, o * f0, z - .01), s.P(x, o * (D - .012), z - .01 + rr(-.002, .002)), w - rr(.002, .006), .012, np.array([0, 0, 1.0]), warp=wp)
        for a in (a0, a1): s.b.add(mat, wp(s.P(a, [o * f0, o * D, o * D, o * f0], [z - 0.01, z - 0.01, z + 0.06, z + 0.17])), [[0, 1, 2, 3]], np.array([(0, 0), (D, 0), (D, .07), (0, .17)]))
        k = max(2, int((a1 - a0) / 0.9)); A = np.linspace(a0 - 0.02, a1 + 0.02, k * 6 + 1); T = np.linspace(0, 1, 4); AA, TT = np.meshgrid(A, T, indexing="ij"); X = s.P(AA, o * (f0 + (D + 0.03 - f0) * TT), z + 0.185 - 0.115 * TT + 0.003 * np.sin(AA * 7) + RNG.normal(0, .0015, AA.shape)); grid_surface(s.b, "tin_red", wp(X), uv=np.stack([AA, TT * D], -1), thick=0.004, N=(0, 0, -1.0))
