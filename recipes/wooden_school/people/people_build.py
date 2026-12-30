"""Blender objects of the people (needs work/cloth/<id>.npz of simcloth.py)"""
import bpy, os, math, numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import human as h, garments as G, people as PP
from human import unit, rot
from people import MASK
FA, GR = h.H["F"], h.H["G"]; BF = np.array([f for f, g in zip(FA, GR) if g == "body"])
grp = lambda *n: np.array([f for f, g in zip(FA, GR) if g in n])
def coll(n):
    c = bpy.data.collections.get(n)
    if not c: c = bpy.data.collections.new(n); bpy.context.scene.collection.children.link(c)
    return c
def newmesh(name, V, F, mats, mi=None, uv=None, col=None, sub=0, solid=0.0):
    """F list of index lists"""
    me = bpy.data.meshes.new(name); V = np.asarray(V, np.float32); T = np.array([len(f) for f in F], np.int32); L = np.concatenate([np.asarray(f, np.int32) for f in F]); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L); me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(T)[:-1]].astype(np.int32)); [me.materials.append(bpy.data.materials[m]) for m in mats]
    if mi is not None: me.polygons.foreach_set("material_index", np.asarray(mi, np.int32))
    u = me.uv_layers.new(name="uv"); u.data.foreach_set("uv", (np.zeros((len(L), 2)) if uv is None else uv).astype(np.float32).ravel())
    if col is not None: a = me.attributes.new("sk", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.asarray(col, np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool)); me.update(calc_edges=True); o = bpy.data.objects.new(name, me); coll("People").objects.link(o)
    if solid: s = o.modifiers.new("solid", "SOLIDIFY"); s.thickness = solid; s.offset = 1
    if sub: s = o.modifiers.new("sub", "SUBSURF"); s.levels = s.render_levels = sub
    return o
class Surf:
    """rest surface of a garment -> draped surface: carries details (collars, belts, buttons)"""
    def __init__(s, P, Q, F, W): s.P, s.Q, s.F, s.W = P, Q, F, W; s.T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); s.bvh = BVHTree.FromPolygons(P.tolist(), s.T.tolist()); s.NP, s.NQ = G.normals(P, F), G.normals(Q, F)
    def bary(s, k, p): a, b, c = s.P[s.T[k]]; v0, v1, v2 = b - a, c - a, p - a; d = np.array([[v0 @ v0, v0 @ v1], [v0 @ v1, v1 @ v1]]); w = np.linalg.solve(d + np.eye(2) * 1e-14, [v2 @ v0, v2 @ v1]); return np.array([1 - w.sum(), w[0], w[1]])
    def near(s, p, off=0.0, res=None):
        """draped position, normal, weights of the surface point nearest to the rest point p"""
        c, n, k, d = s.bvh.find_nearest(Vector(p)); w = s.bary(k, np.array(c)); t = s.T[k]; n = unit(w @ s.NQ[t]); return w @ s.Q[t] + n * off, n, w @ s.W[t], np.array(c)
    def ray(s, o, d):
        c, n, k, dd = s.bvh.ray_cast(Vector(o), Vector(d)); return None if c is None else np.array(c)
class Dress:
    """collects draped geometry of one character: mat -> (V, F, W)"""
    def __init__(s): s.d = {}
    def add(s, mat, V, F, W, uv=None):
        a = s.d.setdefault(mat, [[], [], [], [], 0]); V = np.asarray(V, float); W = np.asarray(W, float); W = np.broadcast_to(W, (len(V), W.shape[-1])); a[0].append(V); a[1] += [[int(i) + a[4] for i in f] for f in F]; a[2].append(W); n = sum(len(f) for f in F); a[3].append(np.zeros((n, 2)) if uv is None else np.asarray(uv)); a[4] += len(V)
    def grid(s, mat, X, W, closed=False, flip=False, uvs=1.0):
        """X (n, m, 3), W (n, k)"""
        n, m = X.shape[:2]; F = []; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, 0], axis=0), axis=1))]; M = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[0], axis=0), axis=1))]; U = []
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for k in range(m - 1): f = [i * m + k, j * m + k, j * m + k + 1, i * m + k + 1]; q = [(M[k], L[i]), (M[k], L[j] if j else L[i] + .01), (M[k + 1], L[j] if j else L[i] + .01), (M[k + 1], L[i])]; F.append(f[::-1] if flip else f); U += q[::-1] if flip else q
        s.add(mat, X.reshape(-1, 3), F, np.repeat(np.asarray(W), m, 0), np.array(U))
def ribbon(D, S, mat, pts, width, thick, side, off=.001, W2=None):
    """band laid on the garment along rest points; side = rest direction of the width for every point"""
    A, B, N, W = [], [], [], []
    for p, d in zip(pts, side):
        a, n1, w1, _ = S.near(np.asarray(p) - np.asarray(d) * width / 2); b, n2, w2, _ = S.near(np.asarray(p) + np.asarray(d) * width / 2); A.append(a); B.append(b); N.append(unit(n1 + n2)); W.append((w1 + w2) / 2)
    sm = lambda X: np.array([(X[max(i - 1, 0)] + X[i] * 2 + X[min(i + 1, len(X) - 1)]) / 4 for i in range(len(X))]); A, B, N = sm(sm(np.array(A))), sm(sm(np.array(B))), sm(np.array(N)); N /= np.linalg.norm(N, axis=1, keepdims=True); e = (B - A) * .06
    X = np.stack([A + N * off * .3, A + e * .2 + N * (off + thick * .8), A + e + N * (off + thick), (A + B) / 2 + N * (off + thick * 1.15), B - e + N * (off + thick), B - e * .2 + N * (off + thick * .8), B + N * off * .3], 1); D.grid(mat, X, np.array(W)); return A, B, N
def above(S, X, n, gap):
    """pushes the points of a loose piece in front of the draped garment (n = direction away from the body); neighbours follow, so it stays smooth"""
    b = BVHTree.FromPolygons(S.Q.tolist(), [list(map(int, t)) for t in S.T]); r = X.reshape(-1, 3); k = np.zeros(len(r))
    for i, p in enumerate(r):
        c, _, _, d = b.ray_cast(Vector(p + n * .10), Vector(-n), .14)
        if c is not None: k[i] = max(0.0, gap + .10 - d)
    k = k.reshape(X.shape[:2])
    for _ in range(3): m = k.copy(); m[1:] = np.maximum(m[1:], (k[1:] + k[:-1]) / 2); m[:-1] = np.maximum(m[:-1], (k[1:] + k[:-1]) / 2); m[:, 1:] = np.maximum(m[:, 1:], (k[:, 1:] + k[:, :-1]) / 2); m[:, :-1] = np.maximum(m[:, :-1], (k[:, 1:] + k[:, :-1]) / 2); k = m
    return X + k[..., None] * n
def unit3(S, X):
    """normals of the rest garment at a grid of points"""
    N = np.zeros_like(X)
    for u in np.ndindex(*X.shape[:2]): _, _, k, _ = S.bvh.find_nearest(Vector(X[u])); N[u] = unit(S.NP[S.T[k]].mean(0))
    return N
def outward(Y, ref):
    """smooth normals of a grid, on the side of ref"""
    a = np.gradient(Y, axis=0); b = np.gradient(Y, axis=1); N = np.cross(a, b); N *= np.sign((N * ref).sum(2, keepdims=True).mean()) or 1; N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    for _ in range(12): N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4; N[:, 1:-1] = (N[:, :-2] + 2 * N[:, 1:-1] + N[:, 2:]) / 4
    return N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
def settle(S, Y, ref, gap, it=10):
    """a loose collar: gets smooth, but always stays in front of the draped garment"""
    b = BVHTree.FromPolygons(S.Q.tolist(), S.T.tolist()); Y = Y.copy()
    for i in range(it):
        N = outward(Y, ref)
        if i < it - 1: Z = Y.copy(); Z[2:-2] = (Y[1:-3] + 2 * Y[2:-2] + Y[3:-1]) / 4; Y = Z.copy(); Y[2:-2, 1:-1] = (Z[2:-2, :-2] + 2 * Z[2:-2, 1:-1] + Z[2:-2, 2:]) / 4
        k = np.zeros(Y.shape[:2])
        for u in np.ndindex(*k.shape):
            c, _, _, d = b.ray_cast(Vector(Y[u] + N[u] * .045), Vector(-N[u]), .075)
            if c is not None: k[u] = np.clip(gap + .045 - d, 0, .035)
        q = k.copy(); q[1:-1] = np.maximum(k[1:-1], (k[:-2] + k[2:]) / 2); q[:, 1:-1] = np.maximum(q[:, 1:-1], (q[:, :-2] + q[:, 2:]) / 2); Y = Y + q[..., None] * N
    return Y, outward(Y, ref)
def button(D, S, mat, p, r=.0075):
    q, n, w, _ = S.near(p, .0025); u = unit(np.cross(n, [0.3, 0, 1])); v = np.cross(n, u); a = np.linspace(0, 2 * np.pi, 15)[:-1]; X = np.array([[q + n * d + (u * np.cos(t) + v * np.sin(t)) * r * k for d, k in ((-.002, 1), (.0012, 1), (.0030, .72), (.0036, .05))] for t in a]); D.grid(mat, X, np.repeat(w[None], len(a), 0), closed=True, flip=True)
def neck_loop(P, F, B):
    L = [l for l in G.loops(F) if len(l) > 8]; return max(L, key=lambda l: P[l][:, 2].mean() - 10 * (np.abs(P[l][:, 0]).max() > .10 * B.H))
def uniform(D, S, c, mat, collar="p_white"):
    B = c.B; H = B.H; P, F = S.P, S.F; l = neck_loop(P, F, B); q = P[l]; cen = q.mean(0); a = np.arctan2(q[:, 0], -q[:, 1] + cen[1]); o = np.argsort(a); q, w = q[o], S.W[l][o]; W = w; T = np.array([0, .012, 1.0])
    if np.linalg.norm(q[0] - q[1]) > 0: pass
    ht = .025 * H / 1.17 * (1.0 if c.child else .92); R = c.base; rad = q - cen; rad[:, 2] = 0; rad /= np.linalg.norm(rad, axis=1, keepdims=True); zq = q[:, 2] * .35 + q[:, 2].mean() * .65 - .006; q = np.c_[q[:, :2], zq]
    pr = [(-.012, .004), (0, .0015), (.45, .0005), (.94, -.001), (1.0, -.0025), (1.0, -.0045), (.5, -.0045)]; X = np.stack([q + T * (ht * a if a > 0 else a) + rad * b for a, b in pr], 1); X2 = R.skin(X.reshape(-1, 3), np.repeat(W, len(pr), 0)).reshape(X.shape); D.grid(mat, X2, W, closed=True, flip=True)
    z0, z1 = q[np.abs(q[:, 0]).argmin()][2] - .010, P[:, 2].min() + .012; Z = np.linspace(z0, z1, 26); fr = [S.ray([.004, -1, z], [0, 1, 0]) for z in Z]; fr = [p for p in fr if p is not None]; ribbon(D, S, mat, fr, .026, .0016, [np.array([1.0, 0, 0])] * len(fr))
    for z in np.linspace(z0 - .016, z1 + (z0 - z1) * .10, 5): p = S.ray([.004, -1, z], [0, 1, 0]); p is not None and button(D, S, "p_brass", p, .0072 if c.child else .0088)
    for sx, zz, ww in ((1, B.zn - .20 * H, .052),) if c.child else ((1, B.zn - .165 * H, .058), (-1, B.zn - .165 * H, .058), (1, B.zp + .02 * H, .075), (-1, B.zp + .02 * H, .075)): x = sx * .055 * H; pts = [S.ray([x + d, -1, zz], [0, 1, 0]) for d in np.linspace(-ww * H / 1.17 * .8 / 2, ww * H / 1.17 * .8 / 2, 8)]; pts = [p for p in pts if p is not None]; len(pts) > 3 and ribbon(D, S, mat, pts, .030 * H / 1.17, .0014, [np.array([0, 0, 1.0])] * len(pts))
def kimono_collar(D, S, c, mat, white="p_white", w=.030, zend=None):
    """two bands from the nape over the shoulders, crossing in front, the left one above; white under-collar"""
    B = c.B; H = B.H; k = H / 1.17; w = w * k; nk = B.J["neck"]; zc = c.vz; zend = B.zw + .01 * H if zend is None else zend; hw = .052 * H
    for layer, sg in ((0, -1), (1, 1)):                                      # sg: side of the shoulder; +1 = the wearer's left, on top
        pts = []; T = B.T
        for t in np.linspace(0, 1, 14): a = np.pi * (1.028 - t * .648); pts.append([sg * np.sin(a) * hw * 1.02, nk[1] - np.cos(a) * hw * .92 - .004, B.zn + .014 * H - .030 * H * t ** 2])
        p0 = np.array(pts[-1]); x1 = -sg * .062 * H
        for t in np.linspace(0, 1, 22)[1:]: x = p0[0] + (x1 - p0[0]) * t; z = p0[2] + (zend - p0[2]) * t ** .92; q = S.ray([x, -1, z], [0, 1, 0]); pts.append([x, np.nan, z] if q is None or q[1] > nk[1] - .012 else q)       # through the open neck the ray would meet the back: bridge it
        pts = np.array(pts, float); bad = np.isnan(pts[:, 1]); pts[bad, 1] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], pts[~bad, 1]); d = np.gradient(pts, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); cen = np.array([0, nk[1], 0]); out = pts - cen; out[:, 2] = 0; out /= np.linalg.norm(out, axis=1, keepdims=True); sd = np.cross(d, out) * -sg; sd /= np.linalg.norm(sd, axis=1, keepdims=True)
        # posed directly from the rest pose (the neck area does not drape), blended to the draped garment lower down
        W = np.array([S.near(p)[2] for p in pts]); rest = c.base.skin(pts, W); A, N = [], []
        for i, p in enumerate(pts): q, n, _, cc = S.near(p); f = np.clip((np.linalg.norm(cc - p) - .004) / .012, 0, 1) if i < 22 else 0; A.append(q * (1 - f) + rest[i] * f); N.append(n)
        A = np.array(A); 
        for _ in range(3): A[1:-1] = (A[:-2] + 2 * A[1:-1] + A[2:]) / 4
        dd = np.gradient(A, axis=0); dd /= np.linalg.norm(dd, axis=1, keepdims=True); N = np.array(N); fw = unit(c.base.D["spine01"] @ np.array([0, -1.0, .35])); nb = (N @ fw) < .45; nb[:12] = False; N[nb] = fw + np.outer(A[nb, 0] * 6, [1.0, 0, 0])      # the edge of the opening is rolled in: its normals are of no use
        for _ in range(5): N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4; N /= np.linalg.norm(N, axis=1, keepdims=True)
        ctr = c.base.skin(np.array([[0, nk[1], B.zn]]), W[:1])[0]; o = A - ctr; ax = c.base.D["spine01"] @ np.array([0, 0, 1.0]); o -= np.outer(o @ ax, ax); o /= np.linalg.norm(o, axis=1, keepdims=True); bl = np.clip((np.arange(len(A)) - 10) / 8, 0, 1)[:, None]; N = N * bl + (o * .8 + ax * .35) * (1 - bl); N -= dd * (N * dd).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True); s1 = np.cross(dd, N) * sg
        e = .0035 + .0028 * layer; bv = BVHTree.FromPolygons(S.Q.tolist(), S.T.tolist()); hh = np.zeros(len(A))      # the bands lie on the draped cloth, never below it
        for i in range(11, len(A)):
            for a in (-.6, -.3, 0, .3, .55, .8, .98):
                o_ = A[i] + s1[i] * (a * w) + N[i] * .055; c_, _, _, d_ = bv.ray_cast(Vector(o_), Vector(-N[i]), .075)
                if c_ is not None: hh[i] = max(hh[i], np.clip(.055 - d_, 0, .030))
        for _ in range(2): hh[1:-1] = np.maximum(hh[1:-1], (hh[:-2] + hh[2:]) / 2)
        for _ in range(2): hh[1:-1] = (hh[:-2] + 2 * hh[1:-1] + hh[2:]) / 4
        A = A + N * hh[:, None]; X = np.stack([A + s1 * (a * w) + N * b for a, b in ((-.62, e - .003), (-.60, e), (-.5, e + .0018), (0, e + .0022), (.5, e + .0018), (.56, e), (.56, e - .003))], 1); mm = len(A) if layer else 14 + int(21 * np.clip((p0[2] - c.vz) / max(p0[2] - zend, 1e-6), .1, 1)) + 2; D.grid(mat, X[:mm], W[:mm], flip=sg > 0)
        m = 14 + int(21 * np.clip((p0[2] - c.vz) / max(p0[2] - zend, 1e-6), .1, 1)) + (0 if layer else -2); X = np.stack([A[:m] + s1[:m] * (a * w) + N[:m] * b for a, b in ((.40, e - .0022), (.80, e - .0015), (.98, e - .002), (.98, e - .0038))], 1); D.grid(white, X, W[:m], flip=sg > 0)
def belt(D, S, c, mat, z0, z1, off=.006, n=64, sag=.0):
    a = np.linspace(-np.pi, np.pi, n, endpoint=False); cen = np.array([0, S.P[:, 1].mean(), 0]); Zs = np.linspace(z0, z1, 7); X, W = np.zeros((n, 9, 3)), []; bulge = [.0, .7, 1.0, .82, 1.0, .75, .0]
    for i, t in enumerate(a):
        d = np.array([np.sin(t), -np.cos(t), 0]); ws = None
        for k, z in enumerate(Zs): p = S.ray(cen + [0, 0, z], d); p = cen + [0, 0, z] + d * .1 if p is None else p; q, nn, w, _ = S.near(p, off * (.35 + .65 * bulge[k])); X[i, k + 1] = q; ws = w if k == 3 else ws
        W.append(ws)
    for _ in range(2): X = (np.roll(X, 1, 0) + 2 * X + np.roll(X, -1, 0)) / 4
    cc = X[:, 1:8].mean((0, 1)); X[:, 0] = X[:, 1] + (cc - X[:, 1]) * .08; X[:, 8] = X[:, 7] + (cc - X[:, 7]) * .08; D.grid(mat, X, np.array(W), closed=True, flip=True); return X
def bow(D, S, c, mat, z, girl=True):
    """soft bow of the sash at the back: two loops, knot, two tails"""
    H = c.B.H / 1.17; p = S.ray([0, 1, z], [0, -1, 0]); q, n, w, _ = S.near(p, .010); up = unit(c.base.D["spine03"] @ np.array([0, 0, 1.0])); n = unit(n - up * (n @ up)); x = np.cross(up, n); W = np.repeat(w[None], 40, 0); R = c.R
    for sg in (-1, 1):
        t = np.linspace(0, 2 * np.pi, 21); L = (.082 if girl else .060) * H; hh = .020 * H; droop = R.uniform(.25, .5); P = np.array([q + x * sg * L * (1 - np.cos(a)) / 2 - up * droop * L * ((1 - np.cos(a)) / 2) ** 1.5 + n * (.010 + hh * (np.sin(a) * .8 + .8) * (.3 + .7 * (1 - np.cos(a)) / 2)) for a in t]); wd = (.018 + .034 * ((1 - np.cos(t)) / 2) ** .7) * H * (1 if girl else .75); X = np.stack([P + up * wd[:, None] * k + n * (.004 * H * (1 - abs(k) * 1.6) + .0025 * np.sin(3 * t + k * 5))[:, None] for k in np.linspace(-1, 1, 7)], 1); D.grid(mat, X, np.repeat(w[None], 21, 0), flip=sg > 0)
        t = np.linspace(0, 1, 9); L = R.uniform(.10, .15) * H; P = np.array([q + n * (.012 + .010 * np.sin(a * 3)) + x * sg * (.008 + .030 * a) * H - up * L * a for a in t]); wd = (.014 + .018 * t) * H; X = np.stack([P + x * wd[:, None] * k + n * (.004 * np.cos(k * 4 + 3 * t))[:, None] for k in np.linspace(-1, 1, 5)], 1); D.grid(mat, X, np.repeat(w[None], 9, 0))
    a = np.linspace(0, 2 * np.pi, 13)[:-1]; X = np.stack([[q + n * (.014 + .016 * np.cos(b)) * 1.0 + up * .020 * H * np.sin(b) + x * k * .014 * H * (1 - .12 * abs(k)) for k in (-1, -.5, 0, .5, 1)] for b in a]); D.grid(mat, X, np.repeat(w[None], 12, 0), closed=True)
def sailor(D, S, c, mat="p_navy"):
    """square collar at the back, V in front, two white lines, scarf"""
    B = c.B; H = B.H; k = H / 1.17; nk = B.J["neck"]; hw = .044 * H; xs = np.linspace(-1, 1, 41); wb = .122 * k; zt = B.zn + .004 * H; zb = c.vz - .014 * H
    for off, a0, a1, m in ((.0070, 0, 1, mat),):
        X, W = [], []
        for u in xs:                                                         # V front point - left shoulder - back - right shoulder - V front point
            row, ws = [], None; t = np.clip((abs(u) - .42) / .58, 0, 1); sg = np.sign(u) if u else 1
            for v in np.linspace(a0, a1, 13 if a0 == 0 else 3):
                if t > 0:                                                    # front strip along the edge of the V, broad on the shoulder
                    ex = hw * (1 - t) ** .75 * 1.02; ez = zt + (zb - zt) * t; wd = (wb - hw) * (1 - t) ** .6 + .010 * k; q = S.ray([sg * (ex + wd * v), -1 if t > .12 else nk[1] + .002, ez - .020 * k * v if t > .12 else 2], [0, 1, 0] if t > .12 else [0, 0, -1])
                else: a = u / .42; x = a * (hw + (wb - hw) * min(.25 + v * 2.6, 1) * (v > .05)); q = S.ray([x, 1, zt - .002 - (.150 * k) * v - .012 * abs(a) * (1 - v)], [0, -1, 0]) if v > .10 else np.array([a * hw, nk[1] + hw * np.sqrt(max(1 - a * a * .92, 0)) + .004, zt])
                q = np.array([sg * hw, nk[1], zt - .01]) if q is None else q; row.append(q)
            X.append(row)
        X = np.array(X); i0 = int(np.nonzero(np.abs(xs) <= .42)[0][0]); i1 = int(np.nonzero(np.abs(xs) <= .42)[0][-1]); mid = lambda a, b: [a + (b - a) * f for f in (np.arange(1, 7) / 7)]      # the corner between front strip and back panel: more rows, all laid on the blouse
        X = np.array(list(X[:i0]) + mid(X[i0 - 1], X[i0]) + list(X[i0:i1 + 1]) + mid(X[i1], X[i1 + 1]) + list(X[i1 + 1:]))
        for _ in range(2): X[1:-1] = (X[:-2] + 2 * X[1:-1] + X[2:]) / 4
        Y = np.zeros_like(X); Z = np.zeros_like(X); W = []; ref = np.zeros_like(X); arm = np.zeros(X.shape[:2])
        for i in range(len(X)):
            for q in range(X.shape[1]): Y[i, q], n, w, Z[i, q] = S.near(X[i, q], off); ref[i, q] = n; arm[i, q] = sum(w[h.BI[b_ + e_]] for b_ in ('upperarm01', 'upperarm02', 'shoulder01') for e_ in ('.L', '.R') if b_ + e_ in h.BI); q or W.append(w)
        W_ = np.array(W); T_ = c.base.skin((X + unit3(S, X) * off).reshape(-1, 3), np.repeat(W_, X.shape[1], 0)).reshape(X.shape); f = np.clip(arm * 2.5, 0, 1)
        for _ in range(4): f[1:-1] = (f[:-2] + 2 * f[1:-1] + f[2:]) / 4; f[:, 1:-1] = (f[:, :-2] + 2 * f[:, 1:-1] + f[:, 2:]) / 4
        Y = Y * (1 - f[..., None]) + T_ * f[..., None]                       # near the arm the collar follows the trunk, not the sleeve
        Y, N = settle(S, Y, ref, .0055, 7); D.grid(m, Y, np.array(W), flip=True)
        for b0, b1 in ((.78, .82), (.89, .93)):                              # the two white lines lie on the collar itself
            L = []
            for v in np.linspace(b0, b1, 3): e = v * (Y.shape[1] - 1); e0 = int(e); L.append(Y[:, e0] * (1 - e + e0) + Y[:, min(e0 + 1, Y.shape[1] - 1)] * (e - e0) + N[:, e0] * .0016)
            D.grid("p_white", np.stack(L, 1), np.array(W), flip=True)
        if a0 == 0:                                                          # the blouse below the collar cannot be seen: take it away, so it never shows through
            nc = Y.shape[1]; cf = [[a * nc + b, (a + 1) * nc + b, (a + 1) * nc + b + 1, a * nc + b + 1] for a in range(len(Y) - 1) for b in range(nc - 1)]; bv = BVHTree.FromPolygons(Y.reshape(-1, 3).tolist(), cf); ne = [bv.find_nearest(Vector(q)) for q in S.Q.tolist()]; hid = np.array([e[0] is not None and e[3] < .013 and 1 <= e[2] % (nc - 1) < nc - 5 and 2 * (nc - 1) < e[2] < len(cf) - 2 * (nc - 1) for e in ne]); hid |= np.array([e[0] is not None and e[2] % (nc - 1) == 0 and e[3] < .030 for e in ne]) & (S.P[:, 1] > nk[1] - .012 * k); d = D.d["p_blouse"]; keep = [not all(v < len(hid) and hid[v] for v in f) for f in d[1]]; uv = np.concatenate(d[3]); cnt = np.cumsum([0] + [len(f) for f in d[1]]); d[3] = [np.concatenate([uv[cnt[i]:cnt[i + 1]] for i, q in enumerate(keep) if q])]; d[1] = [f for f, q in zip(d[1], keep) if q]
    p = S.ray([0, -1, c.vz - .020 * H], [0, 1, 0]); q, n, w, _ = S.near(p, .006); up = unit(c.base.D["spine02"] @ np.array([0, 0, 1.0])); x = np.cross(n, up)
    for sg in (-1, 1): t = np.linspace(0, 1, 9); P = np.array([q + n * .006 * np.sin(a * 3) + x * sg * (.004 + .024 * a) * k - up * .095 * k * a for a in t]); wd = (.006 + .015 * t) * k; X = np.stack([P + x * wd[:, None] * v + n * .003 * np.cos(v * 4) for v in np.linspace(-1, 1, 5)], 1); X = above(S, X, n, .0035); D.grid("p_scarf", X, np.repeat(w[None], 9, 0), flip=True)
    a = np.linspace(0, 2 * np.pi, 11)[:-1]; X = np.stack([[q + n * .010 * (.5 + np.cos(b) * .7) + up * .010 * k * np.sin(b) + x * v * .010 * k for v in (-1, 0, 1)] for b in a]); D.grid("p_scarf", X, np.repeat(w[None], 10, 0), closed=True)
# ---------------------------------------------------------------------- hair
def curves(name, P, sizes, radius, mat, tip=.3):
    c = bpy.data.hair_curves.new(name); c.add_curves([int(k) for k in sizes]); c.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel()) if "position" in c.attributes else c.points.foreach_set("position", P.astype(np.float32).ravel()); t = np.concatenate([np.linspace(0, 1, k) for k in sizes]); r = radius * (1 - (1 - tip) * np.clip((t - .7) / .3, 0, 1)); a = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT"); a.data.foreach_set("value", r.astype(np.float32)); c.materials.append(bpy.data.materials[mat]); o = bpy.data.objects.new(name, c); coll("People").objects.link(o); return o
def head_mesh(c): m = (h.WT[:, h.BI["head"]] + h.WT[:, h.BI["jaw"]] + h.WT[:, h.BI["neck03"]]) > .5; F = BF[m[BF].all(1)]; return F
def scalp_points(c, n, R, thr=.35):
    V = c.V; s = MASK["scalp"]; F = BF[(s[BF] > .02).any(1)]; T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); a = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); A = np.linalg.norm(a, axis=1); k = R.choice(len(T), int(n * 1.6), p=A / A.sum()); u = R.random((len(k), 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); w = np.c_[1 - u.sum(1), u]; p = (V[T[k]] * w[..., None]).sum(1); nn = G.normals(V[:13380], BF); q = (nn[T[k]] * w[..., None]).sum(1); q /= np.linalg.norm(q, axis=1, keepdims=True); d = (s[T[k]] * w).sum(1); m = R.random(len(k)) < np.clip((d - thr) / .3 + .1, 0, 1); return p[m][:n], q[m][:n]
def shaved(c, n=24000):
    R = np.random.default_rng(c.c["seed"] + 5); p, q = scalp_points(c, n, R, .30); J = c.r.J; dn = unit([0, -.25, -1]); d = q + .5 * dn + R.normal(0, .22, q.shape); d /= np.linalg.norm(d, axis=1, keepdims=True); L = R.uniform(.0028, .0050, len(p))[:, None]; P = np.stack([p - q * .0006, p + d * L * .5, p + d * L + dn * L * .12], 1); return P.reshape(-1, 3), np.full(len(p), 3), .00012
def flow(c, n, R, comb, stop, step=.0105, m=30, lift=(.003, .012), grav=.16, clump=.35):
    """strands that follow the skull (comb direction) and then hang; stop(p, az) -> True where the hair is cut"""
    V = c.V; F = head_mesh(c); F = F[(MASK['ears'][F] < .25).all(1)]; s = MASK["scalp"]; bvh = BVHTree.FromPolygons(V.tolist(), F.tolist()); p, q = scalp_points(c, n, R, .30); J = c.r.J; out, sz = [], []; ctr = (J["l-eye"] + J["r-eye"]) / 2; ctr = np.array([0, ctr[1] + .072 * c.B.H / 1.17, ctr[2] + .02]); az0 = np.degrees(np.arctan2(np.abs(p[:, 0]), -(p[:, 1] - ctr[1])))
    for i in range(len(p)):
        x = p[i]; nrm = q[i]; d = unit(nrm * .5 + comb(x, ctr, az0[i], R)); off = R.uniform(*lift); st = [x - nrm * .001]; cut = stop(x, az0[i], R); wv = R.normal(0, .06, 3)
        for k in range(m):
            y = x + d * step; near = bvh.find_nearest(Vector(y), .06)
            if near[0] is not None:
                c0, n0 = np.array(near[0]), np.array(near[1]); e = (y - c0) @ n0; o = off * min((k + 1) / 4, 1) + .0012
                if e < o: y = y + n0 * (o - e); d = d - n0 * min(d @ n0, 0) * 1.0
                elif e < .03 and k < 9: y = y - n0 * (e - o) * .35
            nd = y - x; x = y; st.append(x); d = unit(unit(nd) * (1 - grav) + (comb(x, ctr, az0[i], R) * .6 + np.array([0, 0, -1.0]) * .6) * grav + wv * .08)
            az = np.degrees(np.arctan2(abs(x[0]), -(x[1] - ctr[1]))); cut = max(cut, stop(x, az, R)) if az < 50 else cut
            if x[2] < cut: a, b = st[-2], st[-1]; t = (a[2] - cut) / max(a[2] - b[2], 1e-6); st[-1] = a + (b - a) * np.clip(t, .05, 1); break
        out.append(np.array(st)); sz.append(len(st))
    return np.concatenate(out), np.array(sz)
def bob(c, n=9000):
    """straight cut with a fringe (okappa)"""
    R = np.random.default_rng(c.c["seed"] + 5); H = c.B.H / 1.17; J = c.r.J; ey = J["l-eye"][2]; brow = ey + R.uniform(.014, .021) * H; back = J["mouth"][2] + R.uniform(-.030, -.008) * H; whorl = lambda ctr: ctr + np.array([0, .035 * H, .11 * H])
    def comb(x, ctr, az, R): w = whorl(ctr); d = x - w; d[2] = -abs(d[2]) * .6 - .02; return unit(d)
    def stop(x, az, R): return brow + R.normal(0, .0012) if az < 48 else back + R.normal(0, .0016) + (.010 * H if az < 75 else 0)
    P, s = flow(c, n, R, comb, stop); return P, s, .00017
def parted(c, n=9500):
    """short man's hair, parted at the wearer's left, or a woman's hair drawn back into a bun"""
    R = np.random.default_rng(c.c["seed"] + 5); J = c.r.J; H = 1.17; ey = J["l-eye"][2]
    def comb(x, ctr, az, R): t = np.clip((x[2] - ey - .045) / .03, 0, 1); a = np.array([-.75 if x[0] < .032 else .6, .75, -.05]); return unit(a * t + np.array([0, .55, -.8]) * (1 - t))
    p, q = scalp_points(c, n, R, .30); d = np.array([comb(x, None, 0, R) for x in p]); t = np.clip((p[:, 2] - ey - .040) / .04, 0, 1)[:, None]; L = (.009 + .040 * t) * R.uniform(.8, 1.1, (len(p), 1)); d = d - q * (d * q).sum(1, keepdims=True); d /= np.linalg.norm(d, axis=1, keepdims=True); P = np.stack([p - q * .001 + 0 * d] + [p + d * L * u + q * (.003 + .009 * t * np.sin(np.pi * min(u + .18, 1)) + .0015 * u) + R.normal(0, .0008, p.shape) * u - q * L * L * u * u * 5.0 for u in (.2, .45, .7, 1.0)], 1); return P.reshape(-1, 3), np.full(len(p), 5), .00013
def bun(c, n=11000):
    R = np.random.default_rng(c.c["seed"] + 5); J = c.r.J; ey = (J["l-eye"] + J["r-eye"]) / 2; knot = np.array([0, ey[1] + .175, ey[2] + .045]); p, q = scalp_points(c, n, R, .30); out = []; ctr = np.array([0, ey[1] + .080, ey[2] + .025])
    for i in range(len(p)):
        a = p[i]; b = knot + np.array([a[0] * .25, -.024, np.clip((a[2] - knot[2]) * .25, -.018, .018)]) + R.normal(0, .003, 3); t = np.linspace(0, 1, 11)[:, None]; hi = np.clip((a[2] - ey[2] + .02) / .10, 0, 1); puff = (.005 + .013 * hi) * R.uniform(.70, 1.0); X = a * (1 - t) + b * t; r0 = np.linalg.norm(a - ctr); r1 = np.linalg.norm(b - ctr); dd = X - ctr; X = ctr + dd / np.linalg.norm(dd, axis=1, keepdims=True) * (r0 * (1 - t) + r1 * t + puff * np.sin(np.pi * t ** .62)); X[0] = a - q[i] * .001; out.append(X)
    P = [np.concatenate(out)]; s = [np.full(len(p), 11)]; m = 2600; th = R.uniform(0, 6.28, m); rr = .030 * np.sqrt(R.random(m)) + .006; ph = R.uniform(0, 6.28, m); K = []
    for i in range(m): t = np.linspace(0, 2.2, 9); a = th[i] + t; g = .012 * np.cos(ph[i]); r = rr[i] + .003 * np.sin(ph[i]); K.append(np.stack([knot[0] + r * np.cos(a), knot[1] + np.sqrt(np.maximum(.034 ** 2 - r * r * .85, 1e-6)) * .75 * (1 if np.cos(ph[i]) > -.6 else -1) + 0 * a, knot[2] + r * np.sin(a)], 1))
    P.append(np.concatenate(K)); s.append(np.full(m, 9)); return np.concatenate(P), np.concatenate(s), .00013
def brows(c, n=330):
    R = np.random.default_rng(c.c["seed"] + 9); V = c.V; F = head_mesh(c); bvh = BVHTree.FromPolygons(V.tolist(), F.tolist()); out = []; k = np.linalg.norm(c.r.J["l-eye"] - c.r.J["r-eye"]) / .054; up = R.uniform(-.001, .002); wide = 1.0 if c.c["sex"] == "male" else .75
    for q in ("l-eye", "r-eye"):
        e = c.r.J[q]; sg = np.sign(e[0])
        for i in range(n):
            t = R.random(); x = e[0] + sg * (-.0125 + .031 * t) * k; z = e[2] + (.0128 + up + .0032 * np.sin(np.pi * min(t * .85 + .05, 1)) - .003 * t ** 3) * k + R.normal(0, .0015) * k * wide * (1.15 - .8 * t); hit = bvh.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)))
            if hit[0] is None: continue
            p, m = np.array(hit[0]), np.array(hit[1]); d = unit(np.array([sg * 1.0, 0, .45 - .8 * t]) + R.normal(0, .12, 3)); d = unit(d - m * (d @ m) + m * .22); L = R.uniform(.004, .0065) * k; out.append(np.stack([p - m * .0003, p + d * L * .5, p + d * L - m * .0006]))
    return np.concatenate(out), np.full(len(out), 3), .00011
# ---------------------------------------------------------------------- one person
def eyeball(name, r):
    U = np.r_[0, np.linspace(3, 60, 26), 75, 95, 120]; n = 28; V, F, uv = [], [], []
    for u in U:
        a = np.radians(u); b = .0 if u > 30 else .045 * r * (1 - (u / 30) ** 2)
        for k in range(n): t = 2 * np.pi * k / n; V.append([r * np.sin(a) * np.cos(t), -(r * np.cos(a) + b), r * np.sin(a) * np.sin(t)])
    for i in range(len(U) - 1):
        for k in range(n): j = (k + 1) % n; F.append([i * n + k, i * n + j, (i + 1) * n + j, (i + 1) * n + k]); uv += [(U[i], k / n), (U[i], (k + 1) / n), (U[i + 1], (k + 1) / n), (U[i + 1], k / n)]
    return newmesh(name, V, F, ["p_eye"], uv=np.array(uv))
def neckline(p, Q, B, it=14):
    """the edge of the neck opening follows the quads of the pattern: make it a smooth curve"""
    l = neck_loop(p["P"], p["F"], B); Q = Q.copy(); q = Q[l]
    for _ in range(it): q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
    Q[l] = q; e, _ = G.edges(p["F"]); near = np.zeros(len(Q), bool); near[l] = True
    for _ in range(2): near[e[near[e].any(1)].ravel()] = True
    near[l] = False
    for _ in range(4): a = np.zeros_like(Q); n = np.zeros(len(Q)); [np.add.at(a, e[:, i], Q[e[:, 1 - i]]) for i in (0, 1)]; [np.add.at(n, e[:, i], 1) for i in (0, 1)]; Q[near] = (Q[near] + a[near] / n[near][:, None]) / 2
    return Q
def waist(D, K, grid, mat):
    """the band goes on inside the blouse: no view into an empty skirt"""
    n = grid[1]; r = K.Q[:n]; c = r.mean(0); up = unit(np.linalg.svd(r - c)[2][2]); up = up if up[2] > 0 else -up; D.grid(mat, np.stack([r + (c - r) * a + up * b for a, b in ((.03, -.006), (.12, -.002), (.24, .006), (.40, .016), (.65, .022), (.97, .024))], 1), K.W[:n], closed=True)
def tuck(d, c, off=.004):
    """the blouse goes into the skirt"""
    P, Q = c.parts[0]["P"], d["p0"]; S = BVHTree.FromPolygons(d["p1"].tolist(), c.parts[1]["F"].tolist()); I = np.nonzero((P[:, 2] < c.B.zw + (.004 if c.child else .066) * c.B.H) & (c.parts[0]["at"] < .3))[0]; X = Q.copy()
    for i in I:
        c0, n0, k, dd = S.find_nearest(Vector(Q[i].tolist()))
        if c0 is None or dd > .08: continue
        c0, n0 = np.array(c0), np.array(n0); e = (Q[i] - c0) @ n0
        if e > -off: X[i] = Q[i] - n0 * (off + e)
    d["p0"] = X
class Person:
    def __init__(s, cid, pose=None):
        s.c = c = PP.Char(cid, pose); s.M = c.place(); R = np.random.default_rng(c.c["seed"] + 3); g = c.c["garment"]; tn = c.c["tone"]; V = c.V; B = c.B; H = B.H; s.sk = int(R.integers(0, 3)) if c.child else (0 if c.c["sex"] == "male" else 2); s.cl = []; s.rig = []
        # ---- draped clothes and their details
        d = dict(np.load(os.path.join(PP.CLOTH, "%s_%s.npz" % (cid, c.c["pose"])))); D = Dress(); surf = {}; g in ("sailor", "hakama") and tuck(d, c, .004 if g == "sailor" else .010); mt = dict(uniform="p_uni%d" % tn, suit="p_suit", kimono=("p_kb%d" if c.c["sex"] == "male" else "p_kg%d") % tn, sailor="p_blouse", hakama="p_haori")[g]
        for k, p in enumerate(c.parts):
            F_, U_ = p["F"], p["uv"]
            if k == 0 and g in ("sailor", "hakama"): m_ = ~(p["P"][F_][:, :, 2] < B.zw + (-.014 if g == "sailor" else .054) * H).all(1); F_, U_ = F_[m_], U_.reshape(-1, 4, 2)[m_].reshape(-1, 2)
            Q = d["p%d" % k].astype(float) if "p%d" % k in d else c.base.skin(p["P"], p["W"]); Q = neckline(p, Q, B) if k == 0 and g == "sailor" else Q; S = Surf(p["P"], Q, p["F"], p["W"]); surf[p["name"]] = S; D.add(mt if k == 0 or g != "hakama" and g != "sailor" else ("p_hakama" if g == "hakama" else "p_skirt%d" % (tn % 3)), Q, F_, p["W"], U_)
        import pickle, glob; ck = os.path.join(h.HERE, "work", "dress", "%s_%s.pkl" % (cid, c.c["pose"])); os.makedirs(os.path.dirname(ck), exist_ok=True); src = [os.path.join(os.path.dirname(os.path.abspath(__file__)), f) for f in ("people_build.py", "people.py", "garments.py", "human.py")] + [os.path.join(PP.CLOTH, "%s_%s.npz" % (cid, c.c["pose"]))]; fresh = os.path.exists(ck) and os.path.getmtime(ck) > max(os.path.getmtime(f) for f in src)
        if fresh: D.d = pickle.load(open(ck, "rb"))
        else:
            S = surf["top"]; s.surf = surf
            if g in ("uniform", "suit"): uniform(D, S, c, mt)
            elif g == "kimono": kimono_collar(D, S, c, "p_navy" if c.c["sex"] == "male" and tn % 2 else mt); girl = c.c["sex"] == "female"; belt(D, S, c, ("p_og%d" if girl else "p_ob%d") % ((tn + 2) % 6), B.zw - (.030 if girl else .022) * H, B.zw + (.038 if girl else .020) * H, .007); waist(D, surf["skirt"], c.parts[1]["grid"], mt); bow(D, S, c, ("p_og%d" if girl else "p_ob%d") % ((tn + 2) % 6), B.zw + .008 * H, girl)
            elif g == "hakama": kimono_collar(D, S, c, mt, w=.034, zend=B.zw + .05 * H); K = surf["skirt"]; belt(D, S, c, "p_hakama", B.zw + .045 * H, B.zw + .070 * H, .016)
            else: sailor(D, S, c); belt(D, surf["skirt"], c, "p_skirt%d" % (tn % 3), B.zw - .030 * H, B.zw - .002 * H, .005); waist(D, surf["skirt"], c.parts[1]["grid"], "p_skirt%d" % (tn % 3))
            pickle.dump(D.d, open(ck, "wb"))
        s.build_cloth(D)
        # ---- skin: head, hands, lower legs, a little of the chest under the collar
        W = h.WT; w = lambda *b: sum(W[:, h.BI[k]] for k in b); vis = w("head", "jaw", "neck01", "neck02", "neck03") > .30; ex = lambda pre: w(*[k for k in h.ORDER if k.startswith(pre)]); hand = ex("wrist") + ex("finger") + w("lowerarm02.L", "lowerarm02.R", "lowerarm01.L", "lowerarm01.R") + (w("upperarm02.L", "upperarm02.R") if g in ("kimono", "hakama") else 0) > .5; leg = np.zeros(h.NV, bool) if not c.child else ex("lowerleg") + ex("foot") > .5
        chest = (V[:, 2] > (getattr(c, "vz", B.zn) - .03 * H)) & (np.abs(V[:, 0]) < .062 * H) & (V[:, 1] < B.J["neck"][1] + .02) & (ex("spine") + ex("clavicle") + w("neck01") > .5) if g not in ("uniform", "suit") else np.zeros(h.NV, bool); nape = (V[:, 2] > B.zn - .055 * H) & (np.abs(V[:, 0]) < .075 * H) & (V[:, 1] > B.J["neck"][1] - .02 * H) & (ex("spine") + ex("clavicle") + w("neck01") > .5) if g == "sailor" else chest; m = (vis | hand | leg | chest | nape); m[13380:] = False; F = BF[m[BF].all(1)]; fs = [("p_skin%d" % s.sk, F), ("p_lash", grp("helper-l-eyelashes-1", "helper-l-eyelashes-2", "helper-r-eyelashes-1", "helper-r-eyelashes-2")), ("p_teeth", grp("helper-upper-teeth", "helper-lower-teeth")), ("p_mouth", grp("helper-tongue"))]
        AF = np.concatenate([f for _, f in fs]); mi = np.concatenate([np.full(len(f), i) for i, (_, f) in enumerate(fs)]); u, inv = np.unique(AF, return_inverse=True); inv = inv.reshape(AF.shape); s.u = u; J = B.J; ls = np.nonzero(np.isin(u, np.concatenate([h.GRP[k] for k in h.GRP if 'eyelash' in k])))[0]; ld = np.nonzero(MASK['eyelids'] > .3)[0]; nr = ld[np.linalg.norm(V[u[ls]][:, None] - V[ld][None], axis=2).argmin(1)]; shr = lambda A: (lambda X: (X.__setitem__(ls, A[nr] * .72 + X[ls] * .28), X)[1])(A[u].copy()); e = (J["l-eye"] + J["r-eye"]) / 2; ck = np.zeros(h.NV)
        for q in ("l-eye", "r-eye"): x = J[q] + np.array([np.sign(J[q][0]) * .010, -.012, -.030]) * H / 1.17; ck = np.maximum(ck, np.exp(-(np.linalg.norm(V - x, axis=1) / .017) ** 2))
        ck = np.maximum(ck, .5 * np.exp(-(np.linalg.norm(V - np.array([0, J["mouth"][1] - .03, e[2] - .026]), axis=1) / .009) ** 2)); ck = np.maximum(ck, MASK["ears"] * .55); sc = MASK["scalp"] * (1.3 if c.child or c.c["sex"] == "female" else .9); col = np.stack([MASK["lips"] * (1.0 if c.child or c.c['sex'] == 'female' else .45), ck * (.75 if c.child else .3), sc], 1)[u]; s.skin = newmesh(cid + "_skin", shr(V), inv.tolist(), [f[0] for f in fs], mi, col=col, sub=1); s.Wu = W[u]; s.Vu = shr(V); s.Tu = {k: shr(v) for k, v in c.T.items()}
        # ---- eyes, hair: rigid with the head
        s.eyes = []
        for q, k in (("l-eye", "helper-l-eye"), ("r-eye", "helper-r-eye")): P = V[h.GRP[k]]; ce = (P.max(0) + P.min(0)) / 2; r = np.ptp(P, 0).mean() / 2; o = eyeball("%s_%s" % (cid, q), r * .985); s.eyes.append((o, ce))
        cache = os.path.join(h.HERE, "work", "hair", cid + ".npz"); os.makedirs(os.path.dirname(cache), exist_ok=True)
        if os.path.exists(cache): z = np.load(cache); Hs = [(z["P0"], z["s0"], float(z["r0"])), (z["P1"], z["s1"], float(z["r1"]))]
        else: Hs = [dict(male=shaved, female=bob)[c.c["sex"]](c) if c.child else (parted(c) if c.c["sex"] == "male" else bun(c)), brows(c)]; np.savez(cache, P0=Hs[0][0], s0=Hs[0][1], r0=Hs[0][2], P1=Hs[1][0], s1=Hs[1][1], r1=Hs[1][2])
        s.rigid = [curves("%s_hair%d" % (cid, i), P, z, r, "p_hair%s" % ("1" if c.c["seed"] % 3 == 0 else ""), tip=.8 if c.child and c.c["sex"] == "female" and i == 0 else .3) for i, (P, z, r) in enumerate(Hs)]; s.extra = []; s.gaze = (0, 0); s.props(); s.update(None)
    def build_cloth(s, D):
        for mat, (V, F, W, uv, n) in D.d.items(): V = np.concatenate(V); W = np.concatenate(W); W = W / W.sum(1, keepdims=True); o = newmesh("%s_%s" % (s.c.id, mat), V, F, [mat], uv=np.concatenate(uv), sub=1); s.cl.append((o, V, W))
    def props(s):
        """book in the hands, glasses, pointer, shoes"""
        c = s.c; k = c.c["pose"]
        if k == "read":
            V, F, mi, uv = book_mesh(); s.book = newmesh(c.id + "_book", V, F, ["n_book1" if c.c["seed"] % 2 else "n_book2", "n_page", "n_print"], mi, uv=uv); s.book.data.polygons.foreach_set("use_smooth", np.zeros(len(F), bool))
        if k == "write": s.pencil = newmesh(c.id + "_pencil", *stickmesh(.075, .0034), ["n_pencil"])
        if c.id == "t1":
            J = c.r.J; P, Z = [], []; bv = BVHTree.FromPolygons(c.V.tolist(), head_mesh(c).tolist())
            fy = min(J["l-eye"][1], J["r-eye"][1]) - .020; r = .0205
            for q in ("l-eye", "r-eye"): e = J[q]; a = np.linspace(0, 2 * np.pi, 33); P.append(np.stack([e[0] + r * np.cos(a), np.full(33, fy), e[2] - .002 + r * np.sin(a)], 1)); Z.append(33)
            w = abs(J["l-eye"][0]); a = np.linspace(-1, 1, 7); P.append(np.stack([a * (w - r), fy - .003 * (1 - a * a), J["l-eye"][2] + .004 + .003 * (1 - a * a)], 1)); Z.append(7); ear = np.array([.074, fy + .100, J["l-eye"][2] + .006])
            for sg in (-1, 1): a = np.linspace(0, 1, 9)[:, None]; A = np.array([sg * (w + r), fy, J["l-eye"][2] + .002]); C = ear * [sg, 1, 1]; Q = A * (1 - a) + C * a; Q[1:, 0] += sg * .006 * np.sin(np.pi * a[1:, 0] * .9); P.append(Q); Z.append(9)
            s.rigid.append(curves(c.id + "_glasses", np.concatenate(P), Z, .0008, "p_wire", tip=1.0)); s.stick = newmesh("t1_stick", *stickmesh(.75, .0042), ["n_bamboo"])
        if not c.child:
            X, F, W = [], [], []; male = c.c["sex"] == "male"
            for q in ("l", "r"):
                a = c.r.J[q + "-ankle"]; f = h.WT[:13380, h.BI["foot." + q.upper()]] > .5; P = c.V[:13380][f]; lo, hi = P[:, 1].min(), P[:, 1].max(); d = unit(P[P[:, 1] < lo + .05].mean(0) * [1, 1, 0] - P[P[:, 1] > hi - .05].mean(0) * [1, 1, 0]); sd = np.array([-d[1], d[0], 0]); hl = P[P[:, 1] > hi - .05].mean(0) * [1, 1, 0] - d * .034; L = (P @ d).max() - hl @ d + .014; m = 20; T = np.linspace(0, 1, 23); o = len(X); wd = np.interp(T, [0, .04, .15, .35, .55, .72, .88, .97, 1], [.012, .026, .034, .031, .041, .046, .036, .018, .004]); ht = np.interp(T, [0, .05, .2, .33, .45, .6, .8, .95, 1], [.055, .092, .098, .092, .078, .060, .046, .034, .020] if male else [.05, .088, .10, .095, .074, .052, .036, .024, .012])
                for t, w, z in zip(T, wd, ht):
                    c0 = hl + d * L * t
                    for k in range(m): b = 2 * np.pi * k / m; cz, sx = np.sin(b), np.cos(b); X.append(c0 + sd * w * np.sign(sx) * abs(sx) ** .75 + np.array([0, 0, -.022 + (z + .022) * (max(cz, 0) ** .8 if cz > 0 else 0) + (0 if cz > 0 else 0)]))
                    W.append(np.repeat(np.eye(len(h.ORDER))[h.BI["foot." + q.upper()]][None], m, 0))
                F += [[o + i * m + k, o + (i + 1) * m + k, o + (i + 1) * m + (k + 1) % m, o + i * m + (k + 1) % m] for i in range(22) for k in range(m)] + [[o + k for k in range(m)], [o + 22 * m + k for k in range(m)][::-1]]
            X = np.array(X); s.shoe = (newmesh(c.id + "_shoes", X, F, ["p_shoe" if male else "p_tabi"], sub=1), X, np.concatenate(W))
    def headmat(s, r): P = r.fk(); M = np.eye(4); M[:3, :3] = r.D["head"]; M[:3, 3] = P["head"] - r.D["head"] @ r.head["head"]; return s.M @ M
    def update(s, t, mouth=0.0, blink=0.0, gaze=None):
        c = s.c; r = c.pose(t) if t is not None else c.base; s.r = r; R4 = s.M; tow = lambda X: X @ R4[:3, :3].T + R4[:3, 3]
        def setv(o, X): o.data.vertices.foreach_set("co", np.ascontiguousarray(X, np.float32).ravel()); o.data.update()
        V = s.Vu + s.Tu["open"] * mouth + s.Tu["close"] * blink; setv(s.skin, tow(r.skin(V, s.Wu)))
        if t is None: [setv(o, tow(V)) for o, V, W in s.cl]
        else:
            P0, P1 = c.base.fk(), r.fk()
            for o, V, W in s.cl:
                X = np.zeros_like(V)
                for b in h.ORDER:
                    w = W[:, h.BI[b]]; m = w > 1e-4
                    if m.any(): A = r.D[b] @ c.base.D[b].T; X[m] += w[m, None] * ((V[m] - P0[b]) @ A.T + P1[b])
                setv(o, tow(X))
        if hasattr(s, "shoe"): o, V, W = s.shoe; setv(o, tow(r.skin(V, W)))
        HM = s.headmat(r); [setattr(o, "matrix_world", Matrix(HM.tolist())) for o in s.rigid]; gz = gaze or s.gaze
        for o, ce in s.eyes: E = np.eye(4); E[:3, :3] = rot([0, 0, 1], gz[1]) @ rot([1, 0, 0], gz[0]); E[:3, 3] = ce; o.matrix_world = Matrix((HM @ E).tolist())
        if hasattr(s, "book"): p, a = c.book; E = np.eye(4); E[:3, :3] = rot([1, 0, 0], a - 90 + 180 * 0); E[:3, 3] = p; s.book.matrix_world = Matrix((R4 @ E).tolist())
        if hasattr(s, "pencil"): P = r.fk(); tip = lambda b: P[b] + r.D[b] @ (c.r.tail[b] - c.r.head[b]); a = (tip("finger2-3.R") + tip("finger1-3.R")) / 2; d = unit([-.28, .40, .85]); E = np.eye(4); E[:3, :3] = h.frame(d, [1.0, 0, 0]); E[:3, 3] = a + d * .085; s.pencil.matrix_world = Matrix((R4 @ E).tolist())
        if hasattr(s, "stick"): p, d = c.stick; E = np.eye(4); E[:3, :3] = h.frame(d, [0, 0, 1.0])[:, [0, 1, 2]]; E[:3, 3] = r.skin(c.V[[0]] * 0 + c.r.tail["finger3-1.R"], h.WT[[0]] * 0 + np.eye(len(h.ORDER))[h.BI["finger3-1.R"]])[0]; s.stick.matrix_world = Matrix((R4 @ E).tolist())
def stickmesh(L, r, n=8): a = np.arange(n) * 2 * np.pi / n; X = np.array([[x, q * np.cos(t), q * np.sin(t)] for x, q in ((-.12, r), (-.119, r * 1.1), (L, r * .55)) for t in a]); F = [[i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k] for i in range(2) for k in range(n)]; return X, F + [list(range(n))[::-1], [2 * n + k for k in range(n)]]
_B = None
def book_mesh():
    """open reader, 15 x 21 cm, held: x across, y up the page, z towards the reader"""
    global _B
    if _B: return _B
    V, F, mi = [], [], []; a = np.linspace(-1, 1, 17); f = lambda q: .0012 + .012 * (abs(q) ** .55) * np.exp(-abs(q) * .8) * 1.4 + .012 * abs(q)
    def quadgrid(X, m, flip=False):
        n, k = X.shape[:2]; o = len(V); V.extend(X.reshape(-1, 3).tolist())
        for i in range(n - 1):
            for j in range(k - 1): q = [o + i * k + j, o + (i + 1) * k + j, o + (i + 1) * k + j + 1, o + i * k + j + 1]; F.append(q[::-1] if flip else q); mi.append(m)
    quadgrid(np.array([[[q * .108, y, f(q)] for y in (-.075, .075)] for q in a]), 1); quadgrid(np.array([[[q * .111, y, .012 * abs(q) - .0015] for y in (-.077, .077)] for q in a]), 0, True); quadgrid(np.array([[[q * .108, y, z] for z in (f(q), .012 * abs(q))] for q in a for y in (-.075,)]), 1, True); quadgrid(np.array([[[q * .108, y, z] for z in (f(q), .012 * abs(q))] for q in a for y in (.075,)]), 1)
    for sg in (-1, 1): quadgrid(np.array([[[sg * .108, y, z] for y in (-.075, .075)] for z in (f(1), .012)]), 1, sg < 0)
    for sg in (-1, 1):
        for j in range(5):
            c0 = sg * (.022 + j * .018); y = .052
            for w in range(6):
                if (w * 7 + j * 3 + (sg > 0)) % 5 == 0: y -= .012; continue
                quadgrid(np.array([[[c0 + d, yy, f(c0 / .108) + .0006] for yy in (y - .010, y)] for d in (-.0045, .0045)]), 2); y -= .0155
    _B = (np.array(V), F, mi, np.zeros((sum(len(f) for f in F), 2))); return _B
