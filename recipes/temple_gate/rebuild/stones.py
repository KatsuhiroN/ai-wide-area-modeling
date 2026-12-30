"""Stone things: rocks, steles, pagodas, posts, engraved text, small statues"""
import bpy, numpy as np, math
from core import *; from temple import *
def rock(bag, mat, c, r, seed=0, rough=.22, m=26, n=16, flat=.0, sharp=.5, rot=0.0):
    """boulder: ellipsoid pushed in along random planes (facets) with fine relief; r = (rx, ry, rz)"""
    g = np.random.default_rng(seed); a = np.arange(m + 1) * 2 * np.pi / m; t = np.linspace(.0, np.pi, n); D = np.stack([np.sin(t)[:, None] * np.cos(a), np.sin(t)[:, None] * np.sin(a), np.repeat(np.cos(t)[:, None], m + 1, 1)], -1); R = np.ones(D.shape[:2])
    for _ in range(14): q = unit(g.normal(0, 1, 3)); h = g.uniform(.62, .95); d = D @ q; R = np.where(d * R > h, R + (h / np.maximum(d, 1e-3) - R) * (.5 + sharp * .5), R)
    for k in (2, 4, 9): q = g.normal(0, 1, (3, 3)); p = g.uniform(0, 6, 3); R = R * (1 + rough / k * (np.sin(k * D @ q[0] + p[0]) * np.sin(k * D @ q[1] + p[1])))
    X = D * R[..., None] * np.asarray(r, float); c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot)); X = np.stack([X[..., 0] * c_ - X[..., 1] * s_, X[..., 0] * s_ + X[..., 1] * c_, X[..., 2]], -1)
    if flat: X[..., 2] = np.where(X[..., 2] > r[2] * flat, r[2] * flat + (X[..., 2] - r[2] * flat) * .15, X[..., 2])
    X[:, -1] = X[:, 0]; grid_surface(bag, mat, X + np.asarray(c, float), flip=False)
def crag(bag, mat, c, r, seed=0, amp=.35, freq=1.6, m=110, n=64, rot=0.0, lean=(0, 0), peak=1.0):
    """rugged garden rock: ellipsoid broken by ridged noise at several scales, flat foot, sharp crests"""
    from mathutils import noise, Vector; o = Vector((seed * 7.3, seed * 3.1, seed * 5.7)); a = np.arange(m + 1) * 2 * np.pi / m; t = np.linspace(.0, np.pi * .72, n); D = np.stack([np.sin(t)[:, None] * np.cos(a), np.sin(t)[:, None] * np.sin(a), np.repeat(np.cos(t)[:, None], m + 1, 1)], -1); R = np.ones(D.shape[:2]); g = np.random.default_rng(seed)
    for _ in range(9): q = unit(g.normal(0, 1, 3)); h = g.uniform(.60, .92); d = D @ q; R = np.where(d * R > h, R + (h / np.maximum(d, 1e-3) - R) * .85, R)
    for i in range(n):
        for j in range(m):
            v = Vector(D[i, j] * freq) + o; f = noise.ridged_multi_fractal(v, .9, 2.1, 6, 1.0, 2.0, noise_basis="PERLIN_ORIGINAL"); e = noise.fractal(v * 3.1, .8, 2.0, 5); R[i, j] *= 1 + amp * (.36 * f - .42) + amp * .22 * e
    X = D * R[..., None] * np.asarray(r, float); X[..., 2] = np.where(X[..., 2] > 0, X[..., 2] * peak, X[..., 2]); X[..., 0] += lean[0] * X[..., 2]; X[..., 1] += lean[1] * X[..., 2]; c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot)); X = np.stack([X[..., 0] * c_ - X[..., 1] * s_, X[..., 0] * s_ + X[..., 1] * c_, X[..., 2]], -1); X[:, -1] = X[:, 0]; grid_surface(bag, mat, X + np.asarray(c, float), flip=False)
def step_blocks(bag, L):
    """stack of square blocks: (mat, cx, cy, hx, hy, z0, z1)"""
    for m, cx, cy, hx, hy, z0, z1 in L: box(bag, m, cx - hx, cx + hx, cy - hy, cy + hy, z0, z1, .008)
def pyramid(bag, mat, cx, cy, hx, hy, z0, z1, top=.0):
    V = [(cx + sx * hx, cy + sy * hy, z0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [(cx + sx * hx * top, cy + sy * hy * top, z1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; bag.add(mat, V, [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]], np.zeros((24, 2)))
def roof_stone(bag, mat, cx, cy, h, z0, z1, body, lift=.05, t=.05):
    """square stone roof with slightly upturned corners, concave top; h = half width, body = half width of the block above"""
    n = 9; u = np.linspace(-1, 1, n); up = lambda s: lift * np.abs(s) ** 2.5
    for k in range(4):
        a = k * np.pi / 2; c, s = np.cos(a), np.sin(a); P = lambda x, y, z: (cx + x * c - y * s, cy + x * s + y * c, z); rows_ = [[P(h * .93 * v, -h * .93, z0 + up(v) * .6) for v in u], [P(h * v, -h, z0 + t * .25 + up(v)) for v in u], [P(h * v, -h, z0 + t + up(v)) for v in u]]
        for q in (.35, .7, 1.0): w = h + (body - h) * q; rows_.append([P(w * v, -w, z0 + t + (z1 - z0 - t) * q ** 1.35 + up(v) * (1 - q) ** 2) for v in u])
        grid_surface(bag, mat, np.array(rows_), flip=True)
    V = [(cx + sx * h * .93, cy + sy * h * .93, z0 + up(1) * .6) for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]; bag.add(mat, V, [[0, 1, 2, 3]], np.zeros((4, 2))); V = [(cx + sx * body, cy + sy * body, z1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; bag.add(mat, V, [[0, 1, 2, 3]], np.zeros((4, 2)))
def pagoda(bag, cx, cy, z):
    """thirteen-storey stone pagoda (measured: z of the parts, half widths)"""
    step_blocks(bag, [("stone_pagoda", cx, cy, .47, .47, z + .40, z + .60), ("granite", cx, cy, .335, .335, z + .60, z + 1.00), ("granite", cx, cy, .23, .23, z + 1.0, z + 1.44)]); z0, z1 = z + 1.44, z + 3.83; p = (z1 - z0) / 13
    for k in range(13): t = k / 12; h = .425 + (.215 - .425) * t; b = .235 + (.115 - .235) * t; roof_stone(bag, "stone_pagoda", cx, cy, h, z0 + p * k, z0 + p * (k + .80), b, .014, .088); box(bag, "stone_pagoda", cx - b, cx + b, cy - b, cy + b, z0 + p * (k + .72), z0 + p * (k + 1.02))
    r = .085; q = z1; prof = [(.13, 0), (.13, .05), (.10, .07), (.115, .10), (.10, .13), (.075, .15)] + [(r * (1 if i % 2 else .84), .17 + i * .036) for i in range(14)] + [(r * .9, .69), (r * 1.15, .72), (r * 1.1, .75), (r * .6, .79), (.002, .81)]; lathe(bag, "stone_pagoda", (cx, cy, q), prof, 18)
def finial(bag, mat, c, h, r):
    prof = [(1.3, 0), (1.3, .06), (.9, .10), (1.15, .16), (.8, .22)] + [(1.0 if i % 2 else .72, .26 + .055 * i) for i in range(8)] + [(.65, .72), (1.05, .77), (.95, .84), (.45, .93), (.03, 1.0)]; lathe(bag, mat, c, [(a * r, b * h) for a, b in prof], 16)
def hokyo(bag, cx, cy, z, mat="stone_dark", mb="stone_red"):
    """memorial tower on three steps with a square roof"""
    step_blocks(bag, [(mat, cx, cy, .78, .78, z, z + .40), (mat, cx, cy, .58, .58, z + .40, z + .68), (mat, cx, cy, .42, .42, z + .68, z + 1.06)]); lathe(bag, mat, (cx, cy, z + 1.06), [(.30, 0), (.34, .06), (.30, .12), (.36, .17), (.33, .22)], 24, lobes=12, lob=.06); box(bag, mat, cx - .26, cx + .26, cy - .26, cy + .26, z + 1.27, z + 1.40); box(bag, mb, cx - .19, cx + .19, cy - .19, cy + .19, z + 1.40, z + 2.27); box(bag, mat, cx - .24, cx + .24, cy - .24, cy + .24, z + 2.22, z + 2.30); roof_stone(bag, mat, cx, cy, .45, z + 2.28, z + 2.66, .13, .12, .07); finial(bag, mat, (cx, cy, z + 2.64), .64, .095)
def small_tower(bag, cx, cy, z, mat="stone_dark", mb="stone_red"): step_blocks(bag, [(mat, cx, cy, .31, .31, z, z + .22), (mat, cx, cy, .22, .22, z + .22, z + .40)]); lathe(bag, mat, (cx, cy, z + .40), [(.16, 0), (.22, .05), (.20, .10), (.15, .13)], 20, lobes=10, lob=.08); box(bag, mb, cx - .155, cx + .155, cy - .155, cy + .155, z + .53, z + 1.22); roof_stone(bag, mat, cx, cy, .25, z + 1.20, z + 1.42, .08, .07, .05); finial(bag, mat, (cx, cy, z + 1.41), .40, .07)
def figure_relief(bag, mat, c, ex, h, d=.07, n=None):
    """standing figure in low relief on a stele: halo, head, robe with folds, hands, lotus"""
    ex = unit(ex); n = unit(n if n is not None else np.cross(ex, Z)); c = np.asarray(c, float); prof = [(.13, 0), (.16, .03), (.115, .07), (.125, .12), (.115, .30), (.13, .50), (.135, .62), (.115, .70), (.05, .755), (.055, .79), (.078, .84), (.080, .89), (.06, .94), (.035, .985), (.004, 1.0)]; a = np.linspace(-.15, np.pi + .15, 15); X = np.array([[c + ex * r * h * np.cos(t) * (1 + (.05 * np.sin(14 * t) if .1 < z < .6 else 0)) + n * d * np.maximum(np.sin(t), -.2) * (r / .13) ** .7 * (1 + (.18 * np.sin(11 * t + 9 * z) if .1 < z < .66 else 0)) + Z * z * h for t in a] for r, z in prof]); grid_surface(bag, mat, X, flip=True); tube(bag, mat, [c + Z * h * .86 + n * .004, c + Z * h * .86 + n * .018], h * .15, 24)
    for s in (-1, 1): tube(bag, mat, [c + ex * s * h * .10 + Z * h * .60 + n * d * .7, c + ex * s * h * .03 + Z * h * .55 + n * d * 1.15], h * .028, 8)
def arch_stele(bag, mat, c, ex, w, h, t, point=.18, relief=True, m=14):
    """round-topped stone slab, slightly pointed; c = middle of the foot; front = ex x Z side"""
    a = np.linspace(0, np.pi, m); top = h - w * .5 * (1 + point); ol = [(-w / 2 * 1.02, 0), (w / 2 * 1.02, 0), (w / 2, top)] + [(w / 2 * np.cos(b), top + w / 2 * np.sin(b) * (1 + point * np.sin(b) ** 6)) for b in a[1:-1]] + [(-w / 2, top)]; extrude(bag, mat, ol, c, ex, Z, t); n = np.cross(unit(ex), Z)
    if relief: figure_relief(bag, mat, np.asarray(c, float) + n * t / 2 + Z * h * .16, ex, h * .66, .05, n)
def octagon(cx, cy, r, sq=1.0, rot=22.5): return [(cx + r * math.cos(math.radians(rot + 45 * i)), cy + r * sq * math.sin(math.radians(rot + 45 * i))) for i in range(8)]
FONTS = {"gyo": ["HGRGE.TTC", "HGRKK.TTC", "HGRSKP.TTF", "HGRSMP.TTF", "yumindb.ttf"], "kai": ["HGRSKP.TTF", "HGRKK.TTC", "UDDigiKyokashoN-B.ttc", "yumindb.ttf"], "min": ["yumindb.ttf", "BIZ-UDMinchoM.ttc"], "got": ["meiryob.ttc", "YuGothB.ttc", "msgothic.ttc"]}; _f = {}
def font(k):
    import os
    if k not in _f:
        for f in FONTS[k]:
            p = "C:/Windows/Fonts/" + f
            if os.path.exists(p):
                try: _f[k] = bpy.data.fonts.load(p); break
                except Exception: continue
    return _f[k]
def text(col, mat, s, c, ex, size, vertical=True, kind="kai", depth=.004, pitch=1.06, ey=Z, name="text"):
    """letters as mesh on a plane: ex = reading direction to the right seen from the front, ey = up; vertical = one character below the other.  c = middle of the block"""
    import scene; from mathutils import Matrix
    ex, ey = unit(ex), unit(ey); n = np.cross(ex, ey); L = s.split("\n"); M = Matrix(((ex[0], ey[0], n[0], 0), (ex[1], ey[1], n[1], 0), (ex[2], ey[2], n[2], 0), (0, 0, 0, 1))); dg = bpy.context.evaluated_depsgraph_get()
    def put(ch, x, y):
        cu = bpy.data.curves.new(name, "FONT"); cu.body = ch; cu.font = font(kind); cu.size = size; cu.extrude = depth; cu.align_x = "CENTER"; cu.align_y = "CENTER"; cu.resolution_u = 3; o = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); bpy.data.curves.remove(cu); me.materials.clear(); me.materials.append(bpy.data.materials[mat]); q = bpy.data.objects.new(name, me); p = np.asarray(c, float) + ex * x + ey * y + n * depth * .5; W = M.copy(); W.translation = p.tolist(); q.matrix_world = W; scene.coll(col).objects.link(q)
    if vertical:
        nl = len(L)
        for i, l in enumerate(L):
            for j, ch in enumerate(l):
                if ch.strip(): put(ch, ((nl - 1) / 2 - i) * size * 1.25, ((len(l) - 1) / 2 - j) * size * pitch)
    else:
        for i, l in enumerate(L): put(l, 0, ((len(L) - 1) / 2 - i) * size * 1.35)
def cone_marker(bag, p, h=.70, r=.13, mat="white", band=None):
    p = np.asarray(p, float); box(bag, "black", p[0] - .19, p[0] + .19, p[1] - .19, p[1] + .19, p[2], p[2] + .035); lathe(bag, mat, p + [0, 0, .03], [(r * 1.08, 0), (r, .03), (r * .24, h - .05), (r * .22, h - .03), (r * .05, h - .025)], 20)
    if band: z = h * .42; lathe(bag, band, p + [0, 0, .03], [(r * .69, z), (r * .70, z + .001), (r * .455, z + h * .24), (r * .44, z + h * .24)], 20)
def striped_bar(bag, p, q, r=.016, a="white", b="green_net", pitch=.16):
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); n = max(2, int(L / pitch)); [tube(bag, a if i % 2 else b, [p + (q - p) * i / n, p + (q - p) * (i + 1) / n], r, 8) for i in range(n)]
def signboard(bag, col, p, face, w, h, z0, z1, txt=None, mat="white", post="steel_dk", size=.05, posts=(-.3, .3), kind="got", vertical=True, tmat="ink", t=.015):
    """board on stakes, facing the heading face (deg); p = (x, y) and ground height"""
    a = math.radians(face); n = np.array([math.sin(a), math.cos(a), 0]); ex = np.cross(Z, n) * 1.0; ex = np.array([-n[1], n[0], 0.0]) * 1.0; c = np.array([p[0], p[1], 0.0]); bar(bag, mat, c - ex * w / 2 + Z * (z0 + z1) / 2, c + ex * w / 2 + Z * (z0 + z1) / 2, t, z1 - z0, N=Z, ch=.001) if False else extrude(bag, mat, [(-w / 2, z0), (w / 2, z0), (w / 2, z1), (-w / 2, z1)], c, ex, Z, t)
    for s in posts: q = c + ex * s * w - n * (t / 2 + .015); tube(bag, post, [q + Z * (p[2] - .1), q + Z * (z1 - .02)], .013, 8)
    if txt: text(col, tmat, txt, c + Z * (z0 + z1) / 2 + n * (t / 2 + .001), ex, size, vertical, kind, .001)
def figure(bag, mat, name, c, rot=0.0, s=1.0):
    """statue from tools/figures.py; rot = counter-clockwise turn of the front (-y)"""
    import os, scene
    q = np.load(os.path.join(scene.HERE, "work", "figs", name + ".npz")); a = math.radians(rot); V = q["V"] * s; V = V @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]) + np.asarray(c, float); F = q["F"][:, ::-1] if _signed(q["V"], q["F"]) < 0 else q["F"]; bag.add(mat, V, F, np.zeros((len(V), 2)))
def _signed(V, F): a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))))

def halo(bag, mat, c, r, n=(0, -1, 0), t=.012):
    """openwork halo: two rings, rays, curled foliage and a pointed flame on top"""
    n = unit(n); ex = np.cross(Z, n) * -1; c = np.asarray(c, float); P = lambda q, a: c + ex * q * np.cos(a) + Z * q * np.sin(a); a = np.linspace(0, 2 * np.pi, 49)
    for q, w in ((r * .52, .011), (r * .97, .013)): tube(bag, mat, [P(q, x) for x in a], w, 6)
    for i in range(20):
        a0 = i * 2 * np.pi / 20 + np.pi / 2; tube(bag, mat, [P(r * .52, a0), P(r * .70, a0 + .10), P(r * .84, a0 + .02), P(r * .97, a0 + .12)], [.012, .016, .013, .008], 6); tube(bag, mat, [P(r * .70, a0 + .10), P(r * .78, a0 + .22), P(r * .70, a0 + .26)], [.013, .011, .006], 6); w = r * (.16 if i else .46); b0 = P(r * .95, a0); tip = P(r * .97 + w, a0 + (.06 if i else 0)); s = np.cross(n, unit(b0 - c)) * r * (.105 if i else .16); V = [b0 - s, b0 + s, tip, b0 + (tip - b0) * .45 + s * .95, b0 + (tip - b0) * .45 - s * .95]; V = [v + n * t / 2 for v in V] + [v - n * t / 2 for v in V]; o = [0, 1, 3, 2, 4]; bag.add(mat, V, [o, [k + 5 for k in o[::-1]]] + [[o[k], o[k] + 5, o[(k + 1) % 5] + 5, o[(k + 1) % 5]] for k in range(5)], np.zeros((10, 2)))
