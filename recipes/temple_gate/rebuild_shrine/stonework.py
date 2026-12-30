"""Stone parts that come back all over the precinct: letters, name posts, lantern pillars, stone lanterns, balustrades, slabs, steps, pipe rails"""
import bpy, os, math, numpy as np
from core import *; from temple import *
import tempfile
rad = math.radians
def ax(rot): a = rad(rot); return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
def L2W(c, rot):
    """local (u, v, z) -> model"""
    ex, ey = ax(rot); c = np.array([c[0], c[1], 0.0]); return lambda u, v, z=0.0: c + ex * u + ey * v + Z * z
# ------------------------------------------------------------------ letters
FONTS = {"gyo": "HGRGY.TTC", "kai": "HGRSKP.TTF", "min": "HGRME.TTC", "got": "meiryob.ttc", "pop": "HGRPP1.TTC", "gothic": "HGRGE.TTC", "kaib": "HGRSKP.TTF"}; _f, _g = {}, {}; BOLD = {"kaib": .058, "kai": .032, "gyo": .016, "min": .008}
CACHE = os.path.join(tempfile.gettempdir(), "glyph_cache"); os.makedirs(CACHE, exist_ok=True)
def glyph(ch, kind="kai"):
    k = (ch, kind)
    if k in _g: return _g[k]
    p = os.path.join(CACHE, "%s_%04x.npz" % (kind, ord(ch)))
    if os.path.exists(p): z = np.load(p); _g[k] = (z["V"], z["F"]); return _g[k]
    if kind not in _f: _f[kind] = bpy.data.fonts.load("C:/Windows/Fonts/" + FONTS[kind])
    cu = bpy.data.curves.new("g", "FONT"); cu.body = ch; cu.font = _f[kind]; cu.size = 1; cu.align_x = "CENTER"; cu.align_y = "CENTER"; cu.resolution_u = 3; cu.fill_mode = "FRONT"; cu.offset = 0 if ch == "圓" else BOLD.get(kind, 0); o = bpy.data.objects.new("g", cu); bpy.context.scene.collection.objects.link(o); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); me.calc_loop_triangles(); V = np.array([v.co[:2] for v in me.vertices], float).reshape(-1, 2); F = np.array([t.vertices[:] for t in me.loop_triangles], int).reshape(-1, 3)
    bpy.data.objects.remove(o); bpy.data.curves.remove(cu); bpy.data.meshes.remove(me)
    if len(V): V = V - (V.max(0) + V.min(0)) / 2 if ch not in "、。・ー-—" else V; a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); F[s < 0] = F[s < 0][:, ::-1]
    np.savez(p, V=V, F=F); _g[k] = (V, F); return _g[k]
def letters(bag, mat, s, c, ex, size, vertical=True, kind="kai", pitch=1.04, ey=Z, sx=1.0, lift=.0012, align=0.0, lead=1.25):
    """flat letters on a face: ex = reading direction to the right seen from the front, ey = up; c = middle of the block (align -1: top / left end)"""
    ex, ey = unit(ex), unit(ey); n = np.cross(ex, ey); c = np.asarray(c, float) + n * lift; Ls = s.split("\n")
    for i, l in enumerate(Ls):
        for j, ch in enumerate(l):
            if not ch.strip(): continue
            V, F = glyph(ch, kind)
            if not len(V): continue
            m = len(l)
            if vertical: x, y = ((len(Ls) - 1) / 2 - i) * size * lead, ((m - 1) / 2 - j) * size * pitch if align == 0 else -(j + .5) * size * pitch
            else: x, y = (j - (m - 1) / 2) * size * pitch * sx if align == 0 else (j + .5) * size * pitch * sx, ((len(Ls) - 1) / 2 - i) * size * lead
            w = V * size * .95; w = np.stack([-w[:, 1] * 0 + w[:, 0] * sx, w[:, 1]], 1); bag.add(mat, c + ex * (x + w[:, :1]) + ey * (y + w[:, 1:]), F, w, (.5, .5, .5))
# neutral words for the donors' stones (no personal names)
PLACE = "東町 西町 南町 北町 本町 仲町 上町 下町".split(); BODY = "敬神講 睦講 太々講 講中 信徒会 商工会 氏子中 世話人 奉賛会 崇敬会 青年会".split()
PRE = "東部 西部 南部 北部".split()
def donor(k=0):
    """(small first line, main line): group names only, built from place + kind of group"""
    a, c = PLACE[RNG.integers(len(PLACE))], BODY[RNG.integers(len(BODY))]; q = RNG.random(); return PRE[RNG.integers(len(PRE))], (a + c if q < .78 else c)

# ------------------------------------------------------------------ blocks
def block(bag, mat, F, u0, u1, v0, v1, z0, z1, ch=.006, rnd=None):
    """chamfered box in the local frame F"""
    p, q = F((u0 + u1) / 2, v0, (z0 + z1) / 2), F((u0 + u1) / 2, v1, (z0 + z1) / 2); bar(bag, mat, p, q, abs(u1 - u0), abs(z1 - z0), N=Z, ch=ch, seg=9, rnd=rnd)
def frustum(bag, mat, F, u, v, z0, z1, a, b, c=None, d=None, rnd=None, cap=True):
    """square block with half widths (a, b) below and (c, d) above"""
    c, d = a if c is None else c, b if d is None else d; Q = lambda h, k, z: [F(u - h, v - k, z), F(u + h, v - k, z), F(u + h, v + k, z), F(u - h, v + k, z)]; V = np.array(Q(a, b, z0) + Q(c, d, z1)); per = np.array([0, 2 * a, 2 * a + 2 * b, 4 * a + 2 * b, 4 * a + 4 * b]); uv, Fc = [], []
    for i in range(4): j = (i + 1) % 4; Fc.append([i, j, 4 + j, 4 + i]); uv += [(per[i], z0), (per[i + 1], z0), (per[i + 1], z1), (per[i], z1)]
    rnd = RNG.random(3) if rnd is None else rnd; bag.add(mat, V, Fc, np.array(uv), rnd)
    if cap: bag.add(mat, V, [[4, 5, 6, 7], [3, 2, 1, 0]], np.array([(-c, -d), (c, -d), (c, d), (-c, d), (-a, b), (a, b), (a, -b), (-a, -b)]), rnd)
def stackup(bag, mat, F, u, v, prof, rnd=None, ratio=1.0):
    """profile [(half width, z), ...] of a square turned part"""
    rnd = RNG.random(3) if rnd is None else rnd
    for (a, z0), (b, z1) in zip(prof[:-1], prof[1:]):
        if abs(z1 - z0) > 1e-5: frustum(bag, mat, F, u, v, z0, z1, a, a * ratio, b, b * ratio, rnd, cap=False)
        elif abs(a - b) > 1e-6:
            Q = lambda h: [F(u - h, v - h * ratio, z0), F(u + h, v - h * ratio, z0), F(u + h, v + h * ratio, z0), F(u - h, v + h * ratio, z0)]; V = np.array(Q(a) + Q(b)); Fc = [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]; bag.add(mat, V, Fc, np.zeros((16, 2)), rnd)
    a, z = prof[-1]; bag.add(mat, [F(u - a, v - a * ratio, z), F(u + a, v - a * ratio, z), F(u + a, v + a * ratio, z), F(u - a, v + a * ratio, z)], [[0, 1, 2, 3]], np.zeros((4, 2)), rnd)
def name_post(bag, F, u, v, z, w=.175, h=.82, big=False, faces=((0, -1),), txt=True, mat="gr_post", red="letter_red", d=None, sz=.092, cap=.045):
    """square donor post with a flat pyramid on top; big: wider, taller, with a groove below the head.  faces: outward normals (local) that carry letters"""
    d = d or w; a, b = w / 2, d / 2; r = RNG.random(3); g = .004; top = z + h
    if big: frustum(bag, mat, F, u, v, z - .05, top - .10, a, b, rnd=r, cap=False); frustum(bag, mat, F, u, v, top - .10, top - .085, a - .008, b - .008, rnd=r, cap=False); frustum(bag, mat, F, u, v, top - .085, top - cap, a, b, rnd=r, cap=True)
    else: frustum(bag, mat, F, u, v, z - .05, top - cap, a - g, b - g, a - g, b - g, rnd=r, cap=False);
    c = .55 if not big else .30; frustum(bag, mat, F, u, v, top - cap, top - cap * .82, a if big else a - g, b if big else b - g, a - .012, b - .012, rnd=r, cap=False); frustum(bag, mat, F, u, v, top - cap * .82, top, a - .012, b - .012, .004, .004, rnd=r, cap=True)
    if not txt: return
    kd = 'kai' if RNG.random() < .6 else 'gyo'
    for nu, nv in faces:
        ex = F(-nv, nu, 0) - F(0, 0, 0); n = F(nu, nv, 0) - F(0, 0, 0); f = F(u, v, 0) + n * (a if nu else b) * (1 if big else (1 - 2 * g / w)); p, q = donor(); hh = h - .13 - (.10 if big else 0); s = min(w * (.80 if red == "letter_crim" else .68), hh * .84 / len(q)); pt = min(1.35, hh * .84 / (len(q) * s)); L = len(q) * s * pt; letters(bag, red, q, f + Z * (z + .05 + L / 2) - ex * w * .05, ex, s, pitch=pt, kind=kd); s2 = min(.040, hh * .24 / len(p)); letters(bag, red, p, f + Z * (z + .05 + hh - len(p) * s2 * .56) + ex * w * .20, ex, s2, kind=kd); letters(bag, red, "奉納", f + Z * (z + .05 + hh - s2 * 1.1) - ex * w * .12, ex, s2, kind=kd)
def pipe(bag, p, q, r=.016, mat="stainless", m=12): tube(bag, mat, [p, q], r, m)
def name_fence(bag, F, u, v0, v1, zf, n=None, pitch=.35, start=0, side=1, w=.175, h=.80, big_every=5, hb=1.14, wb=.225, bars=(.24, .62), stringer=(.20, .30), mat="gr_post", ends=(True, True), txt=True, bar_r=.015):
    """row of donor posts along v at local u; zf(v) = top of the sloping kerb; side = +1: the letters look towards -u (fence on the right of the flight)"""
    n = n or int(round(abs(v1 - v0) / pitch)); vs = v0 + (np.arange(n) + .5) * (v1 - v0) / n; sw, sh = stringer
    if sw:
        k = max(1, int(round(abs(v1 - v0) / 1.75))); e = np.linspace(v0, v1, k + 1)
        for a, b in zip(e[:-1], e[1:]): bar(bag, mat, F(u, a, zf(a) - sh / 2), F(u, b - .003 * np.sign(b - a), zf(b) - sh / 2), sw, sh, N=Z, ch=.006, seg=9)
    for i, v in enumerate(vs):
        big = (i + 1 + start) % big_every == 0; name_post(bag, F, u, v, zf(v) - (.02 if stringer[0] else 0), wb if big else w, hb if big else h, big, ((-side, 0),), txt, mat)
    for q in bars:
        a, b = v0 - (.0 if ends[0] else 0), v1; pipe(bag, F(u, a, zf(a) + q), F(u, b, zf(b) + q), bar_r, "gr_post" if False else "steel")

# ------------------------------------------------------------------ lantern pillars and lanterns
def gable_cap(bag, mat, F, c, z, L=.72, W=.76, t=.055, rise=.20, ridge=(.085, .075), along="u", n=9, sag=.055, gable=True, rnd=None, rl=None, fl=.018, gx=.075, soffit=False):
    """small stone roof: two concave slopes, thick eaves, five-sided ridge bar, bargeboard and pendant on the gables"""
    rnd = RNG.random(3) if rnd is None else rnd; P = (lambda a, b, h: F(c[0] + a, c[1] + b, z + h)) if along == "u" else (lambda a, b, h: F(c[0] - b, c[1] + a, z + h)); s = np.linspace(0, 1, n); y = W / 2 * (1 - s); h = rise * (s ** 1.45); xs = np.array([-1, -.92, .92, 1]) * L / 2; flare = lambda x: fl * (abs(x) / (L / 2)) ** 3
    for sg in (-1, 1):
        top = np.array([[P(x, sg * yy, hh + t + flare(x) * (1 - q)) for x in xs] for yy, hh, q in zip(y, h, s)]); bot = np.array([[P(x, sg * yy, hh + flare(x) * (1 - q)) for x in xs] for yy, hh, q in zip(y * .985, h, s)]); grid_surface(bag, mat, top, rnd=rnd, flip=sg < 0); grid_surface(bag, mat, bot, rnd=rnd, flip=sg > 0); ed = np.array([bot[0], top[0]]); grid_surface(bag, mat, ed, rnd=rnd, flip=sg < 0)
        for e in (0, -1): g = np.stack([bot[:, e], top[:, e]], 1); grid_surface(bag, mat, g, rnd=rnd, flip=(sg > 0) == (e == 0))
    for e in (-1, 1):
        x = e * (L / 2 - gx); V = [P(x, yy, hh + .002) for yy, hh in zip(np.r_[-y, y[::-1][1:]], np.r_[h, h[::-1][1:]])]; k = len(V); base = [P(x, W / 2 * .72, .0), P(x, -W / 2 * .72, .0)]; f = list(range(k)) + [k, k + 1]; bag.add(mat, np.array(V + base), [f if e < 0 else f[::-1]], np.zeros((k + 2, 2)), rnd)
        if gable: x2 = e * (L / 2 - .045); q = [(-.045, .0), (-.03, -.045), (0, -.062), (.03, -.045), (.045, .0), (0, .03)]; o = P(x2, 0, rise - .05); d = P(x2, 1, rise - .05) - o; extrude(bag, mat, q, o, d, Z, .03)
    rw, rh = ridge; r5 = [(-rw * .42, 0), (rw * .42, 0), (rw * .5, rh * .55), (0, rh), (-rw * .5, rh * .55)]; o = P(0, 0, rise + t - .012); d = P(0, 1, 0) - P(0, 0, 0); extrude(bag, mat, r5, o, d, Z, rl or L * .99)
    if soffit: q = [P(-(L / 2 - gx), -W / 2 * .80, .0), P(L / 2 - gx, -W / 2 * .80, .0), P(L / 2 - gx, W / 2 * .80, .0), P(-(L / 2 - gx), W / 2 * .80, .0)]; bag.add(mat, np.array(q), [[3, 2, 1, 0]], np.zeros((4, 2)), rnd)
    return z + rise + t + rh
def lattice_window(bag, F, c, nrm, z0, z1, w, nx=4, nz=3, frame="wood_lan", pane="lamp_pale", t=.0105, rec=.007):
    """latticed window set into a stone face; c = (u, v) on the face, nrm = local normal"""
    n = F(*nrm, 0) - F(0, 0, 0); ex = np.cross(Z, n); o = F(*c, 0) + n * .002; P = lambda x, z, d=0.0: o + ex * x + Z * z + n * d; quad(bag, pane, [P(-w / 2, z0), P(w / 2, z0), P(w / 2, z1), P(-w / 2, z1)])
    for i in range(nx + 1): x = -w / 2 + w * i / nx; k = t * (1.5 if i in (0, nx) else 1); bar(bag, frame, P(x, z0, rec), P(x, z1, rec), k, rec * 2, N=n, ch=.001)
    for i in range(nz + 1): z = z0 + (z1 - z0) * i / nz; k = t * (1.5 if i in (0, nz) else 1); bar(bag, frame, P(-w / 2, z, rec), P(w / 2, z, rec), k, rec * 1.7, N=n, ch=.001)
def disc_hole(bag, F, c, nrm, z, r, mat="gr_post", moon=False):
    """round window: ring in relief with a dark opening (crescent)"""
    n = F(*nrm, 0) - F(0, 0, 0); ex = np.cross(Z, n); o = F(*c, 0) + n * .003 + Z * z; a = np.linspace(0, 2 * np.pi, 25); tube(bag, mat, [o + (ex * np.cos(b) + Z * np.sin(b)) * r for b in a], r * .13, 6, cap=False)
    if moon:                                                                                  # dark round hole with the stone crescent standing in it (frames 77, 455, 479)
        bag.add("dark", np.array([o + (ex * np.cos(b) + Z * np.sin(b)) * r * .90 for b in a[:-1]]), [list(range(24))], np.zeros((24, 2))); m_ = 13; t_ = np.linspace(-1.0, 1.0, m_); q = [(-r * .80 * np.cos(b * 1.15), r * .80 * np.sin(b * 1.15)) for b in t_]; q2 = [(-r * (.80 * np.cos(1.15 * b) - .36 * (1 - b * b)), r * .80 * np.sin(b * 1.15) * .98) for b in t_]
        P = [o + n * .0025 + ex * x + Z * y for x, y in q + q2]; bag.add(mat, np.array(P), [[i, i + 1, m_ + i + 1, m_ + i] for i in range(m_ - 1)], np.zeros((2 * m_, 2)))
    else: bag.add("dark", np.array([o + (ex * np.cos(b) + Z * np.sin(b)) * r * .45 for b in a[:-1]]), [list(range(24))], np.zeros((24, 2)))
def lantern_pillar(bag, F, u, v, z, w=.26, zp=1.70, base=(.38, .28), along="u", mat="gr_post", txt=("奉献",), faces=((0, -1), (-1, 0)), roof=.72, red="letter_red", tail=True, sz=None, win=None):
    """donor pillar carrying a lantern: base block, shaft up to zp, tray, light box (wider at the top), curved gable roof; along = direction of the ridge"""
    r = RNG.random(3); bw, bh = base
    if bh: stackup(bag, mat, F, u, v, [(bw / 2, z - .05), (bw / 2, z + bh - .02), (bw / 2 - .02, z + bh), (w / 2, z + bh)], r)
    frustum(bag, mat, F, u, v, z + bh - .05, z + zp, w / 2, w / 2, rnd=r, cap=False); k = w / .26; q = [(w / 2, z + zp), (.195 * k, z + zp + .045), (.225 * k, z + zp + .06), (.225 * k, z + zp + .125), (.205 * k, z + zp + .14), (.165 * k, z + zp + .14)]; stackup(bag, mat, F, u, v, q, r); b0 = z + zp + .14; H = .325 * k; stackup(bag, mat, F, u, v, [(.150 * k, b0), (.150 * k, b0 + .03), (.140 * k, b0 + .03), (.158 * k, b0 + H - .035), (.172 * k, b0 + H - .035), (.176 * k, b0 + H + .02)], r); win = win or (((0, -1), (0, 1)) if along == "v" else ((-1, 0), (1, 0))); m = .149 * k
    for nu, nv in win: lattice_window(bag, F, (u + nu * (m + .006), v + nv * (m + .006)), (nu, nv), b0 + .075 * k, b0 + H - .075, .17 * k)
    for nu, nv in [(-b, a) for a, b in win]: disc_hole(bag, F, (u + nu * (m + .003), v + nv * (m + .003)), (nu, nv), b0 + H * .5, .045 * k, mat, True)
    top = gable_cap(bag, mat, F, (u, v), b0 + H - .012, roof * k, .76 * k, along=along, rnd=r)
    for i, (nu, nv) in enumerate(faces):
        ex = F(-nv, nu, 0) - F(0, 0, 0); f = F(u + nu * w / 2, v + nv * w / 2, 0); t = txt[min(i, len(txt) - 1)]; s = sz or w * .56; a = z + zp - .10; letters(bag, red, t, f + Z * a, ex, s, align=-1, kind="kai")
        if tail: p, q = donor(); s2 = min(s * 1.08, (zp - bh - .28 - len(t) * s * 1.05) / (len(q) * 1.04 + .2)); letters(bag, red, q, f + Z * (a - len(t) * s * 1.05 - .12), ex, s2, align=-1); letters(bag, red, p, f + Z * (a - len(t) * s * 1.05 - .03) + ex * w * .34, ex, s2 * .42, align=-1)
    return top
def lantern_post(bag, F, u, v, z, zt=2.027, w=.236, base=(.41, .325), along="v", mat="gr_post", top="gr_roof", faces=((0, -1), (-1, 0)), red="letter_dkr", txt="奉献", sz=.165, win=None):
    """lantern pillars of the stairs: base block, shaft, tray, light box with a recessed panel on each side, concave gable roof with an overhanging ridge bar (sizes fitted to corner pixels of frames 134 and 316, tools/postfit.py); zt = top of the tray above z"""
    r = RNG.random(3); bw, bh = base; zs = z + zt - .131; b0 = z + zt; stackup(bag, mat, F, u, v, [(bw / 2, z - .05), (bw / 2, z + bh - .014), (bw / 2 - .012, z + bh), (w / 2, z + bh)], r) if bh else None; frustum(bag, mat, F, u, v, z + bh - .05, zs, w / 2, w / 2, rnd=r, cap=False)
    stackup(bag, mat, F, u, v, [(w / 2, zs), (w / 2 + .004, zs), (.222, zs + .058), (.230, zs + .064), (.230, b0 - .006), (.225, b0), (.12, b0)], r); stackup(bag, mat, F, u, v, [(.166, b0 - .01), (.166, b0 + .050), (.160, b0 + .054), (.150, b0 + .056), (.153, b0 + .262), (.163, b0 + .264), (.168, b0 + .270), (.170, b0 + .335)], r)
    for su in (-1, 1):
        for sv in (-1, 1): frustum(bag, mat, F, u + su * .1475, v + sv * .1475, b0 + .05, b0 + .27, .0135, .0135, rnd=r, cap=False)
    win = win or (((0, -1), (0, 1)) if along == "v" else ((-1, 0), (1, 0)))
    for nu, nv in win: lattice_window(bag, F, (u + nu * .1515, v + nv * .1515), (nu, nv), b0 + .070, b0 + .250, .212, nx=4, nz=3, frame="lat_oak", pane="pane_pk", t=.0085, rec=.005)
    for nu, nv in [(-b, a) for a, b in win]: disc_hole(bag, F, (u + nu * .1525, v + nv * .1525), (nu, nv), b0 + .162, .050, mat, True)
    t_ = gable_cap(bag, top, F, (u, v), b0 + .316, .622, .648, .037, .167, ridge=(.066, .075), along=along, rnd=r, rl=.708, fl=.008, gx=.042, soffit=True, n=12)
    for nu, nv in win:
        ex = F(-nv, nu, 0) - F(0, 0, 0); o = F(u + nu * .272, v + nv * .272, b0 + .316 + .112); a = np.linspace(.6, 5.0, 15); tube(bag, mat, [o + ex * .021 * math.cos(q) + Z * .024 * math.sin(q) for q in a], [.002 + .0085 * math.sin(math.pi * k / 14) for k in range(15)], 6)
    p, q = donor()
    for nu, nv in faces:
        ex = F(-nv, nu, 0) - F(0, 0, 0); f = F(u + nu * w / 2, v + nv * w / 2, 0); a = zs - .085; letters(bag, red, txt, f + Z * a, ex, sz, align=-1, kind="kai"); a -= len(txt) * sz * 1.05 + .06; n_ = max(len(q), 1); s2 = min(sz * .90, (a - z - bh - .20) / (n_ * 1.05)); letters(bag, red, p, f + Z * (a + .035) + ex * w * .36, ex, .042, align=-1); letters(bag, red, q, f + Z * (a - .10), ex, s2, align=-1)
    return t_
def kasa(bag, mat, F, c, z, half, body, rise, t=.06, lift=.05, n=11, rnd=None, m=7, warabi=0.0, six=False, core=None):
    """square (or six-sided) lantern roof: concave slopes, thick eaves rising to the corners"""
    rnd = RNG.random(3) if rnd is None else rnd; N = 6 if six else 4; k = np.linspace(-1, 1, n); s = np.linspace(0, 1, m); A = math.pi / N
    for i in range(N):
        a = 2 * math.pi * i / N; ca, sa = math.cos(a), math.sin(a); P = lambda x, y, h: F(c[0] + x * ca - y * sa, c[1] + x * sa + y * ca, z + h); up = lambda x, q: lift * abs(x) ** 3 * (1 - q) ** 2; tn = math.tan(A); hy = half if not six else half * math.cos(A); by = body if not six else body * math.cos(A)
        top = np.array([[P(x * (hy + (by - hy) * q) * tn, -(hy + (by - hy) * q), t + (rise - t) * q ** 1.5 + up(x, q)) for x in k] for q in s]); lo = np.array([[P(x * hy * .97 * tn, -hy * .97, up(x, 0)) for x in k], [P(x * hy * tn, -hy, t * .3 + up(x, 0)) for x in k], [P(x * hy * tn, -hy, t + up(x, 0)) for x in k]]); grid_surface(bag, mat, top, rnd=rnd, flip=True); grid_surface(bag, mat, lo, rnd=rnd, flip=True); un = np.array([[P(x * hy * .97 * tn, -hy * .97, up(x, 0)) for x in k], [P(x * (core or by) * tn, -(core or by), .0) for x in k]]); grid_surface(bag, mat, un, rnd=rnd, flip=False)
        if warabi:
            o = P(hy * tn * .96, -hy * .96, t + lift); d = unit(P(tn, -1, 0) - P(0, 0, 0)); q = [o - d * .10 * warabi - Z * .02, o + d * .02 * warabi + Z * .01] + [o + d * (.05 + .055 * math.sin(b)) * warabi + Z * (.075 - .055 * math.cos(b)) * warabi for b in np.linspace(0, 4.4, 11)]; tube(bag, mat, q, np.linspace(.040, .020, len(q)) * warabi, 8, rnd)
    return z + rise
def jewel(bag, mat, c, r, h, neck=True, m=18):
    prof = [(r * .80, 0), (r * .85, h * .06), (r * .55, h * .14), (r * .58, h * .18), (r * .95, h * .32), (r * 1.0, h * .46), (r * .88, h * .62), (r * .55, h * .78), (r * .22, h * .90), (.004, h)] if neck else [(r * .55, 0), (r * .95, h * .2), (r, h * .4), (r * .8, h * .65), (r * .35, h * .87), (.004, h)]; lathe(bag, mat, c, prof, m)

# ------------------------------------------------------------------ balustrades
def balustrade(bag, P, zg, h=1.07, kerb=(.24, .16), slat=(.145, .075), pitch=.235, rail=(.20, .15), mat="gr_post", txt=0, red="letter_red", every=None, post=None, posts=(), base=True, roundtop=False, cnt=None, mar=None):
    """stone fence along a polyline (plan points): kerb, upright slabs, one top rail with a bevelled upper face; zg(x, y) = ground"""
    P = [np.asarray(p, float) for p in P]
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b - a); d = np.r_[(b - a) / L, 0]; za, zb = zg(*a), zg(*b); A, B = np.r_[a, za], np.r_[b, zb]; S = lambda s: A + (B - A) * s / L; kw, kh = kerb; rw, rh = rail; nn = np.cross(Z, d); k = max(1, int(round(L / 1.9)))
        for i in range(k):
            p, q = S(L * i / k), S(L * (i + 1) / k - .003)
            if base: bar(bag, mat, p + Z * (kh / 2 - .04), q + Z * (kh / 2 - .04), kw, kh + .08, N=Z, ch=.008, seg=9)
            sec = [(-rw / 2, 0), (rw / 2, 0), (rw / 2, rh * .72), (rw * .30, rh), (-rw * .30, rh), (-rw / 2, rh * .72)] if not roundtop else [(-rw / 2, .02), (-rw * .42, 0), (rw * .42, 0), (rw / 2, .02), (rw / 2, rh * .60), (rw * .36, rh * .88), (0, rh), (-rw * .36, rh * .88), (-rw / 2, rh * .60)]; extrude(bag, mat, sec, (p + q) / 2 + Z * (h - rh), -nn, Z, np.linalg.norm(q - p))
        n = cnt or max(1, int(round(L / pitch)))
        for i in range(n):
            c = S(L * (i + .5) / n) if mar is None else S(mar[0] + (L - mar[0] - mar[1]) * i / (n - 1))          # mar = first and last slab as measured
            if any(np.hypot(c[0] - q[0], c[1] - q[1]) < q[2] for q in posts): continue
            z0, z1 = c[2] + kh * .9, c[2] + h - rh + .01; bar(bag, mat, np.r_[c[:2], z0], np.r_[c[:2], z1], slat[1], slat[0], N=d, ch=.004, seg=9)
            if txt and (n < 3 or True):
                f = c + nn * txt * (slat[1] / 2); ex = d * -txt if False else np.cross(Z, nn * txt); p_, q_ = donor(); s = min(.082, (z1 - z0 - .16) * .66 / len(q_)); letters(bag, red, q_, np.r_[f[:2], z0 + .05 + len(q_) * s * .52], ex, s); letters(bag, red, p_, np.r_[f[:2], z1 - .06 - len(p_) * s * .25] + ex * .035, ex, s * .48)
def round_post(bag, F, u, v, z, w=.24, h=1.35, mat="st_rail", dome=.07, groove=True, faces=(), big=None, d=None):
    """old balustrade post: square shaft, groove, cushion-shaped top"""
    d = d or w; r = RNG.random(3); a = w / 2; k = d / w; q = [(a, z - .1), (a, z + h - dome - .06)] + ([(a - .010, z + h - dome - .055), (a - .010, z + h - dome - .04), (a, z + h - dome - .035)] if groove else []) + [(a, z + h - dome)] + [(a * math.cos(t) ** .7 if t < 1.5 else .01, z + h - dome + dome * math.sin(t)) for t in np.linspace(.25, 1.55, 6)]; stackup(bag, mat, F, u, v, q, r, k)
    for (nu, nv), s, m, sz in faces: ex = F(-nv, nu, 0) - F(0, 0, 0); letters(bag, m, s, F(u + nu * a, v + nv * a * k, z + h - dome - .10), ex, sz, align=-1)

# ------------------------------------------------------------------ paving and steps
def paving(bag, mat, F, u0, u1, v0, v1, z, sx=.9, sy=.6, gap=.005, t=.08, bond=.5, jit=.0, ch=.004, along="v", rows=None, zf=None, clip=None, dz=.0015, mats=None):
    """slabs as single stones; rows run along `along`; zf(u, v) = height of the surface; clip(u, v) -> bool for the middle of a stone; rows = list of row widths"""
    a0, a1, b0, b1 = (u0, u1, v0, v1) if along == "v" else (v0, v1, u0, u1); rows = rows or [(a1 - a0) / max(1, int(round((a1 - a0) / sx)))] * max(1, int(round((a1 - a0) / sx))); a = a0; zf = zf or (lambda u, v: z)
    for i, w in enumerate(rows):
        b = b0 - (sy * ((i * bond) % 1.0)); first = True
        while b < b1 - 1e-4:
            l = sy * (1 + (rr(-jit, jit) if jit else 0)); c0, c1 = max(b, b0), min(b + l, b1); b += l
            if c1 - c0 < .05: continue
            q = [(a + gap / 2, c0 + gap / 2), (a + w - gap / 2, c0 + gap / 2), (a + w - gap / 2, c1 - gap / 2), (a + gap / 2, c1 - gap / 2)]; q = q if along == "v" else [(y, x) for x, y in q][::-1]; mu, mv = np.mean(q, 0)
            if clip and not clip(mu, mv): continue
            slab4(bag, mats[RNG.integers(len(mats))] if mats else mat, F, q, zf, t, ch, rr(-dz, dz))
        a += w
def slab4(bag, mat, F, q, zf, t=.08, ch=.004, dz=0.0, rnd=None):
    """one flat stone with bevelled edges, corners q (counter-clockwise, local)"""
    q = np.array(q, float); m = q.mean(0); d = m - q; n = d / np.maximum(np.abs(d), 1e-6); i = q + n * ch; V = np.array([F(x, y, zf(x, y) + dz - t) for x, y in q] + [F(x, y, zf(x, y) + dz - ch) for x, y in q] + [F(x, y, zf(x, y) + dz) for x, y in i]); W = V[:, :2]; f = [[8, 9, 10, 11]]; uv = [tuple(W[k]) for k in f[0]]
    for a, b in ((4, 8), (0, 4)):
        for k in range(4): j = (k + 1) % 4; f.append([a + k, a + j, b + j, b + k]); L = np.linalg.norm(q[j] - q[k]); uv += [(0, V[a + k][2]), (L, V[a + j][2]), (L, V[b + j][2]), (0, V[b + k][2])]
    bag.add(mat, V, f, np.array(uv), rnd)
def steps(bag, mat, F, fronts, zs, u0, u1, blk=1.55, nose=.0, ch=.010, back=.14, riser0=None, mats=None, seed=0):
    """flight of block steps: front edge v_i, tread height z_i; every tread is a row of long stones; the riser is the face of the stone.  u0, u1 numbers or functions of v"""
    n = len(fronts); f0 = lambda x: x if callable(x) else (lambda v: x); U0, U1 = f0(u0), f0(u1)
    for i in range(n):
        v = fronts[i]; ve = fronts[i + 1] + .03 if i + 1 < n else v + .42; r = (zs[i] - zs[i - 1]) if i else (riser0 or .15); a, b = U0(v), U1(v); k = max(1, int(round((b - a) / blk))); e = np.linspace(a, b, k + 1); s = (blk * .5 if i % 2 else 0); e = np.r_[a, np.arange(a + blk * (.5 if i % 2 else 1.0) + rr(-.06, .06), b - .25, blk), b]
        for x0, x1 in zip(e[:-1], e[1:]):
            p, q = F((x0 + x1) / 2, v + .0, 0), F((x0 + x1) / 2, ve, 0); w = x1 - x0 - .003; bar(bag, mats[RNG.integers(len(mats))] if mats else mat, p + Z * (zs[i] - (r + .04) / 2), q + Z * (zs[i] - (r + .04) / 2), w, r + .04, N=Z, ch=ch, seg=9)
def slabstone(bag, mat, F, prof, z0, d, amp=.012, n=72, seed=1, lean=0.0):
    """upright natural stone from its outline seen from the front (list of u, height), thickness d, worn edges and slightly bulging faces"""
    import numpy as np
    r = np.random.default_rng(seed); P = np.array(prof, float); c = P.mean(0); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]; t = np.linspace(0, L[-1], n, endpoint=False); Q = np.stack([np.interp(t, L, np.r_[P[:, k], P[0, k]]) for k in (0, 1)], 1); k_ = np.array([.25, .5, .25])
    for _ in range(2): Q = .25 * np.roll(Q, 1, 0) + .5 * Q + .25 * np.roll(Q, -1, 0)
    ph = r.uniform(0, 6.28, 9); nz = lambda u, v, w: np.sin(9 * u + ph[0] + 3 * w) * np.sin(8 * v + ph[1]) + .6 * np.sin(21 * u + ph[2]) * np.sin(19 * v + ph[3] + 5 * w) + .35 * np.sin(43 * u + ph[4]) * np.sin(39 * v + ph[5]); X = []
    S_ = [(.0, 1), (.25, .99), (.5, .97), (.75, .92), (.90, .80), (.97, .60), (1.0, .32), (1.0, -.32), (.97, -.60), (.90, -.80), (.75, -.92), (.5, -.97), (.25, -.99), (.0, -1)]
    for s, w in S_: q = c + (Q - c) * s; g = nz(q[:, 0], q[:, 1], w); e = amp * g; o = (Q - c) / np.linalg.norm(Q - c, axis=1, keepdims=True); q = q + o * (e * (s > .9))[:, None]; y = -w * d / 2 + e * (abs(w) > .5) * np.sign(-w) + lean * q[:, 1]; X.append([F(u, v_, z0 + z) for (u, z), v_ in zip(np.vstack([q, q[:1]]), np.r_[y, y[:1]])])
    X = np.array(X); grid_surface(bag, mat, X, flip=True)
def pipe_rail(bag, pts, r=.021, mat="stainless", m=14, round_=.10):
    """bent pipe through points with rounded corners"""
    P = [np.asarray(p, float) for p in pts]; Q = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
        d0, d1 = min(round_, np.linalg.norm(b - a) * .45), min(round_, np.linalg.norm(c - b) * .45); p, q = b + unit(a - b) * d0, b + unit(c - b) * d1
        Q += [(1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q for t in np.linspace(0, 1, 6)]
    Q.append(P[-1]); tube(bag, mat, Q, r, m)

# ------------------------------------------------------------------ fences along measured lines
def old_rail(bag, P, zg, h=1.17, mat="st_rail", pitch=.27, post=.225, hp=1.42, big=(), skip=(), txt=True, rail=(.215, .235), kerb=(.27, .20), slat=(.145, .085), red="letter_old", gap=1.75, stations=None, side=1, capz=.075, pmat=None):
    """weathered fence of the court: posts with flat pyramids, slabs with red characters between, heavy rail with a bevelled top on a kerb.  stations = plan points of posts; else every gap metres; side = +1: letters on the right of the line"""
    P = [np.asarray(p, float) for p in P]; Q = []
    for a, b in zip(P[:-1], P[1:]): L = np.linalg.norm(b - a); k = max(1, int(round(L / gap))); Q += [a + (b - a) * i / k for i in range(k)]
    Q.append(P[-1])
    if stations is not None: Q = [np.asarray(q, float)[:2] for q in stations]
    if stations is not None and len(stations[0]) > 2: S_ = np.array([q[:3] for q in stations], float); g0 = zg; zg = lambda x, y: float(S_[np.argmin((S_[:, 0] - x) ** 2 + (S_[:, 1] - y) ** 2), 2]) - h
    for i, q in enumerate(Q):
        if i in skip: continue
        d = Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)]; ang = math.degrees(math.atan2(d[1], d[0])); F = L2W(q, ang); z = zg(*q); B = i in big; w = post * (1.30 if B else 1) * RNG.uniform(.97, 1.03); hh = (hp + .22 if B else hp) + RNG.uniform(-.02, .02); r = RNG.random(3); frustum(bag, pmat or mat, F, 0, 0, z - .12, z + hh - capz, w / 2, w / 2, w / 2 - .004, w / 2 - .004, r, False); frustum(bag, pmat or mat, F, 0, 0, z + hh - capz, z + hh, w / 2 - .004, w / 2 - .004, *((.006, .006) if capz > .05 else (w * .10, w * .10)), r)
        if txt: t = donor()[1]; s = min(w * .76, (hh - .30) * .8 / len(t)); ex = (F(1, 0) - F(0, 0)) * side; letters(bag, red, t, F(0, -side * (w / 2 - .001), z + hh * .50), ex, s, pitch=min(1.5, (hh - .4) * .8 / (len(t) * s)), kind="gyo")
    for i, (a, b) in enumerate(zip(Q[:-1], Q[1:])):
        L = np.linalg.norm(b - a)
        if L < .3: continue
        d = np.r_[(b - a) / L, 0]; nn = np.cross(Z, d); A, B = np.r_[a, zg(*a)] + d * post * .45, np.r_[b, zg(*b)] - d * post * .45; L = np.linalg.norm(B - A); S = lambda s: A + (B - A) * s; r = RNG.random(3); kw, kh = kerb; rw, rh = rail; bar(bag, mat, S(0) + Z * (kh / 2 - .06), S(1) + Z * (kh / 2 - .06), kw, kh + .12, N=Z, ch=.018, seg=9)
        sec = [(-rw * .40, 0), (rw * .40, 0), (rw / 2, .02), (rw / 2, rh * .56), (rw * .16, rh), (-rw * .16, rh), (-rw / 2, rh * .56), (-rw / 2, .02)]; k = 2 if L > 2.4 else 1
        for j in range(k): extrude(bag, mat, sec, (S(j / k) + S((j + 1) / k)) / 2 + Z * (h - rh + RNG.uniform(-.004, .004)), -nn, Z, L / k - .004)
        n = max(1, int(round(L / pitch)) - 0); sw, st = slat
        for j in range(n):
            c = S((j + .5) / n); w = sw * RNG.uniform(.95, 1.04); z0, z1 = c[2] + kh - .02, c[2] + h - rh + .01; r = RNG.random(3); tl = RNG.uniform(-.006, .006); bar(bag, mat, np.r_[c[:2], z0], np.r_[c[:2] + d[:2] * tl, z1], st, w, N=d, ch=.006, seg=9, rnd=r)
            if txt: t = donor()[1]; s = min(w * .62, (z1 - z0) * .72 / len(t)); letters(bag, red, t, np.r_[c[:2], (z0 + z1) / 2] - nn * side * (st / 2 + .0005), d * side, s, pitch=min(1.5, (z1 - z0) * .8 / (len(t) * s)), kind="gyo")
def ashlar(bag, mat, p, q, z0, z1, t=.35, course=.42, lx=(.55, 1.05), batter=.0, seed=0, zf=None, out=1, ch=.02, seg=11):
    """wall of roughly squared blocks between plan points; face on the right of p->q (out = 1); zf(s) = top height along the line"""
    rg = np.random.default_rng(seed); p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); d = np.r_[(q - p) / L, 0]; nn = np.cross(d, Z) * out; n = max(1, int(round((z1 - z0) / course))); hs = (z1 - z0) / n
    for i in range(n):
        s = -rg.uniform(0, .4); za, zb = z0 + i * hs, z0 + (i + 1) * hs
        while s < L:
            w = rg.uniform(*lx); a, b = max(0, s), min(L, s + w); s += w
            if b - a < .12: continue
            top = min(zb, max(zf((a + b) / 2), za + .05)) if zf else zb
            if zf and zf((a + b) / 2) < za + .06: continue
            o = nn * (-t / 2 - batter * ((za + zb) / 2 - z0) + rg.uniform(-.012, .012)); m = np.r_[p, 0] + d * a, np.r_[p, 0] + d * b; bar(bag, mat, m[0] + o + d * .006 + Z * (za + top) / 2, m[1] + o - d * .006 + Z * (za + top) / 2, t, top - za - .010, N=Z, ch=ch, seg=seg)

def rubblewall(bag, mat, p, q, rows, seed=0, out=1, lx=(.30, .56), t=.34, amp=.020, rd=.045):
    """retaining wall of rock-faced stones in rough courses: heights and widths wander, corners are worn, dark joints"""
    rg = np.random.default_rng(seed); p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); d = (q - p) / L; F0 = L2W(p, math.degrees(math.atan2(d[1], d[0]))); F = (lambda u, v, z=0.: F0(u, v * out, z)); bar(bag, "joint_blk", F(.14, .23, (rows[0] + rows[-1]) / 2), F(L - .14, .23, (rows[0] + rows[-1]) / 2), .20, rows[-1] - rows[0] - .05, N=Z, ch=.0, seg=9)
    for i, (za, zb) in enumerate(zip(rows[:-1], rows[1:])):
        s = 0.; e = [0.]
        while L - s > lx[1] * 1.25: s += rg.uniform(*lx); e.append(s)
        e.append(L); w0 = np.zeros(len(e)) if i == 0 else rg.uniform(-.025, .025, len(e)); w1 = rg.uniform(-.02, .02, len(e))
        for a, c_ in zip(e[:-1], e[1:]):
            o = rg.uniform(-.018, .016); dz = rg.uniform(-.020, .020) if zb < rows[-1] else 0.; rough(bag, mat, F, a + .005, c_ - .005, o, t, za + .004 + (0 if i == 0 else rg.uniform(-.012, .012)), zb - .004 + dz, amp=amp, rd=rd, n=.032, seed=int(rg.integers(1 << 30)), skew=.016)

# ------------------------------------------------------------------ large stone lantern of the Kasuga type (six-sided)
def ball(bag, mat, c, X, Y, N, rnd=None, m=10, n=6):
    """ellipsoid with the half axes X, Y, N"""
    a = np.linspace(0, 2 * np.pi, m + 1); b = np.linspace(-np.pi / 2, np.pi / 2, n + 1); c, X, Y, N = (np.asarray(q, float) for q in (c, X, Y, N)); sg = 1 if np.dot(np.cross(X, Y), N) > 0 else -1
    grid_surface(bag, mat, np.array([[c + X * math.cos(j) * math.cos(i) + Y * math.cos(j) * math.sin(i) + N * math.sin(j) for i in a] for j in b]), rnd=rnd, flip=sg > 0)
def hexring(bag, mat, F, c, prof, rot=0.0, rnd=None, sides=6, sag=0.0):
    """six-sided turned part: prof = [(corner radius, z), ...]; sharp edges (every side its own strip)"""
    rnd = RNG.random(3) if rnd is None else rnd
    for i in range(sides):
        a, b = [math.radians(rot + 360 / sides * (i + k)) for k in (0, 1)]; X = np.array([[F(c[0] + r * (math.cos(a) * (1 - t) + math.cos(b) * t), c[1] + r * (math.sin(a) * (1 - t) + math.sin(b) * t), z) for t in (0, .5, 1)] for r, z in prof]); grid_surface(bag, mat, X, rnd=rnd, flip=True)
def petals(bag, mat, F, c, r, z0, z1, n=12, out=.05, up=True, rnd=None, phase=0.0):
    """ring of lotus petals: bulging lobes between z0 (inner) and z1 (tip)"""
    rnd = RNG.random(3) if rnd is None else rnd; w = 2 * math.pi / n
    for i in range(n):
        a0 = i * w + phase; s = np.linspace(0, 1, 8); q = np.linspace(-1, 1, 9); X = []
        for t in s:
            hw = w * .5 * (.80 + .20 * math.sin(math.pi * min(1, t * 1.1))) * (1 if t < .75 else math.sqrt(max(0, 1 - ((t - .75) / .27) ** 2)) * .97 + .03); rr = r + out * math.sin(t * math.pi * .62); X.append([F(c[0] + (rr + .022 * (1 - k * k) * math.sin(math.pi * min(1, t + .15))) * math.cos(a0 + k * hw), c[1] + (rr + .022 * (1 - k * k) * math.sin(math.pi * min(1, t + .15))) * math.sin(a0 + k * hw), z0 + (z1 - z0) * t) for k in q])
        grid_surface(bag, mat, np.array(X), rnd=rnd, flip=(z1 > z0))
def kasuga(bag, F, u, v, z, rot=0.0, mat="st_lantern", S=1.0, relief=(0, 3), H=3.32):
    """big lantern beside the gate: hexagonal base, lower lotus, banded round shaft, lotus platform with carved frieze, fire box with lattice and relief panels, heavy roof with scrolls, jewel"""
    c = (u, v); r = RNG.random(3); s = H / 3.32 * S; h = lambda q: z + q * s; o = F(u, v, 0); o = np.r_[o[:2], 0]; hexring(bag, mat, F, c, [(.60 * s, h(-.10)), (.60 * s, h(.12)), (.585 * s, h(.135))], rot, r); hexring(bag, mat, F, c, [(.0, h(.135)), (.585 * s, h(.135))][::-1], rot, r)
    hexring(bag, mat, F, c, [(.47 * s, h(.13)), (.47 * s, h(.20)), (.45 * s, h(.215)), (.45 * s, h(.46)), (.47 * s, h(.475)), (.47 * s, h(.54)), (.455 * s, h(.555)), (.30 * s, h(.56))], rot, r)
    for i in range(6):
        a = math.radians(rot + 60 * i + 30); n = np.array([math.cos(a), math.sin(a)]); p = o[:2] * 0 + np.array(c) + n * (.45 * s * math.cos(math.pi / 6) + .003); t = np.array([-n[1], n[0]]); q = F(p[0], p[1], h(.337)); ex = F(p[0] + t[0], p[1] + t[1], h(.337)) - q; ey = Z; k = np.linspace(0, 2 * np.pi, 25)[:-1]; W = .135 * s; HH = .075 * s; pts = [(W * (1 + .16 * abs(math.cos(2 * e))) * math.copysign(abs(math.cos(e)) ** .6, math.cos(e)), HH * math.copysign(abs(math.sin(e)) ** .6, math.sin(e))) for e in k]; extrude(bag, mat, pts, q, ex, ey, .012, rnd=r); extrude(bag, mat, [(a_ * .82, b_ * .74) for a_, b_ in pts], q + np.cross(ex, ey) * .006, ex, ey, .012, rnd=r)
    lathe(bag, mat, F(u, v, h(.55)), [(.37 * s, 0), (.385 * s, .03 * s), (.36 * s, .09 * s), (.29 * s, .19 * s), (.215 * s, .27 * s), (.205 * s, .29 * s)], 36, r); petals(bag, mat, F, c, .245 * s, h(.80), h(.56), 12, .125 * s, rnd=r); lathe(bag, mat, F(u, v, 0), [(.205 * s, h(.83)), (.205 * s, h(.875)), (.170 * s, h(.885)), (.163 * s, h(1.05)), (.160 * s, h(1.18)), (.182 * s, h(1.19)), (.190 * s, h(1.215)), (.182 * s, h(1.24)), (.160 * s, h(1.25)), (.158 * s, h(1.50)), (.166 * s, h(1.62)), (.186 * s, h(1.635)), (.186 * s, h(1.67))], 36, r)
    lathe(bag, mat, F(u, v, 0), [(.186 * s, h(1.67)), (.22 * s, h(1.72)), (.30 * s, h(1.80)), (.33 * s, h(1.86)), (.33 * s, h(1.875))], 36, r); petals(bag, mat, F, c, .19 * s, h(1.67), h(1.87), 12, .15 * s, rnd=r, phase=.2)
    hexring(bag, mat, F, c, [(.36 * s, h(1.875)), (.385 * s, h(1.885)), (.385 * s, h(1.90)), (.365 * s, h(1.91)), (.365 * s, h(2.00)), (.39 * s, h(2.01)), (.39 * s, h(2.03)), (.25 * s, h(2.05))], rot, r)
    for i in range(6):
        a = math.radians(rot + 60 * i + 30); n = np.array([math.cos(a), math.sin(a)]); t = np.array([-n[1], n[0]]); ex = F(c[0] + t[0], c[1] + t[1], 0) - F(c[0], c[1], 0); N = F(c[0] + n[0], c[1] + n[1], 0) - F(c[0], c[1], 0); ap = .365 * s * math.cos(math.pi / 6)
        for k in range(3): e = (k - 1) * .115 * s; q = F(c[0] + n[0] * (ap + .012) + t[0] * e, c[1] + n[1] * (ap + .012) + t[1] * e, h(1.955)); ball(bag, mat, q, ex * .045 * s, Z * .036 * s, N * .026 * s, r); ball(bag, mat, q + ex * .03 * s + Z * .015 * s, ex * .022 * s, Z * .022 * s, N * .026 * s, r)
        # lotus-like cloud at the corners of the platform
        a2 = math.radians(rot + 60 * i); m = np.array([math.cos(a2), math.sin(a2)]); q = F(c[0] + m[0] * .385 * s, c[1] + m[1] * .385 * s, h(1.955)); M = F(c[0] + m[0], c[1] + m[1], 0) - F(c[0], c[1], 0); ball(bag, mat, q, M * .035 * s, Z * .055 * s, np.cross(M, Z) * .045 * s, r)
        # fire box: corner posts, sills, lattice or relief
        rb = .245 * s; ab = rb * math.cos(math.pi / 6); hw = rb * .5; zb, zt = h(2.05), h(2.48); P = lambda e, zz, d: F(c[0] + n[0] * (ab + d) + t[0] * e, c[1] + n[1] * (ab + d) + t[1] * e, zz)
        for e in (-hw + .018 * s, hw - .018 * s): bar(bag, mat, P(e, zb, -.012), P(e, zt, -.012), .040 * s, .030, N=N, rnd=r, ch=.003)
        for zz, hh in ((zb + .03 * s, .06 * s), (zt - .025 * s, .05 * s)): bar(bag, mat, P(-hw, zz, -.012), P(hw, zz, -.012), hh, .030, N=N, rnd=r, ch=.003)
        if i in relief:
            quad(bag, mat, [P(-hw, zb, -.022), P(hw, zb, -.022), P(hw, zt, -.022), P(-hw, zt, -.022)], rnd=r); rg = np.random.default_rng(i + int(abs(u) * 100)); Y = np.linspace(-.13, .11, 11) * s
            for k, y in enumerate(Y): e = .045 * s * math.sin(k * .9 + i); ball(bag, mat, P(e, (zb + zt) / 2 + y, -.004), ex * (.034 + .012 * rg.random()) * s, Z * (.024 + .01 * rg.random()) * s, N * (.030 + .012 * rg.random()) * s, r); ball(bag, mat, P(e + .035 * s * (1 if k % 2 else -1), (zb + zt) / 2 + y + .01, -.010), ex * .024 * s, Z * .018 * s, N * .022 * s, r)
        else:
            quad(bag, "dark", [P(-hw, zb, -.05), P(hw, zb, -.05), P(hw, zt, -.05), P(-hw, zt, -.05)]); n_ = 6; z0_, z1_ = zb + .105 * s, zt - .080 * s; w_ = 1.10 * hw; g = (z1_ - z0_) / 7; dx = w_ / 4; e_ = (w_ / 2 + hw) / 2; [bar(bag, mat, P(sg * e_, zb, -.012), P(sg * e_, zt, -.012), hw - w_ / 2, .026, N=N, rnd=r, ch=.002) for sg in (-1, 1)]; bar(bag, mat, P(-hw, (zb + z0_) / 2, -.011), P(hw, (zb + z0_) / 2, -.011), z0_ - zb, .028, N=N, rnd=r, ch=.002); bar(bag, mat, P(-hw, (zt + z1_) / 2, -.011), P(hw, (zt + z1_) / 2, -.011), zt - z1_, .028, N=N, rnd=r, ch=.002)
            for ro in range(8):
                for co in range(5): e = -w_ / 2 + co * dx + (dx / 2 if ro % 2 else 0); (abs(e) <= w_ / 2 + .001) and [bar(bag, mat, P(max(-w_ / 2, min(w_ / 2, e)), z0_ + ro * g, -.014), P(max(-w_ / 2, min(w_ / 2, e + sg * dx / 2)), min(z1_, z0_ + (ro + 1) * g), -.014), .013 * s, .02, N=N, rnd=r, ch=.001) for sg in (-1, 1)]
    hexring(bag, mat, F, c, [(.245 * s, h(2.48)), (.27 * s, h(2.49)), (.27 * s, h(2.52)), (.36 * s, h(2.535))], rot, r)
    # roof: six concave slopes, thick rim, ridges ending in scrolls
    N6 = 6; k = np.linspace(-1, 1, 9); q = np.linspace(0, 1, 9); R0 = .425 * s; R1 = .115 * s; RZ = lambda t: .315 * (.28 * t + .72 * (.5 - .5 * math.cos(math.pi * t ** .92)))
    for i in range(N6):
        a = math.radians(rot + 60 * i + 30); ca, sa = math.cos(a), math.sin(a); tn = math.tan(math.pi / 6); P = lambda x, y, zz: F(c[0] + y * ca - x * sa, c[1] + y * sa + x * ca, zz); ap = lambda t: (R0 + (R1 - R0) * t) * math.cos(math.pi / 6); zz = lambda t: h(2.585) + s * RZ(t); up = lambda x, t: .055 * s * abs(x) ** 3 * (1 - t) ** 2
        grid_surface(bag, "st_lan_roof" if mat == "st_lantern" else mat, np.array([[P(x * ap(t) * tn, ap(t), zz(t) + up(x, t)) for x in k] for t in q]), rnd=r, flip=False); grid_surface(bag, mat, np.array([[P(x * ap(0) * tn * f, ap(0) * f, z_ + up(x, 0)) for x in k] for f, z_ in ((.70, h(2.535)), (.95, h(2.53)), (1.0, h(2.54)), (1.0, h(2.585)))]), rnd=r, flip=False)
        a2 = math.radians(rot + 60 * i); D = np.array([math.cos(a2), math.sin(a2)]); W = lambda rr, z_: F(c[0] + D[0] * rr, c[1] + D[1] * rr, z_); tt = np.linspace(1, 0, 11); dd = W(1, 0) - W(0, 0); sd = np.cross(dd, Z)
        for g in (-1, 1): line = [W(R0 + (R1 - R0) * t, h(2.585) + s * (RZ(t) + .055 * (1 - t) ** 2) + .008 * s) + sd * g * (.010 + .012 * (1 - t)) * s for t in tt]; e = line[-1]; cur = [e + sd * g * .004 * s * j + dd * (.040 * math.sin(b)) * s + Z * (.046 - .046 * math.cos(b)) * s for j, b in enumerate(np.linspace(.3, 5.2, 14))]; tube(bag, mat, np.array(line + cur), np.r_[np.linspace(.014, .024, 11), np.linspace(.025, .013, 14)] * s, 9, r)
    lathe(bag, mat, F(u, v, 0), [(.135 * s, h(2.88)), (.12 * s, h(2.93)), (.085 * s, h(2.95)), (.080 * s, h(2.98)), (.12 * s, h(3.00)), (.135 * s, h(3.03)), (.10 * s, h(3.05)), (.075 * s, h(3.065)), (.115 * s, h(3.09)), (.128 * s, h(3.13)), (.115 * s, h(3.17)), (.07 * s, h(3.205)), (.034 * s, h(3.225)), (.019 * s, h(3.255)), (.013 * s, h(3.32)), (.012 * s, h(3.385)), (.0, h(3.39))], 28, r); petals(bag, mat, F, c, .085 * s, h(2.97), h(3.045), 10, .045 * s, rnd=r)
# ------------------------------------------------------------ rough stones
def _n3(P, seed=0):
    """cheap smooth 3-d noise (sum of sines with random directions), about -1..1"""
    r = np.random.default_rng(seed); o = np.zeros(len(P))
    for f, a in ((1.0, .55), (2.1, .30), (4.3, .18), (8.0, .10)):
        for _ in range(3): d = r.normal(size=3); d /= np.linalg.norm(d); o += a / 1.7 * np.sin(P @ d * f * 6.28 + r.uniform(0, 6.28) + 1.7 * np.sin(P @ np.roll(d, 1) * f * 4.1 + r.uniform(0, 6.28)))
    return o
def rough(bag, mat, F, u0, u1, v0, v1, z0, z1, amp=.02, rd=.05, n=.07, seed=None, skew=.02, rnd=None):
    """split stone block: rounded box with a dented surface"""
    seed = int(RNG.integers(1 << 30)) if seed is None else seed; s = np.array([u1 - u0, v1 - v0, z1 - z0]); c = np.array([u0 + u1, v0 + v1, z0 + z1]) / 2; k = [max(2, int(round(q / n))) for q in s]; Vs, Fs, m = [], [], 0; r = RNG.random(3) if rnd is None else rnd; q8 = RNG.normal(0, skew, (2, 2, 2, 3))
    for a in range(3):
        for sg in (-1, 1):
            b, d = (a + 1) % 3, (a + 2) % 3; g0, g1 = np.linspace(-1, 1, k[b] + 1), np.linspace(-1, 1, k[d] + 1); A, B = np.meshgrid(g0, g1, indexing="ij"); P = np.zeros(A.shape + (3,)); P[..., a] = sg; P[..., b] = A; P[..., d] = B; i, j = np.meshgrid(np.arange(k[b]), np.arange(k[d]), indexing="ij"); t = (i * (k[d] + 1) + j).ravel(); f = np.stack([t, t + k[d] + 1, t + k[d] + 2, t + 1], 1); Vs.append(P.reshape(-1, 3)); Fs.append((f if sg > 0 else f[:, ::-1]) + m); m += A.size
    P = np.concatenate(Vs) * s / 2; h = s / 2 - np.minimum(rd, s * .45); q = np.clip(P, -h, h); e = P - q; l = np.linalg.norm(e, axis=1, keepdims=True); P = q + np.where(l > 1e-9, e / np.maximum(l, 1e-9) * np.minimum(rd, s.min() * .45), 0); w = (P / s + .5).clip(0, 1)
    for i in (0, 1):
        for j in (0, 1):
            for o in (0, 1): P = P + ((w[:, 0] if i else 1 - w[:, 0]) * (w[:, 1] if j else 1 - w[:, 1]) * (w[:, 2] if o else 1 - w[:, 2]))[:, None] * q8[i, j, o]
    N = P / (np.linalg.norm(P / s, axis=1, keepdims=True) * s + 1e-9); N /= np.linalg.norm(N, axis=1, keepdims=True); P = P + N * (amp * _n3(P / max(.35, s.max() * .5), seed))[:, None] + c; W = np.array([F(*p) for p in P]) if not hasattr(F, "M") else P; W, f = weld(W, np.concatenate(Fs)); bag.add(mat, W, f, W[f.ravel()][:, :2] + W[f.ravel()][:, 2:], r)
def weld(V, F):
    _, ix, inv = np.unique(np.round(V * 2000).astype(np.int64), axis=0, return_index=True, return_inverse=True); return V[ix], inv.ravel()[F]
def boulder(bag, mat, c, size, rot=0.0, seed=None, n=26, planes=15, crisp=20.0, amp=1.0, tilt=0.0):
    """split boulder: rounded polytope (random planes) with a rough skin; c = centre of the foot, size = full extents"""
    seed = int(RNG.integers(1 << 30)) if seed is None else seed; R = np.random.default_rng(seed); g = np.tan(np.linspace(-1, 1, n + 1) * math.pi / 4); Vs, Fs, m = [], [], 0; i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); t = (i * (n + 1) + j).ravel(); f0 = np.stack([t, t + n + 1, t + n + 2, t + 1], 1)
    for a in range(3):
        for sg in (-1, 1): A, B = np.meshgrid(g, g, indexing="ij"); P = np.zeros(A.shape + (3,)); P[..., a] = sg; P[..., (a + 1) % 3] = A; P[..., (a + 2) % 3] = B; Vs.append(P.reshape(-1, 3)); Fs.append((f0 if sg > 0 else f0[:, ::-1]) + m); m += A.size
    D = np.concatenate(Vs); D /= np.linalg.norm(D, axis=1, keepdims=True); N = R.normal(size=(planes, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); N = np.vstack([N, np.eye(3), -np.eye(3)]); N[-6:] += R.normal(0, .16, (6, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = np.r_[R.uniform(.86, 1.16, planes), R.uniform(.86, 1.0, 6)]
    r = (np.maximum(D @ N.T / h, 1e-6) ** crisp).sum(1) ** (-1 / crisp); r = r * (1 + amp * (.035 * _n3(D * .7, seed) + .022 * _n3(D * 2.1, seed + 1) + .012 * _n3(D * 5.0, seed + 2))); P = D * r[:, None]; s = np.asarray(size, float); P = P / np.abs(P).max(0) * s / 2; P[:, 2] += s[2] / 2
    a = rad(rot); X = np.array([math.cos(a), math.sin(a), 0]); Y = np.array([-math.sin(a), math.cos(a), 0]); W = np.asarray(c, float) + P[:, :1] * X + P[:, 1:2] * Y + P[:, 2:] * (Z + X * tilt); W, f = weld(W, np.concatenate(Fs)); bag.add(mat, W, f, W[f.ravel()][:, :2] + W[f.ravel()][:, 2:], RNG.random(3))
def rock(bag, mat, c, size, rot=0.0, amp=.18, seed=None, n=20, flat=0.0, power=2.6, tilt=0.0, sub=None, cut=.0, facets=0):
    """natural stone: superellipsoid with noise; c = centre of the foot, size = (x, y, z) full extents; facets = number of split planes"""
    seed = int(RNG.integers(1 << 30)) if seed is None else seed; g = np.linspace(-1, 1, n + 1); Vs, Fs, m = [], [], 0; i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); t = (i * (n + 1) + j).ravel(); f0 = np.stack([t, t + n + 1, t + n + 2, t + 1], 1)
    for a in range(3):
        for sg in (-1, 1): A, B = np.meshgrid(g, g, indexing="ij"); P = np.zeros(A.shape + (3,)); P[..., a] = sg; P[..., (a + 1) % 3] = A; P[..., (a + 2) % 3] = B; Vs.append(P.reshape(-1, 3)); Fs.append((f0 if sg > 0 else f0[:, ::-1]) + m); m += A.size
    P = np.concatenate(Vs); P = P / (np.abs(P) ** power).sum(1, keepdims=True) ** (1 / power); D = P / np.linalg.norm(P, axis=1, keepdims=True); R = np.random.default_rng(seed)
    for _ in range(facets): d = R.normal(size=3); d[2] = abs(d[2]) * .6; d /= np.linalg.norm(d); h = R.uniform(.55, .85); o = P @ d; P = P - np.maximum(o - h, 0)[:, None] * d * .93
    P = P * (1 + amp * _n3(D * .55, seed) + amp * .35 * _n3(D * 1.7, seed + 1))[:, None]; s = np.asarray(size, float); P = P * s / 2; P[:, 2] += s[2] / 2 - s[2] * cut
    a = rad(rot); X = np.array([math.cos(a), math.sin(a), 0]); Y = np.array([-math.sin(a), math.cos(a), 0]); W = np.asarray(c, float) + P[:, :1] * X + P[:, 1:2] * Y + P[:, 2:] * (Z + X * tilt); W, f = weld(W, np.concatenate(Fs)); bag.add(mat, W, f, W[f.ravel()][:, :2] + W[f.ravel()][:, 2:], RNG.random(3))
