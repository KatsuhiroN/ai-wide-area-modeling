"""Furniture and teaching things of an early-Showa village school (imagined, after common types of the time).
East class room: pupils face -x (the measured board and stage).  DESKS gives the seats for people.py."""
import bpy, env
from env import *
from floors import FL, tf
FONT = {"kyo": r"C:\Windows\Fonts\UDDigiKyokashoN-R.ttc", "kyob": r"C:\Windows\Fonts\UDDigiKyokashoN-B.ttc", "gyo": r"C:\Windows\Fonts\HGRGY.TTC", "kai": r"C:\Windows\Fonts\HGRSKP.TTF", "min": r"C:\Windows\Fonts\yumindb.ttf"}
COLS, ROWS = (2.02, 3.70, 5.40, 7.08), (33.45, 34.38, 35.31, 36.24, 37.17)
DESKS = [(x, y) for x in ROWS for y in COLS]; HD, HS = .575, .335        # desk top, seat
_F = {}
def glyph(ch, font):
    k = (ch, font)
    if k not in _F:
        f = bpy.data.fonts.load(FONT[font], check_existing=True); c = bpy.data.curves.new("g", "FONT"); c.body = ch; c.font = f; c.size = 1.0; c.align_x = "CENTER"; c.align_y = "CENTER"; c.resolution_u = 3; o = bpy.data.objects.new("g", c); me = o.to_mesh(); V = np.array([v.co[:] for v in me.vertices]).reshape(-1, 3); F = [list(p.vertices) for p in me.polygons]; o.to_mesh_clear(); bpy.data.objects.remove(o); bpy.data.curves.remove(c); _F[k] = (V, F)
    return _F[k]
def text(b, mat, s, font, size, p, U, V, vertical=True, pitch=1.12, jit=0.0, lines=1.5):
    """p = centre of the first glyph; vertical text runs along -V, new lines along -U"""
    U, V = np.asarray(U, float), np.asarray(V, float); p = np.asarray(p, float)
    for j, ln in enumerate(s.split("/")):
        for i, ch in enumerate(ln):
            if ch in " 　": continue
            G, F = glyph(ch, font); a = rr(-1, 1) * jit * 2; c, d = np.cos(a), np.sin(a); k = size * (1 + rr(-1, 1) * jit); o = p + (-V * i * size * pitch - U * j * size * lines if vertical else U * i * size * pitch - V * j * size * lines) + (U * rr(-1, 1) + V * rr(-1, 1)) * jit * size * .5
            Q = o + ((G[:, :1] * c - G[:, 1:2] * d) * U + (G[:, :1] * d + G[:, 1:2] * c) * V) * k
            if F: b.add(mat, Q, F, np.repeat(G[:, :2], 1, 0)[np.concatenate([np.array(f) for f in F])])
def desk(b, c, z, rot=0.0, H=HD, S=HS, W=1.08, bench=True, m="board"):
    """two-seat desk with a shelf under the top, sledge feet; bench with a back rail.  Local +x = towards the pupils"""
    T = tf((c[0], c[1], z), rot); O = T(0, 0, 0); X, Y, Z = T(1, 0, 0) - O, T(0, 1, 0) - O, T(0, 0, 1) - O; w = W / 2; s = .05
    for i in range(2): plank(b, "n_desk", T(-.10 + i * .20, -w, H - .012 - i * .012 + .0), T(-.10 + i * .20, w, H - .012 - i * .012), .199, .024, unit(Z + X * .06), edge=.002)
    bar(b, "n_desk", T(-.205, -w, H + .002), T(-.205, w, H + .002), .025, .030, N=Z); bar(b, "n_ink", T(-.155, -.16, H + .0065), T(-.155, .16, H + .0065), .014, .002, N=Z)
    for y in (-w + .06, w - .06):
        for x in (-.15, .15): bar(b, "n_desk", T(x, y, .04), T(x, y, H - .03), .042, .042, N=Y)
        bar(b, "n_desk", T(-.20, y, .025), T(.20, y, .025), .05, .045, N=Z); bar(b, "n_desk", T(-.15, y, H - .055), T(.15, y, H - .055), .05, .024, N=Y)
        plank(b, "n_desk", T(-.15, y, H - .10), T(.15, y, H - .10), .13, .012, Y)
    plank(b, "n_desk", T(0, -w + .07, H - .155), T(0, w - .07, H - .155), .30, .012, Z); plank(b, "n_desk", T(-.155, -w + .06, H - .10), T(-.155, w - .06, H - .10), .13, .014, X); bar(b, "n_desk", T(-.13, -w + .06, .10), T(-.13, w - .06, .10), .045, .025, N=X)
    if bench:
        x0 = .46
        plank(b, "n_desk", T(x0, -w + .02, S - .011), T(x0, w - .02, S - .011), .25, .022, Z, edge=.002)
        for y in (-w + .08, w - .08):
            bar(b, "n_desk", T(x0 - .095, y, .03), T(x0 - .095, y, S - .02), .038, .038, N=Y); bar(b, "n_desk", T(x0 + .10, y, .03), T(x0 + .165, y, S + .31), .038, .038, N=Y); bar(b, "n_desk", T(x0 - .14, y, .02), T(x0 + .15, y, .02), .042, .038, N=Z); bar(b, "n_desk", T(x0 - .095, y, S - .045), T(x0 + .10, y, S - .045), .04, .022, N=Y)
        bar(b, "n_desk", T(x0 + .150, -w + .03, S + .27), T(x0 + .150, w - .03, S + .27), .075, .018, N=X); bar(b, "n_desk", T(x0, -w + .08, .11), T(x0, w - .08, .11), .036, .022, N=X)
def frame_(b, c, u, v, w, h, mat, inner, fw=.045):
    c, u, v = np.array(c, float), np.array(u, float), np.array(v, float); n = np.cross(u, v)
    for s in (-1, 1): bar(b, mat, c + u * s * (w / 2) - v * h / 2, c + u * s * (w / 2) + v * h / 2, fw, .024, N=n); bar(b, mat, c + v * s * (h / 2) - u * (w / 2 + fw / 2), c + v * s * (h / 2) + u * (w / 2 + fw / 2), fw, .024, N=n)
    quad(b, inner, np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2]) + n * .004)
def clock(b, c, u, v):
    """eight-sided pendulum clock"""
    c, u, v = np.array(c, float), np.array(u, float), np.array(v, float); n = np.cross(u, v); r0 = .175; a = np.arange(8) * np.pi / 4 + np.pi / 8; ring = lambda r, d: np.array([c + n * d + (u * np.cos(t) + v * np.sin(t)) * r for t in a])
    X = np.stack([ring(r0, 0), ring(r0, .07), ring(r0 - .02, .085), ring(r0 - .052, .078)], 1); X = np.concatenate([X, X[:1]]); grid_surface(b, "n_dark", X)
    t = np.linspace(0, 2 * np.pi, 41)[:-1]; q = lambda r, d, cc=c: np.array([cc + n * d + (u * np.cos(s) + v * np.sin(s)) * r for s in t]); quad(b, "n_dial", q(.126, .076), uv=np.zeros((40, 2))); tube(b, "n_brass", np.vstack([q(.127, .078), q(.127, .078)[:1]]), .005, 6)
    for i in range(12): s = np.pi / 2 - i * np.pi / 6; d = u * np.cos(s) + v * np.sin(s); text(b, "n_ink", ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"][i][:1] if False else str(12 if i == 0 else i), "min", .026, c + n * .0775 + d * .102, u, v, False, .55) if i in (0, 3, 6, 9) else bar(b, "n_ink", c + n * .0772 + d * .094, c + n * .0772 + d * .110, .004, .0008, N=n)
    for s, l, w in ((np.pi / 2 - 2 * np.pi * (9 + 40 / 60) / 12, .062, .008), (np.pi / 2 - 2 * np.pi * 40 / 60, .095, .005)): d = u * np.cos(s) + v * np.sin(s); bar(b, "n_ink", c + n * .080 - d * .012, c + n * .080 + d * l, w, .002, N=n)
    lo = c - v * .27; w = .10; bar(b, "n_dark", lo + n * .035 + v * .15, lo + n * .035 - v * .10, 2 * w, .07, N=n); quad(b, "n_glassd", np.array([lo - u * .07 - v * .07, lo + u * .07 - v * .07, lo + u * .07 + v * .06, lo - u * .07 + v * .06]) + n * .0715); tube(b, "n_brass", [lo + n * .073 + v * .06, lo + n * .073 - v * .02], .002, 6); tube(b, "n_brass", [lo + n * .072 - v * .03, lo + n * .076 - v * .03], .022, 20)
def lamp(b, x, y, z, zc):
    """enamel shade on a cloth-covered flex"""
    tube(b, "n_ink", [[x, y, z + .10], [x, y, zc]], .003, 6); r = np.array([.018, .024, .07, .135, .165, .168]); h = np.array([.10, .07, .055, .022, -.012, -.018]); a = np.linspace(0, 2 * np.pi, 33); X = np.array([[[x + q * np.cos(t), y + q * np.sin(t), z + k] for q, k in zip(r, h)] for t in a]); grid_surface(b, "n_enamel", X, flip=True); grid_surface(b, "n_enamelw", X - [0, 0, .002]); tube(b, "n_brass", [[x, y, z + .06], [x, y, z + .01]], .016, 12); t = np.linspace(0, np.pi, 9); tube(b, "n_bulb", np.stack([np.full(9, x), np.full(9, y), z - .028 + .038 * np.cos(t)], 1), np.maximum(.030 * np.sin(t), .002), 14)
def organ(b, c, rot):
    """reed organ: case, keys, knee levers, two treadles, music stand; stool"""
    T = tf(c, rot); O = T(0, 0, 0); X, Y, Z = T(1, 0, 0) - O, T(0, 1, 0) - O, T(0, 0, 1) - O; w, d = 1.05, .40
    for s in (-1, 1): plank(b, "n_dark", T(s * w / 2, 0, 0), T(s * w / 2, 0, .92), d, .028, X); bar(b, "n_dark", T(s * (w / 2 - .05), -d / 2 - .13, 0), T(s * (w / 2 - .05), -d / 2 - .13, .62), .05, .05, N=X)
    plank(b, "n_dark", T(-w / 2, 0, .93), T(w / 2, 0, .93), d + .04, .024, Z); plank(b, "n_dark", T(-w / 2, d / 2 - .02, .47), T(w / 2, d / 2 - .02, .47), .90, .015, Y); plank(b, "n_dark", T(-w / 2, -d / 2 + .02, .32), T(w / 2, -d / 2 + .02, .32), .62, .015, Y); plank(b, "n_dark", T(-w / 2, -d / 2 - .07, .635), T(w / 2, -d / 2 - .07, .635), .20, .022, Z); plank(b, "n_dark", T(-w / 2, -d / 2 + .03, .81), T(w / 2, -d / 2 + .03, .81), .22, .014, Y)
    n = 29; k = (w - .10) / n
    for i in range(n):
        x = -w / 2 + .05 + (i + .5) * k; bar(b, "n_ivory", T(x, -d / 2 - .155, .662), T(x, -d / 2 - .02, .662), k - .0015, .020, N=Z)
        if i % 7 not in (2, 6) and i < n - 1: bar(b, "n_ink", T(x + k / 2, -d / 2 - .10, .678), T(x + k / 2, -d / 2 - .02, .678), k * .5, .018, N=Z)
    bar(b, "n_dark", T(-w / 2, -d / 2 - .165, .655), T(w / 2, -d / 2 - .165, .655), .045, .02, N=Y); plank(b, "n_dark", T(-.22, -.10, 1.05), T(.22, -.10, 1.05), .22, .012, Y - Z * .25 * -1); plank(b, "n_paper", T(-.12, -.125, 1.06), T(.12, -.125, 1.06), .17, .004, Y - Z * .25 * -1)
    for s in (-1, 1): plank(b, "n_dark", T(s * .15, -d / 2 - .22, .05), T(s * .15, -d / 2 + .02, .15), .20, .02, Z)
    stool(b, T(0, -.62, 0), rot, .46)
def stool(b, c, rot, h):
    T = tf(c, rot); O = T(0, 0, 0); Y = T(0, 1, 0) - O; Z = UP; plank(b, "n_dark", T(-.17, 0, h - .012), T(.17, 0, h - .012), .30, .024, Z)
    for x in (-.13, .13):
        for y in (-.11, .11): bar(b, "n_dark", T(x * 1.08, y * 1.08, 0), T(x, y, h - .02), .032, .032, N=Y)
        bar(b, "n_dark", T(x, -.11, .14), T(x, .11, .14), .03, .02, N=Z)
    bar(b, "n_dark", T(-.13, 0, .14), T(.13, 0, .14), .03, .02, N=Z)
def shelf(b, c, rot, w, h, d, n, fill=True):
    T = tf(c, rot); O = T(0, 0, 0); X, Y = T(1, 0, 0) - O, T(0, 1, 0) - O
    for s in (-1, 1): plank(b, "n_dark", T(s * w / 2, 0, 0), T(s * w / 2, 0, h), d, .022, X)
    plank(b, "n_dark", T(-w / 2, d / 2 - .01, h / 2), T(w / 2, d / 2 - .01, h / 2), h, .010, Y)
    for i in range(n + 1):
        z = .05 + (h - .06) * i / n; plank(b, "n_dark", T(-w / 2, 0, z), T(w / 2, 0, z), d, .02, UP)
        if fill and i < n:
            x = -w / 2 + .04
            while x < w / 2 - .08:
                t = rr(.012, .045); hh = min(rr(.17, .25), (h - .06) / n - .05)
                if RNG.random() < .86: bar(b, ("n_book1", "n_book2", "n_book3", "n_paper")[int(RNG.integers(4))], T(x + t / 2, .01, z + .012), T(x + t / 2 + rr(-.004, .004), .01, z + .012 + hh), t - .001 if True else 0, rr(.13, .17), N=Y)
                x += t if RNG.random() < .93 else rr(.05, .2)
def tablet(b, c, size, rot, mat="n_desk", drawers=0):
    """teacher's table / office desk"""
    T = tf(c, rot); O = T(0, 0, 0); X, Y = T(1, 0, 0) - O, T(0, 1, 0) - O; w, d, h = size; plank(b, mat, T(-w / 2, 0, h - .013), T(w / 2, 0, h - .013), d, .026, UP, edge=.002)
    for sx in (-1, 1):
        for sy in (-1, 1): bar(b, mat, T(sx * (w / 2 - .05), sy * (d / 2 - .05), 0), T(sx * (w / 2 - .05), sy * (d / 2 - .05), h - .02), .05, .05, N=Y)
        bar(b, mat, T(sx * (w / 2 - .05), -d / 2 + .05, h - .085), T(sx * (w / 2 - .05), d / 2 - .05, h - .085), .12, .02, N=X); bar(b, mat, T(sx * (w / 2 - .05), -d / 2 + .05, .12), T(sx * (w / 2 - .05), d / 2 - .05, .12), .04, .025, N=X)
    for sy in (-1, 1): bar(b, mat, T(-w / 2 + .05, sy * (d / 2 - .05), h - .085), T(w / 2 - .05, sy * (d / 2 - .05), h - .085), .12, .02, N=Y)
    for i in range(drawers): x = -w / 2 + .10 + (i + .5) * (w - .2) / drawers; bar(b, mat, T(x - (w - .2) / drawers / 2 + .015, -d / 2 + .035, h - .085), T(x + (w - .2) / drawers / 2 - .015, -d / 2 + .035, h - .085), .09, .014, N=Y); tube(b, "n_iron", [T(x, -d / 2 + .025, h - .085), T(x, -d / 2 + .005, h - .085)], .010, 10)
def book(b, T, x, y, z, rot, open_=True, mat="n_book1", s=1.0):
    r = np.radians(rot); u = np.array([np.cos(r), np.sin(r), 0]); v = np.array([-np.sin(r), np.cos(r), 0]); P = lambda a, c, h: T(x, y, 0) * [1, 1, 0] + [0, 0, 0] + u * a * s + v * c * s + np.array([0, 0, z + h])
    if not open_: bar(b, mat, P(-.075, 0, .006), P(.075, 0, .006), .105 * s, .011, N=UP, ch=.001); return
    a = np.linspace(-1, 1, 15); X = np.array([[P(-.075 + .15 * k, q * .108, .003 + .011 * (abs(q) ** .6) * np.exp(-abs(q) * .9) * 1.6) for k in (0, 1)] for q in a]); grid_surface(b, "n_page", X, flip=False); bar(b, mat, P(-.078, 0, .001), P(.078, 0, .001), .222 * s, .002, N=UP, ch=.0004)
    for side in (-1, 1):
        for j in range(5): c0 = side * (.022 + j * .018); bar(b, "n_print", P(.052 - .11 * (j == 4) * .4, c0, .0155 - .0016 * abs(c0 / .108) * 4), P(-.055, c0, .0155 - .0016 * abs(c0 / .108) * 4), .006, .0004, N=UP, ch=.0001)
BOOKS = None
def build(b):
    global BOOKS; BOOKS = B2 = Bag("deskthings")
    # ------------------------------------------------ east class room
    for x, y in DESKS: desk(b, (x, y), ZE, rot=rr(-.8, .8))
    T0 = tf((0, 0, 0), 0)
    for i, (x, y) in enumerate(DESKS):
        for s in (-1, 1):
            yy = y + s * .27 + rr(-.015, .015); k = (i * 2 + (s > 0)) % 5; book(B2, T0, x + .02 + rr(-.01, .01), yy, ZE + HD - .016, 0 + rr(-7, 7), True, ("n_book1", "n_book2")[k % 2])
            if k in (1, 3): tube(B2, "n_pencil", [[x - .10, yy + .03, ZE + HD + .006], [x - .085, yy + .19 * s * .9, ZE + HD + .006]], .0036, 6)
            if k in (0, 2): bar(B2, "n_dark", [x - .125, yy - .09, ZE + HD + .012], [x - .125, yy + .09, ZE + HD + .012], .055, .025, N=UP)                    # pencil box
            if k == 4: bar(B2, "n_slate", [x - .10, yy + s * .19 - .06, ZE + HD - .002], [x - .10, yy + s * .19 + .06, ZE + HD - .002], .18, .008, N=UP)
    zs = .135; tablet(b, (31.44, 2.62, zs), (1.10, .55, .78), 90, "n_desk"); vase(b, 31.42, 2.24, zs + .78); book(b, T0, 31.44, 2.72, zs + .782, 0, True, "n_book2", 1.15); book(b, T0, 31.50, 3.02, zs + .782, 12, False, "n_book1"); book(b, T0, 31.50, 3.02, zs + .795, -5, False, "n_book2")
    # board: today's reading, drawing of a blossom, date and duty pupils at the margins
    U, V = np.array([0, 1.0, 0]), np.array([0, 0, 1.0]); xb = 30.5505; tb = lambda m, s, f, sz, y, z, **k: text(b, m, s, f, sz, (xb, y, z), U, V, True, **k)
    tb("n_chalk", "サイタ/サイタ", "kyob", .150, 5.02, 1.395, jit=.045, pitch=1.25, lines=1.75); tb("n_chalk", "サクラガ/サイタ", "kyob", .150, 4.45, 1.395, jit=.045, pitch=1.25, lines=1.75); tb("n_chalk", "四月十日　月曜", "kyo", .062, 5.80, 1.43, jit=.04); tb("n_chalk_yel", "ヨミカタ", "kyo", .075, 5.60, 1.42, jit=.04); tb("n_chalk", "日直　はる　正一", "kyo", .050, 3.33, 1.42, jit=.04)
    for i in range(5): a = np.pi / 2 + i * 2 * np.pi / 5; c = np.array([xb + .0004, 3.72, 1.14]); d = U * np.cos(a) + V * np.sin(a); e = U * -np.sin(a) + V * np.cos(a); q = [c + d * .02, c + d * .07 + e * .042, c + d * .125 + e * .030, c + d * .108, c + d * .125 - e * .030, c + d * .07 - e * .042, c + d * .02]; [bar(b, "n_chalk_red", p, r, .007, .0006, N=[1, 0, 0], ch=.0001) for p, r in zip(q[:-1], q[1:])]; bar(b, "n_chalk_yel", c, c + d * .045, .004, .0006, N=[1, 0, 0], ch=.0001)
    for i in range(5): tube(b, ("n_chalkstick", "n_chalkstick", "n_chalkstick", "n_chalk_redstick", "n_chalkstick")[i], [[30.60, 3.7 + i * .11, .632], [30.605, 3.76 + i * .11, .632]], .005, 8)
    bar(b, "n_dark", [30.59, 5.2, .645], [30.59, 5.35, .645], .055, .035, N=UP)
    frame_(b, (30.535, 4.60, 2.62), -U * -1, V, 1.30, .42, "n_dark", "n_paperold"); [text(b, "n_ink", ch, "gyo", .27, (30.542, 4.60 + dy, 2.62), U, V) for ch, dy in (("誠", .42), ("至", -.42 + .0))] if False else [text(b, "n_ink", ch, "gyo", .29, (30.542, 4.60 + dy, 2.62), U, V) for ch, dy in (("至", .34), ("誠", -.34))]
    clock(b, (30.55, 6.85 - .02, 2.02 + .55), U, V); lampy = [(33.4, 2.9), (33.4, 6.3), (36.6, 2.9), (36.6, 6.3)]; [lamp(b, x, y, 2.35, 3.09) for x, y in lampy]
    # kana chart on the cupboard back at the left of the board, abacus on the right one
    chart(b, (30.565, 2.32, 1.50), U, V, .80, 1.20); abacus(b, (30.56, 6.84, 1.45), U, V)
    organ(b, (31.95 + .35, 1.42, ZE), 180 - 18)
    # hill-side wall and back wall: brush writing by the pupils on the measured rails, notices, shelves
    W2 = ["ハル", "サクラ", "ヒノデ", "ハナ", "ニッポン", "ヤマ", "サクラ", "ハル"]; k = 0
    for y in np.arange(1.62, 7.95, .335): writing(b, (39.355, y, 2.17), -U, V, W2[k % 8]); k += 1
    for y in np.arange(1.62, 7.95, .335): writing(b, (39.355, y, 2.60 - .02), -U, V, W2[(k * 3 + 1) % 8], h=.29) if False else None; k += 1
    for y in (1.62, 7.70): shelf(b, (39.20, y, ZE), -90, .74 if y > 5 else .60, .86, .27, 2); 
    bucket(b, 39.05, 7.10, ZE); [tube(b, "n_bamboo", [[39.32, 7.33 + i * .09, ZE + .02], [39.36, 7.33 + i * .09, ZE + 1.12]], .011, 8) for i in range(2)]; [broom(b, 39.30, 7.33 + i * .09, ZE) for i in range(2)]
    # ------------------------------------------------ west: class room A (board on the entrance wall), class room B, staff room
    for x in (4.75, 5.68, 6.61, 7.54, 8.47):
        for y in (2.85, 4.45, 6.05, 7.45): desk(b, (x, y), 0.0, rot=rr(-1, 1))
    board(b, (2.855, 5.02, 1.42), U, V, 3.3, 1.05); f = FL(b); f.boards((2.86, 3.0, 3.75, 7.05), "y", .18, (5.0,), const(.16), "n_stage", joists=False, nails=False, t=.022, var=.002); plank(b, "n_stage", [3.755, 3.0, .08], [3.755, 7.05, .08], .16, .02, [1, 0, 0]); [plank(b, "n_stage", [2.86, y, .08], [3.75, y, .08], .16, .02, [0, 1, 0]) for y in (3.0, 7.05)]
    tablet(b, (3.42, 3.7, .16), (1.05, .5, .76), 90); clock(b, (2.85, 7.45, 2.45), U, V); [lamp(b, x, y, 2.30, ZC) for x in (4.8, 8.0) for y in (3.4, 6.6)]
    text(b, "n_chalk", "二たす三は五", "kyo", .13, (2.872, 5.9, 1.78), U, V, True, jit=.04); text(b, "n_chalk", "５＋２＝７/４＋４＝８/９－３＝６", "kyo", .12, (2.872, 4.1, 1.72), U, V, False, jit=.04, pitch=1.0)
    for x in (12.55, 13.48, 14.41, 15.34)[::-1]:
        for y in (2.85, 4.45, 6.05, 7.45): desk(b, (x - 1.2, y), 0.0, rot=180 + rr(-1, 1))
    board(b, (17.165, 5.02, 1.42), -U, V, 3.3, 1.05); f.boards((16.25, 3.0, 17.14, 7.05), "y", .18, (5.0,), const(.16), "n_stage", joists=False, nails=False, t=.022, var=.002); plank(b, "n_stage", [16.245, 3.0, .08], [16.245, 7.05, .08], .16, .02, [1, 0, 0]); [plank(b, "n_stage", [16.25, y, .08], [17.14, y, .08], .16, .02, [0, 1, 0]) for y in (3.0, 7.05)]
    tablet(b, (16.6, 6.3, .16), (1.05, .5, .76), -90); [lamp(b, x, y, 2.30, ZC) for x in (12.0, 15.2) for y in (3.4, 6.6)]
    for (x, y, r) in ((18.6, 6.2, 0), (18.6, 4.9, 180), (20.0, 6.2, 0), (20.0, 4.9, 180), (19.3, 3.3, 90)): tablet(b, (x, y, 0), (1.12, .62, .74), r, "n_dark", 2); a = np.radians(r); stool(b, (x + np.sin(a) * .62, y - np.cos(a) * .62, 0), r, .43); papers(b, x, y, .742)
    shelf(b, (17.52, 4.2, 0), 90, 1.4, 1.85, .33, 4); shelf(b, (17.52, 5.75, 0), 90, 1.4, 1.85, .33, 4); clock(b, (21.72, 4.6, 2.35), -U, V); [lamp(b, x, 5.5, 2.25, ZC) for x in (18.6, 20.4)]; stovepot(b, 21.0, 3.0)
    # entrance: shoe racks along the west wall and by the step; corridor: water jar shelf, bell
    for y in (4.6, 6.0, 7.3): rack(b, (.32, y, -.62), 90, 1.25)
    tube(b, "n_brass", [[4.62, 1.62, 2.55], [4.62, 1.62, 2.50], [4.62, 1.62, 2.44], [4.62, 1.62, 2.40]], [.02, .05, .058, .075], 20); tube(b, "n_rope", [[4.62, 1.62, 2.40], [4.62, 1.62, 2.05]], .006, 6); bar(b, "n_dark", [4.62, 1.78, 2.60], [4.62, 1.55, 2.60], .04, .03, N=UP); [lamp(b, x, .95, 2.45, ZCC) for x in (6.4, 12.8, 19.0)]
def board(b, c, u, v, w, h):
    c, u, v = np.array(c, float), np.array(u, float), np.array(v, float); n = np.cross(u, v); quad(b, "n_blackboard", np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2]) + n * .012)
    for s in (-1, 1): bar(b, "frame", c + u * s * w / 2 - v * h / 2, c + u * s * w / 2 + v * h / 2, .045, .035, N=n); bar(b, "frame", c + v * s * h / 2 - u * (w / 2 + .02), c + v * s * h / 2 + u * (w / 2 + .02), .045, .035, N=n)
    bar(b, "frame", c - v * (h / 2 + .02) + n * .05 - u * w / 2, c - v * (h / 2 + .02) + n * .05 + u * w / 2, .07, .014, N=v)
def writing(b, c, u, v, s, w=.245, h=.33):
    c, u, v = np.array(c, float) + 0, np.array(u, float), np.array(v, float); n = np.cross(u, v); a = rr(-.02, .02); X = np.array([[c + u * (i - .5) * w + v * ((j - .5) * h) + n * (.006 + .012 * (1 - j) ** 2 * abs(rr(.2, 1))) + u * a * (j - 1) * h for j in np.linspace(0, 1, 5)] for i in (0, 1)]); grid_surface(b, "n_paper", X, flip=False); k = min(.135, .29 / len(s)); text(b, "n_ink", s, ("kai", "gyo")[int(RNG.integers(2))], k, c + v * (h / 2 - .03 - k * .5 - (.29 - len(s) * k) * .25) + n * .020 + u * .02, u, v, True, 1.02, jit=.06)
    for s_ in (-1, 1): tube(b, "n_iron", [c + u * s_ * w * .4 + v * h * .47 + n * .006, c + u * s_ * w * .4 + v * h * .47 + n * .012], .004, 6)
def chart(b, c, u, v, w, h):
    """hanging chart of the fifty sounds"""
    c, u, v = np.array(c, float), np.array(u, float), np.array(v, float); n = np.cross(u, v); quad(b, "n_paperold", np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2]) + n * .010); [tube(b, "n_dark", [c + v * s * h / 2 - u * (w / 2 + .03) + n * .012, c + v * s * h / 2 + u * (w / 2 + .03) + n * .012], .013, 10) for s in (-1, 1)]
    K = ["アイウエオ", "カキクケコ", "サシスセソ", "タチツテト", "ナニヌネノ", "ハヒフヘホ", "マミムメモ", "ヤイユエヨ", "ラリルレロ", "ワヰウヱヲ"]; [text(b, "n_ink", s, "kyob", .062, c + u * (w / 2 - .055 - i * .0765) + v * (h / 2 - .22) + n * .0115, u, v, True, 3.05) for i, s in enumerate(K)]; text(b, "n_ink", "五十音", "min", .075, c + v * (h / 2 - .085) - u * .11 + n * .0115, u, v, False, 1.5)
def abacus(b, c, u, v):
    c, u, v = np.array(c, float), np.array(u, float), np.array(v, float); n = np.cross(u, v); w, h = .78, .34
    for s in (-1, 1): bar(b, "n_dark", c + v * s * h / 2 - u * w / 2 + n * .03, c + v * s * h / 2 + u * w / 2 + n * .03, .035, .035, N=n); bar(b, "n_dark", c + u * s * w / 2 - v * h / 2 + n * .03, c + u * s * w / 2 + v * h / 2 + n * .03, .035, .035, N=n)
    bar(b, "n_dark", c + v * .06 - u * w / 2 + n * .03, c + v * .06 + u * w / 2 + n * .03, .018, .03, N=n)
    for i in range(13):
        x = -w / 2 + (i + 1) * w / 14; tube(b, "n_bamboo", [c + u * x - v * h / 2 + n * .03, c + u * x + v * h / 2 + n * .03], .004, 6); up = i % 3 == 0; k = (i * 5) % 5
        for z in [.145 - .045 * up] + [-.155 + .030 * j + (.050 if j >= 5 - k else 0) for j in range(5)]: p = c + u * x + v * z + n * .03; tube(b, "n_bead", [p - v * .0135, p - v * .001, p + v * .001, p + v * .0135], [.008, .023, .023, .008], 12)
def vase(b, x, y, z):
    h = np.array([0, .01, .05, .10, .14, .17, .185]); r = np.array([.035, .042, .058, .050, .026, .024, .032]); tube(b, "n_celadon", np.stack([np.full(7, x), np.full(7, y), z + h], 1), r, 22)
    for i in range(6):
        a, e = rr(0, 6.28), rr(.12, .45); L = rr(.28, .46); d = np.array([np.cos(a) * e, np.sin(a) * e, 1.0]); P = np.array([[x, y, z + .10] + d * L * t + [0, 0, -.02 * t * t] for t in np.linspace(0, 1, 6)]); tube(b, "n_twig", P, np.linspace(.0035, .0015, 6), 6)
        for j in range(16): t = rr(.42, 1.0); p = np.array([x, y, z + .10]) + d * L * t + RNG.normal(0, .014, 3); blossom(b, p, unit(RNG.normal(0, 1, 3) + [0, 0, .4]), rr(.013, .017))
def blossom(b, p, n, r):
    U, V, N = frame(n if abs(n[2]) < .9 else [1, 0, .1], n); U, V = V, U; N = unit(n); U = unit(np.cross(N, [.3, .5, .8])); V = np.cross(N, U); a0 = rr(0, 6.28)
    for i in range(5):
        a = a0 + i * 2 * np.pi / 5; d = U * np.cos(a) + V * np.sin(a); e = -U * np.sin(a) + V * np.cos(a); q = [p, p + d * r * .55 + e * r * .42 + N * r * .16, p + d * r * .98 + e * r * .20 + N * r * .22, p + d * r * .88 + N * r * .20, p + d * r * .98 - e * r * .20 + N * r * .22, p + d * r * .55 - e * r * .42 + N * r * .16]; b.add("n_petal", q, [[0, 1, 2, 3, 4, 5][::-1]], np.zeros((6, 2)))
    tube(b, "n_stamen", [p, p + N * r * .25], [.0022, .0010], 5)
def bucket(b, x, y, z):
    tube(b, "n_zinc", [[x, y, z], [x, y, z + .24]], [.105, .145], 24, cap=False); tube(b, "n_zinc", [[x, y, z + .245], [x, y, z + .008]], [.143, .103], 24); t = np.linspace(0, np.pi, 14); tube(b, "n_iron", np.stack([x + .145 * np.cos(t), np.full(14, y), z + .235 + .06 * np.sin(t)], 1), .003, 6)
def broom(b, x, y, z):
    for i in range(46): a = rr(0, 6.28); r = rr(0, .05); tube(b, "n_straw", [[x + r * .25 * np.cos(a) + .01, y + r * .25 * np.sin(a), z + .36], [x + r * np.cos(a) * .6, y + r * 1.7 * np.sin(a), z + .01]], .0014, 4, cap=False)
    tube(b, "n_rope", [[x + .01, y, z + .33], [x + .01, y, z + .27]], .017, 10)
def papers(b, x, y, z):
    for i in range(4): c = (x + rr(-.4, .4), y + rr(-.18, .18), z + .003 + .001 * i); a = rr(-.4, .4); u = np.array([np.cos(a), np.sin(a), 0]); bar(b, "n_paper", np.array(c) - u * .12, np.array(c) + u * .12, .17, .003 + .01 * (i == 2), N=UP, ch=.0004)
    bar(b, "n_dark", [x + .30, y + .10, z + .02], [x + .44, y + .10, z + .02], .08, .035, N=UP); tube(b, "n_celadon", [[x - .42, y + .14, z], [x - .42, y + .14, z + .07]], [.030, .038], 16)
def stovepot(b, x, y):
    tube(b, "n_iron", [[x, y, 0], [x, y, .04], [x, y, .30], [x, y, .34]], [.17, .20, .24, .25], 28); tube(b, "n_ash", [[x, y, .30], [x, y, .305]], .23, 24); t = np.linspace(0, np.pi, 11); tube(b, "n_iron", np.stack([np.full(11, x), np.full(11, y), .43 - .085 * np.cos(t)], 1), np.maximum(.105 * np.sin(t), .004), 20); tube(b, "n_iron", [[x + .09, y, .43], [x + .15, y, .49], [x + .17, y, .50]], [.018, .012, .009], 8); a = np.linspace(.2, np.pi - .2, 12); tube(b, "n_iron", np.stack([x + .10 * np.cos(a), np.full(12, y), .48 + .11 * np.sin(a)], 1), .005, 6)
def rack(b, c, rot, w):
    """shoe rack with straw sandals and geta"""
    T = tf(c, rot); O = T(0, 0, 0); X, Y = T(1, 0, 0) - O, T(0, 1, 0) - O; h = .98; d = .28
    for s in np.linspace(-.5, .5, 6): plank(b, "n_dark", T(s * w, 0, 0), T(s * w, 0, h), d, .016, X)
    for i in range(5):
        z = .04 + i * (h - .05) / 4; plank(b, "n_dark", T(-w / 2, 0, z), T(w / 2, 0, z), d, .016, UP)
        if i < 4:
            for j in range(5):
                if RNG.random() < .8:
                    for s in (-.045, .045): x = (-.5 + (j + .5) / 5) * w + s; m = ("n_straw", "n_geta", "n_straw", "n_leather")[int(RNG.integers(4))] if s < 0 else m; bar(b, m, T(x, -.10, z + .022), T(x, .10, z + .022), .072, .022 if m != "n_leather" else .055, N=UP, ch=.006); m == "n_geta" and [bar(b, m, T(x - .035, q, z + .012), T(x + .035, q, z + .012), .015, .02, N=UP) for q in (-.05, .05)]
