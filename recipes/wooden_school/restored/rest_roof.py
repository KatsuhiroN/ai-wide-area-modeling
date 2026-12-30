"""Both roofs with every tile in place: same slopes, courses and ridge as measured, no sag, no holes."""
import env, roof
from env import *
from roof import Roof, tiles, carp, ridge, oni, eaves, hipline, gutter
def flat(R): R.res = np.zeros_like(R.res); return R
def west(b):
    R = flat(Roof(-.65, 26.85, -.70, 8.85, 3.405, .607)); T = "tile_w"
    for sl in R.slopes(): tiles(b, T, R, sl, .246, .1495, (), slip=0.0, jit=.35); carp(b, R, sl, ())
    h = R.half; ym = (R.y0 + R.y1) / 2; xs = np.linspace(R.x0 + h, R.x1 - h, 40); ridge(b, T, np.stack([xs, np.full(40, ym), R.z(xs, np.full(40, ym)) + .012], 1), 5, .30, .072, .262, hc=.034); [oni(b, T, (x, ym, float(R.z(np.array([x - d * .1]), np.array([ym]))[0]) + .02), (d, 0), .30, .34, True, .10) for x, d in ((R.x0 + h - .02, -1), (R.x1 - h + .02, 1))]
    for c, d in (((R.x0, R.y1), (1, -1)), ((R.x0, R.y0), (1, 1)), ((R.x1, R.y1), (-1, -1)), ((R.x1, R.y0), (-1, 1))): ridge(b, T, hipline(R, c, d, .22, h - .1), 2, .24, .066, .255, hc=.030); oni(b, T, hipline(R, c, d, .17, .5, .0, 2)[0], (-d[0], -d[1]), .22, .19, True)
    z = WP.eaveW; M = ("eave", "fascia", "fascia"); K = dict(tight=True); eaves(b, 8.235, 8.70, z, -.50, 26.70, "x", 1, M, **K); eaves(b, -.035, -.55, z, -.50, 26.70, "x", -1, M, **K); eaves(b, -.035, -.50, z, -.55, 8.70, "y", -1, M, **K); eaves(b, 26.435, 26.70, z, -.55, 8.70, "y", 1, M, **K)
    for y, s in ((8.93, 1), (-.78, -1)): gutter(b, [(-.62, y), (26.82, y)], 3.36, -.03)
    for x, y, wy in ((-.10, 8.93, 8.32), (26.46, 8.93, 8.32), (-.10, -.78, -.12), (26.46, -.78, -.12), (13.65, 8.93, 8.31)): tube(b, "tin_gutter", [[x, y, 3.30], [x, y, 3.22], [x, (y + wy) / 2, 3.08], [x, wy, 2.96], [x, wy, 2.7], [x, wy, 1.0], [x, wy, -.52]], .030, 12)
    return R
def east(b):
    R = flat(Roof(27.75, 43.85, .30, 9.05, 3.475, .592, gx=1.66)); T = "tile_e"
    for sl in R.slopes(): R.end = sl[0] in ("west", "east"); tiles(b, T, R, sl, .261, .183, (), slip=0.0, jit=.35); carp(b, R, sl, ()); R.end = False
    ym = (R.y0 + R.y1) / 2; xs = np.linspace(R.x0 + R.gx + .02, R.x1 - R.gx - .02, 30); zr = R.z(xs, np.full(30, ym)); ridge(b, T, np.stack([xs, np.full(30, ym), zr + .01], 1), 4, .28, .075, .262, hc=.032)
    for x, d in ((xs[0] - .05, -1), (xs[-1] + .05, 1)): oni(b, T, (x, ym, float(zr[0]) + .06), (d, 0), .36, .36, True)
    for ex, d in ((R.x0, 1), (R.x1, -1)):
        gx = ex + d * R.gx
        for sy, y in ((-1, R.y1), (1, R.y0)):
            t = np.linspace(R.gx - .12, R.half - .16, 14)
            for ox, cs, r in ((.055, 0, .062), (.33, 2, .066)): X = np.full(14, gx + d * ox); Y = y + sy * t; ridge(b, T, np.stack([X, Y, R.z(np.full(14, gx + d * .3), Y) + (.035 if cs == 0 else .02)], 1), cs, .23, r, .24, hc=.028)
            q = np.array([gx + d * .33, y + sy * (R.gx - .16)]); oni(b, T, (q[0], q[1], float(R.z(np.array([q[0]]), np.array([q[1]]))[0]) + .02), (0, -sy), .22, .19, True); ridge(b, T, hipline(R, (ex, y), (d, sy), .30, R.gx + .02, .02), 2, .24, .068, .25, hc=.030); oni(b, T, hipline(R, (ex, y), (d, sy), .25, .5, .0, 2)[0], (-d, -sy), .24, .20, True)
            t = np.linspace(R.gx - .22, R.half, 8); Y = y + sy * t; Z = R.z(np.full(8, gx + d * .3), Y)
            for i in range(7): a, c = np.array([gx + d * .06, Y[i], Z[i] - .15]), np.array([gx + d * .06, Y[i + 1], Z[i + 1] - .15]); bar(b, "ext", a, c, .20, .035, N=[1, 0, 0], ch=.004); bar(b, "ext", a + [-d * .02, 0, .085], c + [-d * .02, 0, .085], .05, .05, N=[1, 0, 0])
        xw = gx + d * .30; zb = 4.52; yk = lambda z: (z - R.z0) / R.k; Q = [[xw, R.y0 + yk(zb), zb], [xw, R.y1 - yk(zb), zb], [xw, ym, float(zr[0]) - .05]]; b.add("plaster_white", Q, [[0, 1, 2] if d < 0 else [2, 1, 0]], np.zeros((3, 2)))
        for z0, w, t in ((4.62, .11, .06), (4.80, .07, .05), (4.90, .035, .09)): bar(b, "ext", [xw - d * t / 2, R.y0 + yk(z0) + .05, z0], [xw - d * t / 2, R.y1 - yk(z0) - .05, z0], w, t, N=[1, 0, 0])
        for y in np.arange(ym - 1.6, ym + 1.7, .4): z1 = float(R.z(np.array([gx + d * .3]), np.array([y]))[0]) - .1; bar(b, "ext", [xw - d * .025, y, 4.9], [xw - d * .025, y, max(z1, 4.95)], .05, .04, N=[1, 0, 0])
    z = const(3.18); M = ("eave", "fascia_e", "fascia_e"); K = dict(tight=True, bw=.23); eaves(b, 8.235, 8.86, z, 27.95, 43.65, "x", 1, M, **K); eaves(b, .965, .49, z, 27.95, 43.65, "x", -1, M, **K); eaves(b, 28.365, 27.94, z, .49, 8.86, "y", -1, M, **K); eaves(b, 43.235, 43.66, z, .49, 8.86, "y", 1, M, **K)
    for y in (8.925, .425): bar(b, "ext", [27.80, y, 3.50], [43.80, y, 3.50], .045, .10, N=UP, seg=1.8)
    gutter(b, [(27.70, 9.035), (43.9, 9.035)], 3.475, -.035); gutter(b, [(27.70, .315), (43.9, .315)], 3.475, -.03); gutter(b, [(27.72, .30), (27.72, 9.05)], 3.42, -.02); gutter(b, [(43.88, .30), (43.88, 9.05)], 3.42, -.02)
    for x, y, wx, wy in ((28.02, 9.045, 28.36, 8.40), (28.05, .305, 28.36, .70), (43.5, 9.045, 43.24, 8.40), (43.5, .305, 43.24, .70)): tube(b, "tin_gutter", [[x, y, 3.38], [x, y, 3.28], [(x + wx) / 2, (y + wy) / 2, 3.12], [wx, wy, 2.98], [wx, wy, 2.8], [wx, wy, 1.0], [wx, wy, -.45]], .032, 12)
    return R
