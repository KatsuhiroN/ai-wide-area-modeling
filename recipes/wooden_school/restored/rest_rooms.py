"""Floors, ceilings, stage, passage, door canopies, steps.  Board widths, joints and levels as measured."""
import env, floors
from env import *
from floors import FL, tf
def ground(x, y): return -.62
def inside_west(b):
    f = FL(b)
    f.boards((2.85, 1.91, 9.90, 8.12), "y", .225, (5.47, 4.56), WP.floorW, "floor", var=.003, jmat="beam"); f.boards((10.07, 1.91, 17.17, 8.12), "y", .208, (5.47, 4.57), WP.floorW, "floor", var=.003, jmat="beam"); f.boards((17.33, 1.91, 21.74, 8.12), "y", .236, (5.47, 4.55), WP.floorW, "floor", var=.003, jmat="beam")
    f.boards((2.80, .06, 21.76, 1.77), "x", .235, (6.38, 8.25, 11.9, 13.65, 15.5, 18.7), WP.floorC, "floor_c", var=.004, jmat="beam")
    for x0, x1 in ((2.85, 9.92), (10.05, 17.18), (17.32, 21.74)):
        n = int(round((x1 - x0) / .91)); f.ceil((x0, 1.88, x1, 8.13), "x", .30, WP.ceilW, "ceil", list(np.linspace(x0, x1, n * 2 + 1)[1:-1:1]), bmat="beam", bt=(.034, .030)); f.edge([(x0, 1.90), (x1, 1.90), (x1, 8.10), (x0, 8.10), (x0, 1.90)], WP.ceilW)
    f.ceil((2.84, .06, 21.74, 1.77), "x", .285, WP.ceilC, "ceil", list(np.arange(3.3, 21.7, .455)), bmat="beam", bt=(.034, .030)); f.edge([(2.84, .08), (21.74, .08), (21.74, 1.75), (2.84, 1.75), (2.84, .08)], WP.ceilC); f.ceil((.10, .08, 2.70, 8.12), "y", .30, WP.ceilW, "ceil", [], bmat="beam"); [bar(b, "beam", [.1, y, 3.03], [2.7, y, 3.03], .034, .030, N=UP) for y in np.arange(.5, 8.1, .455)]
    for x in (6.42, 11.87, 17.27): bar(b, "beam", [x, .05, 2.42], [x, 1.78, 2.42], .16, .115, N=[1, 0, 0])
    # entrance hall: trodden earth, stone step, raised ledge towards the corridor, shoe racks
    X = np.array([[[x, y, -.625 + .006 * np.sin(x * 4.1 + y * 2.3) + .004 * np.sin(x * 9 - y * 7)] for y in np.linspace(.05, 8.3, 60)] for x in np.linspace(.05, 2.75, 24)]); grid_surface(b, "n_earth_in", X)
    bar(b, "beam", [2.72, .06, -.03], [2.72, 1.78, -.03], .12, .11, N=UP); bar(b, "found", [2.30, .16, -.42], [2.30, 1.70, -.42], .52, .38, N=UP); f.boards((2.06, .20, 2.52, 1.66), "y", .10, (), const(-.205), "floor_c", joists=False, nails=False)
    # duty room: mats, shoji line
    for i in range(2):
        for j in range(3): x0, y0 = 21.90 + i * 1.75, .12 + j * 1.76; tatami(b, x0, y0, x0 + 1.73, y0 + 1.74, 0.0)
    plank(b, "board", [21.88, 6.8, -.42], [26.3, 6.8, -.42], 2.6, .02, UP); f.ceil((21.88, .08, 26.3, 8.12), "x", .30, const(2.76), "ceil", list(np.arange(22.2, 26.2, .455)), bmat="beam")
    for i in range(4): shoji(b, "x", 21.90 + (i % 2) * .84 + (i // 2) * 1.76, 21.90 + (i % 2) * .84 + (i // 2) * 1.76 + .86, 5.46 + (.02, -.02)[i % 2], .02, 1.72)
def tatami(b, x0, y0, x1, y1, z):
    bar(b, "n_goza", [x0, (y0 + y1) / 2, z - .02], [x1, (y0 + y1) / 2, z - .02], y1 - y0 - .004, .05, N=UP); [bar(b, "n_tape", [x0, y, z + .0065], [x1, y, z + .0065], .03, .002, N=UP) for y in (y0 + .015, y1 - .015)]
def shoji(b, ax, a0, a1, c, z0, z1):
    P = (lambda a, z, n=0: np.array([a, c + n, z])) if ax == "x" else (lambda a, z, n=0: np.array([c + n, a, z])); N = np.array([0, 1.0, 0]) if ax == "x" else np.array([1.0, 0, 0])
    for a in (a0 + .015, a1 - .015): bar(b, "sash", P(a, z0), P(a, z1), .03 if ax == "x" else .028, .028 if ax == "x" else .03, N=[0, 1, 0])
    for z in (z0 + .02, z0 + .34, z1 - .02): bar(b, "sash", P(a0, z), P(a1, z), .04, .028, N=N)
    plank(b, "board", P((a0 + a1) / 2, z0 + .03), P((a0 + a1) / 2, z0 + .33), a1 - a0 - .06, .008, N); quad(b, "n_shoji", np.array([P(a0, z0 + .34, -.0095), P(a1, z0 + .34, -.0095), P(a1, z1, -.0095), P(a0, z1, -.0095)]))
    for a in np.linspace(a0, a1, 5)[1:-1]: bar(b, "sash", P(a, z0 + .34), P(a, z1), .008, .016, N=[0, 1, 0] if ax == "x" else [1, 0, 0])
    for z in np.linspace(z0 + .34, z1, 8)[1:-1]: bar(b, "sash", P(a0, z), P(a1, z), .008, .016, N=N)
def inside_east(b):
    f = FL(b); E = const(ZE)
    # room with the shelves behind the board wall: raised floor at .0
    f.boards((28.70, 1.62, 30.33, 7.29), "y", .14, (4.58,), const(.02), "floor_c", var=.002, jmat="beam"); f.boards((28.70, 7.29, 30.40, 8.16), "x", .21, (), E, "floor_c", var=.002, jmat="beam"); f.boards((28.70, .97, 30.33, 1.62), "x", .21, (), E, "floor_c", var=.002, jmat="beam"); plank(b, "wainscot", [28.70, 7.29, -.09], [30.33, 7.29, -.09], .19, .02, [0, 1, 0])
    # stage in front of the board (measured: x 30.56-31.86, y 1.80-7.30, top .135)
    f.boards((30.54, 1.80, 31.86, 7.30), "y", .186, (4.60,), const(.135), "n_stage", nails=True, joists=False, t=.022, var=.002); plank(b, "n_stage", [31.872, 1.80, .065], [31.872, 7.30, .065], .125, .022, [1, 0, 0]); plank(b, "n_stage", [31.850, 1.82, -.085], [31.850, 7.28, -.085], .24, .02, [1, 0, 0])
    for y in (1.80, 7.30): plank(b, "n_stage", [30.54, y, -.045], [31.86, y, -.045], .33, .022, [0, 1, 0])
    # class room floor: boards along the room (the woven mats of today were laid on top later)
    f.boards((30.52, .97, 39.38, 8.18), "x", .200, (32.3, 34.1, 35.9, 37.6), E, "floor", var=.002, jmat="beam")
    f.boards((39.54, 1.95, 42.98, 8.18), "x", .20, (41.3,), E, "floor", var=.002, jmat="beam")
    # ceilings: boards with battens; the later square plywood panels are left out
    f.ceil((30.50, .96, 39.40, 8.20), "x", .30, const(ZCE), "ceil", list(np.arange(30.95, 39.3, .455)), bmat="beam", bt=(.034, .030)); f.edge([(30.52, .98), (39.38, .98), (39.38, 8.17), (30.52, 8.17), (30.52, .98)], const(ZCE)); f.ceil((28.68, .96, 30.36, 8.20), "y", .30, const(ZCE), "ceil", [], bmat="beam"); [bar(b, "beam", [28.68, y, 3.08], [30.36, y, 3.08], .034, .03, N=UP) for y in np.arange(1.3, 8.1, .455)]; f.ceil((39.5, 1.95, 43.0, 8.2), "x", .30, const(2.95), "ceil", list(np.arange(39.9, 43, .455)), bmat="beam")
def canopy(b, x0, x1, yw, yo, zw, zo, arms):
    """small roof over a door: boards on brackets, sheet metal with standing seams"""
    s = np.sign(yo - yw); n = max(4, int(round(abs(yo - yw) / .16))); nn = unit([0, -(zo - zw) / (yo - yw), 1.0]); P = lambda x, t, d=0: np.array([x, yw + (yo - yw) * t, zw + (zo - zw) * t]) + nn * d
    for i in range(n): t = (i + .5) / n; plank(b, "eave", P(x0, t), P(x1, t), np.hypot(yo - yw, zo - zw) / n - .002, .014, nn)
    quad(b, "n_tin", np.array([P(x0 - .02, -.02, .012), P(x1 + .02, -.02, .012), P(x1 + .02, 1.03, .012), P(x0 - .02, 1.03, .012)])[::1 if s > 0 else -1]); quad(b, "n_tin", np.array([P(x0 - .02, -.02, .0085), P(x1 + .02, -.02, .0085), P(x1 + .02, 1.03, .0085), P(x0 - .02, 1.03, .0085)])[::-1 if s > 0 else 1])
    for x in np.linspace(x0, x1, max(3, int((x1 - x0) / .45) + 1)): bar(b, "n_tin", P(x, 0, .020), P(x, 1.02, .020), .012, .018, N=nn)
    bar(b, "ext", P(x0 - .01, 1, -.035), P(x1 + .01, 1, -.035), .075, .024, N=[0, 1, 0]); [plank(b, "ext", P(x, 0, -.03), P(x, 1, -.03), .08, .02, [1, 0, 0]) for x in (x0, x1)]
    for x in arms: bar(b, "ext", P(x, 0, -.055), P(x, .92, -.055), .055, .06, N=[1, 0, 0]); bar(b, "ext", [x, yw + s * .01, zw - .46], P(x, .82, -.085), .05, .05, N=[1, 0, 0]); bar(b, "ext", [x, yw + s * .015, zw - .52], [x, yw + s * .015, zw + .02], .06, .035, N=[0, 1, 0])
def outside(b):
    # wall plates: close the slot between the boards and the eaves
    bar(b, "n_extp", [-.06, 8.20, 3.225], [26.42, 8.20, 3.225], .25, .12, N=[0, 1, 0]); bar(b, "n_extp", [2.7, -.035, 3.24], [26.42, -.035, 3.24], .20, .10, N=[0, 1, 0])
    canopy(b, 9.86, 12.02, 8.30, 9.16, 2.08, 1.82, (10.03, 11.84)); canopy(b, 2.66, 4.72, 8.30, 9.10, 2.08, 1.84, (2.78, 4.60)); canopy(b, 23.53, 25.50, 8.32, 8.95, 1.66, 1.42, (23.63, 25.40)); canopy(b, 17.16, 20.06, 8.30, 9.10, 2.08, 1.84, (17.26, 18.62, 19.96)); canopy(b, -.20, 2.95, 8.30, 9.30, 2.34, 2.04, (.02, 1.4, 2.78)); canopy(b, 9.90, 12.02, -.10, -.88, 2.04, 1.80, (10.07, 11.87))
    canopy(b, 28.55, 30.50, 8.38, 9.00, 1.82, 1.66, (28.68, 30.36)); canopy(b, 34.02, 35.90, 8.38, 9.00, 1.82, 1.66, (34.12, 35.80)); canopy(b, 33.98, 35.94, .77, .10, 1.82, 1.66, (34.12, 35.80)); canopy(b, 40.36, 42.20, 8.38, 9.00, 1.78, 1.62, (40.46, 42.10))
    # stone steps at the doors (those of today's back door, yard door and east doors are measured)
    st = lambda x0, x1, y0, y1, z: bar(b, "found", [x0, (y0 + y1) / 2, (z - .95) / 2], [x1, (y0 + y1) / 2, (z - .95) / 2], abs(y1 - y0), z + .95, N=UP, ch=.012)
    for y0, y1, z in ((-.345, -.030, -.152), (-.620, -.3455, -.330), (-.905, -.6205, -.505)): st(10.04, 11.83, y0, y1, z)
    st(10.02, 11.85, 8.33, 8.83, -.14); st(10.02, 11.85, 8.835, 9.08, -.33); st(2.84, 4.54, 8.33, 8.78, -.14); st(2.84, 4.54, 8.785, 9.05, -.34); st(17.34, 19.88, 8.33, 8.78, -.14); st(17.34, 19.88, 8.785, 9.05, -.34); st(28.7, 30.4, 8.40, 9.02, -.34); st(33.95, 35.95, 8.40, 9.02, -.34); st(33.95, 35.95, .25, .75, -.34); st(40.4, 42.2, 8.40, 8.95, -.34); st(.1, 2.7, 8.32, 8.75, -.56)
    # passage between the buildings: boarded walk under a small gable roof, open at both sides
    f = FL(b); f.boards((26.45, .95, 28.48, 2.70), "x", .19, (), lambda x, y: -.03 + (np.asarray(x, float) - 26.45) * -.05, "floor_c", var=.002, jmat="beam")
    xs, xe, yr, zr = 26.46, 28.50, 1.82, 2.55
    for x in (26.56, 28.42):
        for y in (.90, 2.74): bar(b, "ext", [x, y, -.62], [x, y, 2.02], .10, .10, N=[1, 0, 0])
        bar(b, "beam", [x, .55, 2.05], [x, 3.09, 2.05], .11, .10, N=[1, 0, 0]); bar(b, "beam", [x, yr, 2.1], [x, yr, 2.48], .09, .09, N=[1, 0, 0])
    for y in (.90, 2.74, yr): bar(b, "beam", [xs, y, 2.13 if y != yr else 2.50], [xe, y, 2.13 if y != yr else 2.50], .10, .09, N=UP); 
    for s in (-1, 1):
        yo = yr + s * 1.38; k = (2.02 - zr) / abs(yo - yr); nn = unit([0, -k * s, 1.0]); n = 8
        for i in range(n): t = (i + .5) / n; y = yr + (yo - yr) * t; plank(b, "eave", [xs, y, zr + (2.02 - zr) * t], [xe, y, zr + (2.02 - zr) * t], 1.38 / n * 1.08, .013, nn)
        Q = np.array([[xs - .0, yr, zr + .014], [xe, yr, zr + .014], [xe, yo + s * .03, 2.02 + .004], [xs, yo + s * .03, 2.02 + .004]]); quad(b, "n_tin", Q[::-1 if s > 0 else 1]); quad(b, "n_tin", (Q - [0, 0, .003])[::1 if s > 0 else -1])
        for x in np.arange(xs + .02, xe, .4): bar(b, "n_tin", [x, yr, zr + .024], [x, yo, 2.02 + .022], .012, .02, N=nn)
        for x in np.arange(xs + .1, xe, .36): bar(b, "beam", [x, yr, zr - .03], [x, yo, 1.99], .04, .045, N=nn)
        bar(b, "ext", [xs, yo, 2.0], [xe, yo, 2.0], .07, .022, N=[0, 1, 0])
    bar(b, "n_tin", [xs, yr, zr + .035], [xe, yr, zr + .035], .16, .02, N=UP)
    for s, y in ((-1, .90), (1, 2.74)): [bar(b, "ext", [26.58, y, z], [28.4, y, z], .05, .04, N=[0, 1, 0]) for z in (.30, .72)]
def hut(b):
    """toilet hut behind the school, on its measured footprint (x -5.4 .. -1.6, y -5.2 .. 0)"""
    G = -.62; x0, x1, y0, y1 = -5.35, -1.75, -5.10, -.10; H = 1.95; bar(b, "found", [x0 - .06, (y0 + y1) / 2, G + .06], [x1 + .06, (y0 + y1) / 2, G + .06], y1 - y0 + .12, .26, N=UP)
    for x in (x0, (x0 + x1) / 2, x1):
        for y in np.linspace(y0, y1, 4): bar(b, "ext", [x, y, G], [x, y, H], .105, .105, N=[1, 0, 0])
    def clad(p, q, z0, z1, N):
        for i in range(int((z1 - z0) / .15)): z = z0 + i * .15; a, c = np.array([*p, z + .08]), np.array([*q, z + .08]); plank(b, "clap", a + np.array(N) * .062, c + np.array(N) * .062, .168, .012, unit(np.array(N) + [0, 0, .12]))
    clad((x0, y0), (x1, y0), G + .18, H, [0, -1, 0]); clad((x0, y1), (x0, y0), G + .18, H - .55, [-1, 0, 0]); clad((x1, y0), (x1, y1), G + .18, .75, [1, 0, 0]); clad((x0, y1), (x0 + 1.15, y1), G + .18, H, [0, 1, 0]); clad((x1 - 1.15, y1), (x1, y1), G + .18, H, [0, 1, 0])
    for y in np.arange(y0 + .1, y1, .12): bar(b, "ext", [x1, y, .78], [x1, y, 1.72], .022, .03, N=[1, 0, 0])
    for z in (.76, 1.74): bar(b, "ext", [x1, y0, z], [x1, y1, z], .07, .10, N=[0, 0, 1])
    xm = (x0 + x1) / 2; from roof import Roof, tiles
    for s in (-1, 1):
        xe = xm + s * 2.25; zr, ze = 3.02, 1.92; nn = unit([-(ze - zr) / (xe - xm), 0, 1.0]); L = np.hypot(xe - xm, ze - zr); n = 9; rows = 13; w = .265; nc = int((y1 - y0 + .7) / w)
        for i in range(n): t = (i + .5) / n; plank(b, "eave", [xm + (xe - xm) * t, y0 - .35, zr + (ze - zr) * t], [xm + (xe - xm) * t, y1 + .35, zr + (ze - zr) * t], L / n * 1.06, .012, nn)
        import roof as RF
        ss, sh = RF.SS, RF.SH; m = len(ss)
        for r in range(rows):
            for i in range(nc):
                y = y0 - .35 + (i + .5) * w; t0, t1 = 1 - r / rows, 1 - min((r + 1.25) / rows, 1.0); X = np.array([[[xm + (xe - xm) * t, y + (q - .5) * w, zr + (ze - zr) * t + h + .025 + dz] for q, h in zip(ss, sh)] for t, dz in ((t0 + .01, .022), (t1, 0.0))]); grid_surface(b, "tile_w", X, flip=s < 0); X2 = np.array([X[0] - [0, 0, .02], X[0]]); grid_surface(b, "tile_w", X2, flip=s < 0)
        for y in (y0 - .33, y1 + .33): bar(b, "ext", [xm, y, zr - .03], [xe, y, ze - .03], .12, .028, N=[0, 1, 0])
    from roof import ridge; ridge(b, "tile_w", [[xm, y0 - .36, 3.07], [xm, y1 + .36, 3.07]], 2, .24, .066, .255)
    for y in (y0, y1): b.add("clap", [[x0, y, H], [x1, y, H], [xm, y, 2.98]], [[0, 1, 2], [2, 1, 0]], np.array([(0, 0), (3.6, 0), (1.8, 1)]))
