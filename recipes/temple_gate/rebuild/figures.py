"""Statues as signed distance fields -> meshes (work/figs/<name>.npz: V, F).  Local frame: front = -y, x to the right of the viewer, z up, foot at z = 0, metres.
 python figures.py [nio_w nio_e rai_w rai_e jizo]     needs scikit-image; output below the folder in the environment variable SITE (default: current folder)"""
import sys, os, numpy as np
from skimage.measure import marching_cubes
H = os.environ.get("SITE", os.getcwd())
class F:
    def __init__(s, lo, hi, h): s.h = h; s.lo = np.array(lo, float); n = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 1; s.P = np.stack(np.meshgrid(*[s.lo[i] + np.arange(n[i]) * h for i in range(3)], indexing="ij"), -1).astype(np.float32); s.D = np.full(n, 9.0, np.float32)
    def u(s, d, k=.03):
        if k <= 0: s.D = np.minimum(s.D, d); return
        t = np.clip(.5 + .5 * (s.D - d) / k, 0, 1); s.D = s.D * (1 - t) + d * t - k * t * (1 - t)
    def cut(s, d): s.D = np.maximum(s.D, -d)
    def ell(s, c, r, k=.03, rot=None, cut=False):
        q = s.P - np.array(c, np.float32); q = q @ rotm(rot).astype(np.float32) if rot else q; r = np.array(r, np.float32); a = np.linalg.norm(q / r, axis=-1); b = np.linalg.norm(q / (r * r), axis=-1) + 1e-6; d = a * (a - 1) / b; s.cut(d) if cut else s.u(d, k)
    def cap(s, a, b, r0, r1=None, k=.03, cut=False):
        r1 = r0 if r1 is None else r1; a, b = np.array(a, np.float32), np.array(b, np.float32); ab = b - a; t = np.clip(((s.P - a) @ ab) / (ab @ ab), 0, 1); d = np.linalg.norm(s.P - a - t[..., None] * ab, axis=-1) - (r0 + (r1 - r0) * t); s.cut(d) if cut else s.u(d, k)
    def path(s, pts, r, k=.03): r = np.broadcast_to(r, len(pts)); [s.cap(pts[i], pts[i + 1], float(r[i]), float(r[i + 1]), k) for i in range(len(pts) - 1)]
    def loft(s, z, rx, ry, cy=None, folds=None, k=.03, cx=None):
        """elliptic cross-sections over the height; folds(theta, z) = relief in metres (theta 0 = front, grows to +x)"""
        Z = s.P[..., 2]; rx, ry = np.interp(Z, z, rx), np.interp(Z, z, ry); y0 = 0 if cy is None else np.interp(Z, z, cy); x0 = 0 if cx is None else np.interp(Z, z, cx); x, y = s.P[..., 0] - x0, s.P[..., 1] - y0; th = np.arctan2(x / rx, -y / ry); a = np.sqrt((x / rx) ** 2 + (y / ry) ** 2); R = np.sqrt(x * x + y * y) / np.maximum(a, 1e-3); d = (a - 1) * R
        if folds is not None: d = d - folds(th, Z)
        d = np.maximum(d * .8, np.maximum(z[0] - Z, Z - z[-1])); s.u(d.astype(np.float32), k)
    def slab(s, c, r, k=.01, rot=None, rnd=.01): q = s.P - np.array(c, np.float32); q = q @ rotm(rot).astype(np.float32) if rot else q; e = np.abs(q) - (np.array(r, np.float32) - rnd); s.u(np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0) - rnd, k)
    def mesh(s): D = s.D.copy(); D[[0, -1]] = np.maximum(D[[0, -1]], s.h); D[:, [0, -1]] = np.maximum(D[:, [0, -1]], s.h); D[:, :, [0, -1]] = np.maximum(D[:, :, [0, -1]], s.h); V, T, _, _ = marching_cubes(D, 0.0); return V * s.h + s.lo, T
def rotm(r):
    a, b, c = np.radians(r); X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); Q = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Q @ Y @ X
def face(f, c, r, k=.008, fierce=False):
    """nose, brows, eyes, lips, ears on a head ellipsoid with the centre c and half height r"""
    x, y, z = c; f.cap((x, y - r * .74, z + r * .18), (x, y - r * .93, z - r * .16), r * .06, r * .12, k); f.cap((x - r * .10, y - r * .86, z - r * .19), (x + r * .10, y - r * .86, z - r * .19), r * .07, None, k)
    for s in (-1, 1):
        b = .20 if fierce else .0; f.path([(x + s * r * .10, y - r * .80, z + r * (.20 - b * .4)), (x + s * r * .32, y - r * .74, z + r * (.29 + b)), (x + s * r * .54, y - r * .58, z + r * .22)], r * (.10 if fierce else .055), k); f.ell((x + s * r * .29, y - r * .70, z + r * .08), (r * .15, r * .10, r * (.10 if fierce else .055)), k); f.ell((x + s * r * .82, y + r * .02, z - r * .02), (r * .07, r * .15, r * .30 if not fierce else r * .22), k); f.ell((x + s * r * .40, y - r * .52, z - r * .28), (r * .24, r * .2, r * .22), k * 3)
    if fierce: f.ell((x, y - r * .72, z - r * .46), (r * .26, r * .14, r * .15), k); f.ell((x, y - r * .86, z - r * .46), (r * .19, r * .10, r * .08), cut=True)
    else: f.ell((x, y - r * .77, z - r * .40), (r * .19, r * .08, r * .045), k); f.ell((x, y - r * .75, z - r * .49), (r * .15, r * .08, r * .045), k)
    f.ell((x, y - r * .60, z - r * .72), (r * .26, r * .22, r * .18), k * 3)
def hand(f, p, d, up, s=1.0, grip=False):
    """palm and fingers; d = direction of the fingers, up = normal of the palm"""
    p, d, up = np.array(p, float), np.array(d, float) / np.linalg.norm(d), np.array(up, float) / np.linalg.norm(up); w = np.cross(d, up); f.ell(p + d * .045 * s, (.045 * s, .04 * s, .05 * s), .02)
    for i in range(4): a = p + d * .08 * s + w * (i - 1.5) * .024 * s; b = a + d * (.07 - .01 * abs(i - 1.3)) * s; f.path([a, b] if not grip else [a, a + d * .03 * s + up * .03 * s, a - d * .01 * s + up * .06 * s], .013 * s, .012)
    a = p + d * .03 * s + w * -.05 * s; f.path([a, a + d * .04 * s - w * .03 * s + up * .02 * s], .015 * s, .012)
def nio(m=1, h=.014):
    """muscular guardian; m = +1: the right arm (viewer's left) hangs with the thunderbolt, the left one is raised; m = -1: mirrored, open palm"""
    f = F((-.85, -.60, 0), (.85, .60, 2.78), h); f.ell((0, 0, .10), (.62, .44, .20), 0); f.ell((-.30, .05, .16), (.28, .3, .16), .05); f.ell((.3, -.05, .14), (.27, .3, .17), .05)
    hip = (0, 0, 1.12); L = [((-.13, 0, 1.06), (-.24, -.06, .68), (-.28, .02, .27)), ((.13, 0, 1.06), (.22, -.02, .68), (.20, .04, .27))]
    for a, b, c in L: f.cap(a, b, .135, .09, .04); f.cap(b, c, .085, .052, .03); f.ell((np.array(b) + c) / 2 + [0, .035, .06], (.085, .085, .14), .04); f.ell(np.array(b) + [0, -.03, 0], (.07, .07, .07), .03); f.ell(np.array(c) + [0, -.08, -.02], (.065, .15, .045), .03)
    folds = lambda t, z: .016 * np.sin(11 * t + 5 * z) * np.clip((1.24 - z) / .25, 0, 1); f.loft([.80, .92, 1.10, 1.22], [.34, .31, .25, .20], [.25, .23, .20, .16], folds=folds, k=.02); f.path([(-.20, -.10, 1.23), (0, -.18, 1.20), (.20, -.10, 1.23), (.20, .1, 1.24), (0, .16, 1.25), (-.2, .1, 1.24), (-.20, -.10, 1.23)], .038, .02); f.path([(-.02, -.20, 1.2), (.03, -.28, 1.02), (-.02, -.27, .84)], [.05, .035, .05], .02); f.path([(.05, -.20, 1.2), (.12, -.27, 1.05), (.10, -.27, .92)], [.04, .03, .04], .02)
    f.ell((0, 0, 1.38), (.185, .145, .22), .04); f.ell((0, .02, 1.66), (.265, .17, .22), .05)
    for s in (-1, 1):
        f.ell((s * .115, -.085, 1.70), (.135, .080, .090), .03); f.ell((s * .30, .0, 1.80), (.105, .10, .10), .03); f.ell((s * .13, .02, 1.86), (.13, .07, .07), .04)
        for j in range(3): f.ell((s * .052, -.135, 1.31 + .075 * j), (.05, .03, .034), .010)
        for j in range(3): f.ell((s * .165, -.070, 1.43 + .055 * j), (.05, .05, .020), .030, (0, 0, s * 25))
    f.cap((0, .0, 1.85), (.0, -.03, 1.99), .085, .075, .04)
    sh = (-m * .33, 0, 1.80); el = (-m * .47, -.03, 1.46); wr = (-m * .40, -.26, 1.18); f.cap(sh, el, .088, .066, .03); f.ell((np.array(sh) + el) / 2 + [-m * .02, -.03, .02], (.08, .08, .12), .03); f.cap(el, wr, .07, .045, .03); hand(f, wr, np.array(wr) - el + [0, 0, -.02], (0, -1, .3) if m > 0 else (0, -.5, 1), 1.35, m > 0); f.path([np.array(wr) + [-.055, 0, 0.02], np.array(wr) + [.055, 0, 0.02]], .035, .01)
    if m > 0: p = np.array(wr) + (np.array(wr) - el) / np.linalg.norm(np.array(wr) - el) * .09; f.cap(p + [-.30, .02, .04], p + [.24, 0, -.04], .021, None, .004); [f.ell(p + [-.30 + a, .02 + b, .04 + c], (.04, .04, .04), .01) for a, b, c in ((-.03, 0, .03), (-.03, 0, -.03), (0, .03, 0), (-.05, 0, 0))]; f.ell(p + [.25, 0, -.04], (.03, .03, .03), .01)
    sh = (m * .33, .02, 1.82); el = (m * .54, .02, 2.02); wr = (m * .43, -.06, 2.36); f.cap(sh, el, .088, .066, .03); f.ell((np.array(sh) + el) / 2 + [0, -.02, -.03], (.10, .08, .09), .03); f.cap(el, wr, .068, .045, .03); hand(f, wr, (0, -.05, 1), (0, -1, 0), 1.35, m < 0); f.path([np.array(wr) + [-.055, 0, -.02], np.array(wr) + [.055, 0, -.02]], .035, .01)
    c = (m * -.02, -.06, 2.13); f.ell(c, (.145, .150, .165), .02); face(f, c, .165, .008, True); f.ell((c[0], c[1] + .02, c[2] + .13), (.105, .105, .06), .02); f.path([(c[0], 0, 2.28), (c[0], .0, 2.38), (c[0], .02, 2.45)], [.03, .055, .02], .02); [f.path([(c[0] + .05 * np.cos(a), .0 + .05 * np.sin(a), 2.27), (c[0] + .11 * np.cos(a), .05 * np.sin(a), 2.30)], [.02, .008], .02) for a in np.linspace(0, 2 * np.pi, 8)[:-1]]
    return f.mesh()
def raijin(m=1, h=.014):
    """crouching storm god on a cloud, one arm up; m mirrors it"""
    f = F((-.85, -.55, 0), (.85, .55, 2.35), h); g = np.random.default_rng(5)
    f.ell((0, 0, .42), (.55, .36, .40), 0)
    for _ in range(26): a = g.uniform(0, 6.28); z = g.uniform(.05, .74); r = .50 * np.sqrt(max(.1, 1 - ((z - .4) / .55) ** 2)); f.ell((r * np.cos(a), .62 * r * np.sin(a), z), (g.uniform(.09, .17),) * 3, .02)
    f.path([(m * .45, 0, .55), (m * .60, -.05, .80), (m * .56, -.05, .98), (m * .68, -.05, 1.16), (m * .72, -.05, 1.30)], [.13, .10, .08, .055, .01], .03); f.path([(-m * .45, .05, .5), (-m * .66, .05, .72), (-m * .62, .05, .9)], [.12, .08, .02], .03)
    f.cap((-m * .10, 0, 1.08), (-m * .30, -.12, 1.02), .10, .08, .03); f.cap((-m * .30, -.12, 1.02), (-m * .26, -.05, .74), .068, .045, .03); f.cap((m * .10, 0, 1.08), (m * .26, -.14, .92), .10, .08, .03); f.cap((m * .26, -.14, .92), (m * .36, .06, .74), .068, .045, .03)
    f.loft([.96, 1.05, 1.20, 1.28], [.27, .24, .20, .17], [.22, .20, .16, .13], folds=lambda t, z: .012 * np.sin(12 * t + 6 * z), k=.02); f.path([(-.18, -.08, 1.24), (0, -.15, 1.22), (.18, -.08, 1.24), (.18, .08, 1.24), (0, .13, 1.24), (-.18, .08, 1.24), (-.18, -.08, 1.24)], .028, .02); f.ell((0, 0, 1.36), (.155, .125, .17), .04); f.ell((0, .01, 1.56), (.215, .145, .17), .05)
    for s in (-1, 1): f.ell((s * .095, -.09, 1.58), (.10, .06, .075), .02); f.ell((s * .25, 0, 1.66), (.085, .085, .085), .03); [f.ell((s * .042, -.112, 1.31 + .06 * j), (.04, .025, .027), .01) for j in range(3)]
    f.cap((-m * .26, 0, 1.68), (-m * .46, .0, 1.80), .072, .055, .03); f.cap((-m * .46, 0, 1.80), (-m * .40, -.03, 2.06), .056, .038, .03); hand(f, (-m * .40, -.03, 2.06), (0, 0, 1), (0, -1, 0), 1.1, True); f.cap((-m * .40, -.06, 2.18), (-m * .24, -.09, 1.35), .010, None, .004)
    f.cap((m * .26, 0, 1.66), (m * .48, .0, 1.60), .072, .055, .03); f.cap((m * .48, 0, 1.60), (m * .58, -.08, 1.80), .056, .038, .03); hand(f, (m * .58, -.08, 1.80), (0, -.2, 1), (0, -1, 0), 1.1, True); f.ell((m * .60, -.12, 1.98), (.085, .05, .085), .005)
    c = (0, -.04, 1.90); f.cap((0, 0, 1.70), (0, -.03, 1.80), .07, .06, .04); f.ell(c, (.115, .12, .135), .02); face(f, c, .135, .008, True); [f.path([(.07 * np.cos(a), .06 * np.sin(a), 2.0), (.13 * np.cos(a), .04 + .10 * np.sin(a), 2.12)], [.035, .008], .02) for a in np.linspace(0, 6.28, 10)[:-1]]
    q = np.linspace(-.3, np.pi + .3, 14); f.path([(.55 * np.cos(a), .18, 1.62 + .58 * np.sin(a)) for a in q], .028, .01); return f.mesh()
def robe(zs, k1=12, amp=.012, slant=4.0): return lambda t, z: amp * (np.sin(k1 * t + slant * z) * .6 + .4 * np.sin(2.3 * k1 * t - 1.5 * slant * z)) * np.clip((zs - z) / .3, .15, 1)
def jizo(h=.010):
    """standing monk with a staff, 1.80 m: calm oval face, mantle open at the chest, wide sleeves falling to the knee, U-shaped folds"""
    f = F((-.42, -.38, 0), (.42, .34, 1.88), h); f.loft([.0, .20, .30, .34], [.150, .155, .150, .1], [.125, .13, .12, .08], folds=lambda t, z: .006 * np.sin(14 * t), k=0)
    U = lambda t, z: .011 * np.sin(2 * np.pi * (z * 7.5 + .95 * np.sin(t) ** 2 * 1.6)) * np.exp(-(t / 1.15) ** 2) * np.clip((1.18 - z) / .2, 0, 1) * np.clip((z - .26) / .15, 0, 1) + .006 * np.sin(5 * t + 9 * z) * np.clip(np.abs(t) - 1.0, 0, 1)
    f.loft([.24, .30, .55, .85, 1.10, 1.28, 1.40, 1.47], [.160, .188, .200, .212, .222, .222, .185, .09], [.135, .155, .160, .160, .158, .145, .115, .07], folds=U, k=.02)
    for s in (-1, 1): f.path([(s * .02, -.168, 1.02), (s * .055, -.160, 1.18), (s * .085, -.128, 1.34), (s * .078, -.05, 1.46), (0, .06, 1.50)], [.016, .018, .020, .020, .018], .012)
    f.path([(-.10, -.165, 1.02), (0, -.185, .985), (.10, -.165, 1.02)], .014, .012)
    for s in (-1, 1):
        sh = (s * .185, .01, 1.36); el = (s * .265, -.01, 1.09); wr = (s * .205, -.235, 1.10 if s < 0 else 1.13); f.cap(sh, el, .085, .078, .05); f.cap(el, wr, .072, .052, .04)
        for j in range(6): y = -.225 + .040 * j; zb = .60 + .020 * j - .02 * (j % 2); f.path([(s * (.232 + .010 * (j % 2)), y, 1.08), (s * (.250 + .014 * (j % 2)), y + .008, .86), (s * (.246 + .012 * (j % 2)), y + .015, zb)], [.034, .030, .024], .022)
    hand(f, (-.205, -.245, 1.10), (.25, -1, .1), (0, 0, 1), .80, True); hand(f, (.205, -.245, 1.13), (-.3, -1, .1), (0, 0, 1), .80); f.ell((.185, -.325, 1.185), (.040, .040, .046), .006)
    f.cap((0, .0, 1.42), (0, -.01, 1.53), .066, .058, .03); c = (0, -.015, 1.665); f.ell(c, (.108, .122, .150), .02); face(f, c, .145, .007); f.ell((0, -.137, 1.725), (.012, .008, .012), .003); return f.mesh()
FIG = dict(nio_w=lambda: nio(1), nio_e=lambda: nio(-1), rai_w=lambda: raijin(-1), rai_e=lambda: raijin(1), jizo=jizo)
if __name__ == "__main__":
    import time
    os.makedirs(os.path.join(H, "work", "figs"), exist_ok=True)
    for n in sys.argv[1:] or list(FIG): t = time.time(); V, T = FIG[n](); np.savez_compressed(os.path.join(H, "work", "figs", n + ".npz"), V=V.astype(np.float32), F=T.astype(np.int32)); print(n, len(V), len(T), V.min(0).round(2), V.max(0).round(2), "%.1fs" % (time.time() - t), flush=True)
