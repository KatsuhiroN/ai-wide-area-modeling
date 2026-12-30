"""Standing Kannon, real size (2.69 m), measured from close-ups: right arm hanging with the open palm, left hand holding a lotus stem, layered drapery, scarves down both sides"""
import numpy as np
from figures import F, rotm, hand
class G(F):
    """same as F, but every small primitive only touches its own box of the grid (fast)"""
    def _sl(s, lo, hi, m): a = np.clip(np.floor((np.array(lo) - m - s.lo) / s.h).astype(int), 0, None); b = np.clip(np.ceil((np.array(hi) + m - s.lo) / s.h).astype(int) + 1, 0, s.D.shape); return tuple(slice(i, max(i + 1, j)) for i, j in zip(a, b))
    def _in(s, sl, fn): P, D = s.P, s.D; s.P, s.D = P[sl], D[sl]; fn(); D[sl] = s.D; s.P, s.D = P, D
    def ell(s, c, r, k=.03, rot=None, cut=False): c = np.array(c, float); m = max(r) if rot else np.array(r, float); s._in(s._sl(c - m, c + m, 2 * k + .02), lambda: F.ell(s, c, r, k, rot, cut))
    def cap(s, a, b, r0, r1=None, k=.03, cut=False): a, b = np.array(a, float), np.array(b, float); m = max(r0, r1 or r0); s._in(s._sl(np.minimum(a, b) - m, np.maximum(a, b) + m, 2 * k + .02), lambda: F.cap(s, a, b, r0, r1, k, cut))
    def sheet(s, z, cx, cy, w, ang, t=.010, amp=.012, per=.055, k=.012, ph=0.0):
        """hanging pleated sheet: centre line (cx, cy) over the height, half width w, turned by ang"""
        Z = s.P[..., 2]; o = np.argsort(z); I = lambda v: np.interp(Z, np.array(z)[o], np.array(v)[o]); a = np.radians(ang); dx, dy = s.P[..., 0] - I(cx), s.P[..., 1] - I(cy); u = dx * np.cos(a) + dy * np.sin(a); n = -dx * np.sin(a) + dy * np.cos(a); W = I(w); e = u / W; n = n - amp * np.sin(2 * np.pi * u / per + ph + .7 * Z) - .02 * e * e; d = np.maximum(np.abs(n) - t, np.abs(u) - W) * .75; d = np.maximum(d, np.maximum(min(z) - Z + .05 * np.abs(np.sin(u / per * np.pi)), Z - max(z))); s.u(d.astype(np.float32), k)
ridge = lambda q, w=.17: np.exp(-(((q % 1.0) - .5) / w) ** 2)
def kannon(h=.0085):
    f = G((-.66, -.46, -.12), (.66, .42, 2.80), h); x, y, z = f.P[..., 0], f.P[..., 1], f.P[..., 2]; bump = lambda t: np.maximum(0, np.sin(t)) ** .7
    # robe: pleats hang in U-shaped folds from both hips, upright pleats at the sides, two legs marked
    def folds(t, Z):
        X = .30 * np.sin(t); fr = np.clip(np.cos(t) * 1.6 + .2, 0, 1); out = np.zeros_like(Z)
        for s in (-1, 1): c = s * .120; ph = (Z + 1.5 * (X - c) ** 2 / .20 - .05 * s) / .125; g = np.clip(1.15 - np.abs(X - c) / .15, 0, 1); out += .026 * ridge(ph, .20) * g * np.clip((.80 - Z) / .15, 0, 1) * np.clip((Z - .10) / .12, 0, 1)
        out = out * fr; out += .010 * np.sin(17 * t + 2 * Z) * (1 - fr) + .012 * np.sin(20 * X * 2 + 1) * np.clip((.22 - Z) / .15, 0, 1); out -= .022 * np.exp(-(X / .030) ** 2) * fr * np.clip((1.0 - Z) / .2, 0, 1); return out
    f.loft([.02, .10, .35, .70, 1.05, 1.30, 1.52], [.325, .315, .275, .285, .315, .315, .265], [.235, .225, .205, .205, .215, .205, .175], folds=folds, k=.02)
    for s in (-1, 1): f.ell((s * .125, -.09, .48), (.115, .125, .30), .06); f.ell((s * .115, -.24, .025), (.068, .13, .045), .015); [f.ell((s * .115 + (i - 2) * .026, -.35 + .012 * abs(i - 1.5), .012), (.015, .026, .017), .006) for i in range(5)]
    # overskirt: three swags that hang from the hips, one longer sash between the hands
    def shell(z0, dip, off, wid=.33, amp=.012, per=.055, top=1.50):
        Z = z; rx = np.interp(Z, [.35, .70, 1.05, 1.30, 1.52], [.29, .295, .325, .325, .270]) + off; ry = np.interp(Z, [.35, .70, 1.05, 1.30, 1.52], [.215, .215, .225, .215, .180]) + off; th = np.arctan2(x / rx, -y / ry); a = np.sqrt((x / rx) ** 2 + (y / ry) ** 2); R = np.sqrt(x * x + y * y) / np.maximum(a, 1e-3); X = rx * np.sin(th); low = z0 + dip * (X / wid) ** 2; q = (Z - low); d = (a - 1) * R - (amp * ridge(q / per * .9 + .05, .22) + .010 * np.exp(-(q / .018) ** 2)) * np.clip(np.cos(th) + .5, 0, 1); f.u(np.maximum(np.maximum(d * .8, (low - Z) * .7), Z - top).astype(np.float32), .008)
    shell(.72, .36, .012, per=.095, amp=.016); shell(1.13, .20, .032, per=.080, amp=.014); f.path([(-.30, -.09, 1.42), (-.25, -.17, 1.27), (-.12, -.240, 1.14), (.03, -.262, 1.075), (.17, -.235, 1.13), (.28, -.15, 1.25), (.32, -.05, 1.36)], .020, .012)
    f.path([(.03, -.245, 1.36), (.10, -.262, 1.30), (.02, -.270, 1.25), (.11, -.268, 1.20), (.05, -.262, 1.16)], .017, .008); f.path([(-.10, -.235, 1.36), (.0, -.255, 1.33), (.10, -.245, 1.36), (.18, -.215, 1.40)], .016, .008); f.path([(.03, -.245, .80), (.0, -.262, .68), (.05, -.255, .58), (.02, -.24, .45)], [.018, .022, .018, .010], .010)
    # waist sash, belly, chest, shoulders
    def sash(t, Z): return .012 * bump((Z - 1.46 + .03 * np.sin(t)) / .055 * 2 * np.pi)
    f.loft([1.42, 1.47, 1.60, 1.64], [.262, .275, .262, .250], [.180, .190, .180, .165], folds=sash, k=.008); f.ell((0, -.01, 1.70), (.245, .170, .20), .03); f.ell((0, .01, 1.90), (.285, .180, .185), .05); f.cap((-.27, .02, 1.965), (.27, .02, 1.965), .098, None, .05)
    for s in (-1, 1): f.ell((s * .115, -.105, 1.880), (.140, .078, .085), .05)
    f.path([(-.24, -.14, 1.79), (-.12, -.172, 1.755), (0, -.178, 1.745), (.12, -.172, 1.755), (.24, -.14, 1.79)], .007, .012)
    for j, (r, zz) in enumerate(((.115, 2.02), (.150, 1.975), (.19, 1.93))): f.path([(r * np.sin(a), -.085 - r * .62 * np.cos(a) + .02 * j, zz + .06 * (1 - np.cos(a))) for a in np.linspace(-1.25, 1.25, 11)], .010, .006)
    for a in np.linspace(-1.05, 1.05, 15): f.path([(.17 * np.sin(a), -.075 - .125 * np.cos(a), 1.95), (.185 * np.sin(a), -.085 - .125 * np.cos(a), 1.90 - .035 * np.cos(a))], [.006, .008], .005); f.ell((.187 * np.sin(a), -.085 - .125 * np.cos(a), 1.885 - .04 * np.cos(a)), (.010, .010, .014), .004)
    # scarf over the shoulders with narrow pleats
    for s in (-1, 1):
        for i in range(4): o = (i - 1.5) * .032; f.path([(s * (.15 + o * .8), .10, 2.03), (s * (.215 + o), -.03, 2.045 - abs(o) * .3), (s * (.255 + o), -.115, 1.95), (s * (.285 + o * .8), -.105, 1.78), (s * (.300 + o * .6), -.06, 1.60), (s * (.315 + o * .5), -.02, 1.42)], [.016, .017, .018, .018, .017, .015], .010)
    # neck with folds, head, hair, crown
    f.cap((0, .01, 2.0), (0, -.005, 2.17), .082, .074, .03); [f.path([(.080 * np.sin(a), -.002 - .080 * np.cos(a), zz) for a in np.linspace(-1.6, 1.6, 9)], .0055, .006) for zz in (2.075, 2.10)]; c = np.array([0, -.03, 2.275]); f.ell(c, (.124, .140, .172), .02); f.ell(c + [0, .055, .055], (.138, .135, .150), .02); f.ell(c + [0, -.052, -.105], (.082, .080, .070), .03)
    r = .172; f.path([c + [0, -.128, .025], c + [0, -.146, -.018], c + [0, -.158, -.046]], [.010, .014, .021], .008); [f.ell(c + [s * .021, -.140, -.050], (.013, .015, .011), .006) for s in (-1, 1)]
    for s in (-1, 1): f.path([c + [s * .012, -.132, .035], c + [s * .045, -.128, .052], c + [s * .088, -.100, .038]], [.006, .006, .004], .010); f.ell(c + [s * .052, -.118, .008], (.034, .022, .018), .010); f.path([c + [s * .022, -.137, .000], c + [s * .052, -.139, -.006], c + [s * .088, -.112, .002]], .0042, .003); f.ell(c + [s * .066, -.090, -.052], (.046, .044, .050), .03); f.ell(c + [s * .128, .012, -.020], (.014, .034, .062), .008); f.ell(c + [s * .128, .000, -.105], (.012, .020, .038), .010)
    f.ell(c + [0, -.138, -.079], (.033, .016, .0085), .005); f.ell(c + [0, -.134, -.096], (.028, .017, .0105), .005); f.path([c + [-.036, -.128, -.086], c + [0, -.146, -.0875], c + [.036, -.128, -.086]], .0025, .001) if False else None; f.ell(c + [0, -.115, -.135], (.034, .026, .022), .012)
    a = np.linspace(-np.pi, np.pi, 29); f.path([c + [.140 * np.sin(t), .025 - .150 * np.cos(t), .085 + .012 * np.cos(t)] for t in a], .020, .006); f.path([c + [.134 * np.sin(t), .025 - .144 * np.cos(t), .118 + .012 * np.cos(t)] for t in a], .015, .006); [f.ell(c + [.146 * np.sin(t), .025 - .156 * np.cos(t), .102], (.013, .013, .013), .003) for t in np.linspace(-1.5, 1.5, 15)]
    for i, t in enumerate(np.linspace(-1.05, 1.05, 5)): q = c + [.130 * np.sin(t), .02 - .136 * np.cos(t), .125]; hh = .055 if i == 2 else .025; f.path([q, q + [.03 * np.sin(t), -.015, hh * .5], q + [.012 * np.sin(t), .006, hh]], [.022, .020, .012], .015)
    f.ell(c + [0, .045, .165], (.105, .100, .07), .02); f.path([c + [0, .05, .20], c + [0, .05, .25]], [.062, .050], .015); f.ell(c + [0, .045, .268], (.062, .058, .058), .010); [f.path([c + [.058 * np.cos(t), .045 + .054 * np.sin(t), .245], c + [.030 * np.cos(t), .045 + .028 * np.sin(t), .318]], .0085, .005) for t in np.linspace(0, 2 * np.pi, 12)[:-1]]
    # right arm (viewer's left): hangs, open palm to the front
    A = [(-.300, .02, 1.945), (-.350, .015, 1.75), (-.372, .0, 1.55), (-.352, -.065, 1.38), (-.330, -.125, 1.235)]; f.path(A, [.086, .080, .066, .060, .042], .02); f.path([np.array(A[0]) + [-.02, 0, -.06] + [.088 * np.cos(t), .088 * np.sin(t), .02 * np.cos(t)] for t in np.linspace(0, 2 * np.pi, 17)], .018, .006); [f.path([np.array(A[4]) + [.052 * np.cos(t), .050 * np.sin(t), .02 + q] for t in np.linspace(0, 2 * np.pi, 15)], .012, .005) for q in (.0, .026)]
    w = np.array(A[4]); d = np.array([.10, -.16, -.98]); d /= np.linalg.norm(d); u = np.array([1.0, 0, .1]); f.ell(w + d * .075, (.052, .024, .068), .02); [f.path([w + d * .12 + u * (i - 1.5) * .026, w + d * (.185 - .008 * abs(i - 1.2)) + u * (i - 1.5) * .027, w + d * (.235 - .014 * abs(i - 1.2)) + u * (i - 1.5) * .027 + [0, -.008, 0]], [.0145, .0135, .010], .006) for i in range(4)]; f.path([w + d * .05 + u * .045, w + d * .10 + u * .072 + [0, -.02, 0], w + d * .145 + u * .070 + [0, -.03, 0]], [.018, .015, .010], .008)
    f.sheet([1.30, 1.45, 1.70, 1.86], [-.345, -.350, -.325, -.295], [-.080, -.085, -.080, -.085], [.045, .06, .065, .05], -12, .008, .010, .034)
    # left arm: bent, hand before the chest with the lotus stem
    B = [(.300, .02, 1.945), (.352, .0, 1.72), (.365, -.03, 1.53), (.335, -.165, 1.60), (.290, -.250, 1.70)]; f.path(B, [.086, .080, .070, .054, .040], .02); f.path([np.array(B[0]) + [.02, 0, -.06] + [.088 * np.cos(t), .088 * np.sin(t), -.02 * np.cos(t)] for t in np.linspace(0, 2 * np.pi, 17)], .018, .006); w = np.array(B[4]); f.ell(w + [-.01, -.02, .05], (.040, .030, .052), .015); [f.path([w + [-.005, -.03, .035 + .024 * i], w + [-.045, -.055, .042 + .024 * i], w + [-.035, -.030, .048 + .024 * i]], .0125, .005) for i in range(4)]; f.path([w + [-.01, -.04, .12], w + [-.06, -.055, .155], w + [-.11, -.06, .158]], [.013, .012, .008], .006)
    f.path([w + [-.02, -.045, -.10], w + [-.022, -.045, .10], w + [-.02, -.03, .26], w + [.01, -.02, .42]], .0095, .004); q = w + [.018, -.02, .46]; [f.path([q + [0, 0, -.045], q + [.030 * np.cos(t), .030 * np.sin(t), .0], q + [.006 * np.cos(t), .006 * np.sin(t), .065]], [.010, .018, .004], .010) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]
    # scarves: broad pleated sheets that fall outside the arms to below the feet
    for s in (-1, 1): f.sheet([-.10, .15, .60, 1.05, 1.40, 1.72], [s * .455, s * .425, s * .395, s * .375, s * .365, s * .335], [.03, .05, .06, .07, .08, .085], [.055, .085, .085, .080, .078, .07], s * 38, .010, .013, .052, ph=s)
    return f.mesh()
def fit(V):
    """heights and depths measured on the cloud: longer body, lower half leaning back a little"""
    V = V.copy(); V[:, 2] = np.interp(V[:, 2], [-.2, 0, 2.0, 2.1, 2.7], [-.21, 0, 2.13, 2.235, 2.79]); V[:, 1] -= np.interp(V[:, 2], [0, 1.0, 2.0, 2.8], [0, .02, .055, .07]); return V
if __name__ == "__main__":
    import sys, os, time; from figures import H; t = time.time(); V, T = kannon(float(sys.argv[1]) if len(sys.argv) > 1 else .0085); V = fit(V); os.makedirs(os.path.join(H, "work", "figs"), exist_ok=True); np.savez_compressed(os.path.join(H, "work", "figs", "kannon2.npz"), V=V.astype(np.float32), F=T.astype(np.int32)); print("kannon2", len(V), len(T), V.min(0).round(2), V.max(0).round(2), "%.0f s" % (time.time() - t))
