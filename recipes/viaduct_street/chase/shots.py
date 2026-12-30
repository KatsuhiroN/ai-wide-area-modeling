"""Shot list.  Every shot: length in frames (24 fps, 12 frames = one beat of the 120 bpm music), world time at the start, speed of time, camera function.
cam(t, q, k) -> eye, target, horizontal angle of view, roll; t = world time, q = 0..1 through the shot, k = frame.  Heights are above the ground at that place"""
import numpy as np, sys, os; sys.path[:0] = ["tools"]; import route as R
D = np.load(__import__("os").environ.get("ANIM", "chase/anim.npz")); T = D["T"]; NAMES = [str(n) for n in D["names"]]; t1, tj, tb3, tc, ts, dur = D["marks"]; TH = D["th"]; th = lambda s: float(np.interp(s, TH[:, 0], TH[:, 1])); G = np.load("chase/ground.npz")
_z = G["z"].copy(); _z[~np.isfinite(_z)] = np.nan
def gz(x, y):
    i, j = int(np.clip((x - G["gx"][0]) * 2, 0, _z.shape[0] - 2)), int(np.clip((y - G["gy"][0]) * 2, 0, _z.shape[1] - 2)); q = _z[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]; return float(np.nanmedian(q)) if np.isfinite(q).any() else 1.2
def val(n, k, t): a = D[n + "__" + k]; return np.array([np.interp(t, T, a[:, i]) for i in range(a.shape[1])]) if a.ndim == 2 else float(np.interp(t, T, a))
_c = {}
def tab(n, k):
    if (n, k) not in _c: _c[n, k] = D[n + "__" + k]
    return _c[n, k]
def at(n, k, t):
    a = tab(n, k); u = np.clip((t - T[0]) * 120, 0, len(T) - 1.001); i = int(u); return a[i] + (a[i + 1] - a[i]) * (u - i)
def car(n, t, f=0.0, l=0.0, z=0.0, slip=True):
    """point in the frame of a car: f metres ahead, l to its left, z above the ground"""
    h = np.radians(at(n, "h" if slip else "trav", t)); F = np.array([np.sin(h), np.cos(h)]); L = np.array([-F[1], F[0]]); p = at(n, "p", t); q = p[:2] + F * f + L * l; return np.array([*q, p[2] + z])
def smooth(n, t, w=.35, **k): return np.mean([car(n, u, **k) for u in np.linspace(t - w, t + w, 7)], 0)
def P(s, l, z): q = R.P(np.array([float(s)]), np.array([float(l)]))[0]; return np.array([*q, gz(*q) + z])
def W(x, y, z): return np.array([x, y, gz(x, y) + z])
def lerp(a, b, q): return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * q
def ez(q): q = np.clip(q, 0, 1); return q * q * (3 - 2 * q)
S = []
P2S = lambda t: smooth("pc2", t, .10, f=.4, z=.80)
def shot(name, n, t0, cam, speed=1.0, shake=.0, focus=None, fstop=5.6, **k): S.append(dict(name=name, n=n, t0=t0, cam=cam, speed=speed, shake=shake, focus=focus, fstop=fstop, **k))
# ---------------------------------------------------------------- 1 quiet evening, crane over the crossing
shot("city", 96, -8.0, lambda t, q, k: (lerp([102.8, -160.0, gz(103, -160) + 7.8], [106.2, -174.5, gz(106, -174) + 2.4], ez(q)), lerp(P(250, 0, 3.0), P(262, -3, 3.4), ez(q)), 62, 0), speed=.95, shake=.15, fstop=11)
shot("idle", 48, -5.2, lambda t, q, k: (car("hero", t, 5.6 - 1.5 * q, -1.9 + .35 * q, .46), car("hero", t, 1.4, -.05, .62), 40, 0), speed=1, shake=.12, focus=("hero", 1.8, 0, .6), fstop=2.8, ignite=20)
shot("beacon", 24, -3.4, lambda t, q, k: (car("pc1", t, 3.6 - .3 * q, -1.25, 1.34), car("pc1", t, -.2, .05, 1.14), 38, 0), speed=1, shake=.12, focus=("pc1", 0, 0, 1.4), fstop=2.8, siren=6)
shot("wheel", 24, -1.40, lambda t, q, k: (car("hero", t, -3.55 - .25 * q, 2.05, .34), car("hero", t, -1.25, .70, .42), 38, 2), speed=.75, shake=.55, focus=("hero", -1.33, .9, .4), fstop=3.2, ev=.15)
shot("launch", 48, -.12, lambda t, q, k: (P(207.3, -21.2, .34), lerp(car("hero", t, 1.2, 0, .60), smooth("hero", t, f=1.2, z=.62), 1), 40 + 14 * ez(q), -2), speed=.93, shake=.35, focus=("hero", 1.9, 0, .6), fstop=5.6)
# ---------------------------------------------------------------- 2 the drift onto the main road
shot("drift1", 72, 1.95, lambda t, q, k: (P(224.6 + .8 * q, -9.4 + .3 * q, .72), smooth("hero", t, .10, z=.55), 46 - 8 * ez(q * 1.4), 1.5), speed=.80, shake=.45, focus=("hero", 1.0, 0, .6), fstop=4.0)
shot("cross", 48, 3.35, lambda t, q, k: (P(199 + 5 * q, 5.6 - 3.0 * q, 7.6 - .4 * q), lerp(P(213, -6.5, 0), P(230, -4.0, 0), ez(q)), 66, -3 * q), speed=1.0, shake=.25, fstop=11)
shot("follow", 60, th(238), lambda t, q, k: (smooth("hero", t, .30, f=-8.2 + 1.2 * q, l=.35, z=1.28, slip=False), smooth("hero", t, .22, f=11, l=-.2, z=.9, slip=False), 58 - 4 * q, 0), speed=1.0, shake=1.0, focus=("hero", -1, 0, .7), fstop=8)
shot("posts", 36, th(294.5), lambda t, q, k: (P(315.5, -2.55, .42), lerp(P(300, -3.7, .55), smooth("hero", t, .05, z=.55), .55 + .35 * ez(q)), 47, -3), speed=.36, shake=.35, focus=("hero", 1.5, 0, .5), fstop=4.0)
# ---------------------------------------------------------------- 3 side by side with the piers in between
shot("parallel", 72, th(322), lambda t, q, k: (lambda s: (P(s + 7.6 - 2.6 * q, 8.4, 1.55), P(s - .6 - 1.4 * q, 1.9 - .8 * q, 1.0), 64, 0))(float(R.inv(at("pc2", "p", t)[None, :2])[0][0])), speed=.92, shake=.8, focus=("pc2", 1, 0, .8), fstop=8, hide=("e_box",))
shot("fender", 24, th(400), lambda t, q, k: (car("hero", t, .10, 1.36, .52), car("hero", t, 5.0, .75, .46), 72, 3), speed=.9, shake=1.2, focus=("hero", 1.5, .95, .5), fstop=5.6, rigid=1)
shot("tele", 48, th(396), lambda t, q, k: (P(552, -2.0, 3.6), lerp(smooth("hero", t, .25, z=.9), P(450, -5.2, 1.0), .22), 6.4 + .8 * q, 0), speed=1.0, shake=.12, focus=("hero", 1.5, 0, .6), fstop=5.6)
shot("squeeze", 60, th(439.5), lambda t, q, k: (P(460.5 + 1.2 * q, -1.45, 1.02), lerp(smooth("hero", t, .06, f=.5, z=.75), P(452, -7.0, 1.3), .30 * (1 - q)), 60, 2.5), speed=.36, shake=.25, focus=("hero", 1.2, 0, .6), fstop=4.0, sparks=("hero", th(451.5)), off=("wj_dry", "jmW"))
# ---------------------------------------------------------------- 4 patrol car 1 is out
shot("spin", 108, tc - .45, lambda t, q, k: (P(527.3, -9.95 + .15 * q, .62), smooth("pc1", t, .10, z=.70), 50 - 14 * ez(q * 1.25), 1.5), speed=(1.0, .55, .95), shake=.55, focus=("pc1", 0, 0, .7), fstop=4.5)
shot("front", 48, th(556), lambda t, q, k: (smooth("hero", t, .25, f=7.6 - 1.4 * q, l=-1.7 + .8 * q, z=.62, slip=False), smooth("hero", t, .18, f=0, l=.25, z=.72, slip=False), 46, -1.5), speed=.95, shake=.85, focus=("hero", 1.8, 0, .6), fstop=4.0)
shot("chaseair", 60, th(596), lambda t, q, k: (lambda s: (P(s - 10.5 + 2.5 * q, float(np.interp(s - 10, [560, 600, 625, 640, 665, 690], [0, 0, -1.7, -5, -11.3, -21.8])) + 1.7, 5.0 - 1.4 * q), lerp(smooth("hero", t, .3, f=2, z=.8, slip=False), smooth("pc2", t, .3, f=5, z=.8, slip=False), .50), 54, 2 * q))(float(R.inv(np.mean([at("pc2", "p", t + d)[:2] for d in (-.3, -.15, 0, .15, .3)], 0)[None])[0][0])), speed=1.0, shake=.6, fstop=11, ev=.60, air=False)
# ---------------------------------------------------------------- 5 the crossing
shot("truck", 24, tb3 - 1.25, lambda t, q, k: (W(66.6, -702.6, .85), smooth("lorry", t, .2, f=5.4, z=1.7), 24 + 4 * q, 1), speed=.9, shake=.3, focus=("lorry", 5.5, 0, 1.6), fstop=4.0)
shot("drift2", 108, tj - 1.42, lambda t, q, k: (W(51.4 - 1.5 * q, -690.4 - .4 * q, .55), smooth("hero", t, .12, f=.3, z=.62), 42 - 9 * ez(q / .35) + 24 * ez((q - .74) / .20), -1.5), speed=(.95, .42, .75), shake=.5, focus=("hero", 1.0, 0, .6), fstop=4.0, hide=("q_mini",))
shot("stop", 60, ts - 1.80, lambda t, q, k: (W(60.6 + .8 * q, -704.4 + .3 * q, .62), lerp(P2S(t), W(70.6, -704.6, 1.05), ez(q * 1.3)), 54 - 5 * q, 1.5), speed=(1.0, .75, .9), shake=.45, focus=("pc2", 1.0, 0, .7), fstop=4.0)
shot("escape", 72, tj + 1.30, lambda t, q, k: (smooth("hero", t, .35, f=-7.0 - 4.5 * q, l=-.9, z=.60, slip=False), smooth("hero", t, .25, f=12, l=1.6, z=1.9 + .4 * q, slip=False), 46, 0), speed=1.0, shake=.75, focus=("hero", -1.5, 0, .7), fstop=5.6, sun=(300.0, 7.5), haze=.0026, ev=-.40)
shot("end", 120, ts + 1.2, lambda t, q, k: (lerp(W(65.0, -699.6, .95), W(59.0, -693.5, 6.4), ez(q)), lerp(W(72.2, -702.8, 1.05), W(71.4, -705.2, .6), ez(q)), 50 - 2 * q, 0), speed=1.0, shake=.10, focus=("pc2", 1.0, 0, 1.0), fstop=5.6)
def ramp(sp, q):
    """speed of time: number or (start, middle, end)"""
    return sp if not isinstance(sp, tuple) else np.interp(q, [0, .22, .40, .62, .82, 1], [sp[0], sp[0], sp[1], sp[1], sp[2], sp[2]])
def times(sh, sub=1, pad=1):
    """world time at the frames -pad .. n - 1 + pad"""
    n = sh["n"]; k = np.arange(-pad, n + pad); dt = np.array([ramp(sh["speed"], np.clip((i + .5) / n, 0, 1)) for i in k]) / 24; return k, sh["t0"] + np.r_[0, np.cumsum(dt)[:-1]] - dt[:pad].sum()
if __name__ == "__main__":
    f = 0
    for i, sh in enumerate(S): k, t = times(sh); print("%2d %-9s film %5.2f-%5.2f s  world %6.2f-%6.2f" % (i + 1, sh["name"], f / 24, (f + sh["n"]) / 24, t[1], t[-2])); f += sh["n"]
    print("frames", f, "= %.1f s" % (f / 24))
