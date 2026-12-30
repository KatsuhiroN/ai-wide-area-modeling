"""World motion of the chase, one continuous time line (seconds, 0 = the hero car starts).  Output chase/anim.npz: for every car, 120 samples per second of
root x, y, z, heading of the body, pitch, roll of the ground, body pitch / roll / heave, steering, wheel turn (4), brake light, slip (smoke) of the four wheels.
Route coordinates (s southwards, l east); the film runs down the WEST carriageway against the traffic, one patrol car keeps level on the east one"""
import numpy as np, sys, json, os, zlib; sys.path[:0] = ["tools", "chase"]; import route as R
from scipy.interpolate import PchipInterpolator as PCH, make_interp_spline, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d as gf, gaussian_filter
HZ = 120; T0, T1 = -8.0, 46.0; T = np.arange(T0, T1, 1 / HZ); G = np.load("chase/ground.npz"); Zg = G["z"].copy(); f = np.load("work/fields.npz"); C = np.load("work/gcls.npy"); S0, LW = float(f["S0"]), float(f["LW"])
bad = ~np.isfinite(Zg); w = gaussian_filter((~bad).astype(float), 3); z0 = gaussian_filter(np.where(bad, 0, Zg), 3) / np.maximum(w, 1e-6); Zg = np.where(bad, np.where(w > 1e-4, z0, 1.0), Zg); _h = RegularGridInterpolator((G["gx"], G["gy"]), Zg, bounds_error=False, fill_value=None)
def ground(p): return _h(np.asarray(p, float)[..., :2])
def edges():
    """west and east carriageway: kerb lines along s"""
    S, A = np.arange(228., 700, 1.), []
    for s in S:
        r = C[int((s - S0) * 10)] == 1; l = (np.arange(len(r)) + .5) / 10 - LW; c = float(np.interp(s, [600, 625, 640, 665, 690, 700], [0, -2.6, -5., -11.5, -21.8, -26.5])); k = int((c + LW) * 10); i = k
        while r[i] == 0 and k - i < 40: i -= 1
        j = i
        while r[j] and i - j < 95: j -= 1
        a = k
        while r[a] == 0 and a - k < 40: a += 1
        b = a
        while r[b] and b - a < 95: b += 1
        A.append((l[j], l[i], l[a], l[b]))
    A = np.array(A); from scipy.ndimage import median_filter; A[:, 0] = np.maximum(A[:, 0], A[:, 1] - 7.9); A[:, 3] = np.minimum(A[:, 3], A[:, 2] + 8.6); A = median_filter(A, (41, 1), mode="nearest"); return S, gf(A, 6, axis=0)
ES, EA = edges(); WC = lambda s: np.interp(s, ES, (EA[:, 0] + EA[:, 1]) / 2); EC = lambda s: np.interp(s, ES, (EA[:, 2] + EA[:, 3]) / 2)
xy = lambda s, l: R.P(np.asarray(s, float), np.asarray(l, float))
def unwrap(a): return np.unwrap(a)
def spring(x, wn, z):
    """second order follower (body on its springs): x -> smoothed with overshoot"""
    y = np.empty_like(x); v = 0.0; q = x[0]; dt = 1 / HZ
    for i, u in enumerate(x): a = wn * wn * (u - q) - 2 * z * wn * v; v += a * dt; q += v * dt; y[i] = q
    return y
def travel(bp, br, he, x, y, lim):
    """springs have stops: no corner of the body moves more than lim (m) against its wheel, soft limit"""
    q = x * np.abs(np.sin(np.radians(bp))) + y * np.abs(np.sin(np.radians(br))) + np.abs(he); k = lim * np.tanh(q / lim) / np.maximum(q, 1e-6); return bp * k, br * k, he * k
def pose(P, beta=None, wb=2.7, tr=.8, R_=.34, yaw=None, spin=None, roll=.30, pitch=.26, hop=None, name="", trav=.055):
    """P (n, 2) positions over T; beta = extra body yaw against the direction of travel (deg, + = nose to the right / clockwise)"""
    dt = 1 / HZ; V = np.gradient(gf(P, 4, axis=0), dt, axis=0); v = np.linalg.norm(V, axis=1); mv = v > .25; h = np.degrees(np.arctan2(V[:, 0], V[:, 1])); idx = np.arange(len(T)); h = np.degrees(np.unwrap(np.radians(np.interp(idx, idx[mv], np.degrees(np.unwrap(np.radians(h[mv]))))))) if mv.any() else 0 * v
    if yaw is not None: h = np.where(np.isfinite(yaw), yaw, h) if np.ndim(yaw) else np.full(len(T), float(yaw)) if not mv.any() else h
    h = gf(h, 5); b = np.zeros(len(T)) if beta is None else beta; H = h + b; al = gf(np.gradient(v, dt), 6); w = np.radians(np.gradient(h, dt)); an = gf(v * w, 5)          # an > 0: turning right
    a = np.radians(H); F = np.stack([np.sin(a), np.cos(a)], 1); L = np.stack([-F[:, 1], F[:, 0]], 1); q = [ground(P + F * sx * wb / 2 + L * sy * tr) for sx in (1, -1) for sy in (1, -1)]; zf, zr, zl, zr_ = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2; z = (zf + zr) / 2; gp = np.degrees(np.arctan2(zf - zr, wb)); gr = np.degrees(np.arctan2(zl - zr_, 2 * tr))      # gr > 0: left side higher
    z, gp, gr = gf(z, 5), gf(gp, 5), gf(gr, 5); rng = np.random.default_rng(zlib.crc32(name.encode()) if name else 1); rough = gf(rng.normal(0, 1, len(T)), 3) * np.sqrt(3) * .010 * np.clip(v / 25, 0, 1.3)
    bp = spring(np.clip(al, -11, 8) * pitch, 10.5, .32); br = spring(np.clip(an, -12, 12) * roll, 9.5, .34); he = spring(rough - .012 * np.clip(np.abs(al), 0, 10) / 10, 12.5, .28); bp, br, he = travel(bp, br, he, wb / 2, tr, trav); vf = v * np.cos(np.radians(b)); st = np.degrees(np.arctan2(wb * w, np.maximum(vf, 3.0))) - b * np.clip(v / 4, 0, 1); st = gf(np.clip(st, -28, 28), 6); ang = np.cumsum(vf) * dt / R_; sp_ = np.stack([ang] * 4, 1)
    if spin is not None: sp_ = sp_ + np.cumsum(spin, 0) * dt                       # extra wheel speed (rad/s) of FL FR RL RR
    out = dict(p=np.column_stack([P, z]), h=H, gp=gp, gr=gr, bp=bp, br=br, he=he, st=st, w=sp_, v=v, al=al, an=an, brake=(al < -2.2).astype(float) * (v > .05), beta=b, trav=h); return out
def along(pts, v0=0.0, acc=6.5, dec=8.0, lat=10.5, cap=32.0, t0=0.0, caps=(), smooth=2.0, start=0.0):
    """drive a polyline (world xy) with limits on acceleration, braking and cornering -> positions over T; caps = [(xy, radius, speed)]"""
    pts = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; sp = make_interp_spline(d, pts, k=3); u = np.arange(0, d[-1], .1); Q = gf(sp(u), smooth / .1, axis=0, mode="nearest"); u = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]; t = np.gradient(Q, u, axis=0); h = np.unwrap(np.arctan2(t[:, 0], t[:, 1])); k = np.abs(gf(np.gradient(h, u), 8)); vm = np.minimum(cap, np.sqrt(lat / np.maximum(k, 1e-5)))
    for c, r, v in caps: vm = np.where(np.hypot(*(Q - c).T) < r, np.minimum(vm, v), vm)
    v = np.empty(len(u)); v[0] = max(v0, .02); du = np.diff(u)
    for i in range(1, len(u)): a = acc * (1 - .55 * v[i - 1] / max(cap, 1)); v[i] = min(vm[i], np.sqrt(v[i - 1] ** 2 + 2 * a * du[i - 1]))
    for i in range(len(u) - 2, -1, -1): v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * dec * du[i]))
    tt = np.r_[0, np.cumsum(du / np.maximum((v[1:] + v[:-1]) / 2, .05))]; U = np.interp(T - t0, tt, u); U = np.where(T < t0, 0 + (T - t0) * v0, U); U = np.maximum(U, U * 0 + (-60 if v0 else 0)); X = np.stack([np.interp(U, u, Q[:, k]) for k in (0, 1)], 1)
    if v0: X = np.where((U < 0)[:, None], Q[0] + (Q[10] - Q[0]) / u[10] * U[:, None], X)
    return X, tt, u, Q, v
def bell(t0, w, a, sharp=2.0): return a * np.exp(-np.abs((T - t0) / w) ** sharp)
def ease(t0, t1, a=0.0, b=1.0): q = np.clip((T - t0) / (t1 - t0), 0, 1); return a + (b - a) * q * q * (3 - 2 * q)
def when(P, q): return float(T[np.argmin(np.hypot(*(P - np.asarray(q)).T))])
JX = lambda px, py: (90 + (px - 600) * .14167, -705 - (py - 450) * .14167)          # pixels of the plan cmp/_top.jpg (left) -> world
A = {}
# ------------------------------------------------ hero: side street -> right turn, wrong way south, weaving -> right turn into the sun
w = lambda s, o: (s, float(WC(s)) + o)
sl = [(205.0, -33.0), (205.0, -28), (205.0, -23), (205.1, -18.0), (206.2, -12.6), (209.8, -8.2), (215.5, -5.9), (222, -5.2), (230, -5.3), (240, -5.0), (252, -4.5), (264, -4.5), (276, -5.1), (287, -5.0), (298, -4.35), (311, -4.25), (322, -5.2), (334, -6.6), (348, -7.1), (366, -7.2), (384, -7.15), (400, -6.7), (416, -5.4), (430, -4.1), (444, -3.75), (462, -3.7), (478, -4.3), (492, -6.0), (508, -7.0), (528, -7.1), (548, -6.2), (566, -4.6), (584, -4.1)] + [w(604, 1.5), w(622, 1.5), w(640, 1.4), w(657, .8), w(672, .6)]
hx = np.vstack([xy(*np.array(sl).T), [JX(*q) for q in ((556, 215), (524, 282), (484, 345), (430, 391), (358, 392), (270, 350), (180, 296), (90, 242), (0, 188), (-90, 134), (-180, 80))]])
P, tt, u, Q, vv = along(hx, acc=7.6, dec=9.0, lat=11.5, cap=31.5, t0=0.0, caps=[(xy(210, -8), 9, 10.5), (JX(440, 385), 11, 14.5)]); s_h, l_h = R.inv(P); tj = when(P, JX(440, 385)); t1 = when(P, xy(210., -8.))
spin = np.zeros((len(T), 4)); spin[:, 2:] = (ease(-1.6, -1.3, 0, 95) * (T < 0) + (T >= 0) * np.maximum(0, 95 - 34 * T) + bell(t1 + .55, .6, 26))[:, None]; spin[:, 2:] -= ((ease(tj - .62, tj - .52) - ease(tj + .05, tj + .22)) * np.interp(T, T, np.linalg.norm(np.gradient(P, 1 / HZ, axis=0), axis=1)) / .345)[:, None]; spin[:, 2:] += bell(tj + .9, .55, 30)[:, None]
beta = (ease(t1 - .75, t1 + .1) - ease(t1 + .75, t1 + 1.65)) * 34 + bell(t1 + 1.95, .30, -7) + (ease(tj - .60, tj + .25) - ease(tj + .85, tj + 1.75)) * 44 + bell(tj + 2.05, .32, -9)
A["hero"] = pose(P, beta, 2.67, .83, .345, spin=spin, roll=.27, pitch=.24, name="hero", trav=.045); A["hero"]["slip"] = np.stack([0 * T, 0 * T, *([np.clip(ease(-1.6, -1.2) * (T < .0) + (T >= 0) * np.clip(1.15 - .42 * T, 0, 1) + bell(t1 + .35, .75, 1.0, 4) + bell(tj + .35, .95, 1.0, 4), 0, 1.0)] * 2)], 1); th = lambda s: float(np.interp(s, s_h[(T > 0) & (T < tj)], T[(T > 0) & (T < tj)]))
# ------------------------------------------------ patrol car 1: behind the hero, loses it at the van, spins
sl1 = [(205.2, -56.0), (205.2, -48), (205.1, -40), (205.1, -32), (205.0, -25), (205.3, -18.0), (206.8, -12.4), (210.6, -8.4), (216.5, -6.6), (224, -6.1), (234, -6.0), (246, -5.1), (264, -4.8), (280, -5.0), (294, -4.8), (306, -4.7), (318, -4.9), (330, -6.0), (346, -6.9), (366, -7.1), (386, -7.0), (402, -6.4), (418, -5.0), (432, -4.1), (448, -3.9), (464, -4.0), (478, -4.7), (490, -6.4), (502, -7.35), (514, -7.0), (526, -6.0), (538, -5.6), (550, -5.7), (562, -5.9)]
P1, *_ = along(xy(*np.array(sl1).T), acc=6.6, dec=8.0, lat=10.0, cap=31.3, t0=-1.15, caps=[(xy(211, -8), 9, 9.6)]); s1, l1 = R.inv(P1); tc = float(np.interp(493, s1[(T > 4)], T[T > 4])); i = np.searchsorted(T, tc); V0 = np.linalg.norm(P1[i + 1] - P1[i]) * HZ; dur = 3.3; q = np.clip((T - tc) / dur, 0, 1); go = V0 * dur * (q - q ** 2 * .5) ; so = 493 + go * .97; lo = np.interp(so, [493, 500, 512, 524, 536, 545], [np.interp(tc, T, l1), -7.5, -7.6, -6.6, -5.9, -5.7]); P1 = np.where((T > tc)[:, None], xy(so, gf(lo, 10)), P1); P1 = np.stack([gf(P1[:, k], 5) for k in (0, 1)], 1); tb = when(P1, xy(210.6, -8.4))
yw = np.clip((T - tc + .12) / .55, 0, 1); yw = yw * yw * (3 - 2 * yw) * (1 - np.clip((T - tc - .12) / 3.0, 0, 1)) ** 1.1; yw = np.cumsum(yw); yw *= 566 / yw[-1]; be1 = (ease(tb - .7, tb + .1) - ease(tb + .7, tb + 1.5)) * 24 + bell(tb + 1.8, .3, -6) + bell(tc - .05, .22, -9) + yw
A["pc1"] = pose(P1, None, 2.85, .77, .328, roll=.36, pitch=.30, name="pc1", trav=.052); base = A["pc1"]["trav"]; i = np.searchsorted(T, tc + .05); hd = np.where(T > tc + .05, base[i] + .5 * (base - base[i]), base); stop = T > tc + dur - .35; hd[stop] = hd[np.argmax(stop)]; A["pc1"] = pose(P1, be1, 2.85, .77, .328, yaw=hd, roll=.36, pitch=.30, name="pc1", trav=.052); k = ease(tc, tc + .15) * (1 - ease(tc + dur - .3, tc + dur + .1)); A["pc1"]["slip"] = np.stack([k * .9] * 4, 1) + np.stack([0 * T, 0 * T, *([bell(tb + .3, .6, .55, 4) + np.clip(ease(-1.15, -1.1) * (1 - ease(-.5, .4)) * .5, 0, 1)] * 2)], 1); A["pc1"]["brake"] = np.where(T > tc - .5, 1.0, A["pc1"]["brake"]); A["pc1"]["st"] = np.where(T > tc, gf(np.where(T > tc, 26 * np.sign(np.sin((T - tc) * 2.2)), A["pc1"]["st"]), 12), A["pc1"]["st"])
r_ = A["pc1"]; kk = ease(tc, tc + .1) * (1 - ease(tc + dur - .3, tc + dur)); r_["br"] = r_["br"] * (1 - kk) + kk * spring(5.0 * np.sin(np.radians(yw)) * (1 - np.clip((T - tc) / dur, 0, 1)) ** .5, 10, .4); r_["bp"], r_["br"], r_["he"] = travel(r_["bp"], r_["br"], r_["he"], 1.425, .77, .052); r_["w"] = np.where((T > tc + .15)[:, None], r_["w"][np.searchsorted(T, tc + .15)][None] + ((T - tc - .15) * 2.0 * (1 - np.clip((T - tc) / dur, 0, 1)))[:, None], r_["w"])
# ------------------------------------------------ patrol car 2: right side of the road, level with the hero; brakes in front of the lorry
gap = PCH([-8, 1.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 60], [0, 0, 30, 13, 5, 3.5, 6, 13, 13]); sh = np.where(T < tj, s_h, 0); tE = th(655); s2 = np.empty(len(T)); base_s = np.interp(T, [th(300), th(655)], [300, 655]); lead = np.where(T >= th(262), np.interp(T, T, s_h) - gap(T), np.nan)
i0 = np.flatnonzero(np.isfinite(lead))[0]; v_ = 26.0; s2 = np.where(T < T[i0], lead[i0] - v_ * (T[i0] - T), lead); s2 = np.minimum(s2, 645); m = T < th(640); s2 = gf(np.where(m, s2, np.nan_to_num(s2[np.flatnonzero(m)[-1]] + 24.0 * (T - T[np.flatnonzero(m)[-1]]))), 40)
l2k = [(60, 6.2), (110, 6.2), (150, 5.4), (185, 4.6), (212, 4.4), (238, 5.8), (262, 6.6), (300, 6.3), (330, 5.4), (352, 4.0), (380, 3.7), (404, 4.2), (424, 5.6), (444, 7.1), (480, 7.2), (504, 4.4), (534, 3.9), (556, 4.2), (580, 4.0), (604, 3.9)]
l2 = PCH(*np.array(l2k).T); fe = lambda s: np.where(s < 600, l2(np.clip(s, 60, 604)), EC(np.clip(s, 228, 699)) + np.interp(s, [600, 625, 660], [3.9 - float(EC(600)), -1.7, -1.3])); m = s2 < 660; P2 = xy(np.clip(s2, -50, 690), gf(fe(np.clip(s2, 60, 690)), 12)); te = float(np.interp(655, s2, T)); i = np.searchsorted(T, te); v2 = np.linalg.norm(P2[i] - P2[i - 1]) * HZ
j2 = np.vstack([P2[i], P2[i] + (P2[i] - P2[i - 10]) / np.linalg.norm(P2[i] - P2[i - 10]) * 7, [JX(*q) for q in ((640, 222), (604, 284), (566, 338), (530, 380), (500, 411), (474, 436))]]); Pj, *_ = along(j2, v0=v2, acc=.1, dec=8.6, lat=30, cap=40, t0=te, caps=[(JX(474, 436), .6, .05)], smooth=1.2); P2 = np.where((T >= te)[:, None], Pj, P2); P2 = np.stack([gf(P2[:, k], 6) for k in (0, 1)], 1)
vq = np.linalg.norm(np.gradient(P2, 1 / HZ, axis=0), axis=1); ts = T[(T > te) & (vq < .3)][0]; be2 = (ease(ts - 1.55, ts - .15)) * 62 + bell(ts + .12, .15, -2.5); A["pc2"] = pose(P2, None, 2.85, .77, .328, roll=.36, pitch=.34, name="pc2", trav=.052); hd = A["pc2"]["trav"].copy(); hd[T > ts - .1] = hd[np.searchsorted(T, ts - .1)]; A["pc2"] = pose(P2, be2, 2.85, .77, .328, yaw=hd, roll=.36, pitch=.36, name="pc2", trav=.052); A["pc2"]["slip"] = np.stack([ease(ts - 1.9, ts - 1.6) * (1 - ease(ts - .15, ts + .1))] * 4, 1); lk = np.searchsorted(T, ts - 1.7); A["pc2"]["w"] = np.where((T > ts - 1.7)[:, None], A["pc2"]["w"][lk][None], A["pc2"]["w"]); A["pc2"]["brake"] = np.where(T > ts - 2.4, 1.0, A["pc2"]["brake"])
# ------------------------------------------------ lorry through the south crossing, stops across it
lx = [JX(*q) for q in ((1000, 905), (900, 826), (800, 748), (700, 670), (620, 607), (545, 548), (470, 489), (395, 432), (320, 380), (245, 332))]; tx = tj - .10; d_ = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(lx), axis=0).T))]; sp = make_interp_spline(d_, np.array(lx), k=3); uh = d_[5] + 1.0; v3 = 11.5; tb3 = tx - .55; ut = np.where(T < tb3, uh + v3 * (T - tb3), uh + v3 * np.clip(T - tb3, 0, 1.75) - .5 * v3 / 1.75 * np.clip(T - tb3, 0, 1.75) ** 2)
P3 = sp(np.clip(ut, 0, d_[-1])); P3 = np.stack([gf(P3[:, k], 8) for k in (0, 1)], 1); A["lorry"] = pose(P3, None, 6.8, 1.0, .50, roll=.5, pitch=.34, name="lorry"); hd = A["lorry"]["trav"].copy(); ie = np.searchsorted(T, tb3 + 1.45); hd[ie:] = hd[ie]; A["lorry"] = pose(P3, None, 6.8, 1.0, .50, yaw=hd, roll=.5, pitch=.34, name="lorry"); A["lorry"]["slip"] = np.stack([0 * T, 0 * T, *([ease(tb3 + .1, tb3 + .3) * (1 - ease(tb3 + 1.5, tb3 + 1.7)) * .5] * 2)], 1); A["lorry"]["brake"] = (T > tb3 - .1).astype(float)
# ------------------------------------------------ traffic.  oncoming (north, west carriageway): meets the hero at s = m;  southbound on the east side
def cars(name, sfun, lfun, wb=2.65, R_=.33, **k): P = xy(sfun, lfun); P = np.stack([gf(P[:, i], 6) for i in (0, 1)], 1); A[name] = pose(P, None, wb, .75, R_, name=name, **k); A[name]["slip"] = np.zeros((len(T), 4)); return P
def onc(name, m, l, v=12.5, brake=0.0, dodge=0.0, wb=2.65, R_=.33, tm=None, halt=0):
    t = th(m) if tm is None else tm; q = np.clip(T - (t - .75), 0, None); dv = np.minimum(q * brake, v - (0.0 if halt else 1.0)) if brake else 0 * T; d = np.cumsum(v - dv) / HZ; d -= np.interp(t, T, d); s = m - d; lf = (l if s.max() < 0 or m < 590 else l + WC(np.clip(s, 560, 699)) - WC(m - 6.)) + dodge * ease(t - .8, t + .2) - dodge * ease(t + 1.2, t + 3); return cars(name, s, lf, wb, R_)
onc("t_sedan", 303, -7.15, 12.0, 4.5, -.45); onc("t_van", 372, -3.85, 12.5, 4.0, .35, 2.85); onc("t_lorry", 452, -7.15, 11.5, 2.2, -.35, 3.4, .42); onc("t_suv", 489.5, -3.9, 14.0, 6.0, .3, 2.69, .36, tm=tc + .10); onc("t_hatch", 596, float(WC(590)) - 1.95, 11.5, 5.5, -.2, 2.53, .30, halt=1); onc("t_first", 262, -7.7, 9.0, 5.5, -.25, 2.7, .315)
def sb(name, s0, l, v, wb=2.65, R_=.33, l1=None, s1=None, stop=None):
    s = s0 + v * T
    if stop: d = np.clip((stop - s) / 16.0, 0, 1); s = np.minimum(s, stop)
    cars(name, s, (l if l1 is None else l + (l1 - l) * np.clip((s - s1) / 25, 0, 1)) + np.where(s > 600, EC(np.clip(s, 600, 699)) - EC(600.), 0), wb, R_)
sb("e_wagon", 300, 3.9, 13.0); sb("e_box", 246, 7.1, 11.5, 2.8, .36); sb("e_alph", 372, 7.7, 13.5, 2.85); sb("e_taxi", 330, 7.2, 12.5, 2.785, .31); sb("e_prius", 150, 7.6, 11.0, 2.7, .315); sb("w_kvan", 20, 6.3, 11.0, 2.43, .275)
# waiting at the south crossing
def park(name, px, h, wb=2.65, R_=.33): P = np.repeat(np.array([JX(*px)]), len(T), 0); A[name] = pose(P, None, wb, .75, R_, yaw=float(h), name=name); A[name]["slip"] = np.zeros((len(T), 4)); A[name]["brake"][:] = 1.0
for n_, px, h in (("q_mini", (322, 336), 122), ("q_van", (276, 307), 122), ("q_hatch", (344, 300), 122), ("q_kbox", (579, 604), 306), ("q_sedan", (615, 631), 306), ("q_lor", (668, 675), 306)): park(n_, px, h)
if __name__ == "__main__":
    print("turn1 %.2f  tj %.2f  lorry brakes %.2f  spin tc %.2f  pc2 stop %.2f" % (t1, tj, tb3, tc, ts)); [print("hero at s %d: t %.2f v %.1f" % (s, th(s), np.interp(th(s), T, A["hero"]["v"]))) for s in (230, 262, 303, 372, 452, 490, 560, 600, 640, 680)]
    # clearances between bodies: rectangles
    DIM = dict(hero=(4.52, 1.94), pc1=(4.8, 1.8), pc2=(4.8, 1.8), pc3=(4.8, 1.8), lorry=(11.8, 2.5), t_lorry=(6.4, 2.2), e_box=(6.2, 2.1), q_lor=(6.4, 2.2)); N = list(A)
    def rect(n, i): L, W = DIM.get(n, (4.6, 1.8)); a = np.radians(A[n]["h"][i]); F = np.array([np.sin(a), np.cos(a)]); S = np.array([-F[1], F[0]]); c = A[n]["p"][i, :2]; return np.array([c + F * x * L / 2 + S * y * W / 2 for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))]), F, S
    import cv2
    for a in range(len(N)):
        for b in range(a + 1, len(N)):
            if N[a][:2] in ("t_", "e_", "q_", "w_") and N[b][:2] in ("t_", "e_", "q_", "w_"): continue
            d = np.hypot(*(A[N[a]]["p"][:, :2] - A[N[b]]["p"][:, :2]).T); best = (9, 0)
            for i in np.flatnonzero((d < 9) & (T > -2))[::4]:
                r1, r2 = rect(N[a], i)[0], rect(N[b], i)[0]; s_ = lambda P_, Q_: min(-cv2.pointPolygonTest(Q_.astype(np.float32), tuple(map(float, p)), True) for p in P_); g = min(s_(r1, r2), s_(r2, r1)); best = min(best, (g, T[i]))
            if best[0] < 1.6: print("%s  %-7s %-8s gap %.2f m at t %.2f (s %.0f)" % ("HIT " if best[0] < .05 else "    ", N[a], N[b], *best, R.inv(A[N[a]]["p"][[np.searchsorted(T, best[1])], :2])[0][0]))
    np.savez_compressed(os.environ.get("ANIM", "chase/anim.npz"), T=T, names=np.array(N), marks=np.array([t1, tj, tb3, tc, ts, dur]), th=np.array([[s, th(s)] for s in range(210, 690, 5)]), **{"%s__%s" % (n, k): np.asarray(v, np.float32 if k != "p" else np.float64) for n in N for k, v in A[n].items()})
    I = np.full((820, 2200, 3), 30, np.uint8); from colorsys import hsv_to_rgb      # plan of all tracks
    for j, n in enumerate(N):
        s, l = R.inv(A[n]["p"][:, :2]); c = tuple(int(255 * q) for q in hsv_to_rgb(j / len(N), .8, 1)); m = (T > -1) & (T < 30); [cv2.circle(I, (int((a - 180) * 4), int(200 - b * 12)), 1, c, -1) for a, b in zip(s[m][::3], l[m][::3])]
    cv2.imwrite("cmp/_plan.png", I)
