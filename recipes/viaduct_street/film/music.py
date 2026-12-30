"""Music and effects of the making-of film, synthesised with numpy / scipy (no samples; the car sounds of 'drive' are the synthetic stems of the chase film).
120 BPM, 1 bar = 2 s, cuts of plan.py on the bar lines; E minor that opens into G major.   python music.py -> snd/mix.wav (48 kHz), snd/levels.json"""
import sys, os, json, wave, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools"]; os.chdir(M)
from scipy.signal import butter, sosfilt, fftconvolve, lfilter; from scipy.ndimage import maximum_filter1d; from concurrent.futures import ThreadPoolExecutor; from plan import *; import walkidx
SR = 48000; BT = .5; BR = 2.0; DUR = BARS * BR; NS = int((DUR + 4) * SR); rng = np.random.default_rng(737); hz = lambda m: 440.0 * 2 ** ((m - 69) / 12); T = lambda d: np.arange(int(d * SR)) / SR
BUS = {k: np.zeros((NS, 2), np.float32) for k in "pad strings keys pluck lead bass kick drums fx amb car".split()}
def sos(x, f, kind, o=2): f = np.array(f, float); return sosfilt(butter(o, np.minimum(f, SR * .46) / (SR / 2), kind, output="sos"), x, axis=0)
def put(bus, s, t, g=1.0, pan=0.0, w=0.0):
    """adds a mono signal at time t (s); w = delay of the right channel for width"""
    B = BUS[bus]; a = np.cos((pan + 1) * np.pi / 4) * 1.4142, np.sin((pan + 1) * np.pi / 4) * 1.4142
    for c in (0, 1):
        i = int(round((t + (w if c else 0)) * SR)); x = s
        if i < 0: x = s[-i:]; i = 0
        m = min(len(x), NS - i)
        if m > 0: B[i:i + m, c] += (x[:m] * g * a[c]).astype(np.float32)
nz = lambda n: rng.normal(0, 1, n)
# ------------------------------------------------ instruments
_c = {}
def memo(f):
    def g(*a):
        k = (f.__name__,) + a
        if k not in _c: _c[k] = f(*a)
        return _c[k]
    return g
@memo
def ep(m, d=2.4, v=1.0):
    """electric piano: two sine pairs with a bell-like attack"""
    t = T(d); f = hz(m); i = 1.5 * v * np.exp(-t * 5) + .25; x = np.sin(2 * np.pi * f * t + i * np.sin(2 * np.pi * f * t + .3)) + .22 * np.sin(2 * np.pi * f * t * 1.002 + .9 * np.exp(-t * 26) * np.sin(2 * np.pi * f * 14 * t)); return x * np.exp(-t * (1.1 + f / 700)) * np.minimum(1, t / .004) * np.minimum(1, (d - t) / .15) * .7
@memo
def pluck(m, d=1.1, br=1.0):
    """damped string, picked"""
    f = hz(m); L = SR / f - .5; k = int(L); fr = L - k; n = int(d * SR); r = np.random.default_rng(int(m * 7)); e = sos(r.uniform(-1, 1, k + 2), min(2200 * br + f * 3, 16000), "low", 1); x = np.zeros(n); x[:len(e)] = e; g = .994 if m > 60 else .996; a = np.zeros(k + 4); a[0] = 1; a[k:k + 3] -= np.convolve([1 - fr, fr], [.5, .5]) * g; y = lfilter([1], a, x); t = T(d); y = y * np.minimum(1, (d - t) / .1); return y / (np.abs(y).max() + 1e-9)
def saws(ms, d, det=(-.12, -.05, .03, .11)):
    t = T(d); s = np.zeros((2, len(t)))
    for m in ms:
        for j, q in enumerate(det): s[j % 2] += 2 * ((hz(m + q) * t + rng.random()) % 1) - 1
    return s / len(ms) / 2
def pad(ms, t0, d, g, cut=1300, att=.5, rel=1.0, bus="pad", sweep=None):
    s = saws(ms, d + rel); t = T(d + rel); e = np.minimum(1, t / att) ** 1.3 * np.where(t < d, 1, np.maximum(0, 1 - (t - d) / rel) ** 1.5)
    for c, p in ((0, -.7), (1, .7)):
        y = sos(sos(s[c], cut, "low"), 130, "high", 1)
        if sweep: u = np.clip(t / d, 0, 1); y = y * (1 - u) + sos(sos(s[c], sweep, "low"), 130, "high", 1) * u
        put(bus, y * e, t0, g, p)
def strings(m, d, v=1.0):
    t = T(d + .35); vb = 1 + .0045 * np.sin(2 * np.pi * 5.3 * t + rng.random() * 6) * np.clip((t - .15) / .4, 0, 1); x = sum(2 * ((np.cumsum(hz(m + q) * vb) / SR + rng.random()) % 1) - 1 for q in (-.09, -.02, .05, .12)) / 4; e = np.minimum(1, t / .07) * np.clip((d + .3 - t) / .3, 0, 1) ** 1.2; return sos(sos(x, 3600 + 900 * v, "low"), 180, "high", 1) * e * v
def bass(m, d, g=1.0): t = T(d + .04); f = hz(m); x = np.tanh(1.7 * (.8 * np.sin(2 * np.pi * f * t) + .55 * np.sin(4 * np.pi * f * t + .4) + .30 * np.sin(6 * np.pi * f * t) + .12 * np.sin(8 * np.pi * f * t))); return x * np.minimum(1, t / .008) * np.clip((d - t) / .05, 0, 1) * np.exp(-t * .5) * g
def growl(m, d): n = int((d + .04) * SR); t = np.arange(n) / SR; x = np.tanh(2.4 * (2 * ((hz(m - .06) * t) % 1) - 1 + 2 * ((hz(m + .07) * t + .3) % 1) - 1) * .5) * .55 + np.sin(2 * np.pi * hz(m) * t) * .7; return sos(x, 950, "low") * np.minimum(1, t / .004) * np.exp(-np.maximum(t - d * .7, 0) * 30)
@memo
def kick(): t = T(.4); return np.tanh(1.7 * np.sin(2 * np.pi * np.cumsum(47 + 130 * np.exp(-t * 40)) / SR) * np.exp(-t * 9)) + sos(nz(len(t)), 2500, "high") * np.exp(-t * 200) * .15
def clap(): t = T(.3); e = sum(np.exp(-np.maximum(t - q, 0) * (140 if q < .02 else 20)) * (t >= q) for q in (0, .010, .021)); return sos(nz(len(t)), (900, 6500), "band") * e * .75
def shaker(a=.016): t = T(.1); return sos(nz(len(t)), 6500, "high") * np.minimum(1, t / a) * np.exp(-t * 45) * .95
def hat(d=.05): t = T(d * 3); return sos(nz(len(t)), 8000, "high") * np.exp(-t / d * 1.7) * .4
def tom(f=82, d=.7): t = T(d); return np.tanh(1.5 * (np.sin(2 * np.pi * np.cumsum(f * (1 + .8 * np.exp(-t * 30))) / SR) * np.exp(-t * 6) + sos(nz(len(t)), (250, 1800), "band") * np.exp(-t * 45) * .4))
@memo
def rim(): t = T(.09); return (np.sin(2 * np.pi * 1720 * t) + .7 * np.sin(2 * np.pi * 2640 * t)) * np.exp(-t * 90) * .5 + sos(nz(len(t)), (1500, 7000), "band") * np.exp(-t * 160) * .4
def bell(m, d=3.0): t = T(d); f = hz(m); return sum(a * np.sin(2 * np.pi * f * r * t + r) * np.exp(-t * k) for r, a, k in ((1, 1, 1.4), (2.0, .5, 2.2), (2.76, .35, 3.5), (5.4, .15, 7))) * np.minimum(1, t / .002) * np.minimum(1, (d - t) / .2) * .5
# ------------------------------------------------ effects
def sweep(d, f0, f1, shape=2.0, peak=None):
    """noise whose band runs from f0 to f1; peak = place of the maximum (0..1), else it grows to the end"""
    n = int(d * SR); u = np.arange(n) / n; x = nz(n); K = 14; F = [sos(x, (f0 * (f1 / f0) ** (k / K), f0 * (f1 / f0) ** (k / K) * 1.9), "band") for k in range(K + 1)]; p = u * K; i = np.minimum(p.astype(int), K - 1); F = np.array(F); y = F[i, np.arange(n)] * (1 - (p - i)) + F[i + 1, np.arange(n)] * (p - i); e = u ** shape * np.minimum(1, (1 - u) / .02) if peak is None else np.where(u < peak, (u / peak) ** shape, ((1 - u) / (1 - peak)) ** shape); return y * e
def boom(d=2.6, f=36, crack=1.0): t = T(d); return np.sin(2 * np.pi * np.cumsum(f * (1 + 1.9 * np.exp(-t * 9))) / SR) * np.exp(-t * 2.0) + sos(nz(len(t)), 260, "low") * np.exp(-t * 7) * 1.6 + crack * (sos(nz(len(t)), (500, 3200), "band") * np.exp(-t * 24) * .55 + sos(nz(len(t)), (1800, 7000), "band") * np.exp(-t * 60) * .3)
def clank(f=620, d=.5): t = T(d); return sum(a * np.sin(2 * np.pi * f * r * t + r) * np.exp(-t * k) for r, a, k in ((1, 1, 13), (1.51, .7, 17), (2.31, .6, 22), (3.63, .4, 30), (5.1, .25, 45))) * .4 + sos(nz(len(t)), (900, 5000), "band") * np.exp(-t * 70) * .5
def shutter(p=1.0): t = T(.12); a = sos(nz(len(t)), (1500 * p, 7000), "band"); return a * (np.exp(-t * 220) + .8 * np.exp(-np.maximum(t - .045, 0) * 190) * (t > .045)) + np.sin(2 * np.pi * 240 * p * t) * np.exp(-t * 90) * .3
def click(f=2400): t = T(.03); return (np.sin(2 * np.pi * f * t) * .5 + nz(len(t)) * .3) * np.exp(-t * 260)
def ping(m, d=.7): t = T(d); return (np.sin(2 * np.pi * hz(m) * t) + .3 * np.sin(4 * np.pi * hz(m) * t)) * np.exp(-t * 9) * np.minimum(1, t / .002) * .5
ab = lambda n, b: (B0[n] + b) * BR                                                                                       # chapter, bar inside it -> seconds
# ------------------------------------------------ harmony and tune
C9, D_, Em, GB, G_, DF, Am, Bm = (36, (60, 64, 67, 74)), (38, (62, 66, 69, 74)), (40, (59, 64, 67, 74)), (35, (59, 62, 67, 74)), (43, (59, 62, 67, 74)), (42, (57, 62, 66, 74)), (45, (60, 64, 69, 72)), (47, (59, 62, 66, 74))
MAJ = [C9, D_, Em, GB, C9, D_, G_, DF]; MIN = [Em, C9, GB, D_, Em, C9, Am, D_]
TUNE = [[(0, 67, 1.5), (1.5, 71, .5), (2, 74, 2)], [(0, 76, 1), (1, 74, .5), (1.5, 71, .5), (2, 69, 2)], [(0, 71, 1), (1, 74, .5), (1.5, 76, 1.5), (3, 79, 1)], [(0, 78, 1.5), (1.5, 74, .5), (2, 71, 2)], [(0, 67, 1.5), (1.5, 71, .5), (2, 74, 1), (3, 76, 1)], [(0, 78, 1), (1, 76, .5), (1.5, 74, .5), (2, 76, 2)], [(0, 79, 3), (3, 78, 1)], [(0, 74, 2), (2, 69, 2)]]
def chord(b):
    n, u = scene(b * BAR); k = int(u)
    return {"title": [Em, C9, G_, D_], "photos": MIN[:4], "cloud": [C9, D_, Em, D_], "measure": [Em, C9, Am, D_, Em, D_], "build": [Em, Em, C9, C9, G_, D_, Em, D_] + MAJ[:4], "colour": [C9, D_, Em, D_], "fix": [Em, C9, GB, D_, Em, D_], "compare": [C9, GB, Am, Em, C9, D_], "final": MAJ, "drive": [Em, Em, C9, D_, Em, D_], "end": [C9, D_, G_, G_]}[n][k], n, k, u
V = lambda a, s=.10: a * (1 + rng.normal(0, s)); J = lambda s=.003: rng.normal(0, s)
ARP = (0, 2, 1, 3, 2, 3, 1, 2)
def beat(t0, lv=1.0, four=True, cl=True, sh=True, beats=(0, 1, 2, 3)):
    for q in beats:
        if four or q in (0, 2): put("kick", kick(), t0 + q * BT, .80 * lv)
        if cl and q in (1, 3): put("drums", clap(), t0 + q * BT, .55 * lv, .05, .004)
        if sh:
            for j in range(4): put("drums", shaker(), t0 + (q + j / 4) * BT + J(.0015), V(.34 if j == 2 else .20) * lv, .35 if j % 2 else -.25)
for b in range(BARS):
    (r, ch), n, k, _ = chord(b); t0 = b * BR; low = r if r >= 36 else r + 12
    if n == "title":
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .34, 700 + 150 * k, 1.0 if k == 0 else .5); put("bass", bass(r, BR * .98) * np.minimum(1, T(BR * .98 + .04) / .4), t0, .26)
        for q, i in ([(2, 0), (3, 2)] if k == 0 else [(0, 3), (1.5, 1), (3, 2)] if k < 3 else [(0, 3), (1, 2), (2, 1), (3, 0)]): put("keys", ep(ch[i] + 12, 2.6, .7), t0 + q * BT + J(), .30, .3 * (-1) ** i, .006)
    if n == "photos":
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .26, 900 + 250 * k); put("bass", bass(low, BR * .9), t0, .34)
        for q in range(8): put("pluck", pluck(ch[ARP[q]] + (12 if q % 4 == 3 else 0), 1.0), t0 + q * BT / 2 + J(), V(.30 if q else .38), (-.4, .3, -.1, .45)[q % 4], .005)
        for q in (0, 2): put("kick", kick(), t0 + q * BT, .34)
        if k >= 2: [put("drums", shaker(), t0 + q * BT / 2, V(.22), .3) for q in range(8)]
    if n == "cloud":
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .32, 1300 + 450 * k, .3); put("bass", bass(low, BR * .95), t0, .46)
        for q in range(16): put("pluck", pluck(ch[ARP[q % 8]] + (12 if q % 8 > 4 else 0), .9, 1.0 + .2 * k), t0 + q * BT / 4 + J(), V(.20 + .02 * k), .55 * np.sin(q * 1.7), .005)
        beat(t0, .55, k >= 2, k >= 2, True)
        [put("lead", ep(m + 12, 1.8, .6), t0 + q * BT, .24, -.1, .006) for q, m, l in (TUNE[k] if k < 3 else [(0, 78, 1), (1, 76, 1), (2, 74, 2)])]
    if n == "measure":
        pad(ch, t0, BR, .17, 800, .4); put("bass", bass(low, BT * 1.6), t0, .34); put("bass", bass(low, BT * .5), t0 + 2.5 * BT, .26)
        for q in range(8): put("drums", rim(), t0 + q * BT / 2, .30 if q % 2 == 0 else .13, .35 - .1 * q)
        for q, i in ((0, 0), (0, 2), (1.5, 1), (2.5, 3)): put("keys", ep(ch[i], 1.6, .8), t0 + q * BT + J(), .30, -.25 + .15 * i, .004)
    if n == "build":
        if k < 1: pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .30, 500, .8, sweep=2600)
        else:
            pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .30, 1100 + 110 * k, .1)
            for q, l in ((0, .9), (1, .4), (1.5, .4), (2, .9), (3, .4), (3.5, .4)): put("bass", bass(low, l * BT), t0 + q * BT, .46 if k < 7 else .52)
            beat(t0, .72 if k < 7 else .86, True, k >= 3, k >= 2)
            for q in range(16): put("pluck", pluck(ch[ARP[(q + k) % 8]] + (12 if q % 4 == 3 else 0), .8, 1.3), t0 + q * BT / 4 + J(.002), V(.19), .6 * (-1) ** q, .004)
            for o, f, g in ((0, 70, .5), (1.75, 92, .35), (2.5, 92, .4), (3.5, 82, .45)): put("drums", tom(f), t0 + o * BT, g * (.5 if k < 7 else .62), .4 if f > 80 else -.3)
            if 3 <= k < 7: [put("lead", ep(m, 1.6), t0 + q * BT, .30, .12, .005) for q, m, l in TUNE[(k - 3) % 8]]
            if k >= 8: [(put("strings", strings(m, l * BT * .96, .9), t0 + q * BT, .30, -.2, .011), put("lead", ep(m, 1.6), t0 + q * BT, .24, .2, .004)) for q, m, l in TUNE[k - 8]]
    if n == "colour":
        if k == 0: pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .36, 420, .1, sweep=4200); [put("keys", ep(ch[i] + 12, 2.0, .5), t0 + q * BT, .26, .2 * i - .3) for q, i in ((0, 0), (1, 2), (2, 3))]
        else:
            pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .38, 2600, .05); put("bass", bass(low, BT * 1.9), t0, .50); put("bass", bass(low, BT * 1.8), t0 + 2 * BT, .46); beat(t0, .7, True, True, True)
            [(put("strings", strings(m, l * BT * .97), t0 + q * BT, .36, -.15, .012), put("strings", strings(m - 12, l * BT * .97, .8), t0 + q * BT, .24, .3, .009), put("lead", ep(m + 12, 2.0, .6), t0 + q * BT, .18, .3)) for q, m, l in TUNE[k + 3]]
            for q in range(8): put("pluck", pluck(ch[ARP[q]] + 12, 1.0, 1.2), t0 + q * BT / 2, V(.22), .5 * (-1) ** q, .005)
    if n == "fix":
        pad(ch, t0, BR, .16, 900 + 60 * k, .3); put("bass", bass(low, BT * .6), t0, .42); put("bass", bass(low, BT * .4), t0 + 1.5 * BT, .32); put("bass", bass(low + 12, BT * .4), t0 + 2.5 * BT, .28); put("bass", bass(low, BT * .4), t0 + 3.5 * BT, .32); beat(t0, .55, k >= 1, k >= 2, k >= 1)
        for q in range(16): put("pluck", pluck(ch[(0, 3, 1, 2)[q % 4]], .4, .8), t0 + q * BT / 4 + J(.002), V(.17 if q % 4 else .25), -.5 + q / 15, .004)
        if k >= 2: [put("keys", ep(m, 1.4, .8), t0 + q * BT, .28, -.1) for q, m, l in [(0, 71, 1), (1.5, 74, .5), (2, 76, 1), (3.5, 74, .5)]]
    if n == "compare":
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .30, 1500, .15); put("bass", bass(low, BT * 1.4), t0, .48); put("bass", bass(low, BT * .9), t0 + 2.5 * BT, .40); beat(t0, .66, False, True, True); put("kick", kick(), t0 + 2.75 * BT, .36)
        [put("lead", ep(m, 1.8), t0 + q * BT, .33, -.05, .005) for q, m, l in TUNE[(k + 4) % 8 if k < 4 else k - 4 + 2]]
        for q in range(8): put("pluck", pluck(ch[ARP[q]], .9, .9), t0 + q * BT / 2 + J(), V(.20), .45 * (-1) ** q, .005)
    if n == "final":
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .40, 2900, .04)
        for q, l in ((0, .9), (1, .4), (1.5, .4), (2, .9), (3, .4), (3.5, .4)): put("bass", bass(low, l * BT), t0 + q * BT, .56)
        beat(t0, .95); [put("drums", hat(.08 if q % 2 else .03), t0 + q * BT / 2, .22, -.3) for q in range(8)]
        for o, f, g in ((0, 62, .7), (1.5, 88, .4), (2.5, 88, .45), (3.25, 98, .35), (3.5, 82, .5)): put("drums", tom(f), t0 + o * BT, g * .7, .4 if f > 80 else -.3)
        [(put("strings", strings(m, l * BT * .97), t0 + q * BT, .44, -.2, .012), put("strings", strings(m + (12 if k >= 4 else -12), l * BT * .97, .85), t0 + q * BT, .26, .3, .010), put("lead", ep(m, 2.0), t0 + q * BT, .30, .1, .004), put("lead", bell(m + 12, 1.6), t0 + q * BT, .09, .4)) for q, m, l in TUNE[k]]
        for q in range(16): put("pluck", pluck(ch[ARP[q % 8]] + 12 * (q % 4 == 3), .8, 1.4), t0 + q * BT / 4 + J(.002), V(.20), .6 * (-1) ** q, .004)
        put("strings", strings(ch[1] - 0, BR * .97, .7), t0, .22, .6, .008); put("strings", strings(ch[2] - 12, BR * .97, .7), t0, .22, -.6, .008)
    if n == "drive":
        hold = lambda q: 1.375 <= k + q / 4 < 2.25                                                                        # the picture stands still: only a drone and the clock
        pad([m - 12 for m in ch[:2]] + list(ch), t0, BR, .26, 1500, .05)
        for j in range(16):
            q = j / 4
            if hold(q): j % 4 == 0 and put("drums", rim(), t0 + q * BT, .22); continue
            put("bass", growl((40, 40, 36, 38, 40, 38)[k] + (12 if j % 4 == 2 else 0), .10), t0 + q * BT, .52); put("pluck", pluck(ch[(j * 3) % 4] + 12 * (j % 2), .35, 2.0), t0 + q * BT, V(.22), .5 * (-1) ** j, .003); put("drums", hat(.03 if j % 4 != 2 else .07), t0 + q * BT, .34 if j % 4 == 2 else .18, .3)
            if j % 4 == 0: put("kick", kick(), t0 + q * BT, .98)
            if j in (4, 12): put("drums", clap(), t0 + q * BT, .74, .05, .004)
            if j in (3, 6, 11, 14): put("drums", tom((74, 96, 74, 88)[(j // 3) % 4], .5), t0 + q * BT, .42, .4 * (-1) ** j)
        for q, m, l in {0: [(0, 76, 1.5), (1.5, 74, .5), (2, 71, 2)], 1: [(0, 76, 1)], 2: [(1, 79, 1), (2, 78, 1), (3, 76, 1)], 3: [(0, 78, 1.5), (1.5, 74, .5), (2, 69, 2)], 4: [(0, 76, 1), (1, 79, 1), (2, 83, 2)], 5: [(0, 81, 1.5), (1.5, 78, .5), (2, 81, 2)]}[k]: put("strings", strings(m, l * BT * .95), t0 + q * BT, .36, -.2, .012); put("strings", strings(m - 12, l * BT * .95), t0 + q * BT, .30, .25, .009)
    if n == "end":
        if k < 3: pad([m - 12 for m in ch[:2]] + list(ch), t0, BR * (1 if k < 2 else 1.75), .38, 1800 - 450 * k, .05, 1.0); put("bass", bass(low, BR * (.95 if k < 2 else 1.6)), t0, .42)
        for q, m, l in {0: [(0, 79, 1), (1, 76, 1), (2, 74, 2)], 1: [(0, 76, 1), (1, 74, .5), (1.5, 71, .5), (2, 69, 2)], 2: [(0, 71, 1.5), (1.5, 74, .5), (2, 79, 2)], 3: []}[k]: put("keys", ep(m, 3.0, .8), t0 + q * BT, .44, 0, .005); put("keys", ep(m - 12, 3.0, .6), t0 + q * BT, .22, -.2, .005)
        if k < 2: [put("pluck", pluck(ch[ARP[q]], 1.4), t0 + q * BT / 2, V(.20), .4 * (-1) ** q, .005) for q in range(8)]
for n, d, g in (("photos", 1.2, .10), ("cloud", 1.5, .14), ("build", 2.0, .22), ("colour", 1.4, .16), ("fix", 1.0, .10), ("final", 2.0, .26), ("drive", 1.6, .24), ("end", 1.0, .10)): put("fx", sweep(d, 350, 7000, 1.8), ab(n, 0) - d, g, 0, .010)
for n, g in (("build", .5), ("final", .9), ("drive", 1.0), ("end", .7), ("compare", .45)): put("fx", boom(3.0, 34, .4), ab(n, 0), g * .55); t = T(3.0); put("drums", sos(nz(len(t)), 3800, "high") * np.exp(-t * 1.7) * np.minimum(1, t / .003), ab(n, 0), g * .16, 0, .013)
for b in ("build", "final", "drive"): [put("drums", tom(70 + 5 * i, .5), ab(b, 0) - (8 - i) * BT / 4, .14 + .05 * i, -.3 + .08 * i) for i in range(8)]
# ------------------------------------------------ effects on the picture
def cicada(d, seed): t = T(d); r = np.random.default_rng(seed); x = r.normal(0, 1, len(t)); a = .5 + .5 * np.sin(2 * np.pi * np.cumsum(5.2 + .8 * np.sin(2 * np.pi * .11 * t)) / SR); s = np.clip(.55 + .45 * np.sin(2 * np.pi * t / 6.3 + seed), 0, 1); return sos(x, (4300, 5600), "band", 3) * (.35 + .65 * a) * s + .5 * sos(x, (7200, 8600), "band", 3) * (.6 + .4 * np.sin(2 * np.pi * 47 * t))
def air(d, seed): r = np.random.default_rng(seed); t = T(d); x = r.normal(0, 1, len(t)); return sos(x, (90, 520), "band") * (.6 + .4 * np.sin(2 * np.pi * t / 7.1 + seed)) + .35 * sos(x, (500, 1600), "band") * (.5 + .5 * np.sin(2 * np.pi * t / 4.3))
def fade(x, a, b): n = len(x); t = np.arange(n) / SR; return x * np.minimum(1, t / a) * np.minimum(1, (n / SR - t) / b)
for n, m, d, g, c in (("title", 0, 4, .16, 0), ("photos", 0, 3.2, .20, .055), ("colour", 1.0, 3, .10, .03), ("final", 0, 8, .16, .04)):
    for s, p in ((1, -.8), (2, .8)): put("amb", fade(air(d * BR, s + B0[n]), .6, .8), ab(n, m), g, p); c and put("amb", fade(cicada(d * BR, s + 5 + B0[n]), .5, .8), ab(n, m), c, p * .8)
t = ab("title", 1.42); put("fx", sweep(1.6, 500, 6500, 1.6, .55), t - .25, .22, -.1, .012); [put("fx", bell(m, 3.5), t + .5 + i * .09, .12, .5 - .25 * i) for i, m in enumerate((79, 83, 86, 91))]
i0 = -1                                                                                                                  # photographs: a shutter for the steps of the walk
for q in range(int(2.4 * 16)):
    b = q / 16
    if (q % 4 == 0) or (b > .9 and q % 2 == 0) or b > 1.9: put("fx", shutter(1 + .15 * np.sin(q)), ab("photos", b), (.42 if q % 4 == 0 else .24), .3 * np.sin(q * 1.3), .002)
put("fx", sweep(2.6, 160, 3200, 1.7, .45), ab("photos", 2.2), .55, 0, .014); put("fx", boom(2.4, 40, .1), ab("photos", 2.62), .40)
pen = (67, 69, 71, 74, 76, 79, 81, 83, 86, 88, 91, 93)
for i in range(900):                                                                                                     # points appear: grains, dense where many points are added
    b = rng.uniform(-1.4, 3.9); w = np.interp(b, (-1.4, -.5, 1, 3.3, 3.9), (.15, .5, 1, .9, .1))
    if rng.random() < w: put("fx", ping(pen[rng.integers(0, 12)] + 12, .35), ab("cloud", b), .035 * rng.uniform(.4, 1.4), rng.uniform(-.9, .9))
put("fx", sweep(1.7, 900, 5000, 1.3, .8), ab("measure", 0), .16, -.3, .010)
def bend(d, m, a):
    """two notes that lie apart and meet: the frame is straightened"""
    t = T(d + .8); u = 1 - ss5(t / d); x = sum(np.sin(2 * np.pi * np.cumsum(hz(m + s * a * u)) / SR) + .35 * np.sin(4 * np.pi * np.cumsum(hz(m + s * a * u)) / SR) for s in (-1, 1)); return x * np.minimum(1, t / .15) * np.clip((d + .8 - t) / .7, 0, 1) * .3
put("fx", bend(1.24, 64, 3.2), ab("measure", 1.0), .55, 0, .006); put("fx", bell(88, 2.0), ab("measure", 1.62), .16, .2)
put("fx", sweep(1.4, 700, 4500, 1.3, .8), ab("measure", 2.02), .16, .3, .010); put("fx", bend(.8, 67, 2.4), ab("measure", 2.75), .50, 0, .006); put("fx", bell(91, 2.0), ab("measure", 3.15), .16, -.2); [put("fx", click(2600 + 260 * i), ab("measure", 3.34 + i / 16), .60, -.5 + .2 * i) or put("fx", ping((76, 79, 83, 86, 88, 91)[i], .8), ab("measure", 3.34 + i / 16), .26, -.5 + .2 * i) for i in range(6)]
[put("fx", click(1900 + 140 * i), ab("measure", 4.5 + i / 16), .60, -.7 + .15 * i) or put("fx", ping((64, 66, 67, 69, 71, 74, 76, 78, 79, 83)[i - 1] + 12, .6), ab("measure", 4.5 + i / 16), .24, -.7 + .15 * i) for i in range(1, 11)]; put("fx", bell(91, 2.5), ab("measure", 5.3), .22, .4)
E = json.load(open(H + "/data/events.json"))
for i, (s, t) in enumerate(zip(PIER_S, PIER_T)): g = .92 * (1 if i < 3 else .80 if i < 7 else .62); p = float(np.clip((i % 3 - 1) * .25, -1, 1)); put("fx", boom(2.8, 33 + i * .7, 1.1), ab("build", t), g, p); put("fx", sweep(.42, 1500, 220, 1.4), ab("build", t) - .42, g * .30, p); put("fx", clank(190 + 14 * i, .7), ab("build", t) + .012, g * .32, p)
q0 = None
for e in sorted((e for e in E if e["layer"] == "deck"), key=lambda e: e["t"]):
    if q0 is None or e["t"] - q0 > .055: q0 = e["t"]; put("fx", clank(330 + 25 * rng.integers(0, 8), .45), ab("build", e["t"]), V(.13), rng.uniform(-.7, .4))
for l, st, mk, g in (("street", .05, lambda: clank(1500 + 120 * rng.integers(0, 9), .22), .075), ("cars", .045, lambda: tom(150 + 12 * rng.integers(0, 8), .16), .16), ("bld", .13, lambda: boom(.8, 55 + 4 * rng.integers(0, 6), .5), .15), ("tree", .06, lambda: sweep(.35, 2500, 7000, 1.0, .3), .12)):
    q0 = -9
    for e in sorted((e for e in E if e["layer"] == l), key=lambda e: e["t"]):
        if e["t"] - q0 > st: q0 = e["t"]; put("fx", mk(), ab("build", e["t"]), V(g, .2), rng.uniform(-.8, .8))
put("fx", sweep(4.2, 200, 6500, 1.1, .5), ab("colour", .76), .55, 0, .016); [put("fx", bell(m, 3.2), ab("colour", .80 + i / 8), .11, -.6 + .2 * i) for i, m in enumerate((79, 83, 86, 88, 91, 95))]; put("fx", boom(3.0, 36, .15), ab("colour", 1.0), .50)
import wall
last = 0
for f in range(int(2.2 * BAR)):                                                                                          # the wall: one click for every new row of pictures, the clock on the beat
    c = wall.count(f / BAR); c > last and put("fx", shutter(1.2 + .2 * np.sin(f)), ab("fix", f / BAR), .13 + .06 * min((c - last) / 20, 1), .6 * np.sin(f * 2.1), .003); last = c
J_ = json.load(open(H + "/data/seq.json")); [put("fx", click(1500 if q % 2 else 2100), ab("fix", q / 8), .50, .5) for q in range(48)]
for j, (_, b0, st, _z) in enumerate(wall.SEQ):
    for v in range(len(J_[j])): put("fx", shutter(1.0), ab("fix", b0 + v * st), .52, .25, .002); put("fx", ping((67, 69, 71, 74, 76, 79, 81, 83)[v] + 12, .5), ab("fix", b0 + v * st), .20, .3)
    v = len(J_[j]) - 1; put("fx", bell(91, 1.6), ab("fix", b0 + v * st), .10, .3)
for i in range(3):
    for u, g in ((.5, .8), (1.0, 1.0), (1.5, .7)): put("fx", sweep(.62, 500, 4500, 1.2, .5), ab("compare", 2 * i + u), .30 * g, 0, .010); u == 1.0 and [put("fx", bell(m, 1.8), ab("compare", 2 * i + u + .2), .09, .3 * k_ - .3) for k_, m in enumerate((86, 91))]
q = 0
for i, d in enumerate((72, 72, 72, 72, 96)): i and put("fx", sweep(.5, 400, 3000, 1.2, .6), ab("final", q / BAR) - .28, .13, .4 * (-1) ** i, .008); q += d
# the car chase: the synthetic stems of that film, cut like the picture
ST = {"05_launch": 192, "06_drift1": 240, "07_cross": 312, "09_posts": 420, "15_front": 768, "16_chaseair": 816, "20_escape": 1068}; G = dict(eng=.50, tyre=1.45, sir=.27, traf=.8, fx=.50, amb=.7); S = sum(np.load(M + "/chase/snd/%s.npy" % k, mmap_mode="r").astype(np.float32) * g for k, g in G.items())
def car(f_src, f_film, n, g=1.0): a = int(f_src / 24 * SR); m = int(n / 24 * SR) + 1200; x = np.array(S[a:a + m]); e = np.minimum(1, np.arange(m) / 500) * np.minimum(1, (m - np.arange(m)) / 1200); i = int(ab("drive", f_film / BAR) * SR); BUS["car"][i:i + m] += x * (e * g)[:, None]
import re; exec(re.search(r"^DR = \[.*?\]$", open(H + "/comp.py", encoding="utf-8").read(), re.M).group(0)); k = 0
for n, f0, m in DR:
    if n == "06_drift1": car(ST[n], k, 30); car(ST[n] + 31, k + 72, 12)
    else: car(ST[n] + f0, k, m)
    k += m
h0 = ab("drive", 66 / BAR); t = T(1.8); put("fx", boom(2.6, 30, .1), h0, .55); put("fx", np.sin(2 * np.pi * 55 * t) * np.exp(-t * .8) * np.minimum(1, t / .05), h0, .20); put("fx", sweep(.8, 500, 5500, 1.2, .5), h0 + (.40 * 42 - 4) / 24, .42, 0, .010); [put("fx", bell(m, 1.6), h0 + (.60 * 42) / 24 + .06 * i, .16, .2) for i, m in enumerate((86, 91))]; put("fx", sweep(.5, 400, 7000, 1.6), ab("drive", 2.25) - .5, .30)
for i in range(6): put("fx", click(1500 + 150 * i), ab("end", .25 + .125 * i), .55, -.3 + .1 * i); put("fx", ping((67, 71, 74, 76, 79, 83)[i] + 12, .7), ab("end", .25 + .125 * i), .18, -.3 + .1 * i)
put("fx", bell(91, 4.0), ab("end", 2.0), .16, .2); put("fx", bell(86, 4.0), ab("end", 2.0) + .02, .12, -.2)
# ------------------------------------------------ room, mix, master
def ir(sec, dark, seed): r = np.random.default_rng(seed); t = T(sec); x = r.normal(0, 1, (len(t), 2)) * np.exp(-6.9 * t / sec)[:, None]; x = .5 * sos(x, dark, "low", 1) + .5 * sos(x * np.exp(-3 * t / sec)[:, None], dark * 2.4, "low", 1); x = sos(x, 160, "high", 1); x[:int(.016 * SR)] *= np.linspace(0, 1, int(.016 * SR))[:, None] ** 2; return x / np.sqrt((x ** 2).sum(0))
IR = ir(2.6, 3400, 9); MX = dict(pad=(.62, .22), strings=(.78, .34), keys=(.92, .30), pluck=(.72, .22), lead=(.92, .32), bass=(.42, .0), kick=(.52, .03), drums=(.62, .13), fx=(.80, .26), amb=(.95, .0), car=(1.0, .06))
t = np.arange(NS) / SR; ph = np.full(NS, 9.0)
for n in ("cloud", "build", "colour", "fix", "compare", "final", "drive"): a, e = ab(n, 1 if n in ("build", "colour") else 0), ab(n, LEN[n]); q = (t >= a) & (t < e); ph[q] = t[q] % BT
q = (t >= h0) & (t < ab("drive", 2.25)); ph[q] = 9; duck = 1 - .36 * np.exp(-ph / .12)
fxg = np.ones(NS)                                                                                                       # level of the effects by chapter, gliding over 0.1 s
for n, g in dict(title=1.25, photos=1.55, cloud=1.7, measure=1.15, build=.95, colour=1.35, fix=1.9, compare=1.9, final=1.3, drive=1.25, end=1.25).items(): fxg[(t >= ab(n, 0) - .15) & (t < ab(n, LEN[n]) - .15)] = g
fxg = fftconvolve(np.pad(fxg, 2400, "edge"), np.hanning(4801) / np.hanning(4801).sum(), "valid"); BUS["fx"] *= fxg[:, None].astype(np.float32)
cd = np.sqrt(sosfilt(butter(1, 5 / (SR / 2), output="sos"), (BUS["car"].astype(np.float64) ** 2).mean(1)).clip(0)); cd = 1 / (1 + (cd / .30) ** 2 * .35)
def bus(k):
    d, w = MX[k]; x = BUS[k].astype(np.float64); x = x * duck[:, None] if k in ("pad", "bass", "strings", "pluck") else x; x = x * cd[:, None] if k not in ("car", "fx") else x; return d * x + (w * np.stack([fftconvolve(x[:, c], IR[:, c])[:NS] for c in (0, 1)], 1) if w else 0)
with ThreadPoolExecutor(5) as ex: Y = dict(zip(MX, ex.map(bus, MX)))
n = int(DUR * SR); m = sum(Y.values()); m = sos(m, 30, "high")[:n]; m = m - .28 * sos(m, 95, "low", 1) + .40 * sos(m, 1800, "high", 1) + .35 * sos(m, 5000, "high", 1); LV = {}
cut = (t[:n] >= h0) & (t[:n] < ab("drive", 2.25)); z = sos(m, 900, "low"); k_ = np.clip(np.minimum((t[:n] - h0) / .04, (ab("drive", 2.25) - t[:n]) / .25), 0, 1)[:, None] * .0; m = m * (1 - k_) + z * k_
m *= np.minimum(1, (DUR - t[:n]) / 1.6)[:, None] ** 1.3; m *= np.minimum(1, t[:n] / .5)[:, None]
w5 = int(.05 * SR); env = np.sqrt(fftconvolve((m ** 2).mean(1), np.ones(w5) / w5, "same").clip(0) + 1e-12); ref = np.percentile(env, 82); g = np.minimum(1, (ref / env) ** .40); h = np.hanning(4801); g = fftconvolve(g, h / h.sum(), "same"); m *= g[:, None]; m *= float(os.environ.get("GAIN", .41)) / np.percentile(np.abs(m), 99); m = np.tanh(m * 1.05) / 1.05
from scipy.signal import resample_poly
m = sos(m, 17000, "low", 4)
for _ in range(2):                                                                                                        # limiter on the true peak (four times oversampled)
    p4 = np.abs(np.stack([resample_poly(m[:, c], 4, 1) for c in (0, 1)], 1)).max(1).reshape(-1, 4).max(1); g = np.minimum(1, .70 / np.maximum(maximum_filter1d(p4, 721), 1e-9)); h = np.hanning(481); m *= fftconvolve(np.pad(g, 240, "edge"), h / h.sum(), "valid")[:, None]
with wave.open(H + "/snd/mix.wav", "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((np.clip(m, -1, 1) * 32767).astype("<i2").tobytes())
db = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
for n_, k in SC: q = slice(int(ab(n_, 0) * SR), int(ab(n_, k) * SR)); LV[n_] = dict(mix=round(db(m[q]), 1), **{s: round(db(Y[s][q]), 1) for s in Y}); print("%-8s mix %6.1f | " % (n_, LV[n_]["mix"]) + " ".join("%s %.0f" % (s, LV[n_][s]) for s in Y))
json.dump(LV, open(H + "/snd/levels.json", "w")); print("peak %.2f" % np.abs(m).max(), "%.1f s" % (len(m) / SR))
