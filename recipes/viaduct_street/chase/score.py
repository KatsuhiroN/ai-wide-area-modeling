"""Music of the chase, synthesised (no samples): 120 bpm, D minor, 105 beats, written to the cuts of shots.py.   -> chase/snd/music.npy"""
import numpy as np, sys; from scipy.signal import butter, sosfilt, fftconvolve
SR = 48000; B = .5; DUR = 52.5; N = int((DUR + 3) * SR); rng = np.random.default_rng(21); hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)
lp = lambda x, f, o=2: sosfilt(butter(o, min(f, SR * .45) / (SR / 2), "low", output="sos"), x, axis=0); hp = lambda x, f, o=2: sosfilt(butter(o, f / (SR / 2), "high", output="sos"), x, axis=0); bp = lambda x, a, b, o=2: sosfilt(butter(o, [a / (SR / 2), min(b, SR * .45) / (SR / 2)], "band", output="sos"), x, axis=0)
Z = lambda: np.zeros((N, 2)); DR, BS, ST, BR, PD, FX = Z(), Z(), Z(), Z(), Z(), Z()
def add(buf, x, t, g=1.0, pan=0.0):
    i = int(t * SR); m = min(len(x), N - i); a = (pan + 1) * np.pi / 4
    if m > 0: buf[i:i + m, 0] += x[:m] * g * np.cos(a) * 1.414; buf[i:i + m, 1] += x[:m] * g * np.sin(a) * 1.414
def saw(f, n, det=0.0): t = np.arange(n) / SR; return 2 * ((f * 2 ** (det / 1200) * t + rng.random()) % 1.0) - 1
def tt(d): return np.arange(int(d * SR)) / SR
def taiko(f=62, d=.9, k=1.0): t = tt(d); return np.tanh(1.7 * (np.sin(2 * np.pi * np.cumsum(f * (1 + 1.3 * np.exp(-t * 34))) / SR) * np.exp(-t * 5.2) + bp(rng.normal(0, 1, len(t)), 200, 1300) * np.exp(-t * 34) * .55 * k)) * .8
def kick(): t = tt(.36); return np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(46 + 150 * np.exp(-t * 36)) / SR) * np.exp(-t * 9)) * .9 + hp(rng.normal(0, 1, len(t)), 3000) * np.exp(-t * 180) * .12
def snare(): t = tt(.34); z = rng.normal(0, 1, len(t)); return bp(z, 900, 8000) * np.exp(-t * 17) * .55 + np.sin(2 * np.pi * 186 * t) * np.exp(-t * 26) * .5
def hat(d=.05): t = tt(d * 3); return hp(rng.normal(0, 1, len(t)), 7800) * np.exp(-t / d * 1.6) * .16
def tick(): t = tt(.05); return bp(rng.normal(0, 1, len(t)), 2400, 5200) * np.exp(-t * 130) * .5 + np.sin(2 * np.pi * 1850 * t) * np.exp(-t * 150) * .2
def boom(d=3.2, f=34): t = tt(d); return np.sin(2 * np.pi * np.cumsum(f * (1 + 1.6 * np.exp(-t * 7))) / SR) * np.exp(-t * 1.5) + lp(rng.normal(0, 1, len(t)), 240) * np.exp(-t * 5) * 1.4
def spic(m, d=.13, br=2600): n = int((d + .10) * SR); t = np.arange(n) / SR; x = sum(saw(hz(m), n, c) for c in (-11, -3, 4, 12)) / 4; e = np.minimum(1, t / .006) * np.exp(-np.maximum(t - d * .5, 0) * 26); return lp(x * e, br)
def bass(m, d=.20): n = int((d + .05) * SR); t = np.arange(n) / SR; x = np.tanh(2.6 * (saw(hz(m), n, -6) + saw(hz(m), n, 7)) * .5) * .6 + np.sin(2 * np.pi * hz(m) * t) * .7; return lp(x, 900) * np.minimum(1, t / .004) * np.exp(-np.maximum(t - d * .7, 0) * 30)
def braam(ms, d=2.6):
    n = int(d * SR); t = np.arange(n) / SR; x = sum(saw(hz(m), n, c) * g for m, g in ms for c in (-14, -5, 5, 13)); e = np.minimum(1, t / .05) * np.exp(-np.maximum(t - .45, 0) * 1.7); a = lp(x, 420); b = bp(x, 400, 2100); return np.tanh((a * .55 + b * e * .55) * e * .75) * .9
def brass(m, d): n = int((d + .25) * SR); t = np.arange(n) / SR; vb = 1 + .0035 * np.sin(2 * np.pi * 5.2 * t) * np.minimum(1, t / .5); ph = np.cumsum(hz(m) * vb) / SR; x = sum(2 * ((ph * 2 ** (c / 1200) + rng.random()) % 1.0) - 1 for c in (-7, 0, 6)) / 3; e = np.minimum(1, t / .06) * np.clip((d + .2 - t) / .2, 0, 1); return (lp(x, 900) * (1 - .5 * e) + lp(x, 2600) * .7 * e) * e
def pad(ms, d, fc=1100, a=.5):
    n = int(d * SR); t = np.arange(n) / SR; x = sum(saw(hz(m), n, c) for m in ms for c in (-9, -2, 5, 11)) / len(ms) / 2; e = np.minimum(1, t / a) * np.clip((d - t) / .6, 0, 1); return lp(x * e, fc)
def riser(d, f0=300, f1=7000): n = int(d * SR); u = np.arange(n) / n; z = rng.normal(0, 1, n); x = sum(bp(z, f0 * (f1 / f0) ** (k / 6), f0 * (f1 / f0) ** ((k + 1) / 6)) * np.exp(-((u * 6 - k - .3) / 1.3) ** 2) for k in range(6)); s = np.sin(2 * np.pi * np.cumsum(180 * 2 ** (u * 2.6)) / SR) * .25; return (x + s) * u ** 1.8
Dm, Bb, F, Cc, Gm, A = [50, 57, 62, 65], [46, 53, 58, 62], [41, 48, 57, 60], [48, 55, 60, 64], [43, 50, 58, 62], [45, 52, 57, 61]; ROOT = lambda c: c[0] - 12 if c[0] > 45 else c[0]
# ---- 0-10 s: drone, clock, heart beat
t = tt(10.2); add(PD, np.sin(2 * np.pi * hz(26) * t) * .5 * np.minimum(1, t / 2.5) + lp(saw(hz(38), len(t), 3) + saw(hz(38), len(t), -4), 230) * np.minimum(1, t / 3) * .30 * (1 + .25 * np.sin(2 * np.pi * .25 * t)), 0, .8); add(PD, pad([62, 65, 69], 6.4, 900, 2.0), 0.2, .10, -.3); add(PD, pad([62, 64, 69], 4.2, 1300, 1.0), 5.9, .13, .3)
for k in range(0, 20): add(FX, boom(1.4, 40) * .35 if k % 4 == 0 else np.zeros(9), k * B, .8)
for k in range(16, 40): add(FX, tick(), k * B / 2, .28 + .28 * (k - 16) / 24, .5 * (-1) ** k)
for k in range(12, 20):
    for j in range(4): add(ST, spic(38 + (12 if j == 2 else 0), .10, 700 + 130 * (k - 12)), k * B + j * B / 4, .30 + .03 * (k - 12), .25 * (-1) ** j)
add(BR, braam([(26, 1), (38, .8), (45, .4)], 2.4), 6.0, .55); add(FX, riser(3.0), 7.0, .42); [add(DR, snare(), 8 + 2 * (1 - (1 - k / 14) ** 1.35) if 0 else 8.0 + k * .125, .10 + .035 * k) for k in range(8, 16)]; [add(DR, taiko(70), 8.0 + k * .5, .5 + .1 * k) for k in range(4)]
# ---- the driving part
def drive(b0, b1, prog, lvl=1.0, hi=False, dense=True):
    for b in range(b0, b1):
        c = prog[((b - b0) // 4) % len(prog)]; r = ROOT(c); t0 = b * B; q = (b - b0) % 4
        for j, s in enumerate((0, 0, 12, 0)): add(BS, bass(r - 12 + 12 + (s if (b + j) % 3 else 0) - 0, .11), t0 + j * B / 4, .50 * lvl)
        for j in range(4): m = [c[2], c[3], c[2] + 12 if hi else c[1], c[3]][(j + q) % 4]; add(ST, spic(m, .10, 3400 if hi else 2500), t0 + j * B / 4, .33 * lvl, .55 * (-1) ** j); add(ST, spic(m - 12, .10, 1700), t0 + j * B / 4, .26 * lvl, -.4 * (-1) ** j)
        add(DR, kick(), t0, .95 * lvl); add(DR, hat(), t0 + B / 2, .9 * lvl, .3); [add(DR, hat(.03), t0 + j * B / 4, .5 * lvl, -.3) for j in (1, 3)]
        if q in (1, 3): add(DR, snare(), t0, .62 * lvl, -.05)
        if dense: [add(DR, taiko(f, .7), t0 + o * B, g * lvl, p) for o, f, g, p in {0: ((0, 58, .8, 0), (.75, 78, .45, .3)), 1: ((.5, 78, .5, .35),), 2: ((0, 66, .6, -.3), (.5, 88, .4, .4), (.75, 88, .45, .4)), 3: ((.25, 78, .45, -.3), (.5, 70, .55, 0), (.75, 62, .6, 0))}[q]]
drive(20, 55, [Dm, Dm, Bb, Cc], .92)
for b in (20, 30, 38, 46): add(BR, braam([(26, 1), (38, 1), (45, .6), (50, .4)], 2.4), b * B, .62); add(FX, boom(2.4), b * B, .55)
for b, m, d in ((28, 62, 1.5), (29.5, 65, .5), (30, 64, 2), (32, 62, 1), (33, 60, 1), (34, 57, 2), (36, 58, 1.5), (37.5, 62, .5), (38, 65, 2), (40, 67, 1), (41, 65, 1), (42, 64, 1.5), (43.5, 60, .5), (44, 62, 2), (46, 69, 2), (48, 67, 1), (49, 65, 1), (50, 64, 2), (52, 65, 1), (53, 67, 1), (54, 69, 1)): add(BR, brass(m, d * B), b * B, .17, -.15); add(BR, brass(m - 12, d * B), b * B, .15, .2)
add(FX, riser(2.5), 25.0, .34)
# ---- 27.5 s: the patrol car spins, time stretches
add(FX, boom(4.4, 30), 27.5, 1.0); add(BR, braam([(22, 1), (34, 1), (41, .5)], 3.6), 27.5, .62)
add(PD, pad([46, 53, 58, 62, 69], 2.6, 1500, .3), 27.6, .34); add(PD, pad([48, 55, 60, 64, 67], 2.4, 2100, .3), 29.9, .36); [add(FX, boom(1.0, 44), 28.5 + k, .42) for k in range(4)]; [add(ST, spic([74, 69, 65, 69][k % 4], .16, 2200), 28.0 + k * B / 2, .14 + .012 * k, .6 * (-1) ** k) for k in range(16)]; add(FX, riser(2.6), 29.4, .46); [add(DR, snare(), 31.0 + k * .125, .16 + .05 * k) for k in range(8)]
# ---- 32 s: again at full speed, one step up
add(FX, boom(2.6), 32.0, .8); drive(64, 73, [Gm, Bb, A], 1.0, True)
for b, m, d in ((64, 70, 1.5), (65.5, 69, .5), (66, 67, 2), (68, 70, 1), (69, 74, 1), (70, 72, 2), (72, 73, 1)): add(BR, brass(m, d * B), b * B, .21, -.1); add(BR, brass(m - 12, d * B), b * B, .18, .2)
# ---- 36.5 s: the lorry - only the clock.  37.5 s: slow drift, half time
add(FX, boom(1.6, 38), 36.5, .7); [add(FX, tick(), 36.5 + k * .125, .5) for k in range(8)]; add(FX, riser(1.0, 500), 36.5, .42)
for k, (c, top) in enumerate(((Bb, [65, 70, 74]), (Cc, [67, 72, 76]), (Dm, [69, 74, 77]))): t0 = 37.5 + k * 1.5; add(PD, pad(c + top, 1.9, 2600, .12), t0, .50); add(BR, braam([(ROOT(c) - 12 if ROOT(c) > 34 else ROOT(c), 1), (ROOT(c), .9), (ROOT(c) + 7, .5)], 1.8), t0, .52); add(FX, boom(2.0, 34), t0, .8); [add(DR, taiko(f, 1.0, 1.3), t0 + o, g, p) for o, f, g, p in ((0, 52, 1.1, 0), (.5, 70, .6, .3), (.75, 58, .9, -.2), (1.0, 78, .55, .4), (1.25, 66, .75, -.3))]
for t0, m, d in ((37.5, 74, .75), (38.25, 77, .75), (39.0, 76, .75), (39.75, 72, .75), (40.5, 77, .5), (41.0, 79, .5), (41.5, 81, .55)): add(BR, brass(m, d), t0, .24, -.1); add(BR, brass(m - 12, d), t0, .20, .15)
# ---- 42 s: tyres lock, build; 44.5 s: into the sun; 47.5 s: last chord
add(FX, boom(2.0), 42.0, .7); [add(DR, taiko(60 + 3 * k, .6), 42.0 + k * .25, .5 + .05 * k) for k in range(8)]; [add(ST, spic(m, .10, 2600), 42.0 + k * .125, .34, .5 * (-1) ** k) for k, m in enumerate([57, 61, 64, 57, 61, 64, 69, 64, 57, 61, 64, 69, 73, 69, 64, 61, 69, 73, 76, 73])]; [add(DR, snare(), 43.5 + k * .0625, .10 + .035 * k) for k in range(16)]; add(FX, riser(2.4), 42.1, .5)
add(FX, boom(3.0), 44.5, 1.0); drive(89, 95, [Dm, F], 1.0, True); add(PD, pad([50, 57, 62, 65, 69, 74], 3.2, 3000, .05), 44.5, .42); [(add(BR, brass(m, d * B), b * B, .26, -.1), add(BR, brass(m - 12, d * B), b * B, .22, .15)) for b, m, d in ((89, 74, 1.5), (90.5, 77, .5), (91, 81, 1.5), (92.5, 79, .5), (93, 77, 1), (94, 76, 1))]
add(FX, boom(5.5, 32), 47.5, 1.1); add(BR, braam([(26, 1), (38, 1), (45, .7), (50, .6), (53, .4)], 5.0), 47.5, .72); add(PD, pad([38, 50, 57, 62, 65, 69], 7.0, 1200, .1), 47.5, .40); [add(PD, (lambda t: (np.sin(2 * np.pi * hz(m) * t) + .4 * np.sin(4 * np.pi * hz(m) * t)) * np.exp(-t * 1.5) * np.minimum(1, t / .004))(tt(3.5)), 48.5 + o, .15, p) for o, m, p in ((0, 74, -.2), (.5, 77, .2), (1.0, 76, -.1), (1.75, 69, .1), (3.0, 62, 0))]
n = int(2.6 * SR); ir = rng.normal(0, 1, (n, 2)) * np.exp(-np.arange(n) / SR * 2.7)[:, None]; ir = bp(ir, 220, 7000) * .010; wet = lambda x: np.stack([fftconvolve(x[:, c], ir[:, c])[:N] for c in (0, 1)], 1)
tm = np.arange(N) / SR; phase = np.where((tm >= 10) & (tm < 27.5) | (tm >= 32) & (tm < 36.5) | (tm >= 44.5) & (tm < 47.5), tm % B, 9.0); duck = 1 - .42 * np.exp(-phase / .11); X = DR * .74 + wet(DR) * .40 + (BS * .60 + (ST + wet(ST) * .8) * 1.75 + (BR + wet(BR) * .9) * 1.25) * duck[:, None] + (PD + wet(PD) * .8) * duck[:, None] + FX * .8 + wet(FX) * .25
X = hp(X, 28); X = X + bp(X, 500, 2600) * .9 + hp(X, 3000) * 1.1 - lp(X, 90) * .30; X *= np.clip((DUR + 1.4 - tm) / 2.6, 0, 1)[:, None] ** 1.3; ref = np.sqrt((X[int(12 * SR):int(27 * SR)] ** 2).mean()); X = np.tanh(X / ref * .20) ; np.save("chase/snd/music.npy", X.astype(np.float32)); db = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
print("music rms dB per section:", " ".join("%g-%g %.1f" % (a, b, db(X[int(a * SR):int(b * SR)])) for a, b in ((0, 4), (4, 8), (8, 10), (10, 19), (19, 27.5), (27.5, 32), (32, 36.5), (36.5, 37.5), (37.5, 42), (42, 44.5), (44.5, 47.5), (47.5, 52.5)))); f = np.abs(np.fft.rfft(X[int(12 * SR):int(27 * SR)].mean(1))) ** 2; fr = np.fft.rfftfreq(15 * SR, 1 / SR); print("bands %", " ".join("%d-%d: %.0f" % (a, b, 100 * f[(fr >= a) & (fr < b)].sum() / f.sum()) for a, b in ((20, 80), (80, 250), (250, 1000), (1000, 4000), (4000, 16000))))
