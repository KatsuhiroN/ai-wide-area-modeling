"""python music.py out.wav   the music of the film, synthesised with numpy (no samples, own tune: the school song of the first viewer), written along timeline.py.
ruin: drone, wind, bits of the tune on an out-of-tune piano / measuring: piano pattern and wood blocks / clock back: the tune comes together /
memory: reed organ, piano, strings, bell, bush warbler / the lesson fades: the organ sinks into the wind / today: strings and piano come to rest"""
import os, sys, wave, numpy as np, timeline as TL
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "model", "web", "make_bgm.py"), encoding="utf-8").read(); src = src[:src.index("def render(")].replace("__file__", "'x.py'"); exec(src, globals())      # instruments and tune (only read)
N = int((TL.TOTAL + 1.0) * SR); S = TL.T; rng = np.random.default_rng(12); BUS = {k: np.zeros((4, N)) for k in ("ruin", "make", "mem", "fx")}
def add(bus, sig, t, g=1.0, pan=0.0, wet=.3):
    i = int(t * SR)
    if i >= N or i < 0: return
    n = min(len(sig), N - i); a, b = g * np.cos((pan + 1) * np.pi / 4), g * np.sin((pan + 1) * np.pi / 4); B = BUS[bus]; s = sig[:n]; B[0, i:i + n] += s * a; B[1, i:i + n] += s * b; B[2, i:i + n] += s * a * wet; B[3, i:i + n] += s * b * wet
j = lambda a=.006: rng.uniform(-a, a)
def bell(f=1046.5, d=4.5): t = T(d); return sum(a * np.sin(2 * np.pi * f * r * t + p) * np.exp(-t * k) for r, k, a, p in ((.5, .8, .35, 0), (1, 1.1, 1, 0), (1.007, 1.3, .6, 1), (2.03, 2.3, .55, 0), (2.94, 3.6, .40, .5), (4.32, 6, .25, 0), (5.9, 11, .15, 0))) * (1 - np.exp(-t * 1500))
def wood(f=900, d=.16): t = T(d); return (np.sin(2 * np.pi * f * t) * np.exp(-t * 55) + .5 * np.sin(2 * np.pi * f * 2.42 * t) * np.exp(-t * 90) + .25 * lp(rng.standard_normal(len(t)), 5000) * np.exp(-t * 160))
def pluck(m, d=1.6): t = T(d); f = hz(m); return sum(np.sin(2 * np.pi * f * k * t) / k ** 1.6 * np.exp(-t * (2.4 + 1.3 * k)) for k in range(1, 9)) * (1 - np.exp(-t * 500))
def warbler():
    """bush warbler: one long whistle that swells, then ho-ke-kyo"""
    P = [(0, 1.0, 1420, 1430, .55, 1), (1.02, .10, 2050, 2350, .8, 0), (1.14, .12, 3500, 2700, 1.0, 0), (1.28, .24, 3150, 1950, .9, 0)]; o = np.zeros(int(1.7 * SR))
    for t0, d, f0, f1, a, sw in P: t = T(d); f = f0 + (f1 - f0) * (t / d); e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** .5 if not sw else np.clip(t / d, 0, 1) ** 1.5 * np.minimum(1, (d - t) / .04); i = int(t0 * SR); o[i:i + len(t)] += a * e * np.sin(2 * np.pi * np.cumsum(f) / SR)
    return o
def ah(m, d, v=7):
    """a small group of children far away on 'a': many voices a little apart, formants of a child"""
    t = T(d); s = np.zeros(len(t))
    for k in range(v): f = hz(m + rng.normal(0, .10)) * (1 + .005 * np.sin(2 * np.pi * rng.uniform(4.6, 5.8) * t + rng.uniform(0, 6))); ph = 2 * np.pi * np.cumsum(f) / SR + rng.uniform(0, 6); s += sum(np.sin(h * ph) / h * (np.exp(-((h * hz(m) - 950) / 330) ** 2) + .8 * np.exp(-((h * hz(m) - 1500) / 300) ** 2) + .30 * np.exp(-((h * hz(m) - 3600) / 700) ** 2) + .10) for h in range(1, 9))
    return s / v * np.minimum(1, t / .16) * np.minimum(1, (d - t) / .22)
MJ = {b: v for b, v in enumerate(MAJ)}; MN = {b: v for b, v in enumerate(MIN)}
def tune(bars):
    for o, m, d in MEL:
        if bars[0] <= o / 4 < bars[1]: yield (o - bars[0] * 4) * BEAT, m, d * BEAT
def ruinbars(t0, n, first=0, low=True, frag=True, g=1.0):
    for q in range(n):
        _, bass, ch = MIN[(first + q) % 16]; t = t0 + q * BAR; p = strings([bass + 12, bass + 19] + ([ch[1]] if q % 4 == 3 else []), BAR + 2.4, 600, 2.2); add("ruin", p, t, .17 * g, -.15, .6); add("ruin", np.roll(p, 260), t, .17 * g, .15, .6)
        if low and q % 2 == 0: add("ruin", piano(bass + 12, 6.0, .4, .006, .004), t + j(.02), .50 * g, -.1, .7)
    if frag:
        for i in KEEP:
            o, m, d = MEL[i]; b = o / 4 - first
            if 0 <= b < n: late = .10 + rng.uniform(0, .12); add("ruin", piano(m + 12, max(d * BEAT + 3, 4.5), .42, .008, .006), t0 + b * BAR + late, .62 * g, .15, .85); d >= 2 and add("ruin", musicbox(m + 24, 4.5), t0 + b * BAR + late + BEAT / 2, .05 * g, -.35, 1.0)
# --- today -------------------------------------------------------------------------------------------------------------------------------
w = np.tile(wind(26.0), 9)[:N]; env = np.interp(np.arange(N) / SR, [0, 3, S["title"] - 1, S["title"] + 2, S["G1_survey"], S["R8_class"] + 6, S["R8_class"] + 11, S["Z_aerial"] + 8, S["credits"] + 3, TL.TOTAL], [0, 1, 1, .25, 0, 0, 1, .8, .25, 0]); BUS["fx"][0] += w * env * .055; BUS["fx"][1] += np.roll(w, 3 * SR) * env * .055
ruinbars(BAR, 12, 0); add("fx", warbler(), 6.2, .030, .6, 1.4); add("fx", warbler(), S["C_corridor"] + 5.6, .020, -.6, 1.6)
t0 = TL.FLASH[0] + .05                                                       # the moment of memory: one breath of the organ
for o, m, d in ((0, 64, .8), (.8, 67, .8), (1.6, 69, 1.4)): add("mem", organ([m + 12], d, 2200), t0 + o, .34, .1, 1.1)
add("mem", organ([48, 55, 60, 64], 3.0, 1300), t0, .34, -.1, 1.0)
# --- title -------------------------------------------------------------------------------------------------------------------------------
t0 = S["title"] + .4
for o, m, d in tune((0, 2)): add("make", piano(m + 12, 4.5, .5), t0 + o * .92, .55, -.05, .8)
add("make", strings([48, 55, 64], 8.5, 800, 2.8), t0, .22, 0, .7); add("make", piano(36 + 12, 6, .4), t0, .5, 0, .6)
# --- measuring: pattern in eighths ------------------------------------------------------------------------------------------------------------
PRO = [(33, (57, 60, 64)), (29, (57, 60, 65)), (36, (55, 60, 64)), (31, (55, 59, 62))]; t0 = S["G1_survey"]; nb = int(round((S["H_corridor"] - t0) / BAR))
for q in range(nb):
    bass, ch = PRO[q % 4] if q < nb - 1 else (31, (55, 59, 65)); t = t0 + q * BAR; lv = .55 + .45 * min(1, q / 4)
    for e, k in enumerate((0, 1, 2, 1, 0, 1, 2, 1)): add("make", piano(ch[k] + 12, 1.5, .34 + .08 * (e % 4 == 0)), t + e * BEAT / 2 + j(.004), .42 * lv, .22 - .12 * k, .35)
    add("make", pluck(bass + 12), t, .34 * lv, -.1, .2); add("make", pluck(bass + 19), t + 2 * BEAT, .22 * lv, -.1, .2)
    if q >= 2: p = strings([bass + 24, ch[1], ch[2]], BAR + 1.0, 900, 1.2); add("make", p, t, .10 * lv, -.3, .6); add("make", np.roll(p, 300), t, .10 * lv, .3, .6)
    if q >= 2: [add("make", wood(f), t + b * BEAT + j(.004), .055, pn, .35) for b, f, pn in ((1, 820, .45), (2.5, 1020, -.4), (3, 820, .45))]
    if q >= 5 and q % 2 == 1: [add("make", musicbox(m, 3.0), t + b * BEAT, .045, -.4, .9) for b, m in ((0, ch[2] + 24), (1.5, ch[1] + 24), (2.5, ch[2] + 24))]
# --- the clock goes back: ticking, then the tune comes together --------------------------------------------------------------------------------
t0 = S["H_corridor"]
for q in range(int(round((S["H_cloth"] - t0) / BEAT))): add("make", wood(1650 if q % 2 else 1420, .1), t0 + q * BEAT, .050, .25 if q % 2 else -.25, .3)
nb = 8
for q in range(nb):
    _, bass, ch = MJ[q]; t = t0 + q * BAR
    for e, k in enumerate((0, 1, 2, 1, 0, 1, 2, 1)): add("make", piano(ch[k] + 12, 1.6, .32), t + e * BEAT / 2 + j(.004), .34, .22 - .12 * k, .4)
    add("make", pluck(bass + 12), t, .34, -.1, .2); p = strings([bass + 24, ch[1], ch[2]], BAR + 1.0, 1000, 1.0); add("make", p, t, .08 + .010 * q, -.3, .6); add("make", np.roll(p, 300), t, .08 + .010 * q, .3, .6)
for o, m, d in tune((2, 8)): add("make", piano(m + 12, max(d + 1, 1.8), .52), t0 + 2 * BAR + o + j(), .50, 0, .5)
t = S["R1_gate"] - 1.4; add("make", strings([60, 67, 72, 76], 4.2, 1600, 1.6), t, .20, 0, 1.0)
# --- a morning in spring -------------------------------------------------------------------------------------------------------------------------
def school(t0, bars, org=.5, pno=.42, bed=1.0, st=0.0, ch_=0.0, off=0, bus="mem"):
    for q in range(bars[0], bars[1]):
        _, bass, ch = MJ[q % 16]; t = t0 + (q - bars[0]) * BAR + off
        add(bus, organ(ch, BAR - .05, 1500), t, .46 * bed, -.2, .4); add(bus, sub(bass + 12, BEAT * 1.8), t, .28 * bed, 0, .05); add(bus, sub(bass + 12, BEAT * 1.6), t + 2 * BEAT, .18 * bed, 0, .05)
        for e, k in enumerate((0, 1, 2, 1)): add(bus, piano(ch[k] + 12, 2.2, .3), t + (e + .5) * BEAT + j(), .28 * bed, .25, .4)
        if st: p = strings([bass + 24, ch[0], ch[2]], BAR + 1.0, 1100, 1.0); add(bus, p, t, st, -.35, .6); add(bus, np.roll(p, 300), t, st, .35, .6)
    for o, m, d in tune(bars):
        if org: add(bus, organ([m + 12], d - .04, 2300), t0 + o + off, org, .1, .45)
        if pno: add(bus, piano(m + 12, max(d + 1, 1.8), .5), t0 + o + off + j(), pno, -.1, .45)
        if ch_: add(bus, lp(ah(m + 12, d + .10), 3800), t0 + o + off + .02, ch_, -.35, 1.0)
t0 = S["R1_gate"]; school(t0, (0, 3), .40, .42, .85, .06)
add("fx", warbler(), t0 + 4.6, .055, .5, 1.2); add("fx", warbler(), S["R2_front"] - .4 + 7.8, .030, -.5, 1.6)
t1 = S["R2_front"]; [add("fx", bell(), t1 + 1.0 + k * BEAT, .085 * (1, .8, 1, .8, .9)[k], .15, .9) for k in range(5)]; school(t1, (3, 5), 0, .34, .55, .05)
school(S["R3_corridor"], (5, 7), .34, .30, .60, .05, .10)
school(S["R4_back"], (8, 11), .55, .45, 1.0, .10); school(S["R5_faces"], (11, 13), .52, .42, .95, .10)
t = S["R5_faces"] + 2 * BAR; add("mem", organ([55, 59, 62], BAR / 2, 1500), t, .4, -.2, .4); add("mem", piano(74 + 12 - 12, 2.2, .45), t, .4, 0, .5)
t0 = S["R6_hands"]                                                           # hands up: plucked, light
for q in range(5):
    bass, ch = [(36, (60, 64, 67)), (36, (60, 64, 67)), (29, (60, 65, 69)), (29, (60, 65, 69)), (31, (59, 62, 67))][q]; t = t0 + q * BAR / 2; add("mem", pluck(bass + 12), t, .40, -.1, .25)
    for e, k in enumerate((0, 2, 1, 2)): add("mem", pluck(ch[k] + 12, 1.0), t + e * BEAT / 2 + j(.004), .26, .3 - .3 * k, .4)
    add("mem", musicbox(ch[(q * 2) % 3] + 24, 2.5), t + BEAT, .05, -.3, .9)
for o, m, d in ((0, 76, .8), (.83, 79, .8), (1.67, 81, .8), (2.5, 79, .8), (3.33, 77, 1.6), (5.0, 81, 1.2), (6.67, 79, 1.5)): add("mem", piano(m, d + 1.2, .5), t0 + o + j(), .42, 0, .5)
t0 = S["R7_organ"]                                                           # singing lesson: the organ alone, the children softly with it
for q in range(2): add("mem", organ(MJ[14 + q][2], BAR - .05, 1500), t0 + q * BAR, .40, -.25, .35)
add("mem", organ([48, 55, 60], BAR / 2, 1400), t0 + 2 * BAR, .36, -.25, .4)
for o, m, d in ((0, 76, 1), (1, 79, 1), (2, 84, 2), (4, 81, 1), (5, 84, 1), (6, 79, 2), (8, 76, 1), (9, 74, 1)): add("mem", organ([m], d * BEAT - .04, 2400), t0 + o * BEAT, .60, -.15, .4); add("mem", lp(ah(m, d * BEAT + .1), 4200), t0 + o * BEAT + .03, .34, .25, .9)
t0 = S["R8_class"]; school(t0, (6, 8), .46, .44, .9, .10); add("mem", organ([48, 55, 60, 64], 5.5, 1300), t0 + 2 * BAR, .36, -.1, .9)
ruinbars(t0 + 2 * BAR, 3, 8, True, False, .9)
for o, m, d in ((0.0, 76, 4.5), (1.1, 74, 4.5), (2.5, 72, 6.0)): add("ruin", piano(m, d, .42, .008, .006), t0 + 2.35 * BAR + o, .60, .15, .9)
# --- now --------------------------------------------------------------------------------------------------------------------------------------------
t0 = S["Z_aerial"]
for q, (bass, ch) in enumerate([(33, (57, 60, 64)), (29, (57, 60, 65)), (31, (55, 59, 62)), (36, (55, 60, 64)), (29, (57, 60, 65)), (36, (55, 60, 64))]):
    t = t0 + q * BAR; g = 1.0 if q < 4 else .8; p = strings([bass + 12, bass + 19, bass + 24, ch[1], ch[2]], BAR + (1.4 if q < 5 else 3.0), 1000, 1.2); add("make", p, t, .24 * g, -.3, .7); add("make", np.roll(p, 280), t, .24 * g, .3, .7); add("make", piano(bass + 12, 4.5, .45), t, .50 * g, -.1, .5)
    for e, k in enumerate((0, 1, 2, 1)): add("make", piano(ch[k] + 12, 2.4, .32), t + (e + .5) * BEAT + j(), .30 * g, .2, .5)
for o, m, d in ((0, 76, 1), (1, 79, 1), (2, 81, 2), (4, 81, 1), (5, 84, 1), (6, 81, 2), (8, 79, 1), (9, 81, 1), (10, 86, 2), (12, 84, 3), (16, 81, 1), (17, 77, 1), (18, 76, 1), (19, 74, 1), (20, 72, 4)): add("make", piano(m, max(d * BEAT + 1.4, 2.2) + (3 if o == 20 else 0), .52), t0 + o * BEAT + j(.01), .56, 0, .6)
add("fx", warbler(), S["credits"] + 4.6, .022, .5, 1.6); add("make", musicbox(84, 6), t0 + 21 * BEAT, .05, -.2, 1.0)
# --- busses, room, level -------------------------------------------------------------------------------------------------------------------------------
tt = np.arange(N) / SR; A = lambda *p: np.interp(tt, [q[0] for q in p], [q[1] for q in p]); f0, fl = TL.FLASH
BUS["ruin"] *= A((0, 1), (f0 - .2, 1), (f0 + .4, .15), (f0 + fl, .2), (f0 + fl + 1.5, .8), (S["title"] - .5, .7), (S["title"] + .8, 0), (S["R8_class"] + 5, 0), (S["R8_class"] + 7.5, 1), (S["Z_aerial"], .9), (S["Z_aerial"] + 2, 0), (TL.TOTAL, 0))
a0 = S["R8_class"]; m = BUS["mem"]; far = np.stack([lp(m[i], 900) for i in range(4)]); k = A((0, 0), (a0 + 5.5, 0), (a0 + 9.5, 1), (TL.TOTAL, 1)); k3 = A((0, 0), (S["R3_corridor"] - .4, 0), (S["R3_corridor"] + .4, .75), (S["R4_back"] - 1.0, .55), (S["R4_back"] + .3, 0), (TL.TOTAL, 0)); k = np.maximum(k, k3); BUS["mem"] = (m * (1 - k) + far * k * 1.1) * A((0, 1), (a0 + 6, 1), (a0 + 11.8, 0), (TL.TOTAL, 0))
t = T(4.2); ir = rng.standard_normal((2, len(t))); D = np.zeros((2, N))
for bus, rt, wg in (("ruin", 1.1, .060), ("make", 1.8, .032), ("mem", 1.9, .032), ("fx", 1.2, .050)):
    for c in range(2): h = ir[c] * np.exp(-t * rt); h[:int(.015 * SR)] = 0; D[c] += BUS[bus][c] + lp(conv(BUS[bus][2 + c], h)[:N], 4500) * wg
D = np.stack([hp(D[0], 32), hp(D[1], 32)], 1); g = 1.0
seg = {n: float(np.sqrt((D[int(S[n] * SR):int((S[n] + TL.LEN[n]) * SR)] ** 2).mean())) for n, _ in TL.SEG}; want = dict(A_aerial=.045, B_front=.055, C_corridor=.06, D_staff=.06, E_class=.055, title=.075, G1_survey=.08, G_layers=.095, G3_compare=.10, H_corridor=.10, H_room=.105, H_cloth=.105, R1_gate=.105, R2_front=.095, R3_corridor=.08, R4_back=.12, R5_faces=.115, R6_hands=.095, R7_organ=.10, R8_class=.08, Z_aerial=.105, credits=.075)
kt = [S[n] + TL.LEN[n] / 2 for n, _ in TL.SEG]; kv = [np.log(want[n] / max(seg[n], 1e-4)) for n, _ in TL.SEG]; G = np.exp(np.interp(tt, kt, kv)); D *= G[:, None]; D *= A((0, 0), (1.0, 1), (TL.TOTAL - 3.2, 1), (TL.TOTAL - .2, 0), (TL.TOTAL, 0))[:, None]
pk = np.percentile(np.abs(D), 99.95); D = np.tanh(D / pk * .72) / .72 * min(1.0, pk) if pk > .6 else D; D = D[:int(TL.TOTAL * SR)]; D *= .89 / np.abs(D).max() if np.abs(D).max() > .89 else 1
if __name__ == "__main__":
    f = wave.open(sys.argv[1], "wb"); f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((D * 32767).astype("<i2").tobytes()); f.close(); print("peak %.2f" % np.abs(D).max(), "gain corrections dB:", {n: round(8.686 * v, 1) for (n, _), v in zip(TL.SEG, kv)}); print({n: round(20 * np.log10(np.sqrt((D[int(S[n] * SR):int((S[n] + TL.LEN[n]) * SR)] ** 2).mean()) + 1e-9), 1) for n, _ in TL.SEG})
