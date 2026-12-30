"""Sound effects of the chase, all synthesised: engines from speed and slip, tyres, sirens with Doppler, traffic passing by, horns, hits, wind, city.
The microphone sits at the film camera of every shot; slow motion lowers the pitch.   python chase/sfx.py -> chase/snd/*.npy (stems, 48 kHz stereo float)"""
import sys, os; sys.path[:0] = ["chase", "tools"]; import numpy as np, shots as SH
from scipy.signal import butter, sosfilt, fftconvolve
SR = 48000; FPS = 24; CR = 480; C = 340.0; T = SH.T; rng = np.random.default_rng(5); TOT = sum(s["n"] for s in SH.S) / FPS; N = int((TOT + 3) * SR); XF = .035
bp = lambda x, a, b, o=2: sosfilt(butter(o, [a / (SR / 2), min(b, SR * .45) / (SR / 2)], "band", output="sos"), x, axis=0); lp = lambda x, f, o=2: sosfilt(butter(o, min(f, SR * .45) / (SR / 2), "low", output="sos"), x, axis=0); hp = lambda x, f, o=2: sosfilt(butter(o, f / (SR / 2), "high", output="sos"), x, axis=0)
def col(n, k): return SH.D["%s__%s" % (n, k)]
def ctrl(n, k, t): a = col(n, k); a = a.max(1) if a.ndim == 2 and k == "slip" else a; return np.interp(t, T, a)
def shots():
    """per shot: film start, control times (film), world time, speed of time, camera position and right vector"""
    f = 0; out = []
    for sh in SH.S:
        k, t = SH.times(sh, pad=2); tf = f / FPS + k / FPS; n = int((sh["n"] / FPS + 2 * XF) * CR); u = f / FPS - XF + np.arange(n) / CR; w = np.interp(u, tf, t); E, R_ = [], []
        for kk, tt in zip(k, t): e, l, a, r = sh["cam"](tt, float(np.clip(kk / max(sh["n"] - 1, 1), 0, 1)), kk); e, l = np.array(e, float), np.array(l, float); d = l - e; r = np.array([d[1], -d[0]]); E.append(e); R_.append(r / np.linalg.norm(r))
        E, R_ = np.array(E), np.array(R_); E = np.stack([np.interp(u, tf, E[:, i]) for i in range(3)], 1); R_ = np.stack([np.interp(u, tf, R_[:, i]) for i in range(2)], 1); out.append(dict(name=sh["name"], f0=f / FPS, n=sh["n"] / FPS, u=u, w=w, rate=np.gradient(w, u), E=E, R=R_)); f += sh["n"]
    return out
Q = shots()
def rel(n, q):
    """distance, Doppler factor, pan of car n for the microphone of shot q"""
    p = np.stack([np.interp(q["w"], T, col(n, "p")[:, i]) for i in range(3)], 1); d3 = p - q["E"]; d3[:, 2] += .6; d = np.linalg.norm(d3, axis=1); vr = np.gradient(d, q["w"]); g = 9; vr = np.convolve(np.pad(vr, g, "edge"), np.ones(2 * g + 1) / (2 * g + 1), "valid"); dop = C / (C + np.clip(vr, -80, 80)); return d, dop, np.clip((d3[:, :2] * q["R"]).sum(1) / np.maximum(d, 1.5), -1, 1)
def up(q, x): return np.interp(np.arange(int(len(q["u"]) * SR / CR)) / SR, np.arange(len(q["u"])) / CR, x)
def put(buf, q, x, pan, g=1.0):
    """adds a mono signal of a shot with short cross-fades at the cuts"""
    n = len(x); e = np.ones(n); k = int(2 * XF * SR); r = np.sin(np.linspace(0, np.pi / 2, k)); e[:k] = r; e[-k:] = r[::-1]; x = x * e * g; i = int((q["f0"] - XF) * SR); a = max(0, -i); m = min(n, len(buf) - i); p = (pan + 1) * np.pi / 4; buf[i + a:i + m, 0] += (x * np.cos(p))[a:m]; buf[i + a:i + m, 1] += (x * np.sin(p))[a:m]
# ------------------------------------------------ engines
def rpm(n, gears, idle, top):
    """engine speed on the 120 Hz grid: gears by speed with a short dip at every change, higher while the wheels spin"""
    v, sl, al = np.abs(col(n, "v")), col(n, "slip")[:, 2:].max(1), col(n, "al"); r = np.zeros(len(T)); g = 0; hold = 0
    for i in range(len(T)):
        if hold > 0: hold -= 1
        elif g < len(gears) - 1 and v[i] / gears[g] > .95: g += 1; hold = 50
        elif g > 0 and v[i] / gears[g] < .50: g -= 1; hold = 40
        r[i] = idle + (top - idle) * min(1.02, v[i] / gears[g])
    if n == "hero": r = np.maximum(r, idle + (top - idle) * np.clip(sl * 1.1, 0, .84) * np.exp(-(v / 17) ** 2)); r = r + (top - r) * .35 * np.clip(sl, 0, 1) * (v > 5); f = T; r += (2900 * np.exp(-((f + 3.62) / .16) ** 2) + 3600 * np.exp(-((f + 2.55) / .20) ** 2) + 2300 * np.exp(-((f + 4.33) / .09) ** 2))
    k = np.exp(-np.arange(0, 40) / 9.0); k /= k.sum(); return np.convolve(np.pad(r, (39, 0), "edge"), k, "valid"), al, v
def engine(q, n, R_, al, orders, body, d, dop):
    r = np.interp(q["w"], T, R_) * q["rate"] * dop; load = np.clip(np.interp(q["w"], T, al) / 5 + .55, .15, 1.0); f = up(q, r) / 60; jit = lp(rng.normal(0, 1, len(f)), 35) * .035; ph = 2 * np.pi * np.cumsum(f * (1 + jit)) / SR + rng.uniform(0, 6); ld = up(q, load); rr = up(q, r) / 7500; x = 0
    for o, a in orders: x = x + a * np.sin(o * ph + (o * 1.7) % 6.28) * np.clip(1.25 - np.abs(o * f - body[0]) / body[1], .12, 1)
    pulse = np.clip(np.sin(orders[0][0] * ph), 0, 1) ** 3; nz = bp(rng.normal(0, 1, len(f)), 250, 4200) * (.25 + pulse) * (.15 + .5 * ld); x = np.tanh((x * (.9 + .9 * ld) + nz * .55) * 1.5); y = .8 * lp(x, 900) + .9 * bp(x, 90, 260) + .55 * bp(x, 380, 760) * 1.2 + .34 * hp(x, 1300) * (.2 + ld) * (.3 + rr); return y * (.32 + .55 * np.clip(rr, 0, 1) + .25 * ld)
V8 = [(4, 1.0), (2, .55), (1.5, .30), (2.5, .33), (3, .30), (8, .55), (6, .32), (5, .22), (12, .30), (16, .18), (1, .22), (3.5, .2)]; I6 = [(3, 1.0), (1.5, .35), (6, .55), (4.5, .22), (9, .3), (12, .15)]
def roll(q, n, d, dop, big=1.0):
    """tyres on asphalt and air of a passing vehicle"""
    v = np.interp(q["w"], T, np.abs(col(n, "v"))) * q["rate"]; x = rng.normal(0, 1, int(len(q["u"]) * SR / CR)); near = up(q, np.clip(9 / np.maximum(d, 1.2), 0, 4)); return (bp(x, 320, 1500) * .8 + bp(x, 60, 260) * 1.3 * big + hp(x, 2500) * .22 * np.clip(near, 0, 2)) * up(q, (v / 25) ** 1.6)
def squeal(q, n, dop):
    s = np.interp(q["w"], T, col(n, "slip").max(1)); v = np.interp(q["w"], T, np.abs(col(n, "v"))); m = len(q["u"]) * SR // CR; S = up(q, s); w = lp(rng.normal(0, 1, m), 7) * 9; fr = up(q, dop * q["rate"]); x = 0
    for f0, a in ((640, .6), (905, 1.0), (1180, .7), (1790, .35)): f = f0 * (1 + .05 * w + .06 * lp(rng.normal(0, 1, m), 60) * 4) * fr * (.86 + .2 * S); x = x + a * np.tanh(2.2 * np.sin(2 * np.pi * np.cumsum(f) / SR + 1.4 * lp(rng.normal(0, 1, m), 900)))
    grit = bp(rng.normal(0, 1, m), 700, 5200); fl = np.clip(.75 + lp(rng.normal(0, 1, m), 11) * 5, .15, 1.5); return (bp(x, 500, 5200) * .30 + grit * .55) * np.clip(S, 0, 1) ** .8 * fl * up(q, np.clip(.35 + v / 14, 0, 1.15))
def siren(q, ph0, dop):
    """slow Japanese wail: 435 <-> 870 Hz in eight seconds"""
    u = ((q["w"] + ph0) / 5.2) % 1.0; g = np.where(u < .45, 1 - np.exp(-u / .13), np.exp(-(u - .45) / .22)); f = up(q, (435 * 2 ** np.clip(g, 0, 1)) * dop * q["rate"]); p = 2 * np.pi * np.cumsum(f) / SR; x = np.tanh(3 * np.sin(p)) + .4 * np.sin(2 * p) + .3 * np.sin(3 * p); return bp(x, 480, 3400)
def horn(f, dur, air=False):
    t = np.arange(int(dur * SR)) / SR; x = sum(np.tanh(3.5 * np.sin(2 * np.pi * g * t * (1 - .02 * np.exp(-t * 18)))) for g in f); e = np.minimum(1, t / .03) * np.minimum(1, (dur - t) / .08).clip(0, 1); return bp(x * e, 200, 3600 if air else 5200) * .5
def hit(kind, k=1.0):
    n = int(1.4 * SR); t = np.arange(n) / SR; z = rng.normal(0, 1, n)
    if kind == "post": x = bp(z, 180, 1500) * np.exp(-t * 26 * k) * 1.5 + np.sin(2 * np.pi * 145 * k * t * (1 + .5 * np.exp(-t * 30))) * np.exp(-t * 17 * k) * 1.1 + bp(z, 1800, 6000) * np.exp(-t * 60 * k) * .6
    elif kind == "cone": x = bp(z, 240, 2100) * np.exp(-t * 30 * k) * 1.3 + np.sin(2 * np.pi * 210 * k * t) * np.exp(-t * 24 * k) * .7
    else: x = lp(z, 160) * np.exp(-t * 8 * k) * 5 + np.sin(2 * np.pi * 52 * t) * np.exp(-t * 7) * 1.6 + bp(z, 700, 5200) * np.exp(-t * 13 * k) * 1.2 + sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * d) for f, d in ((431, 9), (717, 12), (1130, 15), (1890, 20))) * .22
    return x
def film(name, w):
    """film time of a world time inside a shot"""
    q = [a for a in Q if a["name"] == name][0]; return float(np.interp(w, q["w"], q["u"])), float(np.interp(w, q["w"], q["rate"]))
def drop(buf, x, t, g=1.0, pan=0.0):
    i = int(t * SR); m = min(len(x), len(buf) - i); a = (pan + 1) * np.pi / 4; buf[i:i + m, 0] += x[:m] * g * np.cos(a); buf[i:i + m, 1] += x[:m] * g * np.sin(a)
if __name__ == "__main__":
    Z = lambda: np.zeros((N, 2)); eng, tyre, sir, traf, fx, amb = Z(), Z(), Z(), Z(), Z(), Z(); H = rpm("hero", [15, 23, 31, 40], 950, 7300); P1, P2 = rpm("pc1", [13, 21, 30, 40], 850, 5800), rpm("pc2", [13, 21, 30, 40], 850, 5800); law = lambda d, r: np.maximum(1 / (1 + (np.maximum(d, 1.0) / r) ** 1.35), .13 * (d < 220))
    traffic = [n for n in SH.NAMES if n not in ("hero", "pc1", "pc2")]
    for q in Q:
        d, dop, pan = rel("hero", q); on = np.interp(q["w"], [-4.52, -4.38], [0, 1]) if q["name"] == "idle" else (0.0 if q["name"] in ("city", "beacon", "end") else 1.0); far = .35 if q["name"] == "beacon" else 0
        put(eng, q, engine(q, "hero", H[0], H[1], V8, (190, 260), d, dop) * up(q, law(d, 7.5) * (on if np.ndim(on) else np.full(len(q["u"]), on + far))), up(q, pan) * .75, 1.0 if q["name"] != "end" else .5); put(tyre, q, squeal(q, "hero", dop) * up(q, law(d, 9)), up(q, pan) * .8, .85); put(traf, q, roll(q, "hero", d, dop) * up(q, law(d, 5)), up(q, pan) * .8, .45)
        for n, R_, ph in (("pc1", P1, 0.0), ("pc2", P2, 2.3)):
            d, dop, pan = rel(n, q); put(eng, q, engine(q, n, R_[0], R_[1], I6, (170, 220), d, dop) * up(q, law(d, 5)), up(q, pan) * .75, .55); put(tyre, q, squeal(q, n, dop) * up(q, law(d, 8)), up(q, pan) * .8, .8); a = np.interp(q["w"], [-3.16, -3.10], [0, 1]) * (np.interp(q["w"], [ts_ + 2.2, ts_ + 2.6], [1, 0]) if (ts_ := SH.tc) and n == "pc1" else 1.0)
            if n == "pc2": a = np.interp(q["w"], [0.0, 3.0, SH.ts + 3.2, SH.ts + 3.6], [0, 1, 1, .0])
            put(sir, q, siren(q, ph, dop) * up(q, law(d, 16) * a), up(q, pan) * .6, .5); put(traf, q, roll(q, n, d, dop) * up(q, law(d, 5)), up(q, pan) * .8, .4)
        for n in traffic:
            d, dop, pan = rel(n, q)
            if d.min() > 45: continue
            put(traf, q, roll(q, n, d, dop, 1.6 if n in ("lorry", "t_lorry", "e_box") else 1.0) * up(q, 1 / (1 + (np.maximum(d, 1) / 3.2) ** 1.9)), up(q, pan) * .9, 1.1)
        v = np.interp(q["w"], T, np.abs(col("hero", "v"))) if q["name"] in ("follow", "fender", "front", "chaseair", "escape", "parallel") else 0 * q["w"]; m = int(len(q["u"]) * SR / CR); put(amb, q, bp(rng.normal(0, 1, m), 140, 900) * up(q, (v / 30) ** 2), 0 * np.arange(m), .55)
    # single events
    f = lambda *a: film(*a); g = Q[1]["f0"] + 20 / FPS; m = int(.62 * SR); t = np.arange(m) / SR; st = np.tanh(2 * np.sin(2 * np.pi * np.cumsum(95 + 30 * np.sin(2 * np.pi * 9.5 * t)) / SR)) * (.6 + .4 * np.sin(2 * np.pi * 9.5 * t)) + bp(rng.normal(0, 1, m), 900, 3200) * .5; drop(eng, bp(st, 120, 2600) * np.minimum(1, (.62 - t) / .05), g - .56, .22)
    for w in (7.64, 7.82, 7.98): a, r = f("posts", w); drop(fx, hit("post", max(r, .45)), a, 1.05, -.1)
    for w in (15.33, 15.48, 15.66, 15.77, 15.96, 16.60, 16.83): a, r = f("spin", w); drop(fx, hit("cone", max(r, .5)), a, .85, rng.uniform(-.3, .3))
    a, r = f("spin", 15.235); drop(fx, hit("crash", .7), a, 1.5, -.1); m = int(1.35 * SR); t = np.arange(m) / SR; z = rng.normal(0, 1, m); drop(fx, (bp(z, 1500, 7000) * .5 + bp(z, 300, 900) * .5) * np.exp(-t * 2.0) * np.clip(.6 + lp(rng.normal(0, 1, m), 25) * 6, 0, 1.6), a + .02, .55, -.1)
    a, _ = f("follow", 6.05); drop(fx, horn((415, 523), .75), a, .20, .35); a, _ = f("posts", 7.80); drop(fx, horn((392, 494), .9), a, .30, .45); a, _ = f("squeeze", 12.62); drop(fx, horn((370, 466), .65), a, .26, -.4); drop(fx, horn((370, 466), .9), a + .8, .24, -.4); a, _ = f("spin", 14.72); drop(fx, horn((440, 554), .5), a, .2, .3)
    a = [q for q in Q if q["name"] == "truck"][0]["f0"]; drop(fx, horn((233, 294, 349), 2.3, True), a + .08, .62, .0); m = int(1.7 * SR); t = np.arange(m) / SR; z = rng.normal(0, 1, m); drop(fx, (bp(z, 2500, 9000) * .35 * np.exp(-np.maximum(t - .1, 0) * 3.4) + bp(z, 500, 1500) * .3) * np.minimum(1, (1.7 - t) / .3), a + .45, .5)   # air horn, air brakes
    m = N; z = rng.normal(0, 1, (m, 2)); city = lp(z, 220) * 2.2 + bp(z, 300, 1200) * .12; e = np.interp(np.arange(m) / SR, [0, .8, 6, 9.5, 10, TOT - 5, TOT - 3, TOT + .5, TOT + 2.5], [0, 1, 1, .4, .25, .25, .8, .5, 0]); amb += city * e[:, None] * .10
    n = int(1.6 * SR); ir = rng.normal(0, 1, (n, 2)) * np.exp(-np.arange(n) / SR * 5.5)[:, None]; ir = bp(ir, 250, 5000) * .012; wet = lambda x: np.stack([fftconvolve(x[:, c], ir[:, c])[:N] for c in (0, 1)], 1)      # slap of the concrete under the viaduct
    for nm, x in dict(eng=eng, tyre=tyre, sir=sir, traf=traf, fx=fx, amb=amb).items(): x = x + (wet(x) if nm not in ("amb",) else 0); np.save("chase/snd/%s.npy" % nm, x.astype(np.float32)); print("%-5s peak %.2f rms %.3f" % (nm, np.abs(x).max(), np.sqrt((x ** 2).mean())), "per shot", " ".join("%.2f" % np.sqrt((x[int(q["f0"] * SR):int((q["f0"] + q["n"]) * SR)] ** 2).mean()) for q in Q))
