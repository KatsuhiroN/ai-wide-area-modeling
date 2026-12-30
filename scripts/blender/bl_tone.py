r"""Camera-like picture from a LINEAR render: automatic exposure and local compression of light and dark, set so that the light levels
(5 / 25 / 50 / 75 / 95 % of log2 luminance) agree with those of the photo. 360 cameras and drones do this in every frame: a room and the
yard behind its window are both readable, which no single exposure of a render reproduces. Used by bl_cmp_render.py with "tone": "photo".
Only numpy; also usable outside Blender:   import bl_tone;  srgb = bl_tone.tone(linear, **bl_tone.match(linear, bl_tone.stats(photo01)))
Matching hides errors of the ABSOLUTE brightness (sun, sky, a room that is far too dark): compare materials by ratios inside one picture and
look at one plain render (without tone) before the light is called right. The saved scene itself looks harder and darker than these pictures.

Outdoors: render with a transparent sky and give alpha (premultiplied colour) and sky. A blue sky takes part in the automatic exposure as the largest bright
area: it turns grey or cyan, pulls the shade up and leaves a halo along the roofs. With alpha the scene is balanced alone, continued smoothly behind
the edge, and the sky (skyfill: colour by height above the horizon, read off the photo) is put behind it at the brightness it has in the photo.
"""
import numpy as np
LUM = np.array([.2126, .7152, .0722])
def box(a, r):
    for ax in (0, 1):
        n = a.shape[ax]; p = np.concatenate([np.repeat(np.take(a, [0], ax), r + 1, ax), a, np.repeat(np.take(a, [n - 1], ax), r, ax)], ax); c = np.cumsum(p, ax, dtype=np.float64)
        a = (np.take(c, np.arange(2 * r + 1, n + 2 * r + 1), ax) - np.take(c, np.arange(0, n), ax)) / (2 * r + 1)
    return a
def guided(I, r, eps): m = box(I, r); v = box(I * I, r) - m * m; a = v / (v + eps); return box(a, r) * I + box(m - a * m, r)
def srgb(x): return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
def linear(s): return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
def curve(x): x = x * .62; return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)
def tone(rgb, key=.20, comp=.48, high=1.0, ev=0.0, detail=1.12, sat=1.08, alpha=None, sky=None):
    """linear RGB -> display sRGB 0..1; key = brightness of the middle, comp = how much of the large light/dark differences is kept; alpha + sky (display-linear): see above"""
    x = np.maximum(rgb, 0); a = None if alpha is None else np.clip(alpha, 0, 1); x = x if a is None else x / np.maximum(a, .02)[..., None]; l = np.log2(np.maximum(x @ LUM, 2e-5)); w = x.shape[1]
    if a is not None and (a > .5).any(): on = (a > .5) * 1.0; r0 = max(4, w // 14); g = (l * on).sum() / on.sum(); l = np.where(a > .5, l, (box(l * on, r0) + 1e-3 * g) / (box(on, r0) + 1e-3))
    base = .5 * guided(l, max(4, w // 22), .9) + .5 * guided(l, max(2, w // 90), .5); q = base[a > .5] if a is not None and (a > .5).any() else base; hi, lo = np.percentile(q, 98), np.percentile(q, 2)
    o = np.clip(base, lo - 1, hi + 1) - np.clip(q, lo, hi).mean(); o = np.where(o > 0, o * high, o) * comp + (l - base) * detail + np.log2(key) + ev; y = x * (2.0 ** (o - l))[..., None]; g = (y @ LUM)[..., None]
    y = curve(np.maximum(g + (y - g) * sat, 0)); return srgb(y if a is None or sky is None else y * a[..., None] + sky * (1 - a[..., None]))
def skyfill(photo, alpha, rot, fx, fy, cx, cy):
    """plain sky for the pixels where the model shows none: display-linear colour by height above the horizon, medians of the photo (sRGB 0..1, top row first) where alpha is 0.
    rot = camera axes as columns (right, up, back).  None when the photo shows hardly any sky there.  Clouds are not drawn"""
    h, w = alpha.shape; X, Y = np.meshgrid((np.arange(w) + .5 - cx) / fx, (cy - np.arange(h) - .5) / fy); R = np.asarray(rot, float); z = (X * R[2, 0] + Y * R[2, 1] - R[2, 2]) / np.sqrt(X * X + Y * Y + 1); P = linear(photo); m = (alpha < .02) & (z > 0)
    if m.mean() < .01: return None
    L = P @ LUM; m &= L > .45 * np.percentile(L[m], 80); e = np.linspace(0, 1, 13); C = [(z[k].mean(), np.median(P[k], 0)) for k in ((m & (z >= u) & (z < v)) for u, v in zip(e[:-1], e[1:])) if k.sum() > 200]          # dark things in front of the sky that the model lacks do not count
    if not C: return None
    return np.stack([np.interp(z, [c[0] for c in C], [c[1][i] for c in C]) for i in range(3)], -1)
def stats(s): l = np.log2(np.maximum(linear(np.asarray(s, float)) @ LUM, 1e-4)); return np.array([np.percentile(l, q) for q in (5, 25, 50, 75, 95)])
def small(a, n=95): s = max(1, a.shape[1] // n); h, w = a.shape[0] // s * s, a.shape[1] // s * s; return a[:h, :w].reshape(h // s, s, w // s, s, -1).mean((1, 3))
def match(rgb, target, alpha=None, sky=None):
    """key, comp and high for which the levels of the tone-mapped picture come closest to target (= stats of the photo); searched on a small copy"""
    a = small(np.asarray(rgb, float)); al = None if alpha is None else small(np.asarray(alpha, float)[..., None])[..., 0]; sk = None if sky is None else small(np.asarray(sky, float)); W = np.array([.6, 1, 1.4, 1, .9]); f = lambda k, c, q: float(np.sum(W * (stats(tone(a, k, c, q, alpha=al, sky=sk)) - target) ** 2)) + .02 * (1 - q) ** 2
    b = min((f(2.0 ** k, c, q), 2.0 ** k, c, q) for q in (1.0, .75, .5) for c in np.arange(.35, 1.06, .1) for k in np.arange(-5.5, -.9, .4))
    b = min([b] + [(f(b[1] * 2 ** k, c, q), b[1] * 2 ** k, c, q) for q in np.clip((b[3] - .12, b[3], b[3] + .12), .35, 1) for c in np.clip(np.arange(b[2] - .08, b[2] + .09, .04), .3, 1.1) for k in np.arange(-.3, .31, .1)])
    return dict(key=float(b[1]), comp=float(b[2]), high=float(b[3]))
