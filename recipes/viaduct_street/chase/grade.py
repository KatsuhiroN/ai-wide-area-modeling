"""Finish of the frames: linear EXR -> bloom, anamorphic streak, halation, AgX (Blender's own OCIO config), colour grade, vignette, grain -> PNG 8 bit
blender -b --factory-startup -P chase/grade.py -- <in dir> <out dir> [part/parts] [shot,shot]"""
import OpenImageIO as oi, bpy, os, sys, glob, numpy as np, time; sys.path[:0] = ["chase", "tools"]
import shots as SH
CFG = os.path.join(bpy.utils.system_resource("DATAFILES"), "colormanagement", "config.ocio"); EV = .63
def read(f): b = oi.ImageBuf(f); return b.get_pixels(oi.FLOAT)[:, :, :3].copy()
def down(a): h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2; a = a[:h, :w]; return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4
def up(a, sh): b = oi.ImageBuf(oi.ImageSpec(a.shape[1], a.shape[0], 3, oi.FLOAT)); b.set_pixels(oi.ROI(), a.astype(np.float32)); r = oi.ImageBufAlgo.resize(b, "triangle", roi=oi.ROI(0, sh[1], 0, sh[0], 0, 1, 0, 3)); return r.get_pixels(oi.FLOAT)
def blur(a, r, ax):
    k = np.exp(-(np.arange(-3 * r, 3 * r + 1) / r) ** 2 / 2); k /= k.sum(); n = a.shape[ax]; p = [(0, 0)] * 3; p[ax] = (3 * r, 3 * r); q = np.pad(a, p, "edge"); f = np.fft.rfft(q, axis=ax, n=q.shape[ax] + 6 * r); s = [1, 1, 1]; s[ax] = -1; o = np.fft.irfft(f * np.fft.rfft(k, q.shape[ax] + 6 * r).reshape(s), axis=ax, n=q.shape[ax] + 6 * r); return np.take(o, np.arange(6 * r, 6 * r + n), axis=ax).astype(np.float32)
def lens(a):
    """light that spreads in the lens: small and wide bloom, a faint horizontal streak from lamps, red halation"""
    L = a @ np.array([.21, .72, .07], np.float32); ex = np.minimum(np.maximum(L - 2.6, 0) / np.maximum(L, 1e-4), 1)[..., None] * np.minimum(a, 60.0); h = down(ex); q = down(h); e = down(q); s = a.shape[1] / 1920; g = lambda x, r: blur(blur(x, max(1, int(round(r * s))), 0), max(1, int(round(r * s))), 1)
    out = a + up(g(h, 3), a.shape) * .07 + up(g(q, 8), a.shape) * .050 + up(g(e, 22), a.shape) * .040; st = blur(np.minimum(q, 24.0), max(1, int(26 * s)), 1); out += up(st, a.shape) * np.array([.55, .72, 1.0], np.float32) * .045; out += up(g(h, 5), a.shape) * np.array([1, .22, .05], np.float32) * .05; return out
def view(a, ev, look="AgX - Medium High Contrast"):
    a = np.maximum(a, 0) * 2.0 ** ev; b = oi.ImageBuf(oi.ImageSpec(a.shape[1], a.shape[0], 3, oi.FLOAT)); b.set_pixels(oi.ROI(), a.astype(np.float32)); r = oi.ImageBufAlgo.ociodisplay(b, display="sRGB", view="AgX", fromspace="Linear Rec.709", looks=look, colorconfig=CFG); return r.get_pixels(oi.FLOAT)[:, :, :3]
def grade(d, ct=.16, sat=1.17, sh=(-.020, .004, .022), hi=(.022, .004, -.020)):
    """film-like: blue-green shadows, warm lights, more contrast and colour in the middle"""
    W = np.array([.3, .59, .11], np.float32); L = (d @ W)[..., None]; x = np.clip(d, 0, 1); x = x + ct * (x - .40) * (1 - np.abs(2 * x - 1)) * 1.6; s, h = np.clip(1 - L / .45, 0, 1) ** 1.2, np.clip((L - .45) / .55, 0, 1); x = x + s * np.array(sh, np.float32) * np.clip(L / .08, 0, 1) + h * np.array(hi, np.float32); m = (x @ W)[..., None]; return np.clip((m + (x - m) * sat) * .99 + .004, 0, 1)
def finish(a, ev, seed, fade=1.0):
    h, w = a.shape[:2]; d = grade(view(lens(a), ev)); y, x = np.mgrid[0:h, 0:w]; r = np.hypot((x / w - .5) * 2, (y / h - .5) * 2 * h / w); d = d * (1 - .20 * np.clip(r - .35, 0, 1) ** 1.6)[..., None]; g = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32); g = (g + np.roll(g, 1, 0) + np.roll(g, 1, 1) + np.roll(g, (1, 1), (0, 1))) / 2; L = d.mean(2); d = d + (g * .0095 * (1 - np.abs(2 * L - .8).clip(0, 1) * .6))[..., None]; return np.clip(d * fade, 0, 1)
if __name__ == "__main__":
    A = sys.argv[sys.argv.index("--") + 1:]; I, O = A[0], A[1]; p, n = map(int, (A[2] if len(A) > 2 else "0/1").split("/")); os.makedirs(O, exist_ok=True); F = sorted(glob.glob(I + "/*.exr")); F = [f for f in F if len(A) < 4 or os.path.basename(f).split("_")[1] in A[3].split(",")]; ev = {q["name"]: EV + q.get("ev", 0) for q in SH.S}; t = time.time(); k = 0
    for i, f in enumerate(F[p::n]):
        o = O + "/" + os.path.basename(f)[:-4] + ".png"
        if os.path.exists(o) and os.path.getmtime(o) > os.path.getmtime(f): continue
        a = read(f); d = finish(a, ev[os.path.basename(f).split("_")[1]], i * n + p); b = oi.ImageBuf(oi.ImageSpec(a.shape[1], a.shape[0], 3, oi.UINT8)); b.set_pixels(oi.ROI(), d.astype(np.float32)); b.write(o); k += 1
    print("GRADE %d frames, %.0f s" % (k, time.time() - t))
