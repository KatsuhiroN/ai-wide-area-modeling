"""linear EXR -> film picture.  python grade.py still a.exr ...  (-> a.jpg)    python grade.py shot DIR SHOT OUT  (whole shot: exposure and contrast measured in every frame, smoothed over time -> no flicker)"""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "blender")); os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.append(os.path.expandvars(r"%LOCALAPPDATA%\pylibs\pl")); import cv2, tone, OpenImageIO as oiio; cv2.setNumThreads(1)                     # Blender's Python
MEM = dict(comp=.60, sat=.93, detail=1.08, wb=(1.035, 1.0, .935))                                                 # memory: warm, soft
NOW = dict(comp=.55, sat=.98, detail=1.10, wb=(1.0, 1.0, 1.0))
KEY = dict(R4_back=.165, R5_faces=.17, R6_hands=.165, R7_organ=.17, R8_class=.165, R3_corridor=.18, H_corridor=.18, R1_gate=.19, R2_front=.19, H_room=.18, H_cloth=.115, H_clothP=.115, U_layers=.075, G_layers=.10)
def guided(I, r, eps): b = lambda a: cv2.boxFilter(a, -1, (2 * r + 1,) * 2, borderType=cv2.BORDER_REPLICATE); m = b(I); v = b(I * I) - m * m; a = v / (v + eps); return b(a) * I + b(m - a * m)
def base(x): L = x @ np.array([.2126, .7152, .0722], np.float32); l = np.log2(np.maximum(L, 2e-5)); w = x.shape[1]; return l, .5 * guided(l, max(4, w // 22), .9) + .5 * guided(l, max(2, w // 90), .5)
def stat(b): hi, lo = np.percentile(b[::4, ::4], (98, 2)); return hi, lo, float(np.clip(b, lo, hi).mean())
def read(f, wb): x = oiio.ImageBuf(f).get_pixels(oiio.FLOAT)[..., :3].astype(np.float32); return np.maximum(x, 0) * np.array(wb, np.float32)
def glow(y, k=.10):
    """light spills softly out of the windows"""
    g = np.maximum(y - .75, 0); w = y.shape[1]; return y + k * (cv2.GaussianBlur(g, (0, 0), w / 160) + .7 * cv2.GaussianBlur(g, (0, 0), w / 40))
def apply(x, l, b, S, key=.18, comp=.6, sat=.95, detail=1.08, wb=None, soft=.10):
    hi, lo, mid = S; o = (np.clip(b, lo - 1, hi + 1) - mid) * comp + (l - b) * detail + np.log2(key); y = x * (2.0 ** (o - l))[..., None]; y = glow(y, soft); g = y @ np.array([.2126, .7152, .0722], np.float32); y = np.maximum(g[..., None] + (y - g[..., None]) * sat, 0); y = tone.curve(y / .62 * .9); return np.where(y <= .0031308, y * 12.92, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - .055)
def look(sh): return dict(NOW if sh.startswith(("U", "G", "A", "B")) else MEM, key=KEY.get(sh, .18))
def write(f, y): cv2.imwrite(f, np.round(np.clip(y, 0, 1)[..., ::-1] * 255).astype(np.uint8), [1, 95] if f.endswith("jpg") else [16, 1])
def name(f): return os.path.basename(f).rsplit("_", 1)[0].replace("_clay", "")
def _s(f): x = read(f, look(name(f))["wb"]); return stat(base(x)[1])
def _w(a): f, S, o = a; K = look(name(f)); x = read(f, K["wb"]); l, b = base(x); write(o, apply(x, l, b, S, **K)); return o
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    if sys.argv[1] == "still":
        for f in [g for a in sys.argv[2:] for g in sorted(glob.glob(a))]: _w((f, _s(f), f[:-4] + ".jpg"))
    else:
        d, sh, out = sys.argv[2:5]; F_ = sorted(f for f in glob.glob(os.path.join(d, sh + "_[0-9]*.exr")) if ".part" not in f); os.makedirs(out, exist_ok=True)
        with ProcessPoolExecutor(12) as ex:
            Q = np.array(list(ex.map(_s, F_, chunksize=4))); n = len(Q); k = np.exp(-.5 * (np.arange(-60, 61) / 20.0) ** 2); k /= k.sum(); q = np.pad(Q, ((60, 60), (0, 0)), "edge"); Q2 = np.stack([np.convolve(q[:, i], k, "valid") for i in range(3)], 1); print(sh, n, "stops range before", np.ptp(Q[:, 2]).round(3)); list(ex.map(_w, [(f, tuple(S), os.path.join(out, os.path.basename(f)[:-4] + ".png")) for f, S in zip(F_, Q2)], chunksize=2))
