r"""Bring a rendered sequence (linear EXR) to the light levels of a reference sequence (photo column of a comparison film), without flicker.

  python tone_path.py fit   "new/f_%04d.exr" "photo/%04d.png" tone_new.json --frames 1-1459 [--skip 998-1013] [--bad 604-692,1226-1312] [--cuts 700,1100]
  python tone_path.py apply "new/f_%04d.exr" tone_new.json "pic_new/%04d.png"               [--frames 1-1459]
fit:   every --step frames (default 6) the exposure and the compression of light and dark are searched for which the levels agree (bl_tone.match); the levels
       of the reference and the settings found are both smoothed over time (--smooth, default 10 frames) and stored in the json.
apply: every frame gets the settings interpolated for its number.  Finished pictures are left out, so it can be started again (delete them after a new fit).
--bad   frames whose reference is useless (3DGS out of focus away from the photographed path, a hand in the picture): levels are interpolated across them
--cuts  first frame after a cut: nothing is smoothed or interpolated across it
--skip  frames that are not part of the film
Compare models honestly: run it with the SAME options for every model column.  It hides errors of the absolute brightness, so look at one plain render too.
Run it with Blender's own Python, which has numpy and OpenImageIO:  "<Blender>/5.x/python/bin/python.exe" tone_path.py ...   Another Python works when it has
OpenImageIO, or an OpenCV that was built with OpenEXR (the pip wheels often are not).  bl_tone.py is found in scripts/blender.
"""
import os, sys, json, argparse
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender")); import bl_tone
try: import OpenImageIO as oiio; cv2 = None
except ImportError: import cv2; cv2.setNumThreads(1)
KEYS = ("key", "comp", "high")
def read(p):
    """RGB float; EXR stays linear, PNG / JPG become 0..1"""
    if cv2 is None:
        b = oiio.ImageBuf(p); x = b.get_pixels(oiio.FLOAT)
        if b.has_error or x is None or not x.size: raise SystemExit("cannot read " + p)
        return x[..., :3].astype(np.float64)
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if x is None: raise SystemExit("cannot read %s%s" % (p, "  (this OpenCV has no OpenEXR: use Blender's Python, see the top of this file)" if p.lower().endswith(".exr") else ""))
    s = {np.dtype("uint8"): 255.0, np.dtype("uint16"): 65535.0}.get(x.dtype, 1.0); x = x if x.ndim == 3 else np.repeat(x[..., None], 3, 2); return x[..., 2::-1].astype(np.float64) / s
def write(p, x):
    y = np.ascontiguousarray(np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)); r, e = os.path.splitext(p); t = r + ".part" + e          # renamed when complete
    if cv2 is None: o = oiio.ImageOutput.create(t); o.open(t, oiio.ImageSpec(y.shape[1], y.shape[0], 3, "uint8")); o.write_image(y); o.close()
    elif not cv2.imwrite(t, y[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1] if e.lower() == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 95]): raise SystemExit("cannot write " + t)
    os.replace(t, p)
def ranges(t):
    S = set()
    for q in filter(None, (t or "").split(",")): a, _, b = q.partition("-"); S.update(range(int(a), int(b or a) + 1))
    return S
def levels(p): return bl_tone.stats(read(p)[::4, ::4])
def solve(j): m = bl_tone.match(read(j[0]), j[1]); return [np.log2(m["key"]), m["comp"], m["high"]]
def shots(K, cuts): e = [-1] + sorted(cuts) + [10 ** 9]; return [np.array([i for i, k in enumerate(K) if a <= k < b], int) for a, b in zip(e[:-1], e[1:])]
def fill(K, V, ok, S):
    """values at the frames that are not ok, interpolated within each shot"""
    V = np.array(V, float)
    for q in S:
        g = q[ok[q]]
        if not len(q): continue
        if not len(g): raise SystemExit("no usable reference in the shot that starts at frame %d" % K[q[0]])
        V[q] = np.stack([np.interp(np.array(K)[q], np.array(K)[g], V[g, i]) for i in range(V.shape[1])], 1)
    return V
def smooth(K, V, s, S):
    V = np.array(V, float); K = np.array(K, float)
    for q in S:
        if len(q) and s > 0: g = np.exp(-(np.subtract.outer(K[q], K[q]) / s) ** 2); V[q] = (g / g.sum(1, keepdims=True)) @ V[q]
    return V
def paint(j): write(j[2], bl_tone.tone(read(j[0]), **j[1])); return 1
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd", choices=("fit", "apply")); p.add_argument("exr"); p.add_argument("second"); p.add_argument("third")
    for k in ("frames", "skip", "bad", "cuts"): p.add_argument("--" + k, default="")
    p.add_argument("--step", type=int, default=6); p.add_argument("--smooth", type=float, default=10.0); p.add_argument("--jobs", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2))); a = p.parse_args()
    if a.cmd == "fit":
        F = sorted(ranges(a.frames) - ranges(a.skip)); cuts = ranges(a.cuts)
        if not F: raise SystemExit("--frames a-b is needed")
        first = {min((f for f in F if f >= c), default=F[-1]) for c in cuts}; last = {max((f for f in F if f < c), default=F[0]) for c in cuts}; K = sorted({f for f in F if (f - F[0]) % a.step == 0} | {F[0], F[-1]} | first | last)
        miss = [q % f for f in K for q in (a.exr, a.second) if not os.path.exists(q % f)]
        if miss: raise SystemExit("%d files missing, first: %s" % (len(miss), miss[0]))
        S = shots(K, cuts); ok = np.array([k not in ranges(a.bad) for k in K])
        with ProcessPoolExecutor(a.jobs) as ex:
            T = smooth(K, fill(K, list(ex.map(levels, [a.second % k for k in K])), ok, S), a.smooth * .8, S); V0 = np.array(list(ex.map(solve, [(a.exr % k, t) for k, t in zip(K, T)])))
        V = smooth(K, V0, a.smooth, S); json.dump(dict(k=K, v=V.tolist(), cuts=sorted(cuts), keys=KEYS), open(a.third, "w")); j = [abs(V[q[1:], 0] - V[q[:-1], 0]).max() for q in S if len(q) > 1]
        print("fit: %d of %d frames measured, %d bridged; exposure %.1f to %.1f stops, largest step between two measured frames %.2f stops (before smoothing %.2f)" % (len(K), len(F), (~ok).sum(), V[:, 0].min(), V[:, 0].max(), max(j, default=0), max([abs(np.diff(V0[q, 0])).max() for q in S if len(q) > 1], default=0)))
    else:
        J = json.load(open(a.second)); K = np.array(J["k"]); V = np.array(J["v"]); S = shots(K, J["cuts"]); F = sorted(ranges(a.frames) - ranges(a.skip)) if a.frames else list(range(int(K[0]), int(K[-1]) + 1)); e = [-1] + J["cuts"]; os.makedirs(os.path.dirname(os.path.abspath(a.third)), exist_ok=True)
        def at(f): q = S[max(i for i, c in enumerate(e) if f >= c)]; v = [float(np.interp(f, K[q], V[q, i])) for i in range(3)]; return dict(key=2 ** v[0], comp=v[1], high=v[2])
        have = [f for f in F if os.path.exists(a.exr % f)]; W = [(a.exr % f, at(f), a.third % f) for f in have if not os.path.exists(a.third % f)]
        with ProcessPoolExecutor(a.jobs) as ex: n = sum(ex.map(paint, W, chunksize=2))
        no = sorted(set(F) - set(have)); print("apply: %d pictures written, %d were there already%s" % (n, len(have) - n, ", %d renders MISSING: %s" % (len(no), no[:8]) if no else ""))
if __name__ == "__main__": main()
