"""python footage.py SHOT out_dir w h [still u1 u2 ...]   pictures of the virtual camera out of the 360 clip (still: only at the given parts 0..1 of the shot)"""
import sys, json, os, numpy as np, cv2, foot as F
from concurrent.futures import ThreadPoolExecutor
sh, out, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); NM = sh + ("_now" if sh == "H_corridor" else ""); P = np.array(json.load(open(os.path.join(os.path.dirname(F.TS), "paths.json")))[sh]); os.makedirs(out, exist_ok=True)
def one(eq, i): c = P[i]; _, Rc = F.pose(c[6]); cv2.imwrite(os.path.join(out, "%s_%04d.%s" % (NM, i, "jpg" if len(sys.argv) > 5 else "png")), F.view(eq, Rc, c[3], c[4], c[5], w, h), [1, 95] if len(sys.argv) > 5 else [16, 1])
if len(sys.argv) > 5:
    for u in sys.argv[6:]: i = int(round(float(u) * (len(P) - 1))); t = P[i, 6]; [one(q, i) for q in F.frames(F.CLIP, round(t * 30) / 30, 1)]
else:
    q = P[:, 6] * 30; a = np.floor(q + .04).astype(int); f = np.clip(q - a, 0, 1); f = np.where(f > .96, 1, np.where(f < .05, 0, f)); lo, hi = a.min(), (a + (f > 0)).max(); N = {}
    for i in range(len(P)): N.setdefault(int(a[i]), []).append((i, 1 - f[i], int(a[i]))); (f[i] > 0) and N.setdefault(int(a[i]) + 1, []).append((i, f[i], int(a[i]) + 1))
    part = {}; bad = []; lock = __import__("threading").Lock()
    def job(eq, i, wt, k):
        c = P[i]; _, Rc = F.pose(k / 30); im = F.view(eq, Rc, c[3], c[4], c[5], w, h).astype(np.float32) * wt           # between two pictures of the clip: both, weighted
        with lock: o, s_ = part.get(i, (0, 0)); part[i] = (o + im, s_ + wt); o, s_ = part[i]; fin = s_ > .999; fin and part.pop(i)
        if fin: cv2.imwrite(os.path.join(out, "%s_%04d.png" % (NM, i)), np.clip(np.round(o), 0, 255).astype(np.uint8), [16, 1])
    with ThreadPoolExecutor(8) as ex:
        J = []
        for j, eq in enumerate(F.frames(F.CLIP, lo / 30, int(hi - lo + 1))):
            z = eq[::40, ::40].astype(int); g = (z[..., 1] > z[..., 0] + 60) & (z[..., 1] > z[..., 2] + 60); (g.mean() > .10) and bad.append(int(lo + j))                 # broken decoding shows as flat green
            J += [ex.submit(job, eq, *v) for v in N.get(int(lo + j), [])]
            while len(J) > 16: J.pop(0).result()
        [q_.result() for q_ in J]
    print(sh, "left", len(part), "suspicious pictures", bad[:10])
print(sh, "done")
