"""point cloud measured from the photos, seen from the camera of a shot (numpy splats).  python points.py SHOT OUT w h [u ... | frames a b i n]   points come in one after the other during the shot (grow = seconds)"""
import sys, os, json, numpy as np, cv2, foot as F
sys.path.insert(0, os.path.join(F.R, "tools")); import olib
sh, out, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); P = np.array(json.load(open(os.path.join(os.path.dirname(F.TS), "paths.json")))[sh]); os.makedirs(out, exist_ok=True); T0, GROW = 1.0, 3.2
c = os.path.join(os.path.dirname(F.TS), "cloud.npz")
if not os.path.exists(c): X, C = olib.dense((-8, -14, -2, 50, 24, 11), 1); r = np.random.default_rng(3).permutation(len(X))[:14000000]; np.savez(c, X=X[r].astype(np.float32), C=C[r].astype(np.uint8)); print("cloud", len(X), "->", len(r))
Z = np.load(c); X, C = Z["X"], Z["C"]
BIG, MAX = .011 if w < 1400 else .017, 5 if w < 1400 else 8                      # width of a point in metres and its largest size in pixels
def smooth(i): return .5 * (draw(i) + draw(min(i + .5, len(P) - 1)))              # two half frames: softer edges, less shimmer
def draw(i, frac=None):
    p = P[int(i)] * (1 - i % 1) + P[min(int(i) + 1, len(P) - 1)] * (i % 1); t = i / 24.0; f = np.clip((t - T0) / GROW, 0, 1) ** 1.8 if frac is None else frac; n = max(2000, int(len(X) * f)); R_ = np.array(F.basis(p[3], p[4])); q = (X[:n] - p[:3].astype(np.float32)) @ R_.T.astype(np.float32); m = q[:, 2] > .4; q = q[m]; col = C[:n][m]; k = w / 2 / np.tan(np.radians(p[5] / 2)); u = q[:, 0] / q[:, 2] * k + w / 2; v = -q[:, 1] / q[:, 2] * k + h / 2; u += MAX; v += MAX; w_, h_ = w + 2 * MAX, h + 2 * MAX; m = (u >= 0) & (u < w + MAX) & (v >= 0) & (v < h + MAX); u, v, z, col = u[m].astype(np.int32), v[m].astype(np.int32), q[m, 2], col[m]      # a margin of MAX pixels all round
    big = np.clip(np.round(k * BIG / z), 1, MAX).astype(int); Zb = np.full(w_ * h_, 1e9, np.float32); im = np.zeros((w_ * h_, 3), np.uint8); im[:] = (16, 14, 13); I = v * w_ + u
    for s in range(MAX, 0, -1):
        for dy in range(s):
            for dx in range(s):
                g = big >= s if s > 1 else np.ones(len(big), bool)
                if s > 1 and max(dx, dy) < s - 1: continue
                j = I[g] + dy * w_ + dx; np.minimum.at(Zb, j, z[g])
    for s in range(MAX, 0, -1):
        for dy in range(s):
            for dx in range(s):
                if s > 1 and max(dx, dy) < s - 1: continue
                g = big >= s if s > 1 else np.ones(len(big), bool); j = I[g] + dy * w_ + dx; ok = z[g] <= Zb[j] * 1.004 + .002; im[j[ok]] = col[g][ok][:, ::-1]
    a = im.reshape(h_, w_, 3)[MAX:-MAX, MAX:-MAX].astype(np.float32) / 255; return np.clip((a ** .82) * 1.08, 0, 1)
if __name__ == "__main__":
    if sys.argv[5:6] == ["frames"]: a, b, k, n = map(int, sys.argv[6:]); J = range(a + k, b, n); [cv2.imwrite(os.path.join(out, "%s_pts_%04d.png" % (sh, i)), np.round(smooth(i) * 255).astype(np.uint8), [16, 1]) for i in J]; print("points", sh, k, len(J)); sys.exit()
    J = [int(round(float(u) * (len(P) - 1))) for u in sys.argv[5:]] or range(len(P))
    for i in J: cv2.imwrite(os.path.join(out, "%s_pts_%04d.%s" % (sh, i, "jpg" if len(sys.argv) > 5 else "png")), (draw(i) * 255).astype(np.uint8))
    print("points", sh, len(J))
