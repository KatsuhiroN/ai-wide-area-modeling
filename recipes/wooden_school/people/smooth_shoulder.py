"""python smooth_shoulder.py ID_POSE R|L   evens out the crumpled sleeve head of a draped jacket (work/cloth/ID_POSE_raw.npz -> ID_POSE.npz): smoothing around the shoulder joint only, kept clear of the body"""
import sys, os, numpy as np, people as PP, human as h, garments as G
key, sd = sys.argv[1:3]; cid, pose = key.split("_"); c = PP.Char(cid, pose); D = dict(np.load(os.path.join(PP.CLOTH, key + "_raw.npz"))); X = D["p0"].astype(float); X0 = X.copy(); F = np.asarray(c.parts[0]["F"]); r = c.base; f = r.fk(); S, E = f["upperarm01." + sd], f["lowerarm01." + sd]
e = np.unique(np.sort(np.vstack([F[:, [i, (i + 1) % F.shape[1]]] for i in range(F.shape[1])]), 1), axis=0); e = e[e[:, 0] != e[:, 1]]; n = len(X); deg = np.bincount(e.ravel(), minlength=n).astype(float)
def lap(Y): s = np.zeros_like(Y); np.add.at(s, e[:, 0], Y[e[:, 1]]); np.add.at(s, e[:, 1], Y[e[:, 0]]); return s / np.maximum(deg, 1)[:, None] - Y
c0 = S + (E - S) * .10; d = np.linalg.norm(X - c0, axis=1); w = np.clip((.235 - d) / .09, 0, 1); w = (w * w * (3 - 2 * w))[:, None]
B = r.skin(c.B.T, c.B.W); T = np.asarray(G.TF - G.TI[0]); a, b_, g = [B[T[:, i]] for i in range(3)]; fn = np.cross(b_ - a, g - a); N = np.zeros_like(B); [np.add.at(N, T[:, i], fn) for i in range(T.shape[1])]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; m = np.linalg.norm(B - c0, axis=1) < .30; B, N = B[m], N[m]; idx = np.nonzero(w[:, 0] > 0)[0]
rough = lambda Y: np.linalg.norm(lap(Y)[idx], axis=1).mean() * 1000
print("vertices", n, "smoothed", len(idx), "roughness mm %.2f" % rough(X), end=" -> ")
for k in range(60):
    X += .55 * w * lap(X); X -= .56 * w * lap(X) * (k < 30) * .8
    if k % 5 == 4:
        q = X[idx]; dd = ((q[:, None] - B[None]) ** 2).sum(2); j = np.argsort(dd, 1)[:, :6]; ww = 1 / (np.take_along_axis(dd, j, 1) + 1e-6); ww /= ww.sum(1, keepdims=True); p = (B[j] * ww[..., None]).sum(1); nn = (N[j] * ww[..., None]).sum(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); gap = ((q - p) * nn).sum(1); X[idx] = q + nn * np.maximum(.011 - gap, 0)[:, None] * (w[idx] > .02)
print("%.2f" % rough(X), "moved max %.1f mm, smallest gap to the body %.1f mm" % (np.linalg.norm(X - X0, axis=1).max() * 1000, gap.min() * 1000)); D["p0"] = X.astype(np.float32); np.savez(os.path.join(PP.CLOTH, key + ".npz"), **D)
