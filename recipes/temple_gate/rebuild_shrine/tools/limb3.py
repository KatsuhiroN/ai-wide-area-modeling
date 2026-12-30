"""3D centre lines of limbs from polylines read in two or three photographs.
views = {key: (frame, heading, pitch, fov, w, h)}; fit(name, {key: [(x, y)...]}, n) -> n points in space; lines must start and end at the same places of the limb where end=True"""
import numpy as np, look2; from scipy.optimize import least_squares
from raypix import ray, meet
def project(v, P):
    f, h, p, fo, w, ht = v; F = w / 2 / np.tan(np.radians(fo / 2)); p, t = np.radians(p), np.radians(h); fw = np.array([np.sin(t) * np.cos(p), np.cos(t) * np.cos(p), np.sin(p)]); r = np.array([np.cos(t), -np.sin(t), 0]); u = np.cross(r, fw); d = np.atleast_2d(P) - look2.FR[f]; z = d @ fw; return np.column_stack([w / 2 + F * (d @ r) / z, ht / 2 - F * (d @ u) / z]), F / z
def seg(q, L):
    """distance of the points q to the polyline L (signed components are not needed)"""
    a, b = L[:-1], L[1:]; d = b - a; t = np.clip(((q[:, None] - a) * d).sum(2) / ((d * d).sum(1) + 1e-9), 0, 1); c = a + t[..., None] * d; e = q[:, None] - c; i = np.argmin((e ** 2).sum(2), 1); return e[np.arange(len(q)), i]
def dense(L, st=25):
    L = np.array(L, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; q = np.linspace(0, s[-1], max(3, int(s[-1] / st) + 1)); return np.column_stack([np.interp(q, s, L[:, k]) for k in (0, 1)])
def curve(Q, m=9):
    P = np.vstack([2 * Q[0] - Q[1], Q, 2 * Q[-1] - Q[-2]]); t = np.linspace(0, 1, m)[:, None]; C = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(P[:-3], P[1:-2], P[2:-1], P[3:])]; return np.vstack(C)
def fit(views, name, obs, n=5, end=(True, True), lam=6., start=None, quiet=False):
    K = list(obs); D = {k: dense(obs[k]) for k in K}; R = lambda k, q: ray(*views[k], *q); p0 = meet([R(k, obs[k][0]) for k in K])[0] if start is None else np.array(start, float); p1 = meet([R(k, obs[k][-1]) for k in K])[0]; X0 = np.linspace(p0, p1, n)
    def res(x, full=False):
        Q = x.reshape(n, 3); Q = np.vstack([p0, Q[1:]]) if start is not None else Q; C = curve(Q); r = []
        for k in K:
            U = project(views[k], C)[0]; e = seg(D[k], U); r.append(e.ravel() / 3)
            if end[0]: r.append((U[0] - obs[k][0]) / 8)
            if end[1]: r.append((U[-1] - obs[k][-1]) / 8)
        r.append(np.diff(Q, 2, axis=0).ravel() * lam); return np.concatenate(r)
    s = least_squares(res, X0.ravel(), loss="soft_l1"); Q = s.x.reshape(n, 3); Q = np.vstack([p0, Q[1:]]) if start is not None else Q; e = [np.linalg.norm(seg(D[k], project(views[k], curve(Q))[0]), axis=1) for k in K]
    if not quiet: print(name, "px mean", [round(float(v.mean()), 1) for v in e], "max", [round(float(v.max()), 1) for v in e], [tuple(round(float(c), 2) for c in q) for q in Q])
    return Q
