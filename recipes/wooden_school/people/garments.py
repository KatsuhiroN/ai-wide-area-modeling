"""Garment patterns as surfaces around the body in the rest pose, all derived from the garment helper of the base mesh (numpy only).
A part = dict(P rest vertices, F quads, W skin weights, uv metres, pin 0..1, sim bool)."""
import numpy as np, human as h
from human import unit
TI = h.GRP["helper-tights"]; TF = np.array([f for f, g in zip(h.H["F"], h.H["G"]) if g == "helper-tights"]); SI = h.GRP["helper-skirt"]; SF = np.array([f for f, g in zip(h.H["F"], h.H["G"]) if g == "helper-skirt"])
def normals(P, F):
    n = np.zeros_like(P); a = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]) if F.shape[1] == 4 else np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); [np.add.at(n, F[:, i], a) for i in range(F.shape[1])]; return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
def compact(P, F, *A):
    u, inv = np.unique(F, return_inverse=True); return (P[u], inv.reshape(F.shape)) + tuple(a[u] for a in A)
def subdiv(P, F, *A):
    """linear quad split; attributes follow"""
    E = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1); ue, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(F.shape); n, m = len(P), len(ue); c = np.arange(len(F)) + n + m; mid = lambda a: np.concatenate([a, (a[ue[:, 0]] + a[ue[:, 1]]) / 2, a[F].mean(1)]); e = inv + n; G = np.concatenate([np.stack([F[:, i], e[:, i], c, e[:, i - 1]], 1) for i in range(4)]); return (mid(P), G) + tuple(mid(a) for a in A)
def edges(F): E = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1); return np.unique(E, axis=0, return_counts=True)
def boundary(F): e, c = edges(F); return e[c == 1]
def smooth(P, F, n=2, k=.5, keep=None):
    e, c = edges(F); P = P.copy(); d = np.zeros(len(P)); np.add.at(d, e[:, 0], 1); np.add.at(d, e[:, 1], 1); b = np.zeros(len(P), bool); b[e[c == 1].ravel()] = True; b = b if keep is None else b | keep
    for _ in range(n): s = np.zeros_like(P); np.add.at(s, e[:, 0], P[e[:, 1]]); np.add.at(s, e[:, 1], P[e[:, 0]]); Q = P + k * (s / d[:, None] - P); Q[b] = P[b]; P = Q
    return P
def loops(F):
    """ordered boundary loops"""
    e = boundary(F); nb = {}
    for a, b in e: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    out = []; seen = set()
    for s in nb:
        if s in seen: continue
        l = [s]; seen.add(s); p = None; c = s
        while True:
            q = [x for x in nb[c] if x != p and x not in seen]
            if not q: break
            p, c = c, q[0]; seen.add(c); l.append(c)
        out.append(np.array(l))
    return out
class Body:
    """measures of one body in the rest pose used by all patterns"""
    def __init__(s, V):
        s.V = V; s.r = h.Rig(V); J = s.r.J; s.J = J; s.T = V[TI]; s.N = normals(s.T, TF - TI[0]); s.W = h.WT[TI]; s.zp = J["pelvis"][2]; s.zn = J["neck"][2]; s.zs = J["l-shoulder"][2]; s.H = V[:13380, 2].max(); s.zw = s.zp + .30 * (s.zn - s.zp); s.zk = J["l-knee"][2]; s.za = J["l-ankle"][2]
        arm = sum(s.W[:, h.BI[b + q]] for q in (".L", ".R") for b in ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist")); s.arm = arm; s.leg = sum(s.W[:, h.BI[b + q]] for q in (".L", ".R") for b in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot"))
        # parameter along the arm (0 shoulder, 1 elbow, 2 wrist), foot of the perpendicular
        s.at = np.zeros(len(s.T)); s.ac = s.T.copy()
        for q, m in (("l", s.T[:, 0] > 0), ("r", s.T[:, 0] <= 0)):
            A, B, C = J[q + "-shoulder"], J[q + "-elbow"], J[q + "-hand"]; p = s.T[m]; t1 = np.clip((p - A) @ (B - A) / ((B - A) @ (B - A)), -.5, 1); t2 = np.clip((p - B) @ (C - B) / ((C - B) @ (C - B)), 0, 1.3); c1 = A + t1[:, None] * (B - A); c2 = B + t2[:, None] * (C - B); u = np.linalg.norm(p - c2, axis=1) < np.linalg.norm(p - c1, axis=1); s.at[m] = np.where(u, 1 + t2, t1); s.ac[m] = np.where(u[:, None], c2, c1)
def top(B, loose=.014, waist=.010, hem=None, cuff=1.97, sleeve=(.012, .016), vneck=None, sub=1, flare=0.0, name="top", topz=.012, hold=None):
    """jacket, blouse or the upper part of a kimono: torso + sleeves"""
    T, N, z = B.T, B.N, B.T[:, 2]; hem = B.zp - .03 * B.H if hem is None else hem; off = loose + waist * np.exp(-((z - B.zw) / (.16 * B.H)) ** 2); a = np.clip((B.arm - .5) * 2, 0, 1) * (B.at > .12)
    P = T + N * off[:, None]; tt = np.clip(B.at / 2, 0, 1); rad = T - B.ac; rl = np.linalg.norm(rad, axis=1, keepdims=True); want = rl + sleeve[0] + (sleeve[1] - sleeve[0]) * tt[:, None]; S = B.ac + rad / np.maximum(rl, 1e-6) * want; P = P * (1 - a[:, None]) + S * a[:, None]
    legm = z < hem; keepv = (z > hem - .035 * B.H) & (B.at < cuff + .12); F0 = TF - TI[0]; ok = keepv[F0].all(1) & ~((B.at[F0] > cuff).all(1)) & ~(z[F0] < hem).all(1)
    if vneck is not None:                                                   # opening: below the line from the side of the neck to the crossing point
        zc = vneck; w = .052 * B.H; ln = zc + (np.abs(T[:, 0]) / w) * (B.zn + .005 - zc); op = (T[:, 1] < B.J["neck"][1]) & (z > ln) & (np.abs(T[:, 0]) < w * 1.3); ok &= ~op[F0].all(1)
    ok &= ~(z[F0] > B.zn + topz * B.H).all(1)
    P, F, W, at, T0 = compact(P, F0[ok], B.W, B.at, T)
    lo = np.abs(P[:, 2]) * 0 + P[:, 2]; m = (lo < hem) & (np.abs(P[:, 0]) < .2 * B.H) & (at < .5); P[m, 2] = hem
    for _ in range(sub): P, F, W, at, T0 = subdiv(P, F, W, at, T0)
    P = smooth(P, F, 3, .5)
    if flare: k = np.clip((B.zw - P[:, 2]) / max(B.zw - hem, 1e-3), 0, 1) * (at < .5); P[:, 0] *= 1 + flare * k; P[:, 1] = P[:, 1] * (1 + flare * k)
    pin = np.clip((P[:, 2] - (B.zn - .028 * B.H)) / (.02 * B.H), 0, 1) * (np.abs(P[:, 0]) < .075 * B.H); pin = pin if hold is None else np.maximum(pin, np.clip((at - hold) / .08, 0, 1)); W = W / W.sum(1, keepdims=True); return dict(name=name, P=P, F=F, W=W, uv=torso_uv(P, F, at, B), pin=pin, at=at, sim=True)
def torso_uv(P, F, at, B):
    """per corner: metres; torso from the front / back, sleeves along the arm"""
    c = P[F].mean(1); n = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); side = np.abs(n[:, 0]) > 1.6 * np.abs(n[:, 1]); arm = at[F].mean(1) > .25; U = np.stack([P[:, 0], P[:, 2]], 1)[F]; U[side] = np.stack([P[:, 1] + .31, P[:, 2]], 1)[F][side]
    for q, sg in (("l", 1), ("r", -1)):
        A, C = B.J[q + "-shoulder"], B.J[q + "-hand"]; d = unit(C - A); e = unit(np.cross(d, [0, 1.0, 0])); g = np.cross(d, e); m = arm & (c[:, 0] * sg > 0); p = P - A; al = p @ d; fr = np.abs(n @ e) > np.abs(n @ g); U[m & fr] = np.stack([p @ g + .13 * sg, -al], 1)[F][m & fr]; U[m & ~fr] = np.stack([p @ e + .57 * sg, -al], 1)[F][m & ~fr]
    return U.reshape(-1, 2)
def legs(B, loose=.018, bottom=None, sub=1, waistz=None, name="trousers", widen=.012):
    T, N, z = B.T, B.N, B.T[:, 2]; bottom = B.zk - .01 if bottom is None else bottom; wz = B.zw if waistz is None else waistz; F0 = TF - TI[0]; k = np.clip((B.zp - z) / max(B.zp - bottom, .01), 0, 1); P = T + N * (loose + widen * k)[:, None]; P[:, 0] = np.where(np.abs(T[:, 0]) < .004, T[:, 0], np.sign(T[:, 0]) * np.maximum(np.abs(P[:, 0]), .003)); ok = (B.arm[F0] < .3).all(1) & ~(z[F0] > wz).all(1) & ~(z[F0] < bottom).all(1); P, F, W = compact(P, F0[ok], B.W); P[P[:, 2] < bottom, 2] = bottom
    for _ in range(sub): P, F, W = subdiv(P, F, W)
    P = smooth(P, F, 3, .5); W = W / W.sum(1, keepdims=True); c = P[F].mean(1); n = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); s = np.abs(n[:, 0]) > np.abs(n[:, 1]); U = np.stack([P[:, 0], P[:, 2]], 1)[F]; U[s] = np.stack([P[:, 1] + .3, P[:, 2]], 1)[F][s]; return dict(name=name, P=P, F=F, W=W, uv=U.reshape(-1, 2), pin=np.clip((P[:, 2] - wz + .05) / .03, 0, 1), sim=False, at=np.zeros(len(P)))
def skirt(B, z0, z1, n=96, m=26, r0=1.06, spread=1.5, pleats=0, depth=.010, name="skirt", wrap=0.0):
    """tube from the waist; cross-section of the hips, pleats in the pattern itself"""
    T = B.T; tors = B.arm < .3; ring = lambda z: T[tors & (np.abs(T[:, 2] - z) < .022 * B.H)]; a = np.linspace(-np.pi, np.pi, n, endpoint=False); P = np.zeros((m, n, 3)); prev = None
    hip = ring(B.zp - .01 * B.H); cy = hip[:, 1].mean(); hx, hy = np.abs(hip[:, 0]).max() * 1.0, np.ptp(hip[:, 1]) / 2; wa = ring(z0); wx, wy = np.abs(wa[:, 0]).max(), np.ptp(wa[:, 1]) / 2; wc = (wa[:, 1].max() + wa[:, 1].min()) / 2
    for i, t in enumerate(np.linspace(0, 1, m)):
        z = z0 + (z1 - z0) * t; k = np.clip((z0 - z) / max(z0 - (B.zp - .01 * B.H), .02), 0, 1); k = k * k * (3 - 2 * k); g = np.clip((B.zp - z) / max(B.zp - z1, .02), 0, 1); rx = (wx * (1 - k) + hx * k) * r0 + .012 * k; ry = (wy * (1 - k) + hy * k) * r0 + .012 * k; rx *= 1 + (spread - 1) * g; ry *= 1 + (spread - 1) * g; c = wc * (1 - k) + cy * k; pl = depth * (.35 + .65 * g) * (np.abs((a * pleats / (2 * np.pi)) % 1 - .5) * 4 - 1) if pleats else 0; P[i] = np.stack([(rx + pl) * np.sin(a), c - (ry + pl) * np.cos(a), np.full(n, z)], 1)
    idx = np.arange(m * n).reshape(m, n); F = np.stack([idx[:-1], idx[1:], np.roll(idx[1:], -1, 1), np.roll(idx[:-1], -1, 1)], 2).reshape(-1, 4); Q = P.reshape(-1, 3); W = near_weights(B, Q, legs_mix=True); L = 2 * np.pi * (hx + hy) / 2; u = (np.arange(n) / n)[None].repeat(m, 0); v = np.linspace(0, z0 - z1, m)[:, None].repeat(n, 1); Uv = np.stack([u * L, -v], 2).reshape(-1, 2)[F]; w = F[:, 3] % n == 0; Uv[w, 2:, 0] += L; pin = np.clip(1 - (np.arange(m)[:, None].repeat(n, 1).ravel()) / 2.0, 0, 1); return dict(name=name, P=Q, F=F, W=W, uv=Uv.reshape(-1, 2), pin=pin, sim=True, at=np.zeros(len(Q)), grid=(m, n))
def near_weights(B, Q, k=12, legs_mix=False):
    W = np.zeros((len(Q), B.W.shape[1]), np.float32); sel = np.nonzero(B.arm < .2)[0]; T = B.T[sel]
    for i in range(0, len(Q), 512): d = np.linalg.norm(Q[i:i + 512, None] - T[None], axis=2); j = np.argpartition(d, k, 1)[:, :k]; w = 1 / (np.take_along_axis(d, j, 1) + .01) ** 2; w /= w.sum(1, keepdims=True); W[i:i + 512] = (B.W[sel][j] * w[..., None]).sum(1)
    if legs_mix:                                                            # between the legs the cloth follows both
        for b in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot"): l, r = h.BI[b + ".L"], h.BI[b + ".R"]; s = W[:, l] + W[:, r]; t = np.clip(Q[:, 0] / (.05 * B.H) * .5 + .5, 0, 1); W[:, l], W[:, r] = s * t, s * (1 - t)
    return W / W.sum(1, keepdims=True)
