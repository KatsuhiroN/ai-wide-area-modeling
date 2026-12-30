"""Car bodies defined by formulas: a smooth scalar field F(x, y, z) (0 on the skin), meshed with OpenVDB, every vertex pulled back on F = 0 and shaded with the gradient of F;
glass, lamps, panel gaps and paint borders are cut exactly along the zero lines of other fields.  x forward, y left, z up, origin on the ground under the middle of the wheelbase."""
import numpy as np, openvdb
def curve(pts, sm=.05, x0=-3., x1=3., d=.002):
    """smooth line through control points (x, v): linear interpolation blurred with a gaussian (sm metres), C-infinity"""
    p = np.array(sorted(pts), float); g = np.arange(x0, x1, d); v = np.interp(g, p[:, 0], p[:, 1]); s0, s1 = (p[1, 1] - p[0, 1]) / (p[1, 0] - p[0, 0]), (p[-1, 1] - p[-2, 1]) / (p[-1, 0] - p[-2, 0]); v = np.where(g < p[0, 0], p[0, 1] + (g - p[0, 0]) * s0, np.where(g > p[-1, 0], p[-1, 1] + (g - p[-1, 0]) * s1, v))
    for _ in range(2): n = int(4 * sm / d); k = np.exp(-(np.arange(-n, n + 1) * d / sm) ** 2 / 2); k /= k.sum(); w = np.pad(v, n, mode="reflect", reflect_type="odd"); v = np.convolve(w, k, "valid")
    return lambda x: np.interp(x, g, v)
def smax(a, b, k): return k * np.logaddexp(a / k, b / k)
def smin(a, b, k): return -k * np.logaddexp(-a / k, -b / k)
def sp(x, k): return k * np.logaddexp(0, x / k)                          # soft max(x, 0)
def bell(x, s): return np.exp(-(x / s) ** 2)
def sig(x, k): return 1 / (1 + np.exp(-np.clip(x / k, -40, 40)))
def poly(P, x, y, r=0.0):
    """signed distance to a closed polygon, corners rounded by r (negative inside)"""
    P = np.asarray(P, float); d = np.full(np.broadcast(x, y).shape, 1e9); s = np.ones(d.shape); n = len(P)
    if r:                                                                 # shrink, then grow by r
        Q = []; A = .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]); P = P if A > 0 else P[::-1]
        for i in range(n): a, b, c = P[i - 1], P[i], P[(i + 1) % n]; u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b); nu, nv = np.array([-u[1], u[0]]), np.array([-v[1], v[0]]); Q.append(b + r * (nu + nv) / max(1 + nu @ nv, .15))
        P = np.array(Q)
    for i in range(n):
        a, b = P[i], P[i - 1]; e = b - a; wx, wy = x - a[0], y - a[1]; h = np.clip((wx * e[0] + wy * e[1]) / (e @ e), 0, 1); d = np.minimum(d, (wx - e[0] * h) ** 2 + (wy - e[1] * h) ** 2); c1, c2, c3 = y >= a[1], y < b[1], e[0] * wy > e[1] * wx; f = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3); s = np.where(f, -s, s)
    return s * np.sqrt(d) - r
def line(P, x, y):
    """distance to an open polyline"""
    P = np.asarray(P, float); d = np.full(np.broadcast(x, y).shape, 1e9)
    for a, b in zip(P[:-1], P[1:]): e = b - a; wx, wy = x - a[0], y - a[1]; h = np.clip((wx * e[0] + wy * e[1]) / (e @ e), 0, 1); d = np.minimum(d, (wx - e[0] * h) ** 2 + (wy - e[1] * h) ** 2)
    return np.sqrt(d)
def sline(P, x, y):
    """signed distance to an open polyline: the sign tells the side of the nearest segment"""
    P = np.asarray(P, float); sh = np.broadcast(x, y).shape; d = np.full(sh, 1e9); s = np.ones(sh)
    for a, b in zip(P[:-1], P[1:]): e = b - a; wx, wy = x - a[0], y - a[1]; h = np.clip((wx * e[0] + wy * e[1]) / (e @ e), 0, 1); q = (wx - e[0] * h) ** 2 + (wy - e[1] * h) ** 2; m = q < d; d = np.where(m, q, d); s = np.where(m, np.where(e[0] * wy - e[1] * wx > 0, 1.0, -1.0), s)
    return s * np.sqrt(d)
def smooth_line(P, n=8, it=3):
    P = np.asarray(P, float)
    for _ in range(it): Q = np.empty((2 * len(P) - 2, 2)); Q[0::2] = .75 * P[:-1] + .25 * P[1:]; Q[1::2] = .25 * P[:-1] + .75 * P[1:]; P = np.vstack([P[:1], Q, P[-1:]])
    return P
class Body:
    def __init__(s, F, lo, hi, h=.012):
        s.F = F; ax = [np.arange(a, b + h, h) for a, b in zip(lo, hi)]; A = np.empty([len(a) for a in ax], np.float32); Y, Z = np.meshgrid(ax[1], ax[2], indexing="ij")
        for i in range(0, len(ax[0]), 24): x = ax[0][i:i + 24]; A[i:i + 24] = F(x[:, None, None], Y[None], Z[None])
        g = openvdb.FloatGrid(); g.background = 1.0; g.copyFromArray(np.clip(A, -.1, .1)); V, Q = g.convertToQuads(0.0); V = np.asarray(V, float) * h + np.array([a[0] for a in ax]); Q = np.asarray(Q, int)
        s.V = V; s.project(8); q = Q[:, ::-1]; d = np.linalg.norm(s.V[q[:, 0]] - s.V[q[:, 2]], axis=1) < np.linalg.norm(s.V[q[:, 1]] - s.V[q[:, 3]], axis=1); s.T = np.vstack([np.where(d[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]), np.where(d[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])]); n = s.grad(s.V[s.T].mean(1)); a = s.V[s.T]
        if ((np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * n).sum(1) < 0).mean() > .5: s.T = s.T[:, ::-1]
        s.lab = np.zeros(len(s.T), int); s.names = ["paint"]
    def grad(s, P, e=5e-4):
        x, y, z = P.T; F = s.F; g = np.stack([F(x + e, y, z) - F(x - e, y, z), F(x, y + e, z) - F(x, y - e, z), F(x, y, z + e) - F(x, y, z - e)], 1) / (2 * e); s._g = np.linalg.norm(g, axis=1); return g / np.maximum(s._g, 1e-9)[:, None]
    def project(s, n=3, i0=0):
        for _ in range(n): P = s.V[i0:]; g = s.grad(P); f = s.F(*P.T); s.V[i0:] = P - g * np.clip(f / np.maximum(s._g, .3), -.01, .01)[:, None]
    def split(s, g):
        """cut all triangles along g = 0; g is a function of (x, y, z)"""
        v = g(*s.V.T); v = np.where(np.abs(v) < 2e-5, 2e-5, v); T = s.T; S = v[T] > 0; k = S.sum(1); one = (k == 1) | (k == 2); t = T[one]; l = s.lab[one]
        if not len(t): return
        S = S[one]; odd = np.where(k[one] == 1, np.argmax(S, 1), np.argmin(S, 1)); r = np.arange(len(t)); a, b, c = t[r, odd], t[r, (odd + 1) % 3], t[r, (odd + 2) % 3]; E = np.vstack([np.sort(np.stack([a, b], 1), 1), np.sort(np.stack([a, c], 1), 1)]); u, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel(); w = v[u[:, 0]] / (v[u[:, 0]] - v[u[:, 1]]); P = s.V[u[:, 0]] + (s.V[u[:, 1]] - s.V[u[:, 0]]) * w[:, None]; n0 = len(s.V); s.V = np.vstack([s.V, P]); s.project(1, n0); i1, i2 = inv[:len(t)] + n0, inv[len(t):] + n0
        s.T = np.vstack([T[~one], np.stack([a, i1, i2], 1), np.stack([i1, b, c], 1), np.stack([i1, c, i2], 1)]); s.lab = np.r_[s.lab[~one], l, l, l]
    def region(s, name, g, only=None):
        """triangles inside g < 0 get the label name (only: list of labels that may be replaced)"""
        s.split(g); c = s.V[s.T].mean(1); m = g(*c.T) < 0
        if only: m &= np.isin(s.lab, [s.names.index(o) for o in only if o in s.names])
        if name not in s.names: s.names.append(name)
        s.lab[m] = s.names.index(name); return s
    def gap(s, d, mask, w=.005, only=("paint",)):
        """panel gap along the zero line of the signed field d, only where mask < 0: first cut on the line itself, then the two edges"""
        s.split(lambda x, y, z: np.where(mask(x, y, z) < .02, d(x, y, z), 1.0)); return s.region("gap", lambda x, y, z: np.maximum(np.abs(d(x, y, z)) - w / 2, mask(x, y, z)), only)
    def part(s, name):
        """(V, T, N) of one label, vertices compacted"""
        t = s.T[s.lab == s.names.index(name)]; u, inv = np.unique(t, return_inverse=True); V = s.V[u]; return V, inv.reshape(-1, 3), s.grad(V)
def rim(T):
    """ordered boundary edges (a -> b) of a triangle set"""
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); k = E.min(1) * 10 ** 7 + E.max(1); u, c = np.unique(k, return_counts=True); return E[np.isin(k, u[c == 1])]
def bucket(V, T, off):
    """copy of a surface patch moved by off (n x 3 or 3) with walls to the old rim: the housing behind a lamp glass"""
    W = V + off; E = rim(T); n = len(V); return np.vstack([V, W]), np.vstack([T + n, np.stack([E[:, 0], E[:, 1], E[:, 1] + n], 1), np.stack([E[:, 0], E[:, 1] + n, E[:, 0] + n], 1)])
def pocket(V, T, f):
    """cavity behind an opening: the cut-out patch pushed inwards by f(V) -> V2, with walls from the rim"""
    W = f(V.copy()); E = rim(T); n = len(V); return np.vstack([V, W]), np.vstack([T + n, np.stack([E[:, 0], E[:, 1], E[:, 1] + n], 1), np.stack([E[:, 0], E[:, 1] + n, E[:, 0] + n], 1)])
def loops(E):
    nx = {int(a): int(b) for a, b in E}; out = []
    while nx:
        a, b = nx.popitem(); L = [a, b]
        while b in nx: b = nx.pop(b); L.append(b)
        out.append(L)
    return out
