"""Tyre smoke as volume grids, one file per film frame: blender -b --factory-startup -P chase/smoke.py -- shot[,shot] [frame step]
puffs are born at the contact patches of sliding tyres, slow down, rise and spread; their sum is folded and eaten by a rising noise field (cauliflower edges)"""
import sys, os, time; sys.path[:0] = ["chase", "tools"]; import numpy as np, openvdb as vdb, shots as SH
RATE, LIFE = 48.0, 3.6; WB = dict(hero=((1.34, .82), (-1.33, .845)), pc1=((1.425, .775), (-1.425, .775)), pc2=((1.425, .775), (-1.425, .775)), lorry=((3.2, 1.02), (-3.2, 1.0)))
rng = np.random.default_rng(3); WIND = np.array([.55, -.20])
def tile(n=96, beta=3.4, seed=1):
    r = np.random.default_rng(seed); f = np.fft.fftfreq(n) * n; k = np.sqrt(sum(q ** 2 for q in np.meshgrid(f, f, np.fft.rfftfreq(n) * n, indexing="ij"))); k[0, 0, 0] = 1; a = np.fft.rfftn(r.normal(size=(n, n, n))) * k ** (-beta / 2) * (k > 1.5); a = np.fft.irfftn(a, s=(n, n, n)); return (a / a.std()).astype(np.float32)
N = [tile(seed=q) for q in (1, 2, 3)]; Nf = tile(beta=2.7, seed=7)
def samp(V, x, y, z, per):
    """periodic trilinear lookup, period in metres"""
    n = V.shape[0]; o = 0; c = []
    for q in (x, y, z): u = np.mod(q * (n / per), n); i = u.astype(np.int32); c.append((i % n, (i + 1) % n, (u - i).astype(np.float32)))
    (a0, a1, fa), (b0, b1, fb), (c0, c1, fc) = c; return ((V[a0, b0, c0] * (1 - fc) + V[a0, b0, c1] * fc) * (1 - fb) + (V[a0, b1, c0] * (1 - fc) + V[a0, b1, c1] * fc) * fb) * (1 - fa) + ((V[a1, b0, c0] * (1 - fc) + V[a1, b0, c1] * fc) * (1 - fb) + (V[a1, b1, c0] * (1 - fc) + V[a1, b1, c1] * fc) * fb) * fa
def births():
    """t, x, y, z, vx, vy, vz, mass, size of every puff of the whole film"""
    T = SH.T; B = []
    for n, ((xf, yf), (xr, yr)) in WB.items():
        sl = SH.D[n + "__slip"]; h = np.radians(SH.D[n + "__h"]); p = SH.D[n + "__p"]; v = np.gradient(p[:, :2], T, axis=0)
        for k, (x, y) in enumerate(((xf, yf), (xf, -yf), (xr, yr), (xr, -yr))):
            for t in np.arange(T[0], T[-1], 1 / RATE) + rng.uniform(0, 1 / RATE):
                i = int((t - T[0]) * 120); s = sl[min(i, len(T) - 1), k] if i < len(T) else 0
                if s < .10: continue
                F = np.array([np.sin(h[i]), np.cos(h[i])]); L = np.array([-F[1], F[0]]); c = p[i, :2] + F * x + L * y; sp = np.linalg.norm(v[i]); spin = 3.4 * np.exp(-(sp / 5) ** 2) * (n == "hero"); u = v[i] * .28 - F * spin * rng.uniform(.5, 1.2) + rng.normal(0, .45, 2); B.append((t, *c, p[i, 2] + .10, *u, rng.uniform(.25, .75) + spin * .12, s ** 1.4 * (1.0 + .05 * min(sp, 14)) * rng.uniform(.6, 1.3) * (.7 if n == "lorry" else .32 if n == "pc1" and t < 10 else .38 if n == "pc1" else 1), rng.uniform(.8, 1.25)))
    return np.array(B)
BI = births(); print("SMOKE puffs", len(BI), flush=True)
def field(t, eye, vox=.10, far=75.0):
    a = t - BI[:, 0]; m = (a > 0) & (a < LIFE); b, a = BI[m], a[m]
    if not len(b): return None
    tau = .32; d = tau * (1 - np.exp(-a / tau)); c = b[:, 1:4] + b[:, 4:7] * d[:, None]; c[:, :2] += WIND * a[:, None] * .8; r = (.17 + .62 * (1 - np.exp(-a / .8)) + .20 * a) * b[:, 8]; c[:, 2] += .26 * a + r * .45; rho = 2.1 * b[:, 7] * (.17 / r) ** 1.55 * np.clip((LIFE - a) / 1.6, 0, 1) * np.clip(a / .06, 0, 1); k = np.hypot(c[:, 0] - eye[0], c[:, 1] - eye[1]) < far; c, r, rho = c[k], r[k], rho[k]
    if not len(c): return None
    lo = (c - 1.9 * r[:, None]).min(0) - .4; hi = (c + 1.9 * r[:, None]).max(0) + .4; lo[2] = max(lo[2], b[:, 3].min() - .25); vol = np.prod(hi - lo); vox = max(vox, (vol / 9e6) ** (1 / 3)); q = 2 * vox; org = np.floor(lo / q) * q; n = np.ceil((hi - org) / q).astype(int) + 1; S = np.zeros(n, np.float32)
    for p, R, w in zip((c - org) / q, r / q, rho):                                                       # coarse sum of soft balls
        i0 = np.maximum(np.floor(p - 1.9 * R).astype(int), 0); i1 = np.minimum(np.ceil(p + 1.9 * R).astype(int) + 1, n)
        if (i1 <= i0).any(): continue
        g = [np.exp(-1.1 * ((np.arange(l, u) - e) / R) ** 2).astype(np.float32) for l, u, e in zip(i0, i1, p)]; S[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += w * g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
    f = 2 * n - 2; ix = np.argwhere(np.repeat(np.repeat(np.repeat(S > .012, 2, 0), 2, 1), 2, 2)[:f[0], :f[1], :f[2]]); X = org + ix * vox + vox * .5; x, y, z = X.T; zz = z - .75 * t; xx, yy = x - WIND[0] * t, y - WIND[1] * t; A = .34; w = [samp(N[j], xx, yy, zz, 4.2) for j in range(3)]; P = (X + np.stack(w, 1) * A * np.array([1, 1, .7]) - org) / q - .25; P = np.clip(P, 0, np.array(n) - 1.001); i = P.astype(int); u = (P - i).astype(np.float32); s = 0
    for a_ in (0, 1):
        for b_ in (0, 1):
            for c_ in (0, 1): s = s + S[i[:, 0] + a_, i[:, 1] + b_, i[:, 2] + c_] * (u[:, 0] if a_ else 1 - u[:, 0]) * (u[:, 1] if b_ else 1 - u[:, 1]) * (u[:, 2] if c_ else 1 - u[:, 2])
    e = .5 + .5 * np.clip(.62 * samp(N[0], xx + 9, yy, zz, 2.3) + .42 * samp(Nf, xx, yy + 5, zz - .3 * t, 1.5), -1.6, 1.6) / 1.2; s = s * np.clip((s * 2.2 + e - .62) / .42, 0, 1) * (.35 + 1.0 * np.clip(e, 0, 1.2)); out = np.zeros(f, np.float32); out[ix[:, 0], ix[:, 1], ix[:, 2]] = np.where(s > .01, np.minimum(s, 9.0), 0); return org, vox, out
def write(path, r):
    g = vdb.FloatGrid(); g.name = "density"; g.gridClass = vdb.GridClass.FOG_VOLUME
    if r is not None: g.copyFromArray(r[2], tolerance=.004); T = vdb.createLinearTransform([[r[1], 0, 0, 0], [0, r[1], 0, 0], [0, 0, r[1], 0], [*(r[0] + r[1] / 2), 1]]); g.transform = T
    vdb.write(path, grids=[g])
if __name__ == "__main__":
    A = sys.argv[sys.argv.index("--") + 1:]; step = int(A[1]) if len(A) > 1 else 1; t0 = time.time()
    for sh in SH.S:
        if A[0] != "all" and sh["name"] not in A[0].split(","): continue
        k, T = SH.times(sh); pk = 0; near = [np.array(sh["cam"](t, float(np.clip(q / max(sh["n"] - 1, 1), 0, 1)), q)[0], float) for q, t in zip(k, T)]; n = 0
        for q, t, e in zip(k, T, near):
            f = "chase/vdb/%s_%04d.vdb" % (sh["name"], q + 1)
            if step > 1 and q % step: 
                continue
            r = field(t, e); write(f, r); n += r is not None; pk = max(pk, 0 if r is None else float(np.percentile(r[2][r[2] > 0], 95)) if (r[2] > 0).any() else 0)
        print("SMOKE %s %d frames with smoke, density %.2f, %.0f s" % (sh["name"], n, pk, time.time() - t0), flush=True)
