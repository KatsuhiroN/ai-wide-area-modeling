"""leaf density of the crowns from many photographs: optical depth against the sky, solved for cells of 0.25 m round the twigs (multiplicative reconstruction)
python leafvol.py report [names]   photo depth / depth of the present leaves per tree ;  python leafvol.py fit names   -> work/trees/v_<name>.npz (P, rho, C)"""
import sys, glob, os, numpy as np, cv2, look2, time; from cover import unmix; from scipy.spatial import cKDTree
W = "../work/trees/"; S = .25; A1 = .0068; mode = sys.argv[1]
def load(n):
    z = dict(np.load(W + "t_%s.npz" % n))
    if os.path.exists(W + "g_%s.npz" % n): z.update({k: v for k, v in np.load(W + "g_%s.npz" % n).items()})
    return z
ALL = {os.path.basename(f)[2:-4]: load(os.path.basename(f)[2:-4]) for f in glob.glob(W + "t_*.npz")}; NN = {n: z["N"].astype(float)[::2] for n, z in ALL.items()}; CEN = {n: np.r_[np.median(N, 0)] for n, N in NN.items()}
import re; src = open("../blender/forest.py", encoding="utf8").read(); DENSE = eval(re.search(r"^DENSE = (dict\(.*?\))", src, re.M).group(1))
_m = {}
def mask(f):
    """leaf fraction (summed table) and colour of a panorama: sky is blue or blown out"""
    if f not in _m:
        if len(_m) > 46: _m.pop(next(iter(_m)))
        e = look2.eq(f)[:1400].astype(np.float32); a, t, sky, bl = unmix(e, .5); X = np.where((a > .35) & ~sky & (e[..., 0] - e[..., 2] > 14), 1.0, 0).astype(np.float32)
        hf = lambda a: cv2.resize(np.asarray(a, np.float32), (2048, 700), interpolation=cv2.INTER_AREA); wr = lambda a: (lambda q: cv2.integral(np.concatenate([q, q[:, :128]], 1)))(hf(a))
        _m[f] = (wr(a.astype(np.float32)), wr((~sky).astype(np.float32)), wr(X), [wr(e[..., k] * X) for k in range(3)], wr(t.astype(np.float32)), wr(bl.astype(np.float32)))
    return _m[f]
def box(I, x0, x1, y0, y1): return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
def ang(f, P): q = P - look2.FR[f]; d = np.linalg.norm(q, axis=1); return (np.degrees(np.arctan2(q[:, 0], q[:, 1])) % 360), np.degrees(np.arcsin(q[:, 2] / d)), d
def views(c, R):
    F = sorted((np.linalg.norm(look2.FR[f] - c), f) for f in look2.FR); out = []
    for d, f in F:
        if d < max(3.5, .55 * R) or d > 32: continue
        a = ang(f, c[None]); a = np.array([a[0][0], a[1][0]])
        if all(np.hypot((a[0] - o[0] + 180) % 360 - 180, a[1] - o[1]) > 7 or abs(d - o[2]) > .5 * o[2] for o in out): out.append((a[0], a[1], d, f))
        if len(out) >= 44: break
    return [o[3] for o in out]
def solve(n, fit=True):
    z = ALL[n]; N = z["N"].astype(float); r = z["r"]; tw = N[(r < .035) & (N[:, 2] > N[:, 2].min() + .2 * np.ptp(N[:, 2]))]; L = z["L"].astype(float) if "L" in z else np.zeros((0, 3)); c = tw.mean(0); R = np.percentile(np.linalg.norm(tw - c, axis=1), 90)
    lo, hi = tw.min(0) - .6, tw.max(0) + .6; G = np.stack(np.meshgrid(*[np.arange(a, b, S) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3); d_ = cKDTree(tw).query(G)[0]; ok = d_ < .62; dl = cKDTree(L).query(G)[0] if len(L) else np.full(len(G), 9.0); G = G[ok | (dl < .3)]; thick = N[r > .06]
    if len(thick): G = G[cKDTree(thick).query(G)[0] > .28]
    cu = cKDTree(L).query_ball_point(G, S * .62, return_length=True) if len(L) else np.zeros(len(G)); now = np.zeros(len(G)); 
    if len(L): i = cKDTree(G).query(L)[1]; now = np.bincount(i, minlength=len(G)) * A1 / S ** 2 * DENSE.get(n, 1.0)
    F = views(c, R); V = []; oth = [m for m in NN if m != n and np.linalg.norm(CEN[m][:2] - c[:2]) < 45]; st = [0, 0]
    for f in F:
        h, e, d = ang(f, G); dm = np.median(d); dl_ = np.degrees(S / dm); m_ = mask(f); near = d > .35 * dm; bx = np.floor(h / dl_).astype(int); by = np.floor((e + 90) / dl_).astype(int); key = bx * 100000 + by; u, inv = np.unique(key, return_inverse=True); ux, uy = u // 100000, u % 100000
        px = 2048 / 360; x0 = np.clip((ux * dl_ * px).astype(int), 0, 2047); x1 = np.clip(x0 + max(2, int(round(dl_ * px))), 0, 2048 + 127); y1 = np.clip(((90 - (uy * dl_ - 90)) * px).astype(int), 2, 700); y0 = np.clip(y1 - max(2, int(round(dl_ * px))), 0, 698); ar = np.maximum((x1 - x0) * (y1 - y0), 1); cv = box(m_[0], x0, x1, y0, y1) / ar; ns = box(m_[1], x0, x1, y0, y1) / ar; tv = box(m_[4], x0, x1, y0, y1) / ar; bl = box(m_[5], x0, x1, y0, y1) / ar
        al = np.clip(cv + tv, 0, .97); tau = -np.log(1 - al); sh_ = cv / np.maximum(cv + tv, 1e-6); occ = np.zeros(len(u), bool)
        for q in oth + [None]:
            Q = NN[q] if q else N[r > .05]
            if q and np.linalg.norm(CEN[q][:2] - look2.FR[f][:2]) > 60 or len(Q) == 0: continue
            hh, ee, dd = ang(f, Q); s = max(1, int(np.ceil(len(Q) / 6000))); k = np.floor(hh / dl_).astype(int) * 100000 + np.floor((ee + 90) / dl_).astype(int); occ |= np.isin(u, k)
        wood = np.zeros(len(u), bool); up = ~occ & (ns < .97) & (y1 < 697) & (bl < .25); inr = (y1 < 697) & (bl < .25); V.append((f, inv, tau * sh_, up, inr, (cv, al, x0, x1, y0, y1), tau * (1 - sh_))); t = np.bincount(inv, now, len(u)); st[0] += tau[up].sum(); st[1] += np.minimum(t, 3.5)[up].sum()
    if not fit: return n, len(L), len(G), len(F), sum(v[3].sum() for v in V), st[0] / max(st[1], 1e-6), G, now
    def rec(k):
        rho = np.full(len(G), .06)
        for it in range(40):
            num, den = np.zeros(len(G)), np.zeros(len(G)) + 1e-6
            for v in V:
                inv, tau, up, inr = v[1], v[k], v[3], v[4]; t = np.bincount(inv, rho, len(tau)); g = np.log((tau + .02) / (t + .02)); w = np.where(up, 1.0, np.where(inr & (g < 0), 1.0, 0.0)); num += (w * np.clip(g, -1.2, 1.2))[inv]; den += w[inv]
            rho = np.clip(rho * np.exp(.8 * num / den), 1e-5, 1.5)
        return rho
    rho, rtw = rec(2), rec(6)
    inf = np.zeros(len(G)); [np.add(inf, (up)[inv], out=inf) for f, inv, tau, up, inr, *_ in V]
    C = np.zeros((len(G), 3)); wt = np.zeros(len(G)) + 1e-6                                       # colour of the leaf pixels, less weight near the sun
    for f, inv, tau, up, inr, (cv, ns, x0, x1, y0, y1), _ in V:
        m_ = mask(f); wx = box(m_[2], x0, x1, y0, y1); col = np.stack([box(q, x0, x1, y0, y1) for q in m_[3]], 1) / np.maximum(wx, 1)[:, None]; h = ang(f, G)[0]; w = np.clip(np.abs((h - 199.5 + 180) % 360 - 180) / 90, .02, 1) * (wx / np.maximum((x1 - x0) * (y1 - y0), 1) > .15)[inv]; C += col[inv] * w[:, None]; wt += w
    C /= wt[:, None]; k = inf >= 3; cc = lambda a: np.corrcoef(np.concatenate([1 - np.exp(-np.bincount(v[1], a, len(v[2])))[v[3]] for v in V]), np.concatenate([(v[5][0] if a is not rtw else v[5][1] - v[5][0])[v[3]] for v in V]))[0, 1] if sum(v[3].sum() for v in V) > 30 else 0; print("%-5s cells %6d views %2d informed %.2f  depth now %.0f fitted %.0f  twigs %.0f  corr %.2f -> %.2f (twigs %.2f)  colour %s" % (n, len(G), len(F), k.mean(), .58 * now[k].sum(), rho[k].sum(), rtw[k].sum(), cc(now), cc(rho), cc(rtw), np.average(C, axis=0, weights=rho).astype(int)), flush=True); np.savez(W + "v_%s.npz" % n, P=G.astype(np.float32), rho=rho.astype(np.float32), rtw=rtw.astype(np.float32), inf=inf.astype(np.float32), now=now.astype(np.float32), C=(C / 255).astype(np.float32)); return rho
if __name__ == "__main__":
    names = sys.argv[2:] or [n for n, z in ALL.items() if str(z["kind"]) in ("maple", "broad")]
    for n in names:
        t = time.time()
        if mode == "fit": solve(n)
        else: q = solve(n, False); print("%-5s leaves %6d cells %6d views %2d bins %6d  photo / model depth %.2f   %.0f s" % (*q[:6], time.time() - t), flush=True)
