"""Places that are in the sun in the photographs -> blender/data/sunlit.npz (used by scene.prune: no leaf may stand between them and the sun).
 python sunlit.py sheet[,sheet..] [debug.jpg view,view ..]      needs the pixel maps (MAP=1) of the renders of these sheets
 A point counts as lit when the photograph is much brighter there than the shaded parts of the same material nearby, or much brighter than the calibrated model."""
import sys, os, json, numpy as np, cv2, look2
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); lin = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
HD, EL = 199.5, 14.0; a, e = np.radians(HD), np.radians(EL); S = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); U = np.array([np.cos(a), -np.sin(a), 0]); W = np.cross(U, S); CELL = .10
SKIP = ("leaf_", "lf_", "lv_", "gx_", "glass", "sign_", "page", "white", "paper", "lamp", "art_", "letter", "bark", "needle", "fern", "shide", "alu", "steel", "chrome", "v_", "ivy", "sasa", "twig", "cloud", "litter_tc", "moss_tc", "rafter_wt", "blk_wt", "grass", "yellow", "orange", "dark_in", "map_")
def views(sh):
    for s in sh.split(","):
        for i, v in enumerate(json.load(open(H + "/work/keys_%s.json" % s))):
            m = H + "/work/r/%s_%d_m.npz" % (s, i); r = cv2.imread(H + "/work/r/%s_%d.png" % (s, i))
            if r is None or not os.path.exists(m): continue
            h, w = r.shape[:2]; f, hd, pt, fv = v.split(":")[:4]; p = look2.view(int(f), float(hd), float(pt), float(fv), w, h); yield s, i, v, p, r[:, :, ::-1], np.load(m, allow_pickle=True)
FORCE = {("30:270", "roof_green_b"): .085, ("30:270", "roof_green"): .085, ("180:330", "asphalt_r"): .13}; V = list(views(sys.argv[1])); Lum = lambda x: lin(cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32) / 255.) @ np.array([.2126, .7152, .0722]); D = []; R = {}
for s, i, v, p, r, m in V:
    st = int(m["step"]); M = m["m"]; h, w = M.shape; g = lambda x: x[st // 2::st, st // 2::st][:h, :w]; Lp, Lr = g(Lum(p)), g(Lum(r)); q = lin(g(cv2.GaussianBlur(p, (0, 0), 1.5)).astype(np.float32) / 255.); D.append((v, M, [str(n) for n in m["names"]], m["p"], Lp, Lr, q[..., 0] / (q[..., 2] + .01), p, st))
    for k in np.unique(M[M >= 0]): c = M == k; R.setdefault(str(m["names"][k]), []).append(np.log((Lp[c] + .004) / (Lr[c] + .004)))
med = {n: float(np.exp(np.clip(np.median(np.concatenate(x)), -.7, .9))) for n, x in R.items()}; P, dbg, PS = [], {}, []
for v, M, nm, X, Lp, Lr, rb, p, st in D:
    lit = np.zeros(M.shape, bool); dist = np.linalg.norm(X - look2.FR[int(v.split(":")[0])]["c"], axis=-1) if isinstance(look2.FR[int(v.split(":")[0])], dict) else np.linalg.norm(X - look2.FR[int(v.split(":")[0])], axis=-1)
    for k in np.unique(M[M >= 0]):
        if any(nm[k].startswith(q) or q in nm[k] for q in SKIP): continue
        c = M == k
        if c.sum() < 12: continue
        lo = np.where(c, Lp, np.nan); hh, ww = c.shape; L = np.full(c.shape, np.nan); T = 24
        for y in range(0, hh, T):
            for x in range(0, ww, T):
                q = lo[max(0, y - T):y + 2 * T, max(0, x - T):x + 2 * T]; q = q[np.isfinite(q)]
                if len(q) > 20: L[y:y + T, x:x + T] = np.percentile(q, 25)
        L = np.where(np.isfinite(L), L, np.nanpercentile(lo, 25)); rs = np.nanmedian(np.where(c & (Lp < 1.3 * L), rb, np.nan)); sun = ((Lp > 2.1 * L) & (Lp > .055) & (rb > 1.05 * rs)) | ((Lp > 2.3 * Lr * med[nm[k]]) & (Lp > .10)) | ((Lp > .30) & (Lr < .16)); lit |= c & sun
    shd = np.zeros(M.shape, bool)
    for k in np.unique(M[M >= 0]):
        if any(nm[k].startswith(q) or q in nm[k] for q in SKIP): continue
        c = M == k
        if c.sum() < 12: continue
        a_, b_ = np.log(Lp + .004), np.log(Lr * med[nm[k]] + .004); lr_ = np.percentile(Lr[c], 25); sh_ = (Lr > 2.0 * lr_) & (a_ < b_ - .75) & (Lp < 1.6 * np.percentile(Lp[c], 25)); shd |= c & sh_
    for (v0, n0), th in FORCE.items():                                                       # surfaces under trees whose light pattern is read from the photograph alone
        if not v.startswith(v0): continue
        for k in np.unique(M[M >= 0]):
            if nm[k].endswith(n0): shd |= (M == k) & (Lp < th); lit |= (M == k) & (Lp > 1.9 * th)
    shd &= ~(cv2.dilate(lit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (dist < 32) & (cv2.boxFilter(shd.astype(np.float32), -1, (3, 3)) > .5); PS.append(X[shd]); dbg_s = globals().setdefault("DS", {}); dbg_s[v] = shd
    lit &= (dist < 32) & (cv2.boxFilter(lit.astype(np.float32), -1, (3, 3)) > .5); P.append(X[lit]); dbg[v] = (lit, p, st); print("%-24s lit %5d  shade wanted %5d of %5d" % (v, lit.sum(), shd.sum(), (M >= 0).sum()))
P = np.concatenate(P).astype(float)
def yard(p): return (p[:, 0] > -14.3) & (p[:, 0] < -8.9) & (p[:, 1] > 139.5) & (p[:, 1] < 152.5) & (p[:, 2] < 31) & ~((p[:, 0] > -9.6) & (p[:, 1] > 144.3) & (p[:, 1] < 147.6))          # lies in the shade in frames 583 to 616; pale stones there pass for sunlit
P = P[~yard(P)]; g_ = np.stack(np.meshgrid(np.arange(-14.2, -9, .09), np.arange(139.6, 152.4, .20), np.arange(26.3, 29.0, .09), indexing="ij"), -1).reshape(-1, 3); PS.append(g_[yard(g_)]); A = np.c_[P @ U, P @ W]; t = P @ S; o = A.min(0) - 1; n = np.ceil((A.max(0) + 1 - o) / CELL).astype(int); G = np.full(n, np.inf, np.float32); q = ((A - o) / CELL).astype(int); np.minimum.at(G, (q[:, 0], q[:, 1]), t.astype(np.float32)); K = np.zeros(n, np.int32); np.add.at(K, (q[:, 0], q[:, 1]), 1)
def far(P_, fn):                                                                            # farthest shaded place along the ray, per cell
    A_ = np.c_[P_ @ U, P_ @ W]; q_ = ((A_ - o) / CELL).astype(int); k_ = (q_ >= 0).all(1) & (q_ < n).all(1); F_ = np.full(n, -np.inf, np.float32); np.maximum.at(F_, (q_[k_, 0], q_[k_, 1]), (P_ @ S)[k_].astype(np.float32)); return F_
PS = np.concatenate(PS).astype(float); F = far(PS, None); lk = cv2.erode(np.where(np.isfinite(G), G, 1e6).astype(np.float32), np.ones((3, 3), np.uint8)) <= F + .35; F[lk] = -np.inf; print("shade: points", len(PS), "cells", int(np.isfinite(F).sum()))
if "keep" in sys.argv:                                                                   # shade already asked for earlier stays, except where the new sheets show sun
    sys.argv.remove("keep"); z_ = np.load(H + "/blender/data/sunlit.npz"); F0, o0 = z_["F"], z_["o"]; i_ = np.argwhere(np.isfinite(F0)); r_ = o0 + (i_ + .5) * CELL; q_ = ((r_ - o) / CELL).astype(int); k_ = (q_ >= 0).all(1) & (q_ < n).all(1); np.maximum.at(F, (q_[k_, 0], q_[k_, 1]), F0[i_[k_, 0], i_[k_, 1]]); G0 = z_["G"]; i_ = np.argwhere(np.isfinite(G0)); q_ = ((o0 + (i_ + .5) * CELL - o) / CELL).astype(int); k2 = (q_ >= 0).all(1) & (q_ < n).all(1); np.minimum.at(G, (q_[k2, 0], q_[k2, 1]), G0[i_[k2, 0], i_[k2, 1]]); lk = cv2.erode(np.where(np.isfinite(G), G, 1e6).astype(np.float32), np.ones((3, 3), np.uint8)) <= F + .35; F[lk] = -np.inf; print("kept: shade cells now", int(np.isfinite(F).sum()), "lit cells", int(np.isfinite(G).sum()))
np.savez_compressed(H + "/blender/data/sunlit.npz", G=G, o=o, cell=CELL, S=S, U=U, W=W, F=F); print("points", len(P), "cells", int(np.isfinite(G).sum()))
if len(sys.argv) > 2:
    T = []
    for v in (sys.argv[3].split(",") if len(sys.argv) > 3 else list(dbg)[:12]):
        k = next(x for x in dbg if x.startswith(v)); lit, p, st = dbg[k]; b = cv2.resize(lit.astype(np.uint8), (p.shape[1], p.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; z = p.copy(); e = b ^ (cv2.erode(b.astype(np.uint8), np.ones((5, 5))) > 0); z[e] = (0, 90, 255); b = cv2.resize(DS[k].astype(np.uint8), (p.shape[1], p.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; z[b ^ (cv2.erode(b.astype(np.uint8), np.ones((5, 5))) > 0)] = (255, 40, 200); T.append(z)
    look2.sheet(T, sys.argv[2], 3, list(sys.argv[3].split(",") if len(sys.argv) > 3 else list(dbg)[:12]))
