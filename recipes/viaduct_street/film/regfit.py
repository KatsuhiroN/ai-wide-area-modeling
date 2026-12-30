"""camera pairs of regimg.py -> similarity B -> model that varies smoothly along the route.   at(file)(x) -> s, R, t       python regfit.py <pass> = report"""
import sys, os, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools"]; from reg0 import umeyama; import route as RT
def pairs(Z, s, d=12.0):
    """camera centres and points at d metres along their axes, in both frames"""
    X, RX, B, RB = Z["X"], Z["RX"], Z["B"], Z["RB"]; P, Q, I = [X], [B], [np.arange(len(X))]
    for a in range(3):
        for e in (-1, 1): P.append(X + e * d * RX[:, :, a]); Q.append(B + e * d / s * RB[:, :, a]); I.append(np.arange(len(X)))
    return np.vstack(P), np.vstack(Q), np.concatenate(I)
def clean(Z, thr=3.0, it=4000):
    """similarity that most cameras agree with"""
    X, B = Z["X"], Z["B"]; rg = np.random.default_rng(0); best = None
    for _ in range(it):
        i = rg.choice(len(X), 3, replace=False); s, R, t = umeyama(B[i], X[i])
        if not .2 < s < .5: continue
        e = np.linalg.norm(s * B @ R.T + t - X, axis=1); g = e < thr
        if best is None or g.sum() > best.sum(): best = g
    for _ in range(5): s, R, t = umeyama(B[best], X[best]); e = np.linalg.norm(s * B @ R.T + t - X, axis=1); best = e < thr
    return best, s, R, t
def at(path, sig=45.0, verbose=False):
    Z = dict(np.load(path)); g, s, R, t = clean(Z); Z = {k: v[g] for k, v in Z.items()}; ln = RT.inv(Z["X"][:, :2])[0]; w0 = np.sqrt(np.minimum(Z["n"], 80.0))
    def loc(x, skip=None):
        s0 = float(RT.inv(np.asarray(x)[None, :2])[0][0]); w = w0 * np.exp(-((ln - s0) / sig) ** 2 / 2) + 1e-4 * w0; w = w if skip is None else np.where(np.arange(len(w)) == skip, 0, w); s_, k = s, np.ones(len(w))
        for _ in range(6): P, Q, I = pairs(Z, s_); s_, R_, t_ = umeyama(Q, P, (w * k)[I]); e = np.linalg.norm(s_ * Z["B"] @ R_.T + t_ - Z["X"], axis=1); k = 1 / (1 + (e / .15) ** 2)
        return s_, R_, t_
    if verbose:
        e = []
        for i in range(len(ln)): s_, R_, t_ = loc(Z["X"][i], i); e.append((np.linalg.norm(s_ * Z["B"][i] @ R_.T + t_ - Z["X"][i]), np.degrees(np.arccos(np.clip((np.trace(R_ @ Z["RB"][i] @ Z["RX"][i].T) - 1) / 2, -1, 1)))))
        e = np.array(e); print("cameras kept %d of %d; global scale %.4f; left-out error: place median %.2f m 90%% %.2f m, turn median %.2f deg 90%% %.2f deg" % (g.sum(), len(g), s, *np.percentile(e[:, 0], [50, 90]), *np.percentile(e[:, 1], [50, 90]))); [print("  s %4d scale %.4f cams %d" % (q, loc(np.append(RT.P(np.array([float(q)]), np.array([0.]))[0], 0))[0], (abs(ln - q) < 45).sum())) for q in range(0, 740, 90)]
    return loc
if __name__ == "__main__": at("anim/reg_img_%s.npz" % sys.argv[1], verbose=True)
