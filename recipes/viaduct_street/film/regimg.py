"""registration of the sharp splats by pictures: splats rendered from guessed poses <-> photo at that place (SIFT), depth from the dense cloud, PnP -> pose of the splat camera in the model frame
 python anim/regimg.py <pass>     pass 0 starts from reg0 + reg_raw, later passes from anim/reg_img_<pass-1>.npz;  result: camera pairs (B raw pose, model pose)"""
import sys, os, time, json, numpy as np, cv2; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools"]; os.chdir(M); import lib, gs, route as RT; from concurrent.futures import ProcessPoolExecutor
SZ, FV = 960, 80.0; FL = SZ / 2 / np.tan(np.radians(FV) / 2)
def start(ps):
    """model frame -> (s, R, t) of the similarity B -> model, at a place"""
    if ps == 0:
        Z = np.load("anim/reg0.npz"); return lambda x: (float(Z["s"]), Z["R"], Z["t"])
    import regfit; return regfit.at("anim/reg_img_%d.npz" % (ps - 1))
def cams(step):
    C = lib.frames()[1]; L = []
    for a, b in ((0, 749), (841, 1226)):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[a:b + 1], axis=0), axis=1))]
        for q in np.arange(3, d[-1] - 3, step):
            f = a + int(np.argmin(abs(d - q))); i0, i1 = max(a, f - 6), min(b, f + 6); v = C[i1] - C[i0]; h = np.degrees(np.arctan2(v[0], v[1])); L += [(f, h, 4.0), (f, h + 180, 4.0)]
    return L
def job(j):
    f, hd, pt, img = j; cv2.setNumThreads(1); ph = lib.view(f, hd, pt, FV, SZ, SZ)[:, :, ::-1]; g = lambda a: cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)); S = cv2.SIFT_create(6000, contrastThreshold=.02); ka, da = S.detectAndCompute(g(np.ascontiguousarray(ph)), None); kb, db = S.detectAndCompute(g(img), None)
    if da is None or db is None or len(kb) < 50: return None
    m = cv2.BFMatcher().knnMatch(db, da, k=2); m = [p for p, q in m if p.distance < .80 * q.distance]
    if len(m) < 20: return None
    pb = np.float32([kb[p.queryIdx].pt for p in m]); pa = np.float32([ka[p.trainIdx].pt for p in m]); F, k = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 2.0, .999, 20000)
    if k is None or k.sum() < 12: return None
    k = k.ravel() > 0; pa, pb = pa[k], pb[k]; c = lib.frames()[1][f]; X = lib.cloud(c[0] - 90, c[0] + 90, c[1] - 90, c[1] + 90, -3, 40, thin=25, rgb=False)[0]; r, u, d = lib.axes(hd, pt); q = X - c; z = q @ d; o = z > 1; q, z = q[o], z[o]; x = SZ / 2 + q @ r / z * FL; y = SZ / 2 - q @ u / z * FL; o = (x > 0) & (x < SZ) & (y > 0) & (y < SZ); x, y, z = x[o], y[o], z[o]; from scipy.spatial import cKDTree; T = cKDTree(np.c_[x, y]); P3, P2 = [], []
    for a, b in zip(pa, pb):
        i = T.query_ball_point(a, 5.0)
        if len(i) < 3: continue
        e = np.sort(z[i]); e0 = e[len(e) // 10]; fr = e[e < e0 * 1.04 + .05]
        if len(fr) < 2 or (e < e0 * 1.04 + .05).mean() < .5: continue
        zz = np.median(fr); P3.append(c + (d + (a[0] - SZ / 2) / FL * r + (SZ / 2 - a[1]) / FL * u) * zz); P2.append(b)
    if len(P3) < 10: return None
    P3, P2 = np.array(P3, np.float64), np.array(P2, np.float64); K = np.array([[FL, 0, SZ / 2], [0, FL, SZ / 2], [0, 0, 1.]]); ok, rv, tv, inl = cv2.solvePnPRansac(P3 - c, P2, K, None, iterationsCount=5000, reprojectionError=4.0, confidence=.9999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 10: return None
    i = inl.ravel(); rv, tv = cv2.solvePnPRefineLM((P3 - c)[i], P2[i], K, None, rv, tv); Rc = cv2.Rodrigues(rv)[0]; return f, len(i), len(P3), c - (Rc.T @ tv).ravel(), Rc.T @ np.diag([1., -1, -1])                                           # place and axes (right, up, back) of the splat camera in the model frame
if __name__ == "__main__":
    ps = int(sys.argv[1]); step = float(sys.argv[2]) if len(sys.argv) > 2 else 14; t0 = time.time(); at = start(ps); L = cams(step); C = lib.frames()[1]; K = []; BP = []; Y = np.diag([1., -1, -1])
    for f, h, p in L: s, R, t = at(C[f]); BP.append((R.T @ (C[f] - t) / s, R.T @ gs.rot(h, p)))
    last = None
    for i, (x, R) in enumerate(BP): q = gs.quat(Y @ R); q = -q if last is not None and q @ last < 0 else q; last = q; K.append(dict(time=i / 24, position=(Y @ x).tolist(), rotation=q.tolist(), focal_length_mm=float(24 / (2 * np.tan(np.radians(FV) / 2))), easing=0))
    json.dump(dict(version=4, clip_duration=len(K) / 24, keyframes=K), open("anim/t/ri.json", "w")); print(gs.render("anim/t/ri.json", "anim/t/ri_%d.mp4" % ps, 0, SZ, SZ, 8, ply="splats.ply")[0], "%.0f s" % (time.time() - t0), flush=True)
    v = cv2.VideoCapture("anim/t/ri_%d.mp4" % ps); G = [v.read()[1] for _ in L]; os.makedirs("anim/t/ri", exist_ok=True); [cv2.imwrite("anim/t/ri/%d_%03d.jpg" % (ps, i), np.hstack([cv2.resize(G[i], (480, 480)), cv2.resize(lib.view(*L[i], FV, 480, 480)[:, :, ::-1], (480, 480))])) for i in range(0, len(L), max(1, len(L) // 8))]
    with ProcessPoolExecutor(12) as ex: O = list(ex.map(job, [(*l, g) for l, g in zip(L, G)]))
    k = [i for i, o in enumerate(O) if o]; print("solved %d of %d, inliers median %d" % (len(k), len(L), np.median([O[i][1] for i in k])), "%.0f s" % (time.time() - t0)); np.savez("anim/reg_img_%d.npz" % ps, f=[O[i][0] for i in k], n=[O[i][1] for i in k], X=[O[i][3] for i in k], RX=[O[i][4] for i in k], B=[BP[i][0] for i in k], RB=[BP[i][1] for i in k])
    d = np.array([np.linalg.norm(O[i][3] - C[O[i][0]]) for i in k]); print("offset of the guess: median %.2f m, 90%% %.2f m" % tuple(np.percentile(d, [50, 90])))
