"""Camera path of the comparison film: eight stretches of the walk, at the height and on the line where the photographer went (there the splats are sharp).
python path.py = cams.json + gs_all.json and a report.   Shots: photo frames from -> to, seconds, caption, heading offsets [(0..1, deg)], pitch [(0..1, deg)]"""
import json, os, sys, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools"]
PW, PH, HFOV, FPS, XF = 632, 864, 75.0, 24, 12
SHOTS = [
 (24, 57, 9.0, "East footpath, piers P0 to P1", [(0, 8), (1, 2)], [(0, 6), (1, 5)]),
 (186, 232, 10.5, "Crossing under the main deck, pier P4", [(0, 0), (.5, 4), (1, 0)], [(0, 3), (1, 6)]),
 (318, 366, 10.5, "Corrugated steel soffit, pier P7", [(0, 0), (.6, -4), (1, 6)], [(0, 6), (1, 4)]),
 (530, 582, 11.0, "Brick promenade near the south end", [(0, 6), (1, 0)], [(0, 3), (1, 6)]),
 (787, 826, 10.0, "West footpath by the warehouse", [(0, -6), (1, 4)], [(0, 4), (1, 3)]),
 (1046, 1094, 10.5, "Portal piers at the side road", [(0, 4), (.6, 6), (1, 0)], [(0, 5), (1, 6)]),
 (1366, 1398, 9.0, "Service stations, piers P3 to P2", [(0, -6), (1, 2)], [(0, 4), (1, 6)]),
 (1452, 1492, 10.0, "Back at the north junction", [(0, 4), (1, 4)], [(0, 5), (1, 6)])]
def load():
    import lib; from scipy.ndimage import gaussian_filter1d as gf; from scipy.interpolate import CubicSpline
    C = lib.frames()[1]; out = []
    for n, (a, b, T, cap, ho, po) in enumerate(SHOTS):
        lo, hi = {0: (0, 749), 1: (750, 840), 2: (841, 1226), 3: (1227, 1304), 4: (1305, 1328), 5: (1329, 1504)}[int(np.searchsorted([749, 840, 1226, 1304, 1328, 1504], a))]; i0, i1 = max(lo, a - 14), min(hi, b + 14); P = C[i0:i1 + 1]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = np.arange(0, d[-1], .1); X = np.stack([np.interp(u, d, P[:, k]) for k in range(3)], 1); X = np.stack([gf(X[:, 0], 14, mode="nearest"), gf(X[:, 1], 14, mode="nearest"), gf(X[:, 2], 25, mode="nearest")], 1); s0, s1 = d[a - i0], d[b - i0]
        N = int(round(T * FPS)); t = np.linspace(0, 1, N); s = s0 + (s1 - s0) * t; at = lambda q: np.stack([np.interp(q, u, X[:, k]) for k in range(3)], 1); A, B = at(np.clip(s - 3, 0, u[-1])), at(np.clip(s + 13, 0, u[-1])); hd = np.unwrap(np.arctan2(*(B - A)[:, :2].T)); hd = np.degrees(gf(hd, 14, mode="nearest")); sm = lambda K: gf(np.interp(t, *zip(*K)), 16, mode="nearest"); hd = hd + sm(ho); pt = sm(po); L = at(s)
        for k in range(N): r, uu, f = lib.axes(hd[k], pt[k]); out.append(dict(shot=n, loc=L[k], R=np.stack([r, uu, -f], 1), hd=float(hd[k]), pt=float(pt[k]), part=cap))
    return out
def cams(): return json.load(open(H + "/cams.json"))
if __name__ == "__main__":
    import gs, lib, route as RT; A = load(); N = len(A); X = np.array([a["loc"] for a in A]); st = RT.inv(X[:, :2])[0]
    json.dump(dict(w=PW, h=PH, fov=HFOV, n=N, cam=[[*a["R"].round(7).tolist(), a["loc"].round(5).tolist()] for a in A], hd=[a["hd"] for a in A], pt=[a["pt"] for a in A], shot=[a["shot"] for a in A], part=[a["part"] for a in A], s=st.round(2).tolist()), open(H + "/cams.json", "w")); gs.gs_json([(a["loc"], a["R"], HFOV) for a in A], H + "/gs_all.json"); C = lib.frames()[1]; print("%d frames, film %.1f s" % (N, (N - XF * (len(SHOTS) - 1)) / FPS))
    for n in range(len(SHOTS)):
        i = [k for k in range(N) if A[k]["shot"] == n]; v = np.linalg.norm(np.diff(X[i], axis=0), axis=1) * FPS; w = np.abs(np.diff([A[k]["hd"] for k in i])) * FPS; g = max(np.linalg.norm(C - X[k], axis=1).min() for k in i[::6]); print("shot %d frames %4d-%4d s %4.0f -> %4.0f  %.1f m/s  turn max %.0f deg/s  photo gap max %.2f m  %s" % (n + 1, i[0] + 1, i[-1] + 1, st[i[0]], st[i[-1]], v.max(), w.max(), g, SHOTS[n][3]))
