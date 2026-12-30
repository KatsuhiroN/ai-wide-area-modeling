"""Camera of every shot, one line per film frame (24 fps): [x, y, z, yaw, pitch, hfov] (+ time in the clip for footage) -> work/paths.json
Shots with a clip time follow the drone: the footage and the model are seen from exactly the same place, so they can be dissolved into each other."""
import json, os, numpy as np, foot as F, timeline as TL
D = {n: v + TL.XF for n, v in TL.LEN.items()}                                  # every shot lasts one dissolve longer than its place in the table
FPS = 24; W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"); os.makedirs(W, exist_ok=True)
def smooth(a, s):
    """gaussian over s frames, ends reflected about the end value"""
    if s <= 0: return a
    n = int(3 * s); k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum(); a = np.asarray(a, float); q = a[:, None] if a.ndim == 1 else a; L = 2 * q[0] - q[1:n + 1][::-1]; E = 2 * q[-1] - q[-n - 1:-1][::-1]; p = np.vstack([L, q, E]); r = np.stack([np.convolve(p[:, i], k, "valid") for i in range(p.shape[1])], 1); return r[:, 0] if a.ndim == 1 else r
def keys(K, n):
    """K = [(u 0..1, values...)] -> smooth monotone-ish cubic through the keys, n frames"""
    K = np.array(K, float); u = np.linspace(0, 1, n); x = K[:, 0]; Y = K[:, 1:]; m = np.zeros_like(Y); h = np.diff(x)[:, None]; d = np.diff(Y, axis=0) / h
    if len(x) > 2: m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0)
    m[0], m[-1] = d[0], d[-1]; i = np.clip(np.searchsorted(x, u, "right") - 1, 0, len(x) - 2); hh = h[i]; v = ((u - x[i])[:, None]) / hh
    return Y[i] * (1 + 2 * v) * (1 - v) ** 2 + m[i] * hh * v * (1 - v) ** 2 + Y[i + 1] * v * v * (3 - 2 * v) + m[i + 1] * hh * v * v * (v - 1)
def look(P, target):
    d = np.asarray(target, float) - P; return np.degrees(np.unwrap(np.arctan2(d[:, 0], d[:, 1]))), np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
def clip(dur, t0, t1, view, ease=None):
    """view = keys (u, yaw, pitch, hfov) or a function of the positions; ease = the drone slows down to a stop at the end"""
    n = int(round(dur * FPS)); u = np.linspace(0, 1, n); u = u if not ease else np.where(u < 1 - ease, u, 1 - ease + ease * (1 - (1 - (u - 1 + ease) / ease) ** 2) * .5) if ease < 1 else 1 - (1 - u) ** 2
    u = u / u[-1]; t = t0 + (t1 - t0) * u; P = np.array([F.pose(q)[0] for q in t]); V = keys(view, n) if isinstance(view, list) else view(smooth(P, 10)); return np.c_[P, V, t]
def free(dur, K): return keys(K, int(round(dur * FPS)))
def at(target, h0, h1, s=8, dp=0.0):
    def f(P): T = np.array(target, float); T = keys(target, len(P)) if T.ndim == 2 else T; y, p = look(P, T); return np.c_[smooth(y, s), smooth(p, s) + dp, np.linspace(h0, h1, len(P))]
    return f
S = {}
# --- today (footage) ---------------------------------------------------------------------------------------------------------------
S["A_aerial"] = clip(D["A_aerial"], 503.6, 503.6 + .8 * D["A_aerial"], at([(0, 12, 2, 1.5), (1, 15, 3.5, 1.0)], 78, 82))
S["B_front"] = clip(D["B_front"], 5.6, 5.6 + .8 * D["B_front"], [(0, 188, 1, 84), (.55, 184, 2, 84), (1, 192, 2, 84)])
S["C_corridor"] = clip(D["C_corridor"], 80.6, 80.6 + .8 * D["C_corridor"], [(0, 88, -3, 88), (1, 91, -5, 88)])
S["D_staff"] = clip(D["D_staff"], 241.8, 241.8 + .8 * D["D_staff"], [(0, 196, -8, 80), (.5, 186, -9, 78), (1, 168, -8, 76)])
S["E_class"] = clip(9.5, 327.0, 331.4, [(0, 268, -1, 82), (1, 269, 0, 78)], ease=1)
# --- measuring ---------------------------------------------------------------------------------------------------------------------
S["G_layers"] = clip(D["G_layers"], 25.2, 34.6, [(0, 197, 1, 84), (.5, 186, 2, 84), (1, 184, 2, 84)])
# --- turning the clock back ----------------------------------------------------------------------------------------------------------
S["H_corridor"] = clip(D["H_corridor"], 137.2, 137.2 + .8 * D["H_corridor"], [(0, 86, -4, 86), (.5, 88, -4, 86), (1, 86, -3, 86)])
S["H_room"] = free(9.0, [(0, 38.75, 7.55, 2.15, 246, -12, 82), (1, 38.75, 7.55, 2.15, 246, -12, 82)])
# --- a morning in spring --------------------------------------------------------------------------------------------------------------
S["R1_gate"] = free(D["R1_gate"], [(0, -9.6, 11.9, 1.05, 82, 6, 74), (.5, -6.2, 11.5, 1.15, 86, 5, 74), (1, -2.6, 11.4, 1.25, 92, 4.5, 74)])
S["R2_front"] = S["B_front"][:int(round(D["R2_front"] * FPS))].copy()
S["R3_corridor"] = S["C_corridor"][:int(round(D["R3_corridor"] * FPS))].copy()
S["R4_back"] = free(D["R4_back"], [(0, 38.95, 4.62, 1.42, 268, -5, 74), (1, 38.05, 4.58, 1.34, 269, -4.5, 70)])
S["R5_faces"] = free(D["R5_faces"], [(0, 31.98, 3.05, 1.30, 74, -8, 54), (1, 32.02, 3.75, 1.28, 70, -8, 53)])
S["R6_hands"] = free(D["R6_hands"], [(0, 31.75, 3.95, 1.42, 88, -7, 66), (1, 31.95, 4.25, 1.36, 86, -6, 62)])
S["R7_organ"] = free(D["R7_organ"], [(0, 34.25, 3.05, 1.12, 232, -4, 58), (1, 33.95, 3.35, 1.16, 222, -5, 56)])
P = S["E_class"][-1]; S["R8_class"] = free(11.0, [(0, *P[:3], P[3], P[4], P[5]), (1, *P[:3], P[3], P[4], P[5] - 1.6)])
S["Z_aerial"] = clip(D["Z_aerial"], 479.4, 479.4 + .8 * D["Z_aerial"], at([(0, 16, 3, 1.0), (1, 16, 5, 1.0)], 80, 78))
if __name__ == "__main__":
    json.dump({k: np.round(v, 5).tolist() for k, v in S.items()}, open(os.path.join(W, "paths.json"), "w"))
    for k, v in S.items(): d = np.linalg.norm(np.diff(v[:, :3], axis=0), axis=1) * FPS; w = np.abs(np.diff(v[:, 3])) * FPS; print("%-12s %4d fr  %s -> %s  speed max %.2f m/s  turn max %.1f deg/s" % (k, len(v), v[0, :6].round(1).tolist(), v[-1, :6].round(1).tolist(), d.max(), w.max()))
