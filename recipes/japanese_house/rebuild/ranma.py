"""Openwork transom (ranma): outlines read by hand from the rectified photo -> height map -> carved, pierced board.
1  python ranma.py <out folder>       (numpy, OpenCV)   draws r_d.png, one of the four transoms of the case
2  in Blender: relief(bag, wall, a0, a1, z0, z1, 0, "<out folder>/r_d.png", depth=.0136, base=.0012, cell=.002, rim=(.05, .003))     see demo.py
A photo cannot be used as the height map: it holds light and grain, not form, and it would be a baked photo.  So: rectify the board (plane_rect.py --px 0.0005, two or three
frames), read the outlines of the holes, trunks, wings, needle clusters as polygons in picture pixels, and draw the relief with the rules below.
Check the share of open area against the photo (first version 20 %, photo 35 - 40 %): the light that falls through is what one sees from the room."""
import os, sys, numpy as np
try: import cv2
except ImportError: cv2 = None                                                                       # only the drawing needs it, not Blender
PX = .0006; WM, HM = 1.37, .204; w, h = int(WM / PX), int(HM / PX); OUT = "."
def rs(a, w, h): return cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
def noise(w, h, s, g, o=5, gain=.55):
    r = np.zeros((h, w), np.float32); a = 1.0; t = 0
    for k in range(o): n = max(2, int(w / s) + 2), max(2, int(h / s) + 2); r += a * rs(g.normal(0, 1, (n[1], n[0])), w, h); t += a * a; a *= gain; s = max(2, s / 2)
    return r / np.sqrt(t)
def chaikin(P, n=2, closed=True):
    P = np.asarray(P, float)
    for _ in range(n):
        Q = np.roll(P, -1, 0) if closed else P[1:]; R = P if closed else P[:-1]; S = np.stack([.78 * R + .22 * Q, .22 * R + .78 * Q], 1).reshape(-1, 2); P = S if closed else np.vstack([P[:1], S, P[-1:]])
    return P
def draw(name, seed, tops, holes, trunks, wings, fans):
    """tops = (row of the upper edge in the left picture, in the right picture); every shape = (side, points in picture pixels, ...)"""
    g = np.random.default_rng(seed); Y, X = np.mgrid[0:h, 0:w].astype(np.float32); n9, n3, n30 = noise(w, h, 16, g, 3), noise(w, h, 5, g, 2), noise(w, h, 90, g, 3); f = .00055 / PX
    T = lambda s, P: np.stack([np.asarray(P, float)[..., 0] * f + (0 if s == "L" else .65 / PX), (np.asarray(P, float)[..., 1] - tops[s == "R"]) * f], -1)
    A = (.42 + .035 * np.sin(2 * np.pi * (Y * PX / .0075 + .8 * n30 + .15 * n9)) + .04 * n9).astype(np.float32); M = np.zeros((h, w), np.uint8)
    for s, P in holes: cv2.fillPoly(M, [np.round(chaikin(T(s, P), 2) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    d = cv2.GaussianBlur(M.astype(np.float32) / 255, (0, 0), 1.6) + .10 * n3 + .06 * n9; A[d > .5] = 0
    for s, P, W, z in trunks:
        Q = chaikin(T(s, P), 3, False); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.linspace(0, L[-1], int(L[-1] / 2) + 2); Q = np.stack([np.interp(t, L, Q[:, c]) for c in (0, 1)], 1); R = np.interp(t / L[-1], np.linspace(0, 1, len(W)), W) / PX / 2; T_ = np.gradient(Q, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None] + 1e-9
        D = np.full((h, w), 9., np.float32); S = np.zeros((h, w), np.float32); U = np.zeros((h, w), np.float32)
        for j in range(len(Q)):
            r = int(R[j] * 1.3 + 4); x0, x1, y0, y1 = max(0, int(Q[j, 0]) - r), min(w, int(Q[j, 0]) + r), max(0, int(Q[j, 1]) - r), min(h, int(Q[j, 1]) + r)
            if x1 <= x0 or y1 <= y0: continue
            sl = np.s_[y0:y1, x0:x1]; dx, dy = X[sl] - Q[j, 0], Y[sl] - Q[j, 1]; d = np.hypot(dx, dy) / R[j]; m = d < D[sl]; D[sl] = np.where(m, d, D[sl]); S[sl] = np.where(m, (dx * -T_[j, 1] + dy * T_[j, 0]) / R[j], S[sl]); U[sl] = np.where(m, t[j] * PX, U[sl])
        wd = float(np.mean(W)); k = max(2.0, wd / .0085); gr = .5 + .5 * np.sin(np.pi * k * (S + .08 * n30 + .015 * n9) + 2.2 * np.sin(U * 26 + seed)); m = D + .07 * n9 < 1; A = np.where(m, z * (.66 + .34 * np.sqrt(np.clip(1 - D ** 2, 0, 1))) - .16 * gr * np.clip(1.15 - D, 0, 1) - .02 * n3, A)
    for s, P, Q, n, z in wings:                                                                          # ruled between the root line P and the tip line Q, one ridge per feather
        P, Q = [(lambda R: np.stack([np.interp(np.linspace(0, 1, n + 1), np.linspace(0, 1, len(R)), R[:, c]) for c in (0, 1)], 1))(chaikin(T(s, q), 2, False)) for q in (P, Q)]; B = np.zeros((h, w), np.float32); K = np.zeros((h, w), np.uint8)
        for i in range(n):
            c0, c1 = (P[i] + P[i + 1]) / 2, (Q[i] + Q[i + 1]) / 2; c1 = c1 + (c1 - c0) * g.uniform(-.03, .07); mid = (c0 + c1) / 2 + np.array([0, -1.0]) * np.linalg.norm(c1 - c0) * .05; tt = np.linspace(0, 1, 14)[:, None]; C = (1 - tt) ** 2 * c0 + 2 * tt * (1 - tt) * mid + tt ** 2 * c1; a, b_ = np.linalg.norm(P[i + 1] - P[i]) * .62 + 1.2, np.linalg.norm(Q[i + 1] - Q[i]) * .62 + 1.5; N = np.gradient(C, axis=0)[:, ::-1] * (1, -1); N /= np.linalg.norm(N, axis=1)[:, None]; e = (a + (b_ - a) * tt) * np.clip((1.02 - tt) * 9, .25, 1); poly = np.vstack([C + N * e, (C - N * e)[::-1]]); q = np.round(poly * 16).astype(np.int32)
            cv2.fillPoly(K, [q], 255, cv2.LINE_AA, 4); L = np.zeros((h, w), np.uint8); cv2.fillPoly(L, [q], 255, cv2.LINE_8, 4); dt = cv2.distanceTransform(L, cv2.DIST_L2, 3); hh = z * (.62 + .38 * np.sqrt(np.clip(dt / (np.maximum(a, b_)), 0, 1))); B = np.where(L > 0, hh, B)
        A = np.where(K > 127, np.maximum(cv2.GaussianBlur(B, (0, 0), .8), .3), A)
    F = []
    for s, L in fans:
        for q in L: x, y = T(s, q[:2]); F.append((x, y, (q[2] if len(q) > 2 else .036) / PX * g.uniform(.88, 1.12), g.uniform(.66, .97), g.normal(0, .16)))
    for x, y, r, z, ti in sorted(F, key=lambda q: q[1] + g.normal(0, 6)):                               # needle clusters: fans opening upwards, scalloped, lower ones in front
        x0, x1, y0, y1 = max(0, int(x - 1.5 * r)), min(w, int(x + 1.5 * r)), max(0, int(y - 1.3 * r)), min(h, int(y + r))
        if x1 <= x0 or y1 <= y0: continue
        sl = np.s_[y0:y1, x0:x1]; dx, dy = X[sl] - x, y + .36 * r - Y[sl]; dx, dy = dx * np.cos(ti) + dy * np.sin(ti), -dx * np.sin(ti) + dy * np.cos(ti); a = np.arctan2(dy + .10 * r, dx); d = np.hypot(dx / 1.18, dy) / r; rim = .90 + .11 * np.abs(np.cos(a * 4.5 + x)) ** .7 + .035 * np.cos(a * 38) + .04 * n9[sl]; m = (d < rim) & (dy > (-.20 + .10 * np.abs(np.cos(dx / r * 5 + x)) + .05 * n9[sl]) * r); q = d / rim
        hh = z * (.60 + .40 * np.sqrt(np.clip(1 - q ** 2.4, 0, 1))) - .13 * (.5 + .5 * np.cos(a * 38)) * np.clip(q * 1.8 - .25, 0, 1) - .16 * np.clip(.12 - dy / r, 0, .3) / .3; A[sl] = np.where(m, np.maximum(hh, .30), A[sl])
    m = (A > .02).astype(np.uint8); nl, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)                 # nothing may float: keep what hangs on the edge of the opening
    keep = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); A[~np.isin(lab, keep)] = 0
    A = np.where(A > 0, np.clip(A, .22, 1), 0); cv2.imwrite(os.path.join(OUT, "r_%s.png" % name), (A[..., None].repeat(3, 2) * 65535).astype(np.uint16)); print(name, w, h, "open %.2f" % (A <= .02).mean()); return A
L, R = "L", "R"
SPEC = dict(d=dict(tops=(42, 38), holes=[(L, q) for q in ([(15, 62), (30, 47), (170, 47), (225, 77), (130, 74), (20, 87)], [(290, 102), (370, 72), (410, 47), (690, 47), (690, 82), (600, 92), (500, 107), (330, 107)], [(0, 122), (60, 117), (80, 147), (0, 162)], [(130, 110), (185, 112), (180, 132), (130, 132)], [(215, 135), (340, 140), (330, 175), (250, 237), (210, 192), (180, 175)], [(350, 112), (680, 112), (660, 152), (620, 222), (625, 262), (470, 267), (480, 200), (430, 162), (350, 157)], [(390, 282), (470, 272), (620, 272), (625, 312), (540, 302), (430, 317), (400, 307)], [(250, 342), (290, 317), (340, 317), (375, 302), (385, 342), (330, 372), (270, 367)], [(0, 347), (60, 332), (100, 332), (180, 357), (240, 397), (240, 412), (10, 412)], [(395, 412), (430, 387), (500, 367), (560, 372), (610, 402), (600, 412)], [(855, 117), (960, 132), (1100, 117), (1110, 182), (980, 182), (870, 182)], [(905, 217), (1085, 217), (1070, 242), (1040, 292), (1000, 332), (920, 292), (890, 282), (910, 242)], [(690, 302), (700, 277), (750, 262), (770, 272), (760, 312), (720, 322)], [(780, 282), (830, 292), (960, 362), (930, 357), (850, 322), (790, 302)], [(720, 362), (800, 347), (880, 352), (940, 367), (930, 392), (850, 407), (780, 382)], [(935, 47), (1010, 47), (990, 82), (950, 92), (935, 72)], [(1135, 45), (1273, 45), (1273, 92), (1180, 82), (1140, 62)], [(1080, 402), (1110, 342), (1180, 307), (1240, 302), (1273, 322), (1273, 412), (1050, 412)])]
   + [(R, q) for q in ([(0, 40), (150, 40), (140, 82), (50, 77), (0, 92)], [(0, 302), (60, 297), (110, 342), (150, 402), (140, 408), (0, 408)], [(330, 42), (610, 42), (650, 82), (520, 92), (440, 97), (400, 132), (350, 182), (320, 212), (315, 182), (340, 92)], [(420, 252), (480, 182), (580, 202), (560, 242), (470, 292), (440, 322), (415, 292)], [(590, 247), (700, 217), (800, 232), (770, 262), (700, 292), (640, 272)], [(480, 372), (510, 352), (560, 382), (550, 407), (500, 407)], [(720, 408), (850, 342), (920, 332), (910, 382), (1000, 392), (1070, 402), (1060, 409)], [(1100, 392), (1170, 372), (1200, 387), (1190, 408), (1110, 408)], [(700, 132), (750, 112), (780, 127), (740, 157)], [(820, 52), (880, 60), (940, 67), (830, 69)], [(850, 112), (930, 102), (900, 142), (870, 152)], [(900, 222), (960, 212), (970, 242), (930, 262)], [(960, 302), (1010, 287), (1070, 282), (990, 312)], [(1120, 62), (1210, 52), (1230, 77), (1130, 79)], [(1100, 112), (1200, 97), (1210, 117), (1110, 122)], [(1180, 212), (1220, 202), (1215, 272), (1180, 252)])],
   trunks=[(L, [(700, 30), (715, 130), (655, 200), (645, 270), (690, 340), (790, 402)], (.030, .034, .032, .026, .024, .020), .90), (L, [(200, 412), (400, 345), (520, 325), (640, 365), (900, 410)], (.020, .016, .018, .016, .016), .72), (L, [(940, 400), (1040, 330), (1110, 250), (1200, 205), (1300, 195)], (.030, .028, .030, .034, .040), .90), (R, [(0, 190), (100, 205), (210, 250)], (.050, .048, .050), .92), (R, [(230, 20), (240, 140), (250, 260), (250, 430)], (.105, .086, .100, .170), .98), (R, [(790, 40), (850, 180), (880, 275)], (.026, .018, .012), .82)],
   wings=[(L, [(650, 190), (655, 260), (700, 335)], [(860, 112), (905, 212), (965, 345)], 16, .86), (L, [(700, 50), (760, 40)], [(850, 110), (900, 60)], 6, .75)],
   fans=[(L, [(130, 160, .045), (80, 182), (170, 182), (40, 217), (110, 217), (190, 217), (60, 262), (140, 262), (370, 192, .048), (330, 212), (430, 202), (280, 237), (330, 252), (220, 262), (400, 237), (100, 302), (180, 292), (20, 292), (890, 72, .038), (860, 52), (940, 102), (1060, 62), (1110, 72), (1200, 102), (1240, 112), (1020, 52), (1160, 122)]), (R, [(480, 172), (540, 152), (600, 132), (660, 112), (640, 182), (720, 182), (780, 202), (830, 172), (560, 262), (620, 312), (700, 322), (780, 292), (840, 272), (880, 302), (600, 382), (680, 382), (520, 322), (960, 142), (1010, 132), (1060, 162), (1000, 202), (1060, 222), (1120, 202), (1100, 262), (1150, 302), (1050, 332), (960, 352), (1000, 342), (1200, 332), (1230, 152), (900, 182), (1230, 292)])]))
def relief(b, W, a0, a1, z0, z1, o, name, mat="ranma", depth=.016, base=.004, two=True, cell=.0040, rim=None):
    """carved board (both faces) from a height map; height 0 = cut through.  name = the 16 bit PNG, cell = mesh size in metres"""
    import bpy; from kit import wn, wa, rnd3, Z
    im = bpy.data.images.load(os.path.abspath(name)); im.colorspace_settings.name = "Non-Color"; w, h = im.size; H = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(H); H = H.reshape(h, w, 4)[..., 0]; bpy.data.images.remove(im)
    nu, nv = int((a1 - a0) / cell) + 1, int((z1 - z0) / cell) + 1; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"); X, Y = u * (w - 1), v * (h - 1); i, j = np.minimum(X.astype(int), w - 2), np.minimum(Y.astype(int), h - 2); fx, fy = X - i, Y - j; G = H[j, i] * (1 - fx) * (1 - fy) + H[j, i + 1] * fx * (1 - fy) + H[j + 1, i] * (1 - fx) * fy + H[j + 1, i + 1] * fx * fy
    if rim:                                                                                              # the opening is sawn with round corners and a wavy edge, its rim worked round
        L_, H_ = a1 - a0, z1 - z0; px, pz = (u - .5) * L_, (v - .5) * H_; rc, wv = rim; e = wv * (np.sin(px * 9 + 1) * .5 + np.sin(px * 23 + pz * 30) * .3); qx, qz = np.abs(px) - (L_ / 2 - rc), np.abs(pz) - (H_ / 2 - rc - e - wv); d = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - rc; k = np.clip((d + .010) / .012, 0, 1); G = np.where(k > 0, np.maximum(G, .88 * np.sqrt(1 - (1 - k) ** 2) + .04), G)
    n = wn(W); right = np.cross(Z, n) @ wa(W); idx = np.arange(nu * nv).reshape(nu, nv); live = G > .12; q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4); cnt = live.reshape(-1)[q].sum(1); q = q[cnt >= 3] if two else q[cnt == 4]; r = rnd3()
    if two:                                                                                              # pull the dead corners of the kept cells onto the outline, and close the cut with side walls
        nb = [(np.roll(live, s_, ax_), np.roll(u, s_, ax_), np.roll(v, s_, ax_), np.roll(G, s_, ax_)) for ax_ in (0, 1) for s_ in (1, -1)]; c = sum(a[0].astype(float) for a in nb); mv = ~live & (c > 0); c = np.maximum(c, 1); u, v, G = np.where(mv, .5 * u + .5 * sum(a[0] * a[1] for a in nb) / c, u), np.where(mv, .5 * v + .5 * sum(a[0] * a[2] for a in nb) / c, v), np.where(mv, sum(a[0] * a[3] for a in nb) / c, G)
        used = np.zeros(nu * nv, bool); used[q] = True; iu, iv = np.divmod(np.arange(nu * nv), nv); E = np.concatenate([q[:, [a, (a + 1) % 4]] for a in range(4)]); key, rev = E[:, 0] * (nu * nv) + E[:, 1], E[:, 1] * (nu * nv) + E[:, 0]; E = E[~np.isin(key, rev)]; on = (iu[E[:, 0]] == iu[E[:, 1]]) & np.isin(iu[E[:, 0]], (0, nu - 1)) | (iv[E[:, 0]] == iv[E[:, 1]]) & np.isin(iv[E[:, 0]], (0, nv - 1)); E = E[~on]
        for _ in range(3):                                                                               # smooth the outline
            U, V_ = u.reshape(-1), v.reshape(-1); su, sv, sc = np.zeros(nu * nv), np.zeros(nu * nv), np.zeros(nu * nv)
            for a, b_ in ((0, 1), (1, 0)): np.add.at(su, E[:, a], U[E[:, b_]]); np.add.at(sv, E[:, a], V_[E[:, b_]]); np.add.at(sc, E[:, a], 1)
            m = sc >= 2; U = np.where(m, .5 * U + .5 * su / np.maximum(sc, 1), U); V_ = np.where(m, .5 * V_ + .5 * sv / np.maximum(sc, 1), V_); u, v = U.reshape(nu, nv), V_.reshape(nu, nv)
    PP = {}
    for sg in (1, -1) if two else (1,):
        O = o + sg * (base + G * depth); A = a0 + (a1 - a0) * (u if right > 0 else 1 - u); K = z0 + (z1 - z0) * v; P = np.stack([W[1] + W[2] * O, A, K] if W[0] == "x" else [A, W[1] + W[2] * O, K], -1).reshape(-1, 3); PP[sg] = P; c = np.cross(P[q[0][1]] - P[q[0][0]], P[q[0][2]] - P[q[0][0]]) @ n * sg; f = q if c > 0 else q[:, ::-1]; b.add(mat, P, f, np.stack([A, K], -1).reshape(-1, 2), r); PP["s"] = c
    if two and len(E):
        m = len(E); F_ = E[:, ::-1] if PP["s"] < 0 else E; V = np.concatenate([PP[1][F_[:, 1]], PP[1][F_[:, 0]], PP[-1][F_[:, 0]], PP[-1][F_[:, 1]]]); I = np.arange(m); q4 = np.stack([I, I + m, I + 2 * m, I + 3 * m], 1); b.add(mat, V, q4, np.stack([V[:, 1] if W[0] == "x" else V[:, 0], V[:, 2]], -1), r)
if __name__ == "__main__":
    OUT = sys.argv[1] if len(sys.argv) > 1 else "."; os.makedirs(OUT, exist_ok=True); draw("d", 14, **SPEC["d"])
