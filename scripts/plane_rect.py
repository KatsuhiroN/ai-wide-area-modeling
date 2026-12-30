r"""Rectified photo of a wall, floor or ceiling: the plane as seen from straight in front, at true scale, with a grid labelled in model
metres. Every part is taken from the frame that sees it best (frontal and near). Window bars, boards, rails and holes can be read off to
about 1-2 cm, also where the point cloud has nothing (glass, dark or smooth faces). For reading positions only, never as a texture.

usage: python plane_rect.py <project.json> <out.jpg> PLANE a0 a1 b0 b1 [--px 0.01] [--points pts.npy] [--rot 0] [--dmax 14] [--tol 0.10]
                            [--only 12,13] [--step 0.5] [--relief] [--cache dir]
PLANE  y=8.18+   wall in the plane y = 8.18 seen from its +y side: a = x, b = z      y=8.18-  the same wall from the other side
       x=0+  x=0-   walls across: a = y, b = z
       z=0+  floor from above   z=3.0-  ceiling from below: a = x, b = y (a ceiling is drawn as in the plan, not mirrored)
--rot     the axes x / y of PLANE turned by this many degrees (counter-clockwise from above), for buildings that are not in line with
          the model axes; a, b and the plane offset are then measured along the turned axes
--points  points in the model frame (metres; .npy or export_points.py's .npz, dense if possible): frames whose view of the plane is
          blocked are left out. Without it furniture and other walls can be smeared onto the plane
--relief  second picture below: offset of the points from the plane (red = in front, blue = behind, +-15 cm)
Things in front of the plane are shifted sideways; read each plane (post face, board face, glass) in its own picture.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pano_cam import Rig, Depth, args, boxblur, label
from PIL import Image, ImageDraw

def plane(spec, rot=0.0):
    ax, r = spec.split("=", 1); sg = 1 if r[-1] == "+" else -1; c = float(r[:-1]); t = np.radians(rot); X, Y, Z = np.array([np.cos(t), np.sin(t), 0]), np.array([-np.sin(t), np.cos(t), 0]), np.array([0, 0, 1.0])
    if r[-1] not in "+-" or ax not in "xyz": sys.exit("PLANE is like y=8.18+ or z=3.0-")
    if ax == "y": return Y * c, X, Z, Y * sg, sg < 0          # origin, a axis, b axis, normal towards the viewer, does a grow to the right?
    if ax == "x": return X * c, Y, Z, X * sg, sg > 0
    return Z * c, X, Y, Z * sg, True
def rectify(rig, spec, a0, a1, b0, b1, px=.01, rot=0.0, dep=None, dmax=14.0, dmin=.35, tol=.10, only=None):
    O, U, V, N, right = plane(spec, rot); W, H = int(round((a1 - a0) / px)), int(round((b1 - b0) / px)); A = a0 + (np.arange(W) + .5) * px; A = A if right else A[::-1]; B = b1 - (np.arange(H) + .5) * px
    cs = max(1, int(round(.05 / px))); G = O + A[cs // 2::cs][None, :, None] * U + B[cs // 2::cs][:, None, None] * V; best = np.zeros(G.shape[:2]); who = np.full(G.shape[:2], -1); lo, hi = np.array([a0, b0]), np.array([a1, b1]); L = []
    for i, (k, c) in enumerate(zip(rig.keys, rig.C)):
        dn = (c - O) @ N; q = np.array([(c - O) @ U, (c - O) @ V])
        if (only and k not in only) or dn < dmin or np.hypot(np.linalg.norm(q - np.clip(q, lo, hi)), dn) > dmax: continue
        d = G - c; r = np.linalg.norm(d, axis=2); cos = dn / r; sc = cos ** 1.5 / np.maximum(r, .7); sc[(cos < .16) | (r > dmax)] = 0
        if sc.max() > 0: L.append((i, sc))
    if dep: dep.prepare([rig.keys[i] for i, _ in L])
    for i, sc in L:
        if dep:
            d = G - rig.C[i]; r = np.linalg.norm(d, axis=2); cos = ((rig.C[i] - O) @ N) / r; vis = (dep(rig.keys[i], d, r) > r - tol - .006 * r / np.maximum(cos, .2)).astype(float); sc = sc * np.clip((boxblur(vis, 2) - .45) / .4, 0, 1)
        m = sc > best * 1.03; best[m] = sc[m]; who[m] = i
    for _ in range(2):                                                                     # majority filter: fewer patches
        ids = [q for q in np.unique(who) if q >= 0]
        if ids: who = np.where(who >= 0, np.array(ids)[np.stack([boxblur((who == q).astype(float), 3) for q in ids]).argmax(0)], -1)
    full = who[np.minimum(np.arange(H) // cs, who.shape[0] - 1)][:, np.minimum(np.arange(W) // cs, who.shape[1] - 1)]; out = np.zeros((H, W, 3), np.uint8)
    for i in np.unique(full):
        if i >= 0: jj, ii = np.nonzero(full == i); out[jj, ii] = rig.sample(rig.keys[i], O + A[ii][:, None] * U + B[jj][:, None] * V - rig.C[i])
    return out, A, B, [rig.keys[i] for i in np.unique(full) if i >= 0]
def grid(im, A, B, step=.5):
    H, W = im.shape[:2]; m = 34; I = Image.new("RGB", (W + m, H + 18)); I.paste(Image.fromarray(im), (m, 0)); d = ImageDraw.Draw(I)
    for K, n, horiz in ((A, W, 1), (B, H, 0)):
        for g in np.arange(np.ceil(min(K[0], K[-1]) / step) * step, max(K[0], K[-1]) + 1e-6, step):
            q = int(np.argmin(np.abs(K - g))); big = abs(g - round(g)) < 1e-6; col = ((255, 255, 0) if horiz else (0, 255, 255)) if big else (150, 150, 90)
            for t in range(0, H if horiz else W, 24 if big else 60): d.line([m + q, t, m + q, t + (5 if big else 2)] if horiz else [m + t, q, m + t + (5 if big else 2), q], fill=col)
            d.text((m + q - 10, H + 3) if horiz else (1, q - 6), "%g" % round(g, 2), fill=col)
    return np.asarray(I)
def relief(points, spec, A, B, rot=0.0, rng=.15, depth=.4):
    O, U, V, N, right = plane(spec, rot); X = np.load(points, mmap_mode="r"); X = np.asarray(X["xyz"] if hasattr(X, "files") else X[:, :3], np.float32); a, b, n = X @ U.astype(np.float32), X @ V.astype(np.float32), (X - O.astype(np.float32)) @ N.astype(np.float32); q = max(abs(A[1] - A[0]), .02); a0, a1, b0, b1 = min(A[0], A[-1]), max(A[0], A[-1]), min(B[0], B[-1]), max(B[0], B[-1])
    m = (np.abs(n) < depth) & (a > a0) & (a < a1) & (b > b0) & (b < b1); W, H = int((a1 - a0) / q) + 1, int((b1 - b0) / q) + 1; i, j, n = ((a[m] - a0) / q).astype(int), H - 1 - ((b[m] - b0) / q).astype(int), n[m]; D = np.full((H, W), -9.0); o = np.argsort(n); D[j[o], i[o]] = n[o]; k = np.clip(D / rng, -1, 1); R = np.zeros((H, W, 3), np.uint8); v = D > -8; R[v] = np.stack([128 + 127 * k[v], 200 - 160 * np.abs(k[v]), 128 - 127 * k[v]], 1).astype(np.uint8)
    return np.asarray(Image.fromarray(R if right else R[:, ::-1]).resize((len(A), len(B)), 0))

if __name__ == "__main__":
    pos, opt = args(sys.argv[1:])
    if len(pos) != 7: sys.exit(__doc__)
    rig = Rig(pos[0]); a0, a1, b0, b1 = (float(v) for v in pos[3:]); rot = float(opt.get("rot", 0)); dep = Depth(rig, opt["points"], opt.get("cache")) if "points" in opt else None; only = set(opt["only"].split(",")) if "only" in opt else None
    im, A, B, used = rectify(rig, pos[2], a0, a1, b0, b1, float(opt.get("px", .01)), rot, dep, float(opt.get("dmax", 14)), tol=float(opt.get("tol", .10)), only=only)
    if not used: sys.exit("no frame sees this plane from that side")
    G = grid(im, A, B, float(opt.get("step", .5)))
    if "relief" in opt: G = np.vstack([G, grid(relief(opt["points"], pos[2], A, B, rot), A, B, float(opt.get("step", .5)))])
    Image.fromarray(label(G, "%s  rot %g  frames %s" % (pos[2], rot, ",".join(used[:12])))).save(pos[1], quality=90); print("wrote", pos[1], G.shape[1], "x", G.shape[0], "from", len(used), "frames")
