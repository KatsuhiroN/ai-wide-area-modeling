r"""How far is a part of the model from its place in the photos? Edges of the render are looked for in the photo, in every view of a comparison
set, and ONE 3D shift is solved that explains all views together. Centimetres, without reading a single pixel by hand.

usage: python cmp_shift.py <dir> x,y,z[:name] ... [--half 0.5] [--search 0.3] [--dmax 15] [--only stem,stem] [--sheet out.jpg]
  <dir>      comparison set: cameras.json, *_photo.png, *_blender.png (pano_cam.py set / cmp_set.py, then blender/bl_cmp_render.py)
  x,y,z      middle of the part that is compared, as it stands in the MODEL now (metres, model frame)
  --half     half size of the window round it in metres: large enough to hold the part and its corners, small enough to leave the rest out
  --search   largest shift looked for, metres     --dmax   views from farther away are not used
prints     shift = what has to be ADDED to the position in the model (x, y, z), the correlation now and after the shift, the best other
           place ("second") and the spread of the viewing directions
Read it with care:
  - second close to corr: a repeated pattern (balusters, tiles, steps) fits one step further along as well. Take a corner or an end.
  - spread below about 20 deg: the depth is not fixed; views from other sides are needed. Two or more views, five are better.
  - corr hardly above "now": the shift is not proven; leave the part where it is unless a photo shows the offset.
  - corr below about 0.3: the part looks different (shape, shadow edge, hidden by a tree); look at the --sheet picture first.
  - photo and render must have the sun in the same place, otherwise shadow edges are matched. Good for parts, not for foliage.
Plain views with the part near the middle are best:  python pano_cam.py P.json aim ... finds them,  pano_cam.py P.json set ... cuts them.
"""
import sys, os, json, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exr
from pano_cam import args as split_args, boxblur

def grey(p): return np.asarray(exr.open_image(p).convert("L"), np.float32)
def blur(a, s): r = max(1, int(round((np.sqrt(4 * s * s + 1) - 1) / 2))); return boxblur(boxblur(boxblur(a, r), r), r)
def grad(a):
    """size of the gradient, divided by its mean in the surroundings, so that light and dark places count alike"""
    a = blur(a.astype(np.float64), 1.4); gy, gx = np.gradient(a); g = np.hypot(gx, gy); return g / (blur(g, 24) + .8)
def ncc(g, t):
    """normalised cross-correlation of the window t at every place inside g (valid part only)"""
    H, W = g.shape; h, w = t.shape; t = t - t.mean(); T = np.fft.rfft2(t[::-1, ::-1], (H, W)); num = np.fft.irfft2(np.fft.rfft2(g) * T, (H, W))[h - 1:, w - 1:]
    def loc(a): c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0))); return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
    v = np.maximum(loc(g * g) - loc(g) ** 2 / (h * w), 1e-6); return num / np.sqrt(v * max((t * t).sum(), 1e-9))
def pix(c, P):
    """pixels (x, y) and depth of points in the camera c of cameras.json"""
    q = (np.atleast_2d(P) - np.array(c["loc"])) @ np.array(c["rot"]); z = -q[:, 2]; s = np.where(z > 1e-3, z, 1e-3); return np.stack([c["fx"] * q[:, 0] / s + c["cx"], -c["fy"] * q[:, 1] / s + c["cy"]], 1), z
def look(C, x, y):
    """bilinear value, -0.1 outside"""
    h, w = C.shape; ok = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1); x_, y_ = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001); i, j = x_.astype(int), y_.astype(int); a, b = x_ - i, y_ - j; v = C[j, i] * (1 - a) * (1 - b) + C[j, i + 1] * a * (1 - b) + C[j + 1, i] * (1 - a) * b + C[j + 1, i + 1] * a * b; return np.where(ok, v, -.1)

def solve(D, cams, p, half=.5, search=.3, dmax=15.0, cache=None):
    """-> dict(shift, corr, now, second, spread, views=[(stem, corr of the view at the shift)]) or None; tiles for the sheet in 'tiles'"""
    M, cache = [], {} if cache is None else cache
    for c in cams:
        (x, y), z = [v[0] for v in pix(c, p)]
        if not .8 < z < dmax or not os.path.exists(os.path.join(D, c["stem"] + "_blender.png")): continue
        s = c["fx"] / z; k = min(1.0, 220 / s); hw, q = int(half * s * k), int(search * s * k) + 2; m = (hw + q) / k + 2          # crops at most 220 px per metre
        if hw < 14 or x - m < 0 or y - m < 0 or x + m > c["w"] or y + m > c["h"]: continue
        if c["stem"] not in cache: cache[c["stem"]] = (grey(os.path.join(D, c.get("photo_file", c["stem"] + "_photo.png"))), grey(os.path.join(D, c["stem"] + "_blender.png")))
        n = 2 * (hw + q) + 1; r = (hw + q + .5) / k; crop = lambda a: np.asarray(Image.fromarray(a).resize((n, n), Image.BOX if k < .7 else Image.BICUBIC, box=(x - r, y - r, x + r, y + r)), np.float32); A, B = crop(cache[c["stem"]][0]), crop(cache[c["stem"]][1]); t = grad(B)[q:-q, q:-q]
        if t.std() < .15: continue
        C = ncc(grad(A), t); C = blur(C, 1.2); M.append((c, C, k, q, x, y, A, B))
    if not M: return None
    def score(G):
        t = np.zeros(len(G))
        for c, C, k, q, x, y, *_ in M: u, _ = pix(c, p + G); t += look(C, (u[:, 0] - x) * k + q, (u[:, 1] - y) * k + q)
        return t / len(M)
    st = search / 14; a = np.arange(-14, 15) * st; G = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3); G = G[np.linalg.norm(G, axis=1) <= search * 1.001]; t = score(G); g = G[t.argmax()]; far = np.linalg.norm(G - g, axis=1) > max(.06, .3 * search); second = t[far].max() if far.any() else -1
    for w in (st, st / 4, st / 14): b = np.arange(-4, 5) * w / 4; E = g + np.stack(np.meshgrid(b, b, b, indexing="ij"), -1).reshape(-1, 3); e = score(E); g = E[e.argmax()]
    F = np.array([(np.array(c["loc"]) - p) / np.linalg.norm(np.array(c["loc"]) - p) for c, *_ in M]); one = [(c["stem"], float(look(C, *[np.array([v]) for v in ((pix(c, p + g)[0][0] - (x, y)) * k + q)])[0])) for c, C, k, q, x, y, *_ in M]
    return dict(shift=g, corr=float(e.max()), now=float(score(np.zeros((1, 3)))[0]), second=float(second), spread=float(np.degrees(np.arccos(np.clip((F @ F.T).min(), -1, 1)))), views=one, tiles=[(c, k, q, A, B, (pix(c, p + g)[0][0] - (x, y)) * k) for c, C, k, q, x, y, A, B in M])

if __name__ == "__main__":
    pos, opt = split_args(sys.argv[1:])
    if len(pos) < 2: sys.exit(__doc__)
    D = pos[0]; cams = json.load(open(os.path.join(D, "cameras.json"), encoding="utf-8")); exr.use(cams); cache, rows = {}, []
    if "only" in opt: cams = [c for c in cams if c["stem"] in opt["only"].split(",")]
    for a in pos[1:]:
        s, _, name = a.partition(":"); p = np.array([float(v) for v in s.split(",")]); R = solve(D, cams, p, float(opt.get("half", .5)), float(opt.get("search", .3)), float(opt.get("dmax", 15)), cache)
        if R is None: print(name or s, "no usable view (not in any picture with room round it, or nothing with edges there)"); continue
        warn = [w for w, bad in (("one view only", len(R["views"]) < 2), ("depth uncertain", R["spread"] < 20), ("repeated pattern?", R["second"] > R["corr"] - .12), ("hardly better than where it is now", np.linalg.norm(R["shift"]) > .02 and R["corr"] < R["now"] + .12), ("weak", R["corr"] < .3), ("at the edge of the search", np.abs(R["shift"]).max() > .95 * float(opt.get("search", .3)))) if bad]
        print("%-16s shift %+.3f %+.3f %+.3f   corr %.2f (now %.2f, second %.2f)   views %d, spread %.0f deg   %s%s" % (name or s, *R["shift"], R["corr"], R["now"], R["second"], len(R["views"]), R["spread"], " ".join("%s %.2f" % v for v in R["views"][:6]), "   ! " + ", ".join(warn) if warn else ""))
        T = []
        for c, k, q, A, B, d in R["tiles"][:6]:                                                 # photo with the edges of the render at the solved place
            g = grad(B); e = g > np.percentile(g, 90); n = len(A); im = np.stack([A] * 3, -1) * .8; j, i = np.nonzero(e); jj, ii = (j + d[1]).round().astype(int), (i + d[0]).round().astype(int); m = (jj >= 0) & (ii >= 0) & (jj < n) & (ii < n); im[jj[m], ii[m]] = (255, 40, 40); t = Image.fromarray(im.clip(0, 255).astype(np.uint8)).resize((300, 300)); ImageDraw.Draw(t).text((5, 4), "%s %s" % (name or s, c["stem"]), fill=(255, 255, 0)); T.append(t)
        rows.append(T)
    if "sheet" in opt and rows:
        S = Image.new("RGB", (300 * max(len(r) for r in rows), 300 * len(rows)))
        for y, r in enumerate(rows): [S.paste(t, (300 * x, 300 * y)) for x, t in enumerate(r)]
        S.save(opt["sheet"], quality=88); print("wrote", opt["sheet"])
