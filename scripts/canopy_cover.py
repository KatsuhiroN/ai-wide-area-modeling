r"""How dense is the crown of a tree? Share of the sky that leaves and branches hide, in the photo and in the render, for the same windows.
"Too dense" and "too thin" are hard to judge by eye next to a photo; this gives the factor for the number of leaves.

usage: python canopy_cover.py <dir> <stem> x0 y0 x1 y1 [label] [<stem> x0 y0 x1 y1 label ...] [--out sheet.jpg]
       (same windows as  cmp_review.py <dir> patch ; <dir> = comparison set with *_photo.png and *_blender.png)
       python canopy_cover.py --image a.jpg x0 y0 x1 y1        one picture alone
prints  leaf = share hidden by leaves, wood = by dark branches, burnt = share of the window whose sky is blown out (leaves in front of it
        look thinner in the photo than they are), and  leaves x N = by what factor the leaf area in the model has to change
Every pixel is unmixed into sky (colour of the sky round it), leaf (colour of the leaves round it) and dark wood, so that leaves smaller than a
pixel, blurred ones and light shining through count in part. A plain "darker than the sky" mask calls half of them sky in the photo and
nearly none in the render. The leaf area follows from the cover by  -log(1 - cover), not by the cover itself.
Only for crowns that stand against the SKY: a window with a hill or a building behind it means nothing.
"""
import sys, os, json, numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exr
from pano_cam import args as split_args, boxblur

def smooth(I, w, s):
    """mean of I with the weights w over a neighbourhood of about s pixels; second value: how much weight there was"""
    r = max(1, int(round((np.sqrt(4 * s * s + 1) - 1) / 2)))
    def g(a):
        for _ in range(3): a = boxblur(a, r)
        return a
    b = g(w.astype(np.float64)); return g(I * w[..., None]) / np.maximum(b, 1e-6)[..., None], b
def unmix(rgb, scale=1.0):
    """rgb 0-255 -> leaf share, wood share, sky mask, burnt-out sky mask. scale: size of the neighbourhoods (1 for a picture about 1000 px wide)"""
    e = np.asarray(rgb, np.float32); r, g, b = e[..., 0], e[..., 1], e[..., 2]; sky = ((b >= r * .995) & (b > 95) & (b >= g * .96)) | (e.min(-1) > 196); core = np.asarray(Image.fromarray(sky.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0; I = (e / 255.0) ** 2.2
    S, w = smooth(I, core, 5 * scale)
    for s in (16, 50): S2, w2 = smooth(I, core, s * scale); m = np.clip(w / .04, 0, 1)[..., None]; S = S * m + S2 * (1 - m); w = np.maximum(w, w2 * .999)
    col = (np.maximum(r, g) - b > 28) & ~sky; far = np.median(I[col], 0) if col.sum() > 50 else np.array([.12, .12, .05]); L, wl = smooth(I, col, 20 * scale); m = np.clip(wl / .03, 0, 1)[..., None]; L = L * m + far * (1 - m); T = np.array([.07, .055, .05])
    A, B, d = S - L, S - T, S - I; aa, bb, ab, ad, bd = [(p * q).sum(-1) for p, q in ((A, A), (B, B), (A, B), (A, d), (B, d))]; D = np.maximum(aa * bb - ab * ab, 1e-6); a = (ad * bb - bd * ab) / D; t = (bd * aa - ad * ab) / D
    a, t = np.where(t < 0, np.clip(ad / np.maximum(aa, 1e-6), 0, 1), a), np.maximum(t, 0); t = np.where(a < 0, np.clip(bd / np.maximum(bb, 1e-6), 0, 1), t); a = np.maximum(a, 0); s = np.maximum(a + t, 1); a, t = a / s, t / s
    return np.where(w < .004, np.where(col, 1, .35), a), t, sky, S.min(-1) > .86

if __name__ == "__main__":
    pos, opt = split_args(sys.argv[1:]); show = []
    if "image" in opt:
        U = unmix(exr.open_image(opt["image"]).convert("RGB")); x0, y0, x1, y1 = [int(v) for v in pos[:4]] if len(pos) >= 4 else (0, 0, U[0].shape[1], U[0].shape[0]); c = np.s_[y0:y1, x0:x1]; print("leaf %.3f  wood %.3f  burnt %.2f" % tuple(u[c].mean() for u in (U[0], U[1], U[3]))); sys.exit()
    if len(pos) < 6: sys.exit(__doc__)
    D = pos[0]; cams = {c["stem"]: c for c in json.load(open(os.path.join(D, "cameras.json"), encoding="utf-8"))}; A = pos[1:]; i = 0; done = {}
    while i < len(A):
        st = A[i]; x0, y0, x1, y1 = [int(v) for v in A[i + 1:i + 5]]; i += 5; lab = ""
        if i < len(A) and A[i] not in cams: lab = A[i]; i += 1
        if st not in done:
            P = [exr.open_image(os.path.join(D, f), cams[st].get("exr")).convert("RGB") for f in (cams[st].get("photo_file", st + "_photo.png"), st + "_blender.png")]; done[st] = [(p, unmix(p, p.width / 1000)) for p in P]
            show.append(Image.fromarray(np.hstack([np.hstack([np.asarray(p), np.stack([np.uint8(255 * u[1]), np.uint8(255 * u[0]), np.uint8(90 * u[3])], -1)]) for p, u in done[st]])))
        c = np.s_[y0:y1, x0:x1]; q = [[u[k][c].mean() for k in (0, 1, 3)] + [(u[2] | (u[0] + u[1] > .2))[c].mean()] for _, u in done[st]]; f = [-np.log(max(1 - v[0], 1e-3)) for v in q]; note = "   ! little sky in the window: is a hill or a wall behind the crown?" if done[st][0][1][2][c].mean() < .03 else "   ! sky burnt out: the photo looks thinner than it was" if q[0][2] > .5 else ""
        print("%-24s %-12s photo leaf %.2f wood %.2f burnt %.2f | render leaf %.2f wood %.2f | leaves x %.2f%s" % (st, lab, q[0][0], q[0][1], q[0][2], q[1][0], q[1][1], f[0] / max(f[1], 1e-3), note))
    if "out" in opt:                                                                            # photo, its shares (green leaf, red wood, blue burnt sky), render, its shares
        w = 1800; show = [s.resize((w, s.height * w // s.width)) for s in show]; S = Image.new("RGB", (w, sum(s.height for s in show))); y = 0
        for s in show: S.paste(s, (0, y)); y += s.height
        S.save(opt["out"], quality=88); print("wrote", opt["out"])
