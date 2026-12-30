r"""Upper limit of the tree tops (and roofs) from the skylines of many 360 frames: H(x, y) = min over the cameras of
camera height + distance * tan(elevation of the skyline in that direction). A dense cloud often stops far below the real tops (leaves
against the sky do not match), so trees built from the cloud alone come out too low; the skyline does not have that problem.

usage: python sky_hull.py <project.json> <out.npz> --box x0,y0,x1,y1 [--cell 0.5] [--every 2] [--inside x0,y0,x1,y1,zmax ...] [--rank 2]
  --inside  boxes in plan (and below zmax) whose frames are under a roof: they see no skyline (several: separate with a space, in quotes)
  --rank    the (rank+1)-th lowest value is taken, so that a few frames with a wrong skyline do not cut the trees
Writes <out.npz> (xs, ys, H[ix, iy]; 60 = never limited) and <out>.jpg (heights in metres).
H is a limit, not a height: beside a tree it lies above the ground. Use it to choose tree heights together with the trunk positions, and
to cut canopy points that stand above it. Sky = bright and not green / brown: look at <out>_check.jpg (skyline drawn in one frame) first.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pano_cam import Rig, args, nums
from PIL import Image, ImageDraw
E0, E1 = -4.0, 72.0

def skyline(rig, k, w=720):
    """per degree of heading: elevation of the top of the highest run where most pixels are not sky; > 71 = covered up to the top"""
    im = rig.pano(k, w, E0, E1).astype(float); s = ((im.mean(2) > 118) & (im[..., 2] > im[..., 1] - 7) & (im[..., 2] > im[..., 0] - 16))[::-1]; n = np.apply_along_axis(lambda q: np.convolve(q, np.ones(5) / 5, "same"), 0, (~s).astype(float)); n = (n + np.roll(n, 1, 1) + np.roll(n, -1, 1)) / 3 > .58
    h = len(n); top = np.where(n.any(0), h - 1 - np.argmax(n[::-1], 0), 0); return (E0 + (top + 1) * (E1 - E0) / h).reshape(360, -1).max(1)
RIG = None
def job(a):
    global RIG
    RIG = RIG or Rig(a[0]); return skyline(RIG, a[1])

if __name__ == "__main__":
    pos, opt = args(sys.argv[1:])
    if len(pos) != 2 or "box" not in opt: sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor
    rig = Rig(pos[0]); x0, y0, x1, y1 = nums(opt["box"]); st = float(opt.get("cell", .5)); rk = int(opt.get("rank", 2)); I = [nums(b) for b in opt.get("inside", "").split()]
    K = [k for k in rig.keys if not any(b[0] < rig.centre[k][0] < b[2] and b[1] < rig.centre[k][1] < b[3] and rig.centre[k][2] < b[4] for b in I)][::int(opt.get("every", 2))]; print(len(K), "frames")
    with ProcessPoolExecutor(min(12, max(1, (os.cpu_count() or 4) // 2))) as ex: E = np.array(list(ex.map(job, [(pos[0], k) for k in K], chunksize=4)))
    xs, ys = np.arange(x0, x1, st), np.arange(y0, y1, st); X, Y = np.meshgrid(xs, ys, indexing="ij"); H = np.full(X.shape + (rk + 1,), 60.0)
    for k, e in zip(K, E):
        c = rig.centre[k]; d = np.hypot(X - c[0], Y - c[1]); a = (np.degrees(np.arctan2(X - c[0], Y - c[1])) % 360).astype(int); el = np.maximum(e[a % 360], e[(a + 1) % 360]); H = np.sort(np.concatenate([H, np.where((d > 2.5) & (el < E1 - 1), c[2] + d * np.tan(np.radians(el)), 60)[..., None]], -1), -1)[..., :rk + 1]
    H = H[..., rk]; np.savez(pos[1], xs=xs, ys=ys, H=H); base = os.path.splitext(pos[1])[0]
    q = max(4, int(1400 / len(xs))); v = np.clip(H / 25, 0, 1); im = np.stack([np.clip(v * 2, 0, 1), np.clip(1.6 - np.abs(v * 2 - .9) * 1.6, 0, 1) * .8, np.clip(1 - v * 2, 0, 1)], -1); P = Image.fromarray((im.transpose(1, 0, 2)[::-1] * 200).astype(np.uint8)).resize((len(xs) * q, len(ys) * q), 0); d = ImageDraw.Draw(P)
    for i in range(int(2 / st), len(xs), int(4 / st)):
        d.text((i * q - 6, 2), "%g" % xs[i], fill=(255, 255, 0))
        for j in range(int(2 / st), len(ys), int(3 / st)): d.text((i * q - 6, (len(ys) - 1 - j) * q - 5), "%d" % H[i, j] if H[i, j] < 60 else "-", fill=(255, 255, 255))
    for j in range(int(2 / st), len(ys), int(3 / st)): d.text((1, (len(ys) - 1 - j) * q - 5), "%g" % ys[j], fill=(255, 255, 0))
    P.save(base + ".jpg", quality=90); m = int(np.argmax(((E < E1 - 1) & (E > 5)).sum(1))); a = rig.pano(K[m], 1440, E0, E1); r = ((E1 - E[m]) / (E1 - E0) * len(a)).astype(int); [a.__setitem__((slice(max(0, r[g] - 1), r[g] + 2), slice(g * 4, g * 4 + 4)), (255, 0, 0)) for g in range(360)]; Image.fromarray(a).save(base + "_check.jpg", quality=90)
    ok = H < 60; print("wrote", pos[1], "limited cells %.0f %%" % (100 * ok.mean()), "median %.1f m, 90th percentile %.1f m" % (np.median(H[ok]), np.percentile(H[ok], 90)))
