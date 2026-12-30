r"""Less flicker without ghosts: every frame of a camera move is averaged with its neighbours, which are first moved into its view with the depth of the render.
A neighbour counts only where depth and picture agree with the frame, so noise and shimmer go while edges, reflections and things that appear stay.
For still scenes with a moving camera (Cycles noise and denoiser "boiling" at low sample counts, thin grass and slats in a solid display).

usage: <Blender's python> steady.py <in dir> <out dir> --path paths.json [--shot shot01] [--name shot01] [--first 1] [--frames 1,240] [--radius 5]
                          [--depth <dir> [--depth-name shot01]] [--jobs 12] [--lib <folder with cv2>]
<in dir>   <name>_0001.exr with R G B D (bl_sheet.py, "depth": true), or .png pictures together with --depth <folder of those EXR files>
--path     the camera path the frames were rendered with (bl_seq.py: [x, y, z, yaw, pitch, hfov]); --first = frame number of its first line
Run it once per shot: neighbours are taken from this path only, so it never averages across a cut.  Finished files are left out.
It needs OpenImageIO (part of Blender's Python: <Blender>/5.x/python/bin/python) and OpenCV (--lib, default %LOCALAPPDATA%\pylibs\pl); unset PYTHONPATH.

Prefer this to more samples when rooms flicker: in the case 160 instead of 64 samples changed nothing (adaptive sampling stops at its threshold), and a lower
threshold gave worm patterns from the denoiser.  Averaging +-5 frames took away 25 to 60 % of the flicker.  Measure it on a few seconds before and after
(frames_check.py --pops for single steps), and look at one frame with a moving reflection at 100 %."""
import sys, os, json, functools, numpy as np
A = sys.argv[1:]
def opt(k, d=None): return A[A.index(k) + 1] if k in A else d
sys.path.append(opt("--lib", os.path.expandvars(r"%LOCALAPPDATA%\pylibs\pl")))
G = 1 / 2.2; FAR = 2e4
def setup():
    global P, F0, SRC, DEP, EXT
    P = json.load(open(opt("--path"), encoding="utf-8")); P = P[opt("--shot")] if isinstance(P, dict) else P; F0 = int(opt("--first", 1)); n = opt("--name", opt("--shot", "f")); EXT = ".png" if any(q.startswith(n + "_") and q.endswith(".png") for q in os.listdir(A[0])) else ".exr"
    SRC = lambda f: os.path.join(A[0], "%s_%04d%s" % (n, f, EXT)); DEP = lambda f: os.path.join(opt("--depth"), "%s_%04d.exr" % (opt("--depth-name", n), f)) if opt("--depth") else SRC(f)
def pose(f): x, y, z, yaw, pitch, hf = P[f - F0][:6]; a, e = np.radians(yaw), np.radians(pitch); d = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), -np.sin(a), 0]); return np.stack([r, np.cross(r, d), -d], 1), np.array([x, y, z]), np.tan(np.radians(hf) / 2)
@functools.lru_cache(maxsize=16)
def read(f):
    import cv2, OpenImageIO as oiio
    e = oiio.ImageBuf(DEP(f)).get_pixels(oiio.FLOAT)
    if e.ndim != 3 or e.shape[2] < 4: raise SystemExit("%s has no depth channel (render it with bl_sheet.py and \"depth\": true)" % DEP(f))
    c = cv2.imread(SRC(f)).astype(np.float32) / 255 if EXT == ".png" else np.maximum(e[..., :3], 0) ** G; D = e[..., 3]
    if c.shape[:2] != D.shape: raise SystemExit("picture %s and depth %s differ in size" % (c.shape[:2], D.shape))
    return c, np.where(D > 0, D, FAR).astype(np.float32)
def one(j):
    import cv2, OpenImageIO as oiio
    f, out, rad = j; cv2.setNumThreads(1)
    if "P" not in globals(): setup()
    a, D = read(f); H, W = D.shape; R0, c0, t0 = pose(f); X, Y = np.meshgrid((np.arange(W) + .5 - W / 2) * 2 / W * t0, (H / 2 - np.arange(H) - .5) * 2 / W * t0); V = np.stack([X, Y, -np.ones_like(X)], -1); V /= np.linalg.norm(V, axis=-1, keepdims=True); Q = V @ R0.T * D[..., None] + c0; m0 = np.median(a) + 1e-4; acc = a.copy(); ws = np.ones(D.shape); b = lambda x: cv2.blur(x, (7, 7)); a7 = b(a)
    for k in range(-rad, rad + 1):
        g = f + k
        if k == 0 or not 0 <= g - F0 < len(P) or not os.path.exists(SRC(g)) or not os.path.exists(DEP(g)): continue
        n, Dn = read(g); R1, c1, t1 = pose(g); q = (Q - c1) @ R1; z = np.maximum(-q[..., 2], 1e-3); K = W / 2 / t1; u, v = (q[..., 0] / z * K + W / 2 - .5).astype(np.float32), (H / 2 - q[..., 1] / z * K - .5).astype(np.float32); ok = (q[..., 2] < -1e-3) & (u > 0) & (u < W - 1) & (v > 0) & (v < H - 1)
        w = cv2.remap(n, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); dn = cv2.remap(Dn, u, v, cv2.INTER_NEAREST); dq = np.linalg.norm(q, axis=-1); ok &= np.abs(dn - dq) < .03 * dq + .02                          # seen by both
        e = b(((w - a) ** 2).mean(-1)); s = .075 * (a7.mean(-1) + .35 * m0); t = np.exp(-np.maximum(e / (s * s) - .5, 0) * 1.6) * ok * np.exp(-(k / (rad * .8)) ** 2); acc += w * t[..., None]; ws += t                # and alike in colour
    r = np.maximum(acc / ws[..., None], 0); o = os.path.join(out, os.path.basename(SRC(f)))
    if EXT == ".png": cv2.imwrite(o[:-4] + ".part.png", np.clip(r * 255, 0, 255).round().astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2]); os.replace(o[:-4] + ".part.png", o); return float(ws.mean())
    r = np.concatenate([r ** (1 / G), np.where(D >= FAR, 0, D)[..., None]], -1); w = oiio.ImageOutput.create(o); sp = oiio.ImageSpec(W, H, 4, oiio.HALF); sp.channelnames = ("R", "G", "B", "D"); sp.attribute("compression", "zips"); w.open(o[:-4] + ".part.exr", sp); w.write_image(np.ascontiguousarray(r.astype(np.float32))); w.close(); os.replace(o[:-4] + ".part.exr", o); return float(ws.mean())
if __name__ == "__main__":
    if len(A) < 2 or not opt("--path"): sys.exit(__doc__)
    from concurrent.futures import ProcessPoolExecutor
    setup(); a, b = [int(v) for v in opt("--frames", "%d,%d" % (F0, F0 + len(P) - 1)).split(",")]; os.makedirs(A[1], exist_ok=True)
    if os.path.abspath(A[0]) == os.path.abspath(A[1]): sys.exit("in and out must be different folders: a smoothed frame must not be used for its neighbours")
    F = [f for f in range(a, b + 1) if os.path.exists(SRC(f))]; todo = [f for f in F if not os.path.exists(os.path.join(A[1], os.path.basename(SRC(f))))]; rad = int(opt("--radius", 5))
    with ProcessPoolExecutor(int(opt("--jobs", 12))) as ex: w = list(ex.map(one, [(f, A[1], rad) for f in todo], chunksize=6))
    print("steady: %d of %d frames, %d done before; frames averaged %.1f of %d (mean)" % (len(todo), len(F), len(F) - len(todo), np.mean(w) if w else 0, 2 * rad + 1))
