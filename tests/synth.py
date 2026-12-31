r"""A small synthetic capture in the formats the skill reads: coloured balls over a tilted ground far from the origin, photos through any COLMAP lens,
the COLMAP text files and a run folder as Spirula Studio writes it (shifted and halved splats, config.json, scene_transform.json, a saved view)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import spirula, lens, exr
from PIL import Image
BALLS = np.array([[0, 8, 1], [-3, 9, 2], [3, 10, 1.5], [1, 12, 3], [-2, 7, .5]], float)          # metres, ground at z = 0
COLORS = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255]])
Q = spirula.rotation([.9, .3, .1, .2]); ORG = np.array([120., -40, 15])
def raw(X): return np.asarray(X) @ Q.T + ORG
PLACES = ((-2, .2), (-1, .1), (0, 0), (1, -.1), (2, -.2), (0, -.3))                              # x of the camera, heading
PIN = ("PINHOLE", 640, 480, [500, 520, 350, 215])                                                 # off-centre on purpose

def photo_exr(path, a):
    """8-bit sRGB picture as linear light with the primaries of ACEScg in the header"""
    x = a / 255; x = np.where(x < .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); exr.save(path, x @ np.linalg.inv(np.reshape(exr.TO_709["ACEScg"], (3, 3))).T, exr.PRIMARIES["ACEScg"])

def make(root, camera=PIN, names=None, photo=lambda n: "data/images/" + n, image_dir="images", record=None):
    """names: COLMAP image names; photo(name): where the file goes below root (None: no file); image_dir: what config.json says"""
    D = os.path.join(root, "data"); run = os.path.join(D, "outputs", "run1"); [os.makedirs(d, exist_ok=True) for d in (os.path.join(D, "sparse", "0"), run)]
    names = names or ["p%d.png" % i for i in range(6)]; cam = dict(zip(("model", "width", "height", "params"), camera)); P = []; w, h = cam["width"], cam["height"]
    for n, (x, a) in zip(names, PLACES):
        f = np.array([np.sin(a), np.cos(a), -.05]); f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); R = np.stack([r, np.cross(f, r), f]) @ Q.T; t = -R @ raw([[x, 0, 1.6]])[0]; P.append((R, t))
        if photo(n) is None: continue
        a = np.zeros((h, w, 3), np.uint8); uv, ok = lens.forward(cam, raw(BALLS) @ R.T + t); V, U = np.mgrid[:h, :w] + .5
        for (u, v), k, c in zip(uv, ok, COLORS):
            if k: a[np.hypot(U - u, V - v) < 9.3] = c
        p = os.path.join(root, photo(n)); os.makedirs(os.path.dirname(p), exist_ok=True); (photo_exr(p, a) if p.endswith(".exr") else Image.fromarray(a).save(p, **({"quality": 97} if p.endswith("jpg") else {})))
    S = os.path.join(D, "sparse", "0"); nums = lambda a: " ".join("%.12g" % v for v in a)
    open(os.path.join(S, "cameras.txt"), "w").write("1 %s %d %d %s\n" % (cam["model"], w, h, nums(cam["params"])))
    open(os.path.join(S, "images.txt"), "w").write("".join("%d %s %s 1 %s\n\n" % (i, nums(spirula.quat(R)), nums(t), n) for i, (n, (R, t)) in enumerate(zip(names, P), 1)))
    g = np.random.default_rng(1); m = 20000; X = raw(np.r_[np.c_[g.uniform(-6, 6, m), g.uniform(.5, 14, m), g.normal(0, .01, m)], np.repeat(BALLS, 20, 0)]); c = np.r_[np.full((m, 3), 60), np.repeat(COLORS, 20, 0)]
    np.savetxt(os.path.join(S, "points3D.txt"), np.c_[np.arange(len(X)), X, c, np.zeros(len(X))], fmt="%.9g")
    s, t = .5, -.5 * ORG; F = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split(); A = np.zeros((len(X), len(F)), "<f4")
    A[:, :3] = s * X + t; A[:, 6:9] = (c / 255 - .5) / .2820948; A[:, 9] = 4; A[:, 10:13] = np.log(s * np.r_[np.full(m, .03), np.full(100, .12)])[:, None]; A[:, 13] = 1
    with open(os.path.join(run, "run1.ply"), "wb") as f: f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n%send_header\n" % (len(A), "".join("property float %s\n" % k for k in F))).encode() + A.tobytes())
    dump = lambda o, *p: json.dump(o, open(os.path.join(*p), "w"))
    dump(dict(data=D, image_dir=image_dir, colmap_recon_dir=""), run, "config.json"); dump(dict(train_from_world=dict(scale=s, rotation=dict(matrix_3x3_flat_row_major=np.eye(3).ravel().tolist()), translation=t.tolist())), run, "scene_transform.json")
    if record: dump(dict(folders=dict(image_dir=record)), D, ".spirula-dataset.json")
    R, t = P[2]; dump(dict(version=1, views=[dict(slot=1, name="here", pos=(-R.T @ t).tolist(), rot_wxyz=spirula.quat(R.T * [1, -1, -1]).tolist(), camera_model=0, fov_deg=70., ortho=False, aspect=1.6, saved_unix=5)]), D, ".spirula-views.json")
    return D, run

def dense(path, X, C):
    """a point cloud as `spirula dense` writes it: double coordinates, colours, no normals, the number of points with leading zeros"""
    A = np.empty(len(X), [("p", "<f8", 3), ("c", "u1", 3)]); A["p"], A["c"] = X, C; os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f: f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %020d\n" % len(A) + "".join("property %s\n" % k for k in ("double x", "double y", "double z", "uchar red", "uchar green", "uchar blue")) + "end_header\n").encode() + A.tobytes())

def blob(path, color):
    """centre (u, v) and size of the pixels of that colour in a picture"""
    a = np.asarray(Image.open(path).convert("RGB"), float); v, u = np.nonzero(np.abs(a - color).max(2) < 110); return (u.mean() + .5, v.mean() + .5, len(u)) if len(u) else (np.nan, np.nan, 0)
