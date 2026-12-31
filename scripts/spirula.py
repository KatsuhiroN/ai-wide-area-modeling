r"""Spirula Studio from Python: read a training run, render its splats from given cameras, read the views the user saved.
numpy + Pillow.  Needs Spirula Studio v2026.12.15 or later (`spirula render` and `spirula export`).

From the shell:
  python spirula.py check  <run folder | .ply>                       what was found: splat file, dataset, frame shift, saved views, the program
  python spirula.py views  <run folder | .ply>                       the views saved in the viewer (Ctrl+1 .. Ctrl+5), dataset (COLMAP) coordinates
  python spirula.py photos <run folder | .ply> <out_dir> <image name> ... [--sfm DIR] [--width 480]
                                                                      3DGS from exactly the poses of these training photos -> <out_dir>\gs_<stem>.png
  python spirula.py export <run folder | .ply | .spz | .sog | .tar> <out.ply>     plain .ply in training axes, without the SH bands
As a module:
  from spirula import Splat, render_cams
  s = Splat(r"...\outputs\my_run")            # .ply, .dataset, .sfm, .images_dir, .to_ply(X), .to_raw(X), .saved_views()
  render_cams(P, cams, files, width=640)      # cams = camera dicts of project.py (model frame); one start of the program for all pictures

The program: --exe, else the environment variable SPIRULA_EXE, else "exe" in project.json, else `spirula` on the PATH.
GPU: SPIRULA_GPU=<number> (passed on as SS_VK_DEVICE and CUDA_VISIBLE_DEVICES; the Vulkan order may differ from nvidia-smi).
Nothing here touches a Spirula window the user has open; but both need graphics memory.

Frames: the .ply is NOT always in COLMAP coordinates.  Spirula moves a scene that lies far from its origin (scene_center) and can rescale it
(relative_scale); the run folder's scene_transform.json has the similarity:  ply = scale * R @ raw + t.  Splat() applies it.
Cameras of a render project: position in .ply coordinates, rotation (w, x, y, z) camera-to-world, axes x right, y up, z back; focal = fx / width.
"""
import sys, os, re, json, glob, math, shutil, argparse, subprocess, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- small maths ---------------------------------------------------------------------------------------------------
def quat(R):
    """rotation matrix -> (w, x, y, z)"""
    R = np.asarray(R, float)
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    return np.linalg.eigh(K)[1][[3, 0, 1, 2], 3]

def rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def read_json(p):
    try: return json.load(open(p, encoding="utf-8-sig"))
    except (OSError, ValueError): return None

# ---- the .ply ------------------------------------------------------------------------------------------------------
def ply_header(p):
    with open(p, "rb") as f: h = f.read(65536)
    return h[:h.index(b"end_header")].decode("ascii", "replace") if h[:3] == b"ply" and b"end_header" in h else ""

def is_plain(p):
    """an uncompressed 3DGS .ply in training axes: what the numpy tools here can read"""
    h = ply_header(p) if p.lower().endswith(".ply") else ""
    return "f_dc_0" in h and "supersplat_y_up" not in h

def is_splat(p):
    h = ply_header(p); return "f_dc_0" in h or "packed_position" in h

def newest_ply(run):
    """the splat file of a run folder: <run>.ply, or the highest <run>_step-NNN.ply (older versions: step-NNN.ckpt/splat.ply)"""
    c = [p for g in ("*.ply", "*.ckpt/*.ply") for p in glob.glob(os.path.join(glob.escape(run), g)) if is_splat(p)]
    step = lambda p: max([int(v) for v in re.findall(r"step-(\d+)", os.path.relpath(p, run))] or [-1])
    latest = [p for p in c if step(p) < 0]                                     # written as the latest state, without a step in the name
    return max(latest, key=os.path.getmtime) if latest else max(c, key=step) if c else None

def newest_dense(*folders):
    """the dense cloud that `spirula dense` (or the dense step in the window) made for a dataset: the newest point cloud below <dataset>/dense,
    the one Spirula itself trains from.  Folders: the dataset, or its sparse / sparse/0.  The cloud is in COLMAP (raw) coordinates."""
    for d in filter(None, folders):
        d = os.path.abspath(d)
        while re.fullmatch(r"sparse|\d+", os.path.basename(d)) and not os.path.isdir(os.path.join(d, "dense")): d = os.path.dirname(d)
        c = []
        for r, sub, files in os.walk(os.path.join(d, "dense")):
            sub[:] = [s for s in sub if not s.startswith(".")]                 # .work: half-finished runs
            for f in files:
                p = os.path.join(r, f); h = ply_header(p) if f.endswith(".ply") else ""
                if re.search(r"element vertex 0*[1-9]", h) and not re.search(r"element face 0*[1-9]", h) and not is_splat(p): c.append(p)
        if c: return max(c, key=os.path.getmtime)

class Splat:
    """A run folder of Spirula Studio, or a single splat file (then ply = raw unless scene_transform.json lies next to it)."""
    def __init__(self, path):
        path = os.path.abspath(path); self.run = None
        if not os.path.exists(path): sys.exit("not found: " + path)
        d = path if os.path.isdir(path) else os.path.dirname(path)
        for r in (d, os.path.dirname(d)):                                      # the file may lie in <run>/step-NNN.ckpt/
            if os.path.isfile(os.path.join(r, "config.json")) or os.path.isfile(os.path.join(r, "scene_transform.json")): self.run = r; break
        self.ply = newest_ply(path) if os.path.isdir(path) else path
        if not self.ply: sys.exit("no trained splat .ply in " + path)
        self.scale, self.R, self.t = 1.0, np.eye(3), np.zeros(3)
        T = (read_json(os.path.join(self.run, "scene_transform.json")) or {}).get("train_from_world") if self.run else None
        if T: self.scale, self.R, self.t = float(T["scale"]), np.array(T["rotation"]["matrix_3x3_flat_row_major"], float).reshape(3, 3), np.array(T["translation"], float)
        self.has_transform = bool(T); self.config = (read_json(os.path.join(self.run, "config.json")) if self.run else None) or {}
        self.dataset = self._dataset(); D = self.dataset
        rec, img = self.config.get("colmap_recon_dir"), self.config.get("image_dir") or "images"
        self.sfm = os.path.join(D, rec) if D and rec else D
        self.images_dir = os.path.join(D, img) if D else None
    def _dataset(self):
        d = self.config.get("data")
        if not d: return None
        d = os.path.normpath(d if os.path.isabs(d) else os.path.join(self.run, d)); d = d if os.path.isdir(d) else os.path.dirname(d)
        if not os.path.isdir(d) and os.path.basename(os.path.dirname(self.run)) == "outputs": d = os.path.dirname(os.path.dirname(self.run))
        return d if os.path.isdir(d) else None                                 # trained on another computer: give --sfm
    def to_ply(self, X): return self.scale * np.asarray(X, float) @ self.R.T + self.t
    def to_raw(self, X): return (np.asarray(X, float) - self.t) @ self.R / self.scale
    def saved_views(self):
        """Ctrl+1 .. Ctrl+5 in the viewer or the trainer -> list of dict(slot, name, eye, rot (columns right, up, back), fov_h, aspect, time), raw coordinates"""
        p = os.path.join(self.dataset or os.path.dirname(self.ply), ".spirula-views.json"); out = []
        for v in (read_json(p) or {}).get("views", []):
            if v.get("ortho") or v.get("camera_model", 0) != 0: print("saved view %s is not a perspective view: left out" % v.get("slot")); continue
            e, R = np.array(v["pos"], float), rotation(v["rot_wxyz"])
            if not self.dataset: e, R = self.to_raw(e), self.R.T @ R           # without the dataset the viewer stores .ply coordinates
            out.append(dict(slot=int(v["slot"]), name=v.get("name", ""), eye=e, rot=R, fov_h=float(v["fov_deg"]), aspect=float(v.get("aspect") or 0) or 16 / 9, time=v.get("saved_unix", 0)))
        self.views_file = p; return out
    def cfg(self, exe=None):
        c = dict(path=self.run or self.ply, ply=self.ply, ply_from_raw=dict(scale=self.scale, R=self.R.tolist(), t=self.t.tolist()))
        return dict(c, exe=exe) if exe else c

# ---- the program ---------------------------------------------------------------------------------------------------
def find_exe(exe=None):
    for e in (exe, os.environ.get("SPIRULA_EXE"), shutil.which("spirula")):
        if e and (os.path.isfile(e) or shutil.which(e)): return e
    sys.exit("Spirula Studio not found: set SPIRULA_EXE to spirula.exe (or give --exe)")

def run(args, exe=None):
    env = dict(os.environ); g = env.get("SPIRULA_GPU")
    if g: env.update(SS_VK_DEVICE=g, CUDA_VISIBLE_DEVICES=g)
    r = subprocess.run([find_exe(exe)] + [str(a) for a in args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode: sys.exit("spirula %s stopped with code %s (v2026.12.15 or later is needed)\n%s" % (args[0], r.returncode, (r.stdout + r.stderr)[-1500:]))
    return r.stdout

def export_plain(src, out, exe=None):
    run(["export", src, out, "--y-up", "0", "--sh-degree", "0"], exe); return out

def project_json(keys, size, fps, kind, up=(0, 0, 1), quality=97, fmt="png"):
    """Render project of Spirula Studio, one key per picture.  keys = [(position, rotation 3x3, focal = fx / width), ...] in .ply coordinates"""
    K, last = [], None
    for i, (p, R, f) in enumerate(keys):
        q = quat(R); q = -q if last is not None and q @ last < 0 else q; last = q
        K.append(dict(time=i / fps, position=[float(v) for v in p], rotation=q.tolist(), lens=dict(projection="perspective", focal=float(f), distortion=0)))
    return dict(format="spirula-render", version=1, up=[float(v) for v in up], output=dict(kind=kind, width=int(size[0]), height=int(size[1]), fps=fps, image_format=fmt, jpeg_quality=quality, codec="h264", quality=0),
                motion=dict(curve="linear", ease=False, constant_speed=False, loop=False), keyframes=K)

def render_poses(ply, poses, files, exe=None):
    """poses = [dict(p, R, fx, fy, cx, cy, w, h)] in .ply coordinates, pixels of the picture wanted -> files[i].
    The renderer has square pixels and the axis in the middle of the picture: other lenses are drawn on a larger canvas and cut out of it."""
    from PIL import Image
    G = {}
    for i, c in enumerate(poses):
        k = c["fx"] / c["fy"]; hw, hh = max(c["cx"], c["w"] - c["cx"]), max(c["cy"], c["h"] - c["cy"]) * k
        W, H = max(16, 2 * math.ceil(hw - 1e-3)), max(16, 2 * math.ceil(hh - 1e-3))
        x0, y0 = W / 2 - c["cx"], H / 2 - c["cy"] * k; G.setdefault((W, H), []).append((i, (x0, y0, x0 + c["w"], y0 + c["h"] * k)))
    for (W, H), L in G.items():
        with tempfile.TemporaryDirectory(prefix="spirula_") as d:
            keys = [(poses[i]["p"], poses[i]["R"], poses[i]["fx"] / W) for i, _ in L]
            if len(keys) == 1: keys = keys * 2                                 # a sequence needs two keys
            j = os.path.join(d, "cams.json"); o = os.path.join(d, "out"); json.dump(project_json(keys, (W, H), 10, "frames"), open(j, "w"))
            run(["render", j, "-o", o, "--model", ply, "--kind", "frames", "--overwrite"], exe)
            got = sorted(glob.glob(os.path.join(o, "frame_*.png")))
            if len(got) != len(keys): sys.exit("expected %d pictures from Spirula, got %d" % (len(keys), len(got)))
            for (i, box), g in zip(L, got):
                c = poses[i]; os.makedirs(os.path.dirname(os.path.abspath(files[i])), exist_ok=True); size = (int(c["w"]), int(c["h"]))
                with Image.open(g) as im:
                    im = im.convert("RGB"); b = tuple(min(max(v, 0), m) for v, m in zip(box, (W, H, W, H)))
                    (im if b == (0, 0, W, H) and im.size == size else im.resize(size, Image.LANCZOS, box=b)).save(files[i])

def scaled(p, R, w, h, width, fx=None, fy=None, cx=None, cy=None, fov_v=None):
    """one pose for render_poses at the width wanted; lens from fx .. cy (pixels of the w x h photo) or from the vertical field of view"""
    W = int(width or w); H = max(1, round(W * h / w)); a, b = W / w, H / h
    if fx is None: fx = fy = h / 2 / math.tan(math.radians(fov_v) / 2); cx, cy = w / 2, h / 2
    return dict(p=p, R=R, fx=fx * a, fy=fy * b, cx=cx * a, cy=cy * b, w=W, h=H)

def render_cams(P, cams, files, width=None):
    """cams = camera dicts in the model frame (Project.camera, views/<set>.json)"""
    s = P.splat; out = []
    for c in cams:
        p = P.raw_to_ply(P.to_raw(np.array(c["loc"])[None]))[0]; R = P.Rp @ P.R.T @ np.array(c["rot"], float)
        out.append(scaled(p, R, c["w"], c["h"], width, c.get("fx"), c.get("fy"), c.get("cx"), c.get("cy"), c.get("fov_v_deg")))
    render_poses(s["ply"], out, files, s.get("exe"))

# ---- shell ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "views", "photos", "export"]); ap.add_argument("splat"); ap.add_argument("args", nargs="*")
    ap.add_argument("--sfm"); ap.add_argument("--width", type=int, default=480); ap.add_argument("--exe"); a = ap.parse_args()
    if a.what == "export": print(export_plain(a.splat, a.args[0], a.exe)); return
    s = Splat(a.splat)
    if a.what in ("check", "views"):
        V = s.saved_views()
        if a.what == "check":
            print("splat file   %s%s\ndataset      %s\nply = %.6g * R @ raw + %s   (%s)" % (s.ply, "" if is_plain(s.ply) else "   (packed or Y-up: export_points.py converts it)", s.dataset or "unknown (give --sfm)", s.scale, s.t.round(4).tolist(), "scene_transform.json" if s.has_transform else "no scene_transform.json: taken as COLMAP coordinates"))
            print("dense cloud  %s" % (newest_dense(s.dataset, a.sfm) or "none (spirula dense, or the dense step in the window)"))
            e = find_exe(a.exe); run(["render", "--help"], e); run(["export", "--help"], e); print("program      %s   render and export: ok" % e)
        print("saved views  %s: %d" % (s.views_file, len(V)))
        for v in V: print("  %d %-20s eye %s  fov %.0f deg across" % (v["slot"], v["name"], v["eye"].round(3).tolist(), v["fov_h"]))
        return
    import colmap_io as ci; from lens import is_pinhole; from photos import flat
    if len(a.args) < 2: ap.error("photos needs <out_dir> and image names")
    cams, imgs, _ = ci.read_model(a.sfm or s.sfm or sys.exit("give --sfm"), with_points=False); poses, files = [], []
    for n in a.args[1:]:
        if n not in imgs: print("unknown image", n); continue
        im = imgs[n]; c = cams[im["camera_id"]]
        if not is_pinhole(c): sys.exit("%s has a %s lens: make a project (setup_project.py straightens the photos) and use views.py select / splat" % (n, c["model"]))
        r, d, f = ci.cam_axes(im)
        poses.append(scaled(s.to_ply(ci.cam_center(im)), s.R @ np.stack([r, -d, -f], 1), c["width"], c["height"], a.width, *ci.intrinsics(c))); files.append(os.path.join(a.args[0], "gs_" + flat(n) + ".png"))
    if poses: render_poses(s.ply, poses, files, a.exe)
    print("%d pictures -> %s" % (len(files), a.args[0]))

if __name__ == "__main__": main()
