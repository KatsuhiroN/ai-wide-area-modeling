r"""Film of the trained splats along a camera path given in the MODEL frame, rendered by Spirula Studio without opening its window.
The same path file drives blender/bl_seq.py, so picture N of both shows the same place: photo (3DGS) | render | solid model, dissolves, wipes.

  python splat_path.py <project.json> make   <paths.json> <cam.json> [--shot key] [--size 1920x1080] [--fps 24] [--reg reg.json]
  python splat_path.py <project.json> render <cam.json> <out.mp4 | dir> [--ply <splats.ply>] [--exe spirula.exe] [--gpu 0]
                                                     a folder gives <dir>\0001.jpg ... directly, without the loss of a film codec
  python splat_path.py <project.json> frames <out.mp4> <dir> [--first 1] [--expect N]          film -> <dir>\0001.jpg ... (needs OpenCV)

paths.json = one line per frame [x, y, z, yaw, pitch, hfov] (metres, degrees; yaw 0 = +y, 90 = +x), or {"shot": [lines], ...}, as for bl_seq.py.
cam.json is a camera project of Spirula Studio: dropped on its window it opens in Render mode, where the move can be looked at and changed.
--ply   default: the splats of project.json (setup_project.py --splat).
--reg   when the .ply comes from ANOTHER SfM run than project.json (other scale and axes: the first picture is garbage):
        {"s": .., "R": [[3x3]], "t": [3]} with  model = s * R @ ply + t.  Fit it from pictures, not from the points alone: an ICP on a scene with
        repeated piers or windows locks one bay off.  Way that worked: render the splats from guessed poses, match with the photo of that place (SIFT),
        take the depth from the dense cloud, solve the pose (PnP), then fit s, R, t to all camera pairs and look at the cameras left out of the fit.
        A long scene needs a fit per stretch: cut the path and call "make" per stretch.
Size and field of view: the lens is stored as focal / width, so "render" uses the size stored by "make".  Use even numbers for a film.
Needs Spirula Studio v2026.12.15 or later (see spirula.py) and one GPU with room for all splats.  A film needs a GPU encoder or ffmpeg on the PATH.
Limits: keep the camera within a metre or two of the photographer's track and height (elsewhere the splats fall apart) and turn slowly.  A path close
to the ground can pulse with haze: see splat_veil.py."""
import sys, os, glob, json, argparse, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spirula

def axes(yaw, pitch): a, e = np.radians(yaw), np.radians(pitch); f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), -np.sin(a), 0]); return np.stack([r, np.cross(r, f), -f], 1)          # columns right, up, back

def load(path):
    """cam.json -> camera places (n, 3), axes (n, 3, 3: columns right, up, back) in the coordinates of the .ply, tan of half the vertical view, picture size"""
    J = json.load(open(path)); K, o = J["keyframes"], J["output"]; w, h = o["width"], o["height"]
    if J.get("motion", {}).get("curve") != "linear" or any(abs(k["time"] * o["fps"] - i) > .01 or "lens" not in k for i, k in enumerate(K)): sys.exit("one key per picture is needed: make the file with splat_path.py make")
    return np.array([k["position"] for k in K]), np.array([spirula.rotation(k["rotation"]) for k in K]), np.array([.5 * h / w / k["lens"]["focal"] for k in K]), (w, h)

def make(a):
    from project import Project
    P = Project(a.project); L = json.load(open(a.args[0], encoding="utf-8")); w, h = map(int, a.size.split("x"))
    if w % 2 or h % 2: sys.exit("--size must be even numbers")
    s, R = P.sp / P.S, P.Rp @ P.R.T; t = P.raw_to_ply(P.o)                                # ply = s * R @ model + t
    if a.reg: g = json.load(open(a.reg)); s, R = 1 / float(g["s"]), np.array(g["R"], float).T; t = -s * R @ np.array(g["t"], float)
    if isinstance(L, dict):
        if a.shot not in L: sys.exit("--shot must be one of: " + ", ".join(L))
        L = L[a.shot]
    if len(L) < 2: sys.exit("a path needs two pictures or more")
    K = [(s * R @ np.array(l[:3], float) + t, R @ axes(l[3], l[4]), .5 / np.tan(np.radians(l[5]) / 2)) for l in L]
    json.dump(spirula.project_json(K, (w, h), a.fps, "video", up=R @ [0, 0, 1]), open(a.args[1], "w")); print("%d pictures, %.1f s -> %s" % (len(K), len(K) / a.fps, a.args[1]))

def render(a):
    from project import Project
    S = Project(a.project).cfg.get("splat", {}); ply = a.ply or S.get("ply") or sys.exit("--ply <splats.ply> is needed"); n = len(load(a.args[0])[0]); out = a.args[1]
    if a.gpu: os.environ["SPIRULA_GPU"] = a.gpu
    base = ["render", os.path.abspath(a.args[0]), "--model", os.path.abspath(ply), "--overwrite"]; exe = a.exe or S.get("exe")
    if out.lower().endswith(".mp4"): spirula.run(base + ["--kind", "video", "--codec", "h264", "-o", os.path.abspath(out)], exe)
    else:
        os.makedirs(out, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="spirula_", dir=out) as d:                # same disk: the pictures are only renamed
            J = json.load(open(a.args[0])); J["output"].update(kind="frames", image_format="jpeg"); j = os.path.join(d, "cam.json"); json.dump(J, open(j, "w")); base[1] = os.path.abspath(j)
            spirula.run(base + ["--kind", "frames", "-o", os.path.abspath(os.path.join(d, "out"))], exe); F = sorted(glob.glob(os.path.join(glob.escape(d), "out", "frame_*.jpg")))
            if len(F) != n: sys.exit("expected %d pictures, got %d" % (n, len(F)))
            for i, f in enumerate(F): os.replace(f, os.path.join(out, "%04d.jpg" % (a.first + i)))
    print("%d pictures -> %s" % (n, out))

def frames(a):
    import cv2
    v = cv2.VideoCapture(a.args[0]); os.makedirs(a.args[1], exist_ok=True); n = 0
    while True:
        ok, im = v.read()
        if not ok: break
        cv2.imencode(".jpg", im, [1, 97])[1].tofile(os.path.join(a.args[1], "%04d.jpg" % (a.first + n))); n += 1
    print("%d pictures -> %s" % (n, a.args[1]))
    if a.expect and n != a.expect: sys.exit("expected %d pictures: the film belongs to another version of the path" % a.expect)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("project"); ap.add_argument("what", choices=["make", "render", "frames"]); ap.add_argument("args", nargs=2); ap.add_argument("--shot"); ap.add_argument("--size", default="1920x1080"); ap.add_argument("--fps", type=float, default=24); ap.add_argument("--reg"); ap.add_argument("--ply"); ap.add_argument("--exe"); ap.add_argument("--gpu"); ap.add_argument("--first", type=int, default=1); ap.add_argument("--expect", type=int); a = ap.parse_args(); globals()[a.what](a)
