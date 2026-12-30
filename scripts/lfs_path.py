r"""Film of the trained splats along a camera path given in the MODEL frame, rendered by LichtFeld Studio without opening its window.
The same path file drives blender/bl_seq.py, so picture N of both shows the same place: photo (3DGS) | render | solid model, dissolves, wipes.

  python lfs_path.py <project.json> make   <paths.json> <lfs_path.json> [--shot key] [--size 1920x1080] [--fps 24] [--reg reg.json]
  python lfs_path.py <project.json> render <lfs_path.json> <out.mp4> --ply <splats.ply> [--exe LichtFeld-Studio.exe] [--gpu 0] [--crf 6]
  python lfs_path.py <project.json> frames <out.mp4> <dir> [--first 1] [--expect N]            film -> <dir>\0001.jpg ... (needs OpenCV)

paths.json = one line per frame [x, y, z, yaw, pitch, hfov] (metres, degrees; yaw 0 = +y, 90 = +x), or {"shot": [lines], ...}, as for bl_seq.py.
--reg   when the .ply comes from ANOTHER SfM run than project.json (other scale and axes: the first picture is garbage):
        {"s": .., "R": [[3x3]], "t": [3]} with  model = s * R @ splat + t.  Fit it from pictures, not from the points alone: an ICP on a scene with
        repeated piers or windows locks one bay off.  Way that worked: render the splats from guessed poses, match with the photo of that place (SIFT),
        take the depth from the dense cloud, solve the pose (PnP), then fit s, R, t to all camera pairs and look at the cameras left out of the fit.
        A long scene needs a fit per stretch: cut the path and call "make" per stretch.
Size, fps and field of view: LichtFeld takes a focal length for a 24 mm high picture; "make" converts the horizontal field of view with --size, so
"render" must run at that size (it is stored in the file).  Tried with v0.5.4 (path file version 4).  LichtFeld needs one GPU with room for all splats.
Limits: keep the camera within a metre or two of the photographer's track and height (elsewhere the splats fall apart) and turn slowly.  A path close
to the ground can pulse with haze: see splat_veil.py.  The exe can also be given in the environment variable LFS_EXE."""
import sys, os, json, argparse, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FLIP = np.diag([1.0, -1.0, -1.0])                                                       # splat (raw) axes -> LichtFeld's own axes for a file loaded on its own

def quat(R):
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0], [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    return np.linalg.eigh(K)[1][[3, 0, 1, 2], 3]
def rotation(q): w, x, y, z = np.asarray(q, float) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
def axes(yaw, pitch): a, e = np.radians(yaw), np.radians(pitch); f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), -np.sin(a), 0]); return np.stack([r, np.cross(r, f), -f], 1)          # columns right, up, back

def load(path):
    """path file of LichtFeld -> camera places (n, 3), axes (n, 3, 3: columns right, up, back) in the coordinates of the .ply, tan of half the vertical view"""
    J = json.load(open(path)); K = J["keyframes"]; return np.array([k["position"] for k in K]) @ FLIP, np.array([FLIP @ rotation(k["rotation"]) for k in K]), np.array([12 / k["focal_length_mm"] for k in K]), J

def make(a):
    from project import Project
    P = Project(a.project); s, R, t = P.S, P.R, -P.S * P.R @ P.o; L = json.load(open(a.args[0], encoding="utf-8")); w, h = map(int, a.size.split("x"))
    if a.reg: g = json.load(open(a.reg)); s, R, t = float(g["s"]), np.array(g["R"], float), np.array(g["t"], float)
    if isinstance(L, dict):
        if a.shot not in L: sys.exit("--shot must be one of: " + ", ".join(L))
        L = L[a.shot]
    K = []; last = None
    for i, l in enumerate(L):
        x, y, z, yaw, pitch, hfov = l[:6]; q = quat(FLIP @ R.T @ axes(yaw, pitch)); q = -q if last is not None and q @ last < 0 else q; last = q
        K.append(dict(time=i / a.fps, position=(FLIP @ (R.T @ (np.array([x, y, z], float) - t) / s)).tolist(), rotation=q.tolist(), focal_length_mm=float(12 / (np.tan(np.radians(hfov) / 2) * h / w)), easing=0))
    json.dump(dict(version=4, clip_duration=len(K) / a.fps, keyframes=K, made_for=dict(size=[w, h], fps=a.fps)), open(a.args[1], "w")); print("%d pictures, %.1f s -> %s" % (len(K), len(K) / a.fps, a.args[1]))

def render(a):
    J = json.load(open(a.args[0])); m = J.get("made_for") or sys.exit("make the path file with this script (size and fps are stored in it)"); exe = a.exe or os.environ.get("LFS_EXE") or sys.exit("--exe <LichtFeld-Studio.exe> or LFS_EXE is needed")
    if not a.ply: sys.exit("--ply <splats.ply> is needed")
    F = lambda p: os.path.abspath(p).replace("\\", "/"); r = subprocess.run([exe, "--render-camera-path=" + F(a.args[0]), "--render-load=" + F(a.ply), "--render-output=" + F(a.args[1]), "--render-width=%d" % m["size"][0], "--render-height=%d" % m["size"][1], "--render-fps=%g" % m["fps"], "--render-crf=%d" % a.crf], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu)), capture_output=True, text=True, errors="replace")
    if r.returncode or not os.path.exists(a.args[1]): sys.exit("LichtFeld stopped with code %s\n%s" % (r.returncode, (r.stdout + r.stderr)[-1500:]))
    print("%d pictures -> %s" % (len(J["keyframes"]), a.args[1]))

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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("project"); ap.add_argument("what", choices=["make", "render", "frames"]); ap.add_argument("args", nargs=2); ap.add_argument("--shot"); ap.add_argument("--size", default="1920x1080"); ap.add_argument("--fps", type=float, default=24); ap.add_argument("--reg"); ap.add_argument("--ply"); ap.add_argument("--exe"); ap.add_argument("--gpu", default="0"); ap.add_argument("--crf", type=int, default=6); ap.add_argument("--first", type=int, default=1); ap.add_argument("--expect", type=int); a = ap.parse_args(); globals()[a.what](a)
