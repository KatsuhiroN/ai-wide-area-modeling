"""Today's 360 footage with known camera poses -> pictures of a virtual camera that looks in world directions (yaw 0 = +y, 90 = +x; pitch up)."""
import os, json, numpy as np, cv2, subprocess, glob
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = os.path.dirname(R); FF = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffmpeg*\bin\ffmpeg.exe"))[0]
CLIP = os.path.join(D, "footage", "clip_a.mp4"); CLIP2 = os.path.join(D, "footage", "clip_b.mp4"); FJ = {int(k): v for k, v in json.load(open(os.path.join(R, "frames.json"))).items()}
TS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", "times.json"); TIMES = {int(k): v for k, v in json.load(open(TS)).items()} if os.path.exists(TS) else {n: (n - 1) * 1.001 + .5 for n in FJ}
def rot(n): f = FJ[n]["faces"]; M = np.array([f["left"], f["top"], f["front"]], float); U, _, V = np.linalg.svd(M); return U @ V            # world -> camera (right, up, front)
KEY = sorted(n for n in FJ if n in TIMES); KT = np.array([TIMES[n] for n in KEY]); KC = np.array([FJ[n]["c"] for n in KEY], float)
def quat(R_):
    m = R_; K = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0], [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0], [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]]) / 3; w, v = np.linalg.eigh(K); return v[[3, 0, 1, 2], np.argmax(w)]
def mat(q): w, x, y, z = q / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
FZ = np.array([1., 1., -1.])[:, None]                                       # (right, up, front) is left-handed: flip the front row for the quaternion
KQ = [quat(rot(n) * FZ) for n in KEY]
for i in range(1, len(KQ)): KQ[i] = KQ[i] if KQ[i] @ KQ[i - 1] >= 0 else -KQ[i]
KQ = np.array(KQ)
def herm(A, t):
    i = int(np.clip(np.searchsorted(KT, t) - 1, 1, len(KT) - 3)); h = KT[i + 1] - KT[i]; u = (t - KT[i]) / h; m0 = (A[i + 1] - A[i - 1]) / (KT[i + 1] - KT[i - 1]); m1 = (A[i + 2] - A[i]) / (KT[i + 2] - KT[i]); return A[i] * (1 + 2 * u) * (1 - u) ** 2 + m0 * h * u * (1 - u) ** 2 + A[i + 1] * u * u * (3 - 2 * u) + m1 * h * u * u * (u - 1)
def pose(t): return herm(KC, t), mat(herm(KQ, t)) * FZ
def basis(yaw, pitch): a, e = np.radians(yaw), np.radians(pitch); f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), -np.sin(a), 0]); return r, np.cross(r, f), f
_G = {}
def view(eq, Rc, yaw, pitch, hfov, w, h):
    """eq: equirect picture (BGR); Rc: world -> camera"""
    r, u, f = basis(yaw, pitch); k = np.tan(np.radians(hfov / 2)); X, Y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, -((np.arange(h) + .5) / h * 2 - 1) * h / w); d = (X[..., None] * k * r + Y[..., None] * k * u + f) @ Rc.T; H, W = eq.shape[:2]; lon = np.arctan2(d[..., 0], d[..., 2]); lat = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2])); mx = ((lon / (2 * np.pi) + .5) * W - .5).astype(np.float32); my = ((.5 - lat / np.pi) * H - .5).astype(np.float32); return cv2.remap(eq, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_WRAP)
def still(n, yaw, pitch, hfov, w=960, h=540): return view(cv2.imread(os.path.join(D, "frame", "frames", "output_frame_%05d.jpg" % n)), rot(n), yaw, pitch, hfov, w, h)
def frames(clip, t0, n, fps=30.0, size=None):
    """decoded pictures from time t0 on"""
    W, H = size or (7680, 3840); p = subprocess.Popen([FF, "-v", "error", "-hwaccel", "cuda", "-ss", "%.4f" % t0, "-i", clip, "-frames:v", str(n), "-r", str(fps)] + (["-vf", "scale=%d:%d" % (W, H)] if size else []) + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=W * H * 3)
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()
if __name__ == "__main__":
    import sys
    A = [a for a in sys.argv[2:]]; T = []
    for a in A: n, y, p, v = [float(q) for q in a.split(":")]; n = min(FJ, key=lambda k: abs(k - n)); im = still(int(n), y, p, v, 640, 360); cv2.putText(im, a + " " + str(np.round(FJ[int(n)]["c"], 1).tolist()), (6, 18), 0, .5, (0, 255, 255), 1, cv2.LINE_AA); T.append(im)
    c = 4; T += [np.zeros_like(T[0])] * (-len(T) % c); cv2.imwrite(sys.argv[1], np.vstack([np.hstack(T[i:i + c]) for i in range(0, len(T), c)]), [1, 88])
