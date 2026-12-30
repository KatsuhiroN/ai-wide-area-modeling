"""Photo crops.  view(frame, heading, pitch, hfov, w, h) -> RGB array, taken from the original cubemap faces (1920 px per 90 deg);
project(frame, P, heading, pitch, hfov, w, h) -> px ; aim(frame, P) -> heading, pitch, distance ; near(P, n) -> frames near a point
 CLI: python look2.py out.jpg wxh cols frame:heading:pitch:fov ...       or  frame@x,y,z[:fov]  (aimed at a point)"""
import sys, os, json, numpy as np, cv2
from cfg import EQ, ROOT, CAPTURE
_J = json.load(open(os.path.join(ROOT, "frames.json"))); FR = {int(k): np.array(v["c"]) for k, v in _J.items()}; _e = {}; _f = {}
def eq(f):
    if f not in _e:
        if len(_e) > 24: _e.pop(next(iter(_e)))
        _e[f] = cv2.imread("%s/e%04d.jpg" % (EQ, f))[:, :, ::-1]
    return _e[f]
def face(f, a):
    if (f, a) not in _f:
        if len(_f) > 60: _f.pop(next(iter(_f)))
        _f[f, a] = cv2.imread("%s/images/output_frame_%05d_%s.jpg" % (CAPTURE, f, a))[:, :, ::-1]
    return _f[f, a]
def axes(hd, pt): a, e = np.radians(hd), np.radians(pt); f = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), -np.sin(a), 0]); return r, np.cross(r, f), f
def rays(f, V):
    """colours along the directions V (..., 3) of frame f"""
    out = np.zeros(V.shape[:-1] + (3,), np.uint8); best = np.full(V.shape[:-1], .2); V = V / np.linalg.norm(V, axis=-1, keepdims=True); idx = np.full(V.shape[:-1], -1); Q = []
    for i, (a, R) in enumerate(_J[str(f)]["faces"].items()): q = V @ np.array(R); z = -q[..., 2]; m = z > best; best = np.where(m, z, best); idx = np.where(m, i, idx); Q.append((a, q))
    step = np.median(np.linalg.norm(np.diff(V, axis=1), axis=-1)) * 960                                            # source pixels per output pixel
    for i, (a, q) in enumerate(Q):
        m = idx == i
        if not m.any(): continue
        z = np.maximum(-q[..., 2], .2); u, v = (960 * q[..., 0] / z + 959.5).astype(np.float32), (-960 * q[..., 1] / z + 959.5).astype(np.float32); im = face(f, a)
        if step > 1.5: im = cv2.GaussianBlur(im, (0, 0), step * .42)
        out[m] = cv2.remap(im, u, v, cv2.INTER_CUBIC if step < .8 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[m]
    return out
def view(f, hd, pt, fov, w=900, h=700): r, u, d = axes(hd, pt); k = w / 2 / np.tan(np.radians(fov) / 2); x, y = np.meshgrid((np.arange(w) + .5 - w / 2) / k, (h / 2 - np.arange(h) - .5) / k); return rays(int(f), x[..., None] * r + y[..., None] * u + d)
def project(f, P, hd, pt, fov, w=900, h=700): r, u, d = axes(hd, pt); k = w / 2 / np.tan(np.radians(fov) / 2); q = np.asarray(P, float) - FR[f]; z = q @ d; return np.stack([w / 2 + q @ r / z * k, h / 2 - q @ u / z * k], -1), z
def aim(f, P): q = np.asarray(P, float) - FR[f]; return np.degrees(np.arctan2(q[0], q[1])) % 360, np.degrees(np.arctan2(q[2], np.hypot(q[0], q[1]))), float(np.linalg.norm(q))
def near(P, n=8, dmin=.6, dmax=99, spread=25):
    """frames near P seen from directions at least spread degrees apart, nearest first"""
    c = sorted((aim(f, P)[2], f) for f in FR); out = []
    for d, f in c:
        if not dmin < d < dmax: continue
        h = aim(f, P)[0]
        if all(abs((h - g + 180) % 360 - 180) > spread or abs(d - e) > .8 * e for g, e, _ in out): out.append((h, d, f))
        if len(out) >= n: break
    return [f for _, _, f in out]
def sheet(L, out, cols, labels=None):
    from PIL import Image, ImageDraw, ImageFont
    ft = ImageFont.truetype("arial.ttf", 16); h = max(a.shape[0] for a in L); w = max(a.shape[1] for a in L); R = (len(L) + cols - 1) // cols; S = Image.new("RGB", (w * cols, h * R))
    for i, a in enumerate(L): S.paste(Image.fromarray(a), (i % cols * w, i // cols * h)); labels and ImageDraw.Draw(S).text((i % cols * w + 5, i // cols * h + 3), labels[i], font=ft, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    S.save(out, quality=90)
def snap(f): return min(FR, key=lambda k: abs(k - int(f)))
def spec(v):
    if "@" in v: f, q = v.split("@"); f = snap(f); p, *fov = q.split(":"); hd, pt, d = aim(int(f), [float(x) for x in p.split(",")]); return int(f), hd, pt, float(fov[0]) if fov else 60.
    s = v.split(":"); return snap(s[0]), float(s[1]), float(s[2]), float(s[3])
if __name__ == "__main__":
    w, h = map(int, sys.argv[2].split("x")); V = [spec(v) for v in sys.argv[4:]]; sheet([view(*v, w, h) for v in V], sys.argv[1], int(sys.argv[3]), ["%d:%.0f:%.0f:%.0f" % v for v in V])
