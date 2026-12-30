r"""Data for the Three.js viewer that does not need Blender (plain Python with numpy + Pillow):
    python web\export_data.py
    anim_chase.json / anim_chase.bin, anim_traffic.json / .bin   vehicle poses and camera per frame (model axes), signal timing, smoke, cones
    cover.png     sky cover of the decks, 1 m per pixel over the model area: R = deck cover blurred by the deck height (how much of the sky the
                  viaduct hides at ground level), G = height of the deck soffit (0..40 m), B = 255 where a deck is directly overhead
    scene.json    sun, exposure, sky colours, cover-map extent, comparison viewpoints (compare_cubemap\cameras.json)"""
import os, json, numpy as np, glob
from PIL import Image, ImageFilter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WEB = os.path.join(ROOT, "web", "public")

# ---------- animation
for mode in ("chase", "traffic"):
    D = np.load(os.path.join(ROOT, "anim_%s.npz" % mode))
    tr = D["tr"].astype(np.float32); cam = D["cam"].astype(np.float32); nf = int(D["nf"])
    tr[:, :, 3] = np.unwrap(tr[:, :, 3], axis=1)
    hdr = dict(nf=nf, fps=24, nveh=int(tr.shape[0]), kinds=[str(k) for k in D["kinds"]], names=[str(k) for k in D["names"]], cols=D["cols"].round(4).tolist(),
               channels=["x", "y", "z", "yaw", "pitch", "roll", "body_pitch", "body_roll", "body_z", "steer", "spin", "brake"],
               cuts=[int(c) for c in D["cuts"]], red_from=float(D["red_from"]), cross_from=float(D["cross_from"]),
               smoke=D["smoke"].round(3).tolist(), cones=D["cones"].round(3).tolist(),
               layout="bin: float32 tr[nveh][nf][12] then cam[nf][8] (eye xyz, target xyz, hfov deg, roll deg)")
    with open(os.path.join(WEB, "anim_%s.bin" % mode), "wb") as f:
        f.write(tr.tobytes()); f.write(cam.tobytes())
    json.dump(hdr, open(os.path.join(WEB, "anim_%s.json" % mode), "w"), separators=(",", ":"))
    print(mode, tr.shape, cam.shape, os.path.getsize(os.path.join(WEB, "anim_%s.bin" % mode)) // 1024, "KB")

# ---------- deck cover map
X0, Y0, X1, Y1, R = -60.0, -800.0, 240.0, 120.0, 1.0
W, H = int((X1 - X0) / R), int((Y1 - Y0) / R)
zlo = np.full((H, W), 99.0, np.float32)
import cv2
for nm in ("Deck_E", "Deck_R", "Deck_W", "Fairing_E", "Fairing_W", "Girders_E", "Girders_W", "Girders_R"):
    d = np.load(os.path.join(ROOT, "mesh_out", nm + ".npz")); V = d["V"]; fs = d["fs"]; lp = d["lp"]
    st = np.r_[0, np.cumsum(fs)[:-1]]
    for a, n in zip(st, fs):
        P = V[lp[a:a + n]]; zmin = float(P[:, 2].min())
        if zmin < 4.0: continue
        q = ((P[:, :2] - [X0, Y0]) / R).astype(np.int32)
        m = np.zeros((H, W), np.uint8); x0, y0 = q.min(0); x1, y1 = q.max(0) + 2
        x0, y0 = max(x0, 0), max(y0, 0)
        if x1 <= x0 or y1 <= y0: continue
        sub = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(sub, [q - [x0, y0]], 1)
        reg = zlo[y0:y1, x0:x1]; reg[sub > 0] = np.minimum(reg[sub > 0], zmin)
covered = zlo < 90
cov = covered.astype(np.float32)
blur = cv2.GaussianBlur(cov, (0, 0), 7.0)                     # deck heights 8..20 m: the sky is hidden over about this distance
img = np.zeros((H, W, 4), np.uint8)
img[..., 0] = np.clip(blur * 255, 0, 255); img[..., 1] = np.clip(np.where(covered, zlo, 0) / 40 * 255, 0, 255); img[..., 2] = covered * 255; img[..., 3] = 255
from scipy import ndimage as ndi                                   # G everywhere = soffit height of the NEAREST deck cell (the shader asks
idx = ndi.distance_transform_edt(~covered, return_distances=False, return_indices=True)   # "is this point below the decks around it?")
zn = np.where(covered, zlo, 0)[tuple(idx)]; img[..., 1] = np.clip(zn / 40 * 255, 0, 255)
Image.fromarray(img[::-1]).save(os.path.join(WEB, "cover.png"))     # row 0 = north (max y): the shader flips
print("cover", W, H, "covered cells", int(covered.sum()))

# ---------- scene
cams = json.load(open(os.path.join(ROOT, "compare_cubemap", "cameras.json"), encoding="utf-8"))
views = [dict(stem=c["stem"], note=c.get("note", ""), loc=[round(v, 3) for v in c["loc"]], rot=[[round(v, 5) for v in r] for r in c["rot"]], vfov=90.0) for c in cams]
import math
e, a = math.radians(65.0), math.radians(15.0)
scene = dict(sun_to=[math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)], sun_color=[1.0, 0.96, 0.9], sun_energy=3.6, exposure=1.25,
             sky=dict(horizon=[0.68, 0.78, 0.90], mid=[0.36, 0.55, 0.80], zenith=[0.115, 0.265, 0.60], k=0.78),
             cover=dict(x0=X0, y0=Y0, x1=X1, y1=Y1, res=R), views=views, axes="model (x, y, z up), metres; three = (x, z, -y)")
json.dump(scene, open(os.path.join(WEB, "scene.json"), "w"), separators=(",", ":"))
print("scene views", len(views))
