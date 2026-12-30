"""Per-vertex masks (lips, ears, eyelids, scalp) of the base mesh from the add-on's own mask images and from the head shape -> work/masks.npz"""
import os, numpy as np, human as h
from PIL import Image
T = os.path.join(h.D, "textures"); F, FT, G, VT = h.H["F"], h.H["FT"], h.H["G"], h.H["VT"]; out = {}
uv = np.zeros((h.NV, 2)); 
for f, t, g in zip(F, FT, G):
    if g == "body": uv[f] = VT[t]
print(sorted(os.listdir(T)))
for n in ("lips", "ears", "eyelids", "face", "fingernails"):
    p = [q for q in os.listdir(T) if n in q][0]; im = np.asarray(Image.open(os.path.join(T, p)).convert("L")).astype(np.float32) / 255; H, W = im.shape; x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); y = np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1); out[n] = im[y, x] * (np.arange(h.NV) < 13380); print(n, im.shape, (out[n] > .5).sum())
V = h.shape("male", .17); r = h.Rig(V); eye = (r.J["l-eye"] + r.J["r-eye"]) / 2; top = V[:13380, 2].max(); c = np.array([0, r.J["head"][1] - .002, 0]); d = V - c; az = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1])); hh = (V[:, 2] - eye[2]) / (top - eye[2])
line = np.interp(az, [0, 25, 45, 60, 72, 84, 100, 115, 135, 180], [.60, .60, .55, .42, .20, .02, -.02, -.32, -.46, -.52]); s = np.clip((hh - line) / .06 + .5, 0, 1); s[13380:] = 0; s[out["ears"] > .3] = 0; s[h.WT[:, h.BI["head"]] + h.WT[:, h.BI["neck03"]] + h.WT[:, h.BI["neck02"]] < .5] = 0
inner = np.linalg.norm(V - np.array([0, eye[1] + .045, eye[2] - .03]), axis=1) < .035; s[inner] = 0; out["scalp"] = s; out["uv"] = uv; print("scalp", (s > .5).sum()); os.makedirs(os.path.join(h.HERE, "work"), exist_ok=True); np.savez(os.path.join(h.HERE, "work", "masks.npz"), **out)
E = np.array([np.linalg.norm(V[f[0]] - V[f[1]]) for f, g in zip(F, G) if g == "helper-tights"]); print("tights edge", E.mean().round(4), np.percentile(E, [5, 95]).round(4))
