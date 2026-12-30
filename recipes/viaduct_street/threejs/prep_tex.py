r"""Copy CC0 PBR sets (Poly Haven, already on disk) into public/tex for the browser, downsized:
    <id>_c.jpg  colour (sRGB)
    <id>_n.jpg  R, G = normal x, y (OpenGL convention: the DX green is flipped), B = roughness   (4:4:4, so the channels stay apart)
and tex.json with the linear mean colour and mean roughness of each set: the shaders multiply the calibrated procedural colour by
colour / mean, so the average brightness of every material stays as calibrated against the Blender renders.
    python prep_tex.py <folder of Poly Haven sets> [more folders]      (PYTHONPATH with Pillow + numpy)
Each folder holds one sub-folder per set: <id>/<id>_diff_2k.jpg, <id>_nor_dx_2k.jpg, <id>_rough_2k.jpg (the 2K JPG download)."""
import os, sys, json, glob, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "public", "tex"); os.makedirs(OUT, exist_ok=True)
SRC = sys.argv[1:]
if not SRC: sys.exit(__doc__)
SETS = {"asphalt_02": 1024, "concrete_layers_02": 1024, "concrete_floor_worn_001": 1024, "brushed_concrete": 1024, "leafy_grass": 1024, "rock_ground": 1024,
        "white_plaster_02": 512}
def find(sid, kind):
    for s in SRC:
        f = glob.glob(os.path.join(s, sid, "%s_%s_2k.jpg" % (sid, kind)))
        if f: return f[0]
    raise FileNotFoundError(sid + " " + kind)
s2l = lambda a: np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
meta = {}
for sid, n in SETS.items():
    c = Image.open(find(sid, "diff")).convert("RGB").resize((n, n), Image.LANCZOS)
    c.save(os.path.join(OUT, sid + "_c.jpg"), quality=86, optimize=True)
    nr = np.asarray(Image.open(find(sid, "nor_dx")).convert("RGB").resize((n, n), Image.LANCZOS)).astype(np.float32)
    ro = np.asarray(Image.open(find(sid, "rough")).convert("L").resize((n, n), Image.LANCZOS)).astype(np.float32)
    pk = np.dstack([nr[..., 0], 255.0 - nr[..., 1], ro]).clip(0, 255).astype(np.uint8)
    Image.fromarray(pk).save(os.path.join(OUT, sid + "_n.jpg"), quality=84, subsampling=0)
    lin = s2l(np.asarray(c).astype(np.float32) / 255.0)
    meta[sid] = {"mean": [round(float(v), 5) for v in lin.reshape(-1, 3).mean(0)], "rough": round(float(ro.mean() / 255.0), 4), "size": n}
    print(sid, meta[sid], os.path.getsize(os.path.join(OUT, sid + "_c.jpg")) // 1024, "KB +", os.path.getsize(os.path.join(OUT, sid + "_n.jpg")) // 1024, "KB")
json.dump(meta, open(os.path.join(OUT, "tex.json"), "w"), indent=1)
