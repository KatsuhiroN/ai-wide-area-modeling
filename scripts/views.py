r"""Choose training views, render the 3DGS of Spirula Studio from them or from any other place, and take over the views the user saved there.

usage: python views.py <project.json> <command> ...

  select <set> (--names a.png,b.png | --near x,y,z [--n 6] [--maxdist 40] | --every K) [--width 640]
      Writes <project_dir>\views\<set>.json (and a copy in the Blender shared folder): pose + intrinsics of each photo
      in the model frame. --near picks photos that SEE the model point (in front, inside the image, nearest first,
      spread over viewing directions) - the usual way to check one object from several sides.
  splat <set>          Render the 3DGS from exactly the cameras of the set (`spirula render`, no window)
                       -> views\<set>\gs_<stem>.png, same pose and FOV as the photo (<stem>: the image name without extension, "cam0/0001.jpg" -> cam0__0001).
  saved [<set>] [--slot N]   A view the user saved in Spirula Studio (Ctrl+1 .. Ctrl+5; default the newest) -> model-frame camera
                       "view_NN" and its 3DGS picture, appended to the set (default set "user_view").
  look ex,ey,ez tx,ty,tz [<set>] [--fov 60]   3DGS from model-frame eye to target (metres, Z up), appended to the set (default "look").
                       The user's own window is not touched.
  show <set> [out.json]   Camera project with the cameras of the set: dropped on the window of Spirula Studio it shows the user these places.
  find x,y,z [--n 12] [--crop 360] [--out sheet.png]   Photos that see a model point, cropped around it with a marker.
"""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from project import Project
import exr
from photos import flat

def vec(s): return np.array([float(v) for v in s.split(",")])

def seeing(P, X, maxdist=None):
    """Photos whose frustum contains model point X: list of (dist, name, u, v, view dir)."""
    import colmap_io
    out = []
    Xr = P.to_raw(X[None])[0]
    for n, im in P.imgs.items():
        cam = P.cams[im["camera_id"]]
        (u, v), z = (lambda r: (r[0][0], r[1][0]))(colmap_io.project(cam, im, Xr[None]))
        if z <= 0 or not (0 <= u < cam["width"] and 0 <= v < cam["height"]): continue
        d = P.S * np.linalg.norm(colmap_io.cam_center(im) - Xr)
        if maxdist and d > maxdist: continue
        out.append((d, n, u, v, P.dir_to_model(colmap_io.cam_center(im) - Xr) / (d / P.S)))
    return sorted(out)

def spread(cands, n):
    """Nearest views first, but prefer new viewing directions (azimuth bins of 45 deg)."""
    pick, used = [], set()
    for c in cands:
        b = int(((np.degrees(np.arctan2(c[4][1], c[4][0])) + 360) % 360) // 45)
        if b not in used: pick.append(c); used.add(b)
        if len(pick) >= n: return pick
    for c in cands:
        if c not in pick: pick.append(c)
        if len(pick) >= n: break
    return pick

def write_set(P, name, cams):
    os.makedirs(os.path.join(P.dir, "views"), exist_ok=True)
    p = os.path.join(P.dir, "views", name + ".json"); json.dump(cams, open(p, "w", encoding="utf-8"), indent=1)
    sh = P.cfg.get("shared_dir")
    if sh and os.path.isdir(sh):
        os.makedirs(os.path.join(sh, "views"), exist_ok=True)
        json.dump(cams, open(os.path.join(sh, "views", name + ".json"), "w", encoding="utf-8"), indent=1)
    return p

def read_set(P, name): return json.load(open(os.path.join(P.dir, "views", name + ".json"), encoding="utf-8"))
def need_splat(P): return P.splat if P.splat.get("ply") else sys.exit("no splats in project.json: run setup_project.py with --splat <run folder of Spirula Studio>")

def render(P, name, cams, width):
    """3DGS pictures views/<set>/gs_<stem>.png"""
    from spirula import render_cams
    need_splat(P); files = [os.path.join(P.dir, "views", name, "gs_" + flat(c["name"]) + ".png") for c in cams]
    render_cams(P, cams, files, width); return files

def add(P, name, c):
    """append a camera without a photo to a set; its 3DGS picture plays the "photo" role"""
    cams = read_set(P, name) if os.path.exists(os.path.join(P.dir, "views", name + ".json")) else []
    c["name"] = "%s_%02d.png" % (c["name"], len(cams)); c["photo"] = render(P, name, [c], c["w"])[0]
    cams.append(c); print(write_set(P, name, cams), c["name"], "eye(m)", np.round(c["loc"], 2).tolist(), "fov_v %.1f" % c["fov_v_deg"]); print(c["photo"])

def coords_first(rest):
    """Let model-frame points with negative values ("-5,68,2.5") through argparse: options first, then '--', then points."""
    if "--" in rest: return rest
    opts, pos, i = [], [], 0
    while i < len(rest):
        if rest[i].startswith("--"): opts += rest[i:i + 2]; i += 2
        else: pos.append(rest[i]); i += 1
    return opts + ["--"] + pos

def main():
    P = Project(sys.argv[1]); cmd = sys.argv[2]; ap = argparse.ArgumentParser(); rest = sys.argv[3:]
    if cmd in ("look", "find"): rest = coords_first(rest)
    if cmd == "select":
        ap.add_argument("set"); ap.add_argument("--names"); ap.add_argument("--near"); ap.add_argument("--n", type=int, default=6)
        ap.add_argument("--maxdist", type=float); ap.add_argument("--every", type=int)
        a = ap.parse_args(rest)
        if a.names: names = a.names.split(",")
        elif a.near: names = [c[1] for c in spread(seeing(P, vec(a.near), a.maxdist), a.n)]
        elif a.every: names = P.names()[:: a.every]
        else: sys.exit("give --names, --near or --every")
        cams = [P.camera(n) for n in names if n in P.imgs]
        sh = P.cfg.get("shared_dir")
        if sh and os.path.isdir(sh):                      # Blender may not see the dataset folder (Store sandbox)
            from PIL import Image
            od = os.path.join(sh, "views", a.set); os.makedirs(od, exist_ok=True)
            for c in cams:
                q = os.path.join(od, "photo_" + flat(c["name"]) + ".jpg")
                im = exr.open_image(c["photo"], c.get("exr")).convert("RGB"); im.thumbnail((1280, 1280)); im.save(q, quality=90); c["photo_shared"] = q
        print(write_set(P, a.set, cams)); [print(" ", c["name"], np.round(c["loc"], 2).tolist()) for c in cams]
    elif cmd == "splat":
        ap.add_argument("set"); ap.add_argument("--width", type=int, default=640); a = ap.parse_args(rest); cams = read_set(P, a.set)
        render(P, a.set, cams, a.width); print("rendered %d views" % len(cams))
    elif cmd == "saved":
        ap.add_argument("set", nargs="?", default="user_view"); ap.add_argument("--slot", type=int); ap.add_argument("--width", type=int, default=1280); a = ap.parse_args(rest)
        from spirula import Splat
        s = Splat(need_splat(P)["path"]); V = [v for v in s.saved_views() if a.slot in (None, v["slot"])]
        if not V: sys.exit("no saved view%s in %s: ask the user to press Ctrl+1 in the 3D view of Spirula Studio" % (" %d" % a.slot if a.slot else "", s.views_file))
        v = max(V, key=lambda v: v["time"]); print("saved view %d %s" % (v["slot"], v["name"])); add(P, a.set, P.saved_view_camera(v, a.width))
    elif cmd == "look":
        ap.add_argument("eye"); ap.add_argument("target"); ap.add_argument("set", nargs="?", default="look"); ap.add_argument("--fov", type=float, default=60); ap.add_argument("--width", type=int, default=1280); a = ap.parse_args(rest)
        add(P, a.set, P.look_camera(vec(a.eye), vec(a.target), a.fov, a.width, round(a.width * 9 / 16)))
    elif cmd == "show":
        ap.add_argument("set"); ap.add_argument("out", nargs="?"); a = ap.parse_args(rest)
        from spirula import project_json, scaled
        K = []; cams = read_set(P, a.set)
        for c in cams:
            q = scaled(P.raw_to_ply(P.to_raw(np.array(c["loc"]))), P.Rp @ P.R.T @ np.array(c["rot"]), c["w"], c["h"], None, c.get("fx"), c.get("fy"), c.get("cx"), c.get("cy"), c.get("fov_v_deg")); K.append((q["p"], q["R"], q["fx"] / q["w"]))
        J = project_json(K, (cams[0]["w"], cams[0]["h"]), 30, "photo", up=P.Rp @ np.array(P.cfg["frame"]["up_raw"])); J["sources"] = [dict(path=need_splat(P)["ply"])]
        for i, k in enumerate(J["keyframes"]): k["time"] = 2.0 * i
        out = a.out or os.path.join(P.dir, "views", a.set + "_spirula.json"); json.dump(J, open(out, "w", encoding="utf-8"), indent=1); print(out)
    elif cmd == "find":
        ap.add_argument("point"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--crop", type=int, default=360)
        ap.add_argument("--maxdist", type=float); ap.add_argument("--out"); a = ap.parse_args(rest)
        X = vec(a.point); picks = spread(seeing(P, X, a.maxdist), a.n)
        for d, n, u, v, vd in picks: print("%-50s dist %6.1f m  px (%4.0f,%4.0f)  view from az %4.0f deg" % (n, d, u, v, np.degrees(np.arctan2(vd[1], vd[0]))))
        if a.out:
            from PIL import Image, ImageDraw
            T = 240; cols = 4; rows = (len(picks) + cols - 1) // cols; sheet = Image.new("RGB", (cols * T, rows * T), (30, 30, 30))
            for i, (d, n, u, v, vd) in enumerate(picks):
                im = exr.open_image(P.photo_path(n)).convert("RGB"); r = a.crop // 2
                cr = im.crop((int(u) - r, int(v) - r, int(u) + r, int(v) + r)).resize((T, T)); dr = ImageDraw.Draw(cr)
                dr.ellipse((T / 2 - 6, T / 2 - 6, T / 2 + 6, T / 2 + 6), outline=(255, 0, 0), width=2); dr.text((4, 4), "%s %.0fm" % (n[-24:], d), fill=(255, 255, 0))
                sheet.paste(cr, ((i % cols) * T, (i // cols) * T))
            sheet.save(a.out); print(a.out)
    else:
        print(__doc__)

if __name__ == "__main__": main()
