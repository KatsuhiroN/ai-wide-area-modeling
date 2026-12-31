r"""Project file (project.json) and coordinate frames shared by every tool in this skill.

Frames
  raw   : dataset / COLMAP coordinates (images.txt, points3D, views saved in Spirula Studio)
  ply   : the trained splats of Spirula Studio, which may shift and rescale the scene for training
          ply = s * R_p @ raw + t    (scene_transform.json of the run, copied to project.json "splat"; often the identity)
  model : the frame everything is built in: metres, Z up, origin on the ground under the reference camera,
          +Y = horizontal viewing direction of the reference view, +X = right.  Blender uses this frame 1:1.
          model = S * R @ (raw - origin)

    from project import Project
    P = Project(r"C:\work\scene\project.json")
    Xm = P.to_model(points_raw)              # (N,3) metres
    c = P.camera("frame_0012.png")           # pose + intrinsics in the model frame, ready for Blender
    P.photo_path("frame_0012.png")
"""
import os, json, numpy as np
import exr
from photos import flat, read_json

class Project:
    def __init__(self, path):
        self.path = os.path.abspath(path); self.dir = os.path.dirname(self.path)
        self.cfg = json.load(open(self.path, encoding="utf-8"))
        f = self.cfg["frame"]
        self.R = np.array(f["R"], float); self.o = np.array(f["origin_raw"], float)
        self.S = float(self.cfg["scale"]["m_per_unit"])
        t = self.splat.get("ply_from_raw", {})
        self.sp = float(t.get("scale", 1)); self.Rp = np.array(t.get("R", np.eye(3)), float); self.tp = np.array(t.get("t", [0, 0, 0]), float)
        self.exr = self.cfg.get("exr") or exr.settings(read_json(os.path.join(self.splat.get("path", ""), "config.json"))); exr.use(self.exr)          # how OpenEXR photos are shown
        self._colmap = None

    # ---- frames -------------------------------------------------------------------------------------------
    def to_model(self, X):  return self.S * (np.asarray(X, float) - self.o) @ self.R.T
    def to_raw(self, Xm):   return np.asarray(Xm, float) / self.S @ self.R + self.o
    def dir_to_model(self, d): return np.asarray(d, float) @ self.R.T
    def raw_to_ply(self, X): return self.sp * np.asarray(X, float) @ self.Rp.T + self.tp
    def ply_to_raw(self, X): return (np.asarray(X, float) - self.tp) @ self.Rp / self.sp
    def save(self):
        json.dump(self.cfg, open(self.path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    def set_scale(self, S, source):
        self.cfg["scale"] = dict(m_per_unit=float(S), source=source); self.S = float(S); self.save()

    @property
    def splat(self): return self.cfg.get("splat") or {}

    # ---- data ---------------------------------------------------------------------------------------------
    @property
    def colmap(self):
        if self._colmap is None:
            import colmap_io
            self._colmap = colmap_io.read_model(self.cfg["sparse_dir"], with_points=False)[:2]
        return self._colmap
    @property
    def cams(self): return self.colmap[0]
    @property
    def imgs(self): return self.colmap[1]
    def points_raw(self):
        import colmap_io
        return colmap_io.read_points(self.cfg["sparse_dir"])
    def photo_path(self, name):
        """file of a COLMAP image; setup_project.py linked them (photos.py), also across folders"""
        return self.cfg.get("photo_files", {}).get(name) or os.path.join(self.cfg["images_dir"], name)
    def names(self): return sorted(self.imgs)

    def camera(self, name):
        """Pose and intrinsics of a training photo in the model frame. rot = Blender camera rotation (columns
        = camera x right, y up, z back), loc in metres."""
        import colmap_io
        im = self.imgs[name]; cam = self.cams[im["camera_id"]]
        r, d, f = colmap_io.cam_axes(im)
        rot = np.stack([self.dir_to_model(r), -self.dir_to_model(d), -self.dir_to_model(f)], axis=1)
        fx, fy, cx, cy = colmap_io.intrinsics(cam)
        p = self.photo_path(name); more = dict(exr=self.exr) if exr.is_exr(p) else {}
        return dict(more, name=name, stem=flat(name), loc=self.to_model(colmap_io.cam_center(im)).tolist(), rot=rot.tolist(),
                    fx=fx, fy=fy, cx=cx, cy=cy, w=cam["width"], h=cam["height"], photo=p)

    def all_centers(self):
        """(names, (N,3) model-frame camera centres, (N,3) model-frame forward vectors)."""
        import colmap_io
        ns = self.names(); C, F = [], []
        for n in ns:
            im = self.imgs[n]; C.append(colmap_io.cam_center(im)); F.append(colmap_io.cam_axes(im)[2])
        return ns, self.to_model(np.array(C)), self.dir_to_model(np.array(F))

    def project_model(self, name, Xm):
        """Model-frame points -> pixel coords + depth in photo `name`."""
        import colmap_io
        im = self.imgs[name]; return colmap_io.project(self.cams[im["camera_id"]], im, self.to_raw(Xm))

    def pixel_ray_model(self, name, u, v):
        import colmap_io
        im = self.imgs[name]; C, d = colmap_io.pixel_ray(self.cams[im["camera_id"]], im, u, v)
        return self.to_model(C), self.dir_to_model(d)

    def saved_view_camera(self, v, w=1280):
        """A view saved in Spirula Studio (spirula.Splat.saved_views) -> Blender-ready camera in the model frame."""
        h = max(1, round(w / v["aspect"])); t = np.tan(np.radians(v["fov_h"]) / 2) * h / w
        return dict(name="view", loc=self.to_model(v["eye"]).tolist(), rot=(self.R @ v["rot"]).tolist(), fov_v_deg=float(np.degrees(2 * np.arctan(t))), w=w, h=h)

    def look_camera(self, eye, target, fov_v=60.0, w=1280, h=720):
        """Level camera at model point `eye` looking at `target`."""
        eye = np.asarray(eye, float); f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([1.0, 0, 0])
        return dict(name="look", loc=eye.tolist(), rot=np.stack([r, np.cross(r, f), -f], axis=1).tolist(), fov_v_deg=float(fov_v), w=w, h=h)
