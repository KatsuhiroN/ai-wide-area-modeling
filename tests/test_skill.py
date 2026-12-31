r"""Tests with a synthetic capture; about a minute.  Needs numpy, Pillow and OpenCV.

  python tests/test_skill.py                    everything that needs no other program
  python tests/test_skill.py Photos             one group: Frames, Dense, Photos, Lenses, Spirula (they can run side by side)
  SPIRULA_EXE=<spirula.exe> python tests/test_skill.py      also draws the splats with the real Spirula Studio (Linux without a screen: xvfb-run -a in front)
"""
import sys, os, json, shutil, subprocess, tempfile, unittest, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(HERE, "..", "scripts"); sys.path[:0] = [HERE, SC]
import synth, lens, photos, colmap_io
from project import Project

def tool(name, *args, ok=True):
    r = subprocess.run([sys.executable, os.path.join(SC, name)] + [str(a) for a in args], capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8")); out = r.stdout + r.stderr
    if ok and r.returncode: raise AssertionError("%s %s\n%s" % (name, args, out))
    return out

class Case(unittest.TestCase):
    def setUp(self): self.d = tempfile.mkdtemp(prefix="skill_"); self.addCleanup(shutil.rmtree, self.d, True)
    def setup_project(self, *args, **kw):
        D, run = synth.make(self.d, **kw); self.pj = os.path.join(self.d, "prj", "project.json"); self.out = tool("setup_project.py", os.path.dirname(self.pj), "--splat", run, *args); return Project(self.pj)
    def balls(self, P): return P.to_model(synth.raw(synth.BALLS))
    def check_photos(self, P, least, tol=.6):
        """the balls lie where the project's cameras say, in every photo of the project"""
        n = 0
        for name in P.names():
            uv, z = P.project_model(name, self.balls(P)); c = P.camera(name)
            for (u, v), zz, col in zip(uv, z, synth.COLORS):
                if zz > 0 and 16 < u < c["w"] - 16 and 16 < v < c["h"] - 16:
                    b = synth.blob(P.photo_path(name), col); self.assertLess(np.hypot(b[0] - u, b[1] - v), tol, (name, (u, v), b)); n += 1
        self.assertGreaterEqual(n, least)

class Frames(Case):
    def test_pinhole(self):
        P = self.setup_project(); self.assertIsNone(P.cfg["lens"]); self.assertIn("photos: 6 of 6", self.out); self.assertIn("reference camera p2.png", self.out); self.check_photos(P, 25)
        B = self.balls(P); np.testing.assert_allclose(B, synth.BALLS, atol=.02)
        np.testing.assert_allclose(P.ply_to_raw(P.raw_to_ply(synth.raw(B))), synth.raw(B)); np.testing.assert_allclose(P.raw_to_ply(synth.ORG), 0, atol=1e-9)
        a, b = (np.load(os.path.join(P.dir, f))["xyz"] for f in self.points()); np.testing.assert_allclose(a.min(0), b.min(0), atol=.05); np.testing.assert_allclose(a.max(0), b.max(0), atol=.05)
    def points(self):
        for k in ("sfm", "3dgs"): tool("export_points.py", self.pj, k)
        return "points_sfm.npz", "points_gs.npz"
    def test_views_with_folders(self):
        """equal file names in two folders stay apart in every picture the tools write"""
        names = ["cam%d/%04d.jpg" % (i % 2, i // 2) for i in range(6)]; sh = os.path.join(self.d, "shared"); os.makedirs(sh); P = self.setup_project("--shared", sh, names=names); tool("views.py", self.pj, "select", "a", "--every", 1)
        self.assertEqual(sorted(os.listdir(os.path.join(sh, "views", "a"))), sorted("photo_%s.jpg" % photos.flat(n) for n in names)); self.assertEqual(len({c["stem"] for c in json.load(open(os.path.join(P.dir, "views", "a.json")))}), 6)
        from PIL import Image
        for n in names: Image.open(P.photo_path(n)).convert("RGBA").save(os.path.join(sh, "views", "a", "bl_%s.png" % photos.flat(n)))
        o = tool("compare_sheet.py", self.pj, "a"); self.assertEqual(o.count("covers 100%"), 6, o); tool("views.py", self.pj, "find", "0,8,1", "--out", os.path.join(self.d, "s.png"))

class Dense(Case):
    """the dense cloud of Spirula Studio: found, moved into the model frame, measured"""
    def scene(self):
        P = self.setup_project(); g = np.random.default_rng(2); n = 60000; self.floor = np.c_[g.uniform(-6, 6, n), g.uniform(.5, 14, n), g.normal(0, .002, n)]; self.wall = np.c_[g.uniform(-4, 4, n), 13 + g.normal(0, .002, n), g.uniform(0, 3, n)]
        self.X = np.r_[self.floor, self.wall]; self.C = np.r_[np.full((n, 3), 60), np.tile([200, 30, 30], (n, 1))]; D = self.D = os.path.join(self.d, "data", "dense"); far = np.full((9, 3), 1e4)
        synth.dense(os.path.join(D, "2026-12-01_fast.ply"), far, far * 0); synth.dense(os.path.join(D, "2026-12-30_balanced.ply"), synth.raw(self.X), self.C); synth.dense(os.path.join(D, ".work", "run", "roma.ply"), far, far * 0)
        with open(os.path.join(D, "mesh.ply"), "wb") as f: f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 9\nproperty float x\nelement face 3\nproperty list uchar int vertex_indices\nend_header\n" + bytes(200))
        for i, f in enumerate(("2026-12-01_fast.ply", "2026-12-30_balanced.ply", ".work/run/roma.ply", "mesh.ply")): os.utime(os.path.join(D, f), (1e9 + i, 1e9 + i))
        return P
    def cloud(self, P): from cloud_slice import Cloud; return Cloud(os.path.join(P.dir, "dense"))
    def test_measured(self):
        P = self.scene(); o = tool("export_points.py", self.pj, "dense"); self.assertIn("2026-12-30_balanced.ply", o); self.assertNotIn("WARNING", o); c = self.cloud(P); self.assertEqual(len(c.X), 120000); T = P.to_model(synth.raw(self.X))
        np.testing.assert_allclose(np.sort(c.X, 0), np.sort(T, 0), atol=1e-3); w = c.box((-3, 12.5, .5), (3, 13.5, 2.5)); self.assertGreater(len(w[0]), 1000); self.assertTrue((w[1] == [200, 30, 30]).all()); self.assertAlmostEqual(np.median(w[0][:, 1]), 13, delta=.03)
        for m in ("color", "ground"): f = os.path.join(self.d, m + ".png"); tool("cloud_slice.py", c_ := os.path.join(P.dir, "dense"), f, "top", "-6,6,0,14,-1,3", .05, "--mode", m); self.assertTrue(os.path.getsize(f) > 1000)
        self.assertIn("normal", tool("cloud_model.py", "plane", c_, "-3,3,12.5,13.5,.5,2.5", "--normal=0,-1,0"))
        self.assertIn("export_points.py", tool("setup_project.py", P.dir, "--rescale", 2 * P.S, "test")); tool("export_points.py", self.pj, "dense", "--box=-3,20,1,3,30,5"); self.assertAlmostEqual(np.median(self.cloud(P).X[:, 1]), 26, delta=.06)
    def test_only_colmap(self):
        """without a training run: found from sparse/0"""
        P = self.scene(); Q = os.path.join(self.d, "p2"); self.assertIn("2026-12-30_balanced.ply", tool("setup_project.py", Q, "--sfm", os.path.join(self.d, "data", "sparse", "0"), "--images", os.path.join(self.d, "data", "images"))); self.assertIn("120000 points ->", tool("export_points.py", os.path.join(Q, "project.json"), "dense"))
    def test_straightened(self):
        P = self.scene(); from up_drift import Surface
        S = Surface(1, [0, 5], 10, [-9, -9], [9, 19], [.02, -.03]); d = os.path.join(self.d, "straight"); os.makedirs(d); c = dict(P.cfg, sfm_dir=d, frame=dict(R=np.eye(3).tolist(), origin_raw=[0, 0, 0]), scale=dict(m_per_unit=1.0), straightened=dict(source=P.path, surface=S.dump())); c.pop("splat")
        json.dump(c, open(os.path.join(d, "project.json"), "w")); tool("export_points.py", os.path.join(d, "project.json"), "dense"); T = S.flat(P.to_model(synth.raw(self.X)))[0]; np.testing.assert_allclose(np.sort(self.cloud(Project(os.path.join(d, "project.json"))).X, 0), np.sort(T, 0), atol=1e-3)
    def test_wrong_or_missing(self):
        P = self.scene(); f = os.path.join(self.d, "other.ply"); synth.dense(f, self.X * 9, self.C); self.assertIn("WARNING", tool("export_points.py", self.pj, "dense", "--ply", f)); shutil.rmtree(self.D); self.assertIn("no dense cloud", tool("export_points.py", self.pj, "dense", ok=False))
        self.assertIn("20100 points", tool("export_points.py", self.pj, "sfm"))

class Photos(Case):
    SUB = ["cam%d/%04d.png" % (i % 2, i // 2) for i in range(6)]
    def test_elsewhere_absolute(self): P = self.setup_project(names=self.SUB, photo=lambda n: "disk/shoot/" + n, image_dir=os.path.join(self.d, "disk", "shoot")); self.assertIn("config.json of the run", self.out); self.check_photos(P, 25)
    def test_elsewhere_relative(self): self.check_photos(self.setup_project(names=self.SUB, photo=lambda n: "shoot/" + n, image_dir="../shoot"), 25)
    def test_dataset_record(self): P = self.setup_project(names=self.SUB, photo=lambda n: "shoot/" + n, image_dir="", record="../shoot"); self.assertIn(".spirula-dataset.json", self.out); self.check_photos(P, 25)
    def test_names_from_dataset(self): self.check_photos(self.setup_project(names=["images/p%d.png" % i for i in range(6)], photo=lambda n: "data/" + n), 25)
    def test_sorted_into_folders(self): self.check_photos(self.setup_project(photo=lambda n: "data/images/day%d/%s" % (int(n[1]) % 2, n)), 25)
    def test_folders_flattened(self): self.check_photos(self.setup_project(names=["a/p%d.png" % i for i in range(6)], photo=lambda n: "data/images/" + n[2:]), 25)
    def test_other_extension(self): self.check_photos(self.setup_project(names=["p%d.JPG" % i for i in range(6)], photo=lambda n: "data/images/" + n[:-3] + "png"), 25)
    def test_moved(self):
        self.setup_project(names=self.SUB, photo=lambda n: "new/x/" + n); self.assertIn("no file for 6 images", self.out)
        self.assertIn("6 of 6", tool("photos.py", self.pj, "--images", os.path.join(self.d, "new"))); self.check_photos(Project(self.pj), 25)
    def test_never_guess(self):
        D = os.path.join(self.d, "i")
        for f in ("x/a.jpg", "y/a.jpg", "cam1/b.jpg", "masks/c.png", "d.jpg"): os.makedirs(os.path.dirname(os.path.join(D, f)), exist_ok=True); open(os.path.join(D, f), "w").close()
        _, extra, lost, twice = photos.link(["a.jpg", "cam0/b.jpg", "c.jpg", "q/d.jpg", "r/d.jpg"], [(D, "")]); self.assertEqual((extra, sorted(lost), sorted(twice)), ({}, ["c.jpg", "cam0/b.jpg"], ["a.jpg", "q/d.jpg", "r/d.jpg"]))

class Lenses(Case):
    def test_formulas(self):
        """against numbers of COLMAP itself (pycolmap 4.2.1, img_from_cam)"""
        R = json.load(open(os.path.join(HERE, "lens_reference.json")))
        for r in R["lenses"]:
            uv = lens._map(dict(model=r["model"], width=R["width"], height=R["height"], params=r["params"]), R["rays"]); ref = np.array([[np.nan] * 2 if p is None else p for p in r["uv"]]); m = np.isfinite(ref[:, 0])
            self.assertGreater(m.sum(), 5); np.testing.assert_allclose(uv[m], ref[m], atol=1e-5, err_msg=r["model"])
        self.assertEqual({r["model"] for r in R["lenses"]}, {m for m, _ in colmap_io.CAMERA_MODELS.values()})
    def test_barrel(self): P = self.setup_project(camera=("OPENCV", 640, 480, [500, 520, 350, 215, -.2, .03, .001, -.002])); self.assertEqual(P.names()[0], "p0.png"); self.assertEqual(set(P.cfg["photo_files"]), set()); self.check_photos(P, 20)
    def test_pincushion(self): self.check_photos(self.setup_project(camera=("SIMPLE_RADIAL", 640, 480, [500, 320, 240, .15])), 20)
    def test_fisheye(self):
        P = self.setup_project(camera=("OPENCV_FISHEYE", 1200, 1200, [370, 370, 600, 600, .02, -.004, 0, 0]), names=Photos.SUB); self.assertIn("cam0/0001_front.png", P.names()); self.assertNotIn("cam0/0001_back.png", P.names()); self.check_photos(P, 20, 1)
        from pano_cam import Rig
        self.assertEqual(len(Rig(self.pj).keys), 6)
        t = os.path.getmtime(P.photo_path("cam0/0001_front.png")); self.assertIn("straightening 0 photos", tool("setup_project.py", P.dir, "--splat", P.splat["path"])); self.assertEqual(t, os.path.getmtime(P.photo_path("cam0/0001_front.png")))
    def test_panorama(self):
        P = self.setup_project("--ref", "p_0002.jpg", camera=("EQUIRECTANGULAR", 2400, 1200, [2400, 1200]), names=["p_%04d.jpg" % i for i in range(6)]); self.assertEqual(len(P.names()), 36); self.assertIn("reference camera p_0002_front.jpg", self.out); self.check_photos(P, 20, 1)
        o = os.path.join(self.d, "l.jpg"); tool("pano_cam.py", self.pj, "look", o, "2:0:0:80"); self.assertTrue(os.path.exists(o))
    def test_tiny_distortion_is_left(self): self.assertIsNone(self.setup_project(camera=("SIMPLE_RADIAL", 640, 480, [500, 320, 240, 1e-4])).cfg["lens"])

@unittest.skipUnless(os.environ.get("SPIRULA_EXE"), "SPIRULA_EXE is not set")
class Spirula(Case):
    def check_splats(self, P, name, least, tol):
        n, worst = 0, 0
        for c in json.load(open(os.path.join(P.dir, "views", name + ".json"))):
            f = os.path.join(P.dir, "views", name, "gs_" + photos.flat(c["name"]) + ".png")
            from PIL import Image
            W, H = Image.open(f).size; q = (self.balls(P) - c["loc"]) @ np.array(c["rot"])
            if c.get("fx"): fx, fy, cx, cy = c["fx"] * W / c["w"], c["fy"] * H / c["h"], c["cx"] * W / c["w"], c["cy"] * H / c["h"]
            else: fx = fy = H / 2 / np.tan(np.radians(c["fov_v_deg"]) / 2); cx, cy = W / 2, H / 2
            for p, col in zip(q, synth.COLORS):
                u, v = cx - fx * p[0] / p[2], cy + fy * p[1] / p[2]
                if p[2] < 0 and 20 < u < W - 20 and 20 < v < H - 20: b = synth.blob(f, col); e = np.hypot(b[0] - u, b[1] - v); self.assertLess(e, tol, (f, (u, v), b)); n += 1; worst = max(worst, e)
        self.assertGreaterEqual(n, least); print("%s: %d balls, worst %.2f px" % (name, n, worst))
    def test_same_view_as_photo(self): P = self.setup_project(names=Photos.SUB); tool("views.py", self.pj, "select", "a", "--every", 1); tool("views.py", self.pj, "splat", "a", "--width", 640); self.check_splats(P, "a", 25, 1.5)
    def test_faces(self): P = self.setup_project(camera=("EQUIRECTANGULAR", 2400, 1200, [2400, 1200]), names=["p_%04d.jpg" % i for i in range(6)]); tool("views.py", self.pj, "select", "a", "--names", "p_0002_front.jpg,p_0004_front.jpg"); tool("views.py", self.pj, "splat", "a", "--width", 640); self.check_splats(P, "a", 8, 1.5)
    def test_saved_look_show(self):
        P = self.setup_project(); tool("spirula.py", "check", P.splat["path"]); tool("views.py", self.pj, "saved"); self.check_splats(P, "user_view", 4, 1.5); tool("views.py", self.pj, "look", "0,0,1.6", "0,8,1", "look"); self.check_splats(P, "look", 4, 1.5); tool("views.py", self.pj, "show", "look")
        self.assertIn("1 pictures", tool("spirula.py", "photos", P.splat["path"], os.path.join(self.d, "ph"), "p1.png"))
    def test_film_and_export(self):
        P = self.setup_project(); d = os.path.join(self.d, "film"); j = os.path.join(self.d, "paths.json"); c = os.path.join(self.d, "cam.json"); json.dump([[x, 0, 1.6, 0, -3, 70] for x in np.linspace(-1, 1, 5)], open(j, "w"))
        tool("splat_path.py", self.pj, "make", j, c, "--size", "640x360"); tool("splat_path.py", self.pj, "render", c, d); self.assertEqual(sorted(os.listdir(d)), ["%04d.jpg" % i for i in range(1, 6)])
        f = 320 / np.tan(np.radians(35))
        for i, x in enumerate(np.linspace(-1, 1, 5)):                                                 # red ball: every picture has its own camera
            a = np.radians(-3); q = self.balls(P)[0] - [x, 0, 1.6]; z = q[1] * np.cos(a) + q[2] * np.sin(a); u, v = 320 + f * q[0] / z, 180 - f * (q[2] * np.cos(a) - q[1] * np.sin(a)) / z; b = synth.blob(os.path.join(d, "%04d.jpg" % (i + 1)), synth.COLORS[0]); self.assertLess(np.hypot(b[0] - u, b[1] - v), 1.5, (i, (u, v), b))
        o = os.path.join(self.d, "plain.ply"); tool("spirula.py", "export", P.splat["ply"], o); self.assertEqual(len(colmap_io.read_ply(o)["xyz"]), 20100)

if __name__ == "__main__": unittest.main(warnings="ignore")
