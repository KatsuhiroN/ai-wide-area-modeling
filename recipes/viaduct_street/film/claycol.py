"""The clay model from the camera of the shot 'colour' of day.py, with distances: for the wave of colour.  blender -b --factory-startup -P making/claycol.py -- a b step -> fr/claycol/%04d.jpg + %04d.npy (distance in metres, half size, float16)"""
import bpy, sys, os, math, time; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); sys.path[:0] = [H, M + "/tools", M + "/blender"]; os.chdir(M); A = sys.argv[sys.argv.index("--") + 1:]; sys.argv = sys.argv[:1] + ["--", "none"]
import numpy as np, OpenImageIO as oi, day, clay; from mathutils import Matrix; a, b, st = map(int, A[:3]); O = os.environ.get("OUT", H + "/fr/claycol"); os.makedirs(O, exist_ok=True); W, HH = map(int, os.environ.get("RES", "1920x1080").split("x"))
bpy.ops.wm.open_mainfile(filepath=clay.BL); sc = bpy.context.scene; clay.opts(sc, 64, W, HH); sc.render.use_motion_blur = False; sc.frame_set(660); im = sc.render.image_settings
if hasattr(im, "media_type"): im.media_type = "MULTI_LAYER_IMAGE"
im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "ZIP"; bpy.context.view_layer.use_pass_z = True; co = sc.camera; co.animation_data_clear(); co.data.animation_data_clear(); co.rotation_mode = "XYZ"; CFG = os.path.join(bpy.utils.system_resource("DATAFILES"), "colormanagement", "config.ocio"); t0 = time.time(); EV = sc.view_settings.exposure
for k in range(a, b, st):
    p = O + "/%04d.jpg" % k
    if os.path.exists(p): continue
    c, y, pt, fv = day.pose("colour", k); y, e = math.radians(y), math.radians(pt); f = np.array([math.sin(y) * math.cos(e), math.cos(y) * math.cos(e), math.sin(e)]); r = np.array([math.cos(y), -math.sin(y), 0]); u = np.cross(r, f); m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, c; co.matrix_world = Matrix(m.tolist()); co.data.sensor_fit = "HORIZONTAL"; co.data.angle = math.radians(fv); e_ = O + "/_%d.exr" % os.getpid(); sc.render.filepath = e_; bpy.ops.render.render(write_still=True)
    P = {}; i = oi.ImageInput.open(e_); q = 0
    while i.seek_subimage(q, 0):
        s = i.spec(); X = np.asarray(i.read_image(q, 0, 0, s.nchannels, oi.FLOAT)).reshape(s.height, s.width, -1); pre = str(s.getattribute("name") or ""); q += 1
        for j, n in enumerate(s.channelnames): P[pre + "|" + n] = X[..., j]
    i.close(); N_ = list(P); pick = lambda *t: next(P[n] for n in N_ if all(x in n for x in t)); C = np.stack([next(P[n] for n in N_ if ("Combined" in n) and n.endswith(c)) for c in "RGB"], -1); z = next(P[n] for n in N_ if "Depth" in n or n.endswith(".Z"))
    B = oi.ImageBuf(oi.ImageSpec(s.width, s.height, 3, oi.FLOAT)); B.set_pixels(oi.ROI(), np.ascontiguousarray(C * 2.0 ** EV, np.float32)); R_ = oi.ImageBufAlgo.ociodisplay(B, display="sRGB", view="AgX", fromspace="Linear Rec.709", looks="AgX - Medium High Contrast", colorconfig=CFG); D = oi.ImageBuf(oi.ImageSpec(s.width, s.height, 3, oi.UINT8)); D.set_pixels(oi.ROI(), R_.get_pixels(oi.FLOAT)[:, :, :3].clip(0, 1)); D.specmod().attribute("CompressionQuality", 95); t = p[:-4] + "_part.jpg"; D.write(t); np.save(O + "/%04d.npy" % k, np.minimum(z[::2, ::2], 60000).astype(np.float16)); os.replace(t, p); print("CC %d %.0f s" % (k, time.time() - t0), flush=True)
print("CC done %.0f s" % (time.time() - t0))
