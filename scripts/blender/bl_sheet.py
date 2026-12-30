r"""Many frames of a shot in ONE Cycles render: an OSL camera gives every tile of a large picture its own camera, so that the scene (and its millions
of scattered plants) is loaded once per sheet instead of once per frame.  For scenes in which only the camera moves.  Started like bl_seq.py:

  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_sheet.py SEQ @shot.json
SEQ = {"out": dir, "name": "shot01", "frames": [1, 240], "part": "0/2",       part i/n: every n-th sheet; one process per GPU ("gpu": 0 / 1)
       "path": "paths.json", "shot": "shot01",       camera path as in bl_seq.py: [x, y, z, yaw, pitch, hfov] per frame; without it the scene's own camera
       "size": [1920, 1080], "tiles": [2, 3], "spp": 64, "threshold": 0.02, "gpu": 0, "hide": "regex", "keep_gb": 8,
       "depth": true, "far": 10000, "margin": 8}
Result: <name>_0001.exr ... linear half float, channels R G B and, with "depth", D = distance to the first surface in metres (0 = sky): steady.py and
bl_solid.py use it.  Finished frames are left out when it is started again; a frame counts only when it is complete.

When it pays: frame time of bl_seq.py mostly "loading" (scatter, big meshes) and not sampling.  Measure one sheet first; the picture may be as large as the
GPU memory allows (6 to 24 frames of 632 x 864 or 4 to 6 of 1920 x 1080 on 24 GB).  No motion blur, no depth of field, no lens shift, nothing animated.
"far" is the clipping distance: Blender's default of 1000 m cuts off distant hills without a word.  The margin round every tile keeps the denoiser from
mixing neighbours."""
import bpy, os, sys, json, time, math, re, numpy as np, OpenImageIO as oiio
from cycles import osl
_c = globals()["SEQ"]; s = bpy.context.scene; r = s.render; c = s.cycles; out = os.path.abspath(_c["out"]); os.makedirs(out, exist_ok=True); name = _c.get("name", "f"); a, b = _c.get("frames", [s.frame_start, s.frame_end]); part, n_ = [int(v) for v in str(_c.get("part", "0/1")).split("/")]; PW, PH = _c.get("size", [1920, 1080]); nc, nr = _c.get("tiles", [2, 2]); G = int(_c.get("margin", 8)); D_ = bool(_c.get("depth")); s.timeline_markers.clear()
def free_gb():
    if os.name != "nt":
        try: return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 2 ** 20
        except Exception: return 1e9
    import ctypes
    class Q(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("tp", "ap", "tc", "ac", "tv", "av", "x")]
    q = Q(); q.n = ctypes.sizeof(q); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q)); return q.ac / 2 ** 30
def pose(yaw, pitch): y, e = math.radians(yaw), math.radians(pitch); f = np.array([math.sin(y) * math.cos(e), math.cos(y) * math.cos(e), math.sin(e)]); q = np.array([math.cos(y), -math.sin(y), 0]); return q, np.cross(q, f), f
F = list(range(a, b + 1)); CAM = {}
if _c.get("path"):
    P = json.load(open(_c["path"], encoding="utf-8")); P = P[_c["shot"]] if isinstance(P, dict) else P; F = [f for f in F if f - a < len(P)]
    for f in F: x, y, z, yaw, pitch, hf = P[f - a][:6]; CAM[f] = (np.array([x, y, z]), *pose(yaw, pitch), hf)
else:
    o0 = s.camera
    for f in F: s.frame_set(f); M = np.array(o0.matrix_world); R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0); cd0 = o0.data; w_ = cd0.sensor_width if cd0.sensor_fit != "VERTICAL" and (cd0.sensor_fit == "HORIZONTAL" or PW >= PH) else (cd0.sensor_height if cd0.sensor_fit == "VERTICAL" else cd0.sensor_width) * PW / PH; CAM[f] = (M[:3, 3], R[:, 0], R[:, 1], -R[:, 2], math.degrees(2 * math.atan(w_ / 2 / cd0.lens)))
if "gpu" in _c and c.device == "GPU":
    p = bpy.context.preferences.addons["cycles"].preferences; L = [d for d in p.devices if d.type == p.compute_device_type]
    for i, d in enumerate(L): d.use = i == int(_c["gpu"])
if _c.get("hide"):
    for o in bpy.data.objects:
        if re.search(_c["hide"], o.name): o.hide_render = True
r.engine = "CYCLES"; c.samples = int(_c.get("spp", 64)); c.use_adaptive_sampling = True; c.adaptive_threshold = float(_c.get("threshold", .02)); c.use_denoising = True; c.use_auto_tile = False; r.use_persistent_data = True; r.use_motion_blur = False; r.film_transparent = False; r.use_compositing = r.use_sequencer = False
W, Hh = PW + 2 * G, PH + 2 * G; cd = bpy.data.cameras.new("Sheet"); cd.clip_start, cd.clip_end = .02, float(_c.get("far", 10000)); co = bpy.data.objects.new("Sheet", cd); s.collection.objects.link(co); cd.type = "CUSTOM"; cd.custom_mode = "INTERNAL"; s.camera = co
im = r.image_settings
if D_: im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; s.view_layers[0].use_pass_position = True; im.color_depth = "32"
else: im.file_format = "OPEN_EXR"; im.color_mode = "RGB"; im.color_depth = "16"
im.exr_codec = "ZIPS"
def stop(kind, text):
    if "ERROR" in kind: print("SHEET camera script failed:", text, flush=True); os._exit(1)
v = lambda u: "vector(%.7f,%.7f,%.7f)" % (u[0], u[1], -u[2])                          # camera space of Cycles = world with z turned round, because the camera object stands at the origin, not rotated
path = lambda f: os.path.join(out, "%s_%04d.exr" % (name, f)); done = skipped = 0; T = []; t00 = time.time()
for iq in range(part, math.ceil(len(F) / (nc * nr)), n_):
    B0 = F[iq * nc * nr:(iq + 1) * nc * nr]; B = [f for f in B0 if not os.path.exists(path(f))]; skipped += len(B0) - len(B)
    if not B: continue
    if free_gb() < float(_c.get("keep_gb", 8)): print("SHEET stop: %.1f GB of memory free, frame %d left for later" % (free_gb(), B[0]), flush=True); os._exit(3)
    n = min(nc, len(B)); m = math.ceil(len(B) / n); r.resolution_x, r.resolution_y, r.resolution_percentage = n * W, m * Hh, 100; c.seed = B[0]
    t = "shader camera(output point position = 0.0, output vector direction = 0.0, output color throughput = 1.0)\n{\n  vector q = camera_shader_raster_position() * vector(%d, %d, 0);\n  int i = min(int(floor(q.x)), %d); int j = min(int(floor(%d - q.y)), %d); int k = j * %d + i;\n  float x = (q.x - i - 0.5) * 2; float y = (0.5 - (%d - q.y - j)) * 2 * %.7f; vector po = 0; vector ri = 0; vector up = 0; vector fw = 0; float tw = 1;\n" % (n, m, n - 1, m, m - 1, n, m, Hh / W)
    for k, f in enumerate(B): l, ri, u, fw, hf = CAM[f]; t += "  %sif (k == %d) { po = %s; ri = %s; up = %s; fw = %s; tw = %.7f; }\n" % ("else " if k else "", k, v(l), v(ri), v(u), v(fw), math.tan(math.radians(hf) / 2) * W / PW)
    t += "  if (k >= %d) throughput = 0;\n  position = po; direction = normalize(fw + (x * ri + y * up) * tw);\n}\n" % len(B); tx = bpy.data.texts.new("sheet%d.osl" % iq); tx.write(t); cd.custom_shader = tx; osl.update_custom_camera_shader(cd, stop); e = os.path.join(out, "_sheet_%s_%d.exr" % (name, B[0])); r.filepath = e; t0 = time.time(); bpy.ops.render.render(write_still=True); t1 = time.time()
    I = [oiio.ImageBuf(e, i, 0) for i in range(oiio.ImageBuf(e).nsubimages)]; ch = [(q, i, k) for q in I for i, k in enumerate(q.spec().channelnames)]; ax = lambda key, A: np.stack([next(q.get_pixels(oiio.FLOAT)[..., i] for q, i, k in ch if key in k and k.split(".")[-1] == x) for x in A], -1); X = ax("Combined" if D_ else "", "RGB"); Z = ax("Position", "XYZ") if D_ else None
    for k, f in enumerate(B):
        sl = np.s_[(k // n) * Hh + G:(k // n) * Hh + G + PH, (k % n) * W + G:(k % n) * W + G + PW]; A = np.minimum(X[sl], 60000)
        if D_: z = Z[sl]; A = np.concatenate([A, np.where(np.abs(z).sum(-1) > 0, np.linalg.norm(z - CAM[f][0], axis=-1), 0).clip(0, 60000)[..., None]], -1)
        q = path(f); tmp = q[:-4] + ".part.exr"; w = oiio.ImageOutput.create(tmp); sp = oiio.ImageSpec(PW, PH, A.shape[-1], oiio.HALF); sp.channelnames = ("R", "G", "B", "D")[:A.shape[-1]]; sp.attribute("compression", "zips"); w.open(tmp, sp); w.write_image(np.ascontiguousarray(A.astype(np.float32))); w.close(); os.replace(tmp, q)
    os.remove(e); done += len(B); T.append((t1 - t0) / len(B)); print("SHEET %s %d-%d (%d)  render %.1f s = %.2f s per frame, with loading and saving %.2f" % (name, B[0], B[-1], len(B), t1 - t0, T[-1], (time.time() - t00) / done), flush=True)
result = {"rendered": done, "already there": skipped, "seconds per frame": round(sorted(T)[len(T) // 2], 2) if T else None, "out": out}
