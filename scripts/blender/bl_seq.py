r"""Render a shot as a resumable sequence of linear EXR pictures in the background (start it with bl_bg.py), several Blenders sharing the work.

  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_seq.py SEQ @shot.json
SEQ = {"out": dir, "name": "shot01", "frames": [1, 240], "part": "0/2",       part i/n: blocks of 12 frames; never run the same part twice at the same time
       "path": "paths.json", "shot": "shot01",       optional camera path, one line per frame: [x, y, z, yaw, pitch, hfov] (yaw 0 = +y, 90 = +x; degrees);
                                                     "shot": key if the file holds several paths.  Without it the scene's own (animated) camera is used.
       "size": [1920, 1080], "spp": 64, "threshold": 0.03, "gpu": 0,          gpu: number of the GPU this process may use (default: all)
       "hide": "regex", "keep_gb": 8, "png": false}
What it does for you: existing pictures are left out, so a stopped run goes on where it was; every picture is written under a temporary name and
renamed when complete, so a half-written file is never taken for a finished one; it stops (exit code 3) when less than keep_gb of memory is free, so
that other programs do not fail: start it again later.  Colour, glow and grain belong to a later step (the EXR is linear, half float).
Things that move by script: define SEQ_UPDATE(frame_index, seconds) in the same globals before this script runs."""
import bpy, os, json, time, math, re
_c = globals()["SEQ"]; s = bpy.context.scene; out = os.path.abspath(_c["out"]); os.makedirs(out, exist_ok=True); name = _c.get("name", "f"); a, b = _c.get("frames", [s.frame_start, s.frame_end]); part, n = [int(v) for v in str(_c.get("part", "0/1")).split("/")]
P = None
if _c.get("path"):
    P = json.load(open(_c["path"], encoding="utf-8")); P = P[_c["shot"]] if isinstance(P, dict) else P; b = min(b, a + len(P) - 1)
def free_gb():
    """memory that can still be committed (Windows) / is available (Linux)"""
    if os.name == "nt":
        import ctypes
        class Q(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("tp", "ap", "tc", "ac", "tv", "av", "x")]
        q = Q(); q.n = ctypes.sizeof(q); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q)); return q.ac / 2 ** 30
    try: return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 2 ** 20
    except Exception: return 1e9
if "gpu" in _c and s.cycles.device == "GPU":
    p = bpy.context.preferences.addons["cycles"].preferences; L = [d for d in p.devices if d.type == p.compute_device_type]
    for i, d in enumerate(L): d.use = i == int(_c["gpu"])
s.timeline_markers.clear() if P else None                                    # a marker bound to a camera would take the picture from there
s.render.engine = "CYCLES"; s.cycles.samples = int(_c.get("spp", 64)); s.cycles.use_adaptive_sampling = True; s.cycles.adaptive_threshold = float(_c.get("threshold", .03)); s.render.use_persistent_data = True
s.render.resolution_x, s.render.resolution_y = _c.get("size", [1920, 1080]); s.render.resolution_percentage = 100; im = s.render.image_settings; png = bool(_c.get("png"))
if png: im.file_format = "PNG"; im.color_mode = "RGB"; im.color_depth = "8"
else: im.file_format = "OPEN_EXR"; im.color_mode = "RGB"; im.color_depth = "16"; im.exr_codec = "DWAA"
if _c.get("hide"):
    for o in bpy.data.objects:
        if re.search(_c["hide"], o.name): o.hide_render = True
if P: cam = bpy.data.objects.new("SeqCam", bpy.data.cameras.new("SeqCam")); s.collection.objects.link(cam); s.camera = cam; cam.data.sensor_fit = "HORIZONTAL"; cam.data.clip_start, cam.data.clip_end = .02, 10000.0
ext = ".png" if png else ".exr"; done = skipped = 0; T = []
for f in range(a, b + 1):
    if ((f - a) // 12) % n != part: continue
    q = os.path.join(out, "%s_%04d%s" % (name, f, ext))
    if os.path.exists(q) and os.path.getsize(q) > 1000: skipped += 1; continue
    if free_gb() < float(_c.get("keep_gb", 8)): print("SEQ stop: %.1f GB of memory free, frame %d left for later" % (free_gb(), f), flush=True); os._exit(3)
    t0 = time.time(); s.frame_set(f)
    if P: x, y, z, yaw, pitch, hfov = P[f - a][:6]; cam.location = (x, y, z); cam.rotation_euler = (math.radians(90 + pitch), 0, math.radians(-yaw)); cam.data.angle = math.radians(hfov)
    if "SEQ_UPDATE" in globals(): SEQ_UPDATE(f - a, (f - a) / (s.render.fps / s.render.fps_base))
    tmp = q[:-4] + ".part" + ext; s.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, q); done += 1; T.append(time.time() - t0); print("SEQ %s %d  %.1f s" % (name, f, T[-1]), flush=True)
result = {"rendered": done, "already there": skipped, "seconds per frame": round(sorted(T)[len(T) // 2], 2) if T else None, "out": out}
