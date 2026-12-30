r"""Run one of this skill's Blender scripts in a BACKGROUND Blender, so that the Blender the user has open is not touched and no MCP time
limit applies. The .blend is opened, never saved (unless the script itself saves).

  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_cmp_render.py CMPCFG "{\"dir\": \"D:/work/compare\", \"spp\": 64}" [out.json]
  blender -b --factory-startup <scene.blend> -P bl_bg.py -- bl_coplanar.py   COPLANAR @cfg.json [out.json]          (@file = config from a file)

Arguments after --: script (path, or a name in this folder), name of its config variable, config as JSON. Prints RESULT <json> and
writes it to out.json when given; exits with code 1 when the script fails (check it: a background Blender otherwise ends with 0).
Cycles uses the GPU of this process only (OPTIX, else CUDA / HIP / ONEAPI / METAL); the user's saved preferences are not changed.
"""
import bpy, sys, os, json, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); A = sys.argv[sys.argv.index("--") + 1:]; script = A[0] if os.path.exists(A[0]) else os.path.join(HERE, A[0])
def gpu():
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try: p.compute_device_type = t
            except TypeError: continue
            p.get_devices(); L = [d for d in p.devices if d.type == t]
            if L:
                for d in p.devices: d.use = d.type == t
                bpy.context.scene.cycles.device = "GPU"; return "%s x%d" % (t, len(L))
    except Exception as e: return "CPU (%s)" % e
    return "CPU"
try:
    cfg = json.loads(open(A[2][1:], encoding="utf-8").read() if A[2].startswith("@") else A[2]) if len(A) > 2 else {}
    g = {"__name__": "__main__", "SH": HERE}; g.update({A[1]: cfg} if len(A) > 1 else {}); print("BG", os.path.basename(script), "device", gpu()); exec(compile(open(script, encoding="utf-8").read(), script, "exec"), g)
    r = json.dumps(g.get("result"), ensure_ascii=False, default=str); print("RESULT", r if len(r) < 6000 else r[:6000] + " ..."); sys.stdout.flush()
    if len(A) > 3: open(A[3], "w", encoding="utf-8").write(r)
except Exception: traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
