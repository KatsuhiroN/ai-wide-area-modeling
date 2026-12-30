"""Build modules into work/scene.blend.   blender -b --factory-startup -P blender/build.py -- all | mod1,mod2
Only the named modules are rebuilt when the file exists; every object carries the name of its module (custom property "mod")."""
import sys, os, time, importlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import bpy, numpy as np
t0 = time.time(); a = sys.argv[sys.argv.index("--") + 1:]; import scene
ALL = ["ground", "viaduct", "pierdet", "street", "east", "west", "westst", "bakery", "surround", "north", "northst", "gway", "park", "vehicles", "veg", "garden", "depot", "yard", "shed", "eastst", "westbg","yardw", "junction", "crossst"]; F = os.path.join(scene.HERE, "work", "scene.blend"); mods = ALL if a[0] == "all" else a[0].split(",")
if "veg" in mods and "garden" not in mods: mods = mods + ["garden"]                    # the garden uses the plant library made by veg
if "garden" in mods and "veg" not in mods: GARDEN_ONLY = ("lib_taro", "lib_crop", "lib_crop_big", "lib_myrtle")
else: GARDEN_ONLY = ()
if a[0] != "all" and os.path.exists(F): bpy.ops.wm.open_mainfile(filepath=F)
else: bpy.ops.wm.read_factory_settings(use_empty=True)
import mats, core
for m in mods:
    if m == "mats": continue
    for o in [o for o in bpy.data.objects if o.get("mod") == m]: bpy.data.objects.remove(o)
    if m == "garden":
        for c in [c for c in bpy.data.collections if c.name in GARDEN_ONLY]:
            for o in list(c.objects): bpy.data.objects.remove(o)
            bpy.data.collections.remove(c)
    if m == "veg":
        for c in [c for c in bpy.data.collections if c.name.startswith("lib_") or c.name == "Plant parts"]:
            for o in list(c.objects): bpy.data.objects.remove(o)
            bpy.data.collections.remove(c)
        g = bpy.data.node_groups.get("Scatter"); g and bpy.data.node_groups.remove(g)
bpy.data.orphans_purge(do_recursive=True) if False else None; mats.build_all(); err = 0
import bld; bld.materials()
for m in mods:
    if m == "mats":
        import east, west, surround, vehicles, veg, park; [getattr(x, "materials", lambda: 0)() for x in (surround, veg, park)]; continue
    t = time.time(); old = {o.name for o in bpy.data.objects}; core.RNG = np.random.default_rng(56)
    M = importlib.import_module(m); r = M.build()
    for o in bpy.data.objects:
        if o.name not in old: o["mod"] = m
    print("##", m, "%.1f s" % (time.time() - t), r.count() if hasattr(r, "count") and hasattr(r, "d") else "")
for me in [me for me in bpy.data.meshes if not me.users]: bpy.data.meshes.remove(me)
for m in bpy.data.materials:                                                          # every used material must have been defined by now
    if m.users and m.get("undef"): print("!! material never defined:", m.name)
bad = [o.name for o in bpy.data.objects if o.type == "MESH" and any(s.material is None for s in o.material_slots)]; print("## objects without material", bad)
bpy.ops.wm.save_as_mainfile(filepath=F, compress=False); print("## saved %.1f s, %d objects, %.0f MB" % (time.time() - t0, len(bpy.data.objects), os.path.getsize(F) / 1e6))
