r"""Background Blender: rebuild the vehicle materials (bl_mats4.py) and bodies (bl_build_veh.py from mesh_out/VehCage_*, VehDet_*, Veh_wheel_*)
in the open file and save it. Run gen_vehicles.py first.
    blender -b scene.blend -P web\bl_rebuild_veh.py
The animated copies (scene_traffic.blend, scene_chase.blend) keep their own vehicle meshes until bl_anim.py is run on a fresh copy."""
import bpy, os
M_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(M_, "bl_mats.py"), encoding="utf-8").read(); head = src[:src.index("def asphalt(")]     # helper class G, srgb()
exec(compile(head, "bl_mats_head", "exec"), globals())
for f in ("bl_mats4.py", "bl_build_veh.py"):
    p = os.path.join(M_, f); exec(compile(open(p, encoding="utf-8").read(), p, "exec"), globals())
print("VEH_REBUILT", result)
bpy.ops.wm.save_mainfile()
