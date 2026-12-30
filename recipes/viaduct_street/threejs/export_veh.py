r"""Export only the vehicles (veh.glb) and the material table (mats.json) for the Three.js viewer; the rest as export_web.py.
    blender -b scene.blend -P web\export_veh.py"""

import bpy, bmesh, json, os, sys, math, time, numpy as np
from mathutils import Matrix, Vector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WEB = os.path.join(ROOT, "web", "public"); os.makedirs(WEB, exist_ok=True)
T0 = time.time()
def log(*a): print("[web %5.0fs]" % (time.time() - T0), *a, flush=True)
sc = bpy.context.scene; vl = bpy.context.view_layer; sc.frame_set(1)
for lc in vl.layer_collection.children:
    if lc.name in ("_Templates", "_Vehicles"): lc.exclude = False
vl.update()

def coll(name):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in sc.collection.children: sc.collection.children.link(c)
    return c
OUT_S = coll("WEB_STATIC"); OUT_V = coll("WEB_VEG"); OUT_H = coll("WEB_VEH")

# ---------- vehicles (local axes)
for o in bpy.data.collections["_Vehicles"].objects:
    if o.type != "MESH": continue
    nm = o.data.copy(); nm.name = o.name
    for ca in list(nm.color_attributes): nm.color_attributes.remove(ca)
    v = bpy.data.objects.new(o.name, nm); OUT_H.objects.link(v)

# ---------- material table (for the shaders' default colours)
def lin(c): return [round(float(x), 4) for x in c[:3]]
mt = {}
for m in bpy.data.materials:
    if not m.users or not m.use_nodes: continue
    nt = m.node_tree; ramps = [n for n in nt.nodes if n.type == "VALTORGB"]; bs = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]; d = {}
    if ramps:
        e = ramps[0].color_ramp.elements; d["ramp"] = [lin(e[0].color), lin(e[-1].color)]
    if bs:
        p = bs[0]; bc = p.inputs["Base Color"]
        if not bc.is_linked: d["base"] = lin(bc.default_value)
        if not p.inputs["Roughness"].is_linked: d["rough"] = round(p.inputs["Roughness"].default_value, 3)
        d["metal"] = round(p.inputs["Metallic"].default_value, 3)
    mt[m.name] = d
json.dump(mt, open(os.path.join(WEB, "mats.json"), "w"), indent=0)

# ---------- glTF
def export(collection, path, uv=True):
    bpy.ops.object.select_all(action="DESELECT")
    for o in collection.objects: o.hide_set(False); o.select_set(True)
    vl.objects.active = collection.objects[0]
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=False,
              export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
              export_draco_position_quantization=16, export_draco_normal_quantization=10, export_draco_texcoord_quantization=16,
              export_draco_color_quantization=8, export_normals=True, export_texcoords=uv, export_materials="EXPORT", export_image_format="NONE",
              export_vertex_color="NONE", export_cameras=False, export_lights=False, export_animations=False, export_extras=False, export_skins=False, export_morph=False)
    miss = [k for k in kw if k not in props]; kw = {k: v for k, v in kw.items() if k in props}
    bpy.ops.export_scene.gltf(**kw); log("exported", os.path.basename(path), round(os.path.getsize(path) / 1e6, 2), "MB; unknown exporter args:", miss)
export(OUT_H, os.path.join(WEB, "veh.glb"))
log("WEB_VEH_DONE")
