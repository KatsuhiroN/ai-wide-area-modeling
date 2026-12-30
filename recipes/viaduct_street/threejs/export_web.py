r"""Export the viaduct scene for the Three.js viewer (web\public). Background Blender, the .blend is not saved:
    "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b scene.blend -P web\export_web.py
Out (web\public), all in MODEL axes (Z up, metres; the viewer puts them under a group rotated -90 deg about X):
    static.glb   every static mesh merged into one object, one primitive per material (names kept, UVs kept: the shaders use them)
                 Grass_tufts is thinned to 1/5; the backdrop (far ground, hills, city) is a second object so that its huge bbox
                 does not coarsen the Draco quantisation of the near meshes.
    veg.glb      tree / shrub prototypes with the leaf cards thinned (and enlarged to keep the cover)
    veg.json     instance matrices per prototype (model axes, column-major 4x4)
    veh.glb      vehicle bodies Veh_<kind> and wheels Veh_wheel_car / Veh_wheel_truck (local axes: +X forward, +Z up)
    mats.json    per material: first colour ramp (linear RGB), base colour, roughness, metallic (read from the node trees)
Materials are NOT baked: the viewer draws them with formulas (proc.js)."""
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

STATIC = ["Viaduct_Deck", "Viaduct_Girders", "Viaduct_Piers", "Ground", "Buildings", "Street", "Signs", "FX", "Vegetation"]
BACK = ["Backdrop"]
THIN = {"Grass_tufts": 5}

def mesh_of(o, dg):
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.transform(o.matrix_world); return me

def gather(name, colls, skip_prefix=("Veg_",)):
    dg = bpy.context.evaluated_depsgraph_get(); bm = bmesh.new(); mats = []; nobj = 0
    for cn in colls:
        c = bpy.data.collections.get(cn)
        if c is None: continue
        for o in c.objects:
            if o.type != "MESH" or o.name.startswith(skip_prefix): continue
            me = mesh_of(o, dg)
            if len(me.polygons) == 0: bpy.data.meshes.remove(me); continue
            names = [m.name if m else "none" for m in me.materials] or ["none"]
            for n_ in names:
                if n_ not in mats: mats.append(n_)
            mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi)
            lut = np.array([mats.index(n_) for n_ in names], np.int32); me.polygons.foreach_set("material_index", lut[np.clip(mi, 0, len(names) - 1)])
            if not me.uv_layers: me.uv_layers.new(name="UVMap")
            for uv in list(me.uv_layers)[1:]: me.uv_layers.remove(uv)
            me.uv_layers[0].name = "UVMap"
            for ca in list(me.color_attributes): me.color_attributes.remove(ca)
            if o.name in THIN:
                k = THIN[o.name]; tb = bmesh.new(); tb.from_mesh(me)
                dead = [f for i, f in enumerate(tb.faces) if i % k]
                bmesh.ops.delete(tb, geom=dead, context="FACES"); tb.to_mesh(me); tb.free()
            bm.from_mesh(me); bpy.data.meshes.remove(me); nobj += 1
    out = bpy.data.meshes.new(name); bm.to_mesh(out); bm.free()
    for n_ in mats: out.materials.append(bpy.data.materials.get(n_) or bpy.data.materials.new(n_))
    ob = bpy.data.objects.new(name, out); OUT_S.objects.link(ob)
    cnt = {}; mi = np.empty(len(out.polygons), np.int32); out.polygons.foreach_get("material_index", mi)
    for k, n_ in enumerate(mats):
        c = int((mi == k).sum())
        if c: cnt[n_] = c
    log(name, nobj, "objects", len(out.polygons), "faces", len(cnt), "materials"); return ob, cnt

near, cnt_near = gather("S_near", STATIC)
back, cnt_back = gather("S_back", BACK)

# ---------- vegetation prototypes: thin the leaf cards, enlarge the kept ones
KEEP = {"Tree": 8, "Shrub": 6}
protos = {}
for o in bpy.data.collections["_Templates"].objects:
    me = o.data; k = KEEP["Tree" if o.name.startswith("Tree") else "Shrub"]
    bm = bmesh.new(); bm.from_mesh(me); uvl = bm.loops.layers.uv.active
    leaf_idx = [i for i, m in enumerate(me.materials) if m and m.name == "leaf"]
    dead = []; n_leaf = 0; sfac = math.sqrt(k) * 0.78
    for i, f in enumerate(bm.faces):
        if f.material_index in leaf_idx:
            n_leaf += 1
            if n_leaf % k: dead.append(f); continue
            c = f.calc_center_median()
            for v in f.verts: v.co = c + (v.co - c) * sfac
    # faces share no verts between leaves (every card has its own 4 vertices), so scaling vertices per face is safe
    bmesh.ops.delete(bm, geom=dead, context="FACES")
    nm = bpy.data.meshes.new("P_" + o.name); bm.to_mesh(nm); bm.free()
    for m in me.materials: nm.materials.append(m)
    for ca in list(nm.color_attributes): nm.color_attributes.remove(ca)
    p = bpy.data.objects.new("P_" + o.name, nm); OUT_V.objects.link(p)
    protos[me.name] = dict(name="P_" + o.name, faces=len(nm.polygons), leaves_kept=n_leaf // k)
    log("proto", o.name, protos[me.name])

inst = {}
for o in bpy.data.collections["Vegetation"].objects:
    if not o.name.startswith("Veg_") or o.data is None or o.data.name not in protos: continue
    M = o.matrix_basis
    inst.setdefault(protos[o.data.name]["name"], []).append([round(M[i][j], 4) for j in range(4) for i in range(4)])
xy = np.array([[m[12], m[13], m[14]] for v in inst.values() for m in v])
log("instances", {k: len(v) for k, v in inst.items()}, "x %.0f..%.0f y %.0f..%.0f" % (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()))
assert np.ptp(xy[:, :2], axis=0).max() > 20, "all instances at one place - stale matrices?"
json.dump(dict(protos=protos, inst=inst), open(os.path.join(WEB, "veg.json"), "w"), separators=(",", ":"))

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
json.dump(dict(near=cnt_near, back=cnt_back), open(os.path.join(ROOT, "web", "logs", "faces.json"), "w"), indent=0)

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
export(OUT_S, os.path.join(WEB, "static.glb"))
export(OUT_V, os.path.join(WEB, "veg.glb"))
export(OUT_H, os.path.join(WEB, "veh.glb"))
log("WEB_EXPORT_DONE")
