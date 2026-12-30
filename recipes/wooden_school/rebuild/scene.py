"""Bags -> Blender objects (the part of the case's scene.py that the other files here need: plants.tree, plants.scatter, demo files)"""
import bpy, math, numpy as np
def coll(name):
    c = bpy.data.collections.get(name)
    if not c: c = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c)
    return c
def make_mesh(name, V, L, T, UV, R=None, S=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(T)); st = np.r_[0, np.cumsum(T)[:-1]]; me.polygons.foreach_set("loop_start", st.astype(np.int32))
    try: me.polygons.foreach_set("loop_total", T.astype(np.int32))
    except Exception: pass
    uv = me.uv_layers.new(name="uv"); uv.data.foreach_set("uv", UV.astype(np.float32).ravel())
    for nm, A in (("rnd", R), ("sp", S)):
        if A is not None: a = me.attributes.new(nm, "FLOAT_VECTOR", "FACE"); a.data.foreach_set("vector", np.ascontiguousarray(A, np.float32).ravel())
    me.update(calc_edges=True); me.validate(clean_customdata=False); me.set_sharp_from_angle(angle=math.radians(43)); return me
SMOOTH = ("tube",)
def emit(bag, colname, smooth=()):
    c = coll(colname); out = []
    for mat in bag.d:
        V, L, T, UV, R, S = bag.arrays(mat); me = make_mesh("%s_%s" % (bag.name, mat), V, L, T, UV, R, S); m = bpy.data.materials.get(mat)
        if m is None: print("!! material missing", mat)
        me.materials.append(m); o = bpy.data.objects.new(me.name, me); c.objects.link(o); out.append(o)
        if mat in smooth: me.polygons.foreach_set("use_smooth", np.ones(len(T), bool))
    return out
