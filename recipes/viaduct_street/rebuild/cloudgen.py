"""Fair-weather cumulus as real volumes (VDB grids grown from puffs), rendered once to an equirectangular RGBA picture of the sky: data/clouds.exr
blender -b --factory-startup -P blender/cloudgen.py -- W spp [seed]          (upper half only; the camera is at the origin, heading 0 = +y in the middle)"""
import bpy, sys, os, math, time, numpy as np
import openvdb as vdb
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(H, "work", "clouds"); a = sys.argv[sys.argv.index("--") + 1:]; W, SPP, SEED = int(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 5; RN = np.random.default_rng(SEED); t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; VX = 9.0; N = (200, 170, 92)
def fbm(shape, lo, beta, rn):
    """filtered noise: amplitude ~ f^-beta above the wave length lo (voxels)"""
    f = np.fft.rfftn(rn.standard_normal(shape).astype(np.float32), axes=(0, 1, 2)); k = np.sqrt(sum(np.square(q) for q in np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), np.fft.rfftfreq(shape[2]), indexing="ij"))); f *= np.where(k > 0, np.maximum(k, 1.0 / lo) ** -beta, 0) * (k > .6 / lo); r = np.fft.irfftn(f, shape, axes=(0, 1, 2)); return (r / r.std()).astype(np.float32)
def cloud(v):
    rn = np.random.default_rng(100 * SEED + v); ax = [(np.arange(n) + .5) * VX - n * VX / 2 for n in N[:2]] + [(np.arange(N[2]) + .5) * VX - 40]; X, Y, Z = np.meshgrid(*ax, indexing="ij"); X, Y, Z = (q.astype(np.float32) for q in (X, Y, Z))
    A, B = rn.uniform(260, 600), rn.uniform(190, 460); P = []; n = int(rn.integers(6, 16))
    for i in range(n):
        r = rn.uniform(70, 150); th = rn.uniform(0, 6.3); q = math.sqrt(rn.random()) * .8; c = np.array([A * q * math.cos(th), B * q * math.sin(th), r * rn.uniform(.25, .9) + (1 - q) * rn.uniform(0, 170)]); P.append((*c, r))
        for j in range(int(rn.integers(4, 9))):
            d = rn.normal(size=3); d[2] = abs(d[2]) * .9; d /= np.linalg.norm(d); r2 = r * rn.uniform(.32, .62); c2 = c + d * r * rn.uniform(.75, 1.0); P.append((*c2, r2))
            for k in range(int(rn.integers(2, 5))): d = rn.normal(size=3); d[2] = abs(d[2]) * .6; d /= np.linalg.norm(d); r3 = r2 * rn.uniform(.3, .55); P.append((*(c2 + d * r2 * .95), r3))
    S = np.full(N, 1e3, np.float32)
    for x, y, z, r in P:
        i = [slice(max(0, int((q - r - 60 - o[0]) / VX)), max(0, int((q + r + 60 - o[0]) / VX) + 1)) for q, o in zip((x, y, z), ax)]; S[tuple(i)] = np.minimum(S[tuple(i)], np.sqrt((X[tuple(i)] - x) ** 2 + (Y[tuple(i)] - y) ** 2 + ((Z[tuple(i)] - z) * 1.12) ** 2) - r)
    rag = rn.uniform(.8, 1.7); n1 = fbm(N, 14, 1.55, rn); n2 = fbm(N, 46, 2.1, rn); S = S + 19 * rag * n1 + 40 * rag * n2; S = np.maximum(S, -(Z - 8 - 16 * n2)); d = np.clip(-S / (34.0 + 26 * rag), 0, 1); d = d * d * (3 - 2 * d); d *= np.clip(.55 + Z / 260, .55, 1.0); d[d < .02] = 0
    m = 2; d[:m] = 0; d[-m:] = 0; d[:, :m] = 0; d[:, -m:] = 0; d[:, :, -m:] = 0; g = vdb.FloatGrid(); g.copyFromArray(d); g.name = "density"; g.transform = vdb.createLinearTransform(VX); f = os.path.join(D, "c%d_%d.vdb" % (SEED, v)); vdb.write(f, [g]); return f
V = []
for v in range(12):
    f = cloud(v); q = bpy.data.volumes.new("c%d" % v); q.filepath = f; V.append(q)
print("## grids %.0f s" % (time.time() - t0))
m = bpy.data.materials.new("cloud"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial"); p = nt.nodes.new("ShaderNodeVolumePrincipled"); p.inputs["Color"].default_value = (1, 1, 1, 1); p.inputs["Density"].default_value = .036; p.inputs["Anisotropy"].default_value = .55; nt.links.new(p.outputs[0], o.inputs["Volume"])
for q in V: q.materials.append(m)
# field: jittered cells, clustered; base 1000 m, fewer overhead than towards the west and north-west
pts = []; R_ = 15000; step = 1150
for gx in np.arange(-R_, R_, step):
    for gy in np.arange(-R_, R_, step):
        x, y = gx + RN.uniform(-.5, .5) * step, gy + RN.uniform(-.5, .5) * step; r = math.hypot(x, y)
        if r > R_: continue
        cl = .5 + .35 * math.sin(x / 2900 + 1.3) * math.cos(y / 2300 + .4) + .28 * math.sin((x + y) / 5200 + 2.0) - .16 * x / max(r, 1); pr = np.clip(cl, .05, .95) * (.92 if r > 1500 else .42)
        su = np.array([math.sin(math.radians(20)), math.cos(math.radians(20))]) * 1300 / math.tan(math.radians(67))
        if RN.random() < pr and math.hypot(x - su[0], y - su[1]) > 900: pts.append((x, y, 1000 + RN.uniform(-40, 40), RN.uniform(.30, 1.0) ** 1.1 * (1.55 if r > 3000 else 1.0)))
for i, (x, y, z, k) in enumerate(pts): ob = bpy.data.objects.new("cl%d" % i, V[int(RN.integers(len(V)))]); s.collection.objects.link(ob); ob.rotation_euler = (0, 0, RN.uniform(0, 6.3)); ob.scale = (k, k, k * RN.uniform(.75, 1.1)); a_ = ob.rotation_euler[2]; hx, hy = N[0] * VX / 2 * k, N[1] * VX / 2 * k; ob.location = (x - hx * math.cos(a_) + hy * math.sin(a_), y - hx * math.sin(a_) - hy * math.cos(a_), z)
print("## clouds", len(pts))
w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.42, .66, 1.0, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .62
e, y = math.radians(67), math.radians(20); from mathutils import Vector
so = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")); s.collection.objects.link(so); so.data.energy = 5.2; so.data.color = (1, .985, .95); so.data.angle = .02; so.rotation_mode = "QUATERNION"; so.rotation_quaternion = Vector((math.sin(y) * math.cos(e), math.cos(y) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y")
gp = bpy.data.meshes.new("g"); gp.from_pydata([(-4e4, -4e4, -5), (4e4, -4e4, -5), (4e4, 4e4, -5), (-4e4, 4e4, -5)], [], [(0, 1, 2, 3)]); gm = bpy.data.materials.new("g"); gm.use_nodes = True; gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.16, .17, .15, 1); gp.materials.append(gm); go = bpy.data.objects.new("g", gp); s.collection.objects.link(go); go.visible_camera = False
cd = bpy.data.cameras.new("c"); cd.type = "PANO"; cd.panorama_type = "EQUIRECTANGULAR"; cd.clip_end = 1e5; c = bpy.data.objects.new("c", cd); s.collection.objects.link(c); s.camera = c; c.rotation_euler = (math.pi / 2, 0, 0)
s.render.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]; k = s.cycles; k.device = "GPU"; k.samples = SPP; k.use_denoising = True; k.denoiser = "OPENIMAGEDENOISE"; k.max_bounces = 26; k.volume_bounces = 24; k.transparent_max_bounces = 64; k.use_adaptive_sampling = True; k.adaptive_threshold = .02; k.sample_clamp_indirect = 0
try: k.denoising_use_gpu = True
except Exception: pass
r = s.render; r.resolution_x, r.resolution_y, r.resolution_percentage = W, W // 2, 100; r.use_border = True; r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = 0, 1, .5, 1; r.film_transparent = True; im = r.image_settings; im.file_format = "OPEN_EXR"; im.color_mode = "RGBA"; im.color_depth = "16"; s.view_settings.view_transform = "Standard"; r.filepath = os.path.join(H, "work", "clouds", "clouds_%d_%d.exr" % (SEED, W)); bpy.ops.render.render(write_still=True); print("## done %.0f s" % (time.time() - t0))
