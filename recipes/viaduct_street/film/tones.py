"""linear pictures of cyc.py -> anim/col_new/%04d.jpg in the tone of the splats (blender/tone.py).  Contrast: one setting per shot (median of the fits at one frame per second); exposure: follows the splats slowly (smoothed over 1.3 s), like the camera's automatic exposure in the photos.
 1) python tones.py                                                     splat pictures -> tones_target.json
 2) blender -b --factory-startup -P anim/tones.py -- set <exr dir> [shot]       -> tones_set[_shot].json (one process per shot is quick)          3) ... -- run k/n [exr dir] [out dir]"""
import sys, os, glob, json, time; H = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(H); BL = "--" in sys.argv; sys.path[:0] = [H, M + "/tools", M + "/blender"]; os.chdir(M); import numpy as np, tone; C = json.load(open(H + "/cams.json")); SH = np.array(C["shot"]); W, HH = C["w"], C["h"]
if not BL:
    import cv2; T = {}
    for n in range(SH.max() + 1):
        F = np.nonzero(SH == n)[0] + 1; I = [cv2.imread(H + "/col_photo/%04d.jpg" % f)[:, :, ::-1] / 255. for f in F[6::12]]; sk = [q for q in (tone.skycolour(a) for a in I) if q]; T[n] = dict(sky=np.median(sk, 0).tolist() if len(sk) > 2 else [.258, .539, .783], st={int(f): tone.stats(cv2.resize(cv2.imread(H + "/col_photo/%04d.jpg" % f)[:, :, ::-1] / 255., (95, 130), interpolation=cv2.INTER_AREA)) for f in F})
    json.dump(T, open(H + "/tones_target.json", "w")); print({n: np.round(t["sky"], 2).tolist() for n, t in T.items()}); sys.exit()
import OpenImageIO as oi; A = sys.argv[sys.argv.index("--") + 1:]
def load(d, f): a = oi.ImageBuf("%s/%04d.exr" % (d, f)).get_pixels(oi.FLOAT).astype(np.float64); return a[..., :3], a[..., 3]
sky = lambda f, c: tone.skypic(W, HH, C["hd"][f - 1], C["pt"][f - 1], C["fov"], c, M + "/data/clouds.exr")
if A[0] == "set":
    d = A[1] if len(A) > 1 else H + "/cyc"; T = json.load(open(H + "/tones_target.json")); S = {}
    for n in ([int(A[2])] if len(A) > 2 else range(SH.max() + 1)):
        I = np.nonzero(SH == n)[0] + 1; F = [int(f) for f in I if os.path.exists("%s/%04d.exr" % (d, f))]; q = []; [q.append(f) for f in F if not q or f - q[-1] >= 24]; R = []
        if not q: continue
        for f in q: x, a = load(d, f); st = np.median([T[str(n)]["st"][str(g)] for g in range(max(I[0], f - 6), min(I[-1], f + 6) + 1)], 0); m = tone.match(x, st, a, sky(f, T[str(n)]["sky"])); R.append([np.log2(m["key"]), m["comp"], m["hi_"]])
        R = np.array(R); k0, c, h = np.median(R, 0); y = np.clip(R[:, 0], k0 - 1.6, k0 + 1.6); w = np.exp(-((I[:, None] - np.array(q)) / 30.) ** 2 / 2); ev = (w @ y) / w.sum(1) - k0
        S[n] = dict(key=float(2 ** k0), comp=float(c), hi_=float(h), sky=T[str(n)]["sky"], f0=int(I[0]), ev=np.round(ev, 4).tolist()); print("R6 shot %d key %.3f comp %.2f hi %.2f   ev %.2f .. %.2f, steepest %.3f per frame   fits %s" % (n, 2 ** k0, c, h, ev.min(), ev.max(), np.abs(np.diff(ev)).max(), (R[:, 0] - k0).round(1).tolist()), flush=True)
    json.dump(S, open(H + "/tones_set%s.json" % ("_" + A[2] if len(A) > 2 else ""), "w"))
else:
    k, n = map(int, A[1].split("/")); d = A[2] if len(A) > 2 else H + "/cyc"; o = A[3] if len(A) > 3 else H + "/col_new"; os.makedirs(o, exist_ok=True); S = {k_: v for q in [H + "/tones_set.json"] + sorted(glob.glob(H + "/tones_set_*.json")) if os.path.exists(q) for k_, v in json.load(open(q)).items()}; t0 = time.time(); c = 0
    for p in sorted(glob.glob(d + "/[0-9]*.exr"))[k::n]:
        f = int(os.path.basename(p)[:4]); q = "%s/%04d.jpg" % (o, f); s = S.get(str(SH[f - 1]))
        if os.path.exists(q) or not s: continue
        x, a = load(d, f); r = tone.tone(x, alpha=a, sky=sky(f, s["sky"]), key=s["key"], comp=s["comp"], hi_=s["hi_"], ev=s["ev"][f - s["f0"]] if "ev" in s else 0.0); b = oi.ImageBuf(oi.ImageSpec(W, HH, 3, oi.UINT8)); b.set_pixels(oi.ROI(), np.clip(r, 0, 1).astype(np.float32)); b.specmod().attribute("CompressionQuality", 97); t = q[:-4] + "_part.jpg"; b.write(t); os.replace(t, q); c += 1
    print("R6 toned %d in %.0f s" % (c, time.time() - t0))
