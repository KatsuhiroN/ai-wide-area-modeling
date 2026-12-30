"""python edit.py still OUT.jpg t [t ...]          contact sheet of film pictures (nearest existing still of every shot is taken when the shot is not rendered yet)
python edit.py film OUT_DIR i n [f0 f1]                   frames of part i of n (of the frames f0..f1-1) -> PNG      python edit.py mux OUT_DIR music.wav out.mp4 [light.mp4]"""
import os, sys, glob, json, re, subprocess, functools, numpy as np, cv2, timeline as TL, foot as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter
cv2.setNumThreads(2); W, H = 1920, 1080; HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WK = os.path.join(HERE, "work"); FR = os.path.join(WK, "frames"); ST = os.path.join(WK, "still"); FT = os.path.join(WK, "st"); CMP = os.path.join(F.R, "cmp", "set1"); OLD = os.path.join(F.D, "model", "cmp", "set1")
E = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))); FN = r"C:\Windows\Fonts"; font = functools.lru_cache(None)(lambda n, s: ImageFont.truetype(os.path.join(FN, n), s)); MIN, GO, SER, SAN = "yumindb.ttf", "YuGothM.ttc", "pala.ttf", "segoeui.ttf"      # Japanese serif / sans, English serif / sans
@functools.lru_cache(None)
def have(key):
    """frame number -> file of a shot (rendered frames, else stills)"""
    d = {int(re.search(r"_(\d+)\.png$", f)[1]): f for f in glob.glob(os.path.join(FR, key, key + "_*.png"))}
    if not d: d = {int(re.search(r"_(\d+)\.jpg$", f)[1]): f for q in (ST, FT) for f in glob.glob(os.path.join(q, key + "_[0-9]*.jpg"))}
    return d
@functools.lru_cache(6)
def load(f): a = cv2.imread(f)[..., ::-1]; a = a if a.shape[:2] == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC); return a.astype(np.float32) / 255
STRICT, LAST = False, {}                                                       # film mode: never fill a gap with a neighbour or a still
def shot(key, i):
    d = have(key)
    if STRICT:
        if not d or not next(iter(d.values())).startswith(FR) or (i not in d and i <= max(d)): raise SystemExit("picture %s %d is missing" % (key, i))
        if i > max(d) and key not in LAST: LAST[key] = i; print("held last picture:", key, max(d), "asked", i, flush=True)
    if not d: return np.full((H, W, 3), .12, np.float32)
    n = min(d, key=lambda k: abs(k - i)); return load(d[n]).copy()
def now(a, k=1.0):
    """today: a little more contrast than the flat footage, cool, less colour"""
    a = np.clip(a * 1.16, 0, 1.2); a = a + .16 * k * (a - .42) * np.clip(1 - np.abs(a - .45) * 1.2, 0, 1); g = a @ np.array([.3, .59, .11], np.float32); a = g[..., None] + (a - g[..., None]) * (1 - .22 * k); return np.clip(a * np.array([.985, 1.0, 1.02], np.float32), 0, 1)
def push(a, z, cx=.5, cy=.5): h, w = a.shape[:2]; m = np.float32([[z, 0, cx * w * (1 - z)], [0, z, cy * h * (1 - z)]]); return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
mix = lambda a, b, k: a if k <= 0 else b if k >= 1 else a * (1 - k) + b * k
@functools.lru_cache(None)
def _x(): return np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1)), np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
def wipe(a, b, k, soft=.16):
    """soft-edged wipe from the left to the right"""
    x, y = _x(); q = np.clip((k * (1 + 2 * soft) - soft - (x + .10 * (y - .5))) / soft + .5, 0, 1); q = (q * q * (3 - 2 * q))[..., None]; return a * (1 - q) + b * q
def text(img, s, xy, size, fn=MIN, col=(255, 255, 255), a=1.0, anchor="mm", sp=0, shadow=.75, lh=1.5):
    if a <= .003: return img
    f = font(fn, size); L = s.split("\n"); M = Image.new("L", (W, H), 0); d = ImageDraw.Draw(M)
    for k, l in enumerate(L):
        y = xy[1] + (k - (len(L) - 1) / 2) * size * lh; w = sum(f.getlength(c) + sp for c in l) - sp if sp else f.getlength(l); x = xy[0] - (w / 2 if anchor[0] == "m" else 0)
        if sp:
            for c in l: d.text((x, y), c, 255, f, anchor="lm"); x += f.getlength(c) + sp
        else: d.text((x, y), l, 255, f, anchor="lm")
    bb = M.getbbox()
    if not bb: return img
    p = 40; x0, y0, x1, y1 = max(bb[0] - p, 0), max(bb[1] - p, 0), min(bb[2] + p, W), min(bb[3] + p, H); m = np.asarray(M.crop((x0, y0, x1, y1)), np.float32) / 255; r = img[y0:y1, x0:x1]
    if shadow: sh = np.clip(cv2.GaussianBlur(m, (0, 0), size * .16) * 1.25, 0, 1) * shadow * a; r = r * (1 - sh[..., None])
    img[y0:y1, x0:x1] = r * (1 - m[..., None] * a) + np.array(col, np.float32) / 255 * m[..., None] * a; return img
fade = lambda t, a, b, i=.6, o=.6: min(E((t - a) / i), E((b - t) / o)) if a <= t <= b else 0.0
# ---- drawn pictures ------------------------------------------------------------------------------------------------------------------------
PS, PU, PV = W / 84.0, 34.0, H * .655                                         # scale (pixels per metre) and place of the plan
@functools.lru_cache(None)
def plan():
    """the measured points from above (yard at the top)"""
    f = os.path.join(WK, "plan.npz")
    if not os.path.exists(f):
        sys.path.insert(0, os.path.join(F.R, "tools")); import olib; X, C = olib.dense((-40, -24, -4, 56, 42, 14), 3); u = ((X[:, 0] + PU) * PS).astype(int); v = (PV - (X[:, 1] - 4) * PS).astype(int); m = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (X[:, 2] < 8); u, v, X, C = u[m], v[m], X[m], C[m]; o = np.argsort(X[:, 2]); a = np.zeros((H * W, 3), np.uint8); a[(v * W + u)[o]] = C[o]; np.savez(f, a=a.reshape(H, W, 3))
    a = np.load(f)["a"]; b = cv2.medianBlur(a, 3); a = np.where(a.sum(2, keepdims=True) > 0, a, b).astype(np.float32) / 255; g = a @ np.array([.3, .59, .11], np.float32); return np.array([.055, .058, .066], np.float32) + .62 * (g[..., None] * .55 + a * .45)
PX = lambda c: ((c[0] + PU) * PS, PV - (c[1] - 4) * PS)
def survey(t):
    a = push(plan(), 1 + .010 * t).copy(); z = 1 + .010 * t; n = len(F.KEY); k = int(n * E((t - .8) / 6.6)); lay = np.zeros((H, W), np.float32); q = lambda c: (int((PX(c)[0] - W / 2) * z + W / 2), int((PX(c)[1] - H / 2) * z + H / 2)); P = [q(c) for c in F.KC[:k]]
    if len(P) > 1: cv2.polylines(lay, [np.array(P, np.int32)], False, .45, 2, cv2.LINE_AA); [cv2.circle(lay, p, 4, 1.0, -1, cv2.LINE_AA) for p in P]
    a = a * (1 - lay[..., None] * .9) + np.array([1.0, .74, .33], np.float32) * lay[..., None] * .9
    if P: g = np.zeros((H, W), np.float32); cv2.circle(g, P[-1], 11, 1.0, -1, cv2.LINE_AA); g = np.clip(g + cv2.GaussianBlur(g, (0, 0), 16) * 2, 0, 1)[..., None]; a = a * (1 - g) + np.array([1, .92, .72], np.float32) * g
    w, h = 620, 310; x, y = 92, 240; i = int(np.clip(k, 1, n)) - 1; e = eq(F.KEY[i // 4 * 4]); al = E((t - .3) / .8); a[y - 3:y + h + 3, x - 3:x + w + 3] = a[y - 3:y + h + 3, x - 3:x + w + 3] * (1 - al) + .85 * al; a[y:y + h, x:x + w] = a[y:y + h, x:x + w] * (1 - al) + now(cv2.resize(e, (w, h), interpolation=cv2.INTER_AREA)) * al
    a = text(a, "360 度カメラの映像", (x, y + h + 34), 26, GO, (225, 225, 225), al, "lm"); a = text(a, "360° camera footage", (x, y + h + 70), 26, SAN, (225, 225, 225), al, "lm"); a = text(a, "撮影位置　%d / 579" % k, (x, y + h + 122), 26, GO, (255, 205, 120), al, "lm"); return text(a, "Camera positions", (x, y + h + 158), 26, SAN, (255, 205, 120), al, "lm")
@functools.lru_cache(4)
def eq(n): return cv2.imread(os.path.join(F.D, "frame", "frames", "output_frame_%05d.jpg" % n), cv2.IMREAD_REDUCED_COLOR_4)[..., ::-1].astype(np.float32) / 255
SETS = ["01_yard_far", "05_hall", "06_corridor", "07_classroom"]
@functools.lru_cache(12)
def sq(f, n=584): a = np.asarray(Image.open(f).convert("RGB").resize((n, n), Image.LANCZOS), np.float32) / 255; return a
def compare(t):
    L = TL.LEN["G3_compare"] / len(SETS); a = np.full((H, W, 3), .055, np.float32); n = 584; g = 34; x0 = (W - 3 * n - 2 * g) // 2; y0 = 172
    for j, s in enumerate(SETS):
        k = E((t - j * L + .35) / .7) if j else 1.0
        if k <= 0 or (t > (j + 1) * L + .6 and j < len(SETS) - 1): continue
        for c, f in enumerate((os.path.join(OLD, s + "_photo.jpg"), os.path.join(OLD, s + "_blender.png"), os.path.join(CMP, s + "_opus56.png"))): x = x0 + c * (n + g); a[y0:y0 + n, x:x + n] = mix(a[y0:y0 + n, x:x + n], sq(f), k)
    for c, (s, e) in enumerate((("現地の写真", "Site photo"), ("前回のモデル", "Previous model"), ("Opus 5.6 のモデル", "Opus 5.6 model"))): q = (255, 205, 120) if c == 2 else (225, 225, 225); x = x0 + c * (n + g) + n / 2; a = text(a, s, (x, y0 - 78), 30, GO, q, E(t / .8), shadow=0); a = text(a, e, (x, y0 - 34), 28, SAN, q, E(t / .8), shadow=0)
    return a
def title(t):
    a = np.zeros((H, W, 3), np.float32) + np.array([.035, .033, .031], np.float32); q = lambda b: fade(t, b, 6.3, 1.2, .9)
    a = text(a, "校舎の朝", (W / 2, H * .355), 104, MIN, (240, 234, 222), fade(t, .5, 6.3, 1.4, .9), sp=26, shadow=0); a = text(a, "Morning in the Schoolhouse", (W / 2, H * .470), 54, SER, (240, 234, 222), fade(t, .8, 6.3, 1.4, .9), sp=2, shadow=0)
    a = text(a, "廃校を測り、建て直し、授業の風景を思い描く", (W / 2, H * .600), 34, MIN, (205, 198, 186), q(1.5), sp=4, shadow=0); a = text(a, "Measuring an abandoned school, rebuilding it, and picturing a lesson there", (W / 2, H * .652), 33, SER, (205, 198, 186), q(1.5), shadow=0)
    a = text(a, "Claude Opus 5.6 によるメイキング", (W / 2, H * .745), 27, GO, (170, 164, 154), q(2.1), shadow=0); return text(a, "The making-of, by Claude Opus 5.6", (W / 2, H * .788), 27, SAN, (170, 164, 154), q(2.1), shadow=0)
def credits(t):
    a = np.zeros((H, W, 3), np.float32) + np.array([.035, .033, .031], np.float32); al = fade(t, .8, 9.4, 1.2, 1.2); c1, c2 = (215, 208, 196), (175, 169, 159)
    a = text(a, "校舎の朝", (W / 2, H * .130), 56, MIN, (240, 234, 222), al, sp=14, shadow=0); a = text(a, "Morning in the Schoolhouse", (W / 2, H * .195), 34, SER, (240, 234, 222), al, sp=1, shadow=0)
    a = text(a, "設立当初の校舎、授業、人物は、いまの建物の寸法と\n当時の学校の一般的な様子をもとに想像した復元です。", (W / 2, H * .325), 32, MIN, c1, al, shadow=0, lh=1.6)
    a = text(a, "The school as founded, the lesson and the people are imagined, from the dimensions\nof the building today and from what schools of the time were generally like.", (W / 2, H * .435), 31, SER, c1, al, shadow=0, lh=1.45)
    for k, (j_, e_) in enumerate((("現在の映像　360 度カメラで撮影した実写", "Present-day footage: filmed with a 360° camera"), ("モデル・復元・映像・音楽　Claude Opus 5.6 と Blender", "Model, restoration, pictures and music: Claude Opus 5.6 and Blender"), ("板書　「小学国語読本」巻一（1933 年）より", "On the blackboard: from the Elementary Japanese Reader, Book 1 (1933)"))):
        y = H * (.590 + .115 * k); a = text(a, j_, (W / 2, y), 27, GO, c2, al, shadow=0); a = text(a, e_, (W / 2, y + 43), 27, SAN, c2, al, shadow=0)
    return a
# ---- the pictures of every segment ---------------------------------------------------------------------------------------------------------
def pic(n, t):
    i = int(round(t * TL.FPS))
    if n in ("A_aerial", "B_front", "C_corridor", "D_staff", "Z_aerial"): return now(shot(n, i))
    if n == "E_class":
        a = now(shot(n, i)); a = push(a, 1 + .004 * max(0, t - 9.5)); f0 = TL.FLASH[0] - TL.T[n]; k = min(E((t - f0) / .7), E((f0 + TL.FLASH[1] - t) / .9))
        if k > 0: b = shot("R8_class", int((t - f0) * TL.FPS)); a = mix(a, np.clip(b * 1.06 + .05, 0, 1), k * .92)
        return a * (1 - E((t - 12.6) / .7))
    if n == "title": return title(t)
    if n == "G1_survey": return survey(t)
    if n == "G_layers":
        a = now(shot(n, i)) if t < 2.6 else None; b = shot(n + "_pts", i) if .9 < t < 6.8 else None; c = shot(n + "_clay", i) if 5.0 < t < 10.4 else None; d = shot("U_layers", i) if t > 8.4 else None
        if t < 2.6: return a if b is None else mix(a, b, E((t - 1.0) / 1.4))
        if t < 6.8: return b if c is None else wipe(b, c, E((t - 5.2) / 1.5))
        return c if d is None else d if c is None else wipe(c, d, E((t - 8.7) / 1.6))
    if n == "G3_compare": return compare(t)
    if n == "H_corridor": a = now(shot(n + "_now", i)) if t < 8.2 else None; b = shot(n, i) if t > 2.6 else None; return a if b is None else b if a is None else wipe(a, b, E((t - 3.0) / 5.0), .22)
    if n == "H_room":
        z = 1 + .0050 * t; S = [shot("H_room_clays0", 0), shot("H_rooms1", 0), shot("H_rooms2", 0), shot("H_rooms3", 0)]; a = wipe(S[0], S[1], E((t - .9) / 1.3)) if t < 2.4 else S[1]; a = mix(a, S[2], E((t - 2.9) / 1.0)); a = mix(a, S[3], E((t - 6.0) / 1.1)); return push(a, z, .5, .55)
    if n == "H_cloth": a = shot("H_cloth", i) if t < 5.8 else None; b = shot("H_clothP", i) if t > 4.74 else None; return a if b is None else b if a is None else mix(a, b, E((t - 4.8) / .9))
    if n == "R8_class":
        a = shot(n, i) if t < 10.6 else None; b = now(push(shot("E_class", 9999), 1.0 + .0024 * t, .5, .5)) if t > 6.0 else None; return a if b is None else b if a is None else mix(a, b, E((t - 6.4) / 3.6))
    if n == "credits": return credits(t)
    return shot(n, i)
@functools.lru_cache(None)
def vig(): x, y = _x(); r = np.sqrt(((x - .5) * 1.05) ** 2 + ((y - .5) * .85) ** 2); return (1 - .30 * np.clip((r - .34) / .42, 0, 1) ** 1.6)[..., None]
@functools.lru_cache(None)
def shade(): x, y = _x(); return (np.clip((y - .70) / .20, 0, 1) ** 1.3 * np.exp(-((x - .5) / .43) ** 4))[..., None]
@functools.lru_cache(None)
def corner(): x, y = _x(); return (np.exp(-(np.maximum(x - .12, 0) / .19) ** 2) * np.exp(-(np.maximum(y - .13, 0) / .095) ** 2))[..., None]
def frame(T):
    N = [n for n, _ in TL.SEG]; k = max(i for i, n in enumerate(N) if TL.T[n] <= T + 1e-6); n = N[k]; t = T - TL.T[n]; a = pic(n, t)
    if k and n not in TL.CUT and t < TL.XF: a = mix(pic(N[k - 1], t + TL.LEN[N[k - 1]]), a, E(t / TL.XF))
    if n == "A_aerial": a = a * E((t - .5) / 2.2)
    if n == "R1_gate": a = mix(np.ones_like(a) * np.array([1, .985, .95], np.float32), a, E((t - .1) / 2.0))
    if n == "H_cloth": a = mix(a, np.ones_like(a) * np.array([1, .985, .95], np.float32), E((t - 7.6) / .73))
    if n == "Z_aerial": a = a * (1 - E((t - 10.6) / 1.0))
    if n in ("title", "credits"): a = a * E((t + .02) / .9)                      # out of the black of the shot before
    if n not in ("title", "credits", "G1_survey", "G3_compare"): a = a * vig()
    r = np.random.default_rng(int(round(T * TL.FPS)) + 5); g = cv2.resize(r.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR); a = a + (g * .0085)[..., None]
    for s, x, y, e in TL.SECTION:
        q = fade(t, .5, 5.2, .8, .8) if s == n else 0
        if q: a = a * (1 - q * .72 * corner()); a = text(a, x, (96, 112), 54, MIN, (255, 236, 200), q, "lm"); a[78:206, 170:172] = a[78:206, 170:172] * (1 - q * .8) + q * .8 * .92; a = text(a, y, (196, 112), 54, MIN, (255, 255, 255), q, "lm", sp=6); a = text(a, e, (198, 180), 38, SER, (255, 255, 255), q, "lm", sp=1)
    dark = max([fade(t, x, y, .9, .9) for s, x, y, c, e in TL.CAP if s == n] + [0]) if n not in ("title", "credits", "G3_compare", "G1_survey") else 0
    if dark: a = a * (1 - dark * .62 * shade())
    for s, x, y, c, e in TL.CAP:
        q = fade(t, x, y) if s == n else 0
        if q: v = H - 140 if n != "G3_compare" else H - 184; a = text(a, c, (W / 2, v), 46, MIN, (255, 253, 248), q, sp=3); a = text(a, e, (W / 2, v + 62), 39, SER, (255, 253, 248), q, sp=.5)
    if n in ("R8_class",) and False: pass
    return np.clip(a, 0, 1)
if __name__ == "__main__":
    if sys.argv[1] == "still":
        n = 5; A = []
        for x in sys.argv[3:]: v = (TL.T[x.split("+")[0]] + float(x.split("+")[1])) if "+" in x else float(x); a = cv2.resize(frame(v), (768, 432), interpolation=cv2.INTER_AREA); a = np.ascontiguousarray(np.clip(a * 255, 0, 255).astype(np.uint8)); cv2.putText(a, "%d:%04.1f" % (v // 60, v % 60), (8, 22), 0, .55, (255, 230, 90), 1, cv2.LINE_AA); A.append(a)
        A += [np.zeros_like(A[0])] * (-len(A) % n); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(A[i:i + n]) for i in range(0, len(A), n)])[..., ::-1], [1, 90])
    elif sys.argv[1] == "one": cv2.imwrite(sys.argv[2], (frame(float(sys.argv[3])) * 255).round().astype(np.uint8)[..., ::-1], [1, 95])
    elif sys.argv[1] == "film":
        o, i, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); os.makedirs(o, exist_ok=True); N = int(round(TL.TOTAL * TL.FPS)); STRICT = True; R = [int(v) for v in sys.argv[5:7]] or [0, N]; B = [k for k in range(*R) if (k - R[0]) * n // (R[1] - R[0]) == i]
        for k in B:
            f = os.path.join(o, "%05d.png" % k)
            if not os.path.exists(f): cv2.imwrite(f, (frame(k / TL.FPS) * 255 + .5).astype(np.uint8)[..., ::-1], [16, 1])
    elif sys.argv[1] == "mux":
        X = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "256k", "-shortest"]; I = [F.FF, "-v", "error", "-y", "-framerate", str(TL.FPS), "-i", os.path.join(sys.argv[2], "%05d.png"), "-i", sys.argv[3]]
        subprocess.check_call(I + X + ["-preset", "slow", "-crf", "20", sys.argv[4]]); len(sys.argv) > 5 and subprocess.check_call(I + ["-vf", "scale=1280:720:flags=lanczos"] + X + ["-preset", "slow", "-crf", "25", sys.argv[5]])
