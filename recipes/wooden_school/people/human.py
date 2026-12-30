"""Bodies from the MakeHuman base mesh and its morph targets (data of the installed MPFB add-on, CC0): numpy only, metres, z up, facing -y.
shape(...) -> all 19158 vertices (body, eyes, teeth, garment helpers); Rig = joints, collapsed skin weights, forward kinematics."""
import os, gzip, json, pickle, glob, numpy as np
def _data():
    """data folder of the MPFB add-on: PEOPLE_MPFB, else the newest one found below the Blender folder of this user"""
    p = os.environ.get("PEOPLE_MPFB"); r = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~/.config"), "Blender Foundation" if os.name == "nt" else "", "Blender" if os.name == "nt" else "blender")
    L = [p] if p else sorted(q for k in ("*/scripts/addons/mpfb/data", "*/extensions/*/mpfb/data") for q in glob.glob(os.path.join(r, k)))
    if not L: raise SystemExit("MPFB add-on not found: install it, or set PEOPLE_MPFB to its data folder")
    return L[-1]
D = _data(); HERE = os.path.abspath(os.environ.get("PEOPLE_DIR", "people_work")); CACHE = os.path.join(HERE, "work", "human.pkl")          # everything computed goes to PEOPLE_DIR/work
def _load():
    if os.path.exists(CACHE): return pickle.load(open(CACHE, "rb"))
    V, VT, F, FT, G = [], [], [], [], []; g = ""
    for l in open(os.path.join(D, "3dobjs", "base.obj")):
        p = l.split()
        if not p: continue
        if p[0] == "v": V.append([float(q) for q in p[1:4]])
        elif p[0] == "vt": VT.append([float(q) for q in p[1:3]])
        elif p[0] == "g": g = p[1]
        elif p[0] == "f": a = [q.split("/") for q in p[1:]]; F.append([int(q[0]) - 1 for q in a]); FT.append([int(q[1]) - 1 for q in a]); G.append(g)
    T = {}
    for f in glob.glob(os.path.join(D, "targets", "**", "*.target.gz"), recursive=True):
        n = os.path.relpath(f, os.path.join(D, "targets")).replace("\\", "/")[:-10]
        if any(q in n for q in ("genital", "breast/", "african", "caucasian", "buttocks", "asym")): continue
        a = [l.split() for l in gzip.open(f, "rt") if l.strip() and not l.startswith("#")]; T[n] = (np.array([int(q[0]) for q in a], np.int32), np.array([[float(x) for x in q[1:4]] for q in a], np.float32))
    M = json.load(open(os.path.join(D, "mesh_metadata", "basemesh_vertex_groups.json"))); B = json.load(open(os.path.join(D, "rigs", "standard", "rig.default.json"))); B = B.get("bones", B); W = json.load(open(os.path.join(D, "rigs", "standard", "weights.default.json")))["weights"]
    r = dict(V=np.array(V), VT=np.array(VT), F=F, FT=FT, G=G, T=T, M={k: np.concatenate([np.arange(a, b + 1) for a, b in v]) for k, v in M.items()}, B=B, W=W); os.makedirs(os.path.dirname(CACHE), exist_ok=True); pickle.dump(r, open(CACHE, "wb")); return r
H = _load(); NV = len(H["V"]); GRP = H["M"]
def lerp_parts(name, v):
    A = dict(age=[(0, "baby"), (.1875, "child"), (.5, "young"), (1, "old")], muscle=[(0, "minmuscle"), (.5, "averagemuscle"), (1, "maxmuscle")], weight=[(0, "minweight"), (.5, "averageweight"), (1, "maxweight")])[name]
    for (a, n), (b, m) in zip(A[:-1], A[1:]):
        if a <= v <= b: t = (v - a) / (b - a); return [(n, 1 - t), (m, t)]
def shape(sex="male", age=.17, muscle=.45, weight=.45, height=.5, prop=.6, mods=None, tall=None):
    V = H["V"].copy(); T = H["T"]
    def add(n, w):
        if abs(w) < 1e-4: return
        if n not in T: return
        i, d = T[n]
        if len(i): V[i] += d * w
    for a, wa in lerp_parts("age", age):
        add("macrodetails/asian-%s-%s" % (sex, a), wa)
        for m, wm in lerp_parts("muscle", muscle):
            for w, ww in lerp_parts("weight", weight):
                k = wa * wm * ww; b = "%s-%s-%s-%s" % (sex, a, m, w); add("macrodetails/universal-" + b, k)
                if height != .5: add("macrodetails/height/%s-%s" % (b, "maxheight" if height > .5 else "minheight"), k * abs(height - .5) * 2)
                if prop != .5: add("macrodetails/proportions/%s-%s" % (b, "idealproportions" if prop > .5 else "uncommonproportions"), k * abs(prop - .5) * 2)
    for n, w in (mods or {}).items():
        if n.startswith("*"): [add(n[1:].replace("#", s), w) for s in ("l", "r")]
        elif "@" in n: [add(n.replace("@", s), w) for s in ("left", "right")]
        else: add(n, w)
    P = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1) * .1; z0 = P[:13380, 2].min(); P[:, 2] -= z0
    if tall: P *= tall / P[:13380, 2].max()
    return P
KEEP = ["root", "pelvis.L", "pelvis.R", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head", "jaw"] + [b + s for s in (".L", ".R") for b in ["clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist", "upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot"] + ["finger%d-%d" % (i, j) for i in range(1, 6) for j in range(1, 4)]]
def _parent(b):
    p = H["B"][b]["parent"]
    while p and p not in KEEP: p = H["B"][p]["parent"]
    return p or None
PAR = {b: _parent(b) for b in KEEP}
def _order():
    o = []; r = [b for b in KEEP]
    while r:
        for b in list(r):
            if PAR[b] is None or PAR[b] in o: o.append(b); r.remove(b)
    return o
ORDER = _order(); BI = {b: i for i, b in enumerate(ORDER)}
def _weights():
    A = np.zeros((NV, len(ORDER)), np.float32)
    for b, l in H["W"].items():
        k = b
        while k not in BI: k = H["B"][k]["parent"] or "root"
        if not len(l): continue
        l = np.array(l, float).reshape(-1, 2); np.add.at(A, (l[:, 0].astype(int), BI[k]), l[:, 1])
    return A / np.maximum(A.sum(1, keepdims=True), 1e-6)
WT = _weights()
unit = lambda v: np.asarray(v, float) / max(np.linalg.norm(v), 1e-12)
def rot(ax, deg): a = np.radians(deg); x, y, z = unit(ax); c, s = np.cos(a), np.sin(a); C = 1 - c; return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
def frame(d, n): d = unit(d); n = np.asarray(n, float); n = unit(n - d * (n @ d)); return np.stack([d, n, np.cross(d, n)], 1)
class Rig:
    def __init__(s, V):
        s.V = V; s.head, s.tail = {}, {}
        for b in ORDER:
            for e, o in (("head", s.head), ("tail", s.tail)):
                q = H["B"][b][e]; o[b] = V[GRP[q["cube_name"]]].mean(0) if q["strategy"] == "CUBE" else (V[q["vertex_index"]] if q["strategy"] == "VERTEX" else V[q["vertex_indices"]].mean(0))
        s.D = {b: np.eye(3) for b in ORDER}; s.root = np.zeros(3)
        J = lambda n: V[GRP["joint-" + n]].mean(0); s.J = {n: J(n) for n in ("l-shoulder", "r-shoulder", "l-elbow", "r-elbow", "l-hand", "r-hand", "l-hand-3", "r-hand-3", "l-knee", "r-knee", "l-ankle", "r-ankle", "l-upper-leg", "r-upper-leg", "pelvis", "neck", "head", "head-2", "l-eye", "r-eye", "mouth")}
    def copy(s): r = object.__new__(Rig); r.__dict__ = dict(s.__dict__); r.D = {k: v.copy() for k, v in s.D.items()}; r.root = s.root.copy(); return r
    def set(s, bones, D):
        for b in bones: s.D[b] = D
    def fk(s):
        """posed head position of every bone"""
        P = {}
        for b in ORDER: p = PAR[b]; P[b] = s.head[b] + s.root if p is None else P[p] + s.D[p] @ (s.head[b] - s.head[p])
        return P
    def skin(s, V=None, W=None):
        V = s.V if V is None else V; W = WT if W is None else W; P = s.fk(); o = np.zeros_like(V)
        for b in ORDER:
            w = W[:, BI[b]]; m = w > 1e-5
            if m.any(): o[m] += w[m, None] * ((V[m] - s.head[b]) @ s.D[b].T + P[b])
        return o
    # ------------------------------------------------ posing (angles in degrees, body frame: front -y, left +x)
    def spine(s, lean=0, side=0, turn=0, base=0):
        """lean forward, distributed from the pelvis upwards; base = tilt of the pelvis itself"""
        R0 = rot([1, 0, 0], base); s.set(("root", "pelvis.L", "pelvis.R"), R0)
        for i, b in enumerate(("spine05", "spine04", "spine03", "spine02", "spine01")): k = (i + 1) / 5; s.D[b] = rot([0, 0, 1], turn * k) @ rot([0, 1, 0], side * k) @ rot([1, 0, 0], base + (lean - base) * k)
        T = s.D["spine01"]; s.set(["clavicle.L", "clavicle.R", "shoulder01.L", "shoulder01.R"], T); s.look(0, 0)
    def look(s, pitch, yaw, tilt=0):
        """direction of the head in the body frame: pitch down positive, yaw to the left positive"""
        T = s.D["spine01"]; A = rot([0, 0, 1], yaw) @ rot([1, 0, 0], pitch) @ rot([0, 1, 0], tilt)
        for i, b in enumerate(("neck01", "neck02", "neck03", "head")): s.D[b] = slerp(T, A, (.25, .5, .75, 1)[i])
        s.D["jaw"] = s.D["head"]
    def leg(s, sd, knee_dir, shin_dir, foot=0, toe_out=6):
        q = sd.lower(); a, b, c = s.J[q + "-upper-leg"], s.J[q + "-knee"], s.J[q + "-ankle"]; n = np.array([1.0, 0, 0]); D1 = frame(knee_dir, n) @ frame(b - a, n).T; D2 = frame(shin_dir, n) @ frame(c - b, n).T; s.set(("upperleg01." + sd, "upperleg02." + sd), D1); s.set(("lowerleg01." + sd, "lowerleg02." + sd), D2); s.D["foot." + sd] = rot([0, 0, 1], toe_out * (1 if sd == "L" else -1)) @ rot([1, 0, 0], foot)
    def arm(s, sd, hand, pole, palm=(0, 0, -1), hdir=None, lift=0):
        """two-bone reach: hand = target of the wrist (posed space), pole = where the elbow points, palm = palm normal, hdir = finger direction"""
        q = sd.lower(); sg = 1 if sd == "L" else -1
        if lift: L = rot([0, 1, 0], -lift * sg) @ s.D["spine01"]; s.D["clavicle." + sd] = slerp(s.D["spine01"], L, .6); s.D["shoulder01." + sd] = L
        P = s.fk(); A = P["upperarm01." + sd]; a, b, c = s.J[q + "-shoulder"], s.J[q + "-elbow"], s.J[q + "-hand"]; l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b); v = np.asarray(hand, float) - A; d = np.linalg.norm(v); dm = (l1 + l2) * .995; d = min(d, dm); u = unit(v); x = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = np.sqrt(max(l1 * l1 - x * x, 0)); p = np.asarray(pole, float); p = unit(p - u * (p @ u)); E = A + u * x + p * h; C = A + u * d
        n0 = unit(np.cross(b - a, c - b)); n1 = unit(np.cross(E - A, C - E)); D1 = frame(E - A, n1) @ frame(b - a, n0).T; D2 = frame(C - E, n1) @ frame(c - b, n0).T; s.set(("upperarm01." + sd, "upperarm02." + sd), D1); s.D["lowerarm01." + sd] = D2
        h0 = s.J[q + "-hand-3"] - c; f2, f5 = s.head["finger2-1." + sd], s.head["finger5-1." + sd]; pn = unit(np.cross(h0, f5 - f2)) * (1 if sd == "R" else -1); hd = np.asarray(hdir, float) if hdir is not None else C - E; D3 = frame(hd, palm) @ frame(h0, pn).T; s.D["wrist." + sd] = D3; T1 = _twist(D1.T @ D2, b - a, 1.0); tw = D2.T @ D3; s.tw = getattr(s, 'tw', {}); s.tw[sd] = _angle(tw, c - b); s.D["lowerarm01." + sd] = D2 @ _twist(tw, c - b, .28); s.D["lowerarm02." + sd] = D2 @ _twist(tw, c - b, .66); s.fingers(sd, 14, 10); return C
    def fingers(s, sd, curl=20, thumb=10, spread=0, each=None, adduct=0, lay=0, close=0.0):
        """adduct: degrees the thumb is laid towards the fingers (in the plane of the palm); lay: degrees it is turned from the front of the palm to the direction of the fingers; close 0..1: fingers parallel instead of slightly spread"""
        q = sd.lower(); c = s.J[q + "-hand"]; h0 = s.J[q + "-hand-3"] - c; f2, f5 = s.head["finger2-1." + sd], s.head["finger5-1." + sd]; pn = unit(np.cross(h0, f5 - f2)) * (1 if sd == "R" else -1)
        for f in range(1, 6):
            D = s.D["wrist." + sd]; d0 = s.tail["finger%d-1.%s" % (f, sd)] - s.head["finger%d-1.%s" % (f, sd)]; d0 = unit(d0 - pn * (d0 @ pn)); an = np.degrees(np.arctan2(np.cross(d0, unit(h0 - pn * (h0 @ pn))) @ pn, d0 @ unit(h0)))      # angle in the palm from the finger to the direction of the hand
            if f == 1 and (adduct or lay): D = D @ rot(unit(np.cross(pn, h0)), lay) @ rot(pn, adduct * np.sign(an))
            if f > 1 and close: D = D @ rot(pn, close * an)
            cu = each[f - 1] if each else (thumb if f == 1 else curl * (1 + .10 * (f - 3)))
            for j in range(1, 4):
                b = "finger%d-%d.%s" % (f, j, sd); d = s.tail[b] - s.head[b]; ax = unit(np.cross(d, pn)) if f > 1 else unit(np.cross(d, unit(np.cross(pn, d)) * .5 + pn * .8)); D = D @ rot(ax, cu * (1.0 if j == 1 else 1.25 if j == 2 else .8)); s.D[b] = D
def quat(R):
    m = np.asarray(R); t = np.trace(m)
    K = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0], [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0], [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0], [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], t]]) / 3; w, v = np.linalg.eigh(K); q = v[[3, 0, 1, 2], np.argmax(w)]; return q if q[0] >= 0 else -q
def mat(q): w, x, y, z = q / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def slerp(A, B, t):
    a, b = quat(A), quat(B); d = a @ b
    if d < 0: b, d = -b, -d
    if d > .9995: return mat(a + (b - a) * t)
    th = np.arccos(d); return mat((np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th))
def _angle(R, ax): q = quat(R); a = 2 * np.degrees(np.arctan2(q[1:] @ unit(ax), q[0])); return (a + 180) % 360 - 180
def _twist(R, ax, k):
    """part k of the rotation of R about the axis ax"""
    q = quat(R); ax = unit(ax); p = q[1:] @ ax; a = 2 * np.arctan2(p, q[0]); a = (a + np.pi) % (2 * np.pi) - np.pi; return rot(ax, np.degrees(a) * k)
if __name__ == "__main__":
    for sx, ag in (("male", .15), ("female", .1875), ("male", .6)): V = shape(sx, ag); print(sx, ag, "height %.3f" % V[:13380, 2].max(), "width", np.ptp(V[:13380, 0]).round(2)); r = Rig(V); print({k: v.round(3).tolist() for k, v in r.J.items() if k in ("l-shoulder", "l-hand", "l-knee", "head", "pelvis")})
