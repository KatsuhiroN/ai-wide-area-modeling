"""Pupils and teachers of the restored school (imagined).  Only what can be seen is built: clothes, head, hands, lower legs.
Char(id): body measures, garments, pose(t).  build_char(): Blender objects; update(t) moves them (skin: from the rest pose, cloth: from the draped pose)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as h, garments as G
from human import unit, rot, slerp
MASK = dict(np.load(os.path.join(h.HERE, "work", "masks.npz"))); CLOTH = os.path.join(h.HERE, "work", "cloth")
HD, HS, ZE = .575, .335, -.21
COLS, ROWS = (2.02, 3.70, 5.40, 7.08), (33.45, 34.38, 35.31, 36.24, 37.17)
# ------------------------------------------------------------------ cast: 40 seats, girls on the yard side, boys on the hill side
CAST = {}
def _cast():
    R = np.random.default_rng(1931); k = 0
    for i, x in enumerate(ROWS):
        for j, y in enumerate(COLS):
            for s in (-1, 1):
                sex = "female" if j >= 2 else "male"; u = R.random(); g = ("uniform" if u < .62 else "kimono") if sex == "male" else ("kimono" if u < .55 else "sailor")
                CAST["p%02d" % k] = dict(sex=sex, age=float(R.uniform(.150, .186)), weight=float(R.uniform(.30, .62)), garment=g, seat=(x + .47, y + s * .27, ZE), yaw=-90 + float(R.uniform(-3, 3)), pose="read", tone=int(R.integers(0, 6)), seed=100 + k, row=i, col=j, side=s); k += 1
    CAST["t1"] = dict(sex="male", age=.60, weight=.42, garment="suit", seat=None, at=(31.02, 3.45, .135), yaw=172, pose="point", tone=0, seed=7)
    CAST["t2"] = dict(sex="female", age=.52, weight=.40, garment="hakama", seat=None, at=(32.3, 1.42, ZE), yaw=0, pose="organ", tone=0, seed=11)
    CAST["t2"].update(seat=(32.49, 2.01, ZE), hs=.46, yaw=342)
_cast()
FACE = ["head/head-round", "head/head-fat-incr", "head/head-scale-vert-decr", "head/head-scale-horiz-incr", "*cheek/#-cheek-volume-incr", "*eyes/#-eye-scale-incr", "*eyes/#-eye-scale-decr", "nose/nose-scale-horiz-incr", "nose/nose-scale-vert-decr", "nose/nose-volume-decr", "mouth/mouth-scale-horiz-incr", "mouth/mouth-scale-horiz-decr", "mouth/mouth-upperlip-volume-incr", "mouth/mouth-lowerlip-volume-incr", "head/head-back-scale-depth-decr"]
class Char:
    def __init__(s, cid, pose=None):
        s.id = cid; s.c = c = dict(CAST[cid]); c["pose"] = pose or c["pose"]; R = s.R = np.random.default_rng(c["seed"]); s.child = c["age"] < .4; m = {f: float(R.uniform(0, .45)) for f in FACE if R.random() < .6}
        if s.child: m["head/head-round"] = .35 + .3 * R.random(); m["*eyes/#-eye-scale-incr"] = m.get("*eyes/#-eye-scale-incr", 0) + .15; m["nose/nose-scale-vert-decr"] = .25
        m = {k: v for k, v in m.items() if k in h.H["T"] or k.startswith("*")}; kw = dict(sex=c["sex"], age=c["age"], weight=c["weight"], muscle=.40 if s.child else .5, prop=.55 if s.child else .75, height=.5 if s.child else .55); s.V = V = h.shape(mods=m, **kw); s.scale = 1.0
        ex = "expression/units/asian/"; sh = lambda **q: h.shape(mods={**m, **q}, **kw); base0 = V
        s.T = dict(open=h.shape(mods={**m, ex + "mouth-open": .55}, **kw) - V, close=h.shape(mods={**m, ex + "eye-left-closure": 1.0, ex + "eye-right-closure": 1.0}, **kw) - V, smile=h.shape(mods={**m, ex + "mouth-corner-puller": .5}, **kw) - V)
        s.V = V = V + s.T["smile"] * float(R.uniform(.0, .5)); s.B = G.Body(V); s.r = s.B.r; s.seated = c["seat"] is not None and c["pose"] not in ("stand", "point"); s.seat = c.get("hs", HS); s.ph = R.uniform(0, 6.28, 8); s.fr = R.uniform(.7, 1.3, 8); s.style(); s.act = {}; s.root0 = np.zeros(3); s.base = s.pose(None)
    # -------------------------------------------------------------- garments
    def style(s):
        B, c, H = s.B, s.c, s.B.H; g = c["garment"]
        if g in ("uniform", "suit"):
            s.parts = [G.top(B, loose=.013 if s.child else .020, waist=.012 if s.child else .020, hem=B.zp - (.045 if s.child else .055) * H, cuff=1.99, sleeve=(.012, .013) if s.child else (.016, .015), sub=1 if s.child else 2, flare=.03, hold=1.84), G.legs(B, bottom=B.zk - .02 if s.child else B.za - .040, loose=.014, widen=.018 if s.child else .016, sub=1)]
            if not s.child: s.parts[1]["sim"] = True
            [p.update(mass=.30, stiff=1.6) for p in s.parts]
        elif g == "kimono": s.vz = B.zn - .105 * H; s.parts = [G.top(B, loose=.010, waist=.006, hem=B.zw - .035 * H, cuff=1.72, sleeve=(.020, .046), vneck=s.vz, sub=1), G.skirt(B, B.zw + .01 * H, B.za + .10 * H, spread=1.28, r0=1.08)]; [p.update(mass=.22, stiff=1.2) for p in s.parts]
        elif g == "hakama": s.vz = B.zn - .125 * H; s.parts = [G.top(B, loose=.012, waist=.008, hem=B.zw - .02 * H, cuff=1.75, sleeve=(.026, .060), vneck=s.vz, sub=2), G.skirt(B, B.zw + .06 * H, B.za + .02 * H, n=160, m=44, spread=1.75, r0=1.10, pleats=20, depth=.016)]; [p.update(mass=.25, stiff=1.2) for p in s.parts]
        else: s.vz = B.zn - .060 * H; s.parts = [G.top(B, loose=.014, waist=.014, hem=B.zw - .040 * H, cuff=1.95, sleeve=(.014, .010), vneck=s.vz, sub=1, topz=-.016, hold=1.82), G.skirt(B, B.zw, B.zk - .02 * H, n=128, spread=1.55, pleats=20, depth=.010)]; [p.update(mass=.20, stiff=1.0) for p in s.parts]
    # -------------------------------------------------------------- pose: t in seconds (None = the pose for draping)
    def wob(s, t, i, a, f=.22): return 0.0 if t is None else a * (np.sin(2 * np.pi * f * s.fr[i] * t + s.ph[i]) * .7 + np.sin(2 * np.pi * f * 2.3 * s.fr[(i + 1) % 8] * t + s.ph[(i + 3) % 8]) * .3)
    def pose(s, t):
        r = s.r.copy(); c = s.c; A = s.act; H = s.B.H; k = c["pose"]; b = s.wob(t, 0, .35, .27)
        if s.seated:
            lean = dict(read=5, listen=4, write=15, up=2, side=4, organ=5)[k] + b + A.get("lean", 0); r.spine(lean, side=s.wob(t, 2, .8, .1) + A.get("side", 0), turn=A.get("turn", 0), base=-3); sp = .10; j = 1.0 if c["garment"] == "kimono" else 1.6
            for q, sg in (("L", 1), ("R", -1)): r.leg(q, (sg * sp * j * .55, -1, -.02), (sg * .02, .10 if s.child else -.22, -1), foot=0 if s.child else -8)
            if not s.root0.any():
                q = r.skin(s.B.T, s.B.W); m = (s.B.leg > .3) & (q[:, 1] > -.12) & (q[:, 1] < .1) & (np.abs(q[:, 0]) < .15); s.root0 = np.array([0, .035 - q[s.B.leg < .2][:, 1].mean() * 0, s.seat - np.percentile(q[m, 2], 2) + .012])
            r.root = s.root0.copy(); hp = dict(read=22, listen=4, write=34, up=-2, side=6, organ=10)[k]; r.look(hp + s.wob(t, 3, 2.0, .16) + A.get("pitch", 0), s.wob(t, 4, 3.5, .11) + A.get("yaw", 0), s.wob(t, 5, 1.5, .13) + A.get("tilt", 0)); L = {}
            if k == "read":
                d = A.get("book", 0.0); s.book = (np.array([0, -.345 + s.wob(t, 6, .002), HD + .105 + d]), 24 + s.wob(t, 7, 1.2))
                for q, sg in (("L", 1), ("R", -1)): r.arm(q, s.book[0] + [sg * .098, .062, -.055], (sg * .75, .25, -1), palm=(-sg * .80, .55, .10), hdir=(-sg * .10, -.62, .78)); r.fingers(q, 24, 26)
            elif k == "organ":
                for i, (q, sg) in enumerate((("L", 1), ("R", -1))): r.arm(q, (sg * .155 + s.wob(t, 1 + i, .035, .5), -.305, .735 + s.wob(t, 6 + i, .006, 1.1)), (sg * .8, .5, -1), palm=(0, 0, -1), hdir=(-sg * .10, -1, -.12)); r.fingers(q, 0, 8, each=[8] + [22 + 9 * np.sin(5.2 * (t or 0) * (1 + .13 * f) + f * 1.9 + i) for f in range(4)])
            elif k == "write":
                w = s.wob(t, 6, .012, .9); r.arm("R", (-.075 + w, -.335, HD + .040), (-1, .2, -.7), palm=(.45, -.10, -1), hdir=(.35, -1, -.15)); r.fingers("R", 0, 0, each=[30, 34, 40, 46, 50]); r.arm("L", (.115, -.300, HD + .026), (1, .25, -.6), palm=(0, 0, -1), hdir=(-.45, -1, -.05)); r.fingers("L", 6, 6)
            else:
                r.arm("L", (.082, -.272, HD + .028), (1, .75, -.55), palm=(0, .05, -1), hdir=(-.95, -.42, -.03)); r.fingers("L", 10, 8); u = A.get("up", 1.0 if k == "up" else 0.0)
                P0 = np.array([-.082, -.288, HD + .046]); sh = r.fk()["upperarm01.R"]; P1 = sh + np.array([-.030, -.070, .282 / 1.17 * H]) ; e = u * u * (3 - 2 * u); mid = np.array([-.10, -.16, .10]); P = P0 * (1 - e) + P1 * e + mid * 4 * e * (1 - e) * .5; r.arm("R", P, np.array([-1, .75, -.55]) * (1 - e) + np.array([-1, -.35, -.1]) * e, palm=np.array([0, 0, -1.0]) * (1 - e) + np.array([.35, -1.0, 0]) * e, hdir=np.array([.95, -.42, -.06]) * (1 - e) + np.array([.02, -.05, 1.0]) * e, lift=26 * e); r.fingers("R", 10 - 6 * e, 8 + 6 * e)
        else:
            r.spine(2 + b, side=s.wob(t, 2, .5, .08) + A.get("side", 0), turn=A.get("turn", 0), base=0); [r.leg(q, (sg * .055, -.02, -1), (sg * .02, .03, -1), toe_out=14) for q, sg in (("L", 1), ("R", -1))]; z = r.skin(s.V[:13380], h.WT[:13380])[:, 2].min(); r.root = np.array([0, 0, -z + (.022 if not s.child else 0)]); r.look(3 + s.wob(t, 3, 1.5, .12) + A.get("pitch", 0), s.wob(t, 4, 3, .09) + A.get("yaw", 0), s.wob(t, 5, 1.2, .1)); S = r.fk(); q = 1 if s.child else 1
            if k == "point":
                # half turned to the board, which is on the left hand: the right arm reaches forward with the stick (thumb up), the left arm hangs at the side
                e = A.get("aim", None); a = S["upperarm01.R"]; e = np.array([.42, -.90, -.02]) if e is None else np.asarray(e, float); tgt = unit(e); P = a + tgt * (.485 if np.linalg.norm(e) < 1.05 else np.clip(np.linalg.norm(e) - .87, .34, .505)) + np.array([0, s.wob(t, 6, .004), s.wob(t, 7, .004)]); r.arm("R", P, (-.55, .25, -1), palm=(.80, .10, -.55), hdir=tgt, lift=6); r.fingers("R", 0, 0, each=[12, 40, 54, 58, 60], adduct=30, lay=52, close=.8); s.stick = (P, tgt)
                r.arm("L", S["upperarm01.L"] + [.055, -.045 + s.wob(t, 1, .004), -.515], (.25, 1, -.1), palm=(-1, .15, 0), hdir=(-.03, -.16, -1)); r.fingers("L", 0, 0, each=[10, 14, 17, 20, 23], adduct=34, lay=18, close=.8)
            elif k == "organ": pass
            else: r.arm("R", (-.045, -.17, s.B.zp + .02 * H), (-1, .5, -.4), palm=(.2, 1, .2), hdir=(.75, -.10, -.55)); r.arm("L", (.045, -.185, s.B.zp + .02 * H), (1, .5, -.4), palm=(-.2, 1, .2), hdir=(-.75, -.12, -.55)); r.fingers("L", 14, 10); r.fingers("R", 14, 10)
        return r
    def place(s):
        """body frame -> world"""
        c = s.c; a = np.radians(c["yaw"]); M = np.eye(4); M[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]; M[:3, 3] = c["seat"] if s.seated else c["at"]; return M
def poses(name):
    """who does what in a set: read (all read aloud) / class (listening and writing, some raise a hand)"""
    R = np.random.default_rng(8); P = [k for k in CAST if k[0] == "p"]
    return {k: "read" for k in P} if name == "read" else {k: ("write" if R.random() < .30 else "listen") for k in P}
def between(c, t):
    """rest pose -> working pose"""
    r = c.r.copy(); b = c.base
    for k in r.D: r.D[k] = slerp(np.eye(3), b.D[k], t)
    r.root = b.root * t
    if c.seated: r.root = r.root + np.array([0, 0, 0])
    return r
