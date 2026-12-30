"""The class in its room.  Lesson("read" | "class", teacher="t1", organ=False).update(t): everybody at time t (seconds)"""
import bpy, time, numpy as np
import people as PP, people_build as PB, people_mats
from human import unit
E = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)))
class Lesson:
    def __init__(s, kind="read", teacher=("t1", "point"), organ=False, only=None):
        t0 = time.time(); people_mats.build() if not bpy.data.materials.get("p_eye") else None; s.kind = kind; s.P = {}
        for k, pose in PP.poses(kind).items():
            if only and k not in only: continue
            s.P[k] = PB.Person(k, pose)
        s.T = PB.Person(*teacher) if teacher else None; s.O = PB.Person("t2", "organ") if organ else None; s.setup(); print("lesson", kind, len(s.P), "%.1f s" % (time.time() - t0), flush=True)
    def setup(s):
        """hide the books that lie on the desks when they are read; everybody looks at something"""
        for o in bpy.data.objects:
            if o.name.startswith("deskthings"): o.hide_render = s.kind == "read" and not o.name.endswith(("n_dark", "n_slate"))
        R = np.random.default_rng(77)
        for k, p in s.P.items(): p.beat = R.uniform(-.06, .06); p.blinkp = R.uniform(2.6, 5.2); p.blink0 = R.uniform(0, 5); p.hand = None; p.gz = (R.uniform(-4, 2), R.uniform(-6, 6))
    def raise_hands(s, plan):
        """plan: id -> (start, end) seconds"""
        for k, v in plan.items(): s.P[k].hand = v
    @staticmethod
    def speech(t, beat=0.0):
        """mouth for reading aloud: sa-i-ta sa-i-ta sa-ku-ra-ga sa-i-ta, one syllable about .30 s, breath after each line"""
        syl = [.95, .45, 1, 0, .95, .45, 1, 0, 0, .95, .35, .8, .9, 0, .95, .45, 1, 0, 0, 0]; u = ((t + beat) / .30) % len(syl); i = int(u); f = u - i; a, b = syl[i], syl[(i + 1) % len(syl)]; return float(a * (1 - E((f - .55) / .45)) + b * E((f - .55) / .45))
    def update(s, t, speak=True, board=(30.55, 4.6, 1.1), tact=None):
        for k, p in s.P.items():
            c = p.c; M = p.M; hd = np.array(M[:3, 3]) + [0, 0, .88]; b = 0.0; u = ((t + p.blink0) % p.blinkp); b = E(1 - abs(u - .09) / .09) if u < .18 else 0.0
            if c.c["pose"] == "read": p.update(t, mouth=.75 * s.speech(t, p.beat) if speak else 0.0, blink=b, gaze=(-10 + p.gz[0] * .4, p.gz[1] * .4))
            else:
                d = np.array(board) - hd; a = np.radians(c.c["yaw"]); f = np.array([np.cos(a) * d[0] + np.sin(a) * d[1], -np.sin(a) * d[0] + np.cos(a) * d[1]]); yaw = np.degrees(np.arctan2(f[0], -f[1])); lk = .72 if c.c["pose"] == "listen" else 0.0; up = 0.0
                if p.hand: up = E((t - p.hand[0]) / .55) * (1 - E((t - p.hand[1]) / .7))
                c.act = dict(yaw=np.clip(yaw, -38, 38) * lk, pitch=(-6 if lk else 0) - 4 * up, up=up, lean=-2 * up); p.update(t, mouth=(.55 * up if speak else 0) + (.10 if up > .5 else 0), blink=b, gaze=(-2 + p.gz[0], np.clip(yaw * .28, -14, 14)) if lk else (-16, 0))
        if s.T: s.T.c.act = tact or {}; s.T.update(t, mouth=(tact or {}).get("mouth", 0.0), blink=E(1 - abs(((t + .7) % 3.9) - .09) / .09), gaze=(tact or {}).get("gaze", (0, 0)))
        if s.O: s.O.update(t, blink=E(1 - abs(((t + 2) % 4.4) - .09) / .09), gaze=(-6, 4))
def aim_board(T, y, z, x=30.56):
    """direction of the pointing arm (body frame) from the shoulder of the teacher to a point of the board"""
    r = T.c.base; S = T.M @ np.r_[r.fk()["upperarm01.R"], 1]; d = np.array([x, y, z]) - S[:3]; return T.M[:3, :3].T @ d                             # its length = the distance: the stick (.75 m) ends at the board
