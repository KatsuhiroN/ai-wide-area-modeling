r"""The measured walls with their damage taken away.  The data of the ruin (dsl.Wall: posts, rails, sashes, boards with their positions) is not written again:
renew(wall) keeps every position and drops what time did: missing boards, holes, cracks, broken panes, lean, later repairs, loose pieces.
What is gone completely (a door, a whole sash) is added afterwards, wall by wall: wall.add("itado", ...), pair(wall, ...).  Material names stay those of the ruin;
rest_mats.rename(bag) turns them into the new-state ones, so one table decides the look of the whole building."""
import env, dsl, walls
from env import *
class WB(walls.WB):
    """plus: board door (itado), sliding"""
    def k_itado(s, a0, a1, z0, z1, n=0.0, bars=3, mat="board", fr="sash", pull=1):
        w = .05; am = lambda a: s.P(a, n, 0)
        for a in (a0 + w / 2, a1 - w / 2): bar(s.b, fr, s.P(a, n, z0), s.P(a, n, z1), w if s.w.ax == "x" else .032, .032 if s.w.ax == "x" else w, N=np.array([0, 1.0, 0]))
        for z in [z0 + .045, z1 - .035]: bar(s.b, fr, s.P(a0 + w, n, z), s.P(a1 - w, n, z), .075, .032, N=s.N)
        k = int(round((a1 - a0 - 2 * w) / .19)); q = (a1 - a0 - 2 * w) / k
        for i in range(k): a = a0 + w + (i + .5) * q; plank(s.b, mat, s.P(a, n, z0 + .08), s.P(a, n, z1 - .07), q - .0015, .012, s.N)
        for z in np.linspace(z0, z1, bars + 2)[1:-1]:
            for o in (-1, 1): bar(s.b, fr, s.P(a0 + w, n + o * .011, z), s.P(a1 - w, n + o * .011, z), .038, .012, N=s.N)
        if pull:
            for o in (-1, 1): tube(s.b, "metal", [s.P(a0 + .085, n + o * .005, .86), s.P(a0 + .085, n + o * .0165, .86)], .024, 16)
def pair(W, a0, a1, z0, z1, nx, ny, panes, panel=0.0, open_=0.0, side=1, bars=0):
    """two sliding sashes that overlap by a stile; open_ = how far the first one is pushed behind the second"""
    m = (a0 + a1) / 2; o = open_ * (m - a0 - .04); W.sash(a0 + .012 + o, m + .022 + o, z0, z1, nx, ny, panes, n=.018 * side, panel=panel, bars=bars).sash(m - .022, a1 - .012, z0, z1, nx, ny, panes, n=-.018 * side, panel=panel, bars=bars)
def renew(w):
    """no missing boards, holes, cracks; sashes upright with all panes; later repairs and loose pieces are dropped"""
    e2 = []
    for k, a in w.e:
        a = dict(a)
        if k in ("stubs", "corrugated", "pegs"): continue
        if k == "beam" and a["mat"] in ("old", "burnt", "sash", "wainscot_red", "post_old"): continue
        if k == "rail" and a["mat"] == "old": continue
        if k == "rail": a.pop("tilt", None); a.pop("gaps", None) if False else None
        if k == "board" and (a["mat"] in ("old", "burnt", "paperboard", "wainscot_dark", "mud_back", "wainscot_red", "ply_dark") or a.get("rot")): continue
        if k == "sash":
            pn = a["panes"].replace("d", "c").replace("x", "c").replace("g", "f").replace("o", "f"); R = pn.split("/"); good = [q for r in R for q in r if q in "cf"]; df = max(set(good), key=good.count) if good else "c"
            a["panes"] = "/".join("".join((q if q in "cf" else df) for q in r) for r in R); a["rot"] = 0.0; a["lean"] = 0.0; a["mat"] = "sash"; [a.pop(q, None) for q in ("vcut", "inmat", "pan")]
            if abs(a["n"]) > .06: a["n"] = -.02
        if k == "plaster": [a.pop(q, None) for q in ("over", "crack", "lath", "overmat")]; a["base"] = a["hole"] = (); a["jag"] = 0.0
        if k == "wains": a["miss"] = (); a["warp"] = .06
        if k == "clap": a["miss"] = (); a["rough"] = .10
        if k == "door": a["ajar"] = 0.0
        if k == "closet": continue
        e2.append((k, a))
    w.e = e2
def drop(w, f): w.e = [q for q in w.e if not f(*q)]
