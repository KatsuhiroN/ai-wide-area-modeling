r"""Pedestrians for the Three.js viewer -> web/public/peds.json.  Plain Python (numpy, scipy for route.py):
    python web\export_peds.py
Three kinds, planned per clip (chase, traffic) against that clip's signal times (anim_<clip>.json red_from / cross_from):
  walk   along a footway at a fixed offset from the kerb (route lat), never reaching the end of its footway stretch within the clip
  cross  waits at a crosswalk corner, crosses the main road when the pedestrian light turns green (cross_from), walks on
  stand  idle (alone or in pairs facing each other)
Ground height: the upward faces of the Ground meshes (mesh_out/*.npz: road, footways, kerbs, medians, paving, terrain).
Obstacles (poles, bollards, fences, tree trunks, pier plinths): a path that comes within 0.45 m of one is moved or dropped; a
pedestrian that comes within 2.2 m of a vehicle of the clip at the same moment is dropped (the chase leaves the lanes).
Track per pedestrian: every DT seconds x, y, z, yaw (model axes, metres / radians), 2 decimals."""
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE); sys.path.insert(0, M)
import route, lanes
PUB = os.path.join(HERE, "public"); DT = 0.25
rng = np.random.default_rng(20261121)

# ------------------------------------------------------------------ ground height from the Ground meshes
def load(name):
    d = np.load(os.path.join(M, "mesh_out", name + ".npz"), allow_pickle=True); V = d["V"]; fs = d["fs"]; lp = d["lp"]
    st = np.r_[0, np.cumsum(fs)[:-1]]; tris = []
    for a, n in zip(st, fs):
        for k in range(1, n - 1): tris.append((lp[a], lp[a + k], lp[a + k + 1]))
    T = V[np.array(tris)]; nz = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ln = np.linalg.norm(nz, axis=1) + 1e-12
    return T[np.abs(nz[:, 2] / ln) > 0.6]
TRI = np.concatenate([load(n) for n in ("Road", "Sidewalks", "Kerbs", "Medians", "Brick_paving", "South_lot", "Tactile", "Terrain")])
CELL = 2.0; G = {}
lo = np.floor(TRI[:, :, :2].min(1) / CELL).astype(int); hi = np.floor(TRI[:, :, :2].max(1) / CELL).astype(int)
for i in range(len(TRI)):
    for gx in range(lo[i, 0], hi[i, 0] + 1):
        for gy in range(lo[i, 1], hi[i, 1] + 1): G.setdefault((gx, gy), []).append(i)
def zat(x, y):
    ids = G.get((int(np.floor(x / CELL)), int(np.floor(y / CELL))))
    if not ids: return None
    T = TRI[ids]; a, b, c = T[:, 0], T[:, 1], T[:, 2]
    v0 = c[:, :2] - a[:, :2]; v1 = b[:, :2] - a[:, :2]; v2 = np.array([x, y]) - a[:, :2]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01; den[np.abs(den) < 1e-12] = 1e-12; u = (d11 * d20 - d01 * d21) / den; v = (d00 * d21 - d01 * d20) / den
    ok = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1 + 1e-4)
    if not ok.any(): return None
    z = a[:, 2] + u * (c[:, 2] - a[:, 2]) + v * (b[:, 2] - a[:, 2]); return float(z[ok].max())

# ------------------------------------------------------------------ obstacles: occupancy grid, 0.25 m
OC = 0.25; occ = set()
def mark(xy):
    for x, y in xy: occ.add((int(np.floor(x / OC)), int(np.floor(y / OC))))
for n in ("Bollards", "Signal_poles", "Street_lamps", "Sign_supports", "Utility_poles", "Fences", "Fences_b", "Guard_pipes", "Delineators", "Yard_fence", "Pier_plinths", "Piers", "Stair_towers", "Retaining_walls"):
    f = os.path.join(M, "mesh_out", n + ".npz")
    if os.path.exists(f):
        V = np.load(f, allow_pickle=True)["V"]; mark(V[:, :2])
VJ = json.load(open(os.path.join(PUB, "veg.json")))
for pn, L in VJ["inst"].items():
    if pn.startswith("P_Tree"): mark(np.array([[m[12], m[13]] for m in L]))
def blocked(x, y, r=0.45):
    k = int(np.ceil(r / OC)); i0, j0 = int(np.floor(x / OC)), int(np.floor(y / OC))
    return any((i, j) in occ for i in range(i0 - k, i0 + k + 1) for j in range(j0 - k, j0 + k + 1) if (i - i0) ** 2 + (j - j0) ** 2 <= k * k)

XY = lambda s, l: route.from_route(np.array([float(s)]), np.array([float(l)]))[0]

# ------------------------------------------------------------------ footway stretches: (side, s0, s1); lat measured from the kerb line outward
WALKS = [("w", 70, 272), ("w", 296, 420), ("w", 470, 532), ("w", 548, 690), ("e", 68, 272), ("e", 298, 460), ("e", 520, 660)]
def lat_of(side, s, off): return float(lanes.wk(s) + off) if side == "w" else float(lanes.ek(s) - off)
CROSS = [(264.5, 12.2, -8.3), (304.0, 14.4, -5.4), (64.5, 12.1, -8.8)]          # s of the crosswalk, waiting lat on the west / east side

def build_clip(name):
    H = json.load(open(os.path.join(PUB, "anim_%s.json" % name))); nf = H["nf"]; dur = (nf - 1) / 24.0; nv = H["nveh"]
    tr = np.fromfile(os.path.join(PUB, "anim_%s.bin" % name), np.float32)[:nv * nf * 12].reshape(nv, nf, 12)
    ts = np.arange(0, dur + 1e-6, DT); peds = []
    def veh_clear(P):                        # P: (len(ts), 2) -> True if no vehicle within 2.2 m at the same moment
        fi = np.clip(np.round(ts * 24).astype(int), 0, nf - 1); VP = tr[:, fi, :2]             # (nv, nt, 2)
        d = np.linalg.norm(VP - P[None], axis=2); return d.min() > 2.2
    def finish(P, kind, yaw_fixed=None, extra=None):
        Z = []
        for x, y in P:
            z = zat(x, y)
            if z is None: return False
            Z.append(z)
        if any(blocked(x, y) for x, y in P[::2]) or not veh_clear(P): return False
        d = np.diff(P, axis=0); yaw = np.arctan2(d[:, 1], d[:, 0]); yaw = np.r_[yaw, yaw[-1:]]
        mv = np.r_[np.linalg.norm(d, axis=1), 0] > 1e-3
        last = yaw_fixed if yaw_fixed is not None else (yaw[mv][0] if mv.any() else 0.0)
        for i in range(len(yaw)):                                       # standing: keep the last heading (or the given one)
            if mv[i]: last = yaw[i]
            else: yaw[i] = last if yaw_fixed is None or mv[:i].any() else yaw_fixed
        tr_ = np.c_[P, np.array(Z), np.unwrap(yaw)].round(2)
        peds.append(dict(kind=kind, seed=int(rng.integers(1 << 30)), tr=tr_.reshape(-1).tolist(), **(extra or {}))); return True
    # walkers
    nwalk = 0
    for side, s0, s1 in WALKS:
        n = int((s1 - s0) / 14)
        for _ in range(n):
            for attempt in range(6):
                v = rng.uniform(1.05, 1.45); dirn = rng.choice([-1, 1]); span = v * dur + 3
                if s1 - s0 < span + 2: break
                sa = rng.uniform(s0 + 1, s1 - span - 1) if dirn > 0 else rng.uniform(s0 + span + 1, s1 - 1); off = rng.uniform(1.3, 2.8)
                ss = sa + dirn * v * ts; wob = 0.08 * np.sin(ts * 0.37 + rng.uniform(0, 6))
                P = np.array([XY(s, lat_of(side, s, off + w)) for s, w in zip(ss, wob)])
                if finish(P, "walk", extra=dict(v=round(float(v), 2))): nwalk += 1; break
                if rng.random() < 0.4: break
    # crossers: wait at the corner, cross on green, walk on along the far footway
    ncross = 0
    for sc, lw, le in CROSS:
        for side in ("w", "e"):
            for k in range(int(rng.integers(3, 6))):
                for attempt in range(5):
                    v = rng.uniform(1.1, 1.45); s = sc + rng.uniform(-1.6, 1.6); l0 = (lw if side == "w" else le) + rng.uniform(0, 0.9) * (1 if side == "w" else -1)
                    l1 = (le if side == "w" else lw) - rng.uniform(0, 0.6) * (1 if side == "w" else -1)
                    t0 = H["cross_from"] + 0.6 + k * 0.5 + rng.uniform(0, 1.2); lt = abs(l1 - l0) / v; on = rng.choice([-1, 1])
                    P = []
                    for t in ts:
                        if t < t0: P.append(XY(s, l0))
                        elif t < t0 + lt: P.append(XY(s, l0 + (l1 - l0) * (t - t0) / lt))
                        else:
                            ds = on * v * (t - t0 - lt); fs_ = "e" if side == "w" else "w"
                            off1 = abs(l1 - (lanes.ek(sc) if fs_ == "e" else lanes.wk(sc))); P.append(XY(s + ds, lat_of(fs_, s + ds, off1)))
                    P = np.array(P); face = float(np.arctan2(*(XY(s, l1) - XY(s, l0))[::-1]))
                    if finish(P, "cross", yaw_fixed=face): ncross += 1; break
    # standers: alone or in pairs
    nst = 0
    for _ in range(10):
        side, s0, s1 = WALKS[int(rng.integers(len(WALKS)))]; s = rng.uniform(s0 + 3, s1 - 3); off = rng.uniform(1.5, 3.0); pair = rng.random() < 0.5
        a = XY(s, lat_of(side, s, off)); yaw = rng.uniform(-np.pi, np.pi)
        if finish(np.repeat(a[None], len(ts), 0), "stand", yaw_fixed=yaw): nst += 1
        if pair:
            b = a + 0.75 * np.array([np.cos(yaw), np.sin(yaw)])
            if finish(np.repeat(b[None], len(ts), 0), "stand", yaw_fixed=yaw + np.pi): nst += 1
    print(name, "walk", nwalk, "cross", ncross, "stand", nst, "->", len(peds))
    return dict(dt=DT, n=len(ts), peds=peds)
out = {n: build_clip(n) for n in ("chase", "traffic")}
json.dump(out, open(os.path.join(PUB, "peds.json"), "w"), separators=(",", ":"))
print("peds.json", os.path.getsize(os.path.join(PUB, "peds.json")) // 1024, "KB")
