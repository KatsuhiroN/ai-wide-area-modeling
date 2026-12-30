"""Small vocabulary for the measured walls.  Every number was read from the rectified photos (tools/rect.py) in model metres.
A wall is a line: ax "x" (runs along x at y = c) or "y" (runs along y at x = c).  a = position along the wall, z = height,
n = offset across the wall (+ = towards +y for ax x, towards +x for ax y).  side +1 / -1 = which face.
Panes of a sash are written row by row from the TOP, left to right in increasing a:  c clear, f frosted, d dirty, x cracked,
s only shards left, . no glass, w board, h board with a stove-pipe hole, - muntins gone too."""
WALLS = []
class Wall:
    def __init__(s, name, bld, ax, c, out=0, t=0.13, **k): s.name, s.bld, s.ax, s.c, s.out, s.t, s.k, s.e = name, bld, ax, c, out, t, k, []; WALLS.append(s)
    def add(s, kind, **k): s.e.append((kind, k)); return s
    def posts(s, xs, z0, z1, w=0.13, d=0.13, off=0.0, mat="post"):
        for x in xs: s.add("post", a=x, z0=z0, z1=z1, w=w, d=d, n=off, mat=mat)
        return s
    def rail(s, a0, a1, z0, z1, d=0.13, n=0.0, mat="frame", **k): return s.add("rail", a0=a0, a1=a1, z0=z0, z1=z1, d=d, n=n, mat=mat, **k)
    def sash(s, a0, a1, z0, z1, nx, ny, panes, n=0.0, lean=0.0, rot=0.0, mat="sash", panel=0.0, **k): return s.add("sash", a0=a0, a1=a1, z0=z0, z1=z1, nx=nx, ny=ny, panes=panes, n=n, lean=lean, rot=rot, mat=mat, panel=panel, **k)
    def wains(s, a0, a1, z0, z1, side, w=0.29, batten=0.03, mat="wainscot", miss=(), **k): return s.add("wains", a0=a0, a1=a1, z0=z0, z1=z1, side=side, w=w, batten=batten, mat=mat, miss=miss, **k)
    def clap(s, a0, a1, z0, z1, side, exp=0.165, mat="clap", miss=(), n=None, **k): return s.add("clap", a0=a0, a1=a1, z0=z0, z1=z1, side=side, exp=exp, mat=mat, miss=miss, n=n, **k)
    def plaster(s, a0, a1, z0, z1, side=0, mat="plaster", base=(), hole=(), th=0.07, n=0.0, **k): return s.add("plaster", a0=a0, a1=a1, z0=z0, z1=z1, side=side, mat=mat, base=base, hole=hole, th=th, n=n, **k)
    def board(s, a0, a1, z0, z1, n=0.0, t=0.015, mat="board", **k): return s.add("board", a0=a0, a1=a1, z0=z0, z1=z1, n=n, t=t, mat=mat, **k)
    def beam(s, p, q, w, h, mat="old", **k): return s.add("beam", p=p, q=q, w=w, h=h, mat=mat, **k)      # p, q = (a, n, z)
