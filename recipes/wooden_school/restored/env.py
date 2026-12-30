r"""Shared set-up: the measured generator of the ruin (..\rebuild) with everything put back into true.
Sag, lean and settlement are switched off; the measured positions of posts, sills, heads and boards stay."""
import sys, os, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); GEN = os.path.join(os.path.dirname(HERE), "rebuild")
for p in (GEN, HERE):
    if p in sys.path: sys.path.remove(p)
    sys.path.insert(0, p)
import core, warp as WP
from core import *
ZW, ZE, ZC, ZCC, ZCE = 0.0, -0.21, 3.05, 3.09, 3.10            # floors west / east, ceilings class room / corridor / east class room
const = lambda v: (lambda x, y=None: np.full(np.shape(x), v, float) if np.ndim(x) else float(v))
WP.lean = lambda P: np.zeros(len(P)); WP.S8 = const(0.0)
WP.wall = lambda P, w, sag=True: np.array(P, float)
WP.floorW, WP.floorC, WP.ceilW, WP.ceilC, WP.floorE, WP.eaveW = const(ZW), const(ZW), const(ZC), const(ZCC), const(ZE), const(3.24)
UP = np.array([0, 0, 1.0])
