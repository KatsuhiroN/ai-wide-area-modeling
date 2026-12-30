"""checks the finished frames: python chase/check.py [dir]; missing, black, sudden jumps (one frame unlike both neighbours), burnt-out areas"""
import sys, os, numpy as np, cv2; sys.path[:0] = ["chase", "tools"]; import shots as SH
D = sys.argv[1] if len(sys.argv) > 1 else "chase/graded"; bad = 0
for i, sh in enumerate(SH.S):
    I = []; miss = []
    for k in range(sh["n"]):
        f = "%s/%02d_%s_%04d.png" % (D, i + 1, sh["name"], k); a = cv2.imread(f) if os.path.exists(f) else None
        if a is None: miss.append(k); continue
        I.append((k, cv2.resize(a, (240, 100), interpolation=cv2.INTER_AREA).astype(np.float32), float((a > 250).all(2).mean())))
    if not I: print("%-9s nothing yet" % sh["name"]); continue
    d = np.array([np.abs(q[1] - p[1]).mean() for p, q in zip(I, I[1:])]); s = np.array([np.abs(q[1] - p[1]).mean() for p, q in zip(I, I[2:])]); m = np.array([q[1].mean() for q in I]); w = np.array([q[2] for q in I])
    # one odd frame: far from both neighbours although the neighbours are alike
    odd = [I[j + 1][0] for j in range(len(s)) if min(d[j], d[j + 1]) > 2.2 * s[j] + 1.0]; burst = [I[j][0] for j in range(1, len(w) - 1) if w[j] > .002 + 3 * max(w[j - 1], w[j + 1])]
    print("%-9s %3d/%3d  missing %s  dark %s  odd %s  flash %s  mean %.0f..%.0f  step max %.1f" % (sh["name"], len(I), sh["n"], len(miss), [I[j][0] for j in np.flatnonzero(m < 6)][:5], odd[:8], burst[:8], m.min(), m.max(), d.max() if len(d) else 0)); bad += len(miss) + len(odd) + len(burst)
print("CHECK", "ok" if not bad else "%d to look at" % bad)
