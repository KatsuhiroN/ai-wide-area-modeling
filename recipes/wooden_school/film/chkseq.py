"""python chkseq.py DIR [DIR ...]   finished frames of a shot: missing numbers, sudden steps of brightness, sharpness or motion"""
import cv2, glob, re, sys, os, numpy as np
from concurrent.futures import ThreadPoolExecutor as X
cv2.setNumThreads(1)
for d in sys.argv[1:]:
    F = sorted(glob.glob(os.path.join(d, "*_[0-9]*.png"))); N = [int(re.search(r"_(\d+)\.png$", f)[1]) for f in F]; miss = sorted(set(range(N[0], N[-1] + 1)) - set(N)); G = list(X(8).map(lambda f: cv2.cvtColor(cv2.resize(cv2.imread(f), (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32), F))
    m = np.array([g.mean() for g in G]); s = np.array([cv2.Laplacian(g, cv2.CV_32F).var() for g in G]); r = s[1:-1] / ((s[:-2] + s[2:]) / 2); v = np.array([cv2.phaseCorrelate(a, b)[0] for a, b in zip(G, G[1:])]); j = np.hypot(*np.diff(v, axis=0).T); dm = np.abs(m[1:-1] - (m[:-2] + m[2:]) / 2)
    q = lambda a: "%.2f @%d" % (a.max(), N[int(a.argmax()) + 1]); print("%-16s %d frames %d-%d missing %s | mean %.0f..%.0f, jump %s | sharpness ratio %.2f..%.2f | motion %.2f px, jerk %s" % (os.path.basename(d.rstrip("/")), len(F), N[0], N[-1], miss[:8], m.min(), m.max(), q(dm), r.min(), r.max(), np.median(np.hypot(*v.T)), q(j)), flush=True)
