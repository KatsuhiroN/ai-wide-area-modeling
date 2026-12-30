#!/bin/bash
# check.sh SHOT ...   grade, look for jumps, contact sheet of six moments (work/check/SHOT.jpg)
cd "$(dirname "$0")"; mkdir -p ../work/check
for s in "$@"; do ./finish.sh $s; PYTHONPATH="$LOCALAPPDATA/pylibs/pl" PYTHONDONTWRITEBYTECODE=1 python chkseq.py ../work/frames/$s; PYTHONPATH="$LOCALAPPDATA/pylibs/pl" python - $s <<'P'
import cv2, sys, glob, numpy as np
s = sys.argv[1]; F = sorted(glob.glob("../work/frames/%s/*.png" % s)); T = [cv2.resize(cv2.imread(F[int(u * (len(F) - 1))]), (960, 540), interpolation=cv2.INTER_AREA) for u in (0, .2, .4, .6, .8, 1)]; cv2.imwrite("../work/check/%s.jpg" % s, np.vstack([np.hstack(T[i:i + 2]) for i in (0, 2, 4)]), [1, 88])
P
done
