#!/bin/bash
# night.sh GPU i n   all Blender shots of the film at 1920x1080, share i of n (blocks of 12 frames); starts only with enough free memory, and may be stopped and started again at any time
cd "$(dirname "$0")"; unset PYTHONPATH; export PYTHONDONTWRITEBYTECODE=1; g=$1; p=$2/$3; O=../work/exr; mkdir -p $O; B="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
free() { powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -d '\r'; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d "\r "; }
waitroom() { while [ "$(free)" -lt 24 ] || [ "$(vfree)" -lt 8000 ]; do echo "waiting: memory $(free) GB, GPU $(vfree) MB free, $(date +%H:%M)"; sleep 90; done; }
one() { f=../../restored/work/school.blend; [ "$1" = ruin ] && f=../../school_opus56.blend; shift
  for try in $(seq 1 200); do waitroom
    "$B" -b --factory-startup --python-exit-code 4 $f -P shots.py -- gpu=$g out=$O w=1920 h=1080 spp=32 "$@" 2>&1 | grep --line-buffered -E "^film|rror|line [0-9]|^!!" | grep --line-buffered -v HIPEW; r=${PIPESTATUS[0]}; [ $r = 0 ] && return; echo "again $* (exit $r)"; sleep 20; done; }
cloth() { waitroom; "$B" -b --factory-startup --python-exit-code 4 -P cloth_shot.py -- gpu=$g out=$O w=1920 h=1080 spp=40 part=$p "$@" 2>&1 | grep --line-buffered -E "^film|rror" | grep --line-buffered -v HIPEW; }
[ "$DRY" ] && { one() { echo "one $*"; }; cloth() { echo "cloth $*"; }; }
one school shot=R8_class part=$p to=10.6
for s in R4_back R5_faces R6_hands R7_organ R1_gate R2_front R3_corridor; do one school shot=$s part=$p; done
one school shot=H_corridor part=$p from=2.6
one ruin shot=G_layers clay=1 part=$p from=5 to=10.4
one ruin shot=G_layers name=U_layers part=$p from=8.4
cloth mode=sim; cloth mode=people
[ $2 = 0 ] && { one school shot=H_room state=0 clay=1 u=0; one school shot=H_room state=1 u=0; one school shot=H_room state=2 u=0; one school shot=H_room state=3 u=0; }
echo "all done $(date +%H:%M)"
