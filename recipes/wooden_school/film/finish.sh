#!/bin/bash
# finish.sh [shot ...]   grade the finished EXR shots into work/frames (exposure measured per frame, smoothed over the shot); without names: every shot
cd "$(dirname "$0")"; unset PYTHONPATH; export PYTHONDONTWRITEBYTECODE=1; PY="/c/Program Files/Blender Foundation/Blender 5.2/5.2/python/bin/python.exe"
[ $# = 0 ] && set -- R1_gate R2_front R3_corridor R4_back R5_faces R6_hands R7_organ R8_class H_corridor H_cloth H_clothP G_layers_clay U_layers H_room_clays0 H_rooms1 H_rooms2 H_rooms3
for s in "$@"; do "$PY" -B grade.py shot ../work/exr $s ../work/frames/$s; done
