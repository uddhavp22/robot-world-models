#!/usr/bin/env bash
# Contact sheets for reviewing a render: ./anim/sheet.sh <video.mp4> [frames per second] [out dir]
# Writes numbered sheets of 12 frames (4 x 3), in reading order: frame i is at i / fps seconds.
set -euo pipefail
V="$1"; FPS="${2:-2}"; OUT="${3:-$(dirname "$V")/sheets}"
mkdir -p "$OUT"; rm -f "$OUT/$(basename "${V%.mp4}")"-*.png
ffmpeg -v error -y -i "$V" -vf "fps=$FPS,scale=640:-1,tile=4x3:padding=4:color=0x444444" "$OUT/$(basename "${V%.mp4}")-%02d.png"
ffprobe -v error -show_entries format=duration -of csv=p=0 "$V"; ls "$OUT" | grep "$(basename "${V%.mp4}")-"
