#!/usr/bin/env bash
# Compress the 1080p renders into video/, which the notebooks and the site use.
#
#   ./anim/export.sh              # every scene that has a 1080p render
#   ./anim/export.sh s02_mpc      # one scene
#
# anim/media/videos/s02_mpc/1080p30/<Scene>.mp4  ->  video/02-mpc.mp4 and video/02-mpc.jpg (the poster)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../video"; mkdir -p "$OUT"
for dir in "$HERE"/media/videos/${1:-s[0-9][0-9]_*}; do
  src="$(ls -t "$dir"/1080p30/*.mp4 2>/dev/null | head -1)" || true
  [[ -n "${src:-}" ]] || continue
  stem="$(basename "$dir")"; name="${stem:1:2}-$(echo "${stem:4}" | tr '_' '-')"
  ffmpeg -v error -y -i "$src" -an -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p -movflags +faststart "$OUT/$name.mp4"
  dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$src")"
  ffmpeg -v error -y -ss "$(python3 -c "print(max(0, $dur - 0.5))")" -i "$src" -frames:v 1 -q:v 3 "$OUT/$name.jpg"
  printf '%s  %.1f s  %s\n' "$name.mp4" "$dur" "$(du -h "$OUT/$name.mp4" | cut -f1)"
done
