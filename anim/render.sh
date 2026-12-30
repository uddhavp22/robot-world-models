#!/usr/bin/env bash
# Render one lecture animation.
#
#   ./anim/render.sh s02_mpc.py MPC          # 1080p30
#   ./anim/render.sh s02_mpc.py MPC -ql      # 480p15 draft
#
# Needs Manim Community and LaTeX. MANIM can point at a manim binary; the
# default is the one in the sibling uddhavs-manim checkout, then PATH.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIM="${MANIM:-$HERE/../../uddhavs-manim/.venv/bin/manim}"
[[ -x "$MANIM" ]] || MANIM="$(command -v manim)"
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
cd "$HERE"
exec "$MANIM" render "$@"
