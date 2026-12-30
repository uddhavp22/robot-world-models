"""Compute what the animations draw, from the same code the notebooks run.

    uv run python anim/make_data.py            # every scene
    uv run python anim/make_data.py s02 s05    # some of them

Each scene sNN_*.py has a gen_sNN.py next to it with a make() function that
writes anim/data/sNN.npz. The scenes only read those files, so Manim never
needs torch or the checkpoints.
"""
import importlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # the course folder, so `import wm` works
OUT = HERE / "data"
sys.path[:0] = [str(HERE), str(ROOT)]


def save(name, **arrays):
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    print(f"wrote data/{name}.npz:", {k: np.asarray(v).shape for k, v in arrays.items()})


if __name__ == "__main__":
    sys.modules["make_data"] = sys.modules["__main__"]          # so gen files import this module, not a copy
    names = sys.argv[1:] or sorted(p.stem[4:] for p in HERE.glob("gen_s*.py"))
    for n in names:
        importlib.import_module(f"gen_{n}").make()
