"""Data for s00_loop.py: the script from notebook 00, played from three starts."""
import torch

from make_data import save
from wm import world


def make():
    """The 25 actions (1, 0) from notebook 00, from the recorded start and from 0.03 and 0.06 too high."""
    starts = torch.tensor([[0.15, 0.50, 0.45, 0.50], [0.15, 0.53, 0.45, 0.50], [0.15, 0.56, 0.45, 0.50]])
    acts = torch.tensor([(1., 0.)] * 25)[None].expand(3, -1, -1)
    paths = world.rollout(starts, acts)                           # (3, 26, 4): every state visited
    save("s00", paths=paths, actions=acts[0], speed=world.SPEED)
    for off, p in zip([0.00, 0.03, 0.06], paths):
        print(f"gripper {off:.2f} too high -> block ends at x={p[-1, 2]:.2f}, y={p[-1, 3]:.2f}")
    print("(the lecture prints x=0.92, y=0.50; x=0.62, y=0.39; x=0.53, y=0.42)")
