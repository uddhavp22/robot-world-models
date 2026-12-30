"""Data for s11_vla.py: one run of the trained VLA from notebook 11, with every chunk it drew.

The run is the second animation of the notebook's `obey` cell: the table from
`world.reset(1, 3, seed=5)`, the sentence "push the red block left", the
finished checkpoint, 16 actions drawn at every look and the first 8 played.
"""
import torch

from make_data import save
from wm import world
from wm.nets import TinyVLA, ViT
from wm.train import load, run_vla, success

TEXTS = ["touch the red block", "push the red block left", "push the red block down",
         "go to blue", "slide blue right", "shove the green one down"]          # the notebook's list
ROW, EXECUTE, STEPS = 1, 8, 64


def make():
    dev = world.device()
    vla, _ = load("vla", TinyVLA(len(world.WORDS)))

    # ---- notebook cell 9, `obey`
    s = world.reset(1, 3, seed=5).expand(len(TEXTS), -1).clone().to(dev)
    words = torch.stack([world.tokenize(t) for t in TEXTS]).to(dev)
    torch.manual_seed(0); paths = run_vla(vla, s, words, steps=STEPS)

    # ---- the same loop again, keeping what run_vla throws away: each chunk, and where it would lead if all of it were played
    torch.manual_seed(0)
    path, chunks, planned = [s], [], []
    with torch.no_grad():
        for _ in range(STEPS // EXECUTE):
            a = vla.act(world.render(s), words, s[:, :2] * 2 - 1)
            chunks.append(a[ROW].cpu())
            planned.append(world.rollout(s, a)[ROW].cpu())
            for j in range(EXECUTE):
                s = world.step(s, a[:, j])
                path.append(s)
    path = torch.stack(path, 1)
    assert torch.equal(path, paths), "the recorded loop is not the notebook's run"

    task = [k for k in range(15) if world.sentence(k) == TEXTS[ROW]][0]
    run = path[ROW].cpu()
    done = world.done(run, torch.full((len(run),), task))
    ids = world.tokenize(TEXTS[ROW])
    picture = world.render(run[0]).permute(1, 2, 0)                              # (64, 64, 3), what the model is given
    save("s11", states=run, chunks=torch.stack(chunks), planned=torch.stack(planned), picture=picture, ids=ids,
         body=run[0, :2] * 2 - 1, done_at=int(done.float().argmax()) if done.any() else -1,
         counts=[ViT.TOKENS, world.MAX_WORDS, 1], chunk=vla.chunk, execute=EXECUTE, speed=world.SPEED)
    print(f"'{TEXTS[ROW]}' -> {ids.tolist()}   (the notebook prints 'push the green block left' -> [9, 15, 5, 1, 6, 0, 0, 0]; "
          f"red is word {world.WORDS.index('red')}, green is word {world.WORDS.index('green')})")
    print(f"tokens: picture {ViT.TOKENS}, words {world.MAX_WORDS}, body 1, together {ViT.TOKENS + world.MAX_WORDS + 1}   "
          f"(the lecture says 17, 8 and 1, a list of 26); chunk {vla.chunk}, plays {EXECUTE}")
    print(f"same states as the notebook's run_vla call: True; the push counts as done at step {int(done.float().argmax())} "
          f"(success {bool(success(path, torch.full((len(TEXTS),), task))[ROW])})")
    print("start:", run[0].numpy().round(3), " gripper position given to the model:", (run[0, :2] * 2 - 1).numpy().round(2))
    for k, c in enumerate(chunks):
        print(f"look {k + 1}: gripper {run[8 * k, :2].numpy().round(2)} red {run[8 * k, 2:4].numpy().round(2)}  first actions "
              f"{c[:3].numpy().round(2).tolist()}  last {c[-1].numpy().round(2).tolist()}")
