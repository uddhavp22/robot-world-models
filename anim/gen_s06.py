"""Data for s06_lewm.py: the finished LeWM run from notebook 06, applied to one real pair of frames.

The checkpoint is loaded the way the notebook loads it (`load("lewm", LeWM())`, evaluation mode), and the
recordings are the notebook's held-out ones (seed 4242). The pair of frames is taken from the first recording
of the notebook's "real / imagined" figure: its frames at +5 and +10 table steps, where the gripper reaches the
block and pushes it. From that pair the scene gets
  - the six table states from the first frame to the second, and the action block between them (5 actions),
  - the encoder's 64 numbers for each frame, and the predictor's guess for the second from the first and the
    action block,
  - the mean squared difference between the guess and the real second latent.
For the spread-out term it gets one batch of 128 held-out frames, drawn as the training loop draws them, with
the two frames above put in place of two of them: the first two numbers of each latent, and SIGReg of
those 128 latents.
"""
import numpy as np
import torch

from make_data import save


def make():
    from wm import world
    from wm.nets import LeWM, SIGReg
    from wm.train import lewm_batch, load

    dev = world.device()
    model, hist = load("lewm", LeWM())
    sigreg = SIGReg()

    # ---- notebook 06: recordings the model never saw, and the three it shows
    Sv, Av = world.play_data(400, T=60, seed=4242)
    moved = (Sv[:, 25, 2:] - Sv[:, 0, 2:]).norm(dim=-1)
    pick = moved.argsort(descending=True)[[5, 40, 90]]
    rec, t0 = int(pick[0]), 5                                          # first recording of the figure, +5 -> +10 steps

    with torch.no_grad():
        # the notebook's check: how much of the change does imagining from one image explain?
        f = Sv[:, 0:26:5].to(dev); z = model.encode(world.render(f))
        zi = model.imagine(z[:, 0], Av[:, :25].reshape(len(Av), 5, 10).to(dev))
        err, lazy = ((zi - z) ** 2).mean((0, 2)).cpu(), ((z[:, :1] - z) ** 2).mean((0, 2)).cpu()
        share = [f"{1 - e / l:.0%}" for e, l in zip(err[1:], lazy[1:])]

        # the pair
        states = Sv[rec, t0:t0 + 6]                                    # six states: frame 1, four in between, frame 2
        action = Av[rec, t0:t0 + 5]                                    # the 5 actions between them
        pair = model.encode(world.render(states[[0, 5]].to(dev)))      # (2, 64)
        guess = model.predict(pair[None, :1], action.reshape(1, 1, 10).to(dev))[0, 0]
        pair_loss = (guess - pair[1]).pow(2).mean().item()
        still_loss = (pair[0] - pair[1]).pow(2).mean().item()          # what "nothing changes" would score

        # one batch, as in training, with the pair's two frames in it
        torch.manual_seed(0)
        s, a = lewm_batch(Sv, Av, 128, dev)
        first = s[:, 0].clone()
        first[0], first[1] = states[0].to(dev), states[5].to(dev)
        Z = model.encode(world.render(first)).cpu()                    # (128, 64)
        torch.manual_seed(0)
        spread = sigreg(Z).item()
        zb = model.encode(world.render(s))
        batch_loss = (model.predict(zb[:, :-1], a) - zb[:, 1:]).pow(2).mean().item()

    h = np.array(hist)
    print(f"  check: share of the change explained {share} (the lecture prints ['99%', '99%', '98%', '97%', '95%'])")
    print(f"  check: the finished run's last logged losses: predict {h[-1, 1]:.3f}, SIGReg {h[-1, 2]:.2f} (the lecture: about 0.015 and about 1.5)")
    print(f"  recording {rec}, table steps {t0} to {t0 + 5}: block moves {float((states[5, 2:] - states[0, 2:]).norm()):.3f} table widths")
    print("  actions:", [[round(float(v), 2) for v in row] for row in action])
    print("  z      :", [f"{v:+.2f}" for v in pair[0, :4].tolist()])
    print("  guess  :", [f"{v:+.2f}" for v in guess[:4].tolist()])
    print("  z next :", [f"{v:+.2f}" for v in pair[1, :4].tolist()])
    print(f"  prediction loss of the pair {pair_loss:.4f} ('nothing changes' would score {still_loss:.3f}); of a held-out batch {batch_loss:.4f}")
    print(f"  SIGReg of the 128 latents drawn {spread:.2f}; their spread per number {float(Z.std(0).mean()):.2f}")
    assert share == ["99%", "99%", "98%", "97%", "95%"]

    save("s06", states=states.numpy(), action=action.numpy(), z=pair[0].cpu().numpy(), z_next=pair[1].cpu().numpy(),
         guess=guess.cpu().numpy(), pair_loss=pair_loss, still_loss=still_loss, batch_loss=batch_loss,
         cloud=Z[:, :2].numpy(), spread=spread)
