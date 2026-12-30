"""Data for s04_collapse.py: the prediction-only training run from notebook 04, watched from the inside.

The run is the notebook's `train()` with lam = 0 and the same seed. Before every step the encoder is also
applied to a fixed set of images (which uses no random numbers, so the run itself is unchanged):
  - the notebook's three tables,
  - 200 held-out pairs (image, image 5 table steps later) from the play data, with the predictor's
    guess for the second image's latent.
The scene plots the first two of the 32 numbers of each latent, as they are.
"""
import torch
import torch.nn as nn

from make_data import save


def make():
    from wm import world
    from wm.nets import SIGReg
    from wm.plan import SKIP

    dev = world.device()
    S, A = world.play_data(3000, seed=0)
    Sv, Av = world.play_data(600, seed=5)

    def pairs(S, A, n):
        i = torch.randint(len(S), (n,)); t = torch.randint(S.shape[1] - SKIP, (n,))
        a = A[i[:, None], t[:, None] + torch.arange(SKIP)].reshape(n, -1).to(dev)
        s0, s1 = S[i, t].to(dev), S[i, t + SKIP].to(dev)
        return world.render(s0), a, world.render(s1), s0

    D = 32

    def build():
        conv = lambda a, b: [nn.Conv2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU()]
        enc = nn.Sequential(*conv(3, 32), *conv(32, 64), *conv(64, 64), *conv(64, 64), nn.Flatten(), nn.Linear(1024, D))
        pred = nn.Sequential(nn.Linear(D + 10, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, D))
        return enc.to(dev), pred.to(dev)

    # ---- the fixed images we watch (picked with their own generator, so the run's random numbers are untouched)
    three = torch.tensor([[0.2, 0.2, 0.7, 0.7], [0.8, 0.8, 0.3, 0.3], [0.5, 0.1, 0.5, 0.5]])
    g = torch.Generator().manual_seed(1)
    N = 200
    vi, vt = torch.randint(len(Sv), (N,), generator=g), torch.randint(Sv.shape[1] - SKIP, (N,), generator=g)
    va = Av[vi[:, None], vt[:, None] + torch.arange(SKIP)].reshape(N, -1).to(dev)
    o0, o1, o3 = world.render(Sv[vi, vt].to(dev)), world.render(Sv[vi, vt + SKIP].to(dev)), world.render(three.to(dev))

    @torch.no_grad()
    def look(enc, pred):
        z0, z1 = enc(o0), enc(o1)
        zh = z0 + pred(torch.cat([z0, va], 1))
        return dict(three=enc(o3)[:, :6].cpu(), z0=z0[:, :2].cpu(), z1=z1[:, :2].cpu(), zh=zh[:, :2].cpu())

    # ---- the notebook's train(lam=0); the only additions are look() and logging every step instead of every tenth
    steps = 600
    torch.manual_seed(0); enc, pred = build(); SIGReg(512).to(dev)
    opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], lr=1e-3); log, seen = [], []
    for i in range(steps):
        seen.append(look(enc, pred))
        b0, a, b1, _ = pairs(S, A, 256)
        z0, z1 = enc(b0), enc(b1)
        l_pred = (z0 + pred(torch.cat([z0, a], 1)) - z1).pow(2).mean()
        opt.zero_grad(); l_pred.backward(); opt.step()
        log.append((i, l_pred.item(), z1.std(0).mean().item(), z1.var(0).mean().item()))
    seen.append(look(enc, pred))                                              # the finished networks
    log = torch.tensor(log).T
    out = {k: torch.stack([s[k] for s in seen]) for k in seen[0]}

    # the 12 held-out pairs that are easiest to see before training: (now, real next, predicted next) furthest apart
    a, b, c = out["z0"][0], out["z1"][0], out["zh"][0]
    side = torch.stack([(a - b).norm(dim=1), (a - c).norm(dim=1), (b - c).norm(dim=1)]).min(0).values
    shown = side.argsort(descending=True)[:12]

    nb = log[:, ::10]                                                         # what the notebook logs
    print(f"final loss {nb[1, -1]:.1e} (the lecture prints 5.8e-07), spread {nb[2, -1]:.4f} (0.0005), "
          f"loss / variance {(nb[1, -5:] / nb[3, -5:]).mean():.2f} (1.40)")
    for k, row in enumerate(out["three"][-1]):
        print(f"image {k + 1}:  [" + ", ".join(f"{v:+.3f}" for v in row) + ", ...]")
    print("the lecture prints  [+0.063, -0.167, -0.384, +0.086, +0.006, -0.099, ...] for all three (to within 0.001)")
    save("s04", loss=log[1], spread=log[2], three_states=three, three=out["three"],
         z0=out["z0"], z1=out["z1"], zh=out["zh"], shown=shown)
