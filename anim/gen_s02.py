"""Data for s02_mpc.py: the swing-up run from notebook 02, with what the planner imagined at every replan."""
import math

import torch

from make_data import save


def make():
    """The swing-up run from notebook 02, with what the planner imagined at every replan."""
    DT, G, UMAX, H, HOLD = 0.05, 10.0, 2.0, 40, 4

    def pend(s, u, g=G):
        th, w = s[..., 0], s[..., 1]
        w = (w + (g * torch.sin(th) + u.clamp(-UMAX, UMAX)) * DT).clamp(-8, 8)
        return torch.stack([th + w * DT, w], -1)

    def cost(s, u):
        return 5 * (1 - torch.cos(s[..., 0])) + 0.05 * s[..., 1] ** 2 + 0.005 * u ** 2

    def imagine(s0, plans, paths=None):
        s = s0.expand(len(plans), 2)
        total = torch.zeros(len(plans))
        for t in range(H):
            u = plans[:, t // HOLD].clamp(-UMAX, UMAX)
            s = pend(s, u)
            total += cost(s, u)
            if paths is not None:
                paths.append(s[:, 0].clone())
        return total

    def cem(f, dim, samples=200, elites=20, iters=8, mean=None, std=1.0, limit=UMAX, log=None):
        mean = torch.zeros(dim) if mean is None else mean
        sd = torch.full((dim,), float(std))
        for _ in range(iters):
            x = (mean + sd * torch.randn(samples, dim)).clamp(-limit, limit)
            c = f(x)
            best = x[c.argsort()[:elites]]
            if log is not None:
                log.append((x, c))
            mean, sd = best.mean(0), best.std(0)
        return mean

    def angles(s0, plans):
        p = []
        imagine(s0, plans, p)
        return torch.stack(p, 1)                                   # (N, H) angle after each tick

    torch.manual_seed(0)
    s, mean = torch.tensor([math.pi, 0.0]), None
    S, U, first, last, chosen, chosen_cost = [s], [], [], [], [], []
    for t in range(180):
        if t % HOLD == 0:
            warm = None if mean is None else torch.cat([mean[1:], torch.zeros(1)])
            log = []
            mean = cem(lambda x: imagine(s, x), 10, 200, 20, 4, mean=warm, std=1.5, log=log)
            first.append(angles(s, log[0][0][:40]))                # round 1 guesses, wide
            last.append(angles(s, log[-1][0][:40]))                # round 4 guesses, narrow
            chosen.append(angles(s, mean[None])[0])
            chosen_cost.append(imagine(s, mean[None])[0])
        u = mean[0]
        s = pend(s, u)
        S.append(s); U.append(u)
    S = torch.stack(S)
    deg = torch.arccos(torch.cos(S[:, 0])) * 180 / math.pi
    save("s02", angle=S[:, 0], speed=S[:, 1], torque=torch.stack(U), deg=deg,
         first=torch.stack(first), last=torch.stack(last), chosen=torch.stack(chosen),
         chosen_cost=torch.stack(chosen_cost), dt=DT, hold=HOLD, horizon=H)
    d = deg.numpy()
    dips = [round(float(d[i])) for i in range(1, len(d) - 1) if d[i] < d[i - 1] and d[i] <= d[i + 1] and d[i] > 20]
    print("dips (the lecture says 157, 133, 105, 71):", dips[:6], " final:", round(float(d[-1]), 1))
