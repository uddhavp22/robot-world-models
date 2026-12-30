"""Data for s03_learned.py: notebook 03's lazy experimenter, the failed swing-up, and the refit that fixes it."""
import math

import torch
import torch.nn as nn

from make_data import save


def make():
    """Notebook 03, cell by cell and in the same order, so every random number is the one the notebook drew."""
    torch.manual_seed(0)
    torch.set_num_threads(4)
    DT, UMAX, H, HOLD = 0.05, 2.0, 40, 4
    DOWN = torch.tensor([math.pi, 0.0])

    def real(s, u):                                    # the real world
        w = (s[..., 1] + (10 * torch.sin(s[..., 0]) + u.clamp(-UMAX, UMAX)) * DT).clamp(-8, 8)
        return torch.stack([s[..., 0] + w * DT, w], -1)

    def cost(s, u):
        return 5 * (1 - torch.cos(s[..., 0])) + 0.05 * s[..., 1] ** 2 + 0.005 * u ** 2

    def anywhere(n): return torch.stack([torch.rand(n) * 2 * math.pi, torch.rand(n) * 8 - 4], 1)
    def hanging(n):  return DOWN + 0.1 * torch.randn(n, 2)

    def collect(n, T, start):
        s, u, data = start(n), torch.zeros(n), []
        for t in range(T):
            if t % HOLD == 0:
                u = (torch.rand(n) * 2 - 1) * UMAX
            s2 = real(s, u)
            data.append((s, u, s2)); s = s2
        return [torch.stack(x, 1) for x in zip(*data)]

    class Dynamics(nn.Module):
        def __init__(self, hidden=128):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
            self.register_buffer("scale", torch.tensor([0.4, 0.5]))
        def forward(self, s, u):
            x = torch.stack([s[..., 0].cos(), s[..., 0].sin(), s[..., 1] / 8, u.clamp(-UMAX, UMAX) / UMAX], -1)
            return s + self.net(x) * self.scale

    def fit(S, U, S2, steps=2500, seed=0):
        torch.manual_seed(seed)
        s, u, s2 = S.reshape(-1, 2), U.reshape(-1), S2.reshape(-1, 2)
        m = Dynamics(); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(s), (512,))
            loss = (((m(s[i], u[i]) - s2[i]) / m.scale) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        return m.eval().requires_grad_(False)

    def dream(model, s0, U):
        s, out = s0, [s0]
        for t in range(U.shape[1]):
            s = model(s, U[:, t]); out.append(s)
        return torch.stack(out, 1)

    def imagine(s0, plans, model):
        s, total = s0.expand(len(plans), 2), torch.zeros(len(plans))
        for t in range(H):
            u = plans[:, t // HOLD].clamp(-UMAX, UMAX); s = model(s, u); total += cost(s, u)
        return total

    def cem(f, dim=10, samples=200, elites=20, iters=4, mean=None, std=1.5):
        mean = torch.zeros(dim) if mean is None else mean
        sd = torch.full((dim,), std)
        for _ in range(iters):
            x = (mean + sd * torch.randn(samples, dim)).clamp(-UMAX, UMAX)
            best = x[f(x).argsort()[:elites]]; mean, sd = best.mean(0), best.std(0)
        return mean

    @torch.no_grad()
    def swing_up(model, T=180, seed=0):
        torch.manual_seed(seed)
        s, mean, path, us = DOWN, None, [DOWN], []
        for t in range(T):
            if t % HOLD == 0:
                warm = None if mean is None else torch.cat([mean[1:], torch.zeros(1)])
                mean = cem(lambda x: imagine(s, x, model), mean=warm)
            us.append(mean[0]); s = real(s, mean[0]); path.append(s)
        return torch.stack(path), torch.stack(us)

    deg = lambda S: torch.arccos(torch.cos(S[..., 0])) * 180 / math.pi       # degrees from upright
    def final(S): return deg(S[-40:]).mean().item()

    # ---- the notebook's cells, in order
    S, U, S2 = collect(200, 50, anywhere)
    model = fit(S, U, S2)
    Sv, Uv, S2v = collect(50, 100, anywhere)
    err = (model(Sv, Uv) - S2v).abs().mean((0, 1))
    print(f"one step ahead: angle {err[0] * 180 / math.pi:.3f} degrees  (the lecture says 0.009)")
    imagined, actual = dream(model, Sv[:, 0], Uv[:, :80]), dream(real, Sv[:, 0], Uv[:, :80])
    gap = (imagined - actual)[..., 0].abs() * 180 / math.pi
    print(f"after 80 steps {gap[:, 80].mean():.2f} degrees  (the lecture says 0.80)")
    good, _ = swing_up(model)
    print(f"data from anywhere: last 2 seconds {final(good):.1f} degrees from upright  (the lecture says 0.9)")

    lazy_data = collect(40, 16, hanging)
    lazy = fit(*lazy_data)
    bad, bad_u = swing_up(lazy)
    print(f"hanging only: closest {deg(bad).min():.0f} degrees, last 2 s {final(bad):.1f} degrees  (the lecture says 1 and 65.1)")

    Sd, Ud, Sn = [x.reshape(-1, *x.shape[2:]) for x in lazy_data]
    n0 = len(Sd)
    Sd, Ud, Sn = torch.cat([Sd, bad[:-1]]), torch.cat([Ud, bad_u]), torch.cat([Sn, bad[1:]])     # record the failed attempt
    refit = fit(Sd, Ud, Sn, steps=1500)
    fixed, fixed_u = swing_up(refit, seed=1)
    print(f"round 1: {len(Sd)} transitions, ends {final(fixed):.1f} degrees from upright  (the lecture says 820 and 0.7)")

    # ---- along each attempt, at every tick: where the model had predicted, K ticks earlier, that the arm would be
    #      now. The model starts from the real state K ticks back and is given the torques that were really applied.
    K = 12                                                            # 0.6 seconds

    @torch.no_grad()
    def predicted(model, path, us):
        T = len(us)
        roll, s = [path[:T + 1 - K]], path[:T + 1 - K]
        for k in range(K):
            s = model(s, us[k:k + len(s)]); roll.append(s)
        roll = torch.stack(roll, 1)                                   # roll[o, k]: from the real state at tick o, k ticks on
        return torch.stack([roll[max(t - K, 0), t - max(t - K, 0)] for t in range(T + 1)])

    assert torch.allclose(predicted(real, bad, bad_u), bad, atol=1e-4)      # with the real world as the model the gap is zero
    pred = {"bad": predicted(lazy, bad, bad_u), "fixed": predicted(refit, fixed, fixed_u), "bad_refit": predicted(refit, bad, bad_u)}
    off = lambda name, path: (pred[name] - path)[:, 0].abs() * 180 / math.pi
    for name, path, who in [("bad", bad, "640 transitions, its own attempt"), ("bad_refit", bad, "820 transitions, the failed attempt"),
                            ("fixed", fixed, "820 transitions, its own attempt")]:
        g = off(name, path)
        print(f"predicted 0.6 s earlier, {who}: off by {g[:100].mean():.1f} degrees on average in the first 5 s, "
              f"{g[100:].mean():.1f} after, {g.max():.0f} at worst (tick {g.argmax()})")
    save("s03", lazy_states=lazy_data[0].reshape(-1, 2), bad=bad, fixed=fixed, pred_bad=pred["bad"], pred_fixed=pred["fixed"],
         pred_bad_refit=pred["bad_refit"], n_lazy=n0, n_refit=len(Sd), end_bad=final(bad), end_fixed=final(fixed), dt=DT,
         runs=lazy_data[0].shape[0], ahead=K)
