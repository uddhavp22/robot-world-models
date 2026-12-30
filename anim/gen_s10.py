"""Data for s10_flow.py: the one-number example from notebook 10 (the answers are -1 and +1).

The notebook does not train a network in the one-number case. It works the
average velocity out by hand (`v_exact`) and floats 60 noise points along it,
so that is what the clip draws: the notebook's 60 training lines (seed 2), its
formula for the current, and its 60 floating points (seed 0).
"""
import torch

from make_data import save

PLACE_X, PLACE_T, WINDOW = 0.5, 0.5, 0.12      # the place the lecture works through, and how close a line has to pass


def make():
    # ---- notebook cell 3: 60 training lines, random noise joined to random data
    torch.manual_seed(2); n = 60
    eps, a = torch.randn(n), (torch.randint(2, (n,)) * 2.0 - 1)

    # ---- more lines of the same kind, to find the ones that pass through x = 0.5 at time 0.5
    big_eps, big_a = torch.randn(400_000), (torch.randint(2, (400_000,)) * 2.0 - 1)
    x_half = (1 - PLACE_T) * big_eps + PLACE_T * big_a
    through = (x_half - PLACE_X).abs() < WINDOW
    t_eps, t_a = big_eps[through], big_a[through]
    share_up = (t_a > 0).float().mean().item()
    mean_velocity = (t_a - t_eps).mean().item()

    # ---- notebook cell 5: the current, and 60 points floating in it
    def v_exact(x, t):
        return (torch.tanh(t * x / (1 - t) ** 2) - x) / (1 - t)

    def float_along(v, x, steps):
        """Euler: look at the current, take a small step, repeat."""
        path = [x]
        for i in range(steps):
            x = x + v(x, torch.full_like(x[..., :1] if x.dim() > 1 else x, i / steps)) / steps
            path.append(x)
        return torch.stack(path)

    torch.manual_seed(0); p = float_along(v_exact, torch.randn(60), 100)

    # the current on a grid that has the lecture's place (0.5, 0.5) on it
    gt, gx = torch.meshgrid(torch.arange(14) / 16.0, torch.linspace(-2.5, 2.5, 11), indexing="ij")
    gv = v_exact(gx, gt)
    here = v_exact(torch.tensor(PLACE_X), torch.tensor(PLACE_T)).item()
    exact_share = (1 + torch.tanh(torch.tensor(PLACE_T * PLACE_X / (1 - PLACE_T) ** 2)).item()) / 2

    save("s10", eps=eps, a=a, through_eps=t_eps[:50], through_a=t_a[:50], share_up=exact_share, v_here=here,
         float=p, grid_t=gt, grid_x=gx, grid_v=gv, place=[PLACE_T, PLACE_X])
    print(f"landed at -1: {(p[-1] < 0).float().mean():.0%}, at +1: {(p[-1] > 0).float().mean():.0%}, "
          f"furthest from either: {(p[-1].abs() - 1).abs().max():.3f}   (the notebook prints 45%, 55%, 0.000)")
    print(f"lines through x = 0.5 at time 0.5: formula says {exact_share:.0%} go up and the average velocity is {here:+.2f} "
          f"(the lecture says about 88% and 0.52)")
    print(f"  sampled, within {WINDOW} of the place: {int(through.sum())} of 400000 lines, {share_up:.1%} go up, "
          f"average velocity {mean_velocity:+.3f}; of the 50 drawn, {int((t_a[:50] > 0).sum())} go up")
    print(f"noise range, training lines: {eps.min():+.2f} to {eps.max():+.2f}; floating points: {p[0].min():+.2f} to {p[0].max():+.2f}")
    k = int(((a < 0) & ((eps - 0.5).abs() < 0.6)).nonzero()[0])
    print("training line 0:", eps[0].item(), a[0].item(), " first line near the lecture's example (0.5 -> -1):", k, eps[k].item())
