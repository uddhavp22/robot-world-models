"""Data for s05_sigreg.py: the three batches of 256 numbers from notebook 05, and what the notebook says about them."""
import torch

from make_data import save


def make():
    # ---- notebook 05, cell by cell (same seed, same order of draws)
    torch.manual_seed(0)
    N = 256
    bell = torch.randn(N)
    clumps = torch.cat([torch.randn(N // 2) * 0.2 - 1, torch.randn(N // 2) * 0.2 + 1]); clumps = (clumps - clumps.mean()) / clumps.std()
    tiny = torch.randn(N) * 0.05
    batches = {"bell": bell, "two clumps": clumps, "collapsed": tiny}

    t = 1.5                                                            # the speed of the lecture's circle figure
    average = torch.stack([torch.stack([torch.cos(t * h).mean(), torch.sin(t * h).mean()]) for h in batches.values()])

    T_GRID = torch.linspace(0, 3, 17); DT = T_GRID[1] - T_GRID[0]
    WEIGHT = torch.full((17,), 2 * DT.item()); WEIGHT[0] = WEIGHT[-1] = DT      # trapezoid rule, doubled
    PHI = torch.exp(-T_GRID ** 2 / 2)

    def epps_pulley(h):
        angle = h[..., None] * T_GRID.to(h)
        across, up = torch.cos(angle).mean(0), torch.sin(angle).mean(0)
        gap = (across - PHI.to(h)) ** 2 + up ** 2
        return (gap * (WEIGHT * PHI).to(h)).sum(-1) * len(h)

    score = torch.stack([epps_pulley(h) for h in batches.values()])

    print("average arrow at t = 1.5 (the lecture: bell (+0.38, +0.03), two clumps (+0.10, -0.01), collapsed (+1.00, +0.00)):",
          ", ".join(f"({a:+.2f}, {b:+.2f})" for a, b in average.tolist()))
    print("Epps-Pulley (the lecture: 0.99, 19.31, 101.84):", ", ".join(f"{s:.2f}" for s in score.tolist()))
    save("s05", batches=torch.stack(list(batches.values())), average=average, score=score, t=t,
         t_grid=T_GRID, weight=WEIGHT, phi=PHI)
