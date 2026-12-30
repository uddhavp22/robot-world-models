"""Data for s07_latent_plan.py: the fourth task of notebook 07, planned by CEM with LeWM, round by round."""
import torch

from make_data import save


def make():
    from wm import world
    from wm.nets import LeWM
    from wm.plan import block_error, cem, goal_pairs, reach
    from wm.train import load

    dev = world.device()
    model, _ = load("lewm", LeWM())
    start, goal = [x.to(dev) for x in goal_pairs(100)]             # the notebook's 100 tasks
    H, k = 5, 3                                                    # 5 action blocks; the fourth task

    def make_cost(z0, zg, ends=None):
        def cost(plans):
            B, N, _ = plans.shape
            z = model.imagine(z0.repeat_interleave(N, 0), plans.reshape(B * N, H, 10))
            if ends is not None:
                ends.append(z.cpu())                               # (N, 6, 64): every imagined description
            return ((z[:, -1].reshape(B, N, -1) - zg[:, None]) ** 2).sum(-1)
        return cost

    log, imagined = [], []
    with torch.no_grad():
        z0, zg = model.encode(world.render(start[k:k + 1])), model.encode(world.render(goal[k:k + 1]))
        torch.manual_seed(0)
        plan = cem(make_cost(z0, zg, imagined), dim=50, samples=300, elites=30, iters=10, dev=dev, log=log)
        z_plan = model.imagine(z0, plan.reshape(1, H, 10))[0]      # (6, 64) what LeWM imagines for the chosen plan
        c_plan = ((z_plan[-1] - zg[0]) ** 2).sum()

        s0 = start[k:k + 1].cpu()
        x = torch.stack([r["x"][0] for r in log])                  # (10, 300, 50)
        cost = torch.stack([r["cost"][0] for r in log])            # (10, 300)
        elite = torch.zeros_like(cost, dtype=torch.bool)
        elite.scatter_(1, cost.topk(30, dim=1, largest=False).indices, True)
        # each candidate's actions played on the true table: where the gripper would go
        paths = world.rollout(s0.expand(3000, -1), x.reshape(3000, 25, 2))[..., :2].reshape(10, 300, 26, 2)

        real = world.rollout(start[k:k + 1], plan.reshape(1, 25, 2))[0]          # (26, 4) what really happens
        z_real = model.encode(world.render(real))                                # (26, 64)
        c_real = ((z_real - zg) ** 2).sum(-1)                                    # (26,) real distance to the goal, in z
        block_gap = (real[:, 2:4] - goal[k, 2:4]).norm(dim=-1)

        torch.manual_seed(0)
        solved = (block_error(reach(start, goal, model), goal)[:, -1] < 0.05).float().mean().item()

    save("s07", start=start[k].cpu(), goal=goal[k].cpu(), z0=z0[0].cpu(), zg=zg[0].cpu(),
         paths=paths, cost=cost, elite=elite, z_round1=imagined[0], z_end=torch.stack([z[:, -1] for z in imagined]),
         real=real.cpu(), z_real=z_real.cpu(), c_real=c_real.cpu(), block_gap=block_gap.cpu(),
         z_plan=z_plan.cpu(), c_plan=c_plan.cpu())
    best30 = [round(c.topk(30, largest=False).values.mean().item()) for c in cost]
    print("average of the best 30, per round (figure 07-02 falls from about 86 to about 32):", best30)
    print("round 1 scores run from", round(cost[0].min().item()), "to", round(cost[0].max().item()),
          "(the figure: about 75 to 200)")
    print(f"start {((z0 - zg) ** 2).sum().item():.1f}  imagined end {c_plan.item():.1f}  real end {c_real[-1].item():.1f}"
          f"  block {block_gap[0].item():.3f} -> {block_gap[-1].item():.3f} table widths from its goal")
    print(f"tasks solved with whole plans (the lecture says 70%): {solved:.0%}")
