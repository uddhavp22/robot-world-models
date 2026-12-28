"""Planning by search: the cross-entropy method (notebook 02) and goal-reaching loops (07)."""
import torch
from . import world

SKIP = 5      # one model step = 5 table steps, so one "action block" = 10 numbers


@torch.no_grad()
def cem(cost, dim, B=1, samples=300, elites=30, iters=10, init=None, dev="cpu", limit=1.0, std=1.0, min_std=0.0, log=None):
    """Minimise cost over vectors in [-limit, limit]^dim, for B problems at once.

    cost: (B, samples, dim) -> (B, samples). Returns the mean after the last round, (B, dim).
    """
    mean = torch.zeros(B, dim, device=dev) if init is None else init.clone()
    sd = torch.full_like(mean, std)
    for _ in range(iters):
        x = mean[:, None] + sd[:, None] * torch.randn(B, samples, dim, device=dev)
        x[:, 0] = mean                                             # always re-test the current mean
        x = x.clamp(-limit, limit)
        c = cost(x)
        top = c.topk(elites, dim=1, largest=False).indices
        best = torch.gather(x, 1, top[..., None].expand(-1, -1, dim))
        if log is not None:
            log.append(dict(x=x.cpu(), cost=c.cpu(), best=best.cpu()))
        mean, sd = best.mean(1), best.std(1).clamp_min(min_std)
    return mean


def blocks_of(actions):
    """(B, T, 2) -> (B, T // SKIP, 2 * SKIP)"""
    return actions.reshape(len(actions), -1, SKIP * actions.shape[-1])


def latent_cost(model, z0, zg, H):
    """Cost of a candidate plan = squared distance between imagined end and goal, in latent space."""
    def cost(x):
        B, S, _ = x.shape
        z = model.imagine(z0[:, None].expand(-1, S, -1).reshape(B * S, -1), x.reshape(B * S, H, -1))[:, -1]
        return ((z.reshape(B, S, -1) - zg[:, None]) ** 2).sum(-1)
    return cost


def oracle_cost(s0, sg, H):
    """Same thing, cheating: roll out the true physics and compare true block/gripper positions."""
    def cost(x):
        B, S, _ = x.shape
        s = world.rollout(s0[:, None].expand(-1, S, -1).reshape(B * S, -1), x.reshape(B * S, H * SKIP, 2))[:, -1]
        return ((s.reshape(B, S, -1) - sg[:, None]) ** 2).sum(-1)
    return cost


@torch.no_grad()
def reach(s0, sg, model=None, horizons=(5, 5), execute=None, mode="lewm", **kw):
    """Drive the table from s0 towards the goal picture render(sg). Returns every state visited.

    horizons: how many action blocks to look ahead, at each replan.
    execute:  how many blocks to play before replanning. None plays the whole plan.
    """
    dev = s0.device
    s, path, warm = s0, [s0], None
    zg = model.encode(world.render(sg)) if mode == "lewm" else None
    for H in horizons:
        n = H * SKIP * 2
        run = execute or H
        if mode == "random":
            plan = torch.randn(len(s), n, device=dev).clamp(-1, 1)
        else:
            cost = latent_cost(model, model.encode(world.render(s)), zg, H) if mode == "lewm" else oracle_cost(s, sg, H)
            plan = cem(cost, n, B=len(s), dev=dev, init=None if warm is None else fit_length(warm, n), **kw)
        states = world.rollout(s, plan[:, :run * SKIP * 2].reshape(len(s), -1, 2))
        path += list(states[:, 1:].unbind(1))
        s = path[-1]
        warm = plan[:, run * SKIP * 2:] if run < H else None          # reuse the unplayed tail as a first guess
    return torch.stack(path, 1)


def fit_length(x, n):
    """Cut or zero-pad a plan to n numbers."""
    return x[:, :n] if x.shape[1] >= n else torch.cat([x, torch.zeros(len(x), n - x.shape[1], device=x.device)], 1)


def goal_pairs(n, seed=1, K=1, ahead=25, min_move=0.08):
    """Held-out start/goal pairs: the goal is where play ended up `ahead` steps later, with the block moved."""
    S, _ = world.play_data(n * 12, T=60, K=K, seed=10_000 + seed)
    s0, sg = S[:, 10], S[:, 10 + ahead]
    keep = (sg[:, 2:4] - s0[:, 2:4]).norm(dim=-1) > min_move
    return s0[keep][:n], sg[keep][:n]


def block_error(path, sg):
    """Distance from block 0 to its goal at every time step, in table widths."""
    return (path[..., 2:4] - sg[:, None, 2:4]).norm(dim=-1)
