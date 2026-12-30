"""Data for s09_imitation.py: notebook 09's policy cloned from 10 recordings, one of its runs that fails,
and the second of the notebook's six DAgger tries, which starts from that same policy."""
import numpy as np
import torch
import torch.nn as nn

from make_data import save


def make():
    from wm import world

    torch.set_num_threads(4)
    RIGHT = torch.tensor([[1.0, 0.0]])
    finished = lambda s: s[:, 2] > 1 - world.EDGE

    def expert(s):                                                  # notebook 09, first code cell
        n = len(s)
        a = world.push_expert(s, torch.zeros(n, dtype=torch.long), RIGHT.expand(n, -1), torch.ones(n))
        return torch.where(finished(s)[:, None], torch.zeros_like(a), a)

    def record(n, seed, policy=expert, T=60):
        s = world.reset(n, 1, seed=seed); S, A = [], []
        for t in range(T):
            S.append(s); A.append(expert(s)); s = world.step(s, policy(s))
        return torch.stack(S, 1), torch.stack(A, 1)

    def clone(S, A, chunk=1, steps=2500, seed=0):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(4, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2 * chunk))
        opt = torch.optim.Adam(net.parameters(), 1e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        padded = torch.cat([A, torch.zeros(len(A), chunk, 2)], 1)
        for _ in range(steps):
            i, t = torch.randint(len(S), (256,)), torch.randint(S.shape[1], (256,))
            target = padded[i[:, None], t[:, None] + torch.arange(chunk)].reshape(256, -1)
            loss = ((net(S[i, t] * 4 - 2) - target) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval().requires_grad_(False)
        return lambda s: net(s * 4 - 2)

    def test(policy, n=400, T=80, seed=777):
        s = world.reset(n, 1, seed=seed); path = [s]
        for _ in range(T): s = world.step(s, policy(s)); path.append(s)
        path = torch.stack(path, 1)
        return path, (path[..., 2] > 1 - world.EDGE).any(1)

    def nearest(path, S):
        """For every state of every run: the distance to the nearest recorded state, and that state."""
        flat = S.reshape(-1, 4)
        d, j = torch.cdist(path.reshape(-1, 4), flat).min(1)
        return d.reshape(path.shape[:2]), flat[j].reshape(path.shape)

    # ---- "Why can a good copy still fail?": the policy cloned from 10 recordings
    demo_S, demo_A = record(10, seed=1)
    pi = clone(demo_S, demo_A, seed=1)
    path, ok = test(pi)
    near, near_state = nearest(path, demo_S)

    # ---- DAgger, the notebook's six tries. Try number 1 starts from the same 10 recordings and the same policy.
    tries = []
    for seed in range(6):
        S0, A0 = record(10, seed=seed); first = clone(S0, A0, seed=seed)
        S1, A1 = record(10, seed=100 + seed)
        S2, A2 = record(10, seed=100 + seed, policy=first)
        plain = clone(torch.cat([S0, S1]), torch.cat([A0, A1]), seed=seed)
        student = clone(torch.cat([S0, S2]), torch.cat([A0, A2]), seed=seed)
        p_path, p_ok = test(plain); d_path, d_ok = test(student)
        tries.append((p_ok.float().mean().item(), d_ok.float().mean().item()))
        if seed == 1:
            assert torch.equal(S0, demo_S)
            drive_S, drive_A, path2, ok2, retrained = S2, A2, d_path, d_ok, student
            both = torch.cat([S0, S2])
    near2, near_state2 = nearest(path2, both)

    # ---- the run to show: a failure of the kind the lecture describes (the gripper goes to the top edge and stays
    #      there, never touching the block), that the retrained policy gets right from the same start
    moved = (path[:, -1, 2:] - path[:, 0, 2:]).norm(dim=-1)
    fails = [int(k) for k in torch.nonzero(~ok & ok2 & (moved < 1e-4) & (path[:, -1, 1] > 0.9))[:, 0]]
    typical = near[~ok].mean(0)
    k = min(fails, key=lambda q: float((near[q] - typical).abs().mean()))       # the one closest to the red curve

    save("s09", demos=demo_S, demo_act=demo_A[0], path=path[k], act=pi(path[k]), act_expert=expert(path[k]), near=near[k],
         near_state=near_state[k], drive=drive_S, drive_act=drive_A,
         drive_ok=(drive_S[..., 2] > 1 - world.EDGE).any(1),
         path2=path2[k], act2=retrained(path2[k]), act_expert2=expert(path2[k]), near2=near2[k], near_state2=near_state2[k],
         near_ok=near[ok].mean(0), near_fail=near[~ok].mean(0),
         rate=np.array([ok.float().mean().item(), ok2.float().mean().item()]))

    print(f"check: the policy cloned from 10 recordings succeeds {ok.float().mean():.0%} (the notebook prints 86%)")
    print("check: tries", [f"{p:.0%} vs {d:.0%}" for p, d in tries],
          "(the notebook prints 89% vs 100%, 98% vs 99%, 100% vs 98%, 97% vs 99%, 91% vs 92%, 94% vs 89%)")
    print(f"check: averages {np.mean([p for p, _ in tries]):.0%} plain, {np.mean([d for _, d in tries]):.0%} DAgger "
          f"(the lecture says 95% and 96%)")
    print(f"check: distance to the nearest recorded state, runs that succeed {near[ok].mean(0)[0]:.2f} -> "
          f"{near[ok].mean(0)[-1]:.2f}, runs that fail {near[~ok].mean(0)[0]:.2f} -> {near[~ok].mean(0)[-1]:.2f} "
          f"(the figure shows about 0.22 -> 0.04 and 0.24 -> 0.36)")
    print(f"run {k} of the 400 test runs ({len(fails)} candidates): distance {near[k, 0]:.3f} -> {near[k, -1]:.3f}; "
          f"retrained {near2[k, 0]:.3f} -> {near2[k, -1]:.3f}; "
          f"student-driven recordings that reach the wall: {int((drive_S[..., 2] > 1 - world.EDGE).any(1).sum())} of 10")
    print("start", [round(float(v), 3) for v in path[k, 0]], "end", [round(float(v), 3) for v in path[k, -1]],
          "end retrained", [round(float(v), 3) for v in path2[k, -1]])
