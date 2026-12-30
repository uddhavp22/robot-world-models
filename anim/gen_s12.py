"""Data for s12_judge.py: one table from notebook 12 where LeWM's choice saves the first VLA.

Reruns the notebook's own cells: train the judge (seed 0), run "first VLA" and
"first VLA + LeWM" on its 200 tables (each after torch.manual_seed(0)), and take
one of the four tables the notebook plays in its animation, the ones the VLA
alone misses and the VLA with LeWM choosing gets. `both` is the notebook's
function with one addition: for the tables we keep, it writes down the 32
proposals, what LeWM imagined for each, and the judge's verdicts.

The imagined tables are read out of the imagined z with the notebook's
straight-line reader (its cup section), so they can be drawn.
"""
import torch
import torch.nn as nn

from make_data import save
from wm import world
from wm.nets import LeWM, TinyVLA
from wm.train import HELD_OUT, _sentences, load, lr_at, run_vla, success

CASE = 0          # which of the notebook's four saved tables the clip shows


def make():
    dev = world.device()
    dreamer, _ = load("lewm3", LeWM())
    first, _ = load("vla_first_try", TinyVLA(len(world.WORDS)))          # the one that froze, notebook 11

    # ---- notebook cell 3: the judge
    class Judge(nn.Module):
        def __init__(self, h=256):
            super().__init__()
            self.words, self.pos = nn.Embedding(len(world.WORDS), 64, padding_idx=0), nn.Parameter(torch.randn(8, 64) * 0.02)
            self.text = nn.Sequential(nn.Linear(512, h), nn.SiLU(), nn.Linear(h, h))
            self.net = nn.Sequential(nn.Linear(64 + h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

        def forward(self, z, words):
            return self.net(torch.cat([z, self.text((self.words(words) + self.pos).flatten(-2))], -1))[..., 0]

    shown = [k for k in range(15) if k not in HELD_OUT]
    D = world.demos(6000, T=64, seed=50, noise=0.4, tasks=shown)
    left = (D["length"][:, None] - 4 - torch.arange(65)).clamp_min(0)
    with torch.no_grad():
        Z = torch.cat([dreamer.encode(world.render(x.to(dev))) for x in D["states"].split(40)])

    torch.manual_seed(0); judge = Judge().to(dev); opt = torch.optim.AdamW(judge.parameters(), 1e-3); table = _sentences()
    for i in range(3000):
        for g in opt.param_groups:
            g["lr"] = lr_at(i, 3000, 1e-3)
        n, t = torch.randint(len(Z), (512,)), torch.randint(65, (512,))
        z = Z[n.to(dev), t.to(dev)]; w = table[D["task"][n], torch.randint(5, (512,))].to(dev)
        loss = nn.functional.smooth_l1_loss(judge(z + 0.05 * torch.randn_like(z), w), left[n, t].to(dev) / 10)
        opt.zero_grad(); loss.backward(); opt.step()
    judge.eval().requires_grad_(False)

    # ---- notebook cell 11: the straight-line reader, z -> all 8 positions
    with torch.no_grad():
        flat = Z.reshape(-1, 64)[::7]; pos = D["states"].reshape(-1, 8)[::7]
        reader = torch.linalg.lstsq(torch.cat([flat, torch.ones(len(flat), 1, device=dev)], 1).cpu(), pos).solution.to(dev)
    read = lambda z: z @ reader[:64] + reader[64]

    # ---- notebook cell 5
    def verdict(z, words, N):
        H = z.shape[1] - 1
        v = judge(z[:, 1:], words.repeat_interleave(N, 0)[:, None].expand(-1, H, -1)).mean(1)
        return v.reshape(-1, N)

    def reflex(s, words, steps=80, policy=first):
        return run_vla(policy, s, words, steps=steps, execute=10)

    @torch.no_grad()
    def both(s, words, steps=80, N=32, policy=first, keep=(), log=None):
        B, path = len(s), [s]
        for _ in range(steps // 10):
            img = world.render(s); ctx, mask = policy.prefix(img, words, s[:, :2] * 2 - 1)
            prefix = (ctx.repeat_interleave(N, 0), mask.repeat_interleave(N, 0))
            x = torch.randn(B * N, 16, 2, device=dev)
            for i in range(10):
                x = x + policy.velocity(x, torch.full((B * N,), i / 10, device=dev), prefix) / 10
            x = x[:, :15]
            x = x.clamp(-1, 1)
            z = dreamer.imagine(dreamer.encode(img).repeat_interleave(N, 0), x.reshape(B * N, 3, 10))
            v = verdict(z, words, N)
            best = v.argmin(1)
            a = x.reshape(B, N, 15, 2)[torch.arange(B, device=dev), best]
            if log is not None:                                           # the one addition: keep what was thrown away
                rows = torch.as_tensor(keep, device=dev)
                xs = x.reshape(B, N, 15, 2)[rows]
                real = world.rollout(s[rows].repeat_interleave(N, 0), xs.reshape(-1, 15, 2)).reshape(len(rows), N, 16, -1)
                log.append(dict(state=s[rows].cpu(), proposals=xs.cpu(), steps_left=(10 * v[rows]).cpu(), best=best[rows].cpu(),
                                imagined=read(z).reshape(B, N, 4, -1)[rows].cpu(), real=real.cpu()))
            new = world.rollout(s, a[:, :10]); path += list(new[:, 1:].unbind(1)); s = path[-1]
        return torch.stack(path, 1)

    def exam(tasks, n=150, seed=3):
        g = torch.Generator().manual_seed(seed); tk = torch.tensor(list(tasks))[torch.randint(len(tasks), (n,), generator=g)]
        return world.reset(n, 3, seed=seed).to(dev), table[tk, 0].to(dev), tk

    s, w, tk = exam(shown, n=200)
    torch.manual_seed(0); alone = reflex(s, w)
    torch.manual_seed(0); chosen = both(s, w)
    ok_alone, ok_chosen = success(alone, tk).cpu(), success(chosen, tk).cpu()

    # ---- notebook cell 7: the tables LeWM saved
    saved = (~ok_alone & ok_chosen).nonzero()[:, 0][:4]
    log = []
    torch.manual_seed(0); again = both(s, w, keep=saved.tolist(), log=log)
    assert torch.equal(again, chosen), "keeping the log changed the run"

    print(f"first VLA {ok_alone.float().mean():.0%}, first VLA + LeWM {ok_chosen.float().mean():.0%}   (the lecture says 72% and 81%)")
    print("instructions:", [world.sentence(int(tk[j])) for j in saved],
          "  (the notebook prints: push the red block up, push the green block down, push the green block right, push the blue block up)")
    for c, j in enumerate(saved.tolist()):
        task = int(tk[j]); col = task // 4; d = task % 4
        axis, sign = (0, -1) if d == 0 else (0, 1) if d == 1 else (1, 1) if d == 2 else (1, -1)
        line = world.EDGE if sign < 0 else 1 - world.EDGE
        b_alone = alone[j, :, 2 + 2 * col + axis].cpu(); b_chosen = chosen[j, :, 2 + 2 * col + axis].cpu()
        done_c = world.done(chosen[j].cpu(), torch.full((81,), task)).float().argmax().item()
        print(f"case {c}: table {j}, '{world.sentence(task)}', line at {line:.2f}; alone ends at {b_alone[-1]:.3f} (short by {sign * (line - b_alone[-1]):+.3f}), "
              f"chosen ends at {b_chosen[-1]:.3f}, done at step {done_c}")
        for k, L in enumerate(log):
            v = L["steps_left"][c]; b = int(L["best"][c]); x = L["proposals"][c]
            travel = (x[:, :10].sum(1) * world.SPEED).norm(dim=-1)
            print(f"   decision {k + 1}: block {chosen[j, 10 * k, 2 + 2 * col + axis].item():.3f}  steps left min {v.min():5.1f} median {v.median():5.1f} max {v.max():5.1f}"
                  f"  best #{b + 1}; proposal 1 scores {v[0]:5.1f};  gripper travel in 10 steps: chosen {travel[b]:.2f}, median {travel.median():.2f}, min {travel.min():.2f}")

    j = int(saved[CASE]); task = int(tk[j])
    way = list(world.DIRECTIONS.values())[task % 4]                       # the direction of the push, as (x, y)
    axis = 0 if way[0] else 1
    save("s12", alone=alone[j].cpu(), chosen=chosen[j].cpu(), sentence=world.sentence(task), block=task // 4, axis=axis,
         sign=way[axis], line=world.EDGE if way[axis] < 0 else 1 - world.EDGE, speed=world.SPEED, r_agent=world.R_AGENT,
         states=torch.stack([L["state"][CASE] for L in log]), proposals=torch.stack([L["proposals"][CASE] for L in log]),
         steps_left=torch.stack([L["steps_left"][CASE] for L in log]), best=torch.stack([L["best"][CASE] for L in log]),
         imagined=torch.stack([L["imagined"][CASE] for L in log]), real=torch.stack([L["real"][CASE] for L in log]),
         rates=[ok_alone.float().mean().item(), ok_chosen.float().mean().item()])
    print(f"kept case {CASE}: '{world.sentence(task)}'")
