"""Training loops. Run from the project folder:

    uv run python -m wm.train lewm       # one block, used in notebooks 06-08
    uv run python -m wm.train lewm3      # three blocks, used in notebook 12
    uv run python -m wm.train vla        # used in notebooks 11-12

Pixels are rendered on the fly from stored states, so nothing big is written to disk.
"""
import math
import sys
import time
from pathlib import Path
import torch
from . import world
from .nets import LeWM, SIGReg, TinyVLA, Decoder, count
from .plan import SKIP

CKPT = Path(__file__).resolve().parent.parent / "checkpoints"


HELD_OUT = (6, 8)        # "green up" and "blue left": never demonstrated, so notebook 11 can test them


def lr_at(i, steps, peak, warm=200):
    return peak * min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / steps)) + 1e-6


def lewm_batch(S, A, B, dev, frames=4):
    """Random sub-trajectories: 4 frames, 5 steps apart, and the action blocks between them."""
    n = torch.randint(len(S), (B,))
    t0 = torch.randint(S.shape[1] - (frames - 1) * SKIP, (B,))
    ti = t0[:, None] + torch.arange(frames) * SKIP
    ai = t0[:, None] + torch.arange((frames - 1) * SKIP)
    s = S[n[:, None], ti].to(dev)
    a = A[n[:, None], ai].reshape(B, frames - 1, -1).to(dev)
    return s, a


def train_lewm(S, A, steps=4000, batch=128, lam=0.09, peak=5e-4, dev=None, model=None, log_every=100, verbose=True, **kw):
    dev = dev or world.device()
    model = (model or LeWM(**kw)).to(dev).train()
    sig = SIGReg().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.05)
    hist, t0 = [], time.time()
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(i, steps, peak)
        s, a = lewm_batch(S, A, batch, dev)
        z = model.encode(world.render(s))                          # (B, 4, latent)
        pred = model.predict(z[:, :-1], a)                         # guesses for frames 2, 3, 4
        l_pred = (pred - z[:, 1:]).pow(2).mean()
        l_sig = sig(z.transpose(0, 1))                             # each time step is its own batch
        loss = l_pred + lam * l_sig
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i % log_every == 0 or i == steps - 1:
            hist.append((i, l_pred.item(), l_sig.item()))
            if verbose:
                print(f"step {i:5d}  predict {l_pred.item():.4f}  sigreg {l_sig.item():6.2f}  {time.time() - t0:5.0f}s", flush=True)
    return model.eval(), hist


def train_decoder(model, S, steps=1500, batch=128, dev=None, verbose=False):
    dev = dev or world.device()
    dec = Decoder(model.proj[0].out_features).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3)
    flat = S.reshape(-1, S.shape[-1])
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(i, steps, 1e-3)
        img = world.render(flat[torch.randint(len(flat), (batch,))].to(dev))
        with torch.no_grad():
            z = model.encode(img)
        loss = ((dec(z) - img) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and i % 250 == 0:
            print("decoder", i, round(loss.item(), 5), flush=True)
    return dec.eval()


def vla_batch(D, B, dev, chunk=16):
    """Random moments from the demos: picture, sentence, gripper position, next `chunk` actions."""
    n = torch.randint(len(D["states"]), (B,))
    last = (D["length"][n] - 1).clamp(max=D["actions"].shape[1] - chunk)     # skip the idle tail of each recording
    t = (torch.rand(B) * (last + 1)).long()
    s = D["states"][n, t].to(dev)
    a = D["actions"][n[:, None], t[:, None] + torch.arange(chunk)].to(dev)
    variant = torch.randint(5, (B,))
    words = _sentences()[D["task"][n], variant].to(dev)
    return world.render(s), words, s[:, :2] * 2 - 1, a


_table = None


def _sentences():
    global _table
    if _table is None:
        _table = torch.stack([torch.stack([world.tokenize(world.sentence(k, v)) for v in range(5)]) for k in range(len(world.TASKS))])
    return _table


def train_vla(D, steps=6000, batch=256, peak=5e-4, dev=None, log_every=100, verbose=True, **kw):
    dev = dev or world.device()
    model = TinyVLA(len(world.WORDS), **kw).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    hist, t0 = [], time.time()
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(i, steps, peak)
        loss = model.loss(*vla_batch(D, batch, dev, model.chunk))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():                                      # averaged weights act more smoothly
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 0.005 if i > 500 else 0.05)
        if i % log_every == 0 or i == steps - 1:
            hist.append((i, loss.item()))
            if verbose:
                print(f"step {i:5d}  flow loss {loss.item():.4f}  {time.time() - t0:5.0f}s", flush=True)
    model.load_state_dict(ema)
    return model.eval(), hist


@torch.no_grad()
def run_vla(model, s, words, steps=80, execute=8, act=None):
    """Closed loop: look, predict a chunk, run the first `execute` actions, look again."""
    path = [s]
    for _ in range(steps // execute):
        a = (act or model.act)(world.render(s), words, s[:, :2] * 2 - 1)
        for j in range(execute):
            s = world.step(s, a[:, j])
            path.append(s)
    return torch.stack(path, 1)


def success(path, task):
    """Finished at any time during the run."""
    B, T, S = path.shape
    return world.done(path.reshape(B * T, S), task.repeat_interleave(T)).reshape(B, T).any(1)


def save(name, model, hist=None, **extra):
    CKPT.mkdir(exist_ok=True)
    torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, hist=hist, **extra), CKPT / f"{name}.pt")


def load(name, model, dev=None):
    """Load weights into `model`; returns (model in eval mode, training history)."""
    d = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(d["model"])
    return model.to(dev or world.device()).eval(), d["hist"]


if __name__ == "__main__":
    what = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else None
    torch.manual_seed(0)
    if what in ("lewm", "lewm3"):
        K = 3 if what == "lewm3" else 1
        S, A = world.play_data(6000, T=60, K=K, seed=0)
        m = LeWM()
        print(f"{what}: {count(m) / 1e6:.2f}M parameters, {len(S)} play episodes")
        m, h = train_lewm(S, A, steps=steps or (9000 if K == 3 else 8000), model=m)
        save(what, m, h)
        save(what + "_decoder", train_decoder(m, S, verbose=True))
    elif what == "vla":
        D = world.demos(8000, T=64, seed=0, tasks=[k for k in range(len(world.TASKS)) if k not in HELD_OUT])
        m, h = train_vla(D, steps=steps or 8000)
        save("vla", m, h)
