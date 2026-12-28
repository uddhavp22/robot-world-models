"""The networks: a small ViT, LeWM (notebook 06) and TinyVLA (notebook 11).

The notebooks build these same classes step by step. This file is the finished version,
so later notebooks can import it.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- transformer parts
class Attention(nn.Module):
    """Multi-head attention. Self-attention by default, cross-attention if given a context."""

    def __init__(self, dim, heads=4, context_dim=None, dropout=0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim or dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, context=None, causal=False, mask=None):
        B, N, D = x.shape
        q = self.q(x)
        k, v = self.kv(x if context is None else context).chunk(2, -1)
        q, k, v = [t.reshape(B, -1, self.heads, D // self.heads).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, N, D))


def mlp(dim, hidden, out=None, dropout=0.0):
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out or dim))


class Block(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.ff = Attention(dim, heads), mlp(dim, 4 * dim)

    def forward(self, x, mask=None):
        x = x + self.attn(self.n1(x), mask=mask)
        return x + self.ff(self.n2(x))


class AdaBlock(nn.Module):
    """Transformer block steered by a conditioning vector c (AdaLN-zero)."""

    def __init__(self, dim, heads=4, dropout=0.0, context_dim=None):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn, self.ff = Attention(dim, heads, dropout=dropout), mlp(dim, 4 * dim, dropout=dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.cross = Attention(dim, heads, context_dim) if context_dim else None
        self.n3 = nn.LayerNorm(dim) if context_dim else None

    def forward(self, x, c, causal=False, context=None, context_mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, -1)
        x = x + gate1 * self.attn(self.n1(x) * (1 + scale1) + shift1, causal=causal)
        if self.cross is not None:
            x = x + self.cross(self.n3(x), context, mask=context_mask)
        return x + gate2 * self.ff(self.n2(x) * (1 + scale2) + shift2)


class ViT(nn.Module):
    """Image (B, 3, 64, 64) -> [CLS] + 16 patch tokens, (B, 17, dim).

    The picture is cut into a 4 x 4 grid of 16-pixel patches. Each patch is summarised in three
    small stages (4x4 pixels, then 2x2 of those, then 2x2 again), which locates objects more
    finely than one big linear map would.
    """
    TOKENS = 17

    def __init__(self, dim=128, depth=4, heads=4):
        super().__init__()
        self.patch = nn.Sequential(nn.Conv2d(3, dim // 2, 4, 4), nn.GELU(),
                                   nn.Conv2d(dim // 2, dim, 2, 2), nn.GELU(), nn.Conv2d(dim, dim, 2, 2))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, self.TOKENS, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, img):
        x = self.patch((img - 0.5) * 2).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


# ---------------------------------------------------------------- SIGReg
class SIGReg(nn.Module):
    """How far is a batch of vectors from a standard Gaussian cloud? (notebook 05)"""

    def __init__(self, n_proj=1024, knots=17, t_max=3.0):
        super().__init__()
        t = torch.linspace(0, t_max, knots)
        dt = t[1] - t[0]
        w = torch.full((knots,), 2 * dt.item())
        w[0] = w[-1] = dt.item()                      # trapezoid rule; x2 because the integrand is even
        self.n_proj = n_proj
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t ** 2 / 2))      # characteristic function of N(0, 1)
        self.register_buffer("w", w * torch.exp(-t ** 2 / 2))

    def forward(self, z):
        """z (..., B, D): the batch is the second-to-last axis. Leading axes are averaged."""
        u = torch.randn(z.shape[-1], self.n_proj, device=z.device)
        u = u / u.norm(dim=0, keepdim=True)                      # random directions
        x = (z @ u).unsqueeze(-1) * self.t                       # (..., B, M, knots)
        err = (x.cos().mean(-3) - self.phi) ** 2 + x.sin().mean(-3) ** 2
        return (err @ self.w).mean() * z.shape[-2]


# ---------------------------------------------------------------- LeWM
class LeWM(nn.Module):
    """LeWorldModel, scaled down: encoder, action-conditioned predictor, nothing else."""

    def __init__(self, latent=64, dim=128, enc_depth=4, pred_depth=3, heads=4,
                 action_dim=10, history=3, dropout=0.1):
        super().__init__()
        self.history = history
        self.vit = ViT(dim, enc_depth, heads)
        self.proj = nn.Sequential(nn.Linear(dim, latent), nn.BatchNorm1d(latent))
        self.act = nn.Sequential(nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.inp = nn.Linear(latent, dim)
        self.pos = nn.Parameter(torch.randn(1, history, dim) * 0.02)
        self.blocks = nn.ModuleList([AdaBlock(dim, heads, dropout) for _ in range(pred_depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, latent), nn.BatchNorm1d(latent))

    def encode(self, img):
        """(..., 3, 64, 64) -> (..., latent)"""
        lead = img.shape[:-3]
        z = self.proj(self.vit(img.reshape(-1, *img.shape[-3:]))[:, 0])
        return z.reshape(*lead, -1)

    def predict(self, z, a):
        """z (B, T, latent), a (B, T, action_dim), T <= history -> next latents (B, T, latent)"""
        B, T, D = z.shape
        x, c = self.inp(z) + self.pos[:, :T], self.act(a)
        for b in self.blocks:
            x = b(x, c, causal=True)
        return self.out(self.norm(x).reshape(B * T, -1)).reshape(B, T, D)

    def imagine(self, z0, actions):
        """Roll forward from one latent. z0 (B, latent), actions (B, H, action_dim) -> (B, H+1, latent)"""
        zs = [z0]
        for t in range(actions.shape[1]):
            lo = max(0, t + 1 - self.history)
            zs.append(self.predict(torch.stack(zs[lo:], 1), actions[:, lo:t + 1])[:, -1])
        return torch.stack(zs, 1)


# ---------------------------------------------------------------- pixels back out of latents (for looking only)
class Decoder(nn.Module):
    """latent -> image. Trained after the fact, on frozen latents, so that we can see them."""

    def __init__(self, latent=64, ch=128):
        super().__init__()
        self.ch = ch
        self.inp = nn.Linear(latent, ch * 8 * 8)
        up = lambda a, b: nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.net = nn.Sequential(up(ch, ch), up(ch, ch // 2), up(ch // 2, ch // 4), nn.Conv2d(ch // 4, 3, 3, padding=1))

    def forward(self, z):
        lead = z.shape[:-1]
        x = self.net(self.inp(z.reshape(-1, z.shape[-1])).reshape(-1, self.ch, 8, 8)).sigmoid()
        return x.reshape(*lead, *x.shape[1:])


# ---------------------------------------------------------------- VLA
def fourier(t, dim):
    """A number in [0, 1] -> a vector of sines and cosines, so the network can read it easily."""
    f = torch.exp(torch.linspace(0, math.log(1000), dim // 2, device=t.device))
    return torch.cat([(t[..., None] * f).sin(), (t[..., None] * f).cos()], -1)


class TinyVLA(nn.Module):
    """Image + sentence + gripper position -> a chunk of future actions, by flow matching.

    Same two-part layout as pi0 and SmolVLA: a prefix network reads the observation once,
    then a small action expert turns noise into actions while cross-attending to the prefix.
    """

    def __init__(self, vocab, dim=192, depth=4, act_depth=3, heads=6, chunk=16, action_dim=2, state_dim=2, max_words=8):
        super().__init__()
        self.chunk, self.action_dim, self.dim = chunk, action_dim, dim
        self.eyes = ViT(dim, 2, heads)
        self.words = nn.Embedding(vocab, dim, padding_idx=0)
        self.word_pos = nn.Parameter(torch.randn(1, max_words, dim) * 0.02)
        self.body = nn.Linear(state_dim, dim)
        self.fuse = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.fuse_norm = nn.LayerNorm(dim)
        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, chunk, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.expert = nn.ModuleList([AdaBlock(dim, heads, context_dim=dim) for _ in range(act_depth)])
        self.act_out = nn.Linear(dim, action_dim)

    def prefix(self, img, words, body):
        """Read the observation once. Returns (tokens, mask); reused at every denoising step."""
        x = torch.cat([self.eyes(img), self.words(words) + self.word_pos, self.body(body)[:, None]], 1)
        keep = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        keep[:, ViT.TOKENS:ViT.TOKENS + words.shape[1]] = words != 0             # ignore padding words
        mask = keep[:, None, None, :]
        for b in self.fuse:
            x = b(x, mask=mask)
        return self.fuse_norm(x), mask

    def velocity(self, noisy, t, prefix):
        """Which way should these noisy actions move? noisy (B, chunk, A), t (B,)"""
        ctx, mask = prefix
        c = self.time(fourier(t, self.dim))[:, None]
        x = self.act_in(noisy) + self.act_pos
        for b in self.expert:
            x = b(x, c, context=ctx, context_mask=mask)
        return self.act_out(x)

    def loss(self, img, words, body, actions):
        t = 1 - torch.distributions.Beta(1.5, 1.0).sample((len(img),)).to(img.device)   # favours noisy times
        eps = torch.randn_like(actions)
        noisy = t[:, None, None] * actions + (1 - t[:, None, None]) * eps
        return F.mse_loss(self.velocity(noisy, t, self.prefix(img, words, body)), actions - eps)

    @torch.no_grad()
    def act(self, img, words, body, steps=10, noise=None):
        """Sample one action chunk: start from noise, take `steps` Euler steps."""
        prefix = self.prefix(img, words, body)
        x = torch.randn(len(img), self.chunk, self.action_dim, device=img.device) if noise is None else noise
        for i in range(steps):
            t = torch.full((len(img),), i / steps, device=img.device)
            x = x + self.velocity(x, t, prefix) / steps
        return x.clamp(-1, 1)


def count(model):
    return sum(p.numel() for p in model.parameters())
