"""Small conditional diffusion model over mel spectrograms.

It learns how real toothed-whale calls look given their acoustic features and
embedding. At an ancestral node it is conditioned on *reconstructed* values.
Diffusion keeps thin whistles and harmonics sharp, which a variational
autoencoder of similar size averaged into a blur.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def schedule(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Signal and noise levels for time t in 0..1 (cosine)."""
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


class Res(nn.Module):
    def __init__(self, i, o, e):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, 1, 1)
        self.film = nn.Linear(e, 2 * o)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(e)[..., None, None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + s) + b))


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.qkv, self.o = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.n(x)).view(b, 3, 4, c // 4, h * w).transpose(-1, -2).unbind(1)
        return x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w))


class Denoiser(nn.Module):
    """U-Net on 2x2 patches. Predicts v = signal * noise - noise_level * image."""

    def __init__(self, cond: int, w: int = 48):
        super().__init__()
        e, ch = 4 * w, [w, 2 * w, 3 * w, 4 * w]
        self.time = nn.Sequential(nn.Linear(64, e), nn.SiLU(), nn.Linear(e, e))
        self.cond = nn.Sequential(nn.Linear(cond + 1, e), nn.SiLU(), nn.Linear(e, e))
        self.inp = nn.Conv2d(5, w, 3, 1, 1)  # 4 pixels of a patch + its height
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        for i, c in enumerate(ch):
            self.down.append(nn.ModuleList([Res(ch[max(i - 1, 0)], c, e), Res(c, c, e), Attention(c) if i >= 2 else nn.Identity()]))
        self.mid = nn.ModuleList([Res(ch[-1], ch[-1], e), Attention(ch[-1]), Res(ch[-1], ch[-1], e)])
        for i in reversed(range(len(ch))):
            below = ch[max(i - 1, 0)]
            self.up.append(nn.ModuleList([Res(2 * ch[i], ch[i], e), Res(ch[i], below, e), Attention(below) if i >= 3 else nn.Identity()]))
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, 4, 3, 1, 1))

    def forward(self, x, t, c, keep=None):
        """keep: 1 uses the condition, 0 hides it (needed for guidance)."""
        keep = torch.ones(len(x), 1, device=x.device) if keep is None else keep
        f = t[:, None] * 1000 * torch.exp(-math.log(1e4) * torch.arange(32, device=x.device) / 32)
        e = F.silu(self.time(torch.cat([f.sin(), f.cos()], 1)) + self.cond(torch.cat([c * keep, keep], 1)))
        h = F.pixel_unshuffle(x, 2)
        # Height matters: a whistle at 8 kHz and one at 1 kHz are different things.
        rows = torch.linspace(-1, 1, h.shape[2], device=x.device)[None, None, :, None].expand(len(x), 1, -1, h.shape[3])
        h, skips = self.inp(torch.cat([h, rows], 1)), []
        for i, (a, b, att) in enumerate(self.down):
            h = att(b(a(h, e), e))
            skips.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for i, (a, b, att) in enumerate(self.up):
            h = att(b(a(torch.cat([h, skips.pop()], 1), e), e))
            if i < len(self.up) - 1:
                h = F.interpolate(h, scale_factor=2)
        return F.pixel_shuffle(self.out(h), 2)

    @torch.no_grad()
    def sample(self, c: torch.Tensor, size: tuple[int, int], steps: int = 40, guidance: float = 1.5, generator=None) -> torch.Tensor:
        """Deterministic sampler. Returns images in 0..1."""
        x = torch.randn(len(c), 1, *size, generator=generator).to(c.device)
        ts = torch.linspace(0.995, 0, steps + 1, device=c.device)
        zero = torch.zeros(len(c), 1, device=c.device)
        for t, s in zip(ts, ts[1:]):
            tt = t.expand(len(c))
            v = self(x, tt, c)
            if guidance != 1:
                hidden = self(x, tt, c, zero)
                v = hidden + guidance * (v - hidden)
            a, b = schedule(t)
            img = (a * x - b * v).clamp(-1, 1)
            noise = (x - a * img) / b
            a, b = schedule(s)
            x = a * img + b * noise
        return (x.clamp(-1, 1) + 1) / 2
