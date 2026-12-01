"""Time-conditioned convolutional U-Net and a discrete cosine diffusion process."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.norm = nn.GroupNorm(4, outputs)
        self.condition = nn.Linear(96, outputs * 2)
        self.out = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x, time):
        scale, shift = self.condition(time)[:, :, None, None].chunk(2, dim=1)
        h = self.norm(self.conv(x)) * (1 + scale) + shift
        return self.skip(x) + self.out(F.silu(h))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('freq', torch.exp(-math.log(10000) * torch.arange(24) / 23))
        self.time = nn.Sequential(nn.Linear(48, 96), nn.SiLU(), nn.Linear(96, 96))
        self.stem = nn.Conv2d(12, 24, 3, padding=1)
        self.high = Block(24, 24)
        self.mid = Block(24, 48)
        self.low = Block(48, 72)
        self.center = Block(72, 72)
        self.up_mid = Block(120, 48)
        self.up_high = Block(72, 24)
        self.head = nn.Sequential(nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, 12, 3, padding=1))

    def forward(self, x, t):
        angles = t.float()[:, None] * self.freq[None, :]
        emb = self.time(torch.cat((angles.cos(), angles.sin()), dim=1))
        high = self.high(self.stem(F.pixel_unshuffle(x, 2)), emb)
        mid = self.mid(F.avg_pool2d(high, 2), emb)
        low = self.center(self.low(F.avg_pool2d(mid, 2), emb), emb)
        mid_out = self.up_mid(torch.cat((F.interpolate(low, scale_factor=2), mid), 1), emb)
        high_out = self.up_high(torch.cat((F.interpolate(mid_out, scale_factor=2), high), 1), emb)
        return F.pixel_shuffle(self.head(high_out), 2)


def schedule(steps, device):
    points = torch.arange(steps + 1, dtype=torch.float64) / steps
    curve = torch.cos((points + .008) / 1.008 * math.pi / 2).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(0, .999)
    return (1 - beta).cumprod(0).float().to(device)


def device_name():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


@torch.inference_mode()
def sample(model, count, abar, generator, size=64):
    device = abar.device
    def noise(shape):
        return torch.randn(shape, generator=generator).to(device)
    x = noise((count, 3, size, size))
    for t in reversed(range(len(abar))):
        a = abar[t]
        prev = abar[t - 1] if t else torch.ones_like(a)
        alpha = a / prev
        v = model(x, torch.full((count,), t, device=device, dtype=torch.long))
        clean = (a.sqrt() * x - (1-a).sqrt() * v).clamp(-1, 1)
        mean = (prev.sqrt() * (1-alpha) * clean + alpha.sqrt() * (1-prev) * x) / (1-a)
        var = (1-alpha) * (1-prev) / (1-a)
        x = mean + var.sqrt() * noise(x.shape) if t else clean
    return ((x.cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
