"""The Fashion-MNIST subset of the TorchCFM U-Net (see licenses/TorchCFM.txt)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from cmqat.quantization import quantize_activation


class Activation(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(()))

    def forward(self, x):
        return quantize_activation(F.silu(x), 8, self.scale)


class WeightGrid(nn.Module):
    def forward(self, weight):
        dims = tuple(range(1, weight.ndim))
        scale = weight.detach().abs().amax(dims, keepdim=True).clamp_min(1e-8) / 7
        return quantize_activation(weight, 4, scale)


class Residual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, inputs), Activation(), nn.Conv2d(inputs, outputs, 3, padding=1)
        )
        self.emb_layers = nn.Sequential(Activation(), nn.Linear(128, outputs))
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, outputs),
            Activation(),
            nn.Identity(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
        )
        self.skip_connection = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x, embedding):
        h = self.in_layers(x) + self.emb_layers(embedding)[:, :, None, None]
        return self.skip_connection(x) + self.out_layers(h)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        flat = x.flatten(2)
        q, k, v = self.qkv(self.norm(flat)).chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(x.size(1)))
        scores = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        h = torch.einsum("bts,bcs->bct", scores.softmax(-1), v)
        return (flat + self.proj_out(h)).view_as(x)


class Down(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Block(nn.Sequential):
    def forward(self, x, embedding):
        for layer in self:
            x = layer(x, embedding) if isinstance(layer, Residual) else layer(x)
        return x


class FashionUNet(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.time_embed = nn.Sequential(nn.Linear(32, 128), Activation(), nn.Linear(128, 128))
        self.input_blocks = nn.ModuleList(
            [
                Block(nn.Conv2d(1, 32, 3, padding=1)),
                Block(Residual(32, 32), Attention(32)),
                Block(Down(32)),
                Block(Residual(32, 64)),
                Block(Down(64)),
                Block(Residual(64, 64)),
            ]
        )
        self.middle_block = Block(Residual(64, 64), Attention(64), Residual(64, 64))
        self.output_blocks = nn.ModuleList(
            [
                Block(Residual(128, 64)),
                Block(Residual(128, 64), Up()),
                Block(Residual(128, 64)),
                Block(Residual(96, 64), Up()),
                Block(Residual(96, 32), Attention(32)),
                Block(Residual(64, 32), Attention(32)),
            ]
        )
        self.out = nn.Sequential(nn.GroupNorm(32, 32), Activation(), nn.Conv2d(32, 1, 3, padding=1))
        self.load_state_dict(state, strict=True)
        for layer in list(self.modules()):
            if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                parametrize.register_parametrization(layer, "weight", WeightGrid())

    def forward(self, t, x):
        angles = t[:, None] * torch.exp(
            -math.log(10000) * torch.arange(16, device=x.device).float() / 16
        )
        embedding = self.time_embed(torch.cat([angles.cos(), angles.sin()], dim=1))
        skips = []
        for block in self.input_blocks:
            x = block(x, embedding)
            skips.append(x)
        x = self.middle_block(x, embedding)
        for block in self.output_blocks:
            x = block(torch.cat([x, skips.pop()], dim=1), embedding)
        return self.out(x)

    def sample(self, noise):
        """One Heun interval uses the field at both ends of the interval."""
        t = noise.new_zeros(len(noise))
        v = self(t, noise)
        return noise + 0.5 * (v + self(t + 1, noise + v))
