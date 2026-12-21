"""SiT-L/2 for ImageNet-256, adapted from zhuyu-cs/MeanFlow (licenses/MeanFlow.txt).

The frozen positional embeddings come from the checkpoint. MeanFlow conditions
on the current time t and the length t - r of the integration interval.
"""

import math

import torch
from timm.models.vision_transformer import Attention, Mlp, PatchEmbed
from torch import nn

# Match the teacher's CPU construction before transferring frequencies to the model device.
TIME_FREQUENCIES = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        frequencies = TIME_FREQUENCIES.to(t.device)
        phase = t[:, None].float() * frequencies
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=1).to(t.dtype))


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(width, num_heads=heads, qkv_bias=True, qk_norm=False)
        self.attn.fused_attn = False
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(width, 4 * width, act_layer=lambda: nn.GELU(approximate="tanh"))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, condition):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(condition).chunk(
            6, dim=1
        )
        x = x + gate_a[:, None] * self.attn(modulate(self.norm1(x), shift_a, scale_a))
        return x + gate_m[:, None] * self.mlp(modulate(self.norm2(x), shift_m, scale_m))


class FinalLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, 2 * 2 * 4)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, condition):
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class SiT(nn.Module):
    """The default shape matches the released SiT-L/2 teacher and students."""

    def __init__(self, width=1024, depth=24, heads=16):
        super().__init__()
        self.x_embedder = PatchEmbed(32, 2, 4, width)
        self.t_embedder = TimeEmbedding(width)
        self.r_embedder = TimeEmbedding(width)
        self.y_embedder = nn.Module()
        self.y_embedder.embedding_table = nn.Embedding(1001, width)
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, width), requires_grad=False)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.final_layer = FinalLayer(width)

    def forward(self, x, r, t, y):
        tokens = self.x_embedder(x) + self.pos_embed
        condition = self.t_embedder(t) + self.r_embedder(t - r) + self.y_embedder.embedding_table(y)
        for block in self.blocks:
            tokens = block(tokens, condition)
        patches = self.final_layer(tokens, condition).reshape(-1, 16, 16, 2, 2, 4)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(-1, 4, 32, 32)


def one_step(model, noise, labels):
    """Move from t=1 (Gaussian source) to r=0 (terminal latent) in one call."""
    t = noise.new_ones(len(noise))
    return noise - model(noise, torch.zeros_like(t), t, labels)
