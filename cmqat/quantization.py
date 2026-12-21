"""Straight-through quantization for SiT projections."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = {"w3a8": (3, 8), "w4a4": (4, 4), "w4a8": (4, 8), "w8a8": (8, 8)}


def qmax(bits):
    return (1 << (bits - 1)) - 1


def integer_codes(x, bits, scale):
    limit = qmax(bits)
    return (x / scale).round().clamp(-limit - 1, limit).to(torch.int8)


def quantize_activation(x, bits, scale):
    """Straight-through rounding with gradients clipped outside the grid."""
    z = x / scale.to(x.dtype)
    rounded = z + (z.round() - z).detach()
    return rounded.clamp(-qmax(bits) - 1, qmax(bits)) * scale.to(x.dtype)


class Projection(nn.Module):
    """Per-output weight grid and a frozen, per-tensor activation range."""

    def __init__(self, layer, wbits, abits):
        super().__init__()
        self.weight, self.bias = layer.weight, layer.bias
        self.stride = layer.stride if isinstance(layer, nn.Conv2d) else None
        self.wbits, self.abits = wbits, abits
        axes = tuple(range(1, self.weight.ndim))
        maximum = self.weight.detach().abs().amax(axes, keepdim=True)
        self.weight_log_scale = nn.Parameter(
            (maximum / qmax(wbits)).clamp_min(1e-8).log(), requires_grad=False
        )
        self.register_buffer("activation_max", self.weight.new_zeros(()))
        self.prequantized = False
        self.observing = False
        self.samples = None
        self.observations = 0

    @torch.no_grad()
    def observe(self, x):
        values = x.detach().float().abs().flatten()
        self.activation_max.copy_(torch.maximum(self.activation_max, values.max()))
        if self.abits == 4:
            # Keep a bounded, deterministic sample for A4 clipping calibration.
            stride = math.ceil(values.numel() / 2048)
            offset = (self.observations * 15485863) % stride
            self.observations += 1
            sample = values[offset::stride][:2048].clone()
            self.samples = sample if self.samples is None else torch.cat([self.samples, sample])
            if self.samples.numel() > 65536:
                idx = torch.linspace(
                    0, self.samples.numel() - 1, 65536, device=x.device, dtype=torch.float64
                )
                self.samples = self.samples[idx.round().long()]

    @torch.no_grad()
    def freeze_range(self):
        if self.samples is not None:
            fractions = torch.linspace(0.2, 1, 64, device=self.samples.device)
            scales = self.samples.max().clamp_min(1e-8) * fractions / qmax(self.abits)
            codes = integer_codes(self.samples, self.abits, scales[:, None])
            errors = (self.samples - codes * scales[:, None]).square().mean(1)
            self.activation_max.copy_(scales[errors.argmin()] * qmax(self.abits))
            self.samples = None
        self.observing = False

    def forward(self, x):
        if self.observing:
            self.observe(x)
        else:
            scale = self.activation_max.clamp_min(1e-8) / qmax(self.abits)
            x = quantize_activation(x, self.abits, scale)
        weight = self.weight
        if not self.prequantized:
            scale = self.weight_log_scale.exp()
            dequantized = integer_codes(weight.detach(), self.wbits, scale) * scale
            weight = weight + (dequantized - weight).detach()
        if self.stride is None:
            return F.linear(x, weight, self.bias)
        return F.conv2d(x, weight, self.bias, stride=self.stride)


def quantize_sit(model, variant):
    """Replace only the patch, attention, MLP, adaLN and output projections."""
    suffixes = (
        "x_embedder.proj",
        "attn.qkv",
        "attn.proj",
        "mlp.fc1",
        "mlp.fc2",
        "adaLN_modulation.1",
        "final_layer.linear",
    )
    for name, layer in list(model.named_modules()):
        if name.endswith(suffixes) and isinstance(layer, (nn.Linear, nn.Conv2d)):
            parent, _, key = name.rpartition(".")
            setattr(model.get_submodule(parent), key, Projection(layer, *VARIANTS[variant]))
    return model
