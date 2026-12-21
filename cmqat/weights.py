"""Portable packed SiT checkpoints. Only inference tensors cross the release boundary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .quantization import VARIANTS, Projection, integer_codes, quantize_sit
from .sit import SiT

FORMAT = "cmqat-sit-l2-v1"


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed two's-complement codes LSB first, padding only the final byte."""
    if bits not in (3, 4, 8):
        raise ValueError("Expected 3, 4 or 8 bits")
    x = codes.cpu().contiguous().view(torch.uint8).reshape(-1)
    if bits == 8:
        return x
    if bits == 4:
        packed = x[::2] & 15
        packed[: len(x) // 2] |= x[1::2] << 4
        return packed
    planes = (x.numpy()[:, None] >> np.arange(3, dtype=np.uint8)) & 1
    return torch.from_numpy(np.packbits(planes, bitorder="little"))


def unpack(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    if (
        bits not in (3, 4, 8)
        or packed.dtype != torch.uint8
        or packed.shape != ((count * bits + 7) // 8,)
    ):
        raise ValueError("Invalid packed tensor or bit width")
    if bits == 8:
        return packed.view(torch.int8).clone()
    if bits == 4:
        x = torch.empty(2 * len(packed), dtype=torch.uint8)
        x[::2] = packed & 15
        x[1::2] = packed >> 4
        x = x[:count]
    else:
        planes = np.unpackbits(packed.numpy(), count=3 * count, bitorder="little").reshape(-1, 3)
        x = torch.from_numpy(planes[:, 0] | (planes[:, 1] << 1) | (planes[:, 2] << 2))
    sign = 1 << (bits - 1)
    return ((x ^ sign) - sign).view(torch.int8)


@torch.no_grad()
def save_packed(state, variant, output, step, *, cuda_device=None):
    """Pack the CPU grid and preserve rare CUDA rounding differences when available.

    CUDA training tensors select their own device. Pass cuda_device when
    converting an FP32 master checkpoint loaded on CPU for both backends.
    """
    wbits, _ = VARIANTS[variant]
    data = {}
    for key, value in state.items():
        value = value.detach().cpu().contiguous()
        prefix = key.removesuffix(".weight")
        scale_key = prefix + ".weight_log_scale"
        if key.endswith(".weight") and scale_key in state:
            scale = state[scale_key].detach().cpu().exp()
            if (
                not torch.isfinite(scale).all()
                or scale.min() <= 0
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid weights or scales for {prefix}")
            codes = integer_codes(value, wbits, scale)
            packed = pack(codes, wbits)
            if not torch.equal(codes.flatten(), unpack(packed, wbits, codes.numel())):
                raise RuntimeError(f"Packing check failed for {prefix}")
            data[prefix + ".codes"] = packed

            # Near a half-integer, CPU and CUDA exp(log_scale) can choose
            # different integer codes. Keep only the differing (index, code) pairs.
            device = state[key].device if state[key].is_cuda else cuda_device
            if device is not None:
                cuda_scale = state[scale_key].to(device).exp()
                cuda_codes = integer_codes(state[key].to(device), wbits, cuda_scale).cpu().flatten()
                indices = (cuda_codes != codes.flatten()).nonzero().flatten()
                if indices.numel():
                    data[prefix + ".cuda_rounding"] = torch.stack(
                        [indices, cuda_codes[indices]], dim=1
                    ).int()
        else:
            data[key] = value
    metadata = {"format": FORMAT, "variant": variant, "step": str(step)}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(data, output, metadata=metadata)


def load_packed(path, *, device="cpu", factory=SiT):
    """Materialize the selected device's weights once, retaining activation quantization."""
    device = torch.device(device)
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("format") != FORMAT or meta.get("variant") not in VARIANTS:
            raise ValueError("Expected a packed CM-QAT SiT checkpoint")
        with torch.device("meta"):
            model = quantize_sit(factory(), meta["variant"])
        state = {key: handle.get_tensor(key) for key in handle.keys()}
        for name, layer in model.named_modules():
            if isinstance(layer, Projection):
                codes = unpack(state.pop(name + ".codes"), layer.wbits, layer.weight.numel())
                rounding = state.pop(name + ".cuda_rounding", None)
                if device.type == "cuda" and rounding is not None:
                    codes[rounding[:, 0].long()] = rounding[:, 1].to(torch.int8)
                scale = state[name + ".weight_log_scale"].to(device).exp()
                state[name + ".weight"] = codes.view(layer.weight.shape).to(device) * scale
                layer.prequantized = True
        model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval().requires_grad_(False), meta
