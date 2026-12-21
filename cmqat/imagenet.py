"""Frozen VAE decoder and differentiable ImageNet training features."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

VAE_ID = "stabilityai/sd-vae-ft-ema"
DECODE_SCALE = 0.18125  # MeanFlow sampling convention, distinct from the VAE training scale.


def load_decoder(vae_id, device):
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(vae_id).to(device).eval().requires_grad_(False)


def decode(vae, z):
    with torch.autocast(z.device.type, enabled=False):
        pixels = vae.decode(z.float() / DECODE_SCALE).sample
        return ((pixels + 1) * 0.5).clamp(0, 1)


class ImageFeatures(nn.Module):
    """Propagate input gradients through the frozen VAE and ResNet-50."""

    def __init__(self, vae, chunk_size=1):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        self.vae = vae
        self.encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.encoder.fc = nn.Identity()
        self.encoder.eval().requires_grad_(False)
        self.chunk_size = chunk_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _features(self, z):
        images = F.interpolate(
            decode(self.vae, z), size=(224, 224), mode="bilinear", align_corners=False
        )
        return F.normalize(self.encoder((images - self.mean) / self.std), dim=1)

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            if not z.requires_grad:
                return torch.cat([self._features(chunk) for chunk in z.split(self.chunk_size)])
            return torch.cat(
                [
                    checkpoint(self._features, chunk, use_reentrant=False)
                    for chunk in z.split(self.chunk_size)
                ]
            )
