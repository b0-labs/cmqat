"""Generate a grid of class-conditional ImageNet-256 samples from packed weights."""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from .imagenet import VAE_ID, decode, load_decoder
from .sit import one_step
from .weights import load_packed


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/cmqat_w4a8.safetensors"))
    parser.add_argument(
        "--vae", default=VAE_ID, help="Hugging Face ID or local Diffusers VAE directory"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=5678)
    classes = parser.add_mutually_exclusive_group()
    classes.add_argument("--labels", nargs="+", type=int, help="One ImageNet class ID per image")
    classes.add_argument("--count", type=int, default=8, help="Number of random, distinct classes")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("outputs/imagenet.png"))
    args = parser.parse_args()
    if min(args.batch_size, args.columns) < 1 or not 1 <= args.count <= 1000:
        parser.error("Use positive batch size and columns, and count in [1, 1000]")
    if args.labels is not None:
        if not all(0 <= label < 1000 for label in args.labels):
            parser.error("Class IDs must be in [0, 999]")
        labels = torch.tensor(args.labels)
    else:
        labels = torch.randperm(1000, generator=torch.Generator().manual_seed(args.seed))[
            : args.count
        ]
    if not args.weights.is_file():
        parser.error(f"Missing {args.weights}. See the ImageNet weights section of README.md.")
    device = torch.device(args.device)
    model, meta = load_packed(args.weights, device=device)
    vae = load_decoder(args.vae, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(len(labels), 4, 32, 32, device=device, generator=generator)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    grids = []
    for z, y in zip(noise.split(args.batch_size), labels.split(args.batch_size), strict=True):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            latent = one_step(model, z, y.to(device))
        grids.append(decode(vae, latent).cpu())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(grids), args.output, nrow=args.columns)
    print(
        f"{meta['variant'].upper()} | seed {args.seed} | labels {labels.tolist()} | {args.output}"
    )


if __name__ == "__main__":
    main()
