"""Sample a trained W4A8 Fashion-MNIST U-Net, optionally taking a few CM-QAT updates."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torchvision.utils import save_image

from cmqat.cells import CellTree, directional_loss, temperature, transport_loss

from .fashion_unet import FashionUNet


def features(images):
    # A fixed, differentiable 7x7 feature map keeps this example small.
    return F.normalize(F.avg_pool2d(images, 4).flatten(1), dim=1)


def fine_tune(model, noise, targets, steps):
    reference = features(targets)
    tree = CellTree.fit(reference, [4, 16, 32], seed=17).to(noise.device)
    paths = tree.assign(reference)
    cost = torch.cdist(tree.centers[-1], tree.centers[-1]).square()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6)
    for step in range(1, steps + 1):
        ids = torch.randperm(len(noise), device=noise.device)[:8]
        x, target = noise[ids], targets[ids]
        path = [level[ids] for level in paths]
        optimizer.zero_grad(set_to_none=True)
        generated = model.sample(x)
        z = features(generated)
        cell = tree.path_loss(z, path, temperature(step, steps))
        hist = transport_loss(tree.soft_histogram(z), path[-1], cost)
        margin = tree.boundary_loss(z)
        direction = directional_loss(model, x[:2], target[:2])
        loss = (
            cell
            + 0.5 * hist
            + 0.05 * margin
            + 1e-4 * direction
            + 0.1 * F.mse_loss(generated, target)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(
            f"Step {step}/{steps}  loss={loss.item():.4f}  cell={cell.item():.4f}  histogram={hist.item():.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Optional fine-tuning steps on 128 bundled teacher pairs",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("outputs/fashion_mnist.png"))
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    data = load_file(Path(__file__).with_name("fashion_w4a8.safetensors"))
    noise, targets = data.pop("source"), data.pop("target")
    model = FashionUNet(data).to(args.device)
    if args.steps:
        fine_tune(model, noise.float().to(args.device), targets.float().to(args.device), args.steps)
    model.eval()
    with torch.inference_mode():
        z = torch.randn(32, 1, 28, 28, generator=torch.Generator().manual_seed(args.seed))
        images = torch.cat([model.sample(batch.to(args.device)).cpu() for batch in z.split(8)])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_image((images + 1) / 2, args.output, nrow=8)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
