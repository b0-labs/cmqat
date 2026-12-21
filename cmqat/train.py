"""Train a one-step CM-QAT SiT student on generated ImageNet teacher pairs."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .cells import directional_loss, temperature, transport_loss
from .imagenet import VAE_ID, ImageFeatures, load_decoder
from .pairs import fingerprint, get_pairs, save_atomic
from .quantization import VARIANTS, Projection, qmax, quantize_sit
from .sit import SiT, one_step
from .weights import load_packed, save_packed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher", required=True, type=Path, help="MeanFlow SiT-L/2 EMA state dict"
    )
    parser.add_argument("--variant", choices=VARIANTS, default="w4a8")
    parser.add_argument("--vae", default=VAE_ID)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache/pairs.pt"))
    parser.add_argument("--pairs", type=int, default=200000)
    parser.add_argument("--levels", type=int, nargs="+", default=[128, 512, 2048, 8192])
    parser.add_argument("--batch-size", type=int, default=2, help="Examples per microbatch")
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--calibration-batches", type=int, default=512)
    parser.add_argument(
        "--warm-start-steps",
        type=int,
        help="Endpoint updates before CM-QAT (default 10000 from EMA, 0 with --init)",
    )
    parser.add_argument("--steps", type=int, help="CM-QAT schedule length")
    parser.add_argument(
        "--stop-at", type=int, help="Stop at this CM-QAT step without shortening the schedule"
    )
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--init", type=Path, help="Initialize from a packed model or a training checkpoint"
    )
    start.add_argument(
        "--resume", type=Path, help="Continue a training checkpoint with its optimizer"
    )
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 10000 if args.variant == "w4a4" else 15000
    if args.stop_at is None:
        args.stop_at = args.steps
    if args.warm_start_steps is None:
        args.warm_start_steps = 0 if args.init or args.resume else 10000
    if not 1 <= args.stop_at <= args.steps or args.warm_start_steps < 0:
        parser.error("Use 1 <= stop-at <= steps and a nonnegative warm-start length")
    if (
        min(args.calibration_batches, args.pairs, args.batch_size, args.accumulate, args.save_every)
        < 1
    ):
        parser.error("Batch, calibration, save interval and pair counts must be positive")
    if args.levels != sorted(args.levels) or args.levels[0] < 2 or args.levels[-1] > args.pairs:
        parser.error("Use increasing level sizes between 2 and --pairs")
    return args


def precision(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )


def teacher_field(teacher, x, r, t, y):
    dtype = next(teacher.parameters()).dtype
    return teacher(x.to(dtype), r.to(dtype), t.to(dtype), y).float()


def initialize(args, device):
    raw = torch.load(args.teacher, weights_only=True, map_location="cpu")
    state = {key.removeprefix("module."): v for key, v in raw.get("ema", raw).items()}
    teacher = SiT()
    teacher.load_state_dict(state, strict=True)
    student = quantize_sit(copy.deepcopy(teacher), args.variant)
    teacher.eval().requires_grad_(False).to(device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        teacher.bfloat16()

    resume = None
    calibrate = True
    if args.resume or args.init:
        path = args.resume or args.init
        if path.suffix == ".safetensors":
            if args.resume:
                raise ValueError("Use --init for packed inference weights")
            model, meta = load_packed(path, device=device)
            previous, initial = meta["variant"], model.state_dict()
        else:
            payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            previous, initial = payload["variant"], payload["student"]
            if args.resume:
                resume = payload
        old_w, old_a = VARIANTS[previous]
        new_w, new_a = VARIANTS[args.variant]
        if new_w > old_w or new_a > old_a or (resume and args.variant != previous):
            raise ValueError(
                "Initialization permits equal or lower bit widths. Resume requires the same variant."
            )
        if new_w != old_w:
            for key in initial:
                if key.endswith(".weight_log_scale"):
                    initial[key] = initial[key] + math.log(qmax(old_w) / qmax(new_w))
        student.load_state_dict(initial, strict=True)
        calibrate = new_a != old_a
    return teacher, student.to(device), calibrate, resume


def batch_at(dataset, args, index, device):
    # Independent step seeds let interrupted runs reproduce the minibatch sequence.
    n = args.batch_size * args.accumulate
    rng = torch.Generator().manual_seed(args.seed + index)
    ids = torch.randint(len(dataset), (n,), generator=rng)
    x, target, y, paths = [a[ids].to(device) for a in dataset.tensors]
    return x.float(), target.float(), y, paths


@torch.no_grad()
def calibrate_ranges(student, dataset, args, device):
    layers = [module for module in student.modules() if isinstance(module, Projection)]
    for layer in layers:
        layer.observing = True
        layer.activation_max.zero_()
    student.eval()
    for i in range(args.calibration_batches):
        source, _, labels, _ = batch_at(dataset, args, i, device)
        with precision(device):
            one_step(student, source[: args.batch_size], labels[: args.batch_size])
    for layer in layers:
        layer.freeze_range()
    student.train()


def histogram_gradient(tree, cost, student, encoder, chunks):
    """Linearize the full-batch transport loss for exact first-order accumulation."""
    with torch.no_grad():
        histograms = []
        for x, _, labels, _ in chunks:
            with precision(x.device):
                endpoint = one_step(student, x, labels)
            histograms.append(tree.soft_histogram(encoder(endpoint)))
        target_ids = torch.cat([path[:, -1] for _, _, _, path in chunks])
    hist = torch.stack(histograms).mean(0).requires_grad_(True)
    value = transport_loss(hist, target_ids, cost)
    (gradient,) = torch.autograd.grad(value, hist)
    return value.detach(), gradient.detach()


def backward_step(student, teacher, encoder, tree, cost, batch, args, step, warm_start):
    chunks = list(zip(*(x.split(args.batch_size) for x in batch), strict=True))
    if not warm_start:
        hist_value, hist_grad = histogram_gradient(tree, cost, student, encoder, chunks)
    a4 = args.variant == "w4a4"
    cm_weight = 0.02 * min(1.0, step / 2000) if a4 else 1.0
    endpoint_weight = 0.4 if a4 else 0.5
    budget = min(16, len(batch[0]))
    total = batch[0].new_zeros(())
    for i, (x, target, y, path) in enumerate(chunks):
        with precision(x.device):
            endpoint = one_step(student, x, y)
        endpoint_loss = F.mse_loss(endpoint, target)
        if warm_start:
            loss = endpoint_loss
        else:
            features = encoder(endpoint)
            cell = tree.path_loss(features, path.unbind(1), temperature(step, args.steps))
            margin = tree.boundary_loss(features)
            linear = torch.dot(tree.soft_histogram(features), hist_grad)
            histogram = hist_value + (linear - linear.detach())
            structural = cell + 0.7 * histogram + 0.05 * margin

            # Allocate the 16 sampled directions across the accumulation window.
            count = min(len(x), budget - i * args.batch_size)
            if count > 0:
                penalty = directional_loss(
                    lambda t, z, labels=y[:count]: student(z, t, t, labels),
                    target[:count],
                    x[:count],
                )
                structural = structural + 1e-4 * penalty * (len(chunks) * count / budget)

            t = torch.rand(len(x), device=x.device)
            state = torch.lerp(target, x, t[:, None, None, None])
            with precision(x.device):
                reference = teacher_field(teacher, state, t, t, y)
                prediction = student(state, t, t, y)
            velocity = F.mse_loss(prediction.float(), reference)
            loss = cm_weight * structural + endpoint_weight * endpoint_loss + 0.02 * velocity
        (loss / len(chunks)).backward()
        total += loss.detach() / len(chunks)
    return total.item()


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    # The finite difference is small enough to be lost in reduced precision.
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    teacher_hash = fingerprint(args.teacher)
    teacher, student, calibrate, resume = initialize(args, device)
    encoder = ImageFeatures(load_decoder(args.vae, device)).to(device)
    dataset, tree = get_pairs(teacher, encoder, teacher_hash, args, device)
    if calibrate:
        print("Calibrating activation ranges", flush=True)
        calibrate_ranges(student, dataset, args, device)
    sites = tree.centers[-1]
    cost = torch.cdist(sites, sites).square()
    recipe = {
        "teacher": teacher_hash,
        "vae": args.vae,
        "levels": args.levels,
        "pairs": args.pairs,
        "steps": args.steps,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accumulate": args.accumulate,
    }
    if resume is not None:
        if recipe != resume["recipe"]:
            raise ValueError("Resume with the original teacher and training settings")
        args.warm_start_steps = resume["warm_start_steps"]

    for stage, length in (("endpoint", args.warm_start_steps), ("cmqat", args.steps)):
        if length == 0 or (resume and stage == "endpoint" and resume["stage"] == "cmqat"):
            continue
        warm = stage == "endpoint"
        stop = length if warm else args.stop_at
        base_lr = 5e-6 if args.variant == "w4a4" else 1e-5
        optimizer = torch.optim.AdamW(student.parameters(), lr=base_lr, weight_decay=0.0)
        start = 0
        if resume:
            optimizer.load_state_dict(resume["optimizer"])
            start = resume["step"]
            torch.set_rng_state(resume["cpu_rng"])
            if device.type == "cuda" and resume["cuda_rng"] is not None:
                torch.cuda.set_rng_state(resume["cuda_rng"], device)
            resume = None
            if start > stop:
                raise ValueError("Checkpoint is past the requested stopping step")

        for step in range(start + 1, stop + 1):
            warmup = min(1000, length)
            progress = max(0, step - 1 - warmup) / max(1, length - warmup)
            lr = base_lr * min(1.0, step / warmup) * 0.5 * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            batch = batch_at(dataset, args, step, device)
            loss = backward_step(student, teacher, encoder, tree, cost, batch, args, step, warm)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == stop:
                print(f"{stage} {step}/{length}  loss={loss:.5f}  lr={lr:.3g}", flush=True)
            if step % args.save_every == 0 or step == stop:
                save_atomic(
                    {
                        "student": student.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "stage": stage,
                        "variant": args.variant,
                        "recipe": recipe,
                        "warm_start_steps": args.warm_start_steps,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None,
                    },
                    args.output / "last.pt",
                )
        del optimizer
    output = args.output / f"cmqat_{args.variant}.safetensors"
    save_packed(student.state_dict(), args.variant, output, args.stop_at)
    print(f"Saved {output}")


if __name__ == "__main__":
    train(parse_args())
