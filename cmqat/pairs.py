"""Build and reuse teacher endpoints and their cell assignments without ImageNet files."""

from __future__ import annotations

import hashlib
import os

import torch

from .cells import CellTree


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


@torch.no_grad()
def build_cache(teacher, encoder, count, levels, batch_size, device):
    """Use an independent random stream per pair so batch size can change."""
    source = torch.empty(count, 4, 32, 32, dtype=torch.bfloat16)
    target = torch.empty_like(source)
    labels = torch.arange(count) % 1000
    features = []
    dtype = next(teacher.parameters()).dtype
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        for i in range(start, stop):
            seed = (1234 + (i + 1) * 0x9E3779B97F4A7C15) % (2**63 - 1)
            source[i].copy_(torch.randn(4, 32, 32, generator=torch.Generator().manual_seed(seed)))
        x = source[start:stop].to(device=device, dtype=dtype)
        y = labels[start:stop].to(device)
        t = x.new_ones(len(y))
        # Accumulate the interval in FP32 even for a BF16 teacher.
        velocity = teacher(x, torch.zeros_like(t), t, y)
        target[start:stop].copy_(x.float() - velocity.float())
        features.append(encoder(target[start:stop].to(device).float()).cpu())
        if stop == count or start // 1000 != stop // 1000:
            print(f"Encoded {stop}/{count} teacher endpoints", flush=True)
    features = torch.cat(features)
    if not torch.isfinite(features).all():
        raise FloatingPointError("Teacher features contain NaN or Inf")
    print(f"Fitting nested cells {levels}", flush=True)
    tree = CellTree.fit(features, levels)
    on_device = tree.to(device)
    paths = [
        torch.stack(on_device.assign(part.to(device)), dim=1).cpu() for part in features.split(512)
    ]
    return {
        "source": source,
        "target": target,
        "labels": labels,
        "paths": torch.cat(paths),
        "centers": tree.centers,
        "parents": tree.parents,
    }


def get_pairs(teacher, encoder, teacher_hash, args, device):
    meta = {
        "teacher": teacher_hash,
        "dtype": str(next(teacher.parameters()).dtype),
        "vae": args.vae,
        "levels": args.levels,
        "count": args.pairs,
        "version": 1,
    }
    if args.cache.exists():
        data = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
        if data["meta"] != meta:
            raise ValueError(
                "Incompatible pair cache. Choose a fresh --cache path for these settings."
            )
    else:
        data = build_cache(teacher, encoder, args.pairs, args.levels, args.batch_size, device)
        save_atomic(dict(data, meta=meta), args.cache)
    tree = CellTree(data["centers"], data["parents"]).to(device)
    dataset = torch.utils.data.TensorDataset(
        data["source"], data["target"], data["labels"], data["paths"]
    )
    return dataset, tree
