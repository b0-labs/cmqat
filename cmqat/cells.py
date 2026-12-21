"""Fit a nested partition on teacher features and supervise the student."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


def _allocate_children(occupancy: np.ndarray, total_count: int) -> np.ndarray:
    """Allocate exactly total_count non-empty children across parent cells."""
    occupancy = np.asarray(occupancy, dtype=np.int64)
    parent_count = int(occupancy.size)
    if np.any(occupancy < 1):
        raise ValueError("every parent cell must be occupied")
    if not parent_count <= int(total_count) <= int(occupancy.sum()):
        raise ValueError("child count must lie between parent and sample counts")
    allocation = np.ones(parent_count, dtype=np.int64)
    for _ in range(int(total_count) - parent_count):
        eligible = allocation < occupancy
        score = np.where(eligible, occupancy / (allocation + 1), -np.inf)
        allocation[int(np.argmax(score))] += 1
    return allocation


def _repair_empty_cells(
    z: np.ndarray, labels: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Give every center a member, then recompute consistent prototypes."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    centers = np.asarray(centers, dtype=np.float32)
    counts = np.bincount(labels, minlength=centers.shape[0])
    for empty in np.flatnonzero(counts == 0):
        eligible = counts[labels] > 1
        if not bool(eligible.any()):
            raise RuntimeError("cannot repair an empty k-means cell")
        residual = ((z - centers[labels]) ** 2).sum(axis=1)
        residual[~eligible] = -np.inf
        chosen = int(np.argmax(residual))
        donor = int(labels[chosen])
        labels[chosen] = int(empty)
        counts[donor] -= 1
        counts[empty] += 1
    repaired = np.stack(
        [z[labels == cell].mean(axis=0) for cell in range(centers.shape[0])]
    ).astype(np.float32)
    return labels, repaired


@dataclass
class CellTree:
    centers: list[torch.Tensor]
    parents: list[torch.Tensor]

    @classmethod
    def fit(cls, features, levels, seed=4804, max_iter=100):
        """Allocate children by parent occupancy, then fit each parent independently."""
        from sklearn.cluster import MiniBatchKMeans
        from threadpoolctl import threadpool_limits

        if (
            not levels
            or levels[0] < 2
            or levels[-1] > len(features)
            or sorted(levels) != list(levels)
        ):
            raise ValueError("Use increasing cell counts between 2 and the number of examples")
        z = features.detach().cpu().float().numpy()
        centers, parents = [], []
        labels = np.zeros(len(z), dtype=np.int64)
        # Small, per-parent k-means fits suffer from nested BLAS/OpenMP parallelism.
        with threadpool_limits(limits=1):
            for depth, total in enumerate(levels):
                counts = _allocate_children(np.bincount(labels), total)
                next_labels = np.empty_like(labels)
                sites = []
                offset = 0
                for parent, count in enumerate(counts):
                    indices = np.flatnonzero(labels == parent)
                    rows = z[indices]
                    km = MiniBatchKMeans(
                        n_clusters=int(count),
                        batch_size=min(4096, len(rows)),
                        max_iter=max_iter,
                        n_init="auto",
                        random_state=seed + 1000 * depth + parent,
                    )
                    groups, prototypes = _repair_empty_cells(
                        rows, km.fit_predict(rows), km.cluster_centers_
                    )
                    next_labels[indices] = groups + offset
                    offset += count
                    sites.append(prototypes)
                centers.append(torch.from_numpy(np.concatenate(sites)))
                parents.append(torch.from_numpy(np.repeat(np.arange(len(counts)), counts)))
                labels = next_labels
        return cls(centers, parents)

    def to(self, device):
        return CellTree([x.to(device) for x in self.centers], [x.to(device) for x in self.parents])

    @torch.no_grad()
    def assign(self, features):
        """Descend through the nearest child of the previously selected parent."""
        path = []
        for sites, parent in zip(self.centers, self.parents, strict=True):
            distance = torch.cdist(features, sites)
            if path:
                distance.masked_fill_(parent != path[-1][:, None], torch.inf)
            path.append(distance.argmin(1))
        return path

    def path_loss(self, features, path, tau, tau_p=0.07, alpha=0.05, gamma=0.1):
        """Normalized softplus margin between each teacher site and its siblings."""
        loss = features.new_zeros(())
        for depth, (sites, parent, target) in enumerate(
            zip(self.centers, self.parents, path, strict=True)
        ):
            logits = -torch.cdist(features, sites).square() / tau_p
            own = logits.gather(1, target[:, None]).squeeze(1)
            excluded = F.one_hot(target, len(sites)).bool()
            if depth:
                excluded |= parent != path[depth - 1][:, None]
            # A singleton child has no competitor. A finite mask keeps its backward pass finite.
            others = logits.masked_fill(excluded, -1e9)
            competitor = alpha * torch.logsumexp(others / alpha, dim=1)
            loss = loss + F.softplus((gamma - own + competitor) / tau).mean()
        return loss / F.softplus(features.new_tensor(gamma / tau))

    def soft_histogram(self, features, temperature=0.07):
        logits = -torch.cdist(features, self.centers[-1]).square() / temperature
        return logits.softmax(1).mean(0)

    def boundary_loss(self, features, gamma=0.1):
        """Penalize proximity to a boundary between the two closest fine sites."""
        sites = self.centers[-1]
        d2, indices = torch.cdist(features, sites).square().topk(2, largest=False)
        normal = sites[indices[:, 1]] - sites[indices[:, 0]]
        margin = (d2[:, 1] - d2[:, 0]) / (2 * normal.norm(dim=1).clamp_min(1e-8))
        return torch.exp(-margin / gamma).mean()


def temperature(step, total):
    return 0.5 - 0.45 * min(1.0, step / (0.7 * total))


def transport_loss(student_hist, target_ids, cost, epsilon=0.05, iterations=8):
    """Cost of the plan after a fixed number of log-domain Sinkhorn updates."""
    target_hist = torch.bincount(target_ids, minlength=len(student_hist)).float() / len(target_ids)
    q = student_hist.clamp_min(1e-8)
    p = target_hist.clamp_min(1e-8)
    log_q, log_p = (q / q.sum()).log(), (p / p.sum()).log()
    kernel = -cost / epsilon
    v = torch.zeros_like(log_p)
    for _ in range(iterations):
        u = log_q - torch.logsumexp(kernel + v[None, :], dim=1)
        v = log_p - torch.logsumexp(kernel.T + u[None, :], dim=1)
    plan = (u[:, None] + kernel + v[None, :]).exp()
    return (plan * cost).sum()


def directional_loss(field, start, end, eps=1e-3):
    """Squared positive finite differences along random unit directions."""
    t = torch.rand(len(start), device=start.device)
    x = torch.lerp(start, end, t[:, None, None, None]).detach().float()
    direction = F.normalize(torch.randn_like(x).flatten(1), dim=1).view_as(x)
    with torch.autocast(x.device.type, enabled=False):
        delta = (field(t, x + eps * direction) - field(t, x)) / eps
    return (delta * direction).flatten(1).sum(1).clamp_min(0).square().mean()
