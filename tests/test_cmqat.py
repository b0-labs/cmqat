"""Offline regression tests for the public CM-QAT implementation."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from cmqat.cells import CellTree, directional_loss, temperature, transport_loss
from cmqat.quantization import VARIANTS, Projection, quantize_sit
from cmqat.sit import SiT, one_step
from cmqat.train import histogram_gradient
from cmqat.weights import load_packed, pack, save_packed, unpack
from examples.fashion_unet import FashionUNet


def tiny_sit():
    return SiT(width=32, depth=1, heads=2)


class CMQATTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1234)

    def test_signed_packing(self):
        for bits in [3, 4, 8]:
            limit = 1 << (bits - 1)
            codes = torch.arange(-limit, limit, dtype=torch.int8)
            for padding in range(8):
                x = torch.cat([codes, codes[:padding]])
                data = pack(x, bits)
                self.assertEqual(data.numel(), (x.numel() * bits + 7) // 8)
                self.assertTrue(torch.equal(unpack(data, bits, len(x)), x))
                with self.assertRaises(ValueError):
                    unpack(data[:-1], bits, len(x))

    @torch.no_grad()
    def test_export_matches_qat(self):
        noise = torch.randn(2, 4, 32, 32)
        labels = torch.tensor([207, 388])
        with tempfile.TemporaryDirectory() as directory:
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    model = quantize_sit(tiny_sit(), variant).eval()
                    layers = [m for m in model.modules() if isinstance(m, Projection)]
                    self.assertEqual(len(layers), 8)
                    for layer in layers:
                        layer.observing = True
                    one_step(model, noise, labels)
                    for layer in layers:
                        layer.freeze_range()
                        self.assertGreater(layer.activation_max, 0)
                    expected = one_step(model, noise, labels)
                    path = Path(directory) / "model.safetensors"
                    save_packed(model.state_dict(), variant, path, 3)
                    loaded, info = load_packed(path, factory=tiny_sit)
                    self.assertEqual(info["variant"], variant)
                    self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
                    torch.testing.assert_close(
                        one_step(loaded, noise, labels), expected, atol=1e-6, rtol=1e-6
                    )

    def test_tree_and_losses(self):
        features = F.normalize(torch.randn(40, 5), dim=1)
        tree = CellTree.fit(features, [3, 4, 10], max_iter=10)
        path = tree.assign(features)
        for depth in (1, 2):
            self.assertTrue(torch.equal(tree.parents[depth][path[depth]], path[depth - 1]))
        z = torch.randn_like(features, requires_grad=True)
        loss = tree.path_loss(z, path, temperature(5, 10)) + tree.boundary_loss(z)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.norm(), 0)
        self.assertAlmostEqual(temperature(0, 100), 0.5)
        self.assertAlmostEqual(temperature(70, 100), 0.05)
        self.assertAlmostEqual(temperature(100, 100), 0.05)

    def test_histogram_accumulation(self):
        tree = CellTree.fit(torch.randn(24, 3) * 0.1, [2, 6], max_iter=10)
        cost = torch.cdist(tree.centers[-1], tree.centers[-1]).square()
        x = torch.randn(6, 3, requires_grad=True) * 0.1
        target = torch.randn(6, 3) * 0.1
        labels = torch.arange(6)
        paths = torch.stack(tree.assign(target), dim=1)
        chunks = list(zip(*(a.split(2) for a in (x, target, labels, paths)), strict=False))
        value, grad = histogram_gradient(
            tree, cost, lambda z, r, t, y: torch.zeros_like(z), torch.nn.Identity(), chunks
        )
        direct = transport_loss(tree.soft_histogram(x), paths[:, -1], cost)
        linearized = torch.stack(
            [tree.soft_histogram(part).dot(grad) for part in x.split(2)]
        ).mean()
        torch.testing.assert_close(direct, value)
        torch.testing.assert_close(
            torch.autograd.grad(direct, x)[0],
            torch.autograd.grad(linearized, x)[0],
            atol=1e-6,
            rtol=1e-5,
        )

    def test_directional_penalty(self):
        x = torch.zeros(4, 1, 4, 4)
        self.assertAlmostEqual(directional_loss(lambda t, z: 2 * z, x, x).item(), 4.0, places=5)
        self.assertEqual(directional_loss(lambda t, z: -z, x, x).item(), 0.0)

    @torch.no_grad()
    def test_fashion_checkpoint(self):
        data = load_file(Path(__file__).resolve().parents[1] / "examples/fashion_w4a8.safetensors")
        source = data.pop("source")
        self.assertEqual(data.pop("target").shape, source.shape)
        model = FashionUNet(data).eval()
        images = model.sample(source[:2].float())
        self.assertEqual(tuple(images.shape), (2, 1, 28, 28))
        self.assertTrue(torch.isfinite(images).all())
        self.assertGreater(images.std(), 0.1)
