# CM-QAT

**[Quantized One-Step Generative Modeling via Cell-Margin Quantization-Aware Training](https://openreview.net/forum?id=VseZJ6MGKd)**

ICLR 2027 · Mai Phan Quoc Hung, Luong Doan, Duc Hai Nguyen, Bin Zhu, Tuan Do

[Paper](https://openreview.net/pdf?id=VseZJ6MGKd) · [Weights](https://github.com/b0-labs/cmqat/releases/tag/v1.0.1) · [Quick start](#quick-start) · [Training](docs/training.md) · [Citation](#citation) · [Licensing](#licensing)

**Noncommercial use** · [PolyForm Noncommercial 1.0.0 for the original code](LICENSE) · [CC BY-NC 4.0 for the model weights](WEIGHTS-LICENSE.txt)

CM-QAT trains a low-bit flow model to land in the same region of feature space as its full-precision teacher. On ImageNet-256, a single evaluation of the W3A8 student gives **5.04 FID**. The W8A8 student reaches **3.96 FID**, compared with **3.86** for the full-precision teacher.

| W3A8 | W4A4 | W4A8 | W8A8 |
| :--: | :--: | :--: | :--: |
| [![W3A8 ImageNet samples](samples/cmqat_w3a8.png)](samples/cmqat_w3a8.png) | [![W4A4 ImageNet samples](samples/cmqat_w4a4.png)](samples/cmqat_w4a4.png) | [![W4A8 ImageNet samples](samples/cmqat_w4a8.png)](samples/cmqat_w4a8.png) | [![W8A8 ImageNet samples](samples/cmqat_w8a8.png)](samples/cmqat_w8a8.png) |

Select any grid to view it at full resolution.

## Quick start

Run the commands from the repository root. We tested on Linux with Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1.

```bash
git clone https://github.com/b0-labs/cmqat.git
cd cmqat
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Fashion-MNIST on CPU

Generate 32 images with the bundled W4A8 Tiny U-Net. The example runs offline after installation.

```bash
python -m examples.fashion_mnist
```

The grid is saved to `outputs/fashion_mnist.png`. To run three CM-QAT updates before sampling, use the 128 bundled pairs of Gaussian noise and teacher outputs.

```bash
python -m examples.fashion_mnist --steps 3 --output outputs/fashion_tuned.png
```

The checkpoint uses one Heun integration step, which evaluates the field twice. The optional training example uses pooled pixels and a small cell tree to keep the CPU run short. See [the example notes](docs/training.md#fashion-mnist-example) for the differences from the full experiment.

### ImageNet weights

B0 Labs offers its rights in the weights under [CC BY-NC 4.0](WEIGHTS-LICENSE.txt). For commercial licensing, contact B0 Labs.

Each checkpoint generates class-conditioned 256 × 256 images with one MeanFlow SiT-L/2 evaluation. W3A8 means 3-bit weights and 8-bit activations on quantized projections. The table reports the paper's ImageNet results and the actual download sizes.

| Download | MiB | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [W3A8](https://github.com/b0-labs/cmqat/releases/download/v1.0.1/cmqat_w3a8.safetensors) | 180.6 | 5.04 | 250.77 | 82.11% | 41.89% |
| [W4A4](https://github.com/b0-labs/cmqat/releases/download/v1.0.1/cmqat_w4a4.safetensors) | 234.8 | 5.99 | 242.13 | 78.06% | 43.84% |
| [W4A8](https://github.com/b0-labs/cmqat/releases/download/v1.0.1/cmqat_w4a8.safetensors) | 234.8 | 4.22 | 244.26 | 80.92% | 48.59% |
| [W8A8](https://github.com/b0-labs/cmqat/releases/download/v1.0.1/cmqat_w8a8.safetensors) | 451.9 | 3.96 | 246.06 | 81.60% | 49.18% |

Start with W4A8. These commands download one checkpoint, check its SHA-256 digest and generate a golden retriever and a giant panda.

```bash
mkdir -p weights
curl -fL https://github.com/b0-labs/cmqat/releases/download/v1.0.1/cmqat_w4a8.safetensors \
  -o weights/cmqat_w4a8.safetensors
grep 'cmqat_w4a8.safetensors$' SHA256SUMS | (cd weights && sha256sum -c -)
python -m cmqat.sample --labels 207 388 --columns 2 --seed 5678
```

Open `outputs/imagenet.png`. The first run downloads the [Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema). You can pass `--vae /path/to/local/vae` for offline decoding. Sampling requires neither the training teacher nor ImageNet data.

For other checkpoints, use the links above or download all four with the [GitHub CLI](https://cli.github.com/).

```bash
gh release download v1.0.1 --repo b0-labs/cmqat --pattern '*.safetensors' --dir weights --skip-existing
(cd weights && sha256sum -c ../SHA256SUMS)
python -m cmqat.sample --weights weights/cmqat_w8a8.safetensors \
  --count 10 --columns 2 --seed 5678 --output outputs/w8a8.png
```

Use `--labels` for explicit class IDs in the range 0–999 or `--count` for distinct random classes. The sampler uses CUDA when available. Select `--device cpu` to run on CPU or reduce `--batch-size` to 1 to save memory. Random streams and arithmetic can differ across devices.

**Runtime precision.** The files store packed signed integer weights, FP32 log scales, activation ranges and the remaining floating-point parameters. The loader unpacks weights once. PyTorch simulates activation quantization and uses floating-point kernels, so download size does not predict runtime memory or speed.

## How CM-QAT works

<p align="center">
  <img src="assets/cmqat_method.png" width="720" alt="Teacher and quantized student map shared noise to endpoints. A frozen encoder places both endpoints in a partitioned feature space. The student learns to stay inside the teacher's cell.">
</p>

1. Generate paired endpoints from the same noise and class label. Encode the teacher's images with a frozen feature extractor and fit a hierarchy of cells to those features.
2. Follow the teacher's path from coarse to fine cells. At each level, train the student to prefer the teacher's prototype over sibling prototypes by a margin.
3. Match cell frequencies across the batch, discourage endpoints near boundaries and regularize local expansion of the velocity field.

The figure shows the general method. On ImageNet both teacher and student use one MeanFlow evaluation. The cell tree and ResNet-50 encoder are used only during training.

[Train an ImageNet student](docs/training.md) · [Cell losses](cmqat/cells.py) · [Quantization](cmqat/quantization.py) · [Checkpoint format](cmqat/weights.py)

## Citation

If you use the code or weights, please cite the [ICLR 2027 paper](https://openreview.net/forum?id=VseZJ6MGKd). GitHub also provides citation metadata through [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{mai2027cmqat,
  title     = {Quantized One-Step Generative Modeling via Cell-Margin Quantization-Aware Training},
  author    = {Mai Phan Quoc Hung and Luong Doan and Duc Hai Nguyen and Bin Zhu and Tuan Do},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=VseZJ6MGKd}
}
```

## Licensing

**Code.** Starting with v1.0.1, B0 Labs offers its original CM-QAT code under the [PolyForm Noncommercial License 1.0.0](LICENSE). The license permits noncommercial use and expressly permits use by the institutions listed in its Noncommercial Organizations section. When distributing code, pass along the license or its URL and the following notice.

Required Notice: Copyright (c) 2026 B0 Labs (https://github.com/b0-labs/cmqat)

**Weights.** B0 Labs licenses its rights in the ImageNet and Fashion-MNIST weights and quantization parameters under [Creative Commons Attribution-NonCommercial 4.0 International](WEIGHTS-LICENSE.txt). When sharing them or adaptations, credit B0 Labs, link to the license and indicate changes. Contact B0 Labs for separate commercial licensing.

**Earlier versions.** The [v1.0.0 code](https://github.com/b0-labs/cmqat/blob/v1.0.0/LICENSE) remains available under MIT. Its code license excluded the model weights. The separate weight license covers the identical checkpoints distributed with both releases.

**Other materials.** These grants exclude figures, sample images, the bundled teacher example pairs and third-party rights. The SiT implementation builds on [MeanFlow](https://github.com/zhuyu-cs/MeanFlow) ([license](licenses/MeanFlow.txt)). The Fashion-MNIST U-Net adapts [TorchCFM](https://github.com/atong01/conditional-flow-matching) ([license](licenses/TorchCFM.txt)) and [guided-diffusion](https://github.com/openai/guided-diffusion) ([license](licenses/GuidedDiffusion.txt)). Their original MIT notices remain in [licenses/](licenses/).
