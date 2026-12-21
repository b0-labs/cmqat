# Training CM-QAT on ImageNet-256

[Back to the README](../README.md) · [Training code](../cmqat/train.py) · [Paper](https://openreview.net/forum?id=VseZJ6MGKd)

The trainer generates its supervision from a frozen MeanFlow teacher. It needs no raw ImageNet files, private data service or precomputed partition. Run all commands from the repository root after [installation](../README.md#quick-start).

## Teacher and dependencies

Download the SiT-L/2 EMA checkpoint from the [MeanFlow authors' ImageNet weights](https://drive.google.com/drive/folders/1oWt6tdm5WIeVaZnBuUVheKIG3cNDffl9?usp=drive_link). The loader accepts a PyTorch tensor state dictionary at the root or under `ema`. Pass its location with `--teacher`. The example commands assume the following path.

```bash
TEACHER=weights/sit_l_2_meanflow_ema.pt
```

The EMA file used in our runs has SHA-256 `3707da0abd6e747d450c4931f010e1cf58d3a38c7f15e2034c2451d8915ad828`. File hashes can differ if a state dictionary is repackaged.

On first use the trainer fetches [sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema) and torchvision's ResNet-50 IMAGENET1K_V2 weights. Full training is intended for a high-memory CUDA GPU. The full teacher cache occupies about 3.2 GiB. Allow space for two 5.2 GiB optimizer checkpoints during atomic replacement.

## Test the pipeline

This runs the actual SiT-L/2 teacher, quantized student, VAE decoder and feature encoder with a four-pair cache. It performs one endpoint update and one CM-QAT update, then writes a packed model. The small partition and short schedule serve as an execution check.

```bash
python -m cmqat.train --teacher "$TEACHER" --variant w4a8 \
  --pairs 4 --levels 2 4 --cache cache/smoke.pt \
  --batch-size 1 --accumulate 1 --calibration-batches 1 \
  --warm-start-steps 1 --steps 1 --output runs/smoke
python -m cmqat.sample --weights runs/smoke/cmqat_w4a8.safetensors \
  --labels 207 --output outputs/smoke.png
```

## Train and export

The following example initializes W4A8 from the EMA teacher, calibrates the activation ranges, applies an endpoint warm-up, then trains with the full CM-QAT objective. The CM-QAT stage stops at 10,000 updates on a 15,000-step schedule.

```bash
python -m cmqat.train --teacher "$TEACHER" --variant w4a8 \
  --cache cache/imagenet.pt --output runs/w4a8 \
  --pairs 200000 --levels 128 512 2048 8192 \
  --batch-size 2 --accumulate 8 --warm-start-steps 10000 \
  --steps 15000 --stop-at 10000
```

- `runs/w4a8/last.pt` stores the student, optimizer, stage, RNG state and recipe. Repeat the command with `--resume runs/w4a8/last.pt` to continue. Increase `--stop-at` up to `--steps` to continue past an earlier stop.
- `runs/w4a8/cmqat_w4a8.safetensors` is the packed inference export. The exporter unpacks every layer and verifies that the recovered integer codes agree with the training grid.
- `--init` starts a fresh optimizer from a training checkpoint or packed model. A packed model contains grid values and omits the full-precision master weights, so it gives a different starting point from an interrupted training run.

For example, start a W3A8 run from a trained W4A8 student. For W4A4, use `--variant w4a4`, a new output directory and the 10,000-step schedule. Lowering activation precision triggers a new mean-squared-error clipping calibration.

```bash
python -m cmqat.train --teacher "$TEACHER" --variant w3a8 \
  --init runs/w4a8/last.pt --cache cache/imagenet.pt --output runs/w3a8 \
  --warm-start-steps 10000 --steps 15000 --stop-at 5000
```

## Released checkpoints

These settings describe the saved CM-QAT stages. The commands above are practical starting points with a small microbatch. The historical runs used intermediate training checkpoints and different batch sizes. Only the final inference weights are distributed for ImageNet.

| Model | Initializer recorded for the final stage | Saved step / schedule | Microbatch × accumulation | Learning rate |
| --- | --- | ---: | ---: | ---: |
| W3A8 | Endpoint-QAT at 10k | 5k / 15k | 2 × 8 | 1e-5 |
| W4A4 | Earlier W4A4 CM-QAT at 1k | 10k / 10k | 32 × 8 | 5e-6 |
| W4A8 | Endpoint-QAT at 10k | 10k / 15k | 24 × 8 | 1e-5 |
| W8A8 | Endpoint-QAT at 10k | 10k / 15k | 24 × 8 | 1e-5 |

The trainer uses AdamW, zero weight decay, gradient clipping at 1.0, 1,000 warm-up updates and cosine decay. The saved A8 runs weight the structural, velocity and endpoint terms by 1, 0.02 and 0.5. W4A4 ramps the structural coefficient to 0.02 over 2,000 updates, with velocity and endpoint coefficients of 0.02 and 0.4. These values follow the checkpoint settings, including where they differ from the representative configuration in the paper.

## Implementation details

**Teacher pairs.** [pairs.py](../cmqat/pairs.py) generates deterministic Gaussian sources with round-robin class labels. The teacher maps each source to an endpoint in one step. Cache entries include BF16 source and target latents, labels, prototypes and teacher paths. Select a new cache path if you change the teacher, VAE, precision, pair count or levels.

**Feature space.** A latent has 4 × 32 × 32 coordinates. [imagenet.py](../cmqat/imagenet.py) decodes it using MeanFlow's 0.18125 scale, resizes to 224 × 224 and computes an L2-normalized, 2,048-dimensional ResNet-50 vector. The encoder stays frozen while passing gradients back to the student.

**Cell objectives.** [cells.py](../cmqat/cells.py) fits nested MiniBatchKMeans partitions with seed 4804, allocating children by occupancy. The path loss sums normalized softplus margins across the four levels. Its temperature decreases from 0.5 to 0.05 over 70% of the schedule. The student boundary term uses the two nearest fine prototypes. The histogram term compares soft student frequencies with hard teacher assignments using the transport cost after eight log-domain Sinkhorn iterations. A second student pass propagates the whole batch's histogram gradient through each microbatch.

**Stability.** The structural objective combines the path, histogram, boundary and directional terms with weights 1, 0.7, 0.05 and 0.0001. A random unit direction at each of up to 16 interpolated states estimates local expansion by FP32 finite differences. Instantaneous velocity distillation uses the MeanFlow limit where both time arguments coincide.

## Packed inference weights

[weights.py](../cmqat/weights.py) stores signed integer codes in row-major order, least significant bit first. W3 values span byte boundaries. The exporter retains per-channel FP32 log scales and the frozen activation ranges. For a small number of weights near half-integer thresholds, CPU and CUDA exponentiation can select different codes. Exports from CUDA include the differing indices and codes so the loader can reproduce the original grid on each backend.

Pass the target device to the loader so it reconstructs the grid on that device.

```python
import torch
from cmqat.weights import load_packed
from cmqat.sit import one_step

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, metadata = load_packed("weights/cmqat_w4a8.safetensors", device=device)
with torch.inference_mode():
    noise = torch.randn(1, 4, 32, 32, device=device)
    latent = one_step(model, noise, torch.tensor([207], device=device))
```

## Fashion-MNIST example

[The example](../examples/fashion_mnist.py) includes the W4A8 U-Net after 40,000 student updates, activation scales and 128 synthetic noise/teacher-endpoint pairs. It simulates per-channel weight quantization and quantizes SiLU activations. One Heun interval calls the field at time 0 and again at time 1. The ImageNet sampler instead uses a single interval-average prediction.

The optional CPU fine-tune uses normalized 7 × 7 pooled pixels, a 4 / 16 / 32 cell hierarchy and a small endpoint penalty in place of online teacher velocity supervision. It demonstrates the shared cell losses without loading a teacher or training a classifier. It does not reproduce the paper's Fashion-MNIST metrics. Updates run in memory and leave the bundled checkpoint unchanged.

Run the offline regression tests with `python -m unittest discover -s tests -v`.
