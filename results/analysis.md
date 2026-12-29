# Robustness analysis (auto-generated)

*Model:* resnet18 (ImageNet-pretrained, fine-tuned on clean CIFAR-10)  
*Test images:* 1000  ·  *Seed:* 42  ·  *'Breaks' means:* accuracy ≥ 20 points below baseline

**Clean baseline accuracy: 94.30%** (95% CI 92.8–95.8, average confidence 0.96, ECE 1.4%).

## Ranking (most harmful first)

| Rank | Perturbation | Mean drop (pp) | Worst accuracy | Max flip rate | Mean ECE | Breaks at |
|---|---|---|---|---|---|---|
| 1 | Rotation + blur | 69.1 | 9.4% | 91.0% | 38.9% | L2 (36° + σ=1) |
| 2 | Dark + noise | 69.0 | 8.9% | 91.9% | 25.1% | L2 (×0.6 + σ=0.06) |
| 3 | Blur + noise | 67.1 | 11.2% | 89.6% | 28.8% | L2 (σ=1 + σ=0.06) |
| 4 | Gaussian blur | 58.4 | 12.7% | 87.4% | 34.7% | L2 (σ=1) |
| 5 | Gaussian noise | 55.4 | 13.7% | 86.7% | 20.0% | L2 (σ=0.06) |
| 6 | Rotation | 34.5 | 43.0% | 56.4% | 16.3% | L2 (36°) |
| 7 | Salt & pepper | 34.4 | 29.7% | 70.4% | 11.2% | L3 (5%) |
| 8 | Brighter | 20.0 | 46.2% | 53.6% | 9.8% | L4 (×2.5) |
| 9 | Darker | 13.2 | 37.9% | 62.0% | 5.2% | L5 (×0.1) |

## Where the model is weakest

Among the single perturbations the model is weakest against **Gaussian blur**: averaged over the five levels it loses 58.4 accuracy points, reaches 12.7% at the strongest level, and it breaks at **severity 2 (σ=1)**. It is most robust to **Darker** (mean drop 13.2 points).

**Why:** Blur removes the edges and textures CNNs use as their main cues. At 32x32 there is very little detail to start with, so even σ≈1.5 px erases most of the discriminative information (e.g. cat vs. dog fur and face shape).

## Why the other perturbations behave as they do

- **Gaussian noise** — CNNs trained on clean photos lean heavily on fine texture. Per-pixel noise injects strong random high-frequency texture that the early convolution filters respond to, swamping the real signal. On a 32x32 image every pixel matters, and upsampling to 224 px spreads each noisy pixel into a blob the network has never seen.
- **Rotation** — Convolutions are translation-equivariant but NOT rotation-invariant, and training only used horizontal flips and crops. CIFAR-10 objects are almost always upright, so a 90° plane or horse is out-of-distribution. Black corners introduced by rotation are an extra shift.
- **Salt & pepper** — Isolated pure-black/white pixels are extreme outliers that the model never saw in training. Max-pooling and ReLU activations amplify such spikes, and after upsampling each dead pixel becomes a visible dot pattern.
- **Brighter** — Brightening clips highlights to pure white, permanently destroying detail in bright regions (sky, white cars, ships on light water). Mild levels are harmless; strong levels wash out whole objects.
- **Darker** — Darkening is mostly a linear rescaling; batch-norm and the pretrained features are fairly tolerant of it until values collapse towards zero and contrast (and quantised detail) is lost.

## Combined corruptions

The most damaging combination is **Rotation + blur** (mean drop 69.1 points vs 34.5 for Rotation and 58.4 for Gaussian blur) — worse than either of its parts alone. Rotation moves the object away from the poses seen in training while blur removes the fine cues the model could otherwise use to compensate.

## Confidence, calibration and flip rate

At severity 5 the largest gap between average confidence and accuracy is for **Gaussian blur** (59% confidence vs 13% accuracy; expected calibration error 46.1% vs 1.4% when clean). A positive gap means the model is over-confident: it does not 'know that it doesn't know'. The flip rate shows how often the corruption changed the prediction at all — it can be higher than the accuracy drop because some flips go from one wrong class to another, or from wrong to right.

Note: every accuracy has a 95% bootstrap confidence interval in `results.csv` (`acc_ci_low`, `acc_ci_high`). Differences smaller than the interval width are not reliable evidence — use `--n-test 10000` for tighter intervals.

## Robust training and defence comparison

Mean accuracy over severities 1–5 (clean row: clean accuracy).

| Condition | Category | Standard | Robust training | Median-filter defence |
|---|---|---|---|---|
| Clean | - | 94.3% | 94.5% | 81.8% |
| Gaussian blur | seen in robust training | 35.9% | 79.0% | 33.2% |
| Darker | seen in robust training | 81.1% | 93.0% | 57.4% |
| Brighter | seen in robust training | 74.3% | 85.5% | 56.7% |
| Rotation | seen in robust training | 59.8% | 80.5% | 39.1% |
| Gaussian noise | seen in robust training | 38.9% | 81.6% | 53.4% |
| Salt & pepper | held out | 59.9% | 62.4% | 80.0% |
| Blur + noise | unseen combination | 27.2% | 50.9% | 34.3% |
| Dark + noise | unseen combination | 25.3% | 47.4% | 31.4% |
| Rotation + blur | unseen combination | 25.2% | 56.5% | 20.4% |

**Robust training** changed clean accuracy by +0.2 points. On corruptions it was trained on, accuracy changed by +25.9 points on average. On the **held-out** corruption (salt & pepper) it changed by +2.5, and on the unseen **combinations** by +25.7. The gap between the 'seen' and 'held out' numbers is the honest measure of how far the robustness *generalises*: gains on seen corruptions are expected, gains on held-out ones are the real prize.

**Median-filter defence** changed salt & pepper accuracy by +20.1 points and clean accuracy by -12.5 points. A defence tailored to one corruption can be very effective against it, while costing a little on clean images and doing little for other corruptions (it can even hurt them, e.g. blur).


## Suggested improvements

1. **Corruption-aware data augmentation.** Add random blur, noise, brightness/contrast
   jitter and rotation during fine-tuning (this project does it with `--augment`).
   Remember that testing on the *same* corruptions you trained on over-states real-world
   robustness, so hold some corruption types out (this project holds out salt & pepper
   and all combined corruptions).
2. **Stronger, diverse augmentation policies.** AugMix, AutoAugment / RandAugment and
   mixing strategies (MixUp, CutMix) improve robustness to *unseen* corruptions, which is
   the honest test.
3. **Consistency training.** Add a loss that makes predictions on clean and perturbed
   versions of the same image agree; this directly lowers the flip rate.
4. **Preprocessing / denoising.** A median filter removes salt-and-pepper noise almost
   completely (`--defense`); a learned denoiser can help with Gaussian noise. Cheap but
   corruption-specific, and it slightly blurs clean images.
5. **More robust architectures and pretraining.** Vision Transformers and ConvNeXt
   pretrained on larger, more varied data are generally more robust to blur and noise
   than ResNet18; rotation robustness needs rotation in the data or equivariant designs.
6. **Calibration.** If confidence stays high while accuracy falls (high ECE), use
   temperature scaling or label smoothing, so the model can at least *flag* when it is
   unsure.
