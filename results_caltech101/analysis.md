# Robustness analysis (auto-generated)

*Model:* resnet18 (ImageNet-pretrained, fine-tuned on clean CALTECH101)  
*Test images:* 1000  ·  *Seed:* 42  ·  *'Breaks' means:* accuracy ≥ 20 points below baseline

**Clean baseline accuracy: 93.70%** (95% CI 92.2–95.3, average confidence 0.82, ECE 11.4%).

## Ranking (most harmful first)

| Rank | Perturbation | Mean drop (pp) | Worst accuracy | Max flip rate | Mean ECE | Breaks at |
|---|---|---|---|---|---|---|
| 1 | Rotation + blur | 60.9 | 5.2% | 94.5% | 8.5% | L2 (36° + σ=1) |
| 2 | Blur + noise | 56.1 | 4.5% | 95.4% | 9.4% | L2 (σ=1 + σ=0.06) |
| 3 | Salt & pepper | 47.7 | 20.2% | 80.0% | 11.8% | L1 (1%) |
| 4 | Dark + noise | 43.5 | 0.9% | 99.1% | 12.3% | L3 (×0.4 + σ=0.09) |
| 5 | Rotation | 35.4 | 47.5% | 51.9% | 8.3% | L2 (36°) |
| 6 | Gaussian blur | 29.5 | 20.8% | 79.4% | 11.6% | L3 (σ=1.5) |
| 7 | Brighter | 16.1 | 57.5% | 41.5% | 14.0% | L4 (×2.5) |
| 8 | Gaussian noise | 8.1 | 76.0% | 24.4% | 14.0% | never (within L1–L5) |
| 9 | Darker | 5.3 | 77.7% | 20.8% | 12.3% | never (within L1–L5) |

## Where the model is weakest

Among the single perturbations the model is weakest against **Salt & pepper**: averaged over the five levels it loses 47.7 accuracy points, reaches 20.2% at the strongest level, and it breaks at **severity 1 (1%)**. It is most robust to **Darker** (mean drop 5.3 points).

**Why:** Isolated pure-black/white pixels are extreme outliers that the model never saw in training. Max-pooling and ReLU activations amplify such spikes, and after upsampling each dead pixel becomes a visible dot pattern.

## Why the other perturbations behave as they do

- **Rotation** — Convolutions are translation-equivariant but NOT rotation-invariant, and training only used horizontal flips and crops. Photos in the dataset are almost always upright, so a 90° plane or horse is out-of-distribution. Black corners introduced by rotation are an extra shift.
- **Gaussian blur** — Blur removes the edges and textures CNNs use as their main cues. On small images there is very little detail to start with, so modest blur erases most of the discriminative information (fur texture, edges, small parts).
- **Brighter** — Brightening clips highlights to pure white, permanently destroying detail in bright regions (sky, white cars, ships on light water). Mild levels are harmless; strong levels wash out whole objects.
- **Gaussian noise** — CNNs trained on clean photos lean heavily on fine texture. Per-pixel noise injects strong random high-frequency texture that the early convolution filters respond to, swamping the real signal. On a 32x32 image every pixel matters, and upsampling to 224 px spreads each noisy pixel into a blob the network has never seen.
- **Darker** — Darkening is mostly a linear rescaling; batch-norm and the pretrained features are fairly tolerant of it until values collapse towards zero and contrast (and quantised detail) is lost.

## Combined corruptions

The most damaging combination is **Rotation + blur** (mean drop 60.9 points vs 35.4 for Rotation and 29.5 for Gaussian blur) — worse than either of its parts alone. Rotation moves the object away from the poses seen in training while blur removes the fine cues the model could otherwise use to compensate.

## Confidence, calibration and flip rate

At severity 5 the largest gap between average confidence and accuracy is for **Salt & pepper** (23% confidence vs 20% accuracy; expected calibration error 5.1% vs 11.4% when clean). A positive gap means the model is over-confident: it does not 'know that it doesn't know'. The flip rate shows how often the corruption changed the prediction at all — it can be higher than the accuracy drop because some flips go from one wrong class to another, or from wrong to right.

Note: every accuracy has a 95% bootstrap confidence interval in `results.csv` (`acc_ci_low`, `acc_ci_high`). Differences smaller than the interval width are not reliable evidence — use `--n-test 10000` for tighter intervals.

## Robust training and defence comparison

Mean accuracy over severities 1–5 (clean row: clean accuracy).

| Condition | Category | Standard | Robust training | Median-filter defence |
|---|---|---|---|---|
| Clean | - | 93.7% | 90.1% | 89.5% |
| Gaussian blur | seen in robust training | 64.2% | 79.0% | 63.8% |
| Darker | seen in robust training | 88.4% | 89.4% | 84.3% |
| Brighter | seen in robust training | 77.6% | 86.0% | 72.3% |
| Rotation | seen in robust training | 58.3% | 77.9% | 53.6% |
| Gaussian noise | seen in robust training | 85.6% | 89.4% | 85.4% |
| Salt & pepper | held out | 46.0% | 73.3% | 90.1% |
| Blur + noise | unseen combination | 37.6% | 61.4% | 43.9% |
| Dark + noise | unseen combination | 50.2% | 64.0% | 53.8% |
| Rotation + blur | unseen combination | 32.8% | 57.4% | 32.0% |

**Robust training** changed clean accuracy by -3.6 points. On corruptions it was trained on, accuracy changed by +9.5 points on average. On the **held-out** corruption (salt & pepper) it changed by +27.3, and on the unseen **combinations** by +20.7. The gap between the 'seen' and 'held out' numbers is the honest measure of how far the robustness *generalises*: gains on seen corruptions are expected, gains on held-out ones are the real prize.

**Median-filter defence** changed salt & pepper accuracy by +44.1 points and clean accuracy by -4.2 points. A defence tailored to one corruption can be very effective against it, while costing a little on clean images and doing little for other corruptions (it can even hurt them, e.g. blur).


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
