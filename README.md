# RainCatcher

**Operating-point calibration and dual-head composite decoding for radar precipitation nowcasting**

[The idea](#the-idea) · [Method](#method) · [Results](#results) · [Code](#code) · [Reproducing the paper](#reproducing-the-paper) · [Limitations](#limitations) · [License](#license) · [Citation](#citation)

<p align="center">
  <img src="assets/overview.png" width="88%" alt="Four recent radar frames enter one network with an intensity head and a probability head; after calibration, the two outputs are combined into one forecast field for 10 to 120 minutes ahead.">
</p>

RainCatcher is a deterministic radar nowcaster for lead times of 10 to 120 minutes. It takes the four most recent radar
frames and returns twelve forecast frames, one every 10 minutes, together with the probability that each pixel reaches
each of a few intensity thresholds.

Deep-learning nowcasters that are trained by regression lose heavy rain within an hour. The paper behind this repository
shows that this loss is largely a *decision* problem and not a failure to learn. A regression network declares that a
pixel exceeds a threshold at an implicit probability level, which its loss sets. The critical success index (CSI) is
maximized at a different level, which falls with lead time and with intensity. RainCatcher makes that level an explicit
choice:

1. a second head predicts **exceedance probabilities** next to the intensity;
2. with the weights frozen, **quantile maps and probability thresholds** are fitted on a validation set;
3. a **composite decoding** step turns both outputs into one deterministic field at a chosen operating point,
   CSI-optimal or unit-bias.

**Main findings** (three datasets: the Nha Be radar in southern Vietnam, SEVIR, and TAASRAD19):

- On Nha Be at +60 min, the CSI rises from 0.488 (plain U-Net) to 0.518 at 20 dBZ and from 0.001 to 0.150 at 40 dBZ.
- RainCatcher is significantly better than six extrapolation and eight network baselines in 251 of 252 paired comparisons.
- Most of the heavy-rain deficit of the baselines is an operating-point effect. When every network baseline receives the
  same quantile mapping, 66–75 % of the 60-min heavy-rain margin over the best of them disappears. RainCatcher remains
  significantly better in 143 of 144 comparisons, by 0.009–0.093 CSI at 60 min.
- Of the margin that remains over the quantile-mapped U-Net, the training recipe supplies 25–90 % and the exceedance head
  with composite decoding the rest. Five other backbones trained and decoded in the same way stay within 0.03 CSI of the
  default U-Net.
- The exceedance probabilities outperform the member fraction of a 20-member STEPS ensemble at every event.
- A forecast of all twelve lead times takes about 0.1 s on one GPU.
- Small-scale variance and the onset of rain remain unsolved (see [Limitations](#limitations)).

> **Status.** The paper is in preparation. The numbers on this page are those of the manuscript of 24 December 2026,
> with its corrections of 25 December, and may still change.
>
> **Copyright.** © 2026 Bang Tran and the co-authors of the RainCatcher paper. All rights reserved. The repository is
> public so that the manuscript can be examined; see [License](#license) for what is permitted and
> [Citation](#citation) for how to refer to it.

## The idea

Scoring a deterministic field against an intensity threshold $`\tau`$ turns every pixel into a yes/no decision. Let
$`\eta`$ be the probability, given the inputs, that the pixel will reach $`\tau`$.

**What the score asks for.** The CSI is maximized by forecasting the event wherever

```math
\eta \;\ge\; \theta^{\star}=\frac{\mathrm{CSI}^{\star}}{1+\mathrm{CSI}^{\star}},
```

where $`\mathrm{CSI}^{\star}`$ is the best attainable score. This is a classical result of forecast verification (Mason,
1979, 1989), also known for the F-measure in machine learning. The level never exceeds one half, and it falls as the
event becomes harder to predict: it is 1/3 when the best attainable CSI is 0.5 and 0.05 when it is 0.05.

**What a regression network does.** The minimizer of a regression loss reaches $`\tau`$ exactly where $`\eta`$
exceeds another level,

```math
\theta_{\mathrm{reg}}=\frac{D^{-}}{D^{-}+D^{+}},
```

where $`D^{-}`$ and $`D^{+}`$ are the mean derivatives of the loss over the outcomes below and above $`\tau`$. This is
the first-order condition of the loss, read at $`\tau`$. The level is one half for the absolute error. For the squared
error it is $`d^{-}/(d^{-}+e^{+})`$, with the mean shortfall $`d^{-}`$ below $`\tau`$ and the mean excess $`e^{+}`$
above it. It is set by the loss and by the shape of the predictive distribution on either side of $`\tau`$. The
verification score does not enter, and nothing makes this level follow the lead time or the intensity.

The two levels drift apart exactly where regression networks fail. On Nha Be, between lead times of 10 and 120 min, the
CSI-optimal level falls from 0.43 to 0.32 at 20 dBZ, from 0.40 to 0.22 at 30 dBZ, and from 0.31 to 0.07 at 40 dBZ. The
regression head of the same network decides at 0.38–0.48 throughout (panel b below), so its heavy-rain area shrinks: the
frequency bias at 40 dBZ falls from 0.66 at 10 min to 0.03 at 60 min. On SEVIR the sign reverses for the lightest event,
which the regression head over-forecasts. The implicit operating point is not systematically conservative. It is
uncontrolled.

<p align="center">
  <img src="assets/operating_points.png" width="100%" alt="Three panels: closed-form level against the CSI-optimal test-year threshold; operating points on Nha Be by lead time; frequency bias at 30 dBZ for four decodings.">
</p>

*Operating points. (a) Out-of-sample check: the level* CSI⋆/(1 + CSI⋆) *computed from the best CSI on the validation set,
against the probability threshold that maximizes the CSI of the test year, for all 120 combinations of dataset, event,
and lead time (mean absolute deviation 0.009). (b) Nha Be: CSI-optimal thresholds fitted on the validation set (filled
symbols), the level at which the regression head of the same network decides (open symbols), and the level that the
theory gives for the training loss (crosses). (c) Nha Be, test year: frequency bias at 30 dBZ for four decodings of the
same network.*

Two consequences shape the method:

- A monotone correction such as quantile mapping moves a regression forecast to another operating point. This alone
  recovers most of the lost skill, but it cannot change how the network ranks the pixels.
- A deterministic nowcast should be decoded from estimated exceedance probabilities, at a level that is chosen on
  independent data for a stated objective.

## Method

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Framework in three parts. (a) Radar input and model: four scans and a mask enter the backbone; the outputs are averaged over eight passes and cover twelve lead times from 10 to 120 min. (b) Dual-head forecasts: the regression field passes through a quantile map to the mapped field; exceedance probability maps carry red contours at their probability cutoffs; the quantile map and the CSI-optimal or unit-bias cutoffs come from validation forecasts with frozen weights. (c) Composite decoding: the cutoffs select an intensity band for every pixel, the mapped field is clipped to that band, and the nowcast is shown above the observation.">
</p>

*RainCatcher, illustrated with a Nha Be test case at a lead time of 60 min. (a) The four most recent frames (scans) and
the mask of usable pixels enter the backbone. The outputs of eight rotated and reflected passes are averaged, and one
pass gives all twelve lead times. (b) The regression head gives an intensity field, which a quantile map corrects. The
exceedance head gives the probability of reaching each event threshold, here 20, 30, and 40 dBZ. The quantile maps and
the probability thresholds (called cutoffs in the figure) are fitted on forecasts for the validation set, with the
weights frozen. The red contours are drawn at the CSI-optimal thresholds of this lead time: 0.35, 0.30, and 0.15.
(c) Composite decoding assigns each pixel to the highest intensity band whose exceedance probability reaches its
threshold and clips the mapped field to that band.*

A forecast takes four frames at 10-min steps and predicts the next $`L=12`$ frames. The events are the exceedances of
$`K`$ thresholds $`\tau_1<\dots<\tau_K`$ that are chosen before training: 20, 30, and 40 dBZ, or VIL 16, 74, 133, and
181 on SEVIR.

**1. Dual-head network.** The default backbone is a five-level U-Net with channel widths 64, 128, 256, 512, and 512
(two 3×3 convolutions per level, group normalization, SiLU; 19.6 M parameters). Its input is the four frames and a mask
of usable pixels. Two 1×1 convolutions read the last feature map: a regression head with $`L`$ channels, one per lead
time, and an exceedance head with $`KL`$ logits. All lead times come out of one forward pass. Any other backbone can be
used by widening its output layer to $`1+K`$ channels per lead time.

**2. Training.** The network minimizes

```math
\mathcal{L}=\mathcal{L}_{\mathrm{reg}}+\lambda\,\mathcal{L}_{\mathrm{cls}},\qquad
\mathcal{L}_{\mathrm{reg}}=\frac{\sum_{\ell,s}w_{\ell,s}\left[(\hat y_{\ell,s}-y_{\ell,s})^{2}+\tfrac12\,\lvert\hat y_{\ell,s}-y_{\ell,s}\rvert\right]}{\sum_{\ell,s}w_{\ell,s}},
```

with the intensity weight $`w_{\ell,s}=m_{s}\,(1+4\,y_{\ell,s})`$. Here $`y`$ is the observed and $`\hat y`$ the
predicted intensity in normalized units at lead time $`\ell`$ and pixel $`s`$, and $`m`$ is the mask. The sums run
over the lead times and usable pixels of all windows of a batch, so the weights are normalized per batch.
$`\mathcal{L}_{\mathrm{cls}}`$ is the mean binary cross-entropy of the $`KL`$ exceedance logits over the usable pixels.
The weight $`\lambda`$ follows from the normalization of the two terms in the code (0.15 on Nha Be, 0.08 on SEVIR, 0.27
on TAASRAD19) and was not tuned.

The *full recipe* uses AdamW (learning rate 2 × 10⁻⁴, weight decay 10⁻⁴), a one-cycle schedule, gradient clipping,
mixed precision, an effective batch of 16 windows, 32 epochs, random rotations and reflections, and an exponential
moving average of the weights. It trains on the training years and on the days of the validation year that are outside
the validation set. The baselines use the *plain recipe*: the training years only, no augmentation, no weight
averaging, the regression loss alone, and 8 epochs.

**3. Calibration on the validation set.** The weights are frozen, and two small sets of parameters are fitted for every
lead time in a single pass over the validation windows, without gradients:

- a **quantile map** $`q_\ell`$, which sends the quantiles of the predicted intensities to those of the observations
  (1091 probability levels). It is monotone, so it corrects the operating point of the regression field at all
  thresholds at once and leaves its ranking of pixels unchanged;
- a **probability threshold** for every event $`k`$: the CSI-optimal $`p^{\star}_{k,\ell}`$, which maximizes the CSI on
  the validation set (on a grid of step 0.05), and the unit-bias $`p^{\mathrm b}_{k,\ell}`$, at which the forecast area equals the observed area
  there.

**4. Test-time augmentation and composite decoding.** The network is evaluated on the eight rotations and reflections
of the input, and the outputs are averaged, which gives $`\bar y`$ and $`\bar p`$. Each pixel is then assigned to the
highest band whose probability reaches its threshold, and the calibrated regression supplies the value inside the band:

```math
\kappa=\max\big(\{0\}\cup\{k:\ \bar p_{k}\ge p^{\star}_{k}\}\big),\qquad
\tilde y=\min\big(\max\big(q(\bar y),\,\tau_{\kappa}\big),\ \tau_{\kappa+1}-\delta\big),
```

with $`\tau_0=0`$, $`\tau_{K+1}=\infty`$, and a margin $`\delta=0.1`$ in data units. The classifiers decide on which
side of each threshold a pixel falls, and the regression decides where inside the band it lies. The unit-bias variant
uses $`p^{\mathrm b}`$ in place of $`p^{\star}`$. One trained network thus yields the CSI-optimal field, the unit-bias
field, and the probabilities themselves; the operating point is chosen at decoding time.

**Cost.** On one RTX 4090, training takes 124 min on Nha Be, 105 min on SEVIR, and 45 min on TAASRAD19. On Nha Be, a
forecast takes 12 ms per window in one pass and 102 ms with the eight-pass augmentation and decoding (batches of 16
windows).

## Results

All methods share one protocol: four input frames, twelve target frames at 10-min steps, the same splits, and the same
scoring. Scores are pooled over the usable pixels of all test windows. Confidence intervals and significance come from a
paired day-block bootstrap over test days.

**Datasets and splits** (Table I of the paper).

|  | Nha Be | SEVIR | TAASRAD19 |
|:--|:-:|:-:|:-:|
| Region | Southern Vietnam | Contiguous U.S. | Italian Alps |
| Product | single radar, dBZ | mosaic, VIL | single radar, dBZ |
| Grid; pixel size | 330²; 0.9 km | 384²; 1 km | 240²; 1 km |
| Scored pixels | 73% | 100%<sup>d</sup> | 77% |
| Training years | 2020–2021<sup>a</sup> | 2017<sup>a</sup> | 2010–2017<sup>a</sup> |
| Validation year<sup>b</sup> | 2022 | 2018 | 2018 |
| Test year | 2023 | 2019 | 2019 |
| Training windows<sup>a</sup> | 15,478 / 21,182 | 12,382 / 30,932 | 21,382 / 24,876 |
| Validation windows (days) | 1625 (37) | 1802 (63) | 1694 (43) |
| Test windows (days) | 2320 (213) | 4106 (285) | 2135 (212) |
| Event thresholds τ<sub>k</sub> | 20, 30, 40 dBZ | VIL 16, 74, 133, 181 | 20, 30, 40 dBZ |
| Base rates<sup>c</sup> (%) | 11 / 4.2 / 0.94 | 22 / 10 / 2.2 / 0.37 | 1.9 / 0.32 / 0.049 |
| Floor before scoring | &lt;10 dBZ → 0 | none | &lt;10 dBZ → 0 |

<sup>a</sup>Plain recipe / full recipe, which additionally trains on the days of the validation year that are outside the validation set. <sup>b</sup>Every fifth of the days of this year that have data forms the validation set, used for model selection and calibration. <sup>c</sup>Fraction of scored pixels at or above each threshold at +60 min in the test year. <sup>d</sup>No static mask; pixels that the files mark as missing (2.6% of the target pixels of the test year) are not scored.

RainCatcher is compared with 14 baseline configurations:

- six extrapolation and stochastic methods, run with [pysteps](https://pysteps.github.io): persistence, Lucas–Kanade
  extrapolation, S-PROG, ANVIL, LINDA, and the mean of a 20-member STEPS ensemble;
- eight network baselines: ConvLSTM, PredRNN, SimVP, RainNet, SmaAt-UNet, exPreCast, and the U-Net under the plain
  recipe, and exPreCast again with the recipe of its authors ("native").

Where a pysteps method fails on a window, the persistence forecast is used in its place. This concerns LINDA where it
finds no rain feature in the input (4 % of the test windows on Nha Be, 19 % on SEVIR, and 0.3 % on TAASRAD19) and
S-PROG on 2 % of the SEVIR test windows.

### Comparison with the baselines

The baselines enter these tables with their raw output, as they are usually compared. The next section repeats the
comparison at a common operating point.

**Nha Be, test year 2023** (Table III of the paper; 2320 windows on 213 days). Subscripts are event thresholds in dBZ;
Bias is the frequency bias; MAE is in dBZ.

| Method | CSI<sub>20</sub><br>+30 min | CSI<sub>20</sub><br>+60 min | CSI<sub>20</sub><br>+120 min | CSI<sub>30</sub><br>+60 min | CSI<sub>40</sub><br>+30 min | CSI<sub>40</sub><br>+60 min | Bias<sub>30</sub><br>+60 min | MAE<br>+60 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Extrapolation and stochastic methods*** |  |  |  |  |  |  |  |  |
| Persistence | 0.428 | 0.302 | 0.192 | 0.149 | 0.077 | 0.028 | 0.98 | 4.22 |
| Extrapolation (LK) | 0.505 | 0.363 | 0.223 | 0.188 | 0.137 | 0.041 | 0.91 | 3.65 |
| S-PROG | 0.558 | 0.417 | 0.262 | 0.222 | 0.146 | 0.040 | 0.98 | 3.28 |
| ANVIL | 0.495 | 0.355 | 0.225 | 0.208 | 0.166 | 0.055 | 1.03 | 3.70 |
| LINDA | 0.504 | 0.391 | 0.279 | 0.249 | <ins>0.198</ins> | <ins>0.068</ins> | 1.41 | 4.32 |
| STEPS, ens. mean | 0.528 | 0.389 | 0.250 | 0.211 | 0.108 | 0.014 | 1.16 | 4.47 |
| ***Network baselines (plain recipe unless marked native)*** |  |  |  |  |  |  |  |  |
| ConvLSTM | 0.588 | 0.486 | <ins>0.384</ins> | 0.261 | 0.097 | 0.004 | 0.60 | 2.95 |
| PredRNN | <ins>0.591</ins> | 0.487 | 0.383 | 0.251 | 0.091 | 0.005 | 0.55 | <ins>2.83</ins> |
| SimVP | <ins>0.591</ins> | <ins>0.488</ins> | <ins>0.384</ins> | <ins>0.275</ins> | 0.113 | 0.018 | 0.67 | 2.92 |
| RainNet | 0.589 | <ins>0.488</ins> | 0.383 | 0.274 | 0.119 | 0.006 | 0.66 | 2.96 |
| SmaAt-UNet | 0.585 | 0.480 | 0.376 | 0.259 | 0.016 | 0.000 | 0.62 | 3.30 |
| exPreCast | 0.572 | 0.473 | 0.370 | 0.232 | 0.024 | 0.001 | 0.53 | 2.94 |
| exPreCast, native | 0.579 | 0.468 | 0.354 | 0.226 | 0.093 | 0.003 | 0.51 | <ins>2.83</ins> |
| U-Net | 0.589 | <ins>0.488</ins> | 0.380 | 0.259 | 0.055 | 0.001 | 0.59 | 2.85 |
| ***Proposed*** |  |  |  |  |  |  |  |  |
| RainCatcher, unit bias | 0.614 | 0.516 | 0.408 | 0.343 | 0.253 | 0.145 | 0.99 | **2.65** |
| RainCatcher, CSI-opt. | **0.615** | **0.518** | **0.412** | **0.348** | **0.259** | **0.150** | 1.10 | 2.67 |
| ± (95% CI) | 0.013 | 0.016 | 0.019 | 0.016 | 0.006 | 0.007 |  | 0.22 |

Bold: best; underlined: best baseline. All paired differences between the baselines and RainCatcher (CSI-optimal) are significant (95% day-block bootstrap). ±: half-width of the 95% day-block bootstrap interval of the row above.

<details>
<summary><b>SEVIR, test year 2019</b> (Table IV; 4106 windows on 285 days; thresholds and MAE in VIL units)</summary>

| Method | CSI<sub>16</sub><br>+30 min | CSI<sub>16</sub><br>+60 min | CSI<sub>16</sub><br>+120 min | CSI<sub>74</sub><br>+60 min | CSI<sub>133</sub><br>+30 min | CSI<sub>133</sub><br>+60 min | Bias<sub>74</sub><br>+60 min | MAE<br>+60 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Extrapolation and stochastic methods*** |  |  |  |  |  |  |  |  |
| Persistence | 0.592 | 0.480 | 0.359 | 0.325 | 0.181 | 0.109 | 0.95 | 14.95 |
| Extrapolation (LK) | 0.672 | 0.532 | 0.367 | 0.421 | 0.291 | 0.163 | 0.80 | 12.02 |
| S-PROG | 0.698 | 0.562 | 0.392 | 0.460 | 0.319 | 0.188 | 0.81 | 11.63 |
| ANVIL | 0.599 | 0.463 | 0.312 | 0.394 | 0.310 | 0.184 | 0.76 | 13.29 |
| LINDA | 0.664 | 0.543 | 0.406 | 0.459 | 0.353 | 0.218 | 0.99 | 12.57 |
| STEPS, ens. mean | 0.702 | 0.576 | 0.432 | 0.460 | 0.306 | 0.181 | 1.01 | 12.08 |
| ***Network baselines (plain recipe unless marked native)*** |  |  |  |  |  |  |  |  |
| ConvLSTM | 0.729 | 0.638 | 0.533 | 0.528 | 0.342 | 0.203 | 1.01 | 9.92 |
| PredRNN | 0.734 | 0.646 | <ins>0.543</ins><sup>○</sup> | 0.538 | 0.355 | 0.225 | 1.03 | 9.71 |
| SimVP | 0.737 | 0.647 | 0.537 | <ins>0.541</ins> | <ins>0.359</ins> | 0.222 | 1.01 | 9.63 |
| RainNet | 0.728 | 0.639 | 0.515 | 0.532 | 0.342 | 0.194 | 1.01 | 9.77 |
| SmaAt-UNet | 0.737 | <ins>0.649</ins> | 0.528 | 0.513 | 0.256 | 0.127 | 0.84 | <ins>9.39</ins> |
| exPreCast | 0.703 | 0.619 | 0.530 | 0.521 | 0.313 | 0.193 | 1.01 | 10.40 |
| exPreCast, native | 0.723 | 0.639 | 0.529 | 0.528 | 0.348 | <ins>0.230</ins> | 0.96 | 9.91 |
| U-Net | <ins>0.740</ins> | <ins>0.649</ins> | 0.525 | 0.537 | 0.350 | 0.210 | 0.97 | 9.48 |
| ***Proposed*** |  |  |  |  |  |  |  |  |
| RainCatcher, unit bias | **0.758** | 0.669 | 0.541 | 0.557 | 0.403 | 0.295 | 0.99 | **9.20** |
| RainCatcher, CSI-opt. | **0.758** | **0.670** | **0.545** | **0.559** | **0.405** | **0.300** | 1.07 | 9.24 |
| ± (95% CI) | 0.009 | 0.012 | 0.014 | 0.013 | 0.012 | 0.013 |  | 0.42 |

Bold: best; underlined: best baseline. <sup>○</sup>Paired difference to RainCatcher (CSI-optimal) not significant (95% day-block bootstrap interval contains zero); all other differences are significant. ±: half-width of the 95% day-block bootstrap interval of the row above.

</details>

<details>
<summary><b>TAASRAD19, test year 2019</b> (Table V; 2135 windows on 212 days; thresholds and MAE in dBZ)</summary>

| Method | CSI<sub>20</sub><br>+30 min | CSI<sub>20</sub><br>+60 min | CSI<sub>20</sub><br>+120 min | CSI<sub>30</sub><br>+60 min | CSI<sub>40</sub><br>+30 min | CSI<sub>40</sub><br>+60 min | Bias<sub>30</sub><br>+60 min | MAE<br>+60 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Extrapolation and stochastic methods*** |  |  |  |  |  |  |  |  |
| Persistence | 0.305 | 0.202 | 0.129 | 0.074 | 0.056 | 0.022 | 0.99 | 1.24 |
| Extrapolation (LK) | 0.359 | 0.232 | 0.116 | 0.075 | 0.070 | 0.015 | 0.89 | 1.19 |
| S-PROG | 0.399 | 0.272 | 0.138 | 0.087 | 0.078 | 0.017 | 1.32 | 1.09 |
| ANVIL | 0.340 | 0.231 | 0.125 | 0.096 | 0.089 | 0.023 | 1.25 | 1.25 |
| LINDA | 0.398 | 0.291 | 0.171 | 0.121 | <ins>0.114</ins> | 0.035 | 1.24 | 1.33 |
| STEPS, ens. mean | 0.401 | 0.273 | 0.121 | 0.092 | 0.061 | 0.004 | 0.64 | 1.16 |
| ***Network baselines (plain recipe unless marked native)*** |  |  |  |  |  |  |  |  |
| ConvLSTM | 0.435 | 0.327 | 0.198 | 0.057 | 0.000 | 0.000 | 0.13 | 0.89 |
| PredRNN | 0.445 | 0.325 | 0.197 | 0.065 | 0.014 | 0.000 | 0.12 | 0.84<sup>†</sup> |
| SimVP | <ins>0.461</ins> | <ins>0.344</ins> | 0.196 | 0.052 | 0.018 | 0.000 | 0.10 | 0.85<sup>○</sup> |
| RainNet | 0.441 | 0.326 | 0.185 | 0.057 | 0.006 | 0.000 | 0.12 | 0.88 |
| SmaAt-UNet | 0.444 | 0.340 | <ins>0.229</ins> | <ins>0.149</ins> | 0.060 | <ins>0.040</ins> | 0.78 | 1.09 |
| exPreCast | 0.373 | 0.291 | 0.129 | 0.037 | 0.000 | 0.000 | 0.09 | 0.93 |
| exPreCast, native | 0.431 | 0.328 | 0.204 | 0.118 | 0.056 | 0.013 | 0.70 | 0.92 |
| U-Net | 0.448 | 0.334 | 0.195 | 0.065 | 0.013 | 0.000 | 0.13 | <ins>**0.82**</ins><sup>†</sup> |
| ***Proposed*** |  |  |  |  |  |  |  |  |
| RainCatcher, unit bias | **0.482** | **0.380** | 0.273 | **0.198** | **0.158** | **0.091** | 1.16 | 0.85 |
| RainCatcher, CSI-opt. | **0.482** | **0.380** | **0.275** | **0.198** | **0.158** | 0.090 | 1.50 | 0.86 |
| ± (95% CI) | 0.021 | 0.024 | 0.027 | 0.022 | 0.025 | 0.015 |  | 0.10 |

Bold: best; underlined: best baseline. <sup>○</sup>Paired difference to RainCatcher (CSI-optimal) not significant (95% day-block bootstrap interval contains zero); all other differences are significant. <sup>†</sup>MAE significantly lower than that of RainCatcher (CSI-optimal). ±: half-width of the 95% day-block bootstrap interval of the row above.

</details>

Over the three datasets, 251 of the 252 paired CSI comparisons in these tables are significant in favor of RainCatcher,
before and after a Holm correction. The exception is PredRNN at VIL 16 and 120 min on SEVIR. For heavy rain on Nha Be,
the best baseline is not a network but LINDA: every network baseline has lost the event after one hour.

<p align="center">
  <img src="assets/csi_lead_time.png" width="100%" alt="CSI against lead time on the three datasets for the light, middle, and heavy events.">
</p>

*CSI as a function of lead time on the three datasets (columns) for the light, middle, and heavy events (rows). Shaded
bands are 95 % day-block bootstrap intervals of RainCatcher and of the plain U-Net.*

### The same comparison at a common operating point

The comparison above confounds two things: how well a network ranks the pixels, and where its loss places the decision
level. The table below removes the second. Every network baseline is quantile-mapped on the validation set in exactly
the way the regression head of RainCatcher is, and is then compared with both RainCatcher variants (Table VI of the
paper, split here by dataset).

**Nha Be, +60 min.** MAE in dBZ.

| Method | CSI<br>≥20 dBZ | CSI<br>≥30 dBZ | CSI<br>≥40 dBZ | Bias<br>≥30 dBZ | Bias<br>≥40 dBZ | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.479 | 0.309 | 0.100 | 0.97 | 1.01 | 2.87 |
| PredRNN | 0.484 | 0.314 | 0.104 | 0.99 | 1.01 | <ins>2.84</ins> |
| SimVP | 0.481 | <ins>0.315</ins> | <ins>0.111</ins> | 1.00 | 0.88 | 2.87 |
| RainNet | 0.481 | 0.306 | 0.090 | 0.93 | 0.78 | 2.85 |
| SmaAt-UNet | 0.476 | 0.295 | 0.057 | 0.94 | 0.76 | 2.91 |
| exPreCast | 0.470 | 0.292 | 0.075 | 0.92 | 0.71 | 2.91 |
| exPreCast, native | 0.474 | 0.289 | 0.077 | 0.94 | 0.86 | 2.90 |
| U-Net | <ins>0.487</ins> | 0.307 | 0.084 | 1.01 | 0.99 | 2.87 |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | 0.509 | 0.343<sup>○</sup> | 0.126 | 0.98 | 0.90 | **2.65**<sup>○</sup> |
| RainCatcher, unit bias | 0.516 | 0.343 | 0.145 | 0.99 | 0.96 | **2.65** |
| RainCatcher, CSI-opt. | **0.518** | **0.348** | **0.150** | 1.10 | 1.18 | 2.67 |

<details>
<summary><b>SEVIR, +60 min</b> (MAE in VIL units)</summary>

| Method | CSI<br>VIL ≥16 | CSI<br>VIL ≥74 | CSI<br>VIL ≥133 | Bias<br>VIL ≥74 | Bias<br>VIL ≥133 | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.632 | 0.525 | 0.271 | 0.97 | 1.02 | 9.92 |
| PredRNN | 0.642 | 0.536 | 0.278 | 0.99 | 1.05 | 9.70 |
| SimVP | 0.643 | <ins>0.540</ins> | <ins>0.282</ins> | 0.99 | 1.04 | 9.67 |
| RainNet | 0.630 | 0.529 | 0.270 | 0.98 | 1.01 | 9.88 |
| SmaAt-UNet | 0.643 | 0.532 | 0.272 | 0.96 | 0.99 | 9.70 |
| exPreCast | 0.617 | 0.519 | 0.259 | 0.99 | 1.06 | 10.36 |
| exPreCast, native | 0.642 | 0.530 | 0.259 | 0.99 | 1.03 | 10.03 |
| U-Net | <ins>0.644</ins> | 0.538 | 0.281 | 0.98 | 1.03 | <ins>9.61</ins> |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | 0.654 | 0.554 | 0.297<sup>↑</sup> | 0.99 | 1.03 | 9.26 |
| RainCatcher, unit bias | 0.669 | 0.557 | 0.295 | 0.99 | 1.04 | **9.20** |
| RainCatcher, CSI-opt. | **0.670** | **0.559** | **0.300** | 1.07 | 1.22 | 9.24 |

</details>

<details>
<summary><b>TAASRAD19, +60 min</b> (MAE in dBZ)</summary>

| Method | CSI<br>≥20 dBZ | CSI<br>≥30 dBZ | CSI<br>≥40 dBZ | Bias<br>≥30 dBZ | Bias<br>≥40 dBZ | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.346 | 0.156 | 0.033 | 1.19 | 1.17 | 0.93 |
| PredRNN | 0.362 | 0.173 | 0.058 | 1.14 | 1.06 | 0.88 |
| SimVP | 0.367 | <ins>0.178</ins> | 0.059 | 1.08 | 1.01 | 0.89 |
| RainNet | 0.354 | 0.162 | 0.051 | 1.18 | 1.28 | 0.90 |
| SmaAt-UNet | 0.331 | 0.158 | <ins>0.073</ins> | 1.13 | 1.24 | 0.94 |
| exPreCast | 0.327 | 0.137 | 0.034 | 1.14 | 1.07 | 0.96 |
| exPreCast, native | 0.330 | 0.128 | 0.028 | 1.04 | 0.90 | 0.93 |
| U-Net | <ins>0.371</ins> | 0.177 | 0.053 | 1.17 | 1.29 | <ins>0.87</ins> |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | 0.378<sup>○</sup> | 0.186 | 0.062 | 1.20 | 1.34 | **0.85**<sup>○</sup> |
| RainCatcher, unit bias | **0.380** | **0.198** | **0.091** | 1.16 | 1.38 | **0.85** |
| RainCatcher, CSI-opt. | **0.380** | **0.198** | 0.090 | 1.50 | 2.62 | 0.86 |

</details>

Each baseline output is quantile-mapped, per lead time, on the same validation set and with the same procedure as the regression head of RainCatcher. Bold: best; underlined: best baseline. QM: quantile mapping. <sup>a</sup>Regression head of the RainCatcher network with test-time augmentation after the same quantile mapping [row (5) of Table VII]; its unmarked CSI and MAE entries are significantly worse than those of RainCatcher (unit bias). <sup>○</sup>Paired difference to RainCatcher (unit bias) not significant. <sup>↑</sup>Significantly better than RainCatcher (unit bias). All CSI and MAE entries of the baselines are significantly worse than those of RainCatcher (unit bias) in a paired day-block bootstrap (95%). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR).

Quantile mapping alone lets the baselines recover a large part of their heavy-rain deficit without touching a weight.
The margin of RainCatcher over the best network baseline shrinks from 0.131 to 0.039 at 40 dBZ on Nha Be, from 0.069
to 0.018 at VIL 133 on SEVIR, and from 0.050 to 0.017 at 40 dBZ on TAASRAD19, that is, by 66–75 %. A margin remains in
every column: at 60 min, all 72 differences between a quantile-mapped baseline and RainCatcher are significant, and so
are 143 of 144 over the six columns of the main tables. The three columns that are not shown here are in
[Table S1](docs/RESULTS.md#table-s1).

### Where the skill comes from

The same two networks under eight decodings at +60 min. Rows (1)–(2) and (4)–(5) change only the operating point;
(2) → (5) changes the training recipe (with test-time augmentation); (5) → (7) replaces the statistic that ranks the
pixels at the same nominal bias; (7) → (8) moves to the CSI-optimal level (Table VII of the paper, split here by
dataset).

**Nha Be, +60 min.** MAE in dBZ.

| Decoding | CSI<br>≥20 dBZ | CSI<br>≥30 dBZ | CSI<br>≥40 dBZ | Bias<br>≥30 dBZ | Bias<br>≥40 dBZ | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Plain U-Net (regression only, plain recipe)*** |  |  |  |  |  |  |
| (1) raw output, cut at τ<sub>k</sub> | 0.488 | 0.259 | 0.001 | 0.59 | 0.00 | 2.85 |
| (2) + quantile mapping | 0.487 | 0.307 | 0.084 | 1.01 | 0.99 | 2.87 |
| ***RainCatcher network (dual head, full recipe)*** |  |  |  |  |  |  |
| (3) regression head, one pass | 0.508 | 0.295 | 0.020 | 0.63 | 0.04 | 2.69 |
| (4) + 8-pass TTA | 0.512 | 0.297 | 0.016 | 0.62 | 0.03 | 2.66 |
| (5) + quantile mapping | 0.509 | 0.343 | 0.126 | 0.98 | 0.90 | 2.65 |
| (6) composite, p̄ ≥ 0.5 | 0.495 | 0.264 | 0.011 | 0.48 | 0.02 | 2.60 |
| (7) composite, unit-bias p<sup>b</sup> | 0.516<sup>\*</sup> | 0.343 | 0.145<sup>\*</sup> | 0.99 | 0.96 | 2.65 |
| (8) composite, CSI-optimal p<sup>⋆</sup> | 0.518<sup>\*</sup> | 0.348<sup>\*</sup> | 0.150<sup>\*</sup> | 1.10 | 1.18 | 2.67 |

<details>
<summary><b>SEVIR, +60 min</b> (MAE in VIL units)</summary>

| Decoding | CSI<br>VIL ≥16 | CSI<br>VIL ≥74 | CSI<br>VIL ≥133 | Bias<br>VIL ≥74 | Bias<br>VIL ≥133 | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Plain U-Net (regression only, plain recipe)*** |  |  |  |  |  |  |
| (1) raw output, cut at τ<sub>k</sub> | 0.649 | 0.537 | 0.210 | 0.97 | 0.46 | 9.48 |
| (2) + quantile mapping | 0.644 | 0.538 | 0.281 | 0.98 | 1.03 | 9.61 |
| ***RainCatcher network (dual head, full recipe)*** |  |  |  |  |  |  |
| (3) regression head, one pass | 0.657 | 0.555 | 0.232 | 1.02 | 0.52 | 9.30 |
| (4) + 8-pass TTA | 0.658 | 0.557 | 0.229 | 1.02 | 0.49 | 9.25 |
| (5) + quantile mapping | 0.654 | 0.554 | 0.297 | 0.99 | 1.03 | 9.26 |
| (6) composite, p̄ ≥ 0.5 | 0.661 | 0.536 | 0.184 | 0.82 | 0.34 | 9.01 |
| (7) composite, unit-bias p<sup>b</sup> | 0.669<sup>\*</sup> | 0.557<sup>\*</sup> | 0.295<sup>↓</sup> | 0.99 | 1.04 | 9.20 |
| (8) composite, CSI-optimal p<sup>⋆</sup> | 0.670<sup>\*</sup> | 0.559<sup>\*</sup> | 0.300<sup>\*</sup> | 1.07 | 1.22 | 9.24 |

</details>

<details>
<summary><b>TAASRAD19, +60 min</b> (MAE in dBZ)</summary>

| Decoding | CSI<br>≥20 dBZ | CSI<br>≥30 dBZ | CSI<br>≥40 dBZ | Bias<br>≥30 dBZ | Bias<br>≥40 dBZ | MAE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Plain U-Net (regression only, plain recipe)*** |  |  |  |  |  |  |
| (1) raw output, cut at τ<sub>k</sub> | 0.334 | 0.065 | 0.000 | 0.13 | 0.00 | 0.82 |
| (2) + quantile mapping | 0.371 | 0.177 | 0.053 | 1.17 | 1.29 | 0.87 |
| ***RainCatcher network (dual head, full recipe)*** |  |  |  |  |  |  |
| (3) regression head, one pass | 0.345 | 0.077 | 0.000 | 0.14 | 0.00 | 0.81 |
| (4) + 8-pass TTA | 0.346 | 0.079 | 0.000 | 0.15 | 0.00 | 0.80 |
| (5) + quantile mapping | 0.378 | 0.186 | 0.062 | 1.20 | 1.34 | 0.85 |
| (6) composite, p̄ ≥ 0.5 | 0.309 | 0.063 | 0.000 | 0.11 | 0.00 | 0.83 |
| (7) composite, unit-bias p<sup>b</sup> | 0.380 | 0.198<sup>\*</sup> | 0.091<sup>\*</sup> | 1.16 | 1.38 | 0.85 |
| (8) composite, CSI-optimal p<sup>⋆</sup> | 0.380 | 0.198<sup>\*</sup> | 0.090<sup>\*</sup> | 1.50 | 2.62 | 0.86 |

</details>

<sup>\*</sup>CSI of rows (7) and (8) significantly higher, <sup>↓</sup>significantly lower, than that of row (5) in a paired day-block bootstrap (95%); unmarked entries of these rows do not differ significantly from row (5). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR).

- **Operating point.** Rows (1) and (2) are the same plain U-Net before and after quantile mapping. No weight changes,
  yet the CSI on Nha Be rises from 0.259 to 0.307 at 30 dBZ and from 0.001 to 0.084 at 40 dBZ, above every
  extrapolation method. In the six combinations of dataset and event in which the plain network is biased, this step
  alone accounts for 54–85 % of the total gain of RainCatcher over the plain U-Net.
- **Training recipe.** Of the margin that remains over the quantile-mapped U-Net (0.009–0.066 CSI), the recipe with
  test-time augmentation supplies 25–90 %.
- **Exceedance head and composite decoding.** They supply the rest, 0.001–0.028 CSI, and the larger part in three of the
  nine combinations: VIL 16 on SEVIR, and 30 and 40 dBZ on TAASRAD19.
- **The level matters, not the head as such.** Read at the customary 0.5, row (6), the same probabilities are worse
  than the regression head of the same network in seven of the nine combinations.

<p align="center">
  <img src="assets/performance_diagrams.png" width="92%" alt="Performance diagrams at 60 minutes for six combinations of dataset and event.">
</p>

*Performance diagrams at +60 min for (a)–(c) the three events on Nha Be, (d) and (e) VIL 74 and VIL 133 on SEVIR, and
(f) 30 dBZ on TAASRAD19. Gray curves are isolines of the CSI, and dashed lines are isolines of the frequency bias. Each
colored curve is obtained by sweeping the decision level of one field: the exceedance probability of RainCatcher, its
regression head, and the plain U-Net. Circles mark the raw decisions (regression output at the threshold, probability
at 0.5), squares the two regression fields after quantile mapping, and diamonds and stars the unit-bias and CSI-optimal
probability thresholds fitted on the validation set. Gray triangles mark S-PROG and LINDA.*

### Other backbones

Five other backbones were retrained with both heads under the full recipe and then calibrated and decoded like
RainCatcher. Every backbone gains at 60 min, and under the full recipe the six backbones differ by at most 0.026 CSI in
any column, although their sizes range from 1.7 M to 32 M parameters. The default U-Net is a convenient choice and not
the source of the gain.

<details>
<summary><b>CSI at +60 min of six backbones</b> under the plain recipe (raw output) and under the full recipe with RainCatcher decoding (Table VIII)</summary>

**Nha Be**

| Backbone | Param. (M) | ≥20 dBZ<br>plain | ≥20 dBZ<br>full | ≥30 dBZ<br>plain | ≥30 dBZ<br>full | ≥40 dBZ<br>plain | ≥40 dBZ<br>full |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| U-Net | 19.6 | 0.488 | **0.518** | 0.259 | **0.348** | 0.001 | **0.150** |
| SimVP | 14.4 | 0.488 | 0.515 | 0.275 | 0.344 | 0.018 | 0.149<sup>○</sup> |
| SmaAt-UNet | 7.3 | 0.480 | 0.514 | 0.259 | 0.344 | 0.000 | 0.146 |
| RainNet | 31.4 | 0.488 | 0.507 | 0.274 | 0.335 | 0.006 | 0.139 |
| ConvLSTM | 1.7 | 0.486 | 0.504 | 0.261 | 0.331 | 0.004 | 0.137 |
| exPreCast | 32.0 | 0.473 | 0.498 | 0.232 | 0.326 | 0.001 | 0.131 |

**SEVIR**

| Backbone | Param. (M) | VIL≥16<br>plain | VIL≥16<br>full | VIL≥74<br>plain | VIL≥74<br>full | VIL≥133<br>plain | VIL≥133<br>full |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| U-Net | 19.6 | 0.649 | **0.670** | 0.537 | **0.559** | 0.210 | **0.300** |
| SimVP | 14.4 | 0.647 | 0.669<sup>○</sup> | 0.541 | 0.558<sup>○</sup> | 0.222 | 0.298<sup>○</sup> |
| SmaAt-UNet | 7.3 | 0.649 | 0.667 | 0.513 | 0.555 | 0.127 | 0.292 |
| RainNet | 31.4 | 0.639 | 0.662 | 0.532 | 0.549 | 0.194 | 0.288 |
| ConvLSTM | 1.7 | 0.638 | 0.658 | 0.528 | 0.543 | 0.203 | 0.284 |
| exPreCast | 32.0 | 0.619 | 0.664 | 0.521 | 0.550 | 0.193 | 0.289 |

**TAASRAD19**

| Backbone | Param. (M) | ≥20 dBZ<br>plain | ≥20 dBZ<br>full | ≥30 dBZ<br>plain | ≥30 dBZ<br>full | ≥40 dBZ<br>plain | ≥40 dBZ<br>full |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| U-Net | 19.6 | 0.334 | 0.380 | 0.065 | 0.198 | 0.000 | **0.090** |
| SimVP | 14.4 | 0.344 | 0.377 | 0.052 | 0.190 | 0.000 | 0.086<sup>○</sup> |
| SmaAt-UNet | 7.3 | 0.340 | **0.381**<sup>○</sup> | 0.149 | **0.199**<sup>○</sup> | 0.040 | 0.088<sup>○</sup> |
| RainNet | 31.4 | 0.326 | 0.371 | 0.057 | 0.184 | 0.000 | 0.078 |
| ConvLSTM | 1.7 | 0.327 | 0.369 | 0.057 | 0.182 | 0.000 | 0.064 |
| exPreCast | 32.0 | 0.291 | 0.356 | 0.037 | 0.175 | 0.000 | 0.075 |

Bold: best backbone under the full recipe. <sup>○</sup>Paired difference to the U-Net backbone under the full recipe not significant; unmarked full-recipe entries of the other backbones are significantly lower (95% day-block bootstrap).

</details>

### Exceedance probabilities

The exceedance head is a probabilistic nowcast in its own right. At +60 min on Nha Be, its Brier skill score is 0.50,
0.33, and 0.11 at the three events, against 0.35, 0.15, and −0.03 for the member fraction of a 20-member STEPS ensemble.
The area under the ROC curve is 0.94–0.97 at every event of the three datasets, against 0.62–0.90 for STEPS. The
probabilities need little recalibration, except in their upper range for rare events at long lead times, where they are
overconfident.

<details>
<summary><b>Probabilistic verification at +60 min</b> (Table IX) and reliability diagrams on Nha Be</summary>

| Event | BSS<br>RainCatcher | BSS<br>STEPS | Reliability<sup>a</sup><br>RainCatcher | Reliability<sup>a</sup><br>STEPS | ROC area<br>RainCatcher | ROC area<br>STEPS | Best CSI<sup>b</sup><br>RainCatcher | Best CSI<sup>b</sup><br>STEPS |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Nha Be*** |  |  |  |  |  |  |  |  |
| ≥20 dBZ | **0.50** | 0.35 | 0.5 | 2 | **0.952** | 0.897 | **0.518** | 0.408 |
| ≥30 dBZ | **0.33** | 0.15 | 0.3 | 8 | **0.950** | 0.840 | **0.350** | 0.223 |
| ≥40 dBZ | **0.11** | −0.03 | 0.2 | 44 | **0.942** | 0.672 | **0.153** | 0.050 |
| ***SEVIR*** |  |  |  |  |  |  |  |  |
| VIL≥16 | **0.64** | 0.49 | 0.2 | 17 | **0.951** | 0.892 | **0.670** | 0.575 |
| VIL≥74 | **0.55** | 0.42 | 0.2 | 6 | **0.954** | 0.888 | **0.559** | 0.463 |
| VIL≥133 | **0.27** | 0.14 | 0.2 | 12 | **0.949** | 0.834 | **0.300** | 0.212 |
| VIL≥181 | **0.12** | −0.02 | 0.4 | 44 | **0.942** | 0.701 | **0.161** | 0.068 |
| ***TAASRAD19*** |  |  |  |  |  |  |  |  |
| ≥20 dBZ | **0.38** | 0.24 | 0.1 | 8 | **0.972** | 0.877 | **0.381** | 0.283 |
| ≥30 dBZ | **0.16** | 0.02 | 0.5 | 33 | **0.970** | 0.770 | **0.199** | 0.110 |
| ≥40 dBZ | **0.05** | −0.03 | 4.2 | 39 | **0.960** | 0.623 | **0.092** | 0.029 |

BSS: Brier skill score against the sample climatology. <sup>a</sup>Reliability term of the Brier score relative to its uncertainty term, in units of 10<sup>−3</sup> (20 probability bins for RainCatcher, the 21 member counts for STEPS); it is the gain in BSS that a recalibration of these bins (member counts) would bring. <sup>b</sup>Highest CSI over all thresholds of the probability (steps of 0.001 for RainCatcher, 1 to 20 members for STEPS), chosen on the test set itself and therefore an upper bound for either system. Every Brier-score difference is significant (95% paired day-block bootstrap).

<p align="center">
  <img src="assets/probabilities_nhabe.png" width="100%" alt="Reliability diagrams at 20, 30, and 40 dBZ and Brier skill score against lead time on Nha Be.">
</p>

*Exceedance probabilities on Nha Be. (a)–(c) Reliability diagrams at +60 min for the three events, with the Brier skill
score (BSS) of each system; the lower panels give the share of the scored pixels in each bin. (d) BSS as a function of
lead time (filled symbols: RainCatcher; open symbols: STEPS).*

</details>

### Case studies

<p align="center">
  <img src="assets/nhabe_case_p50.gif" width="760" alt="Animation of the observation and the forecasts of all 15 methods for the median Nha Be test case.">
</p>

*Median case on Nha Be (23 November 2023, 16:30 local time): the observation and the forecasts of all 15 methods, from
the four input frames to +120 min. The black contour is the observed 30-dBZ area, and the number in each forecast panel
is the CSI of that frame at 30 dBZ. RainCatcher is shown with CSI-optimal decoding and the baselines with their raw output, as
in the first table above.*

The cases were selected by rank and not by eye. Among the test windows in which at least 1 % of the usable area reaches
30 dBZ at +60 min, the windows are ranked by the 60-min CSI of RainCatcher at 30 dBZ, and the cases at the 10th, 25th,
50th, 75th, and 90th percentile are shown. The animated forecasts are the scored ones: every method was rerun on these
windows, and its hits, misses, and false alarms were compared with those of its score file. The 14 baselines match
exactly, and RainCatcher differs by 1–3 pixels per window.

<details>
<summary><b>10th-percentile case</b> (11 August 2023, 19:20 local time): small isolated cells, which all methods lose within one to two hours</summary>
<p align="center"><img src="assets/nhabe_case_p10.gif" width="760" alt="Animation of the 10th-percentile case."></p>
</details>

<details>
<summary><b>25th-percentile case</b> (17 October 2023, 15:20 local time)</summary>
<p align="center"><img src="assets/nhabe_case_p25.gif" width="760" alt="Animation of the 25th-percentile case."></p>
</details>

<details>
<summary><b>75th-percentile case</b> (14 July 2023, 14:30 local time)</summary>
<p align="center"><img src="assets/nhabe_case_p75.gif" width="760" alt="Animation of the 75th-percentile case."></p>
</details>

<details>
<summary><b>90th-percentile case</b> (17 July 2023, 18:00 local time)</summary>
<p align="center"><img src="assets/nhabe_case_p90.gif" width="760" alt="Animation of the 90th-percentile case."></p>
</details>

All fourteen tables of the paper are in [docs/RESULTS.md](docs/RESULTS.md).

## Code

| Path | Content |
|:--|:--|
| [`raincatcher/core.py`](raincatcher/core.py) | **The method**: the dual-head U-Net (`DualHeadUNet`), the same two heads for other backbones (`DualHeadBackbone`), the loss, weight averaging, test-time augmentation (`predict_fields`), probability thresholds (`PStarAcc`), and composite decoding (`compose`) |
| [`raincatcher/unet.py`](raincatcher/unet.py), [`utils.py`](raincatcher/utils.py) | U-Net blocks and normalization; quantile mapping (`fit_qm`, `apply_qm`), rotations and reflections, the regression loss |
| [`raincatcher/datasets.py`](raincatcher/datasets.py), [`nhabe.py`](raincatcher/nhabe.py) | The three datasets with their splits and masks; the Nha Be loader and rain gauges |
| [`raincatcher/backbones.py`](raincatcher/backbones.py) | The network baselines: RainNet, SmaAt-UNet, ConvLSTM, PredRNN, and SimVP, re-implemented compactly so that each predicts the twelve lead times in one pass |
| [`raincatcher/verification.py`](raincatcher/verification.py) | Verification: contingency counts per window, FSS, MAE, Brier score, reliability, ROC |
| [`scripts/train.py`](scripts/train.py) | Trains one network on any dataset: full recipe (`--cls`), plain recipe (`--plain`), or the recipe of the exPreCast authors (`--native`) |
| [`scripts/score.py`](scripts/score.py) | Calibrates on the validation set, decodes, and scores on the test set (`--tta`, `--calib`, `--cls`) |
| [`scripts/score_pysteps.py`](scripts/score_pysteps.py) | Runs and scores the six pysteps methods |
| [`scripts/download_data.py`](scripts/download_data.py) | Downloads the SEVIR and TAASRAD19 archives into the data folder and checks the files |
| [`scripts/prepare_data.py`](scripts/prepare_data.py) | Converts the SEVIR and TAASRAD19 archives to the arrays that the code reads |
| [`scripts/get_exprecast.py`](scripts/get_exprecast.py) | Writes the exPreCast baseline from its official repository (see below) |
| [`scripts/nhabe_ablation/`](scripts/nhabe_ablation) | Nha Be only: the scripts of the recipe ablation (Table X), which also trained the Nha Be networks of Table III |
| [`analysis/`](analysis) | The analyses of the paper and the two scripts that turn all scores into its numbers and tables |
| [`expected/`](expected) | The results of the paper for comparison: every number at full precision (`stats.json`) and the 14 tables |
| [`docs/`](docs) | [Step-by-step reproduction](docs/REPRODUCE.md), [data](docs/DATA.md), and [all tables](docs/RESULTS.md) |

To train and apply the method, `scripts/train.py` and `scripts/score.py` suffice. The folder `scripts/nhabe_ablation/`
is needed only to repeat the ablation on the Nha Be data.

### Setup

```bash
git clone <URL of this repository> RainCatcher
cd RainCatcher                                     # every command is run from this folder
pip install -r requirements.txt                    # plus a CUDA build of PyTorch for your GPU
export RAINCATCHER_DATA=/path/to/RainCatcher_data  # default: ../RainCatcher_data
```

The runs of the paper used one NVIDIA RTX 4090 (24 GB), Python 3.13, and the package versions of `requirements.txt`. A
16 GB GPU suffices with a micro-batch of 8 or less (`--mb 8`; the effective batch stays 16 through gradient
accumulation). The training scripts hold all training frames in memory: about 9 GB for TAASRAD19, 15 GB for Nha Be, and
45 GB for SEVIR.

### Data

| Dataset | Source | Downloaded and prepared by |
|:--|:--|:--|
| SEVIR (VIL) | Veillette *et al.*, NeurIPS 2020; public archive | `python scripts/download_data.py sevir` (147 GB), then `python scripts/prepare_data.py sevir` (a 75 GB array) |
| TAASRAD19 | Franch *et al.*, *Scientific Data* 2020; Zenodo record 3591404 | `python scripts/download_data.py taasrad` (34 GB), then `python scripts/prepare_data.py taasrad` (a 10.4 GB array) |
| Nha Be | Radar and rain-gauge archive of the Nha Be radar, Ho Chi Minh City | not distributed with this repository |

[docs/DATA.md](docs/DATA.md) describes the download, where the archives go, and what every prepared file contains.

### Train and score RainCatcher

TAASRAD19 is the smallest dataset, so it is the quickest to try:

```bash
# RainCatcher: train (about 45 min on an RTX 4090); then calibrate on the validation set,
# decode, and score on the test year
python scripts/train.py --ds taasrad --arch unet --tag raincatcher --cls --epochs 32 --compile
python scripts/score.py --ds taasrad --name raincatcher --members raincatcher \
    --tta --calib --cls

# the plain-recipe U-Net baseline, raw output
python scripts/train.py --ds taasrad --arch unet --tag unet --plain --compile
python scripts/score.py --ds taasrad --name unet --members unet
```

`--tag` names the run and `--name` the score file; both names are free. Checkpoints go to `results/<dataset>/<tag>/`
and scores to `results/<dataset>/score/`. The scorer ends with one line of scores. In the paper, that line reads CSI
0.482 / 0.380 / 0.275 at 20 dBZ and 30 / 60 / 120 min for RainCatcher and 0.448 / 0.334 / 0.195 for the U-Net.
Training on a GPU is not deterministic, so a retrained network differs by a few thousandths.

`--ds` is `nhabe`, `sevir`, or `taasrad`. `--arch` is `unet`, `rainnet`, `smaat_unet`, `simvp`, `convlstm`, `predrnn`,
or `exprecast`. With `--cls`, the scorer applies the CSI-optimal thresholds; the unit-bias variant and the other
decodings of the tables come from `analysis/decoding_study.py`.

### Use the model in your own code

```python
import numpy as np, torch
from raincatcher.core import Cfg, build_model, build_inputs, predict_fields, compose
from raincatcher.unet import denorm
from raincatcher.utils import apply_qm

# the dual-head U-Net; event thresholds and normalization constant in dBZ
cfg = Cfg(cls=True, thr=(20.0, 30.0, 40.0), vmax=65.0)
model = build_model(cfg).eval()
model.load_state_dict(torch.load("results/taasrad/raincatcher/best.pt", map_location="cpu"))

frames = torch.zeros(1, 4, 240, 240)    # the four most recent frames in dBZ (your data here)
mask = torch.ones(1, 1, 240, 240)       # 1 = usable pixel
with torch.no_grad():
    x = build_inputs(frames, mask, cfg)    # normalizes the frames, appends the mask
    reg, prob = predict_fields(model, x, tta=True, cfg=cfg)    # mean of the 8 dihedral passes
field = denorm(reg, cfg.vmax)    # (1, 12, H, W): intensity in dBZ at +10 ... +120 min
# prob has the shape (1, 3, 12, H, W): the probability of reaching 20 / 30 / 40 dBZ

# the calibration that scripts/score.py fitted on the validation set and saved:
# quantile maps, one per lead time, and probability thresholds, shape (3, 12)
cal = np.load("results/taasrad/score/raincatcher_calib.npz")
pstar = np.load("results/taasrad/score/raincatcher_pstar.npy")
field = torch.where(field < 10.0, 0.0, field)    # the maps were fitted with a 10 dBZ floor
field = torch.stack([torch.from_numpy(apply_qm(field[:, k].numpy(), cal["pq"][k], cal["oq"][k]))
                     for k in range(12)], 1)
nowcast = compose(field, prob, pstar, cfg.thr)    # the deterministic nowcast, (1, 12, H, W)
nowcast = torch.where(nowcast < 10.0, 0.0, nowcast)    # as scored: below 10 dBZ is no rain
```

`scripts/score.py` runs the same steps for a whole test set, on the GPU and in mixed precision (bfloat16). In float32,
as in this example, a small share of the pixel decisions comes out differently (fewer than 0.1 % on six TAASRAD19 test
windows).

### The exPreCast baseline

exPreCast (Song, Chang, and Hong, ICLR 2026) is one of the network baselines. Its
[official repository](https://github.com/tony890048/exPreCast) has no license, so its code is not redistributed here.
Before training or scoring an exPreCast model, run

```bash
python scripts/get_exprecast.py
```

once. It downloads `model.py` of that repository at the commit that the paper used, checks its checksum, applies the
changes that the script lists, and writes `raincatcher/exprecast.py`, which git ignores. Nothing else in this
repository needs that file.

## Reproducing the paper

[docs/REPRODUCE.md](docs/REPRODUCE.md) lists every command behind Tables I–X of the article and Tables S1–S4 of the
supplement, with the arguments that each run recorded: about 175 GPU hours of training, 10 GPU hours of scoring, and
48 hours of the pysteps methods on 48 cores. `analysis/make_stats.py` and `analysis/make_tables.py` then turn the score
files into the numbers and tables of the paper, which can be compared with [`expected/`](expected).

Scoring an existing checkpoint is repeatable on the same kind of GPU: of twelve outputs of the paper that were
computed again, eleven equal the stored files exactly and one agrees to 2e-5 in CSI
([details](docs/REPRODUCE.md#what-was-checked)). The pysteps methods are deterministic. Retraining gives networks
that differ by a few thousandths in CSI: three seeds of RainCatcher agree within 0.003 at 60 min.

Not included: trained weights, the score files of the paper's runs, the figure scripts, and the manuscript.

## Limitations

The paper reports what the method does not repair and where its evidence is thin.

- **Small scales.** The forecasts stay smooth. At 60 min they retain between 0.12 and 0.35 of the observed spectral
  power at wavelengths below 16 km, depending on the dataset (spectra of the fields as they are scored, in which values
  below 10 dBZ are zero on the two reflectivity datasets). The method changes how a smooth predictive distribution is
  turned into a field, not the distribution itself.
- **Band artifacts.** The composite has steps in its intensity distribution at the event thresholds, which must be
  chosen before training. At 40 dBZ and 60 min on Nha Be, about half of the pixels that it places at or above the
  threshold lie less than 0.07 dBZ above it. Applications that need a conditional mean, such as rainfall accumulation, should
  use the regression output.
- **Onset of rain.** With four radar frames as the only input, rain that is not yet on the radar is not forecast with
  useful skill.
- **Price of the CSI-optimal level.** For rare and poorly predictable events, the CSI is maximized by forecasting
  several times the observed area: the frequency bias at 40 dBZ and 60 min on TAASRAD19 is 2.62. The unit-bias variant
  removes most of this over-forecast and keeps nearly all of the skill.
- **No generative baseline.** The paper makes no claim about the skill of RainCatcher relative to adversarial or
  diffusion models.
- **Protocol.** The test year of Nha Be was consulted during development; those of SEVIR and TAASRAD19 were not. SEVIR
  is evaluated at 10-min steps, so its scores are not comparable with published 5-min tables. The significance tests
  cover the sampling of test days and not the training seed, and all baselines except the U-Net on the two public
  datasets were trained once.

## License

© 2026 Bang Tran and the co-authors of the RainCatcher paper. All rights reserved.

The paper is not published yet. This repository is public so that the manuscript and its results can be examined:

- You may read everything here, and you may download the material and run the code to review the manuscript or to
  check its results.
- Distributing the material, or including the code, the text, the tables, the figures, or the animations in a
  publication, a product, or a service, needs the written permission of the authors.
- Whoever refers to the method, the code, the results, or the figures must cite this repository (see below).
  Presenting them as one's own work is not permitted.

The full terms are in [LICENSE](LICENSE). For permissions, ask the
[owner of the repository](https://github.com/bangtran365).

## Citation

The paper is in preparation. Until it is available, please cite this repository:

```bibtex
@misc{tran2026raincatcher,
  title  = {{RainCatcher}: Operating-Point Calibration and Dual-Head Composite Decoding
            for Radar Precipitation Nowcasting},
  author = {Tran, Bang and others},
  year   = {2026},
  howpublished = {\url{https://github.com/bangtran365/RainCatcher}},
  note   = {Manuscript in preparation}
}
```

The same entry is in [`CITATION.cff`](CITATION.cff), which GitHub offers under "Cite this repository".

## Acknowledgments

SEVIR (Veillette, Samsi, and Mattioli, NeurIPS 2020) and TAASRAD19 (Franch *et al.*, *Scientific Data*, 2020) are
publicly available from their providers. The extrapolation baselines were computed with the open-source
[pysteps](https://pysteps.github.io) library (Pulkkinen *et al.*, *Geoscientific Model Development*, 2019). The
decision threshold CSI⋆/(1 + CSI⋆) is due to Mason (*Monthly Weather Review*, 1979; *Australian Meteorological
Magazine*, 1989).
