# All tables of the paper

This page holds the fourteen tables of the RainCatcher paper: Tables I–X of the article and Tables S1–S4 of its
supplement. The [main page](../README.md) explains the method and discusses the main results.

- The numbers are those of the manuscript of 24 December 2026, with its corrections of 25 December. The paper is in
  preparation, so they may still change.
- The tables are generated from [`expected/tables/tables.json`](../expected/tables/tables.json); no number was typed by
  hand. The LaTeX versions are in [`expected/tables/`](../expected/tables), and every number at full precision is in
  [`expected/stats.json`](../expected/stats.json).
- The wide tables of the paper (VI, VII, VIII, S1, S3) hold the three datasets side by side. Here they are split by
  dataset.
- CSI: critical success index. Bias: frequency bias. MAE: mean absolute error. FSS: fractions skill score. BSS: Brier
  skill score. QM: quantile mapping fitted on the validation set. TTA: test-time augmentation.
- Significance statements come from a paired day-block bootstrap over test days (95 %).

**Article:** [I](#table-i) · [II](#table-ii) · [III](#table-iii) · [IV](#table-iv) · [V](#table-v) · [VI](#table-vi) · [VII](#table-vii) · [VIII](#table-viii) · [IX](#table-ix) · [X](#table-x)
 **Supplement:** [S1](#table-s1) · [S2](#table-s2) · [S3](#table-s3) · [S4](#table-s4)

## Table I

**Datasets and evaluation protocol.** Every window has four input frames and twelve target frames at 10-min steps.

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

## Table II

**Compared methods, trainable parameters, and inference time per window** (all twelve lead times) on Nha Be / SEVIR.

| Method | Type | Param. (M) | Time |
|:--|:--|:-:|:-:|
| ***Extrapolation and stochastic methods (pysteps, one CPU core)*** |  |  |  |
| Persistence | last frame held | – | – |
| Extrapolation (LK) | optical flow | – | 2 / 2 s |
| S-PROG | cascade, AR(2) | – | 3 / 5 s |
| ANVIL | VIL-type growth/decay | – | 3 / 5 s |
| LINDA | cell-based convolution | – | 746 / 877 s |
| STEPS | 20 stochastic members | – | 69 / 134 s |
| ***Network baselines (plain recipe, GPU)*** |  |  |  |
| ConvLSTM | recurrent | 1.7 | 14 / 19 ms |
| PredRNN | recurrent | 2.5 | 54 / 43 ms |
| SimVP | convolutional | 14.4 | 20 / 26 ms |
| RainNet | U-Net | 31.4 | 7 / 9 ms |
| SmaAt-UNet | attention U-Net | 7.3 | 9 / 11 ms |
| exPreCast | transformer | 32.0 | 13 / 16 ms |
| U-Net | U-Net (default backbone) | 19.6 | 9 / 16 ms |
| ***Proposed (GPU)*** |  |  |  |
| RainCatcher, one pass | dual-head U-Net | 19.6 | 12 / 16 ms |
| RainCatcher, 8-pass TTA | + calibration, composite | 19.6 | 102 / 115 ms |

Networks: one RTX 4090, batch of 16 windows, mixed precision (bfloat16). The pysteps methods: wall-clock time of one window on one CPU core. exPreCast has the same network under both of its training recipes.

## Table III

**Results on Nha Be, test year 2023** (2320 windows on 213 days). Subscripts are event thresholds in dBZ; Bias is the
frequency bias; MAE is in dBZ.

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

## Table IV

**Results on SEVIR, test year 2019** (4106 windows on 285 days). Subscripts are event thresholds in VIL units; Bias is
the frequency bias; MAE is in VIL units.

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

## Table V

**Results on TAASRAD19, test year 2019** (2135 windows on 212 days). Subscripts are event thresholds in dBZ; Bias is the
frequency bias; MAE is in dBZ.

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

## Table VI

**Network baselines at a common operating point (+60 min):** every baseline after quantile mapping on the validation
set, compared with RainCatcher.

**Nha Be** (MAE in dBZ)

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

**SEVIR** (MAE in VIL units)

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

**TAASRAD19** (MAE in dBZ)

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

Each baseline output is quantile-mapped, per lead time, on the same validation set and with the same procedure as the regression head of RainCatcher. Bold: best; underlined: best baseline. QM: quantile mapping. <sup>a</sup>Regression head of the RainCatcher network with test-time augmentation after the same quantile mapping [row (5) of Table VII]; its unmarked CSI and MAE entries are significantly worse than those of RainCatcher (unit bias). <sup>○</sup>Paired difference to RainCatcher (unit bias) not significant. <sup>↑</sup>Significantly better than RainCatcher (unit bias). All CSI and MAE entries of the baselines are significantly worse than those of RainCatcher (unit bias) in a paired day-block bootstrap (95%). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR).

## Table VII

**Where the skill comes from:** the same two networks under eight decodings (+60 min). Rows (1)–(2) and (4)–(5) change
only the operating point; (2) → (5) changes the training recipe (with test-time augmentation); (5) → (7) replaces the
ranking statistic at the same nominal bias; (7) → (8) moves to the CSI-optimal level.

**Nha Be** (MAE in dBZ)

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

**SEVIR** (MAE in VIL units)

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

**TAASRAD19** (MAE in dBZ)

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

<sup>\*</sup>CSI of rows (7) and (8) significantly higher, <sup>↓</sup>significantly lower, than that of row (5) in a paired day-block bootstrap (95%); unmarked entries of these rows do not differ significantly from row (5). Bias: frequency bias. MAE in dBZ (VIL units on SEVIR).

## Table VIII

**Equal-treatment experiment:** CSI at +60 min of six backbones under the plain recipe (raw regression output) and
under the full RainCatcher recipe and decoding.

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

## Table IX

**Probabilistic verification at +60 min:** exceedance head of RainCatcher (mean of eight dihedral passes) against the
member fraction of a 20-member STEPS ensemble.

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

## Table X

**Training-recipe ablation on Nha Be:** regression output before and after quantile mapping (QM). CSI<sub>20</sub>,
CSI<sub>30</sub>, and MAE at +60 min; CSI<sub>40</sub> at +30 min.

| Training variant | Raw output<br>CSI<sub>20</sub> | Raw output<br>CSI<sub>30</sub> | Raw output<br>CSI<sub>40</sub> | Raw output<br>MAE | After QM<sup>d</sup><br>CSI<sub>30</sub> | After QM<sup>d</sup><br>CSI<sub>40</sub> |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Cumulative changes to the plain U-Net*** |  |  |  |  |  |  |
| plain recipe (8 epochs, 2020–21) | 0.488 | 0.259 | 0.055 | 2.85 | 0.310 | 0.206 |
| + dihedral augmentation | 0.491 | 0.250 | 0.101 | 2.87 | 0.319 | 0.214 |
| + epochs: 8 → 16 | 0.498 | 0.261 | 0.101 | 2.93 | 0.322 | 0.218 |
| + non-validation days of 2022 | 0.504 | 0.282 | 0.128 | 2.75 | 0.334 | 0.231 |
| + weight averaging (EMA) | 0.505 | 0.284 | 0.129 | 2.73 | 0.336 | 0.236 |
| + exceedance head | 0.507 | 0.286 | 0.130 | 2.72 | 0.338 | 0.238 |
| + epochs: 16 → 32 *(RainCatcher)* | 0.508 | 0.295 | 0.139 | 2.69 | 0.343 | 0.244 |
| + epochs: 32 → 64 | 0.510 | 0.296 | 0.142 | 2.70 | 0.345 | 0.245 |
| ***Alternatives not adopted (relative to the row they modify)*** |  |  |  |  |  |  |
| six input frames<sup>a</sup> | 0.490 | 0.282 | 0.158 | 2.88 | 0.313 | 0.221 |
| intensity weight 1 + 16y<sup>a</sup> | 0.471 | 0.276 | 0.121 | 3.66 | 0.312 | 0.237 |
| soft-CSI loss<sup>a</sup> | 0.489 | 0.291 | 0.148 | 2.87 | 0.310 | 0.213 |
| wider U-Net (44 M parameters)<sup>b</sup> | 0.488 | 0.260 | 0.112 | 2.99 | 0.314 | 0.213 |
| time-of-day and season inputs<sup>c</sup> | 0.504 | 0.275 | 0.128 | 2.73 | 0.335 | 0.233 |
| multi-scale pooled loss<sup>c</sup> | 0.505 | 0.283 | 0.130 | 2.73 | 0.335 | 0.236 |
| advected frames as inputs<sup>c</sup> | 0.500 | 0.272 | 0.121 | 2.77 | 0.329 | 0.230 |
| Lagrangian residual output<sup>c</sup> | 0.483 | 0.250 | 0.127 | 2.88 | 0.304 | 0.203 |

<sup>a</sup>Modifies the plain recipe. <sup>b</sup>Modifies the augmentation row. <sup>c</sup>Modifies the weight-averaging row. <sup>d</sup>From the development-time evaluation runs; from the weight-averaging row downward and in the rows marked c, with test-time augmentation. The first row reads 0.310 here and 0.307 in Table VII, which was recomputed with the final calibration code. Each row is a single run; three seeds of the third row differ by 0.007 at 30 dBZ and 60 min (Table S4) and by 0.012 at 40 dBZ and 30 min.

## Table S1

**Network baselines at a common operating point at the other lead times of the main tables:** every baseline after
quantile mapping on the validation set, compared with RainCatcher.

**Nha Be**

| Method | CSI<br>≥20 dBZ<br>+30 min | CSI<br>≥20 dBZ<br>+120 min | CSI<br>≥40 dBZ<br>+30 min | Bias<br>≥20 dBZ<br>+30 min | Bias<br>≥20 dBZ<br>+120 min | Bias<br>≥40 dBZ<br>+30 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.581 | 0.381 | 0.212 | 0.98 | 1.00 | 0.97 |
| PredRNN | <ins>0.587</ins> | <ins>0.385</ins> | 0.214 | 0.99 | 0.99 | 0.96 |
| SimVP | 0.584 | 0.381 | <ins>0.224</ins> | 0.99 | 1.03 | 0.95 |
| RainNet | 0.583 | 0.377 | 0.207 | 0.99 | 0.97 | 0.94 |
| SmaAt-UNet | 0.582 | 0.370 | 0.168 | 1.00 | 0.96 | 0.85 |
| exPreCast | 0.569 | 0.370 | 0.152 | 0.99 | 0.96 | 0.78 |
| exPreCast, native | 0.581 | 0.365 | 0.175 | 0.99 | 0.95 | 0.88 |
| U-Net | 0.586 | 0.380 | 0.205 | 1.00 | 1.02 | 0.97 |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | 0.608 | 0.405 | 0.244 | 0.99 | 0.97 | 0.92 |
| RainCatcher, unit bias | 0.614 | 0.408 | 0.253 | 1.01 | 0.99 | 0.99 |
| RainCatcher, CSI-opt. | **0.615** | **0.412** | **0.259** | 1.04 | 1.20 | 1.27 |

**SEVIR**

| Method | CSI<br>VIL ≥16<br>+30 min | CSI<br>VIL ≥16<br>+120 min | CSI<br>VIL ≥133<br>+30 min | Bias<br>VIL ≥16<br>+30 min | Bias<br>VIL ≥16<br>+120 min | Bias<br>VIL ≥133<br>+30 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.725 | 0.521 | 0.374 | 0.98 | 0.95 | 0.97 |
| PredRNN | 0.733 | <ins>0.534</ins> | 0.378 | 0.99 | 0.95 | 0.98 |
| SimVP | 0.736 | 0.528 | <ins>0.390</ins> | 0.98 | 0.96 | 1.00 |
| RainNet | 0.724 | 0.499 | 0.375 | 0.98 | 0.95 | 0.99 |
| SmaAt-UNet | 0.734 | 0.519 | 0.382 | 0.98 | 0.97 | 0.98 |
| exPreCast | 0.700 | 0.519 | 0.347 | 0.98 | 0.95 | 1.00 |
| exPreCast, native | 0.727 | 0.530 | 0.350 | 0.99 | 0.96 | 0.97 |
| U-Net | <ins>0.738</ins> | 0.512 | <ins>0.390</ins> | 0.98 | 0.95 | 1.00 |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | 0.746 | 0.528 | **0.405**<sup>↑</sup> | 0.99 | 0.96 | 1.00 |
| RainCatcher, unit bias | **0.758** | 0.541 | 0.403 | 0.99 | 0.98 | 1.04 |
| RainCatcher, CSI-opt. | **0.758** | **0.545** | **0.405** | 0.99 | 1.06 | 1.14 |

**TAASRAD19**

| Method | CSI<br>≥20 dBZ<br>+30 min | CSI<br>≥20 dBZ<br>+120 min | CSI<br>≥40 dBZ<br>+30 min | Bias<br>≥20 dBZ<br>+30 min | Bias<br>≥20 dBZ<br>+120 min | Bias<br>≥40 dBZ<br>+30 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Network baselines after quantile mapping*** |  |  |  |  |  |  |
| ConvLSTM | 0.444 | 0.244 | 0.101 | 0.98 | 1.06 | 1.07 |
| PredRNN | 0.463 | 0.265<sup>b</sup> | 0.126 | 0.97 | 1.00 | 1.16 |
| SimVP | 0.463 | <ins>0.270</ins><sup>○†</sup> | 0.123 | 0.98 | 1.02 | 1.19 |
| RainNet | 0.456 | 0.255 | 0.121 | 0.97 | 1.01 | 1.26 |
| SmaAt-UNet | 0.443 | 0.238 | 0.111 | 0.98 | 0.96 | 1.13 |
| exPreCast | 0.398 | 0.209 | 0.067 | 0.97 | 1.01 | 1.08 |
| exPreCast, native | 0.432 | 0.233 | 0.082 | 0.95 | 0.98 | 0.92 |
| U-Net | <ins>0.468</ins> | 0.268<sup>b</sup> | <ins>0.127</ins> | 0.95 | 0.97 | 1.19 |
| ***Proposed network (full recipe)*** |  |  |  |  |  |  |
| Regression head + QM<sup>a</sup> | **0.482**<sup>○</sup> | 0.273<sup>○</sup> | 0.143 | 0.99 | 1.06 | 1.18 |
| RainCatcher, unit bias | **0.482** | 0.273 | **0.158** | 1.00 | 1.05 | 1.30 |
| RainCatcher, CSI-opt. | **0.482** | **0.275** | **0.158** | 1.10 | 1.24 | 1.55 |

The three CSI columns of Tables III–V that Table VI does not show: the light event at 30 and 120 min and the heavy event at 30 min. Each baseline output is quantile-mapped as in Table VI. Bold: best; underlined: best baseline. QM: quantile mapping. Bias: frequency bias. <sup>a</sup>Regression head of the RainCatcher network with test-time augmentation after the same quantile mapping; its unmarked CSI entries are significantly lower than those of RainCatcher (unit bias). <sup>○</sup>Paired difference to RainCatcher (unit bias) not significant. <sup>†</sup>Paired difference to RainCatcher (CSI-optimal) not significant. <sup>↑</sup>Significantly better than RainCatcher (unit bias). <sup>b</sup>Significantly lower than RainCatcher (unit bias) by the 95% interval but not after the Holm correction. All other CSI entries of the baselines are significantly lower than those of both RainCatcher variants in a paired day-block bootstrap (95%). With the 72 comparisons of Table VI, which are significant for both variants, this gives 143 of 144 significant comparisons for the unit-bias variant and 143 for the CSI-optimal variant (141 and 143 after the Holm correction).

## Table S2

**Ranking skill at a common operating point:** CSI differences with every field thresholded for unit frequency bias
(thresholds fitted on the validation set), at +30, +60, and +120 min.

| Event | Base rate (%) | Classifier − regression<br>+30 min | Classifier − regression<br>+60 min | Classifier − regression<br>+120 min | Full − plain recipe<br>+30 min | Full − plain recipe<br>+60 min | Full − plain recipe<br>+120 min |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Nha Be*** |  |  |  |  |  |  |  |
| ≥20 dBZ | 11 | +0.005 | +0.007 | +0.002 | +0.022 | +0.022 | +0.024 |
| ≥30 dBZ | 4.2 | 0.000<sup>○</sup> | 0.000<sup>○</sup> | −0.001<sup>○</sup> | +0.032 | +0.036 | +0.031 |
| ≥40 dBZ | 0.94 | +0.009 | +0.019 | +0.019 | +0.038 | +0.042 | +0.017 |
| ***SEVIR*** |  |  |  |  |  |  |  |
| VIL≥16 | 22 | +0.013 | +0.015 | +0.013 | +0.007 | +0.009 | +0.015 |
| VIL≥74 | 10 | +0.001 | +0.002 | +0.001<sup>○</sup> | +0.011 | +0.016 | +0.023 |
| VIL≥133 | 2.2 | −0.003 | −0.003 | −0.004 | +0.013 | +0.015 | +0.017 |
| VIL≥181 | 0.37 | −0.006 | +0.004 | +0.004<sup>○</sup> | +0.013 | +0.013 | +0.003<sup>○</sup> |
| ***TAASRAD19*** |  |  |  |  |  |  |  |
| ≥20 dBZ | 1.9 | −0.001<sup>○</sup> | +0.001<sup>○</sup> | +0.001<sup>○</sup> | +0.014 | +0.008 | +0.005<sup>○</sup> |
| ≥30 dBZ | 0.32 | +0.003<sup>○</sup> | +0.012 | +0.014 | +0.009 | +0.009 | −0.002<sup>○</sup> |
| ≥40 dBZ | 0.049 | +0.015 | +0.029 | +0.028 | +0.016 | +0.009 | −0.008 |

Left block: exceedance probability minus the regression head of the same network (both with test-time augmentation). Right block: that regression head minus the output of the plain U-Net, i.e., the effect of the full recipe and of the test-time augmentation on the ranking by the regression output. <sup>○</sup>Not significant (95% paired day-block bootstrap).

## Table S3

**CSI at +60 min for thresholds outside the calibrated events, and fractions skill score (FSS) at +60 min for four
neighborhood sizes.** The rain-rate thresholds follow from the Marshall–Palmer relation. On SEVIR, the six standard
levels are shown, of which 160 and 219 are not calibrated.

**Nha Be**

| Method | CSI<br>0.5 mm/h | CSI<br>2 mm/h | CSI<br>5 mm/h | CSI<br>10 mm/h | CSI<br>20 mm/h | FSS ≥30 dBZ<br>1 px | FSS ≥30 dBZ<br>5 px | FSS ≥30 dBZ<br>17 px | FSS ≥30 dBZ<br>33 px | FSS ≥40 dBZ<br>1 px | FSS ≥40 dBZ<br>5 px | FSS ≥40 dBZ<br>17 px | FSS ≥40 dBZ<br>33 px |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Persistence | 0.322 | 0.181 | 0.080 | 0.034 | 0.014 | 0.259 | 0.344 | 0.482 | 0.606 | 0.054 | 0.094 | 0.198 | 0.345 |
| Extrapolation (LK) | 0.385 | 0.228 | 0.106 | 0.048 | 0.021 | 0.316 | 0.416 | 0.571 | 0.687 | 0.079 | 0.137 | 0.287 | 0.458 |
| S-PROG | 0.439 | 0.268 | 0.126 | 0.050 | 0.016 | 0.364 | 0.435 | 0.548 | 0.644 | 0.077 | 0.108 | 0.186 | 0.292 |
| ANVIL | 0.371 | 0.244 | 0.129 | 0.065 | 0.027 | 0.345 | 0.441 | 0.591 | 0.702 | 0.105 | 0.168 | 0.321 | 0.485 |
| LINDA | 0.404 | 0.285 | 0.161 | 0.082 | 0.028 | 0.398 | 0.469 | 0.582 | 0.677 | 0.128 | 0.181 | 0.301 | 0.438 |
| STEPS, ens. mean | 0.405 | 0.255 | 0.106 | 0.022 | 0.001 | 0.348 | 0.441 | 0.558 | 0.642 | 0.027 | 0.047 | 0.095 | 0.152 |
| Plain U-Net | 0.507 | 0.333 | 0.079 | 0.002 | 0.000 | 0.411 | 0.502 | 0.628 | 0.719 | 0.001 | 0.002 | 0.003 | 0.003 |
| Plain U-Net + QM | 0.505 | 0.350 | 0.201 | 0.101 | 0.040 | 0.470 | 0.553 | 0.665 | 0.744 | 0.155 | 0.211 | 0.291 | 0.349 |
| Regression head + QM<sup>a</sup> | 0.526 | **0.385** | 0.241 | 0.142 | 0.080 | 0.511 | 0.604 | **0.723** | **0.799** | 0.223 | 0.306 | 0.419 | 0.488 |
| RainCatcher, unit bias | 0.527 | **0.385** | 0.243 | 0.157 | **0.087** | 0.511 | 0.603 | 0.722 | 0.797 | 0.253 | 0.346 | **0.479** | **0.569** |
| RainCatcher, CSI-opt. | **0.530** | **0.385** | **0.245** | **0.161** | **0.087** | **0.516** | **0.605** | 0.719 | 0.792 | **0.261** | **0.348** | 0.471 | 0.553 |

**SEVIR**

| Method | CSI<br>VIL ≥16 | CSI<br>VIL ≥74 | CSI<br>VIL ≥133 | CSI<br>VIL ≥160 | CSI<br>VIL ≥181 | CSI<br>VIL ≥219 | FSS VIL ≥74<br>1 px | FSS VIL ≥74<br>5 px | FSS VIL ≥74<br>17 px | FSS VIL ≥74<br>33 px | FSS VIL ≥133<br>1 px | FSS VIL ≥133<br>5 px | FSS VIL ≥133<br>17 px | FSS VIL ≥133<br>33 px |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Persistence | 0.480 | 0.325 | 0.109 | 0.043 | 0.023 | 0.009 | 0.491 | 0.544 | 0.628 | 0.699 | 0.196 | 0.249 | 0.354 | 0.464 |
| Extrapolation (LK) | 0.532 | 0.421 | 0.163 | 0.082 | 0.056 | 0.021 | 0.593 | 0.657 | 0.749 | 0.809 | 0.280 | 0.355 | 0.497 | 0.620 |
| S-PROG | 0.562 | 0.460 | 0.188 | 0.083 | 0.052 | 0.018 | 0.630 | 0.679 | 0.754 | 0.809 | 0.316 | 0.372 | 0.476 | 0.575 |
| ANVIL | 0.463 | 0.394 | 0.184 | 0.099 | 0.066 | 0.023 | 0.565 | 0.625 | 0.714 | 0.772 | 0.311 | 0.382 | 0.519 | 0.633 |
| LINDA | 0.543 | 0.459 | 0.218 | 0.122 | 0.082 | 0.025 | 0.629 | 0.678 | 0.755 | 0.814 | 0.358 | 0.416 | 0.526 | 0.627 |
| STEPS, ens. mean | 0.576 | 0.460 | 0.181 | 0.077 | 0.039 | 0.002 | 0.630 | 0.682 | 0.754 | 0.806 | 0.307 | 0.371 | 0.476 | 0.563 |
| Plain U-Net | 0.649 | 0.537 | 0.210 | 0.084 | 0.032 | 0.001 | 0.699 | 0.746 | 0.816 | 0.865 | 0.346 | 0.415 | 0.529 | 0.614 |
| Plain U-Net + QM | 0.644 | 0.538 | 0.281 | 0.174 | 0.137 | 0.068 | 0.700 | 0.747 | 0.817 | 0.865 | 0.439 | 0.505 | 0.609 | 0.686 |
| Regression head + QM<sup>a</sup> | 0.654 | 0.554 | 0.297 | 0.186 | 0.151 | **0.077** | 0.713 | 0.761 | 0.829 | 0.876 | 0.458 | **0.525** | **0.630** | **0.704** |
| RainCatcher, unit bias | 0.669 | 0.557 | 0.295 | 0.188 | 0.155 | **0.077** | 0.715 | **0.763** | **0.831** | **0.877** | 0.455 | 0.522 | 0.625 | 0.699 |
| RainCatcher, CSI-opt. | **0.670** | **0.559** | **0.300** | **0.189** | **0.158** | **0.077** | **0.717** | **0.763** | 0.829 | 0.874 | **0.461** | 0.524 | 0.621 | 0.689 |

**TAASRAD19**

| Method | CSI<br>0.5 mm/h | CSI<br>2 mm/h | CSI<br>5 mm/h | CSI<br>10 mm/h | CSI<br>20 mm/h | FSS ≥30 dBZ<br>1 px | FSS ≥30 dBZ<br>5 px | FSS ≥30 dBZ<br>17 px | FSS ≥30 dBZ<br>33 px | FSS ≥40 dBZ<br>1 px | FSS ≥40 dBZ<br>5 px | FSS ≥40 dBZ<br>17 px | FSS ≥40 dBZ<br>33 px |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Persistence | 0.233 | 0.090 | 0.046 | 0.026 | 0.011 | 0.137 | 0.222 | 0.368 | 0.504 | 0.043 | 0.085 | 0.191 | 0.338 |
| Extrapolation (LK) | 0.263 | 0.096 | 0.040 | 0.018 | 0.008 | 0.140 | 0.241 | 0.423 | 0.572 | 0.030 | 0.065 | 0.195 | 0.377 |
| S-PROG | 0.306 | 0.109 | 0.051 | 0.021 | 0.007 | 0.160 | 0.227 | 0.367 | 0.501 | 0.033 | 0.057 | 0.143 | 0.283 |
| ANVIL | 0.256 | 0.115 | 0.058 | 0.027 | 0.013 | 0.176 | 0.283 | 0.456 | 0.588 | 0.044 | 0.084 | 0.219 | 0.389 |
| LINDA | 0.315 | 0.150 | 0.073 | 0.040 | 0.014 | 0.216 | 0.295 | 0.432 | 0.549 | 0.068 | 0.108 | 0.215 | 0.341 |
| STEPS, ens. mean | 0.302 | 0.119 | 0.038 | 0.008 | 0.000 | 0.168 | 0.263 | 0.394 | 0.495 | 0.008 | 0.018 | 0.060 | 0.138 |
| Plain U-Net | 0.375 | 0.118 | 0.017 | 0.000 | 0.000 | 0.123 | 0.197 | 0.313 | 0.394 | 0.000 | 0.000 | 0.000 | 0.000 |
| Plain U-Net + QM | 0.404 | 0.207 | 0.122 | 0.063 | 0.021 | 0.301 | 0.399 | 0.514 | 0.585 | 0.100 | 0.146 | 0.212 | 0.253 |
| Regression head + QM<sup>a</sup> | **0.412** | 0.214 | 0.129 | 0.073 | 0.028 | 0.314 | 0.413 | 0.526 | 0.594 | 0.117 | 0.169 | 0.241 | 0.286 |
| RainCatcher, unit bias | **0.412** | 0.216 | 0.135 | 0.087 | **0.035** | **0.331** | **0.435** | **0.556** | **0.628** | **0.166** | **0.240** | **0.351** | **0.422** |
| RainCatcher, CSI-opt. | **0.412** | **0.218** | **0.138** | **0.092** | 0.031 | 0.330 | 0.421 | 0.525 | 0.585 | 0.165 | 0.215 | 0.284 | 0.328 |

Bold: best in column within a dataset. QM: quantile mapping fitted on the validation set. <sup>a</sup>Regression head of the RainCatcher network with test-time augmentation. One pixel is 0.9 km on Nha Be and 1 km on SEVIR and TAASRAD19. The CSI values at the uncalibrated thresholds are not at matched frequency bias.

## Table S4

**Robustness to the training seed and to the choice of test year.**

| Experiment | Test windows | CSI at +60 min<br>≥20 dBZ<sup>a</sup> | CSI at +60 min<br>≥30 dBZ<sup>a</sup> | CSI at +60 min<br>≥40 dBZ<sup>a</sup> |
|:--|:-:|:-:|:-:|:-:|
| ***Three training seeds, composite (min–max)*** |  |  |  |  |
| Nha Be | 2320 | 0.517–0.518 | 0.347–0.348 | 0.150–0.151 |
| SEVIR | 4106 | 0.670–0.670 | 0.559–0.559 | 0.300–0.301 |
| TAASRAD19 | 2135 | 0.380–0.381 | 0.198–0.200 | 0.088–0.091 |
| ***Three training seeds, single-head U-Net on Nha Be<sup>b</sup> (min–max)*** |  |  |  |  |
| raw output | 2320 | 0.498–0.500 | 0.261–0.288 | 0.003–0.012 |
| after quantile mapping | 2320 | 0.495–0.499 | 0.322–0.329 | 0.098–0.111 |
| ***Three training seeds, plain U-Net on SEVIR<sup>c</sup> (min–max)*** |  |  |  |  |
| raw output | 4106 | 0.648–0.651 | 0.537–0.542 | 0.210–0.246 |
| after quantile mapping | 4106 | 0.643–0.645 | 0.538–0.541 | 0.281–0.282 |
| ***Three training seeds, plain U-Net on TAASRAD19<sup>c</sup> (min–max)*** |  |  |  |  |
| raw output | 2135 | 0.334–0.347 | 0.054–0.065 | 0.000–0.000 |
| after quantile mapping | 2135 | 0.368–0.371 | 0.176–0.177 | 0.048–0.053 |
| ***Leave-one-year-out on Nha Be: RainCatcher (gain over the plain U-Net)*** |  |  |  |  |
| test year 2020 | 2026 | 0.523 (+0.035) | 0.346 (+0.094) | 0.153 (+0.134) |
| test year 2021 | 2374 | 0.505 (+0.032) | 0.328 (+0.074) | 0.142 (+0.133) |
| test year 2022 | 2004 | 0.506 (+0.027) | 0.349 (+0.075) | 0.146 (+0.143) |
| test year 2023 | 2320 | 0.518 (+0.029) | 0.348 (+0.089) | 0.150 (+0.149) |

<sup>a</sup>VIL 16, 74, and 133 on SEVIR. <sup>b</sup>Third row of Table X (training years only, augmentation, 16 epochs, no weight averaging), development-time evaluation. <sup>c</sup>The U-Net of Tables IV–VI (plain recipe) and two further seeds of it. Every leave-one-year-out gain is significant (95% paired day-block bootstrap). In each fold, two of the other years are training years, and every fifth of the days with data of the third (2023, or 2022 when 2023 is tested) forms the validation set; the network, the quantile maps, and the thresholds are refitted without access to the test year.
