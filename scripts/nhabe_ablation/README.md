# Recipe ablation on Nha Be

These scripts ran the first experiments of the paper, on the Nha Be data only. They are **not needed to use
RainCatcher**: [`scripts/train.py`](../train.py) and [`scripts/score.py`](../score.py) train and score every network
on all three datasets. The scripts are kept so that each run of the paper can be repeated with the code that produced
it. They need the Nha Be archive, which is not distributed with this repository ([docs/DATA.md](../../docs/DATA.md)).

| Scripts | Experiment | Output |
|:--|:--|:--|
| `train_baselines.py`, `eval_baselines.py` | One network with the plain recipe: the six network baselines on Nha Be, and the first row of Table X | `results/cmp/` |
| `train_recipe.py`, `eval_recipe.py`, `summarize_recipe.py` | Changes to the training of the single-head U-Net: augmentation, epochs, loss, input frames, network width, the non-validation days of 2022 | `results/imp/` |
| `train_design.py`, `eval_design.py`, `summarize_design.py` | Changes to the network under the full recipe: weight averaging, exceedance head, inputs, outputs, loss. The run with `--ema 0.999 --cls --epochs 32` is RainCatcher on Nha Be | `results/v3/` |

The commands are steps 1–3 of [docs/REPRODUCE.md](../../docs/REPRODUCE.md). Table X of the article
([docs/RESULTS.md](../../docs/RESULTS.md#table-x)) reports the runs. For the main tables, `scripts/score.py --ds nhabe`
scores the same checkpoints; it looks for them in the three output folders.

The names of the output folders and of the runs (`v3_cls_e32`, `unet_aug16`, …) are the labels of the paper's runs,
which the analysis scripts look for. They are not versions of the code.
