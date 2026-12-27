# Reproducing the tables of the paper

This page lists every command behind the tables of the RainCatcher paper: Tables I–X of the article and Tables S1–S4
of the supplement. With the data of [DATA.md](DATA.md), every method can be retrained and rescored, and the numbers of
the tables can be regenerated and compared with [`expected/`](../expected). The tables themselves are in
[RESULTS.md](RESULTS.md).

What is **not** in this repository: the code that draws the figures, the queue scripts that ran the experiments, the
manuscript, trained network weights, and the score files of the original runs. The commands that the queue scripts
executed are listed below with the arguments that each run recorded.

## Setup

    cd RainCatcher                       # the repository root: every command below is run from here
    pip install -r requirements.txt      # plus a CUDA build of torch for your GPU
    python scripts/get_exprecast.py      # only for the exPreCast runs: writes raincatcher/exprecast.py (see the main page)

The data folder `RainCatcher_data` is expected next to the repository, or at the path given by the environment
variable `RAINCATCHER_DATA`. `scripts/download_data.py` and `scripts/prepare_data.py` download and convert the two
public datasets ([DATA.md](DATA.md)). All outputs go to `results/` (created on first use) and `analysis/out/`; the
tables go to `tables/`. Git ignores these folders.

Hardware used: one NVIDIA RTX 4090 (24 GB), 64 CPU cores, 440 GB RAM. The training scripts hold all training frames
in RAM (Nha Be about 15 GB, TAASRAD19 about 9 GB, SEVIR about 45 GB), so the SEVIR runs need roughly 64 GB of RAM.
A 16 GB GPU suffices if the micro-batch is set to 8 or less (`--mb`, or the third argument of
`scripts/nhabe_ablation/train_baselines.py`); the effective batch stays 16 through gradient accumulation. The training
scripts use bfloat16 autocast and, where the run record says so, `torch.compile`.

## Which run feeds which table

| Table | Content | Produced by (steps below) |
|:--|:--|:--|
| I | Datasets and protocol | data, training records of the plain U-Net and RainCatcher (steps 1, 3 and 5) |
| II | Methods, parameters, inference time | the record of every scoring run (steps 4–5) |
| III–V | Main results on Nha Be, SEVIR, TAASRAD19 | steps 4–5 (all methods), step 6a (decoding rows) |
| VI | Network baselines at a common operating point | step 6b, with rows of step 6a and step 5 |
| VII | Where the skill comes from (decodings of the same two networks) | step 6a |
| VIII | Equal treatment of six backbones | step 5 (plain and full recipe) |
| IX | Probabilistic verification | step 5 (RainCatcher) and step 6c (STEPS member counts) |
| X | Training-recipe ablation on Nha Be | steps 1–3 |
| S1 | Network baselines at a common operating point, the other lead times of Tables III–V | step 6b, with rows of step 6a and step 5 |
| S2 | Ranking skill at a common operating point | step 6a, step 6b |
| S3 | CSI at thresholds outside the calibrated events | steps 4–5 |
| S4 | Training seeds and leave-one-year-out | step 2 (U-Net seeds), step 3, step 4 (folds), step 5 (seeds, folds), steps 6d–6e |

`analysis/make_stats.py` (step 7) needs the outputs of all steps; it stops at the first missing file. For a partial
reproduction, compare the line that every scoring run prints at its end (CSI at 30/60/120 min, MAE at 60 min, …)
with the tables, or with `expected/stats.json`.

**Run names.** The commands use the run names (tags) of the paper, because the analysis scripts look for these names.
`<ds>` is `nhabe`, `sevir` or `taasrad`. RainCatcher is the dual-head U-Net decoded as a composite
(`--tta --calib --cls`): tag `v3_cls_e32` on Nha Be (trained by `scripts/nhabe_ablation/train_design.py`), `v4_cls` on
SEVIR and TAASRAD19 (trained by `scripts/train.py`, whose default full recipe is the recipe of that run; seeds 1 and 2
on Nha Be were also trained with `scripts/train.py`). Plain-recipe baselines have the bare architecture name (`unet`,
`rainnet`, …), full-recipe backbones end in `_full`, and `exprecast_native` is exPreCast trained with the recipe of
its authors.

The prefixes `v3_` and `v4_` of the run names and the result folders `results/cmp`, `results/imp` and `results/v3` of
the Nha Be ablation are labels from the time of the experiments. They are not versions of the code: there is one
trainer (`scripts/train.py`) and one scorer (`scripts/score.py`), and `scripts/nhabe_ablation/` holds the Nha Be-only
scripts of steps 1–3. In the code, the validation set is called `holdout` / `hold_year`, and the run records call the
plain recipe `r1`.

## Step by step

Approximate times are those of the original runs on the hardware above (some ran two at a time on one GPU).
Altogether about 175 GPU hours of training, 10 GPU hours of scoring, and 48 hours of the pysteps methods on 48 cores
(steps 4 and 6c).

### Step 1 — Nha Be, plain-recipe networks (Table X reference row; baselines of Table III) — about 9 GPU h

The scripts of steps 1–3 are in `scripts/nhabe_ablation/`. `train_baselines.py <model> <epochs> <micro-batch>` trains
on 2020–21 and selects the epoch on 2022; the checkpoint goes to `results/cmp/<model>/`. `eval_baselines.py` scores it
in the format of the ablation tables.

    A=scripts/nhabe_ablation
    python $A/train_baselines.py unet 8 16
    python $A/train_baselines.py rainnet 8 16
    python $A/train_baselines.py smaat_unet 8 16
    python $A/train_baselines.py convlstm 8 8
    python $A/train_baselines.py simvp 8 8
    python $A/train_baselines.py predrnn 8 4
    python $A/eval_baselines.py unet best.pt

### Step 2 — Nha Be, recipe ablation part 1 (Table X) — about 6 GPU h

`train_recipe.py` → `results/imp/<tag>/`; `eval_recipe.py` scores the raw output (`--name <tag>`) and the output after
quantile mapping fitted on the validation set (`--name <tag>_qm --calib`).

    A=scripts/nhabe_ablation
    python $A/train_recipe.py --tag unet_aug        --model unet --aug --compile
    python $A/train_recipe.py --tag unet_csi        --model unet --loss csi --compile
    python $A/train_recipe.py --tag unet_w16        --model unet --loss w16 --compile
    python $A/train_recipe.py --tag unet_nin6       --model unet --n_in 6 --compile
    python $A/train_recipe.py --tag unet_aug16      --model unet --aug --epochs 16 --compile
    python $A/train_recipe.py --tag unet_big_aug    --model unet --ch 96,192,384,768,768 --aug --compile
    python $A/train_recipe.py --tag unet_aug16_s1   --model unet --aug --epochs 16 --seed 1 --compile
    python $A/train_recipe.py --tag unet_aug16_s2   --model unet --aug --epochs 16 --seed 2 --compile
    python $A/train_recipe.py --tag unet_2022_aug16 --model unet --train2022 --aug --epochs 16 --compile
    python $A/train_recipe.py --tag unet_2022_aug16_ft_csi --model unet --train2022 --init results/imp/unet_2022_aug16/best.pt --loss csi --aug --epochs 3 --lr 5e-5 --pct_start 0.2 --compile

    for t in unet_aug unet_csi unet_w16 unet_nin6 unet_aug16 unet_big_aug unet_aug16_s1 unet_aug16_s2 unet_2022_aug16; do
        python $A/eval_recipe.py --name $t --members $t
        python $A/eval_recipe.py --name ${t}_qm --members $t --calib
    done
    python $A/eval_recipe.py --name unet_qm --members unet --calib      # the plain U-Net of step 1
    python $A/summarize_recipe.py                                          # -> results/imp/summary.md

(`unet_2022_aug16_ft_csi` is only used for the confirmation-set numbers of step 3.)

### Step 3 — Nha Be, recipe ablation part 2 and RainCatcher on Nha Be (Table X; RainCatcher of Table III) — about 12 GPU h

`train_design.py` → `results/v3/<tag>/`; `eval_design.py` scores it. The row `v3_cls_e32` is RainCatcher on Nha Be
(seed 0).

    A=scripts/nhabe_ablation
    python $A/train_design.py --tag v3_ema     --ema 0.999 --compile
    python $A/train_design.py --tag v3_motion  --ema 0.999 --motion --compile
    python $A/train_design.py --tag v3_cls     --ema 0.999 --cls --compile
    python $A/train_design.py --tag v3_adv     --ema 0.999 --adv --compile
    python $A/train_design.py --tag v3_tod     --ema 0.999 --tod --compile
    python $A/train_design.py --tag v3_ms      --ema 0.999 --loss ms --compile
    python $A/train_design.py --tag v3_cls_e32 --ema 0.999 --cls --epochs 32 --compile
    python $A/train_design.py --tag v3_cls_e64 --ema 0.999 --cls --epochs 64 --compile

    for t in v3_ema v3_motion v3_cls v3_adv v3_tod v3_ms v3_cls_e32 v3_cls_e64; do
        python $A/eval_design.py --name $t --members $t
        python $A/eval_design.py --name ${t}__qm_tta --members $t --tta --calib
    done
    # confirmation set (the untouched 2023 windows, offset 2): -> results/v3_confirm/
    CONFIRM=1 python $A/eval_design.py --name unet_2022_aug16_ft_csi__qm_tta --members unet_2022_aug16_ft_csi --tta --calib
    CONFIRM=1 python $A/eval_design.py --name v3_cls__cls_qm_tta     --members v3_cls     --tta --cls --calib
    CONFIRM=1 python $A/eval_design.py --name v3_cls_e32__cls_qm_tta --members v3_cls_e32 --tta --cls --calib
    python $A/summarize_design.py                                           # -> results/v3/summary.md

The original runs also scored `__tta`, `__cls_tta` and `__cls_qm_tta` of every tag; the tables do not use them.

### Step 4 — pysteps methods, all datasets (Tables II–V, IX, S3, S4) — about 40 h on 48 cores

`scripts/score_pysteps.py` runs persistence, Lucas–Kanade extrapolation, S-PROG, ANVIL, STEPS (20 members; the member
fraction is also scored as a probability) and LINDA on the test windows → `results/<ds>/score/<method>.npz`.
The pool needs one thread per process (the script sets it); `NPROC` sets the number of processes. LINDA is slow
(about 10 min per window and process), so it is a separate call.

The runs of the paper used pysteps 1.21.5. Two settings of the script matter when its scores are compared with those of
another implementation. ANVIL is run with a window radius of 25 pixels for its localized parameters
(`ar_window_radius=25`; the default of the library is 50). Where a method raises an error on a window, the script
scores the persistence forecast of that window in its place. This is the case for LINDA where it finds no rain feature
in the input (89 of the 2,320 test windows on Nha Be, 785 of 4,106 on SEVIR, and 6 of 2,135 on TAASRAD19) and for S-PROG
on 92 SEVIR windows; persistence, the extrapolation, ANVIL, and STEPS did not fail on any test window.

    for ds in nhabe sevir taasrad; do
        NPROC=48 python scripts/score_pysteps.py --ds $ds --methods persistence,lk,sprog,anvil,steps
        NPROC=48 python scripts/score_pysteps.py --ds $ds --methods linda
    done
    # leave-one-year-out folds on Nha Be (Table S4)
    NPROC=36 python scripts/score_pysteps.py --ds nhabe --methods persistence,sprog --train_years 2020,2021 --hold_year 2023 --test_year 2022 --suffix _loyo22
    NPROC=36 python scripts/score_pysteps.py --ds nhabe --methods persistence,sprog --train_years 2020,2022 --hold_year 2023 --test_year 2021 --suffix _loyo21
    NPROC=36 python scripts/score_pysteps.py --ds nhabe --methods persistence,sprog --train_years 2021,2022 --hold_year 2023 --test_year 2020 --suffix _loyo20

### Step 5 — networks on all datasets (Tables I–V, VIII, IX, S3, S4) — about 150 GPU h

`scripts/train.py` trains one network: `--plain` = plain recipe (training years only, no augmentation, regression
head only, 8 epochs; `--r1` is the earlier spelling of this flag and still works); `--cls` without `--plain` = full
recipe (training years + non-validation days, dihedral augmentation, weight averaging, exceedance head, 32 epochs);
`--native` = exPreCast with its authors' recipe. Output: `results/<ds>/<tag>/`. `scripts/score.py` scores a checkpoint
on the test set → `results/<ds>/score/<name>.npz`; `--tta` = mean of the 8 dihedral passes, `--calib` = quantile
mapping fitted on the validation set, `--cls` = composite decoding with CSI-optimal probability thresholds fitted on
the validation set. On Nha Be it also looks for the tag in `results/v3/`, `results/imp/` and `results/cmp/`
(steps 1–3). The default micro-batch is 16 (`--mb`).

The exPreCast runs (`--arch exprecast`, and the scoring of their tags) need `raincatcher/exprecast.py`, which
`python scripts/get_exprecast.py` writes.

    T="python scripts/train.py"; SC="python scripts/score.py"

**Nha Be**

    # plain-recipe baselines of step 1, RainCatcher of step 3
    for m in unet rainnet smaat_unet convlstm predrnn simvp; do $SC --ds nhabe --name $m --members $m; done
    $SC --ds nhabe --name v3_cls_e32 --members v3_cls_e32
    $SC --ds nhabe --name v3_cls_e32__tta --members v3_cls_e32 --tta
    $SC --ds nhabe --name v3_cls_e32__cls_qm_tta --members v3_cls_e32 --tta --calib --cls
    # RainCatcher, two further seeds
    $T --ds nhabe --arch unet --tag v3_cls_e32_s1 --cls --epochs 32 --compile --seed 1
    $T --ds nhabe --arch unet --tag v3_cls_e32_s2 --cls --epochs 32 --compile --seed 2
    # exPreCast: authors' recipe, plain recipe, full recipe
    $T --ds nhabe --arch exprecast --tag exprecast_native --native --epochs 32 --mb 8
    $T --ds nhabe --arch exprecast --tag exprecast --plain --mb 8
    $T --ds nhabe --arch exprecast --tag exprecast_full --cls --epochs 32 --mb 8
    # full recipe on the other backbones (RainNet also with seeds 1 and 2)
    $T --ds nhabe --arch rainnet    --tag rainnet_full    --cls --epochs 32 --compile
    $T --ds nhabe --arch rainnet    --tag rainnet_full_s1 --cls --epochs 32 --compile --seed 1
    $T --ds nhabe --arch rainnet    --tag rainnet_full_s2 --cls --epochs 32 --compile --seed 2
    $T --ds nhabe --arch smaat_unet --tag smaat_full      --cls --epochs 32 --mb 8
    $T --ds nhabe --arch simvp      --tag simvp_full      --cls --epochs 32 --mb 8
    $T --ds nhabe --arch convlstm   --tag convlstm_full   --cls --epochs 32 --mb 8
    # leave-one-year-out folds (the fold "test 2023" is the main experiment)
    $T --ds nhabe --arch unet --tag loyo22_cls --cls --epochs 32 --compile --train_years 2020,2021 --hold_year 2023 --test_year 2022
    $T --ds nhabe --arch unet --tag loyo22_r1  --plain --compile             --train_years 2020,2021 --hold_year 2023 --test_year 2022
    $T --ds nhabe --arch unet --tag loyo21_cls --cls --epochs 32 --compile --train_years 2020,2022 --hold_year 2023 --test_year 2021
    $T --ds nhabe --arch unet --tag loyo21_r1  --plain --compile             --train_years 2020,2022 --hold_year 2023 --test_year 2021
    $T --ds nhabe --arch unet --tag loyo20_cls --cls --epochs 32 --compile --train_years 2021,2022 --hold_year 2023 --test_year 2020
    $T --ds nhabe --arch unet --tag loyo20_r1  --plain --compile             --train_years 2021,2022 --hold_year 2023 --test_year 2020

    for m in exprecast_native exprecast exprecast_full rainnet_full smaat_full simvp_full convlstm_full loyo22_r1 loyo21_r1 loyo20_r1; do
        $SC --ds nhabe --name $m --members $m
    done
    for m in v3_cls_e32_s1 v3_cls_e32_s2 exprecast_full rainnet_full rainnet_full_s1 rainnet_full_s2 smaat_full simvp_full convlstm_full loyo22_cls loyo21_cls loyo20_cls; do
        $SC --ds nhabe --name ${m}__cls_qm_tta --members $m --tta --calib --cls
    done
    $SC --ds nhabe --name rainnet_full__tta --members rainnet_full --tta

**SEVIR**

    $T --ds sevir --arch unet       --tag unet       --plain --mb 8 --compile
    $T --ds sevir --arch rainnet    --tag rainnet    --plain --mb 8 --compile
    $T --ds sevir --arch smaat_unet --tag smaat_unet --plain --mb 8
    $T --ds sevir --arch simvp      --tag simvp      --plain --mb 4
    $T --ds sevir --arch convlstm   --tag convlstm   --plain --mb 4
    $T --ds sevir --arch predrnn    --tag predrnn    --plain --mb 2
    $T --ds sevir --arch exprecast  --tag exprecast  --plain --mb 4
    $T --ds sevir --arch exprecast  --tag exprecast_native --native --epochs 32 --mb 4
    $T --ds sevir --arch unet       --tag v4_cls     --cls --epochs 32 --mb 8 --compile               # RainCatcher
    $T --ds sevir --arch unet       --tag v4_cls_s1  --cls --epochs 32 --mb 8 --compile --seed 1
    $T --ds sevir --arch unet       --tag v4_cls_s2  --cls --epochs 32 --mb 8 --compile --seed 2
    $T --ds sevir --arch rainnet    --tag rainnet_full   --cls --epochs 32 --mb 8 --compile
    $T --ds sevir --arch simvp      --tag simvp_full     --cls --epochs 32 --mb 4
    $T --ds sevir --arch convlstm   --tag convlstm_full  --cls --epochs 32 --mb 4
    $T --ds sevir --arch smaat_unet --tag smaat_full     --cls --epochs 32 --mb 4
    $T --ds sevir --arch exprecast  --tag exprecast_full --cls --epochs 32 --mb 4

**TAASRAD19**

    $T --ds taasrad --arch unet       --tag unet       --plain --compile
    $T --ds taasrad --arch rainnet    --tag rainnet    --plain --compile
    $T --ds taasrad --arch smaat_unet --tag smaat_unet --plain
    $T --ds taasrad --arch simvp      --tag simvp      --plain --mb 8
    $T --ds taasrad --arch convlstm   --tag convlstm   --plain --mb 8
    $T --ds taasrad --arch predrnn    --tag predrnn    --plain --mb 4
    $T --ds taasrad --arch exprecast  --tag exprecast  --plain --mb 8
    $T --ds taasrad --arch exprecast  --tag exprecast_native --native --epochs 32 --mb 8
    $T --ds taasrad --arch unet       --tag v4_cls     --cls --epochs 32 --compile                    # RainCatcher
    $T --ds taasrad --arch unet       --tag v4_cls_s1  --cls --epochs 32 --compile --seed 1
    $T --ds taasrad --arch unet       --tag v4_cls_s2  --cls --epochs 32 --compile --seed 2
    $T --ds taasrad --arch rainnet    --tag rainnet_full   --cls --epochs 32 --compile
    $T --ds taasrad --arch simvp      --tag simvp_full     --cls --epochs 32 --mb 8
    $T --ds taasrad --arch convlstm   --tag convlstm_full  --cls --epochs 32 --mb 8
    $T --ds taasrad --arch smaat_unet --tag smaat_full     --cls --epochs 32 --mb 8
    $T --ds taasrad --arch exprecast  --tag exprecast_full --cls --epochs 32 --mb 8

**Scoring on SEVIR and TAASRAD19**

    for ds in sevir taasrad; do
        for m in unet rainnet smaat_unet simvp convlstm predrnn exprecast exprecast_native v4_cls exprecast_full; do
            $SC --ds $ds --name $m --members $m
        done
        $SC --ds $ds --name v4_cls__tta --members v4_cls --tta
        for m in v4_cls v4_cls_s1 v4_cls_s2 rainnet_full simvp_full convlstm_full smaat_full exprecast_full; do
            $SC --ds $ds --name ${m}__cls_qm_tta --members $m --tta --calib --cls
        done
    done

### Step 6 — analyses of the paper (Tables III–VII, IX, S1, S2, S4) — about 9 GPU h (7 h of it the trainings of 6d and 6f) and 7.5 h on 48 cores (6c)

These scripts read the checkpoints and score files of steps 1–5 and write only to `analysis/out/`.

    # 6a. decodings of RainCatcher and the plain U-Net (rows of Tables III-VII and S1, histograms for Table S2);
    #     re-checks that it reproduces the stored scores unet, <ours>, <ours>__tta and <ours>__cls_qm_tta
    for ds in nhabe sevir taasrad; do python analysis/decoding_study.py --ds $ds; done
    # 6b. every network baseline after quantile mapping on the validation set (Tables VI and S1) and threshold sweeps (Table S2)
    for ds in nhabe sevir taasrad; do python analysis/baseline_qm.py --ds $ds --sweep; done
    # 6c. exact STEPS member counts (Table IX; works around the half-precision member fraction of step 4)
    for ds in taasrad nhabe sevir; do NPROC=48 python analysis/steps_prob.py --ds $ds; done
    # 6d. two further seeds of the plain U-Net baseline on SEVIR and TAASRAD19 (Table S4)
    for ds in sevir taasrad; do
        python analysis/seed_study.py --ds $ds --seed 1
        python analysis/seed_study.py --ds $ds --seed 2
        python analysis/baseline_qm.py --ds $ds --tags unet,unet_s1,unet_s2 --no_level --extra_root analysis/out/seeds/results/$ds --out analysis/out/seeds
    done
    # 6e. regression head of the three RainCatcher seeds after quantile mapping (attribution check of Table VII, Table S4)
    for t in v3_cls_e32 v3_cls_e32_s1 v3_cls_e32_s2; do python analysis/seed_reg.py --ds nhabe --tag $t; done
    for ds in sevir taasrad; do for t in v4_cls v4_cls_s1 v4_cls_s2; do python analysis/seed_reg.py --ds $ds --tag $t; done; done
    # 6f. weight of the classification loss on TAASRAD19 (quoted in the text): a quarter and four times the default
    for lam in 250 4000; do
        python analysis/lambda_study.py train --ds taasrad --lam $lam
        python analysis/lambda_study.py score --ds taasrad --lam $lam --what cls
        python analysis/lambda_study.py score --ds taasrad --lam $lam --what reg
    done
    mkdir -p analysis/out/lam/results/taasrad/v4_cls && cp results/taasrad/v4_cls/best.pt results/taasrad/v4_cls/meta.json analysis/out/lam/results/taasrad/v4_cls/
    python analysis/lambda_study.py score --ds taasrad --lam 1000 --tag v4_cls --what reg     # the reference, scored the same way

### Step 7 — numbers and tables

    python analysis/make_stats.py      # -> analysis/out/stats.json (every number of the paper; 4–6 min on 64 cores)
    python analysis/make_tables.py     # -> tables/<name>.tex and tables/tables.json

Table files: `data` = I, `methods` = II, `main_nhabe`/`main_sevir`/`main_taasrad` = III/IV/V, `common` = VI,
`ladder` = VII, `equal` = VIII, `prob` = IX, `recipe` = X, `common_other` = S1, `ranking` = S2, `fss` = S3,
`robust` = S4. Their notes contain LaTeX references to the manuscript (`\ref{tab:...}`, `\ref{M-...}`,
`\ref{S-...}`, `\ref{sup:...}`), which only resolve there.
Compare with `expected/`; `analysis/make_stats.py` uses a seeded bootstrap, so the same score files always give the
same `stats.json`.

## What to expect when rerunning

- **Scoring an existing checkpoint** is repeatable on the same kind of GPU. Of twelve outputs of the paper that were
  computed again, eleven equal the stored files exactly and one agrees to 2e-5 in CSI (see
  [What was checked](#what-was-checked)). The pysteps methods are deterministic (STEPS uses the window index as seed).
- **Retraining** does not give bit-identical networks (training on the GPU is not deterministic). Expect differences
  of a few thousandths in CSI: the three seeds of RainCatcher agree within 0.003 CSI at 60 min, while three seeds of
  the plain-recipe U-Net differ by up to 0.035–0.038 in raw CSI and by at most 0.008 after quantile mapping.
  Significance statements of the paper come from a day-block bootstrap over test days and do not cover the training
  seed.
- Inference times (Table II) depend on the hardware and on what else runs on the GPU.
- `scripts/score_pysteps.py` passes the STEPS member fraction to the verifier in half precision, so the probability
  scores it stores for STEPS cover only 12 of the 20 decision levels. Table IX uses the exact member counts of
  `analysis/steps_prob.py` instead (step 6c). The scorer was left unchanged so that it matches the runs of the paper.
- On SEVIR, pixels with the missing-data code are left out of every score ([DATA.md](DATA.md)). For the paper, STEPS
  and LINDA on SEVIR were rerun under this rule only on the 325 affected windows and spliced into the stored score
  files. The other windows are the same under both rules, and pysteps is deterministic, so a full run of step 4 gives
  the same files. The inference times of Table II come from the original runs.

## Where this code comes from

The code is the code that produced the paper. Relative to the project in which the experiments ran, it has these
changes only:

- **Names.** Files, three classes, and one flag were renamed so that they say what they do. The statements of the code
  are otherwise the same (compared token by token, see below). Run names, result folders, file formats, and the
  entries of the run records are unchanged, so the checkpoints and score files of the original runs work with this
  code.

  <details>
  <summary>Names in the project of the paper</summary>

  | In the project | Here |
  |:--|:--|
  | `scripts/55_train.py`, `51_score.py` | `scripts/train.py`, `score.py` |
  | `scripts/53_classical.py`, `54_prep_ext.py` | `scripts/score_pysteps.py`, `prepare_data.py` |
  | `scripts/10_train.py`, `11_eval.py` | `scripts/nhabe_ablation/train_baselines.py`, `eval_baselines.py` |
  | `scripts/20_train_v2.py`, `21_eval_v2.py`, `23_compare_imp.py` | `scripts/nhabe_ablation/train_recipe.py`, `eval_recipe.py`, `summarize_recipe.py` |
  | `scripts/30_train_v3.py`, `31_eval_v3.py`, `33_compare_v3.py` | `scripts/nhabe_ablation/train_design.py`, `eval_design.py`, `summarize_design.py` |
  | `raincatcher/v3.py`, `model.py`, `zoo.py` | `raincatcher/core.py`, `unet.py`, `backbones.py` |
  | `raincatcher/improve.py`, `data.py` | `raincatcher/utils.py`, `nhabe.py` |
  | `raincatcher/verify2.py`, `verify.py` | `raincatcher/verification.py`, `contingency.py` |
  | classes `UNetV3`, `DualZoo`, `Legacy` | `DualHeadUNet`, `DualHeadBackbone`, `SingleHead` |
  | flag `--r1` of the trainer | `--plain` (`--r1` still works) |

  The numbers and the suffixes `_v2` and `_v3` marked the order in which the scripts were written during the project.
  </details>

- **Data paths.** `raincatcher/nhabe.py`, `raincatcher/datasets.py`, and `scripts/prepare_data.py` read and write all
  data in the separate folder `RainCatcher_data` (one subfolder per dataset). The analysis scripts take the
  repository root as the parent of `analysis/` and write the tables to `tables/`. Usage lines and comments name the
  new paths.
- **Summaries.** `summarize_recipe.py` and `summarize_design.py` skip reference rows whose runs are not included here
  instead of stopping; the tables do not use these rows.
- **exPreCast.** `raincatcher/exprecast.py` is not included, because the official exPreCast repository has no license.
  `scripts/get_exprecast.py` writes it from that repository, and `raincatcher/backbones.py` names this script if the
  file is missing.
- **Tables and comments (25 December 2026).** `analysis/make_tables.py` is the table generator of the manuscript of
  24 December 2026, which has 14 tables: the recipe ablation is Table X of the article, and Table S1 is new. The notes
  of Tables I and S4 state the rule for the validation days as the manuscript was corrected on 25 December (every
  fifth of the days *that have data*), and four comments in `raincatcher/datasets.py`, `raincatcher/core.py`, and
  `scripts/nhabe_ablation/train_recipe.py` were reworded in the same way; two docstrings there name the recipe
  ablation by its new number. Two comments in `scripts/get_exprecast.py` described the schedule of the exPreCast loss
  the wrong way round and were corrected. No statement of the code that trains or scores a network was changed.
- **Download script (27 December 2026).** `scripts/download_data.py` was written for this repository. In the project,
  the archives of SEVIR and TAASRAD19 had been downloaded with shell commands. The script fetches the same files and
  compares each with the copy that the paper used.

Not included, because the tables do not depend on them: the figure scripts, the case-study forecasts of the figures,
and the exploratory runs of the project that the paper does not report.

## What was checked

**The code of the paper** (18 and 20 December 2026, on the workstation of the original runs, before the exPreCast file
was taken out and the files were renamed; the scripts are named here by their present names):

1. *Tables from scores.* With the score files and analysis outputs of the original runs in `results/` and
   `analysis/out/`, step 7 reproduced `expected/stats.json` and the 13 tables that the manuscript then had, byte for
   byte.
2. *Methods from checkpoints.* With stored checkpoints (RainCatcher and the plain U-Net on TAASRAD19, the plain U-Net
   on Nha Be and on SEVIR), `scripts/score.py`, `analysis/decoding_study.py`, `analysis/baseline_qm.py`, and
   `eval_baselines.py` reproduced the stored outputs exactly, including the quantile maps and the probability
   thresholds fitted on the validation set. The only difference was in the last digits of the power spectra that the
   decoding study writes for a figure (relative 4e-15).
3. *pysteps.* Persistence on TAASRAD19 gave identical contingency counts; the sums of absolute errors differed in the
   7th significant digit, which changes the MAE by less than 1e-8.
4. *Training.* A 30-step run of `scripts/train.py` ran through training, validation, and checkpointing. The full
   retraining (about 175 GPU hours) was not repeated.

**This repository** (22 December 2026, same workstation, in a scratch copy with copies of the stored checkpoints):

1. *Same statements.* The code files were written from the checked code by a script that applies the new names.
   Compared with the checked code token by token (comments and docstrings aside), 9 of the 30 files are identical and
   the other 21 differ in 106 places. Of these, 88 are the new names of modules, classes, and import aliases and the
   path set-up of the scripts that moved one folder down; 9 are script names inside messages and inside the command
   lines that three analysis scripts pass on; 3 are the flag `--plain`; 3 are the wording of error messages; 2 are
   the exPreCast import of `raincatcher/backbones.py`; 1 is the title line of a summary. All 278 import statements
   of the 31 files find their module and their names. (Since 25 December 2026, `analysis/make_tables.py` differs as
   well; see the update below.)
2. *exPreCast.* `scripts/get_exprecast.py` downloaded the official file and wrote `raincatcher/exprecast.py` (the
   download before the renaming, a second run from the downloaded copy with `--src` after it). The result differs
   from the file used for the paper only in comments: its header and two lines that name `raincatcher/backbones.py`
   (and, since 25 December 2026, the description of the loss schedule; see the update below).
3. *Scores from stored checkpoints.* Twelve outputs of the paper were computed again and compared with the stored
   files, array by array and column by column:

   | Script | Dataset | Outputs | Against the stored files |
   |:--|:--|:--|:--|
   | `scripts/score.py` | TAASRAD19 | `unet`, `v4_cls__cls_qm_tta`, `exprecast` (with the file of check 2) | identical |
   | `scripts/score.py` | Nha Be | `unet`, `v3_cls_e32`, `v3_cls_e32_s1__cls_qm_tta` | identical |
   | `scripts/score.py` | Nha Be | `v3_cls_e32__cls_qm_tta` | CSI within 2.3e-5 |
   | `eval_baselines.py` | Nha Be | `unet` | identical |
   | `eval_recipe.py` | Nha Be | `unet_aug`, `unet_aug_qm` | identical |
   | `eval_design.py` | Nha Be | `v3_cls_e32`, `v3_cls_e32__qm_tta` | identical |

   "Identical" includes the quantile maps and the probability thresholds where the run fits them. The rows that
   `summarize_recipe.py` and `summarize_design.py` wrote from these outputs equal those of the stored summaries.

   The stored file `v3_cls_e32__cls_qm_tta` (RainCatcher on Nha Be) is the one output that was not reproduced bit for
   bit. The probability thresholds are identical, the quantile maps differ at 53 of 13,092 values by at most
   0.03 dBZ, and no CSI differs by more than 2.3e-5, so none changes in the third decimal. Of the 1,032 summary
   scores of the file, 5 (POD, FAR, bias, or FSS at single lead times and thresholds) change by one unit in the third
   decimal. The renaming is not the cause: on the same day, the checked code under its old names gave a file
   identical to that of this repository, and the same command reproduced the stored file of the second seed exactly.
   The stored file dates from 26 October 2026 and is the earliest network score file on Nha Be; what differed in
   that run is not known.
4. *Tables.* `analysis/make_tables.py` reproduced the 13 tables that `expected/tables/` then held byte for byte from
   `expected/stats.json` (repeated for the 14 tables on 25 December 2026; see the update below).
5. *Example.* The Python example of the main page ran as printed. On six test windows, its forecasts agree with those
   of the scorer except for the effect of the arithmetic (float32 on the CPU against bfloat16 on the GPU): fewer than
   0.1 % of the pixel decisions differ.
6. *Training.* Short runs went through training, validation, and checkpointing: `scripts/train.py` with the full
   recipe and with `--plain` on TAASRAD19 (30 steps each; `scripts/score.py` then scored both checkpoints),
   `train_recipe.py` and `train_design.py` (20 steps each), and `train_baselines.py` (one epoch of the U-Net).
   `--plain` and `--r1` parse to the same arguments, and the run record of a `--plain` run has the entry
   `recipe: "r1"` that the analysis scripts look for.

**Update of 25 December 2026** (tables and comments; see [Where this code comes from](#where-this-code-comes-from)):

1. *Same statements.* The code files were written again by the same script. Token by token, 29 of the 30 files are as
   in check 1 above. `analysis/make_tables.py` now differs from the checked code in 8 places: the function of
   Table S1 and its call, the notes of Tables I, IX, X, and S4, and the mark of note d in Table I. Apart from its
   header, two comments, and the reworded rule in the notes of Tables I and S4, it is the file that wrote the tables
   of the manuscript of 24 December 2026.
2. *Tables.* In a scratch copy, `analysis/make_tables.py` reproduced the 14 tables of `expected/tables/` and
   `tables.json` byte for byte from `expected/stats.json`. Twelve of the 14 tables equal those of the manuscript of
   24 December 2026 byte for byte. Tables I and S4 differ from it only in the reworded rule for the validation days
   and equal the manuscript's files once its corrections of 25 December are applied. `expected/stats.json` did not
   change.
3. *exPreCast.* `scripts/get_exprecast.py` was run again with `--src`. The result differs from the file used for the
   paper only in comments (its header, the docstring of the loss, and two lines that name
   `raincatcher/backbones.py`); token by token, the code is identical.

**Update of 27 December 2026** (download and conversion of the two public datasets):

1. *Conversion.* `scripts/prepare_data.py sevir` and `scripts/prepare_data.py taasrad` were run in a fresh clone of
   this repository on the archive files that the paper used. The six files that they write (`sevir_vil10.npy`,
   `sevir_index.parquet`, `sevir_missing255.npz`, `taasrad_dbz10.npy`, `taasrad_index.parquet`, and
   `taasrad_mask.npy`) equal those of the paper byte for byte. The conversions took 18 min and 10 min.
2. *Archives.* The 18 archive files that the paper used (15 of SEVIR, 3 of TAASRAD19) have the sizes and the checksums
   that the two servers announced on that day: the ETags of the SEVIR archive, computed from the local files in parts
   of 8 MiB as Amazon S3 does, and the MD5 values of Zenodo. `scripts/download_data.py` holds the sizes and the
   SHA-256 values of these files.
3. *Download script, local tests.* `scripts/download_data.py` passed 47 checks: 9 of the division of a file into
   parts, and 38 against a local server that dropped connections, returned errors, ignored byte ranges, or offered a
   file of another size. They cover downloads in one part and in several parts, continuing after an interruption, the
   size and checksum checks, `--force`, `--check`, `--dry-run`, `--urls`, the free-space check, and unpacking.
4. *Download script, the two archives.* TAASRAD19 was downloaded completely (34 GB in 36 min, without an
   interruption) and unpacked. The three downloaded files and the 1,400 unpacked files equal the copies of the paper,
   and `scripts/prepare_data.py taasrad` wrote from them the same three files as in check 1. Of SEVIR, three files
   (5.3 GB) were downloaded through several interruptions (Ctrl-C and a kill) and equal the copies of the paper;
   `--check` then confirmed the 15 files of the paper. The complete SEVIR download (147 GB) was not repeated.

Not repeated for this repository: the scoring on SEVIR, the pysteps methods, the analyses of step 6,
`analysis/make_stats.py` (it needs the score files of all runs), and the full retraining.
