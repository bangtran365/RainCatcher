# Data

The code reads three datasets from one data folder, which is **not** part of this repository. This page describes where
the folder goes, how the two public datasets are prepared, and what every file contains.

| Dataset | Region | Product | Frames used | Source |
|:--|:--|:--|:--|:--|
| Nha Be | Southern Vietnam | single radar, reflectivity in dBZ, 330 × 330 pixels of about 0.9 km | 2020–2023, 10-min steps | not distributed with this repository |
| SEVIR | Contiguous U.S. | radar mosaic, vertically integrated liquid (VIL), 384 × 384 pixels of 1 km | 2017–2019, every second frame (10 min) | Veillette, Samsi, and Mattioli, NeurIPS 2020; public archive |
| TAASRAD19 | Italian Alps | single radar, maximum reflectivity in dBZ, 240 × 240 pixels of 1 km after 2 × 2 averaging | 2010–2019, every second frame (10 min) | Franch *et al.*, *Scientific Data* 7, 2020; Zenodo record 3591404 |

## Where the data folder goes

The code looks for a folder named `RainCatcher_data` next to the repository:

    some_folder/
        RainCatcher/          this repository (all outputs are written here)
        RainCatcher_data/     nhabe/  sevir/  taasrad19/

If the data are somewhere else, set the environment variable `RAINCATCHER_DATA` to the path of the data folder, for
example `export RAINCATCHER_DATA=/scratch/RainCatcher_data`. Apart from `scripts/prepare_data.py`, which writes the
SEVIR and TAASRAD19 arrays, the code only reads from the data folder.

    RainCatcher_data/
        nhabe/
            radar/radar2020/ ... radar/radar2023/     31 monthly HDF5 files
            radar_index.parquet
            mask.npy
            echo_freq_2023_10.npy
            rain_gauge/gauges_all_stations.parquet
        sevir/
            raw/                                      the downloaded archive (needed only for the conversion)
            sevir_vil10.npy                           71 GB
            sevir_index.parquet
            sevir_missing255.npz                      151 MB
        taasrad19/
            raw/                                      the downloaded archive (needed only for the conversion)
            taasrad_dbz10.npy                         9.8 GB
            taasrad_index.parquet
            taasrad_mask.npy

## SEVIR

Only the VIL images are used. Download the catalogue and the 14 VIL files of 2017–2019 (147 GB) from the public
archive of SEVIR into `sevir/raw/`:

    mkdir -p $RAINCATCHER_DATA/sevir/raw && cd $RAINCATCHER_DATA/sevir/raw
    B=https://sevir.s3.us-west-2.amazonaws.com
    wget -c $B/CATALOG.csv
    for f in 2017/SEVIR_VIL_RANDOMEVENTS_2017_0501_0831 2017/SEVIR_VIL_RANDOMEVENTS_2017_0901_1231 \
             2017/SEVIR_VIL_STORMEVENTS_2017_0101_0630  2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231 \
             2018/SEVIR_VIL_RANDOMEVENTS_2018_0101_0430 2018/SEVIR_VIL_RANDOMEVENTS_2018_0501_0831 \
             2018/SEVIR_VIL_RANDOMEVENTS_2018_0901_1231 2018/SEVIR_VIL_STORMEVENTS_2018_0101_0630 \
             2018/SEVIR_VIL_STORMEVENTS_2018_0701_1231  2019/SEVIR_VIL_RANDOMEVENTS_2019_0101_0430 \
             2019/SEVIR_VIL_RANDOMEVENTS_2019_0501_0831 2019/SEVIR_VIL_RANDOMEVENTS_2019_0901_1231 \
             2019/SEVIR_VIL_STORMEVENTS_2019_0101_0630  2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231; do
        wget -c $B/data/vil/$f.h5
    done

Then, from the repository root:

    python scripts/prepare_data.py sevir

This writes three files to `sevir/`:

- `sevir_vil10.npy`: uint8, 509,825 × 384 × 384. Encoded VIL 0–254 as distributed, with the missing-data value 255
  set to 0. It holds every second frame of each event (10-min steps), 25 frames per event, for all 20,393 events of
  2017–2019.
- `sevir_index.parquet`: one row per frame of the array, in the same order: `t` (UTC, from the SEVIR catalogue), `run`
  and `event` (running number of the event), `id` (SEVIR event id), `event_type`.
- `sevir_missing255.npz`: where the original files have the missing-data code 255.
  - `rows`: the rows of `sevir_vil10.npy` that contain at least one such pixel (8,171 of 509,825, sorted).
  - `bits`: their 384 × 384 masks, packed with `numpy.packbits` (row-major, 18,432 bytes each).
  - `n255`: the number of such pixels per row.
  - `n_rows_total`: 509,825.
  - `files`: the source files in the order of the array.

`python scripts/prepare_data.py sevir_missing` makes only the last file from the raw files (about 10 min with 6
processes).

**Missing pixels.** SEVIR marks missing VIL with the code 255, which the frame array stores as 0. These pixels enter
the networks as zeros, as in training, but they are left out of every score and of every fit on the validation set
(quantile maps, probability thresholds). This affects 325 of the 4,106 test windows, 2.6 % of their target pixels, and
34 validation windows. Without `sevir_missing255.npz`, the SEVIR runs stop with a message. With the environment
variable `SEVIR_MISSING=off`, missing pixels are scored as zeros.

## TAASRAD19

Download `hdf_metadata.csv`, `mask.png`, and `hdf_archives.zip` (34 GB) of
[Zenodo record 3591404](https://zenodo.org/records/3591404) into `taasrad19/raw/`, and unpack the archive into
`taasrad19/raw/hdf_archives_raw/`, so that the 1,400 daily files are in
`taasrad19/raw/hdf_archives_raw/hdf_archives/*.hdf5`:

    mkdir -p $RAINCATCHER_DATA/taasrad19/raw && cd $RAINCATCHER_DATA/taasrad19/raw
    for f in hdf_metadata.csv mask.png hdf_archives.zip; do wget -c "https://zenodo.org/records/3591404/files/$f?download=1" -O $f; done
    unzip hdf_archives.zip -d hdf_archives_raw

Then, from the repository root:

    python scripts/prepare_data.py taasrad

This writes three files to `taasrad19/`:

- `taasrad_dbz10.npy`: uint8, 181,360 × 240 × 240. Each frame is the 2 × 2 block mean in linear Z (1 km pixels) of
  every second frame (10-min steps) of the 1,732 rain sequences of 2010–2019, stored as round(dBZ · 255/65). The code
  multiplies by 65/255 to get dBZ.
- `taasrad_index.parquet`: one row per frame of the array, in the same order: `t` (start time of the sequence in the
  TAASRAD19 metadata plus 10 min per frame), `run` (running number of the sequence), `seq` (TAASRAD19 sequence id).
- `taasrad_mask.npy`: boolean 240 × 240, True = usable pixel (77 %). It is the mask distributed with TAASRAD19; a 2 × 2
  block counts as usable only if all four pixels are.

## Nha Be

The radar and rain-gauge archive of the Nha Be weather radar in Ho Chi Minh City is not distributed with this
repository. The code reads it directly in the form in which it was delivered:

- `radar/radar<year>/dbz-T<month>-<year>.hdf5`: reflectivity in dBZ (float32, 330 × 330 pixels of about 0.9 km,
  0 = no echo), one HDF5 dataset per frame, keyed `YYYYMMDDHHMM` in **UTC**. Frames exist only from 06:00 to 15:50 UTC
  and only from 15 May to 15 December, 2020–2023, at 10-min steps (47,087 frames). July 2020 and
  20 August–20 September 2022 are missing.
- `radar_index.parquet`: one row per frame, columns `t` (UTC), `file`, `key`. Of the column `file`, the code uses only
  the year folder and the file name.
- `mask.npy`: boolean 330 × 330, True = usable pixel (73 %; the range limit, the centre cone, clutter, and blocked
  sectors are removed). It is built by `raincatcher.nhabe.make_mask` from `echo_freq_2023_10.npy`, the fraction of the
  2023 frames above 10 dBZ at each pixel.
- `rain_gauge/gauges_all_stations.parquet`: the 12 rain gauges of the domain in one table (columns `date`, `time`,
  `t`, `station`, `rain`, `src`). Rain in mm per 10 min, labelled at the END of the interval in **local time
  (UTC+7)**; `raincatcher.nhabe.load_gauges` shifts it to the UTC radar frames. The pixel of each gauge is listed in
  `raincatcher/nhabe.py` (`GAUGE_PIXELS`).

The two public datasets suffice to run every script whose dataset is selected with `--ds` (`scripts/train.py`,
`score.py`, `score_pysteps.py`, and the scripts of `analysis/` that take `--ds`). The scripts of
`scripts/nhabe_ablation/` are the Nha Be runs behind the recipe ablation and need the Nha Be archive.

## The task and the splits

The task is the same on every dataset: 4 input frames → 12 frames ahead at 10-min steps (10–120 min). The splits are
defined in `raincatcher/datasets.py`:

| | Training years | Validation set | Test set |
|:--|:--|:--|:--|
| Nha Be | 2020, 2021 (+ the non-validation days of 2022 in the full recipe) | every 5th of the days with data of 2022: 1,625 windows | 2023, every 4th window: 2,320 windows |
| SEVIR | 2017 (+ the non-validation days of 2018) | every 5th of the days with data of 2018: 1,802 windows | 2019, two windows of every 4th event: 4,106 windows |
| TAASRAD19 | 2010–2017 (+ the non-validation days of 2018) | every 5th of the days with data of 2018: 1,694 windows | 2019, every 12th window: 2,135 windows |

The validation set serves model selection and calibration (quantile maps and probability thresholds). In the code it
is still called `holdout` / `hold_year`; these are internal names. Fields are scored on the usable pixels after values
below 10 dBZ are set to 0 (there is no floor on SEVIR).

How the rules are applied (`holdout_split` and `Dataset.test_split` in `raincatcher/datasets.py`):

- **Validation days.** The days of the validation year that have at least one frame are listed in time order, and
  every fifth of them is a validation day, starting with the first. These are not every fifth calendar day: on Nha Be,
  181 days of 2022 have data, which gives 37 validation days. On SEVIR, the rule selects 64 of 317 days; one of them
  holds only the last frame of two events that began on the day before, so no window starts on it and the validation
  windows lie on 63 days. On TAASRAD19, it selects 43 of 214 days.
- **Windows.** A window belongs to the day on which it starts. The validation set holds every window of the validation
  days on Nha Be, every ninth on SEVIR, and every third on TAASRAD19. In the full recipe, a window of the validation
  year is used for training if its first and its last frame lie on other days.
- **Shared frames on SEVIR.** On Nha Be and TAASRAD19, no training window shares a frame with a validation window. On
  SEVIR, an event can run past midnight UTC: 21 of the 1,802 validation windows share between 8 and 15 of their 16
  frames with a training window of the same event, and 27 overlap in area and time with a training window of another
  event (35 windows, or 1.9 %, in one of the two ways). The plain recipe and the test year are not affected.
- **Strides.** Every stride (every 4th test window on Nha Be and every 12th on TAASRAD19, every 9th validation window
  on SEVIR and every 3rd on TAASRAD19, every 3rd training window on these two datasets) is counted through all
  window starts of its set in the order of the frame index: the test year, the validation days, the training years,
  and the other days of the validation year. It is not restarted in each event or sequence.
