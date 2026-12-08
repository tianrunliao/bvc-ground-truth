# Bulk Volume Classification Meets Ground Truth

[![CI](https://github.com/tianrunliao/bvc-ground-truth/actions/workflows/ci.yml/badge.svg)](https://github.com/tianrunliao/bvc-ground-truth/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Typed](https://img.shields.io/badge/typing-mypy%20strict-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

This repository is the replication package of the paper *Bulk Volume Classification Meets Ground Truth: Bar
Size, Calibration, and the Volume-Synchronized Probability of Informed Trading in Cryptocurrency Perpetual
Futures*. Binance klines report taker-buy volume, the order flow
that bulk volume classification (BVC) estimates. The paper uses this field as ground truth to evaluate BVC and
BVC-based VPIN on 260 perpetual futures held out in both coins and time. Every estimator is fitted on ten large
contracts from March 2021 to December 2022 and evaluated on the other contracts from January 2023 to August 2026.

The repository holds the code, the result files and the trained models behind every number, table and figure in
the paper. The analysis code is organised by the sections of the paper: one module per section writes one result
file, and the table rows and figures are rendered from these files (see [Verification](#verification) for what
was checked).

> This is research software. It is not investment advice and is not built for trading.

## Results

Out-of-sample $R^2$ of the taker-buy share by bar size, 260 test coins (Figure 1 of the paper):

![R2 by bar size](docs/assets/fig1_r2_by_bar_size.png)

Uncalibrated whole-bar BVC with Student-$t$ shares of 0.25 degrees of freedom is less accurate than a constant
for bars of 15 minutes or longer, because true shares concentrate near one half as bars aggregate more trades
while whole-bar BVC shares do not. BVC computed on one-minute bars and averaged within the bar, as in the original
VPIN construction, lowers the mean absolute error of a constant by 23–25% for 5-minute to hourly bars without
fitting anything, under the $t_{0.25}$ distribution function but not under the normal. VPIN from estimated shares
mainly tracks the volume composition of its buckets (Figure 2 of the paper):

![VPIN partial correlations](docs/assets/fig2_vpin_partial.png)

## Quick start

Python 3.10 or newer. On Linux, install the CPU build of torch first to avoid the CUDA wheels.

```bash
git clone https://github.com/tianrunliao/bvc-ground-truth.git
cd bvc-ground-truth
python -m venv .venv && source .venv/bin/activate
make install TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu   # or: pip install -e ".[dev]"
make test      # unit tests
make verify    # render all 28 paper tables from the stored result files and compare with paper/tables/
```

`make verify` needs no data: the result files are in `runs/orderflow/`. `make check` runs what CI runs (ruff,
mypy, the unit tests and `make verify`); CI runs these checks with the pinned versions on Python 3.12, and
all but mypy with the newest allowed versions on Python 3.10. To match the environment of the paper exactly, install the pinned
versions in [`requirements.txt`](requirements.txt) (Python 3.12.10 on macOS, arm64).

## Reproducing the paper

| Step | Make target | Command | Writes (in `runs/orderflow/` unless stated) | Run time |
|---|---|---|---|---|
| 1 | `make data` | data scripts in `scripts/` (see [Data](#data)) | `data/` | depends on bandwidth |
| 2 | `make train` | `python -m orderflow.run train` | `gbm_*.txt`, `nn_*_s{0,1,2}.pt`, `train_log.json` | not timed in total; one Mamba-style seed on hourly bars took about 170 s |
| 3 | | `python -m orderflow.run select_df` | `df_select.json` | not timed |
| 4 | | `python -m orderflow.run predict` | `pred_<bar size>/` | not timed |
| 5 | | `python -m orderflow.run train2` | `gbm15_*.txt`, `nn_intra_*.pt`, `train2_log.json` | not timed in total; one intrabar Mamba-style seed took about 430 s |
| 6 | | `python -m orderflow.run predict2` | `pred2_<bar size>/` | not timed |
| 7 | `make reproduce` | `python -m orderflow.accuracy` | `accuracy.json` | 31 s |
| 8 | | `python -m orderflow.tests` | `tests.json` | 30 s |
| 9 | | `python -m orderflow.descriptive` | `descriptive.json` | 89 s |
| 10 | | `python -m orderflow.mechanism` | `mechanism.json` | 42 s |
| 11 | | `python -m orderflow.heterogeneity` | `heterogeneity.json` | 53 s |
| 12 | | `python -m orderflow.vpin` | `vpin.json`, `vpin_time_buckets_by_coin.csv`, `vpin_equal_buckets_by_coin.csv`, `vpin_one_minute_by_coin.csv` | 184 s |
| 13 | | `python -m orderflow.vpin_prediction` | `vpin_prediction.json` | 141 s |
| 14 | | `python -m orderflow.easley` | `easley.json` | 53 s |
| 15 | | `python -m orderflow.downstream_measures` | `downstream_measures.json` | 23 s |
| 16 | | `python -m orderflow.robustness` | `robustness.json` | 425 s |
| 17 | | `python -m orderflow.figures` | `paper/figures_rerun/` (Figures 1 and 2) | 1 s |
| 18 | `make verify` | `python scripts/verify_outputs.py` | nothing (renders the 28 tables and compares them with `paper/tables/`) | under 1 s |

Steps 7 to 16 run in this order because later modules read earlier result files: `descriptive`, `mechanism`,
`heterogeneity` and `robustness` read `accuracy.json`, `robustness` also reads `mechanism.json`, and
`vpin_prediction` reads `vpin_equal_buckets_by_coin.csv`; `accuracy` and `descriptive` also read the manifests
`bybit_sample.json` and (`descriptive`) `aggtrades_sample.json` of the two sample scripts (see [Data](#data)). Each module writes or merges its result file after each
of its parts and appends to `runs/orderflow/<module>.log`; `python -m orderflow.<module> <part> ...` runs only the
named parts (the part names are the top-level keys of the result file, listed under
[Repository layout](#repository-layout)). When the integrity checks of a part fail, the module writes the check
values, removes that part's results from the result file, writes `runs/orderflow/<module>_check_failed.txt` and
stops; three checks (`panel.check_collected_mae`, the part `return_definitions` of `robustness` and the part
`placebo_differences` of `vpin`) stop with an error message instead. `python -m orderflow.tables` writes the 28 table files to
`paper/tables/`; `--check` compares instead of writing. Steps 7 to 17 overwrite the stored result files, so run
them in a copy if you want to compare. Run times of steps 7 to 18 are the wall-clock times of one run on
8 December 2026 on a 10-core Apple-silicon machine (Apple M5) with 24 GB of memory; in an earlier run on the same
day, the largest resident memory of one module was 8.6 GB (`orderflow.vpin`).

Steps 7 to 17 need the data and the per-bar estimates of steps 4 and 6 (`runs/orderflow/pred*/`, about 3.9 GB in
2,160 files), which are too large for the git repository and are attached as tar archives to the
[v1.0.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.0.0); they remain there and are
not repeated on later releases. The parts `bybit` and `bybit_by_period` of `accuracy` and `aggtrades_comparison`
of `descriptive` also need the minute aggregates of the Bybit trades and of the aggregated-trades sample, attached
to the [v1.1.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.1.0) (see [Data](#data)).
The [v1.2.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.2.0) holds the code that
generates the tables as they appear in the paper, with the result files of release v1.1.0. The releases v1.0.0 to
v1.2.0 hold the earlier layout of the code and of the result files; this layout replaces it and gives the same
tables, figures and numbers (see [Verification](#verification)).

The two sample scripts `scripts/aggtrades_sample.py` and `scripts/bybit_trades.py` are not part of `make data` or
`make reproduce`. They draw the samples of the aggregated-trades comparison and of the Bybit check and write the
minute aggregates; they need the per-bar estimates of step 6 (`pred2_5min`), and `bybit_trades.py` also compares
its liquidity terciles with `heterogeneity.json`. With the minute aggregates of release v1.1.0 they need not be
run. Without them, run step 7 with `python -m orderflow.accuracy metrics network_seeds training_coins spot` and
step 9 with `python -m orderflow.descriptive descriptive_statistics ground_truth ground_truth_minutes`, then steps
8 and 10 to 11, then the two scripts (`python3 -I scripts/aggtrades_sample.py`,
`python3 -I scripts/bybit_trades.py`), then `python -m orderflow.accuracy bybit bybit_tick_direction bybit_by_period` and
`python -m orderflow.descriptive aggtrades_comparison`, and then steps 12 to 18.

To fetch the per-bar estimates and check every file against [`checksums/RESULTS_SHA256.txt`](checksums/RESULTS_SHA256.txt),
run from the repository root (or download the archives from the release page and extract them into
`runs/orderflow/`):

```bash
gh release download v1.0.0 --repo tianrunliao/bvc-ground-truth --pattern 'pred*.tar' --dir runs/orderflow
for f in runs/orderflow/pred*.tar; do tar -xf "$f" -C runs/orderflow && rm "$f"; done
grep -E 'runs/orderflow/pred2?_[^/]+/' checksums/RESULTS_SHA256.txt | shasum -a 256 -c --quiet
```

The fitted estimators are trained on ten large contracts from March 2021 to December 2022 and evaluated on 260
other contracts from January 2023 to August 2026 (`orderflow/run.py`: `DEV`, `TRAIN`, `TEST`). Random numbers have
fixed seeds: LightGBM uses seed 0 with 8 threads; the neural networks use seeds 0, 1 and 2; every permutation
placebo and bootstrap uses `numpy.random.default_rng` with the seed recorded in the module and in the result file.
The neural networks were trained on the Apple-silicon GPU (PyTorch MPS), where training is not guaranteed to be
bit-for-bit reproducible; the trained models are included, so the predictions and everything after them can be
reproduced exactly.

## Data

All market data are public. Nothing after 31 August 2026 is used.

| Data | Source | Script | Size |
|---|---|---|---|
| Daily klines and funding rates of every USDT-margined perpetual the archive has listed, for the point-in-time universe | data.binance.vision, monthly files | `scripts/broad_universe_data.py download`, then `build` | 266 MB, 36,343 files |
| One-minute klines of the perpetuals in the top-30 universe, with taker-buy volume (the ground truth) | data.binance.vision, monthly files | `scripts/minute_universe_data.py plan --top-n 30`, then `download --top-n 30` | 5.3 GB of archive files, 3,500 files; 7.0 GB as Parquet |
| One-minute spot klines of BTC, ETH, SOL, XRP and ADA, January 2021 to July 2023 | data.binance.vision, monthly files | `scripts/spot_minute_data.py` | 191 MB as Parquet |
| Aggregated trades for eight coin-days, six perpetual and two spot (check of the taker-buy field) | data.binance.vision, daily files | `scripts/aggtrades_check.py` | minute aggregates only |
| Aggregated trades for 60 random test coin-days (Section 3) | data.binance.vision, daily files | `scripts/aggtrades_sample.py` | minute aggregates only (attached to the v1.1.0 release); the 249,602,108 bytes of daily files were not stored |
| Trades of 12 test coins in three nine-day windows each on Bybit, a second exchange (Table C.10) | [public.bybit.com/trading](https://public.bybit.com/trading/), daily files | `scripts/bybit_trades.py` | minute aggregates only (324 files, attached to the v1.1.0 release); the 6,226,222,895 bytes of daily files were not stored |
| One-minute spot klines of the same five coins without taker volume (CSV) | Binance REST endpoint `/api/v3/klines` | `scripts/spot_rest_klines.py` | 1.9 GB |

The Binance archive scripts check every downloaded file against the archive's `.CHECKSUM` file (SHA-256); the Bybit
archive has no checksum files, so `scripts/bybit_trades.py` records the SHA-256 and size of every file in
`runs/orderflow/bybit_sample.json`. The manifests `runs/orderflow/aggtrades_sample.json` and `bybit_sample.json`
record the draws of `scripts/aggtrades_sample.py` and `scripts/bybit_trades.py`. Their text fields (the
`choices`, two key names and the name of the result file used in the liquidity check) were updated to the
module names of this layout after the draws; no number in them changed.
The minute aggregates of these two scripts are not under version control. They are attached to the
[v1.1.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.1.0) as one tar archive
(21,252,096 bytes, SHA-256 `e56c5f47928e644fb24a5ceb653753cd2ebed9ddd89b658507553b5bb011ae34`), whose 390 files
have paths relative to `data/`: `bybit_minute/` (324 files, one per coin and day, written by
`scripts/bybit_trades.py`) and `aggtrades_check/um/` (66 files: the 60 coin-days of `scripts/aggtrades_sample.py`
and the six perpetual coin-days of the earlier check by `scripts/aggtrades_check.py`). The part
`aggtrades_comparison` of `orderflow.descriptive` reads `data/aggtrades_check/um/`, and the parts `bybit` and
`bybit_by_period` of `orderflow.accuracy` read `data/bybit_minute/`; the part `bybit_tick_direction` needs only
`runs/orderflow/bybit_sample.json`. With the archive, these parts can be rerun without downloading the trade files
again; they also need the one-minute klines and the per-bar estimates, and `bybit` and `bybit_by_period` also the
stored models. To fetch the archive and check every file against
[`checksums/MINUTE_AGGREGATES_SHA256.txt`](checksums/MINUTE_AGGREGATES_SHA256.txt), run from the repository root:

```bash
gh release download v1.1.0 --repo tianrunliao/bvc-ground-truth --pattern 'minute_aggregates_*.tar' --dir data
shasum -a 256 data/minute_aggregates_*.tar   # must print the SHA-256 above
tar -xf data/minute_aggregates_*.tar -C data && rm data/minute_aggregates_*.tar
(cd data && shasum -a 256 -c --quiet ../checksums/MINUTE_AGGREGATES_SHA256.txt)
```

Without the archive, rerunning these parts means downloading the trade files again with the two scripts; the
archives may have changed since, which the checksums recorded in the two manifests would show.
[`checksums/DATA_SHA256.txt`](checksums/DATA_SHA256.txt) lists the checksum and size of every input file of steps
1 to 6; the two manifests record the checksums of the downloaded trade files, and
`checksums/MINUTE_AGGREGATES_SHA256.txt` those of the minute aggregates.
The spot archive files were not kept after conversion; their checksums are in `data/minute_spot/download_log.csv`,
which is listed. The universe ranks each name by trailing 30-day mean quote volume known at the close of each day,
among names listed for at least 90 days, after excluding perpetuals whose underlying is not a crypto asset
(`scripts/minute_universe_data.py`).

The REST CSV files are used by the part `bar_by_bar` of `orderflow/easley.py` (spot Amihud measures and a
spot replication of the one-minute VPIN levels) and by the comparison of the two spot sources in the part
`spot_taker`; the paper reports the archive-based versions of these quantities (part `spot_taker`). The CSV files were written by the `BinanceDownloader` class that `scripts/spot_rest_klines.py`
copies from the research repository; we did not record the exact invocation. On the minutes they share with the
archive spot klines, close and volume are identical for 99.99% of minutes in each of the five coins
(`easley.json`, `spot_taker`, `consistency_with_csv`).

## Where each table and figure comes from

Every table file is written by a function of `orderflow/tables.py`, the figures by `orderflow/figures.py`.

| In the paper | File | Function | Result keys read |
|---|---|---|---|
| Table 1 | `tab_desc.tex` | `tab_desc` | `descriptive.json`: `descriptive_statistics` |
| Table 2 | `tab_main.tex` | `tab_main_vpin` (rows of `main_rows`) | `accuracy.json`: `metrics` |
| Figure 1 | `fig1_r2_by_bar_size.pdf` | `fig1_r2` | `accuracy.json`: `metrics` |
| Table 3 | `tab_daily.tex` | `tab_daily` | `accuracy.json`: `metrics`, `training_coins` |
| Table 4 | `tab_spot.tex`, `tab_dev.tex` | `tab_spot`, `tab_dev` | `accuracy.json`: `spot`, `training_coins` |
| Table 5 | `tab_scale.tex` | `tab_scale` | `mechanism.json`: `scale` |
| Tables 6, 7 and C.4 | `tab_elastic.tex`, `tab_moder.tex`, `tab_pooled.tex` | `tab_elastic`, `tab_moder` | `mechanism.json`: `elasticity`, `moderation` |
| Table C.3 | `tab_moderlog.tex` | `tab_moderlog` | `mechanism.json`: `moderation_log_ratio` |
| Tables 8 and C.5 | `tab_hetero.tex`, `tab_hetero1h.tex` | `tab_hetero` | `heterogeneity.json`: `groups`, `funding_times` |
| Table 9 | `tab_vpin.tex` | `tab_main_vpin` (rows of `vpin_rows`, placebo rows replaced by draw averages) | `vpin.json`: `equal_volume_buckets`, `normal_whole_bar`, `placebo_draws` |
| Figure 2 | `fig2_vpin_partial.pdf` | `fig2_vpin` | `vpin.json`: `equal_volume_buckets`, `normal_whole_bar`, `placebo_draws` |
| Table 10 | `tab_vpin1m.tex` | `tab_vpin1m` | `vpin.json`: `one_minute_bars` |
| Table 11 | `tab_vpinrob.tex` | `tab_vpinrob` (rows of `vpinrob_rows` and two more rows) | `vpin.json`: `equal_volume_buckets`, `cross_coin_not_split`, `log_and_restarted`, `placebo_draws` |
| Table 12 | `tab_easley.tex` | `tab_easley` (rows of `easley_spot_rows` and a perpetual panel) | `easley.json`: `bar_by_bar`, `spot_taker`, `spot_equal_volume_buckets` |
| Table 13 | `tab_robust.tex` | `tab_robust` | `tests.json`: `pairwise`; `robustness.json`: `negative_days`, `previous_day_universe`; `descriptive.json`: `ground_truth`; `accuracy.json`: `training_coins`, `spot` |
| Table B.2 | `tab_other.tex` | `tab_other` | `accuracy.json`: `metrics` |
| Table B.3 | `tab_mainseq.tex` | `tab_main_vpin` (rows of `main_rows`) | `accuracy.json`: `metrics` |
| Table B.4 | `tab_vpinseq.tex` | `tab_main_vpin` (rows of `vpin_rows`) | `vpin.json`: `equal_volume_buckets`, `normal_whole_bar` |
| Table C.1 | `tab_pairwise.tex` | `tab_pairwise` | `tests.json`: `pairwise` |
| Table C.2 | `tab_deciles.tex` | `tab_deciles` | `mechanism.json`: `volume_deciles` |
| Table C.6 | `tab_allest.tex` | `tab_allest` | `accuracy.json`: `metrics` |
| Table C.7 | `tab_returns.tex` | `tab_returns` | `robustness.json`: `return_definitions` |
| Table C.8 | `tab_volbars.tex` | `tab_volbars` | `robustness.json`: `volume_bars`, `volume_bar_scale` |
| Table C.9 | `tab_dfsens.tex` | `tab_dfsens` | `robustness.json`: `degrees_of_freedom`, `degrees_of_freedom_training` |
| Table C.10 | `tab_bybit.tex` | `tab_bybit` | `accuracy.json`: `bybit` |
| Table C.11 | `tab_vpinpred.tex` | `tab_vpinpred` | `vpin_prediction.json`: `regressions`, `controls` |

Table B.1 is typed in the manuscript; its tests are in `tests.json` (`one_sided`). The table above was read off
the functions of `orderflow/tables.py` and `orderflow/figures.py`; where they differ, the code is authoritative.
Numbers quoted in the text were checked against the result files by a script kept with the manuscript, which is
not included because it reads the manuscript source.

## Repository layout

| Path | What it is |
|---|---|
| `src/orderflow/` | The analysis (see the module table below): bar construction (`bars.py`), estimators (`estimators.py`), learned estimators (`learned.py`), metrics and tests (`evaluate.py`), VPIN and downstream measures (`downstream.py`), training and prediction (`run.py`), helpers shared by the section modules (`common.py`, `panel.py`, `volume_bars.py`), one module per section of the paper, and the table and figure modules (`tables.py`, `figures.py`) |
| `src/selectivity/` | Helpers taken from a related project: the point-in-time universe (`data.py`), the Newey–West $t$-statistic (`stats.py`) and the Mamba-style block (`ssm.py`) |
| `scripts/` | Data download and checks (see [Data](#data)) and `verify_outputs.py` |
| `tests/` | Unit tests |
| `runs/orderflow/` | Result files (JSON, CSV), training logs, trained models (LightGBM text files, PyTorch state dictionaries) and run logs |
| `paper/tables/`, `paper/figures/` | The table rows and figures as they appear in the paper (the expected outputs) |
| `checksums/` | SHA-256 of the result files, including the per-bar estimates, of every input data file, and of every file in the minute-aggregate archive of the v1.1.0 release (`MINUTE_AGGREGATES_SHA256.txt`) |
| `requirements.txt` | The package versions that produced the results |

| Module | Paper | Parts (top-level keys of `runs/orderflow/<module>.json`) |
|---|---|---|
| `descriptive` | Section 3 | `descriptive_statistics`, `ground_truth`, `ground_truth_minutes`, `aggtrades_comparison` |
| `tests` | Section 5.2, Appendices B and C | `one_sided`, `fitted_df`, `pairwise` |
| `accuracy` | Section 6, Appendices B and C | `metrics`, `network_seeds`, `training_coins`, `spot`, `bybit`, `bybit_tick_direction`, `bybit_by_period` |
| `mechanism` | Section 7, Appendix C | `scale`, `elasticity`, `moderation`, `moderation_log_ratio`, `volume_deciles` |
| `heterogeneity` | Section 8, Appendix C | `groups`, `funding_times` |
| `vpin` | Sections 9.1–9.3, Appendix B | `time_buckets`, `equal_volume_buckets`, `normal_whole_bar`, `one_minute_bars`, `cross_coin_not_split`, `log_and_restarted`, `placebos`, `placebo_draws`, `placebo_differences`, `concentration_duration`, `gap_windows` |
| `vpin_prediction` | Section 9.4, Appendix C | `regressions`, `controls`, `lags`, `halves` |
| `easley` | Section 10, Appendix C | `easley_table1`, `bar_by_bar`, `spot_taker`, `spot_equal_volume_buckets` |
| `downstream_measures` | Section 11 | `daily_order_imbalance_5min`, `daily_order_imbalance`, `signed_volume`, `flow_return` |
| `robustness` | Section 12, Appendix C | `per_coin`, `previous_day_universe`, `negative_days`, `return_definitions`, `volume_bars`, `volume_bar_scale`, `degrees_of_freedom`, `degrees_of_freedom_training` |

Besides the parts, a result file holds `runtime_seconds`, `generated_utc` and, where the module has them, `checks`
(integrity checks of the parts) and `choices` (the methodological choices of the parts, in words). The package names
`orderflow` and `selectivity` are those of the research repository. Text result files in `runs/orderflow/` from the
research repository had home-directory paths replaced by placeholders (files marked "redacted" in
`checksums/RESULTS_SHA256.txt`).

## Verification

On 8 December 2026 we ran the ten section modules (steps 7 to 16) in the order of the table above from the data,
the stored models and the stored per-bar estimates, then `python -m orderflow.tables` and
`python -m orderflow.figures`, and checked the following.

First, the 28 table files written by `python -m orderflow.tables` are byte-identical to the table files of
release v1.2.0, which hold the same tables under other file names. Second, the three per-coin VPIN files
(`vpin_time_buckets_by_coin.csv`, `vpin_equal_buckets_by_coin.csv`, `vpin_one_minute_by_coin.csv`) are
byte-identical to the corresponding files of release v1.2.0. Third, Figures 1 and 2 written by
`python -m orderflow.figures`, rendered at 100 dpi, are pixel-identical to `paper/figures/`. Fourth, `make check`
passes: ruff, mypy, the 20 unit tests and `scripts/verify_outputs.py`, which renders all 28 tables
from the stored result files and finds them equal to `paper/tables/`.

We also ran the code of release v1.2.0 on the same inputs and compared its result files with those of this
version value by value. All 30,989 numbers and booleans that this version keeps are exactly equal. The fields it
does not keep are outputs that neither the paper nor any table or figure uses: the per-sample metrics and the VPIN summary of
the first result file, flags of a 2% threshold that the paper does not use, text labels that referred to
documents outside the repository, a Markdown copy of the tests, and two per-coin VPIN summary files that no
code of the release wrote or read.

The modules for bar construction, estimators, learned estimators, metrics, VPIN and training (`bars.py`,
`estimators.py`, `learned.py`, `evaluate.py`, `downstream.py`, `run.py`) and `src/selectivity/` are those of
release v1.2.0 with only docstrings and comments changed, so the trained models and the per-bar estimates are
those of that release; its README records a recomputation, from the raw klines of three test contracts, of the
per-bar estimates that involve no neural network. We did not rerun the data download (step 1), the training
(steps 2, 3 and 5) or the predictions (steps 4 and 6).

## License

The code is released under the [MIT License](LICENSE).
