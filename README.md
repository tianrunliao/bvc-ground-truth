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
the paper, and the dated internal analysis plans of the project (see [Analysis plans](#analysis-plans)). Rerunning the code from the stored per-bar estimates reproduces every
number in the result files and every generated table exactly, and the figures pixel for pixel (see
[Verification](#verification); the results of step 17, the Bybit check, the extended aggregated-trades check and
the volatility regressions, were added afterwards and were not part of that check).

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
make verify    # render every paper table from the stored result files and compare with paper/tables/
```

`make verify` needs no data: the result files are in `runs/orderflow/`. `make check` runs what CI runs (ruff,
mypy, the unit tests and `make verify`); CI runs these checks with the pinned versions on Python 3.12, and
all but mypy with the newest allowed versions on Python 3.10. To match the environment of the paper exactly, install the pinned
versions in [`requirements.txt`](requirements.txt) (Python 3.12.10 on macOS, arm64).

## Reproducing the paper

| Step | Make target | Commands | Writes | Run time |
|---|---|---|---|---|
| 1 | `make data` | data scripts in `scripts/` (see [Data](#data)) | `data/` | depends on bandwidth |
| 2 | `make train` | `python -m orderflow.run train` | `gbm_*.txt`, `nn_*_s{0,1,2}.pt`, `train_log.json` | not timed in total; one Mamba-style seed on hourly bars took about 170 s |
| 3 | | `python -m orderflow.run select_df` | `df_select.json` | not timed |
| 4 | | `python -m orderflow.run predict` | `pred_<bar size>/` | not timed |
| 5 | | `python -m orderflow.run train2` | `gbm15_*.txt`, `nn_intra_*.pt`, `train2_log.json` | not timed in total; one intrabar Mamba-style seed took about 430 s |
| 6 | | `python -m orderflow.run predict2` | `pred2_<bar size>/` | not timed |
| 7 | `make reproduce` | `python -m orderflow.report` | `report.json`, `report.md` (the tests of Table B.1) | 18 s |
| 8 | | `python -m orderflow.report2` | `report2.json`, `vpin2_by_symbol.csv` | 37 s (peak memory 8.7 GB) |
| 9 | | `python -m orderflow.report3` | `report3.json`, `vpin3_by_symbol.csv` | 37 s |
| 10 | | `python -m orderflow.report4 A9 A10 A11 A13 A14 A12 A16 A18 A19 A20 A21` | `report4.json`, `vpin4_1min_by_symbol.csv` | 97 s |
| 11 | | `python -m orderflow.report5` | `report5.json` (addendum B) | 106 s |
| 12 | | `python -m orderflow.report6 C1 C3 C4 C5` | `report6.json` (addendum C) | 167 s |
| 13 | | `python -m orderflow.report7` | `report7.json` (addendum D) | 185 s |
| 14 | | `python -m orderflow.report8` | `report8.json` (addendum E) | 170 s |
| 15 | | `python -m orderflow.jfm_figures` | `paper/figures_rerun/` (Figures 1 and 2) | seconds |
| 16 | `make verify` | `python scripts/verify_outputs.py` | nothing (compares with `paper/tables/`) | about 30 s |
| 17 | | `python3 -I scripts/aggtrades_sample.py`, `python3 -I scripts/bybit_trades.py`, then `python -m orderflow.report9` and `python -m orderflow.report9 G` | `aggtrades_sample.json`, `bybit_sample.json`, `report9.json` (addenda F and G; part G is merged into the same file) | downloads depend on bandwidth; `report9` about 46 s, `report9 G` about 89 s |

All outputs of steps 2 to 14 and 17 go to `runs/orderflow/`; steps 7 to 14 and 17 overwrite the stored result files, so run
them in a copy if you want to compare. Step 17 was added after the v1.0.0 release and is not part of `make reproduce`;
its two scripts draw the coin-days and windows from the per-bar estimates and download the trade files they need
(see [Data](#data)). The [v1.1.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.1.0)
holds the code and results of step 17 (addenda F and G) and carries, as an attached archive, the minute aggregates
that these two scripts write, so that `report9` can be rerun without downloading the trade files again (see
[Data](#data)). Steps 7 to 15 and 17 need the data and the per-bar estimates of steps 4 and 6
(`runs/orderflow/pred*/`, about 3.9 GB in 2,160 files), which are too large for the git repository and are
attached as tar archives to the [v1.0.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.0.0);
they remain there and are not repeated on v1.1.0. The
[v1.2.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.2.0) holds the code and tables
of the current version of the paper, whose tables no longer mark estimators by analysis-plan status; no number changed, and
the attachments of the two earlier releases are not repeated on it. Run times were measured on 5 December 2026 on a
10-core Apple-silicon machine with 24 GB of memory.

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
placebo and bootstrap uses `numpy.random.default_rng` with the seed recorded in the script and in the result file.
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
| Aggregated trades for a few coin-days (check of the taker-buy field) | data.binance.vision, daily files | `scripts/aggtrades_check.py` | minute aggregates only |
| Aggregated trades for 60 random test coin-days (addendum F, F1) | data.binance.vision, daily files | `scripts/aggtrades_sample.py` | minute aggregates only (attached to the v1.1.0 release); the 249,602,108 bytes of daily files were not stored |
| Trades of 12 test coins in three nine-day windows each on Bybit, a second exchange (addendum F, F2) | [public.bybit.com/trading](https://public.bybit.com/trading/), daily files | `scripts/bybit_trades.py` | minute aggregates only (324 files, attached to the v1.1.0 release); the 6,226,222,895 bytes of daily files were not stored |
| One-minute spot klines of the same five coins without taker volume (CSV) | Binance REST endpoint `/api/v3/klines` | `scripts/spot_rest_klines.py` | 1.9 GB |

The Binance archive scripts check every downloaded file against the archive's `.CHECKSUM` file (SHA-256); the Bybit
archive has no checksum files, so `scripts/bybit_trades.py` records the SHA-256 and size of every file in
`runs/orderflow/bybit_sample.json`.
The manifests and logs of the first runs of the two step-17 download scripts, which the dated correction to
addendum F cites, are in `runs/orderflow/addendum6_first_runs/`; each script was run a second time, and the stored
manifests `runs/orderflow/aggtrades_sample.json` and `bybit_sample.json` are those of the second runs.
The minute aggregates of step 17 are not under version control. They are attached to the
[v1.1.0 release](https://github.com/tianrunliao/bvc-ground-truth/releases/tag/v1.1.0) as one tar archive,
`minute_aggregates_addenda6_7.tar` (21,252,096 bytes, SHA-256
`e56c5f47928e644fb24a5ceb653753cd2ebed9ddd89b658507553b5bb011ae34`), whose 390 files have paths relative to `data/`:
`bybit_minute/` (324 files, one per coin and day, written by `scripts/bybit_trades.py`) and `aggtrades_check/um/`
(66 files: the 60 coin-days of `scripts/aggtrades_sample.py` and the six perpetual coin-days of the earlier check by
`scripts/aggtrades_check.py`). Part F1 of `report9` reads `data/aggtrades_check/um/`, and parts F2 and G5 read
`data/bybit_minute/`; part G3 needs only `runs/orderflow/bybit_sample.json`. With the archive, these parts can be
rerun without downloading the trade files again; they also need the one-minute klines and the per-bar estimates,
and F2 and G5 also the stored models. To fetch the archive and check every file against
[`checksums/MINUTE_AGGREGATES_SHA256.txt`](checksums/MINUTE_AGGREGATES_SHA256.txt), run from the repository root:

```bash
gh release download v1.1.0 --repo tianrunliao/bvc-ground-truth --pattern 'minute_aggregates_addenda6_7.tar' --dir data
shasum -a 256 data/minute_aggregates_addenda6_7.tar   # must print the SHA-256 above
tar -xf data/minute_aggregates_addenda6_7.tar -C data && rm data/minute_aggregates_addenda6_7.tar
(cd data && shasum -a 256 -c --quiet ../checksums/MINUTE_AGGREGATES_SHA256.txt)
```

The per-bar estimates remain attached to the v1.0.0 release (see [Reproducing the paper](#reproducing-the-paper));
v1.1.0 does not repeat them. Part G needs the stored result files and models, the per-bar estimates, the klines and,
for G5, `data/bybit_minute/`. Without the archive, rerunning parts F1 and F2 means downloading the trade files again;
the archives may have changed since, which the checksums recorded in the two manifests would show.
[`checksums/DATA_SHA256.txt`](checksums/DATA_SHA256.txt) lists the checksum and size of every input file of steps 1 to 16;
for step 17, the two manifests record the checksums of the downloaded trade files, and
`checksums/MINUTE_AGGREGATES_SHA256.txt` those of the minute aggregates.
The spot archive files were not kept after conversion; their checksums are in `data/minute_spot/download_log.csv`,
which is listed. The universe ranks each name by trailing 30-day mean quote volume known at the close of each day,
among names listed for at least 90 days, after excluding perpetuals whose underlying is not a crypto asset
(`scripts/minute_universe_data.py`).

The REST CSV files are used only by part A9 of `orderflow/report4.py` (spot Amihud measures and a spot replication
of the one-minute VPIN levels); the paper reports the archive-based versions of these quantities (part A16). The
CSV files were written by the `BinanceDownloader` class that `scripts/spot_rest_klines.py` copies from the research
repository; we did not record the exact invocation. On the minutes they share with the archive spot klines, close
and volume are identical for 99.99% of minutes in each of the five coins (`report4.json`, `A16_spot_taker`,
`consistency_with_csv`).

## Where each table and figure comes from

| In the paper | Table file | Generator | Result keys read |
|---|---|---|---|
| Table 1 | `tabB0_desc.tex` | `jfm_tables` | `report5.json`: `B0` |
| Table 2 | `tab_main_jfm.tex` | `jfm_tables` (rows of `frl_tables.table1`) | `report2.json`: `metrics` |
| Figure 1 | `fig1_r2_by_bar_size.pdf` | `jfm_figures` (with `frl_figures.fig1_r2`) | `report2.json` |
| Table 3 | `tabA2_daily.tex` | `frl_tables` | `report2.json`: `metrics`; `report3.json`: `A4_dev` |
| Table 4 | `tabA8_spot.tex`, `tabA3_dev.tex` | `frl_tables` | `report4.json`: `A19_spot_accuracy`; `report3.json`: `A4_dev` |
| Table 5 | `tab_scale.tex` | `jfm_tables` | `report2.json`: `scale` |
| Tables 6, 7 and C.4 | `tabB1_elastic.tex`, `tabB2_moder.tex`, `tabB2_pooled.tex` | `jfm_tables` | `report5.json`: `B1`, `B2` |
| Table C.3 | `tabB2_moder_logratio.tex` | `jfm_tables` | `report6.json`: `C4_logratio` |
| Tables 8 and C.5 | `tabB3_hetero_5min.tex`, `tabB3_hetero_1h.tex` | `jfm_tables` | `report5.json`: `B3`; `report6.json`: `C3_funding_actual` |
| Table 9 | `tab_vpin_jfm.tex` | `jfm_tables` (rows of `frl_tables.table2`, placebo rows replaced by draw averages) | `report3.json`: `A1_vpin_equal`; `report4.json`: `A20_normal_row`; `report8.json`: `E1_placebo_draws` |
| Figure 2 | `fig2_vpin_partial.pdf` | `jfm_figures` | `report3.json`: `A1_vpin_equal`; `report4.json`: `A20_normal_row`; `report8.json`: `E1_placebo_draws` |
| Table 10 | `tabA7_vpin_1min.tex` | `frl_tables` | `report4.json`: `A12_one_minute` |
| Table 11 | `tab_vpinrob_jfm.tex` | `jfm_tables` (rows of `frl_tables.table_vpin_robust` and two more rows) | `report3.json`: `A1_vpin_equal`; `report4.json`: `A10_nosplit_cross`, `A14_A15`; `report7.json`: `D3_placebos`; `report8.json`: `E1_placebo_draws` |
| Table 12 | `tab_easley_jfm.tex` | `jfm_tables` (rows of `frl_tables.table3` and a perpetual panel) | `report4.json`: `A9_easley2`, `A16_spot_taker`, `A18_spot_bucket_vpin` |
| Table 13 | `tab_robust.tex` | `jfm_tables` | `report2.json`: `comparisons`; `report3.json`: `A4_dev`, `A7_truth`, `A8_negative_days`; `report4.json`: `A19_spot_accuracy`, `A21_prev_day_universe` |
| Table B.2 | `tabA4_other.tex` | `frl_tables` | `report2.json`: `metrics` |
| Table B.3 | `tab_main_seq.tex` | `jfm_tables` (rows of `frl_tables.table1`) | `report2.json`: `metrics` |
| Table B.4 | `tab_vpin_seq.tex` | `jfm_tables` (rows of `frl_tables.table2`) | `report3.json`: `A1_vpin_equal`; `report4.json`: `A20_normal_row` |
| Table C.1 | `tabA9_posthoc.tex` | `frl_tables` | `report2.json`: `comparisons` |
| Table C.2 | `tabA5_deciles.tex` | `frl_tables` | `report4.json`: `A11_volume_deciles` |
| Table C.6 | `tab_allest.tex` | `jfm_tables` | `report2.json`: `metrics` |
| Table C.7 | `tab_c5_returns.tex` | `jfm_tables` | `report6.json`: `C5_returns` |
| Table C.8 | `tab_d1_volbars.tex` | `jfm_tables` | `report7.json`: `D1_volume_bars`; `report8.json`: `E3_volume_bar_scale` |
| Table C.9 | `tab_d2_df.tex` | `jfm_tables` | `report7.json`: `D2_df_sensitivity`; `report8.json`: `E4_df_training` |
| Table C.10 | `tab_f2_bybit.tex` | `jfm_tables` | `report9.json`: `F2` |
| Table C.11 | `tab_f3_vpinpred.tex` | `jfm_tables` | `report9.json`: `F3`; column R0 and lower panel `G` (G1) |

Table B.1 is typed in the manuscript; its tests are in `report.json` (`tests`). The table above was read off the functions of
`orderflow/jfm_tables.py` and `orderflow/frl_tables.py`; where they differ, the code is authoritative. Numbers
quoted in the text were checked against the result files by a script kept with the manuscript, which is not
included because it reads the manuscript source. The `frl_*` modules also write the tables and figures of a
shorter letter on the same data, from which the paper takes seven tables and Figure 1.

## Repository layout

| Path | What it is |
|---|---|
| `src/orderflow/` | The analysis: bar construction (`bars.py`), estimators (`estimators.py`), learned estimators (`learned.py`), metrics and tests (`evaluate.py`), VPIN and downstream measures (`downstream.py`), training and prediction (`run.py`), the result scripts `report.py` to `report9.py`, and the table and figure scripts (`jfm_tables.py`, `jfm_figures.py`, `frl_tables.py`, `frl_figures.py`) |
| `src/selectivity/` | Helpers taken from a related project: the point-in-time universe (`data.py`), the Newey–West $t$-statistic (`stats.py`) and the Mamba-style block (`ssm.py`) |
| `scripts/` | Data download and checks (see [Data](#data)) and `verify_outputs.py` |
| `tests/` | Unit tests |
| `runs/orderflow/` | Result files (JSON, CSV), training logs, trained models (LightGBM text files, PyTorch state dictionaries) and run logs |
| `paper/tables/`, `paper/figures/` | The table rows and figures as they appear in the paper (the expected outputs) |
| `docs/plans/` | The analysis plan, its revision and the seven addenda (Chinese originals), their English translation and their checksums |
| `checksums/` | SHA-256 of every result file of the research repository, including the per-bar estimates, of every input data file, and of every file in the minute-aggregate archive of the v1.1.0 release (`MINUTE_AGGREGATES_SHA256.txt`) |
| `requirements.txt` | The package versions that produced the results |

The package names `orderflow` and `selectivity` are those of the research repository, which the analysis plans
cite. The code was reorganized for release after the analyses (this layout, formatting, lint fixes and type
annotations); the first commit holds the code as it was run, with only paths changed, and
[Verification](#verification) records that the reorganized code reproduces the stored results. Text result files
in `runs/orderflow/` had home-directory paths replaced by placeholders; no number was changed (files marked
"redacted" in `checksums/RESULTS_SHA256.txt`).

## Verification

On 5 December 2026 we ran three checks on the code as committed here, after the reorganization.

First, we reran steps 7 to 15 in a copy of the repository linked to the data and to the stored per-bar estimates,
after deleting every `report*.json`, `report.md` and the three `vpin*_by_symbol.csv` files these steps write, and
compared the regenerated files with the result files of the research repository (the copies in `runs/orderflow/`
differ from those only in redacted paths). The regenerated result files have 13,803 numeric entries. Of these,
13,795 are bit-identical to the stored values, and the other 8 are undefined in both (the correlation of the
constant estimator, NaN). Text entries differ only in the path of the addendum that `report5`, `report7` and
`report8` record. The three CSV files and `report.md` are byte-identical. From the regenerated files,
`python -m orderflow.jfm_tables --check` finds no difference in its 19 tables, the 7 tables of
`orderflow.frl_tables` equal the files in `paper/tables/`, and Figures 1 and 2 written by
`python -m orderflow.jfm_figures`, rendered at 100 dpi, are pixel-identical to `paper/figures/`.

Second, starting from the raw one-minute klines of three test contracts (1000BONKUSDT, GALAUSDT and SEIUSDT), we
recomputed at all four bar sizes the taker-buy share and the 18 estimator columns that involve no neural network,
including the LightGBM and least-squares estimators evaluated with the stored models. The largest absolute
difference from the stored per-bar estimates is 0.

Third, `make check` passes: ruff, mypy in strict mode, the 20 unit tests and `scripts/verify_outputs.py`, which
renders all 26 generated tables from the stored result files and finds them equal to `paper/tables/`.

Equivalent checks passed on the code of the first commit before the reorganization. We did not rerun the data
download (step 1) or the training (steps 2, 3 and 5), and we did not recompute the neural networks' predictions
(part of steps 4 and 6). The result file `report9.json` of addenda F and G (step 17) and the two tables generated from it
(Tables C.10 and C.11) were added after these checks and are not covered by them; with them, `make check` renders
28 tables, 21 of them from `orderflow.jfm_tables`, and finds them equal to `paper/tables/`.

## Analysis plans

The plan, its revision and the seven addenda are internal documents; they were not registered externally, and
their timing cannot be verified independently. The paper does not refer to them and reports its tests as ordinary
out-of-sample tests. [`docs/plans/MANIFEST_SHA256.txt`](docs/plans/MANIFEST_SHA256.txt)
gives the checksums of the files as they were at submission. The copy of the plan in this repository
(`RESEARCH_PLAN_anonymized.md`) replaces one identifying detail and keeps the line numbers; its checksum is listed
separately. The English translation marks internal references as such. Addendum 1 is the post-review revision
plan in the file of the original plan, and addenda 2 to 7 are sections B to G of `ANALYSIS_ADDENDUM.md`. Addendum 6 (section F,
written on 5 December 2026 before its computations) specifies the extended aggregated-trades check, the Bybit
comparison and the predictive regressions of `report9.py`. Addendum 7 (section G, written on 5 December 2026 before
our computations but after an internal review had computed most of its quantities) specifies part G of `report9.py`: the predictive regressions without the
volatility and volume controls and with the controls only, other Driscoll-Kraay bandwidths, the two halves of the
sample period, and the Bybit tick directions and accuracy before and from 23 April 2024. It does not change the code
or the stored results of parts F1 to F3.

## License

The code is released under the [MIT License](LICENSE).
