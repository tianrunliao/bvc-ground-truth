# Replication package

**Bulk Volume Classification Meets Ground Truth: Bar Size, Calibration, and VPIN in Crypto Perpetual Futures**

This package contains the code, the result files and the dated analysis plans behind every number, table and figure
in the paper. It is the version for anonymized review. The public version, with the unredacted plan and the per-bar
estimates, will be deposited in the repository named on the title page.

[Licence: to be chosen by the authors before public release.]

## 1. Contents

| Path | What it is |
|---|---|
| `code/orderflow/` | The analysis: bar construction (`bars.py`), estimators (`estimators.py`), learned estimators (`learned.py`), metrics and tests (`evaluate.py`), VPIN and downstream measures (`downstream.py`), training and prediction (`run.py`), the result scripts `report.py` to `report8.py`, and the table and figure scripts (`jfm_tables.py`, `jfm_figures.py`, `frl_tables.py`, `frl_figures.py`) |
| `code/selectivity/` | Three helper modules shared with a related project: the point-in-time universe (`data.py`), Newey–West $t$-statistics (`stats.py`) and the Mamba-style block (`ssm.py`) |
| `code/experiments/` | Data download: daily klines and funding rates (`broad_universe_data.py`), one-minute perpetual klines and the universe (`minute_universe_data.py`), one-minute spot klines (`spot_minute_data.py`), the aggregated-trade check (`aggtrades_check.py`) |
| `code/data_processing/data_processor.py` | The earlier REST downloader of the spot CSV files used by one analysis (Section 3) |
| `code/tests/test_orderflow.py` | Unit tests (20) |
| `code/runs/orderflow/` | Result files (JSON, CSV), training logs, trained models (LightGBM text files, PyTorch state dictionaries) and run logs |
| `code/requirements.txt` | Package versions used for the results |
| `paper/tables/`, `paper/figures/` | The table rows and figures as they appear in the paper (the expected outputs) |
| `verify_outputs.py` | Re-renders every generated table from the result files and compares it with `paper/tables/` |
| `run_all.sh` | All steps from data download to tables and figures, in order |
| `RESEARCH_PLAN_anonymized.md` | The original analysis plan and its revision (Chinese), with one identifying detail redacted |
| `ANALYSIS_ADDENDUM.md` | Addenda 2 to 5 (labelled B to E) and their run records (Chinese) |
| `PLAN_AND_ADDENDA_EN.md` | English translation of the plan and the addenda |
| `MANIFEST_SHA256.txt` | SHA-256 checksums of the plan files; they refer to the unredacted plan |
| `CODE_SHA256.txt` | SHA-256 of every code file in this package and of its original in the research repository |
| `RESULTS_SHA256.txt` | SHA-256 of every result file in the research repository, including the per-bar predictions, and of the copies in this package |
| `DATA_SHA256.txt` | SHA-256 and size of every input file (raw archive files and derived inputs) |

The code in `code/` is a copy of the research repository in which only paths were changed: absolute paths became
paths relative to the package, references to internal documents were replaced by placeholders, and one import of a
checksum helper from an unrelated module was replaced by an identical local function. `CODE_SHA256.txt` marks these
12 files as "patched". In the copied result files, home-directory paths inside text were replaced by placeholders; no
number was changed (`RESULTS_SHA256.txt` marks these files as "redacted"). The package is assembled by
`checks/build_replication.py` in the manuscript folder.

## 2. Software

Python 3.12.10 on macOS 26.6 (arm64). Install the pinned versions with

```bash
pip install -r code/requirements.txt
```

All commands below are run from `code/`, so that `orderflow`, `selectivity` and `experiments` are importable.

## 3. Data

All market data are public. Nothing after 31 August 2026 is used.

| Data | Source | Script | Size |
|---|---|---|---|
| Daily klines and funding rates of every USDT-margined perpetual the archive has listed, for the point-in-time universe | data.binance.vision, monthly files | `experiments/broad_universe_data.py download`, then `build` | 266 MB, 36,343 files |
| One-minute klines of the perpetuals in the top-30 universe, with taker-buy volume (the ground truth) | data.binance.vision, monthly files | `experiments/minute_universe_data.py plan --top-n 30`, then `download --top-n 30` | 5.3 GB of archive files, 3,500 files; 7.0 GB as Parquet |
| One-minute spot klines of BTC, ETH, SOL, XRP and ADA, January 2021 to July 2023 | data.binance.vision, monthly files | `experiments/spot_minute_data.py` | 191 MB as Parquet |
| Aggregated trades for a few coin-days (check of the taker-buy field) | data.binance.vision, daily files | `experiments/aggtrades_check.py` | minute aggregates only |
| One-minute spot klines of the same five coins without taker volume (CSV) | Binance REST endpoint `/api/v3/klines` | `data_processing/data_processor.py` | 1.9 GB |

The archive scripts check every downloaded file against the archive's `.CHECKSUM` file (SHA-256). `DATA_SHA256.txt`
lists the checksum and size of every input file we used. The spot archive files were not kept after conversion; their
checksums are in `data/minute_spot/download_log.csv`, which is listed. The universe ranks each name by trailing
30-day mean quote volume known at the close of each day, among names listed for at least 90 days, after excluding
perpetuals whose underlying is not a crypto asset (`experiments/minute_universe_data.py`).

The REST CSV files are used only by part A9 of `orderflow/report4.py` (spot Amihud measures and a spot replication of
the one-minute VPIN levels). We did not record the exact invocation that downloaded them. On the minutes they share
with the archive spot klines, close and volume are identical for 99.99% of minutes in each of the five coins
(`report4.json`, `A16_spot_taker`, `consistency_with_csv`).

## 4. Steps

`run_all.sh` runs the steps by stage (`check`, `results`, `train`, `data`, `all`; see its header). Table 1 gives the order and what each step writes.

**Table 1. Steps, outputs and run times**

| Step | Command (from `code/`) | Writes | Run time |
|---|---|---|---|
| 1 | Data download (Section 3) | `data/` | depends on bandwidth; not timed |
| 2 | `python3 -m orderflow.run train` | `gbm_*.txt`, `nn_*_s{0,1,2}.pt`, `train_log.json` | not timed in total; one Mamba-style seed on hourly bars took about 170 s |
| 3 | `python3 -m orderflow.run select_df` | `df_select.json` | not timed |
| 4 | `python3 -m orderflow.run predict` | `pred_<bar size>/` | not timed |
| 5 | `python3 -m orderflow.run train2` | `gbm15_*.txt`, `nn_intra_*.pt`, `train2_log.json` | not timed in total; one intrabar Mamba-style seed took about 430 s |
| 6 | `python3 -m orderflow.run predict2` | `pred2_<bar size>/` | not timed |
| 7 | `python3 -m orderflow.report` | `report.json`, `report.md` (the plan's tests) | 18 s |
| 8 | `python3 -m orderflow.report2` | `report2.json`, `vpin2_by_symbol.csv` | 37 s (peak memory 8.7 GB) |
| 9 | `python3 -m orderflow.report3` | `report3.json`, `vpin3_by_symbol.csv` | 37 s |
| 10 | `python3 -m orderflow.report4 A9 A10 A11 A13 A14 A12 A16 A18 A19 A20 A21` | `report4.json`, `vpin4_1min_by_symbol.csv` | 97 s |
| 11 | `python3 -m orderflow.report5` | `report5.json` (addendum B) | 106 s |
| 12 | `python3 -m orderflow.report6 C1 C3 C4 C5` | `report6.json` (addendum C) | 167 s |
| 13 | `python3 -m orderflow.report7` | `report7.json` (addendum D) | 185 s |
| 14 | `python3 -m orderflow.report8` | `report8.json` (addendum E) | 170 s |
| 15 | `python3 -m orderflow.jfm_figures`, `python3 -m orderflow.frl_figures` | `paper/figures_rerun/` (Figures 2 and 1, to compare with `paper/figures/`) | seconds |
| 16 | `python3 -m pytest tests/test_orderflow.py -q`; from the package root, `python3 verify_outputs.py` (renders every table in memory and compares it with `paper/tables/`) | nothing | about 30 s |

Steps 7 to 15 need only the result files and predictions of steps 2 to 6, and the data. A reader who wants to check the
tables without any computation can run step 16 directly: the result files are in `code/runs/orderflow/`.

The fitted estimators are trained on ten large contracts from March 2021 to December 2022 and evaluated on 260 other
contracts from January 2023 to August 2026 (`orderflow/run.py`: `DEV`, `TRAIN`, `TEST`). Random numbers have fixed
seeds: LightGBM uses seed 0 with 8 threads; the neural networks use seeds 0, 1 and 2; every permutation placebo and
bootstrap uses `numpy.random.default_rng` with the seed recorded in the script and in the result file. The neural
networks were trained on the Apple-silicon GPU (PyTorch MPS), where training is not guaranteed to be bit-for-bit
reproducible; the trained models are included, so the predictions and everything after them can be reproduced exactly.

## 5. Where each table and figure comes from

| In the paper | Table file | Generator | Result keys read |
|---|---|---|---|
| Table 1 | `tabB0_desc.tex` | `jfm_tables` | `report5.json`: `B0` |
| Table 2 | `tab_main_jfm.tex` | `jfm_tables` (rows of `frl_tables.table1`) | `report2.json`: `metrics` |
| Figure 1 | `fig1_r2_by_bar_size.pdf` | `frl_figures` | `report2.json`, `report3.json` |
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

Tables B.1 and B.5 are typed in the manuscript source: B.1 reports the plan's tests, whose results are in
`report.json` (`tests`), and B.5 lists the plans and addenda. The table above was read off the functions of
`orderflow/jfm_tables.py` and `orderflow/frl_tables.py`; where they differ, the code is authoritative. Numbers quoted in the text
were checked against the result files by a script of the manuscript folder (`checks/check_text.py`, not included
because it reads the manuscript source).

## 6. Verification record

The run times in Table 1 were measured on 5 December 2026 on the machine of Section 2 (10 CPU cores, 24 GB of
memory); steps 7 to 14 took about 14 minutes. On that day we ran three checks.

First, we ran steps 7 to 14 with the code of this package. We used a copy of the package linked to the data and to
the stored per-bar predictions, and first deleted every `report*.json`, `report.md` and the three `vpin*_by_symbol.csv`
files the steps write. The regenerated result files have 13,803 numeric entries. Of these, 13,795 are bit-identical
to the stored files, and the other 8 are undefined in both (the correlation of the constant estimator, NaN). Text
entries differ only in the path of the addendum that `report5`, `report7` and `report8` record. The CSV files and
`report.md` are byte-identical. From the regenerated files, `orderflow.jfm_tables --check` found no difference in its
19 tables. Figures 1 and 2, regenerated with `frl_figures` and `jfm_figures`, are pixel-identical to the paper's
figures at 100 dpi.

Second, we started from the raw one-minute klines of three test contracts (1000BONKUSDT, GALAUSDT and SEIUSDT) and
recomputed, at all four bar sizes, the taker-buy share and the 19 estimator columns that involve no neural network.
These include the LightGBM and least-squares estimators, evaluated with the stored models. The largest absolute
difference from the stored predictions is 0. (`orderflow/bars.py`, `estimators.py` and `run.py` are identical in this
package and in the research repository.)

Third, in a fresh copy of this package without any data, `./run_all.sh check` passed. All 20 unit tests passed, and
all 26 generated tables (19 from `jfm_tables` and 7 from `frl_tables`) equal the files in `paper/tables/`.

We did not rerun the data download (step 1) or the training (steps 2, 3 and 5). We also did not recompute the neural
networks' predictions (part of steps 4 and 6).

## 7. Analysis plans

The plan, its revision and the five addenda are internal documents; they were not registered externally, and their
timing cannot be verified independently. Appendix Table B.5 of the paper describes what each one specified and when
it was written relative to the computations. `MANIFEST_SHA256.txt` gives the checksums of the files as they were at
submission. The review copy of the plan (`RESEARCH_PLAN_anonymized.md`) replaces one identifying detail and keeps the
line numbers; its checksum is listed separately. The English translation marks internal references as such.
