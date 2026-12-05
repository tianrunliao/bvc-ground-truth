#!/bin/bash
# All steps of README.md, Table 1, in order.  Usage, from the package root:
#   ./run_all.sh check      step 16 only: unit tests and table check from the included result files (about 30 s)
#   ./run_all.sh results    steps 7-16: result files, tables and figures from data and predictions
#   ./run_all.sh train      steps 2-6: training and per-bar predictions (needs the data)
#   ./run_all.sh data       step 1: downloads about 13 GB from data.binance.vision
#   ./run_all.sh all        steps 1-16
# Steps 7-14 overwrite the result files in code/runs/orderflow/; paper/tables/ and paper/figures/ are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/code"
stage="${1:-check}"

data() {
  python3 experiments/broad_universe_data.py download --file-threads 4 --rate 8
  python3 experiments/broad_universe_data.py build
  python3 experiments/minute_universe_data.py plan --top-n 30
  python3 experiments/minute_universe_data.py download --top-n 30 --file-threads 4 --rate 8
  python3 -I experiments/spot_minute_data.py
  python3 -I experiments/aggtrades_check.py
  # The spot CSV files in data/spot/ (used only by part A9 of report4) came from the Binance REST endpoint
  # /api/v3/klines with data_processing/data_processor.py; the invocation was not recorded (README.md, Section 3).
}

train() {
  python3 -m orderflow.run train
  python3 -m orderflow.run select_df
  python3 -m orderflow.run predict
  python3 -m orderflow.run train2
  python3 -m orderflow.run predict2
}

results() {
  python3 -m orderflow.report
  python3 -m orderflow.report2
  python3 -m orderflow.report3
  python3 -m orderflow.report4 A9 A10 A11 A13 A14 A12 A16 A18 A19 A20 A21
  python3 -m orderflow.report5
  python3 -m orderflow.report6 C1 C3 C4 C5
  python3 -m orderflow.report7
  python3 -m orderflow.report8
  python3 -m orderflow.jfm_figures      # Figure 2 -> paper/figures_rerun/
  python3 -m orderflow.frl_figures      # Figure 1 (and figures of a related letter) -> paper/figures_rerun/
  # Tables are not written here: verify_outputs.py renders them in memory and compares them with paper/tables/.
}

check() {
  python3 -m pytest tests/test_orderflow.py -q
  (cd .. && python3 verify_outputs.py)
}

case "$stage" in
  check) check ;;
  results) results; check ;;
  train) train ;;
  data) data ;;
  all) data; train; results; check ;;
  *) echo "unknown stage: $stage (check | results | train | data | all)"; exit 2 ;;
esac
