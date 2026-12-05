"""Check that the result files in runs/orderflow/ reproduce the paper's table rows in paper/tables/.

Renders every generated table in memory from the result files, with the code in src/, and compares it with the
file in paper/tables/: the 19 files written by orderflow.jfm_tables and the 7 files that the paper takes from
orderflow.frl_tables.  Figures are not compared byte by byte (PDF files carry creation metadata); regenerate them
with `python -m orderflow.jfm_figures` (Figure 2) and `python -m orderflow.frl_figures` (Figure 1); both
write to paper/figures_rerun/, to be compared visually with paper/figures/.

Usage: python scripts/verify_outputs.py   (or `make verify`)
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
FROM_FRL = [
    "tabA2_daily.tex",
    "tabA3_dev.tex",
    "tabA4_other.tex",
    "tabA5_deciles.tex",
    "tabA7_vpin_1min.tex",
    "tabA8_spot.tex",
    "tabA9_posthoc.tex",
]


def main():
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
    )
    r = subprocess.run(
        [sys.executable, "-m", "orderflow.jfm_tables", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    print("orderflow.jfm_tables --check:", (r.stdout.strip() or r.stderr.strip()[-500:]))
    sys.path.insert(0, SRC)
    from orderflow import frl_tables

    out = frl_tables.render()
    bad = [n for n in FROM_FRL if open(os.path.join(ROOT, "paper", "tables", n)).read() != out[n]]
    print("tables from orderflow.frl_tables differing from paper/tables:", bad or "none")
    sys.exit(1 if (r.returncode or bad) else 0)


if __name__ == "__main__":
    main()
