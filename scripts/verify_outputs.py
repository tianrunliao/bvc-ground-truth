"""Check that the result files in runs/orderflow/ reproduce the paper's table rows in paper/tables/.

Renders all 28 tables in memory from the result files, with the code in src/
(`python -m orderflow.tables --check`), and compares each with its file in paper/tables/. Figures
are not compared byte by byte (PDF files carry creation metadata); regenerate them with
`python -m orderflow.figures`, which writes them to paper/figures_rerun/ for comparison with
paper/figures/.

Usage: python scripts/verify_outputs.py   (or `make verify`)
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")  # str: joined into PYTHONPATH


def main() -> None:
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
    )
    r = subprocess.run(
        [sys.executable, "-m", "orderflow.tables", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    print("orderflow.tables --check:", (r.stdout.strip() or r.stderr.strip()[-500:]))
    sys.exit(1 if r.returncode else 0)


if __name__ == "__main__":
    main()
