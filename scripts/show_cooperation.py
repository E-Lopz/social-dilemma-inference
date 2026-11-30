"""Show how often each player cooperated after each observation, in a saved run.

uv run python scripts/show_cooperation.py outputs/naive_tabular/naive_tabular_ipd/seed0

Works for two-action matrix games; see ``sdi/evaluation/cooperation.py``.
"""

import argparse
from pathlib import Path

from sdi.evaluation.cooperation import cooperation_table

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="a folder saved by a training script")
    print(cooperation_table(parser.parse_args().run))
