"""Train LOQA with a tabular policy, in self-play on the Iterated Prisoner's Dilemma.

uv run python scripts/train_loqa_tabular.py --config configs/loqa_tabular_ipd.yaml --seed 42

Iterations come from the config (train.iterations); --iterations N overrides them.

``sdi/training/loqa.py`` describes the files it saves.
"""

from sdi.agents.loqa import loqa_tabular_networks
from sdi.training.loqa import main

if __name__ == "__main__":
    main("loqa_tabular", loqa_tabular_networks)
