"""Train two naive actor-critic learners with tabular policies and critics.

uv run python scripts/train_naive_tabular.py --config configs/naive_tabular_ipd.yaml --seed 0

``sdi/training/experiment.py`` describes the config and the files it saves.
"""

from sdi.training.experiment import main

if __name__ == "__main__":
    main("naive", "tabular")
