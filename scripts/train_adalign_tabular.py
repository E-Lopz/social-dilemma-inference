"""Train two AdAlign learners with tabular policies and critics.

uv run python scripts/train_adalign_tabular.py --config configs/adalign_tabular_ipd.yaml --seed 0

``sdi/training/experiment.py`` describes the config and the files it saves.
"""

from sdi.agents.adalign import adalign_weights
from sdi.training.experiment import main

if __name__ == "__main__":
    main("adalign", "tabular", adalign_weights)
