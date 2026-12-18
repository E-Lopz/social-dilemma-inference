"""Train AdAlign learners with GRU policies and critics.

uv run python scripts/train_adalign_rnn.py --config configs/adalign_rnn_ipd_self_play.yaml --seed 0

``sdi/training/experiment.py`` describes the config and the files it saves.
"""

from sdi.agents.adalign import adalign_weights
from sdi.training.experiment import main

if __name__ == "__main__":
    main("adalign", "rnn", adalign_weights)
