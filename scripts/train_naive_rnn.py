"""Train two naive actor-critic learners with GRU policies and critics.

uv run python scripts/train_naive_rnn.py --config configs/naive_rnn_ipd.yaml --seed 0

``sdi/training/experiment.py`` describes the config and the files it saves.
"""

from sdi.agents.networks import gru_networks
from sdi.training.experiment import main

if __name__ == "__main__":
    main("naive_rnn", gru_networks)
