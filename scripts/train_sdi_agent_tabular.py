"""Train two sdi-agents with tabular policies and critics.

uv run python scripts/train_sdi_agent_tabular.py \
    --config configs/sdi_agent_tabular_donation_game.yaml --seed 0

``sdi/training/sdi_agent.py`` describes the config and the files it saves.
"""

from sdi.training.sdi_agent import main

if __name__ == "__main__":
    main("tabular")
