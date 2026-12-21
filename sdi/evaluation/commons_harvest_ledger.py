"""What every co-player did to every player in a recorded game, as our critic prices it.

Training fills the reciprocity ledger with these numbers (``sdi/training/commons_harvest.py``,
``SDI.ledgers``). In round t, co-player j's move b_t changes what player i can expect to get by

    A^i_j(h_t, b_t) = c · x(h_t, b_t),

where x are the five features of ``what_j_did`` (did j eat an apple at each distance from i, did
j's zap hit i; each minus its average under j's policy, as our critic guesses it) and c are the
costs that the run's regression learned. The ledger of i about j is the sum of these over the
earlier rounds. The agent does not compute it while it plays: it is the training signal that
shaped the agent's policy (see "The sdi-agent for many players" in ``sdi/agents/README.md``).
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim.swa_utils import AveragedModel

from sdi.agents import sdi_ppo
from sdi.training.commons_harvest import (
    COSTS,
    N_ACTIONS,
    PICTURE,
    read_pictures,
    what_j_did,
)


def load_critics(
    path: Path, n_features: int
) -> tuple[AveragedModel, sdi_ppo.LeastSquares]:
    """The run's averaged critic and its regression of costs, from ``sdi_critics.pt``.

    The run's settings are read from ``run.yaml`` in its folder, ``RUN/checkpoint/ID/step_N/``.
    """
    settings = yaml.safe_load((path.parents[3] / "run.yaml").read_text())["sdi"]
    states = torch.load(path, map_location="cpu")
    network = sdi_ppo.PlayerCritic(
        n_features, N_ACTIONS, settings["hidden_size"], PICTURE
    )
    critic = AveragedModel(network)
    critic.load_state_dict(states["critic"])
    costs = sdi_ppo.LeastSquares(len(COSTS), settings["ridge"], settings["half_life"])
    costs.load_state_dict(states["costs"])
    return critic.eval(), costs


@torch.no_grad()
def ledger(agent, config, critics: Path, pieces: Sequence) -> np.ndarray:
    """A^i_j(h_t, b_t) for every round t of a self-play game, ``(rounds, N, N)``, in apples.

    ``[t, i, j]`` is what j's move in round t did to i: negative if it cost i apples. It is 0
    for i = j.

    Args:
        agent: the agent that played. Its critic's encoder gives the features, as in training.
        config: AdAlign's settings of the run.
        critics: the run's ``sdi_critics.pt``, saved at the same step as the agent.
        pieces: the data of each piece of the game, as ``train._gen_sim`` returns it.
    """
    critic, costs = load_critics(Path(critics), config.hidden_size)
    rounds = []
    for data in pieces:
        obs = torch.as_tensor(np.asarray(data["obs"]))  # (N, T, H, W, 3)
        actions = torch.as_tensor(np.asarray(data["actions"]))  # (N, T + 1)
        # As in training: the encoder's output at each observation. actions[:, t + 1] is
        # the move of round t.
        tokens, _ = agent.critic.encoder(obs, actions[:, :-1], None, batched=True)
        pictures = obs[None].to(torch.uint8)
        values = critic(tokens[:, 1::2][None], pictures)
        moves = actions[None, :, 1:].long()
        did = what_j_did(read_pictures(pictures), values.log_probs, moves)
        rounds.append(costs(did)[0].permute(2, 0, 1))  # (T, N, N)
    result = torch.cat(rounds).numpy()
    players = range(result.shape[1])
    result[:, players, players] = 0
    return result
