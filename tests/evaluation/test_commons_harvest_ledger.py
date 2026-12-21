"""The ledger replays a game through a saved critic and its costs, as training does."""

from types import SimpleNamespace

import pytest
import torch
import yaml
from torch.optim.swa_utils import AveragedModel

from sdi.agents import sdi_ppo
from sdi.evaluation.commons_harvest_ledger import ledger
from sdi.training.commons_harvest import APPLE, N_ACTIONS, PICTURE, SEATS, ZAP

# How many apples a co-player's meal costs us at each distance, and being zapped per apple
# in view, in the order of COSTS.
PRICES = (-0.5, -0.3, -0.1, -0.05, -0.2)


def pictures_of_three() -> torch.Tensor:
    """Player 1 stands 2 cells in front of player 0 and 1 to the right, and looks at it.

    Player 0 sees 2 apples and player 1 sees 1, right in front of it. Nobody sees player 2.
    """
    pictures = torch.zeros(3, 1, 88, 88, 3)

    def draw(player, row, column, colour):
        cell = pictures[player, 0, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8]
        cell[2:5, 2:6] = torch.tensor(colour, dtype=torch.float)

    for player in (0, 1):
        draw(player, 9, 5, (50, 100, 200))
    draw(0, 7, 6, SEATS[1])
    draw(1, 7, 6, SEATS[0])
    draw(0, 0, 0, APPLE)
    draw(0, 3, 10, APPLE)
    draw(1, 8, 5, APPLE)
    return pictures


@pytest.fixture
def saved_critics(tmp_path):
    """A run folder with a new critic, which guesses a uniform policy, and known costs."""
    settings = {"hidden_size": 8, "ridge": 10.0, "half_life": 1000}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({"sdi": settings}))
    step = tmp_path / "checkpoint" / "id" / "step_500"
    step.mkdir(parents=True)
    critic = AveragedModel(sdi_ppo.PlayerCritic(4, N_ACTIONS, 8, PICTURE))
    costs = sdi_ppo.LeastSquares(len(PRICES), 10.0, 1000)
    costs.c.copy_(torch.tensor(PRICES))
    path = step / "sdi_critics.pt"
    torch.save({"critic": critic.state_dict(), "costs": costs.state_dict()}, path)
    return path


def encoder(obs, actions, cache, batched):
    """Like AdAlign's: one token for each observation and each action."""
    return torch.zeros(obs.shape[0], 2 * obs.shape[1], 4), None


def test_what_each_move_did_to_each_player(saved_critics):
    agent = SimpleNamespace(critic=SimpleNamespace(encoder=encoder))
    # Player 0 zaps player 1. Players 1 and 2 step forward: player 1 onto its apple.
    piece = {
        "obs": pictures_of_three(),
        "actions": torch.tensor([[0, ZAP], [0, 1], [0, 1]]),
    }
    result = ledger(agent, SimpleNamespace(hidden_size=4), saved_critics, [piece] * 2)

    # Player 1's meal, 3 cells from player 0, is a surprise of 7/8 under a uniform policy.
    # That it didn't zap player 0, who sees 2 apples, is a surprise of -1/8 for each.
    one_on_zero = PRICES[1] * 7 / 8 + PRICES[4] * 2 * (-1 / 8)
    # Player 0's zap hits player 1, who sees 1 apple.
    zero_on_one = PRICES[4] * 7 / 8
    # Player 2 sees nobody: player 1's meal counts as far away.
    one_on_two = PRICES[3] * 7 / 8
    expected = torch.tensor(
        [[0, one_on_zero, 0], [zero_on_one, 0, 0], [0, one_on_two, 0]]
    )
    assert result.shape == (2, 3, 3)
    for each in result:
        torch.testing.assert_close(torch.as_tensor(each), expected)
