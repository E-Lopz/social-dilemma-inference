"""What we read from one episode of Commons Harvest, on small made-up episodes."""

import pytest
import torch

from sdi.evaluation.commons_harvest import ROUNDS_OUT, describe
from sdi.training.commons_harvest import APPLE, ZAP


def episode(rounds: int = 30):
    """Two players. Player 0 eats in rounds 2 and 20, player 1 zaps it in round 5."""
    obs = torch.full((2, rounds, 88, 88, 3), 50, dtype=torch.uint8)
    obs[0, 6 : 6 + ROUNDS_OUT] = 0  # a player sees black while it is out
    actions = torch.zeros(2, rounds, dtype=torch.long)
    actions[1, 5] = ZAP
    rewards = torch.zeros(2, rounds)
    rewards[0, [2, 20]] = 1
    worlds = torch.zeros(2, 144, 192, 3, dtype=torch.uint8)
    worlds[0, :3, :8] = torch.tensor(APPLE, dtype=torch.uint8)  # two apples
    worlds[1, :3, :4] = torch.tensor(APPLE, dtype=torch.uint8)  # one left
    return obs, actions, rewards, worlds


def test_what_happened_in_an_episode():
    played = torch.ones(30, dtype=torch.bool)
    result = describe(*episode(), played)
    assert result["returns"] == [2, 0]
    assert result["return"] == result["return_played"] == 1
    assert result["equality"] == pytest.approx(1 / 2)  # one of two players eats all
    assert result["sustainability"] == 11  # the mean of rounds 2 and 20
    assert result["zaps"] == result["times_zapped"] == 1 / 2
    assert result["rounds"] == 30
    assert result["apples"] == [2, 1]


def test_rounds_after_the_end_count_only_in_the_papers_return():
    obs, actions, rewards, worlds = episode()
    played = torch.arange(30) < 25
    rewards[:, 25:] = 1  # how AdAlign's code fills them
    obs[:, 25:] = 1
    result = describe(obs, actions, rewards, worlds, played)
    assert result["return"] == 1 + 5
    assert result["return_played"] == 1
    assert result["sustainability"] == 11
    assert result["rounds"] == 25


def test_nobody_eats():
    obs, actions, rewards, worlds = episode()
    played = torch.ones(30, dtype=torch.bool)
    result = describe(obs, actions, 0 * rewards, worlds, played)
    assert result["return"] == 0
    assert result["sustainability"] != result["sustainability"]  # not a number
