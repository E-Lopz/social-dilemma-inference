"""The simulators play by the rules of the games and of the machines."""

import numpy as np
import pytest
import torch

from sdi.agents.crowd import CrowdAgent
from sdi.inference.machine_worlds import make_world
from sdi.inference.machines import memory_one_machines, named_rules, reaction_rules
from sdi.inference.round_game import round_game
from sdi.training.experiment import make_env
from sdi.training.rollout import play

PD = dict(game="prisoners_dilemma", payoffs=dict(R=2, S=-1, T=3, P=0), n_rounds=49)
COIN = dict(game="coin_game", height=3, width=3, n_rounds=50, penalty=2)


def build(settings: dict, names=None, noise=0.1, hazard=0.0, seed=0):
    env = make_env(**settings, noise=noise)
    game = round_game(env)
    machines = named_rules(game, names) if names else reaction_rules(game, 50, seed=0)
    world = make_world(
        env, game, machines, hazard=hazard, noise=noise, device="cpu", seed=seed
    )
    return env, machines, world


@pytest.mark.parametrize("settings", [PD, COIN])
def test_a_simulated_game_pays_what_the_env_pays(settings):
    """Our payoff and our observations, against the same opponents played in the env."""
    env, machines, world = build(settings)
    rng = np.random.default_rng(0)

    class Uniform:
        def reset(self, batch_size):
            self.n = batch_size

        def act(self, obs, rng):
            return rng.integers(env.n_actions, size=self.n)

    played = play(env, [Uniform(), CrowdAgent(env, machines)], 3000, rng)
    world.reset(3000)
    rows = [
        world.step(torch.as_tensor(rng.integers(env.n_actions, size=3000)))
        for _ in range(env.n_rounds)
    ]
    ours = torch.stack([r[1] for r in rows], 1).numpy().mean(1)
    theirs = played.rewards[:, :, 0].mean(1)
    error = np.hypot(ours.std(), theirs.std()) / np.sqrt(3000)
    assert abs(ours.mean() - theirs.mean()) < 4 * error


@pytest.mark.parametrize("settings", [PD, COIN])
def test_ahead_gives_the_step_that_then_happens(settings):
    """``ahead`` with the executed actions gives the payoff, and the next observation is
    among those it calls possible."""
    env, _, world = build(settings, noise=0.0)
    rng = np.random.default_rng(1)
    obs = world.reset(400)
    for _ in range(10):
        ours = torch.as_tensor(rng.integers(env.n_actions, size=400))
        nxt, reward, theirs = world.step(ours)
        for a in range(env.n_actions):
            for b in range(env.n_actions):
                at = (ours == a) & (theirs == b)
                then, chance, paid = world.ahead(obs[at], ours[at], theirs[at])
                torch.testing.assert_close(paid.float(), reward[at].float())
                torch.testing.assert_close(chance.sum(-1), torch.ones(len(then)))
                said = (then == nxt[at][:, None]) & (chance > 0)
                assert (said.sum(-1) == 1).all()
        obs = nxt


def test_the_coin_game_ahead_is_the_envs_own_table():
    env, _, world = build(COIN)
    table = env.tables
    s, a, b = np.indices((env.n_states, env.n_actions, env.n_actions)).reshape(3, -1)
    then, chance, paid = world.ahead(*map(torch.as_tensor, (s, a, b)))
    np.testing.assert_array_equal(then.numpy(), table.next_states[s, a, b])
    np.testing.assert_allclose(chance.numpy(), table.next_probs[s, a, b], atol=1e-6)
    np.testing.assert_allclose(paid.numpy(), table.rewards[s, a, b, 0], atol=1e-6)


def test_the_hazard_brings_new_opponents_with_a_clean_memory():
    """Grim is never kind again after we were unkind, unless someone new comes."""
    _, _, world = build(PD, ["Grim"], noise=0.0, hazard=0.1)
    world.reset(20000)
    world.step(torch.ones(20000, dtype=torch.long))
    _, _, theirs = world.step(torch.zeros(20000, dtype=torch.long))
    assert (theirs == 0).float().mean().item() == pytest.approx(0.1, abs=0.01)


def test_memory_one_crowd_answers_the_last_round():
    env = make_env(**PD, noise=0.0)
    machines = memory_one_machines(1, seed=3)
    agent = CrowdAgent(env, machines)
    rng = np.random.default_rng(0)
    for own in (0, 1):
        for other in (0, 1):
            agent.reset(20000)
            agent.act(np.zeros(20000, dtype=int), rng)
            kind = agent.act(np.full(20000, 1 + 2 * own + other), rng) == 0
            want = machines.kind[0, 1 + 2 * other + own]
            assert kind.mean() == pytest.approx(want, abs=0.02)


@pytest.mark.parametrize("settings", [PD, COIN])
def test_a_guest_in_our_seat_plays_like_the_crowd(settings):
    """``suggest`` against the same two crowds played in the env."""
    env, machines, world = build(settings)
    agents = [CrowdAgent(env, machines), CrowdAgent(env, machines)]
    played = play(env, agents, 3000, np.random.default_rng(0)).rewards[:, :, 0]
    world.reset(3000)
    ours = [world.step(world.suggest()[0])[1] for _ in range(env.n_rounds)]
    ours = torch.stack(ours, 1).numpy().mean(1)
    error = np.hypot(ours.std(), played.mean(1).std()) / np.sqrt(3000)
    assert abs(ours.mean() - played.mean()) < 4 * error
