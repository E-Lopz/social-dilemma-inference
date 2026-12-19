"""One model, two solvers: the exact agent and the training games must agree."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from sdi.agents.coin_planner import shown_state
from sdi.envs import START, CoinGame, IteratedMatrixGame, MatrixGame
from sdi.evaluation.learned import (
    choose,
    exact_check,
    model_world,
    train_settings,
)
from sdi.evaluation.players import make_players
from sdi.inference.behaviour_world import BehaviourWorld
from sdi.inference.shared_model import SharedModel
from sdi.inference.type_world import TypeWorld
from sdi.training.learned_planner import LearnedPlannerConfig, sample_games, train

REPO = Path(__file__).resolve().parents[2]
PD = MatrixGame(
    payoffs=np.array([[[2.0, -1.0], [3.0, 0.0]], [[2.0, 3.0], [-1.0, 0.0]]]),
    action_names=("cooperate", "defect"),
)


def ipd(n_rounds: int, noise: float = 0.05) -> IteratedMatrixGame:
    return IteratedMatrixGame(PD, n_rounds, noise)


def coin(n_rounds: int = 12, noise: float = 0.1) -> CoinGame:
    return CoinGame(3, 3, n_rounds=n_rounds, penalty=2, noise=noise)


@pytest.fixture
def model() -> SharedModel:
    return SharedModel.load(REPO / "configs" / "shared_model.yaml")


def test_the_ipd_agent_is_s_min3_with_the_reactive_stranger(model):
    """The file says what ``history_planner`` was told, so the results carry over."""
    env = ipd(20)
    settings = {
        "AllC": {"kind": "memory_one", "p": [1, 1, 1, 1, 1]},
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "old": dict(
            kind="history_planner", prior=0.5, min_noise=0.025, alpha=0.1, care=1,
            depth=3, knows=["AllC", "AllD", "TFT"], partner_priors=[0.5],
            stranger=0.01, unknown_table=0.1, if_returned=True, hazard=0.02,
            hazard_in_plan=True,
        ),
    }  # fmt: skip
    old = make_players(env, settings)[-1].make().planner
    new = model.agent(env, depth=3).planner
    assert np.allclose(old.belief(old.start(1)), new.belief(new.start(1)))
    rng = np.random.default_rng(0)
    state, a, b = np.full(30, START), old.start(30), new.start(30)
    for _ in range(8):
        assert np.allclose(old.policy(a, state), new.policy(b, state), atol=1e-12)
        nxt = 1 + rng.integers(4, size=30)
        a, b, state = old.update(a, state, nxt), new.update(b, state, nxt), nxt
        assert np.allclose(old.belief(a), new.belief(b), atol=1e-12)


@pytest.mark.parametrize("env", [ipd(15), coin(15)])
def test_the_training_label_is_the_exact_agents_belief(model, env):
    """While the exact agent plays, the sampler's belief is the one the agent holds."""
    world = model.world(env)
    agent = model.agent(env, depth=1)
    rng = np.random.default_rng(0)
    state = world.reset(40, rng)
    agent.reset(40)
    for _ in range(env.n_rounds):
        moves = agent.act(state, rng)
        held = agent.planner.belief(agent._memory)
        assert np.allclose(held, world.belief(), atol=1e-12)
        state, _, _ = world.step(moves)


@pytest.mark.parametrize("hazard", [0.0, 0.1])
def test_the_board_belief_is_calibrated(model, hazard):
    """The true type is drawn by the sampler, not by the filter. So the filter is right
    only if a type believed with probability p is the true one a share p of the time."""
    world = replace(model, hazard=hazard).world(coin(20))
    games = sample_games(
        world, None, 20000, np.random.default_rng(0), alpha=0.02, epsilon=0
    )
    kinds, exact = games.kinds.numpy()[:, -1], games.exact.numpy()[:, -1]
    for k in range(world.n_types):
        true = kinds == k
        assert abs(exact[:, k].mean() - true.mean()) < 0.015
        for low, high in ((0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)):
            bin_ = (exact[:, k] >= low) & (exact[:, k] <= high)
            if bin_.sum() > 500:
                assert abs(exact[bin_, k].mean() - true[bin_].mean()) < 0.05


def test_what_was_shown_lasts_until_something_else_is():
    clear_c, clear_d, nothing = [0.9, 0.1], [0.1, 0.9], [0.5, 0.5]
    state = np.array([START])
    seen = []
    for ours, theirs in (
        (nothing, nothing),
        (clear_d, nothing),
        (nothing, clear_d),
        (nothing, nothing),
        (clear_c, nothing),
    ):
        state = shown_state(np.array([[ours, theirs]]), state)
        seen.append(int(state[0]))
    assert seen == [1, 3, 4, 4, 2]  # CC, DC, DD, DD, CD


def test_caring_counts_the_partner_only_while_it_cooperates(model):
    world = model.world(coin(50))
    assert isinstance(world, BehaviourWorld)
    tom = list(model.types).index("tom")
    rng = np.random.default_rng(0)
    world.reset(2000, rng)
    counted = {True: 0, False: 0}
    for _ in range(30):
        kind = world.kind.copy()
        _, goal, own = world.step(rng.integers(4, size=2000))
        cared = (kind == tom) & ((world.shown - 1) % 2 == 0)
        assert np.allclose(goal - own, np.where(cared, world.rewards[:, 1], 0.0))
        for flag in (True, False):
            counted[flag] += int(((kind == tom) & (cared == flag)).sum())
    assert min(counted.values()) > 1000


def test_tit_for_tat_answers_a_robbery_on_the_board(model):
    """It keeps defecting until we show cooperation, however many empty steps pass."""
    only = replace(model, types={"tit_for_tat": 0.5, "always_cooperate": 0.5}, care={})
    planner = only.planner(coin(), depth=1)
    memory = planner.start(1)
    robbed, quiet = 3, np.array([[[0.5, 0.5], [0.5, 0.5]]])  # state 3 is (D, C)
    for _ in range(3):
        assert planner.said(memory, np.array([robbed]))[0, 0, 1] > 0.85
        nxt = shown_state(quiet, np.array([robbed]))
        assert nxt[0] == robbed
        memory = planner.update_soft(memory, np.array([robbed]), nxt, quiet)


def test_the_network_learns_the_exact_answer_also_when_opponents_change(model):
    """Exact before approximate, with all six types, the hazard and the goal: on a
    3-round game, belief and policy close to exact at the histories play reaches."""
    # An alpha of 0.5 in this game, whose payoffs go from -1 to 3.
    changing = replace(model, hazard=0.1, alpha=0.5 / 4)
    env = ipd(3)
    world = changing.world(env, depth=3)
    assert isinstance(world, TypeWorld)
    config = LearnedPlannerConfig(
        alpha=0.5, epsilon=0.3, iterations=200, batch_size=512, updates=4, replay=2,
        hidden=32, lr=3e-3, target_every=20,
    )  # fmt: skip
    network, _ = train(world, config, seed=0)
    for row in exact_check(world.planner, network, config.alpha):
        assert row["belief_kl_on_path"] < 0.02
        assert row["policy_gap_on_path"] < 0.1


def recipe() -> dict:
    path = REPO / "configs" / "learned_shared.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_one_recipe_trains_every_game():
    """The games differ in their rules and payoffs and in nothing else. Alpha is the only
    setting in a game's own units, and it is the same share of the payoff range."""
    seen = {}
    for game, noise in (("prisoners_dilemma", 0.025), ("coin_game", 0.1)):
        config = choose(recipe(), "base", game)
        world = model_world(config, noise)
        settings = train_settings(config, world).to_dict()
        u = world.planner.env.stage.payoffs[0]
        assert settings.pop("alpha") == pytest.approx(0.025 * (u.max() - u.min()))
        seen[game] = settings
    assert seen["prisoners_dilemma"] == seen["coin_game"]


def test_a_training_config_cannot_have_another_goal():
    config = choose(recipe(), "base", "coin_game")
    world = model_world(config, 0.0)
    assert isinstance(world, BehaviourWorld)
    config["train"]["alpha"] = 0.1
    with pytest.raises(ValueError, match="the shared model's"):
        train_settings(config, world)


def test_the_label_free_variant_uses_nothing_hidden():
    """Its reward is a function of what both players saw, not of the type."""
    config = choose(recipe(), "label-free", "prisoners_dilemma")
    world = model_world(config, 0.025)
    settings = train_settings(config, world)
    assert settings.filter_weight == 0 and settings.move_weight > 0
    rng = np.random.default_rng(0)
    world.reset(4000, rng)
    paid = {}
    for _ in range(10):
        state, goal, _ = world.step(rng.integers(2, size=4000))
        for s in range(1, 5):
            paid.setdefault(s, set()).update(np.unique(goal[state == s]).tolist())
    assert paid == {1: {4.0}, 2: {-1.0}, 3: {2.0}, 4: {0.0}}  # CC, CD, DC, DD


def test_the_model_refuses_what_it_does_not_know(model):
    with pytest.raises(ValueError, match="unknown types"):
        replace(model, types={"grim": 1.0}, care={})
    with pytest.raises(ValueError, match="sum to 1"):
        replace(model, types={"tom": 0.5})
