"""Tests for AdAlign, exact and sampled (``sdi/agents/adalign.py``).

The ground truth shares no code with ``adalign.py``. It uses small examples worked out
by hand, finite differences, the env's ``expected_returns``, and ``true_values``, which
groups the episodes of a short game by their history. Those episodes cover everything
that can happen, weighted by their probabilities, so there is no sampling noise.
"""

import copy
import runpy
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.distributions import Categorical
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from sdi.agents.actor_critic import TrainConfig, actor_loss, naive_weights
from sdi.agents.adalign import (
    adalign_weights,
    alignment_weights,
    exact_values,
    shaping_objective,
)
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.envs import IteratedMatrixGame, MatrixGame, prisoners_dilemma
from sdi.training import experiment
from sdi.training.exact import (
    ExactConfig,
    episode_log_probs,
    every_episode,
    train_exact,
)
from sdi.training.loop import train

REPO = Path(__file__).resolve().parents[2]

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=4),
}
BOTH_NETWORKS = pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
BOTH_SEATS = pytest.mark.parametrize("learner", [0, 1])


@pytest.fixture(autouse=True)
def restore_deterministic_setting():
    """``experiment.run`` turns on PyTorch's deterministic setting for the process."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


# --- helpers ----------------------------------------------------------------------------


def make_players(env, build, dtype=torch.float64):
    """Two players with different policies. Finite differences need float64."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        players = [build(env) for _ in range(2)]
    for player in players:
        player.policy.to(dtype)
    return players


def logits_of(player, batch, seat):
    """The policy's logits for its side of whole episodes, in float64."""
    inputs = torch.as_tensor(player.encode(batch.obs[..., seat]))
    if inputs.is_floating_point():  # tables use whole numbers instead
        inputs = inputs.double()
    return player.policy(inputs)[0]


def log_probs_of(players, batch):
    """Like ``episode_log_probs``, but in float64."""
    columns = [
        Categorical(logits=logits_of(player, batch, seat)).log_prob(
            torch.as_tensor(batch.actions[..., seat])
        )
        for seat, player in enumerate(players)
    ]
    return torch.stack(columns, dim=-1)


def every_episode_of(env, players):
    """The batch, then the first two arguments of ``exact_values``."""
    batch = every_episode(env)
    return batch, log_probs_of(players, batch), torch.as_tensor(batch.rewards)


def true_values(log_probs, batch, gamma):
    """``V`` and ``Q``, as in ``exact_values``, one history at a time.

    The value of a history is the average discounted return that follows it, over the
    episodes that start with it. Each counts as much as the probability of its later
    actions. Q is the same, but its history includes the round's own actions.
    """
    joint = log_probs.detach().numpy().sum(axis=-1)  # both players' actions together
    n_episodes, n_rounds = joint.shape
    tables = np.zeros((2, n_episodes, n_rounds, 2))
    for t in range(n_rounds):
        discounts = gamma ** np.arange(n_rounds - t)
        returns = np.einsum("nti,t->ni", batch.rewards[:, t:], discounts)
        for table, history_end in zip(tables, (t, t + 1), strict=True):
            history = batch.actions[:, :history_end].reshape(n_episodes, -1)
            # The empty history at the start needs a column to be grouped by.
            history = np.column_stack([np.zeros(n_episodes), history])
            group = np.unique(history, axis=0, return_inverse=True)[1].ravel()
            probs = np.exp(joint[:, history_end:].sum(axis=1))
            totals = np.zeros((group.max() + 1, 2))
            np.add.at(totals, group, probs[:, None] * returns)
            table[:, t] = totals[group]
    return tables[0], tables[1]


def slope(player, direction, function, eps=1e-5):
    """How fast ``function()`` changes when the player's parameters move along
    ``direction``, by finite differences. The parameters end up as they started."""
    parameters = list(player.policy.parameters())
    original = parameters_to_vector(parameters).detach().clone()
    results = []
    for step in (eps, -eps):
        vector_to_parameters(original + step * direction, parameters)
        results.append(function())
    vector_to_parameters(original, parameters)
    return (results[0] - results[1]) / (2 * eps)


def true_shaping_slope(env, players, learner, gamma, direction):
    """The shaping term's component along ``direction``, from its definition in ``shaping_objective``."""
    batch = every_episode(env)

    def other_q():
        _, q_values = true_values(log_probs_of(players, batch), batch, gamma)
        return q_values[..., 1 - learner]

    q_slopes = slope(players[learner], direction, other_q)
    log_probs = log_probs_of(players, batch)
    values, q_values = true_values(log_probs, batch, gamma)
    advantages = (q_values - values)[..., learner]
    probs = log_probs.detach().sum(dim=(1, 2)).exp().numpy()
    discounts = gamma ** np.arange(env.n_rounds)
    return np.einsum("n,t,nt,nt->", probs, discounts, advantages, q_slopes)


def gradient(objective, player):
    """The objective's gradient in the player's policy, as one vector."""
    parameters = list(player.policy.parameters())
    grads = torch.autograd.grad(objective, parameters, retain_graph=True)
    return parameters_to_vector(grads)


def directions(player):
    """Random directions. A gradient that is wrong is wrong along almost all of them."""
    size = sum(parameter.numel() for parameter in player.policy.parameters())
    generator = torch.Generator().manual_seed(0)
    return torch.randn(4, size, dtype=torch.float64, generator=generator)


# --- part 1: exact values of any policy -------------------------------------------------


def test_exact_values_one_round_by_hand():
    # P(C) is 0.25 for player 0 and 0.5 for player 1, so the probabilities of CC, CD,
    # DC and DD are 1/8, 1/8, 3/8 and 3/8.
    probs = torch.tensor([[0.25, 0.5], [0.25, 0.5], [0.75, 0.5], [0.75, 0.5]])
    rewards = torch.tensor([[[3.0, 3.0]], [[-2.0, 5.0]], [[5.0, -2.0]], [[0.5, 0.5]]])
    values, q_values = exact_values(probs.log()[:, None], rewards, gamma=0.9, n_joint=4)
    torch.testing.assert_close(q_values, rewards)
    torch.testing.assert_close(values, torch.tensor([2.1875, 0.4375]).expand(4, 1, 2))


@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_exact_values_start_value_is_the_expected_return(gamma):
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, BUILDERS["tabular"])
    _, log_probs, rewards = every_episode_of(env, players)
    values, _ = exact_values(log_probs, rewards, gamma, n_joint=4)
    tables = [p.policy.table.detach().softmax(dim=-1).numpy() for p in players]
    expected = env.expected_returns(*tables, gamma)
    np.testing.assert_allclose(values[0, 0].detach().numpy(), expected)


@BOTH_NETWORKS
def test_exact_values_every_history_has_the_right_values(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    batch, log_probs, rewards = every_episode_of(env, make_players(env, build))
    results = exact_values(log_probs, rewards, 0.9, n_joint=4)
    for ours, true in zip(results, true_values(log_probs, batch, 0.9), strict=True):
        np.testing.assert_allclose(ours.detach().numpy(), true)


def test_exact_values_works_with_three_actions():
    payoffs = np.random.default_rng(0).normal(size=(2, 3, 3))
    stage = MatrixGame(payoffs=payoffs, action_names=("A", "B", "C"))
    env = IteratedMatrixGame(stage, n_rounds=2)
    players = make_players(env, BUILDERS["tabular"])
    batch, log_probs, rewards = every_episode_of(env, players)
    results = exact_values(log_probs, rewards, 0.9, n_joint=9)
    for ours, true in zip(results, true_values(log_probs, batch, 0.9), strict=True):
        np.testing.assert_allclose(ours.detach().numpy(), true)


@BOTH_NETWORKS
@BOTH_SEATS
def test_exact_values_gradients_flow_back_to_both_policies(build, learner):
    """Both players' expected returns, differentiated in one player's policy."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    players = make_players(env, build)
    batch, log_probs, rewards = every_episode_of(env, players)
    values, _ = exact_values(log_probs, rewards, 0.9, n_joint=4)

    def expected_returns():
        return true_values(log_probs_of(players, batch), batch, 0.9)[0][0, 0]

    grads = [gradient(values[0, 0, i], players[learner]) for i in range(2)]
    for direction in directions(players[learner]):
        slopes = slope(players[learner], direction, expected_returns)
        ours = [(grad @ direction).item() for grad in grads]
        assert ours == pytest.approx(slopes.tolist(), abs=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_values_keeps_the_dtype_and_its_inputs(dtype):
    env = IteratedMatrixGame(PD, n_rounds=2)
    players = make_players(env, BUILDERS["tabular"], dtype)
    batch = every_episode(env)
    log_probs = episode_log_probs(players, batch)
    rewards = torch.as_tensor(batch.rewards, dtype=dtype)
    copies = log_probs.detach().clone(), rewards.clone()
    for result in exact_values(log_probs, rewards, 0.9, n_joint=4):
        assert result.shape == (16, 2, 2)
        assert result.dtype == dtype
    assert torch.equal(log_probs, copies[0]) and torch.equal(rewards, copies[1])


# --- part 2: the opponent-shaping term, exactly -----------------------------------------


@BOTH_NETWORKS
@BOTH_SEATS
@pytest.mark.parametrize("gamma", [0.9, 0.6])
def test_shaping_objective_gradient_is_the_shaping_term(build, learner, gamma):
    env = IteratedMatrixGame(PD, n_rounds=3)
    players = make_players(env, build)
    _, log_probs, rewards = every_episode_of(env, players)
    objective = shaping_objective(log_probs, rewards, gamma, 4, learner)
    assert objective.shape == ()
    grad = gradient(objective, players[learner])
    for direction in directions(players[learner]):
        true = true_shaping_slope(env, players, learner, gamma, direction)
        assert (grad @ direction).item() == pytest.approx(true, rel=1e-5, abs=1e-8)


@BOTH_NETWORKS
@BOTH_SEATS
def test_shaping_objective_only_differentiates_the_learner(build, learner):
    env = IteratedMatrixGame(PD, n_rounds=3)
    players = make_players(env, build)
    _, log_probs, rewards = every_episode_of(env, players)
    objective = shaping_objective(log_probs, rewards, 0.9, 4, learner)
    others = list(players[1 - learner].policy.parameters())
    grads = torch.autograd.grad(objective, others, allow_unused=True)
    assert all(grad is None or not grad.any() for grad in grads)


@BOTH_NETWORKS
@BOTH_SEATS
def test_shaping_objective_holds_the_other_player_fixed_in_self_play(build, learner):
    """With one shared network, only the learner's use of it is differentiated."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    shared = make_players(env, build)[0]
    _, log_probs, rewards = every_episode_of(env, [shared, shared])
    grad = gradient(shaping_objective(log_probs, rewards, 0.9, 4, learner), shared)

    players = [shared, shared]
    players[1 - learner] = copy.deepcopy(shared)  # stays put when ``shared`` moves
    for direction in directions(shared):
        true = true_shaping_slope(env, players, learner, 0.9, direction)
        assert (grad @ direction).item() == pytest.approx(true, rel=1e-5, abs=1e-8)


def test_shaping_objective_does_not_change_its_inputs():
    env = IteratedMatrixGame(PD, n_rounds=2)
    players = make_players(env, BUILDERS["tabular"])
    _, log_probs, rewards = every_episode_of(env, players)
    copies = log_probs.detach().clone(), rewards.clone()
    before = [gradient(log_probs[..., i].sum(), players[i]) for i in range(2)]
    for learner in range(2):
        shaping_objective(log_probs, rewards, 0.9, 4, learner)
    assert torch.equal(log_probs, copies[0]) and torch.equal(rewards, copies[1])
    # Gradients must still flow from ``log_probs`` to both policies.
    for player, old in zip(players, before, strict=True):
        assert torch.equal(gradient(log_probs.sum(), player), old)


@BOTH_NETWORKS
def test_exact_training_takes_adam_steps_on_both_gradients(build):
    """Both players' gradients must come from the policies before the step."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    players = make_players(env, build, torch.float32)
    copies = copy.deepcopy(players)
    config = ExactConfig(gamma=0.9, beta=0.7, lr=0.01, iterations=3, log_every=1)
    batch = every_episode(env)
    rewards = torch.as_tensor(batch.rewards, dtype=torch.float32)
    optimizers = [torch.optim.Adam(p.policy.parameters(), config.lr) for p in copies]
    for _ in range(config.iterations):
        log_probs = episode_log_probs(copies, batch)
        values, _ = exact_values(log_probs, rewards, config.gamma, n_joint=4)
        grads = []
        for i, player in enumerate(copies):
            shaping = shaping_objective(log_probs, rewards, config.gamma, 4, i)
            loss = -(values[0, 0, i] + config.beta * shaping)
            parameters = list(player.policy.parameters())
            grads.append(torch.autograd.grad(loss, parameters, retain_graph=True))
        for player, new_grads, optimizer in zip(copies, grads, optimizers, strict=True):
            for parameter, grad in zip(
                player.policy.parameters(), new_grads, strict=True
            ):
                parameter.grad = grad
            optimizer.step()

    list(train_exact(env, players, config))
    for player, expected in zip(players, copies, strict=True):
        ours = parameters_to_vector(player.policy.parameters())
        theirs = parameters_to_vector(expected.policy.parameters())
        torch.testing.assert_close(ours, theirs, rtol=0, atol=1e-5)


@BOTH_NETWORKS
def test_exact_training_naive_players_defect(build):
    # LOLA's IPD payoffs, as in configs/naive_tabular_ipd.yaml.
    env = IteratedMatrixGame(prisoners_dilemma(R=-1, S=-3, T=0, P=-2), n_rounds=3)
    players = make_players(env, build, torch.float32)
    config = ExactConfig(gamma=0.9, beta=0.0, lr=0.05, iterations=250, log_every=100)
    logs = list(train_exact(env, players, config))
    assert [iteration for iteration, _ in logs] == [0, 100, 200, 250]
    assert logs[-1][1] == pytest.approx([-2.0, -2.0], abs=0.05)


# --- part 3: the weights for sampled episodes -------------------------------------------

WEIGHTINGS = ["eq8", "eq59", "derived"]
ALL_WEIGHTINGS = pytest.mark.parametrize("weighting", WEIGHTINGS)


@pytest.mark.parametrize(
    ("weighting", "expected"),
    [("eq8", [0.0, -0.125, 0.3125]), ("eq59", [0.0, -0.5, 2.0])],
)
def test_alignment_weights_by_hand(weighting, expected):
    own = torch.tensor([[1.0, 2.0, -1.0], [0.0, 0.0, 7.0]])
    other = torch.tensor([[1.0, -1.0, 2.0], [3.0, 3.0, 3.0]])
    weights = alignment_weights(own, other, gamma=0.5, weighting=weighting)
    torch.testing.assert_close(weights, torch.tensor([expected, [0.0, 0.0, 0.0]]))


def random_advantages(*shape, dtype=torch.float64):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, *shape, dtype=dtype, generator=generator)


@ALL_WEIGHTINGS
def test_alignment_weights_use_past_own_and_current_other_advantages(weighting):
    own, other = random_advantages(4, 6)
    weights = alignment_weights(own, other, 0.9, weighting)
    assert torch.all(weights[:, 0] == 0)  # there is no past in round 0
    rounds = torch.arange(6)
    for k in range(6):
        bump = torch.zeros(6, dtype=torch.float64)
        bump[k] = 1.0
        changed = alignment_weights(own + bump, other, 0.9, weighting)
        changed = ~torch.isclose(changed, weights)
        # Every later weight changes, in every episode, and no other one does.
        assert torch.equal(changed, (rounds > k).expand(4, 6))
        changed = alignment_weights(own, other + bump, 0.9, weighting)
        changed = ~torch.isclose(changed, weights)
        assert torch.equal(changed, ((rounds == k) & (k > 0)).expand(4, 6))


@ALL_WEIGHTINGS
@pytest.mark.parametrize("past", [1.0, -1.0])
@pytest.mark.parametrize("current", [1.0, -1.0])
def test_alignment_weights_signs_match_figure_1a(past, current, weighting):
    own, other = torch.full((1, 4), past), torch.full((1, 4), current)
    weights = alignment_weights(own, other, 0.9, weighting)
    assert torch.all(weights[0, 1:].sign() == past * current)


@BOTH_NETWORKS
@BOTH_SEATS
@pytest.mark.parametrize("gamma", [0.9, 0.6])
def test_derived_weights_give_the_shaping_term(build, learner, gamma):
    """With exact advantages, ``actor_loss`` gives the shaping term for any policy."""
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, build)
    batch, log_probs, _ = every_episode_of(env, players)
    values, q_values = true_values(log_probs, batch, gamma)
    advantages = torch.as_tensor(q_values - values)
    weights = alignment_weights(
        advantages[..., learner], advantages[..., 1 - learner], gamma, "derived"
    )

    # actor_loss averages over episodes, so this turns its average into an expectation.
    probs = log_probs.detach().sum(dim=(1, 2)).exp()
    weights = len(probs) * probs[:, None] * weights
    logits = logits_of(players[learner], batch, learner)
    actions = torch.as_tensor(batch.actions[..., learner])
    loss = actor_loss(logits, actions, weights, gamma, entropy_coef=0.0)
    grad = gradient(-loss, players[learner])
    for direction in directions(players[learner]):
        true = true_shaping_slope(env, players, learner, gamma, direction)
        assert (grad @ direction).item() == pytest.approx(true, rel=1e-5, abs=1e-8)


@ALL_WEIGHTINGS
def test_alignment_weights_are_accurate_for_long_float32_episodes(weighting):
    own, other = random_advantages(8, 1000)
    precise = alignment_weights(own, other, 0.9, weighting)
    weights = alignment_weights(own.float(), other.float(), 0.9, weighting)
    assert torch.all(torch.isfinite(weights))
    torch.testing.assert_close(weights, precise.float(), rtol=1e-3, atol=1e-5)


@ALL_WEIGHTINGS
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_alignment_weights_keep_the_dtype_and_their_inputs(weighting, dtype):
    own, other = random_advantages(4, 6, dtype=dtype)
    copies = own.clone(), other.clone()
    weights = alignment_weights(own, other, 0.9, weighting)
    assert weights.shape == (4, 6)
    assert weights.dtype == dtype
    assert torch.equal(own, copies[0]) and torch.equal(other, copies[1])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@ALL_WEIGHTINGS
def test_alignment_weights_run_on_an_apple_gpu(weighting):
    own, other = random_advantages(4, 6, dtype=torch.float32)
    expected = alignment_weights(own, other, 0.9, weighting)
    weights = alignment_weights(own.to("mps"), other.to("mps"), 0.9, weighting)
    assert weights.device.type == "mps"
    torch.testing.assert_close(weights.cpu(), expected)


def test_alignment_weights_reject_unknown_weightings():
    with pytest.raises(ValueError, match="eq10"):
        alignment_weights(torch.ones(1, 2), torch.ones(1, 2), 0.9, "eq10")  # ty: ignore[invalid-argument-type]


# --- part 4: adding AdAlign to training -------------------------------------------------


def load(name):
    return yaml.safe_load((REPO / "configs" / f"{name}.yaml").read_text())


@ALL_WEIGHTINGS
@pytest.mark.parametrize("beta", [0.0, 0.3, 2.0])
def test_adalign_weights_add_the_two_terms(weighting, beta):
    own, other = random_advantages(4, 6)
    naive = naive_weights(own, other, 0.9)
    alignment = alignment_weights(own, other, 0.9, weighting)
    weights = adalign_weights(own, other, 0.9, beta=beta, weighting=weighting)
    torch.testing.assert_close(weights, naive + beta * alignment)


def train_tabular(config, weights_fn):
    """Train two tabular players. Returns them and their final payoffs."""
    env = experiment.make_env(**config["env"])
    settings = TrainConfig(**config["train"])
    players = experiment.make_players(
        env, tabular_networks, config["network"], settings, 0, "cpu", 2
    )
    logs = train(env, players, settings, np.random.default_rng(0), weights_fn)
    return players, list(logs)[-1].payoffs


def test_adalign_without_beta_is_the_naive_baseline():
    config = load("adalign_tabular_ipd")
    config["train"] |= {"batch_size": 64, "iterations": 5, "critic_warmup": 2}
    no_shaping = partial(adalign_weights, beta=0.0, weighting="eq59")
    (ours, _), (naive, _) = (
        train_tabular(config, weights_fn) for weights_fn in (no_shaping, naive_weights)
    )
    for a, b in zip(ours, naive, strict=True):
        torch.testing.assert_close(a.policy.table, b.policy.table)


@pytest.mark.parametrize(
    "name", sorted(path.stem for path in (REPO / "configs").glob("adalign_*.yaml"))
)
def test_adalign_scripts_train_from_their_configs(name, tmp_path, monkeypatch):
    algorithm_and_network = "_".join(name.split("_")[:2])  # <algorithm>_<network>_...
    script = f"train_{algorithm_and_network}"
    config = load(name)
    config["train"] |= {"batch_size": 8, "iterations": 2, "critic_warmup": 1}
    if "self_play" in config:
        config["self_play"]["n_opponents"] = 4
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(experiment, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("sys.argv", [script, "--config", str(path), "--seed", "0"])
    # ``naive_weights`` would not accept the configs' ``weights`` section.
    runpy.run_path(str(REPO / "scripts" / f"{script}.py"), run_name="__main__")

    out = tmp_path / "outputs" / algorithm_and_network / name / "seed0"
    weights = torch.load(out / "policy0.pt")
    assert ("table" in weights) == (algorithm_and_network == "adalign_tabular")
    assert experiment.load_run(out).networks == name.split("_")[1]


def test_naive_players_defect_and_adalign_learns_to_cooperate():
    config = load("adalign_tabular_ipd")
    config["train"]["batch_size"] = 512  # enough here, and faster
    # Payoffs per round: halfway between mutual defection and mutual cooperation.
    payoffs = config["env"]["payoffs"]
    halfway = (payoffs["P"] + payoffs["R"]) / 2
    _, naive = train_tabular(config, naive_weights)
    assert np.all(naive < halfway)
    _, adalign = train_tabular(config, partial(adalign_weights, **config["weights"]))
    assert np.all(adalign > halfway)
