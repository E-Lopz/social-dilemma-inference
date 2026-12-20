"""Tests for the exact learning game (``sdi/inference/learning_game.py``).

The ground truth comes from elsewhere: the env's ``expected_returns``, AdAlign's
``exact_values``, autograd, and a two-round game worked out by hand. Equation numbers are
those of ``docs/sdi_agent.md``.
"""

import numpy as np
import pytest
import torch

from sdi.agents.adalign import exact_values
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learning_game import LearningGame
from sdi.training.exact import episode_log_probs, every_episode

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
# The donation game of the worked examples: cooperating costs 1 and gives the other 3.
DONATION = prisoners_dilemma(R=2, S=-1, T=3, P=0)
BOTH_SEATS = pytest.mark.parametrize("seat", [0, 1])
BOTH_NODES = pytest.mark.parametrize("nodes", ["states", "histories"])


def random_logits(seed=0):
    """Two memory-1 tables of logits, ours and the opponent's."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, 5, 2, dtype=torch.float64, generator=generator)


def memory_one_pair(game, logits):
    """Our policy and the opponent's as we see it, at every node."""
    return game.memory_one(logits[0], 0), game.memory_one(logits[1], 1)


def cooperating(*probs):
    """The logits of a memory-1 table, from P(C | START, CC, CD, DC, DD)."""
    p = torch.tensor(probs, dtype=torch.float64)
    return torch.stack([p, 1 - p], dim=-1).log()


# --- one episode ------------------------------------------------------------------------


@BOTH_SEATS
@BOTH_NODES
@pytest.mark.parametrize("noise", [0.0, 0.2])
def test_values_are_the_expected_returns(seat, nodes, noise):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=noise)
    game = LearningGame(env, seat, gamma=0.9, alpha=0.0, nodes=nodes)
    logits = random_logits()
    values = game.values(*memory_one_pair(game, logits)).v[0][0]
    tables = logits.softmax(dim=-1).numpy()
    if seat == 1:  # expected_returns takes the players by seat
        expected = env.expected_returns(tables[1], tables[0], 0.9)[::-1]
    else:
        expected = env.expected_returns(tables[0], tables[1], 0.9)
    np.testing.assert_allclose(values.numpy(), expected)


@pytest.mark.parametrize(
    "build",
    [
        lambda env: tabular_networks(env, init_std=1.0),
        lambda env: gru_networks(env, hidden_size=4),
    ],
    ids=["tabular", "gru"],
)
def test_every_history_has_the_right_values(build):
    """Against AdAlign's ``exact_values``, for policies that use the whole history."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    batch = every_episode(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        players = [build(env) for _ in range(2)]
    rewards = torch.as_tensor(batch.rewards)
    with torch.no_grad():
        log_probs = episode_log_probs(players, batch).double()
        expected_v, expected_q = exact_values(log_probs, rewards, 0.9, n_joint=4)
        policies = []
        for seat, player in enumerate(players):
            inputs = torch.as_tensor(player.encode(batch.obs[..., seat]))
            table = player.policy(inputs)[0].log_softmax(dim=-1).double()
            # Episodes that share their first t rounds are 4^(3 - t) neighbours.
            policies.append([table[:: 4 ** (3 - t), t] for t in range(3)])
    game = LearningGame(env, 0, gamma=0.9, alpha=0.0, nodes="histories")
    values = game.values(*policies)
    for t in range(3):
        node = torch.arange(len(batch.actions)) // 4 ** (3 - t)
        a, b = torch.as_tensor(batch.actions[:, t]).unbind(dim=-1)
        torch.testing.assert_close(
            values.v[t][node], expected_v[:, t], atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            values.q[t][node, a, b], expected_q[:, t], atol=1e-6, rtol=0
        )


@BOTH_SEATS
def test_the_opponents_move_is_the_one_that_we_see(seat):
    """With 20% errors and one round, only our own move can still go wrong after (a, b).
    The opponent's errors are part of its policy."""
    env = IteratedMatrixGame(PD, n_rounds=1, noise=0.2)
    game = LearningGame(env, seat, gamma=0.9, alpha=0.0)
    logits = random_logits()
    ours, theirs = memory_one_pair(game, logits)
    own = torch.tensor(PD.payoffs[0])  # [own action, other's action], for either player
    r = torch.stack([own, own.T], dim=-1)  # [our action, the opponent's, player]
    q = game.values(ours, theirs).q[0][START]
    torch.testing.assert_close(q, 0.8 * r + 0.2 * r.flip(0))
    chosen = logits.softmax(dim=-1)[:, START]
    torch.testing.assert_close(ours[0][START].exp(), chosen[0])
    seen = 0.8 * chosen[1] + 0.2 * chosen[1].flip(0)
    torch.testing.assert_close(theirs[0][START].exp(), seen)


def test_our_entropy_is_in_our_value_but_not_in_our_action_values():
    env = IteratedMatrixGame(PD, n_rounds=2)
    logits = random_logits()
    plain, soft = (LearningGame(env, 0, 0.9, alpha) for alpha in (0.0, 0.7))
    policies = memory_one_pair(soft, logits)
    entropy = torch.distributions.Categorical(logits=logits[0]).entropy()
    without, with_bonus = plain.values(*policies), soft.values(*policies)
    # In the last round, only V1 has the bonus, and the opponent's values never do.
    torch.testing.assert_close(with_bonus.q[1], without.q[1])
    torch.testing.assert_close(
        with_bonus.v[1][:, 0], without.v[1][:, 0] + 0.7 * entropy
    )
    for t in range(2):
        torch.testing.assert_close(with_bonus.q[t][..., 1], without.q[t][..., 1])
        torch.testing.assert_close(with_bonus.v[t][:, 1], without.v[t][:, 1])
    # One round earlier, Q1 has the discounted entropy of the last round, after (a, b).
    bonus = (with_bonus.q[0] - without.q[0])[0, ..., 0]
    torch.testing.assert_close(bonus, 0.9 * 0.7 * entropy[1:].view(2, 2))


@BOTH_SEATS
def test_states_and_histories_agree_for_memory_one_policies(seat):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    results = []
    for nodes in ("states", "histories"):
        game = LearningGame(env, seat, gamma=0.9, alpha=0.3, nodes=nodes)
        ours, theirs = memory_one_pair(game, random_logits())
        results.append(
            [
                game.value(ours, theirs),
                game.alignment(ours, theirs),
                game.look_ahead(ours, theirs, eta=0.5),
                game.elbo(ours, theirs, eta=0.1, survival=0.6, n_episodes=5),
            ]
        )
    torch.testing.assert_close(*(torch.stack(result) for result in results))


@BOTH_NODES
def test_visits_give_the_performance_difference(nodes):
    """Eq. 38, with w' the visits under the new opponent and A1 under the old one:

    V1(theta, pi2') - V1(theta, pi2) = Σ_h w'(h) Σ_b pi2'(b | h) A1(h, b).
    """
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    game = LearningGame(env, 1, gamma=0.9, alpha=0.3, nodes=nodes)
    ours, theirs = memory_one_pair(game, random_logits())
    changed = game.memory_one(random_logits(seed=1)[1], 1)
    visits = game.visits(ours, changed)
    for t, weights in enumerate(visits):
        assert weights.sum().item() == pytest.approx(0.9**t)
    pieces = zip(visits, changed, game.move_advantages(ours, theirs), strict=True)
    difference = sum((w[:, None] * p.exp() * a[..., 0]).sum() for w, p, a in pieces)
    expected = game.value(ours, changed) - game.value(ours, theirs)
    torch.testing.assert_close(difference, expected)


# --- the opponent learns ----------------------------------------------------------------


@BOTH_NODES
def test_move_advantages_are_the_gradients_in_the_opponents_logits(nodes):
    """Eq. 17, for both players' values: dV^i / dlogit(h, b) = w(h) pi2(b | h) A^i(h, b).

    Divided by w pi2, the gradient of V2 is A2, so the update is a natural gradient step.
    """
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    game = LearningGame(env, 0, gamma=0.9, alpha=0.3, nodes=nodes)
    ours, theirs = memory_one_pair(game, random_logits())
    logits = [table.clone().requires_grad_() for table in theirs]
    advantages, visits = game.move_advantages(ours, theirs), game.visits(ours, theirs)
    for i in range(2):
        policy = [table.log_softmax(dim=-1) for table in logits]
        value = game.values(ours, policy).v[0][0, i]
        for t, grad in enumerate(torch.autograd.grad(value, logits)):
            expected = visits[t][:, None] * theirs[t].exp() * advantages[t][..., i]
            torch.testing.assert_close(grad, expected)


def test_the_opponent_maximises_its_value_minus_the_divergence():
    """Among random policies around it, the update has the best E[Q2] - KL / eta."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    game = LearningGame(env, 0, gamma=0.9, alpha=0.3)
    ours, theirs = memory_one_pair(game, random_logits())
    eta = 0.7
    updated = game.opponent_update(ours, theirs, eta)
    advantages = game.move_advantages(ours, theirs)

    def objective(policy, t):  # A2 and Q2 differ by a constant per node
        probs = policy.exp()
        gain = (probs * advantages[t][..., 1]).sum(dim=-1)
        return gain - (probs * (policy - theirs[t])).sum(dim=-1) / eta

    generator = torch.Generator().manual_seed(0)
    for t in range(3):
        best = objective(updated[t], t)
        for _ in range(20):
            noise = 0.3 * torch.randn(
                updated[t].shape, dtype=torch.float64, generator=generator
            )
            assert torch.all(objective((updated[t] + noise).log_softmax(-1), t) < best)


def test_impossible_moves_stay_impossible():
    """The opponent's prior is its current policy, so it never learns a move from 0."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    game = LearningGame(env, 0, gamma=0.9, alpha=0.3)
    ours = game.memory_one(random_logits()[0], 0)
    tit_for_tat = game.memory_one(cooperating(1.0, 1.0, 0.0, 1.0, 0.0), 1)
    updated = game.opponent_update(ours, tit_for_tat, eta=2.0)
    for before, after in zip(tit_for_tat, updated, strict=True):
        torch.testing.assert_close(after.exp(), before.exp())


@pytest.mark.parametrize(
    ("ours", "slopes"),
    [
        # Tit for tat with 10% slips: cooperating pays the opponent 1.16 more, because we
        # return it, except in the last round.
        ((0.9, 0.9, 0.1, 0.9, 0.1), [(2.28, 1.16)] * 5 + [(3, -1)]),
        # If our moves don't depend on its own, cooperating just costs it 1.
        ((0.9,) * 5, [(3, -1)] * 6),
        ((0.1,) * 5, [(3, -1)] * 6),
    ],
    ids=["tit-for-tat", "mostly-cooperate", "mostly-defect"],
)
def test_alignment_of_known_strategies(ours, slopes):
    """Six rounds of the donation game against a uniform opponent, gamma = 0.9.

    With two moves, Cov_h = p (1 - p) ΔQ1 ΔQ2, where Δ is C minus D.
    """
    game = LearningGame(IteratedMatrixGame(DONATION, n_rounds=6), 0, 0.9, alpha=0.0)
    policies = (
        game.memory_one(cooperating(*ours), 0),
        game.memory_one(torch.zeros(5, 2), 1),
    )
    for advantages, slope in zip(game.move_advantages(*policies), slopes, strict=True):
        difference = advantages[:, 0] - advantages[:, 1]
        expected = torch.tensor(slope, dtype=torch.float64).expand(5, 2)
        torch.testing.assert_close(difference, expected)
    expected = sum(0.9**t * 0.25 * q1 * q2 for t, (q1, q2) in enumerate(slopes))
    assert game.alignment(*policies).item() == pytest.approx(expected)


# --- our objectives ---------------------------------------------------------------------


@BOTH_SEATS
def test_first_order_is_right_to_first_order(seat):
    """Theorem 1: halving eta divides the error by four, for both exact objectives."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    game = LearningGame(env, seat, gamma=0.9, alpha=0.3)
    policies = memory_one_pair(game, random_logits())
    survival = 0.4

    def errors(eta):
        beta = eta * survival / (1 - survival)
        ahead = game.look_ahead(*policies, eta) - game.first_order(*policies, eta)
        elbo = game.elbo(*policies, eta, survival, n_episodes=40)
        return ahead.item(), (elbo - game.first_order(*policies, beta)).item()

    for large, small in zip(errors(2e-4), errors(1e-4), strict=True):
        assert large != 0
        assert large / small == pytest.approx(4, rel=0.02)


def test_two_rounds_by_hand():
    """The donation game with T = 2 and a uniform opponent (Eqs. 58 and 59).

    We defect in round 0, and in round 1 cooperate with probability Δ if it cooperated:

        V1 + eta Align = 3/2 + gamma (3 - Δ) / 2
                         + eta ((3 - gamma Δ)(3 gamma Δ - 1) - 3 gamma) / 4,
        J = (3 - gamma Δ) sigmoid(eta (3 gamma Δ - 1)) + 3 gamma sigmoid(-eta).
    """
    gamma = 0.9
    game = LearningGame(IteratedMatrixGame(DONATION, n_rounds=2), 0, gamma, alpha=0.0)
    uniform = game.memory_one(torch.zeros(5, 2), 1)
    reciprocity = np.linspace(0, 1, 201)
    best = {}
    for eta in (0.2, 0.25, 0.3, 0.5, 1.0):
        ours = [
            game.memory_one(cooperating(0, 0, 0, delta, 0), 0) for delta in reciprocity
        ]
        first = [game.first_order(policy, uniform, eta).item() for policy in ours]
        ahead = [game.look_ahead(policy, uniform, eta).item() for policy in ours]
        d = gamma * reciprocity
        quadratic = ((3 - d) * (3 * d - 1) - 3 * gamma) / 4
        by_hand = 1.5 + gamma * (3 - reciprocity) / 2 + eta * quadratic
        np.testing.assert_allclose(first, by_hand)
        sigmoid = 1 / (1 + np.exp(-eta * np.array([3 * d - 1, -np.ones_like(d)])))
        np.testing.assert_allclose(ahead, (3 - d) * sigmoid[0] + 3 * gamma * sigmoid[1])
        best[eta] = reciprocity[np.argmax(first)], reciprocity[np.argmax(ahead)]
    # Reciprocity pays from eta = 1/5 on. For fast learners, first order overdoes it.
    expected = {0.2: (0, 0), 0.25: (0.370, 0.370), 0.3: (0.617, 0.605)}
    expected |= {0.5: (1, 0.957), 1.0: (1, 0.990)}
    for eta, maximisers in expected.items():
        assert best[eta] == pytest.approx(maximisers, abs=0.005)


def test_elbo_weighs_the_episodes_by_their_survival():
    env = IteratedMatrixGame(PD, n_rounds=3)
    game = LearningGame(env, 0, gamma=0.9, alpha=0.3)
    ours, theirs = memory_one_pair(game, random_logits())
    by_episode, opponent = [], theirs
    for _ in range(3):
        by_episode.append(game.value(ours, opponent).item())
        opponent = game.opponent_update(ours, opponent, eta=0.5)
    # (1 - 0.6) (V_0 + 0.6 V_1) + 0.6^2 V_2, where the opponent stops learning.
    expected = np.dot([0.4, 0.24, 0.36], by_episode)
    elbo = game.elbo(ours, theirs, eta=0.5, survival=0.6, n_episodes=2)
    assert elbo.item() == pytest.approx(expected)
    # Without survival, only the first episode counts.
    alone = game.elbo(ours, theirs, eta=0.5, survival=0.0, n_episodes=2)
    assert alone.item() == pytest.approx(by_episode[0])


def test_models_that_make_no_sense_are_rejected():
    env = IteratedMatrixGame(PD, n_rounds=2)
    with pytest.raises(ValueError, match="alpha"):
        LearningGame(env, 0, gamma=0.9, alpha=-0.1)
    with pytest.raises(ValueError, match="nodes"):
        LearningGame(env, 0, gamma=0.9, alpha=0.1, nodes="rounds")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="player"):
        LearningGame(env, 2, gamma=0.9, alpha=0.1)
