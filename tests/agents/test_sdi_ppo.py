"""The many-player update against exact gradients.

The games are random and small enough to list every episode. So the estimator's mean is
computed exactly, with no sampling noise, and has to equal the gradient of the exact
objective to rounding error.
"""

import pytest
import torch
import torch.nn.functional as F

from sdi.agents.sdi_ppo import (
    Effects,
    LeastSquares,
    PlayerCritic,
    diagnostics,
    gae,
    played,
    player_loss,
    shaping,
)

GAMMA, N_ROUNDS, N_ACTIONS = 0.9, 3, 2
F64 = torch.float64


class RandomGame:
    """N players, random payoffs and random policies that see the whole history.

    A history of round t is a number below J^t, where J = A^N is the number of joint
    actions, and histories h and joint actions e give ``h * J + e`` in the next round.

    With ``turns``, only player t % N's move counts in round t: the payoffs depend only on
    that move, and the policies only on those moves of the history.
    """

    def __init__(self, n_players: int, seed: int, turns: bool = False) -> None:
        rng = torch.Generator().manual_seed(seed)
        self.n = n_players
        self.joint = N_ACTIONS**n_players
        size = N_ROUNDS, self.joint, n_players
        self.payoffs = torch.randn(size, dtype=F64, generator=rng)
        # moves[e, i]: what player i does in joint action e.
        grid = torch.cartesian_prod(*[torch.arange(N_ACTIONS)] * n_players)
        self.moves = grid.reshape(self.joint, n_players)
        self.logits = [
            torch.randn(
                self.joint**t, n_players, N_ACTIONS, dtype=F64, generator=rng
            ).requires_grad_()
            for t in range(N_ROUNDS)
        ]
        # same[t][h]: a history that the players can't tell from h.
        self.same = [torch.arange(self.joint**t) for t in range(N_ROUNDS)]
        if turns:
            same = torch.zeros(1, dtype=torch.long)
            for t in range(N_ROUNDS):
                self.same[t] = same
                # The joint action where the others play 0 stands for all with this move.
                weight = N_ACTIONS ** (n_players - 1 - t % n_players)
                counts = self.moves[:, t % n_players] * weight
                self.payoffs[t] = self.payoffs[t][counts]
                same = (same[:, None] * self.joint + counts).flatten()

    def policies(self) -> list[torch.Tensor]:
        """Log-probabilities ``[t][h, i, a]``."""
        return [
            logits[same].log_softmax(dim=-1)
            for logits, same in zip(self.logits, self.same, strict=True)
        ]

    def joint_log_probs(self, policy: torch.Tensor) -> torch.Tensor:
        """log P(e | h), shape ``(H, J)``."""
        players = torch.arange(self.n)
        return policy[:, players, self.moves].sum(dim=-1)

    def values(self, policies):
        """``q[t][h, e, i]`` and ``v[t][h, i]``, backwards from 0."""
        q, v = [], []
        after = torch.zeros(self.joint**N_ROUNDS, self.n, dtype=F64)
        for t in reversed(range(N_ROUNDS)):
            q.append(self.payoffs[t] + GAMMA * after.view(-1, self.joint, self.n))
            probs = self.joint_log_probs(policies[t]).exp()
            after = torch.einsum("he,hei->hi", probs, q[-1])
            v.append(after)
        return q[::-1], v[::-1]

    def by_move(self, policies, j: int):
        """A^i_j(h, b) for every player i: ``[t][h, b, i]``."""
        q, v = self.values(policies)
        advantages = []
        for t in range(N_ROUNDS):
            probs = self.joint_log_probs(policies[t]).exp()
            does = torch.nn.functional.one_hot(self.moves[:, j], N_ACTIONS).to(F64)
            given = torch.einsum("he,eb,hei->hbi", probs, does, q[t])
            given = given / policies[t][:, j].exp()[..., None]
            advantages.append(given - v[t][:, None])
        return advantages

    def alignment(self, policies, i: int, j: int) -> torch.Tensor:
        """Align_ij = Σ_h w(h) Σ_b pi_j(b | h) A^i_j(h, b) A^j_j(h, b)."""
        total = torch.zeros((), dtype=F64)
        visits = torch.ones(1, dtype=F64)
        for t, a in enumerate(self.by_move(policies, j)):
            each = (policies[t][:, j].exp() * a[..., i] * a[..., j]).sum(dim=-1)
            total = total + (visits * each).sum()
            probs = self.joint_log_probs(policies[t]).exp()
            visits = (GAMMA * visits[:, None] * probs).flatten()
        return total

    def episodes(self, policies):
        """Every episode: its probability, histories ``(E, T)`` and moves ``(E, N, T)``."""
        final = torch.arange(self.joint**N_ROUNDS)
        histories = torch.stack(
            [final // self.joint ** (N_ROUNDS - t) for t in range(N_ROUNDS)], dim=1
        )
        joints = torch.stack(
            [
                final // self.joint ** (N_ROUNDS - 1 - t) % self.joint
                for t in range(N_ROUNDS)
            ],
            dim=1,
        )
        log_prob = sum(
            self.joint_log_probs(policies[t])[histories[:, t], joints[:, t]]
            for t in range(N_ROUNDS)
        )
        return log_prob.exp(), histories, joints, self.moves[joints].transpose(1, 2)


def conditional_mean(x, key, prob):
    """The mean of x (E, ...) over the episodes with the same key (E,)."""
    size, shape = int(key.max()) + 1, [-1] + [1] * (x.dim() - 1)
    mass = torch.zeros(size, dtype=F64).index_add(0, key, prob).view(shape)
    total = torch.zeros(size, *x.shape[1:], dtype=F64)
    return (total.index_add(0, key, prob.view(shape) * x) / mass)[key]


def estimates(game: RandomGame, lam: float):
    """What the learner would have on every episode, if its critics have converged.

    Their least-squares solutions are conditional means, so we compute those. Returns every
    player's advantages, the moves and the ``Effects``, with one row per episode.
    """
    policies = [p.detach() for p in game.policies()]
    prob, histories, joints, actions = game.episodes(policies)
    _, v = game.values(policies)
    on_path = torch.stack([v[t][histories[:, t]] for t in range(N_ROUNDS)], dim=-1)
    on_path = torch.cat([on_path, torch.zeros_like(on_path[..., :1])], dim=-1)
    rewards = game.payoffs[torch.arange(N_ROUNDS), joints].transpose(1, 2)
    advantages = gae(rewards, on_path, GAMMA, lam)

    n = game.n
    on_us = torch.zeros(len(prob), n, n, N_ROUNDS, dtype=F64)
    for t in range(N_ROUNDS):
        h, now = histories[:, t], advantages[:, :, t]
        for j in range(n):
            given_move = conditional_mean(now, h * N_ACTIONS + actions[:, j, t], prob)
            on_us[:, :, j, t] = given_move - conditional_mean(now, h, prob)
    own = torch.diagonal(on_us, dim1=1, dim2=2).transpose(1, 2)
    on_them = own[:, None].expand_as(on_us)
    # W_ij(h) is the mean discounted sum of the products from h on.
    nothing = torch.zeros(len(prob), n, n, N_ROUNDS + 1, dtype=F64)
    to_go = gae(on_us * on_them, nothing, GAMMA, 1.0)
    alignment = torch.stack(
        [conditional_mean(to_go[..., t], histories[:, t], prob) for t in range(3)], -1
    )
    return advantages, actions, Effects(on_us, on_them, alignment)


def surrogate(game: RandomGame, weights: torch.Tensor, i: int) -> torch.Tensor:
    """Σ_episodes P Σ_t gamma^t weights_t log pi_i(a_t | h_t), for its gradient."""
    policies = game.policies()
    prob, histories, _, actions = game.episodes(policies)
    log_probs = torch.stack(
        [policies[t][histories[:, t], i, actions[:, i, t]] for t in range(N_ROUNDS)],
        dim=-1,
    )
    discounts = GAMMA ** torch.arange(N_ROUNDS, dtype=F64)
    return (prob.detach()[:, None] * discounts * weights[:, i] * log_probs).sum()


def gradient(game: RandomGame, objective: torch.Tensor, i: int) -> torch.Tensor:
    """The gradient for player i's logits only."""
    grads = torch.autograd.grad(objective, game.logits)
    return torch.cat([g[:, i].flatten() for g in grads])


def check_gradient(game: RandomGame, weights: torch.Tensor) -> None:
    """Every player's estimated gradient against that of Σ_j Align_ij."""
    for i in range(game.n):
        policies = game.policies()
        exact = sum(game.alignment(policies, i, j) for j in range(game.n) if j != i)
        expected = gradient(game, exact, i)
        estimated = gradient(game, surrogate(game, weights, i), i)
        assert expected.norm() > 1e-3
        torch.testing.assert_close(estimated, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("n_players", [2, 3])
@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_shaping_gives_the_exact_gradient(n_players, lam, seed):
    game = RandomGame(n_players, seed)
    advantages, _, effects = estimates(game, lam)
    last = torch.zeros(len(advantages), n_players, n_players, dtype=F64)
    check_gradient(game, shaping(advantages, effects, last, GAMMA, lam))


@pytest.mark.parametrize("n_players", [2, 3])
def test_players_who_take_turns_need_no_samples(n_players):
    game = RandomGame(n_players, seed=0, turns=True)
    _, _, effects = estimates(game, lam=0.95)
    last = torch.zeros(len(effects.on_us), n_players, n_players, dtype=F64)
    nothing = torch.full((len(last), n_players, N_ROUNDS), torch.nan, dtype=F64)
    weights = shaping(nothing, effects, last, GAMMA, 0.95, same_round=False)
    check_gradient(game, weights)


def test_moves_of_the_same_round_need_the_samples():
    game = RandomGame(2, seed=0)
    advantages, _, effects = estimates(game, lam=0.95)
    last = torch.zeros(len(advantages), 2, 2, dtype=F64)
    weights = shaping(advantages, effects, last, GAMMA, 0.95, same_round=False)
    with pytest.raises(AssertionError):
        check_gradient(game, weights)


def test_what_the_critic_explains_can_be_subtracted():
    """It is there to reduce the noise, and the gradient stays the same."""
    game = RandomGame(3, seed=0)
    advantages, _, effects = estimates(game, lam=0.95)
    last = torch.zeros(len(advantages), 3, 3, dtype=F64)
    # Any function of the history.
    _, histories, _, _ = game.episodes([p.detach() for p in game.policies()])
    errors = torch.randn(N_ROUNDS, game.joint**N_ROUNDS, 3, dtype=F64)
    error = torch.stack([errors[t][histories[:, t]] for t in range(N_ROUNDS)], dim=-1)
    check_gradient(game, shaping(advantages - error, effects, last, GAMMA, 0.95))


@pytest.mark.parametrize("missing", ["q2", "q1", "w"])
def test_every_part_is_needed(missing):
    game = RandomGame(3, seed=0)
    advantages, _, effects = estimates(game, lam=0.95)
    last = torch.zeros(len(advantages), 3, 3, dtype=F64)
    parts = [part for part in ("q2", "q1", "w") if part != missing]
    weights = shaping(advantages, effects, last, GAMMA, 0.95, parts)
    with pytest.raises(AssertionError):
        check_gradient(game, weights)


def test_co_players_effects_add_up():
    """d/d eta of V^i after every co-player has learned is Σ_j Align_ij."""
    game = RandomGame(3, seed=2)
    policies = [p.detach() for p in game.policies()]
    advantages = {j: game.by_move(policies, j) for j in (1, 2)}
    eta = torch.zeros((), dtype=F64, requires_grad=True)
    learned = []
    for t, policy in enumerate(policies):
        players = [policy[:, 0]]
        for j in (1, 2):
            step = policy[:, j] + eta * advantages[j][t][..., j]
            players.append(step.log_softmax(dim=-1))
        learned.append(torch.stack(players, dim=1))
    value = game.values(learned)[1][0][0, 0]
    (slope,) = torch.autograd.grad(value, eta)
    expected = game.alignment(policies, 0, 1) + game.alignment(policies, 0, 2)
    torch.testing.assert_close(slope, expected)


def test_least_squares_finds_what_co_players_do_to_us():
    """With one feature for every history and move, it ends at what the exact test assumes."""
    game = RandomGame(3, seed=0)
    advantages, actions, effects = estimates(game, lam=0.95)
    policies = [p.detach() for p in game.policies()]
    prob, histories, _, _ = game.episodes(policies)
    for t in range(N_ROUNDS):
        h, b = histories[:, t], actions[:, 1, t]  # player 1's moves, seen by player 0
        move = F.one_hot(b, N_ACTIONS) - policies[t][h, 1].exp()
        x = (F.one_hot(h)[..., None] * move[:, None]).flatten(1)
        regression = LeastSquares(x.shape[1], ridge=1e-12, half_life=1).double()
        # Its data count equally, so weight each episode by its probability.
        weight = prob.sqrt()
        regression.learn(weight[:, None] * x, weight * advantages[:, 0, t])
        torch.testing.assert_close(regression(x), effects.on_us[:, 0, 1, t])


def test_least_squares_forgets():
    torch.manual_seed(0)
    regression = LeastSquares(2, ridge=1.0, half_life=1)
    x = torch.randn(5, 100, 2)
    assert not regression(x).any()
    for c in ([3.0, -1.0], [0.0, 2.0]):
        for _ in range(30):
            regression.learn(x, x @ torch.tensor(c))
    torch.testing.assert_close(
        regression(x), x @ torch.tensor([0.0, 2.0]), atol=2e-2, rtol=0
    )


def test_the_player_critic_learns_the_conditional_means():
    """Gradient descent on ``player_loss`` finds a player's own effects and its policy."""
    torch.manual_seed(0)
    game = RandomGame(2, seed=0)
    advantages, actions, effects = estimates(game, lam=0.95)
    policies = [p.detach() for p in game.policies()]
    prob, histories, _, _ = game.episodes(policies)
    # One-hot features for every round, history and player.
    sizes = [game.joint**t for t in range(N_ROUNDS)]
    offsets = torch.tensor([0, *sizes]).cumsum(0)[:-1]
    keys = (histories + offsets)[:, None] + sum(sizes) * torch.arange(2)[:, None]
    features = F.one_hot(keys, 2 * sum(sizes)).to(F64)
    critic = PlayerCritic(2 * sum(sizes), N_ACTIONS, hidden_size=64).double()
    optimizer = torch.optim.Adam(critic.parameters(), 3e-3)
    # player_loss weights episodes equally, so repeat each by its probability.
    batch = torch.arange(len(prob)).repeat_interleave((prob * 4000).round().long())
    error = torch.randn(N_ROUNDS, game.joint**N_ROUNDS, 2, dtype=F64)
    error = torch.stack([error[t][histories[:, t]] for t in range(N_ROUNDS)], dim=-1)
    for _ in range(1500):
        values = critic(features)
        values = type(values)(*(x[batch] for x in values))
        loss = player_loss((advantages + error)[batch], actions[batch], values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        values = critic(features)
    weight = prob[:, None, None]
    truth = effects.on_them[:, 0]
    wrong = weight * (played(values.moves, actions) - truth).square()
    assert wrong.sum().sqrt() < 0.05 * (weight * truth.square()).sum().sqrt()
    wrong = weight * (values.means - error).square()
    assert wrong.sum().sqrt() < 0.05 * (weight * error.square()).sum().sqrt()
    policy = torch.stack([policies[t][histories[:, t]] for t in range(N_ROUNDS)], dim=2)
    wrong = weight[..., None] * (values.log_probs.exp() - policy.exp()).square()
    assert wrong.sum(dim=(0, 1, 3)).sqrt().max() < 0.05


def test_the_agent_starts_as_ppo():
    critic = PlayerCritic(n_features=4, n_actions=8, hidden_size=16, picture=(16, 24))
    pictures = torch.randint(0, 256, (5, 7, 6, 16, 24, 3), dtype=torch.uint8)
    values = critic(torch.randn(5, 7, 6, 4), pictures)
    assert not values.means.any()
    assert not values.moves.any()


def test_a_player_owes_itself_nothing():
    """What a player does to itself is in its own advantages, and not in its ledgers."""
    torch.manual_seed(0)
    effects = Effects(*torch.randn(3, 5, 3, 3, 6))
    last = torch.randn(5, 3, 3)
    same = torch.eye(3, dtype=torch.bool)
    other, other_last = Effects(*(x.clone() for x in effects)), last.clone()
    for x in (other.on_us, other.alignment, other_last):
        x[:, same] += 1.0
    advantages = torch.randn(5, 3, 6)
    one = shaping(advantages, effects, last, 0.99, 0.95)
    two = shaping(advantages, other, other_last, 0.99, 0.95)
    torch.testing.assert_close(one, two)


def test_a_players_effects_average_to_zero():
    """Over its policy as the critic knows it, whatever else the critic believes."""
    torch.manual_seed(0)
    critic = PlayerCritic(n_features=4, n_actions=8, hidden_size=16).double()
    torch.nn.init.normal_(critic.last.weight)
    values = critic(torch.randn(2, 5, 6, 4, dtype=F64))
    average = (values.log_probs.exp() * values.moves).sum(dim=-1)
    assert values.moves.abs().mean() > 0.1
    torch.testing.assert_close(average, torch.zeros_like(average))


def test_diagnostics_on_effects_that_we_know():
    """j's move 1 always costs us 0.5 and gives j 2, and all other advantages are 0."""
    torch.manual_seed(0)
    n, n_rounds = 3, 400
    sign = 2.0 * torch.randint(0, 2, (64, n, n_rounds)) - 1
    from_others = -0.25 * (sign.sum(dim=1, keepdim=True) - sign)
    on_us = -0.25 * sign[:, None].expand(-1, n, -1, -1)
    on_them = sign[:, None].expand(-1, n, -1, -1)
    effects = Effects(on_us, on_them, torch.zeros_like(on_us))
    last = torch.zeros(64, n, n)
    data = sign + from_others, effects, last, 0.99, 0.95
    numbers = diagnostics(*data, beta=0.1)
    # One co-player's move explains 0.25^2 of A^i, and our own explains 1.
    for name, value, error in (("us", 0.0625, 5e-3), ("own", 1.0, 2e-2)):
        found = numbers[f"sdi/explained_{name}"]
        torch.testing.assert_close(found, torch.tensor(value), atol=error, rtol=0)
    # Σ over the 2 co-players of A^i_j A^j_j.
    torch.testing.assert_close(numbers["sdi/alignment"], torch.tensor(-0.5))
    assert 0 < numbers["sdi/negative_share"] < 1
    for part in ("q2", "q1", "w"):
        assert numbers[f"sdi/size_{part}"] > 0
