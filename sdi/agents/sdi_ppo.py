"""The sdi-agent's update for many players and large observations, as a PPO advantage.

``sdi_agent.py`` has the two-player agent for small games, whose critic lists every pair
of actions. Here the same gradient is written with advantages, so that it fits in PPO, as
AdAlign's does in its Commons Harvest code.

**Many players.** We are player i, and every co-player j learns as in ``docs/sdi_agent.md``.
Each one's update is small and changes only its own policy, so to first order their effects
on us add up:

    L_i(theta) = V^i + beta Σ_{j != i} Align_ij + O(eta^2),
    Align_ij = Σ_h w(h) Σ_b pi_j(b | h) A^i_j(h, b) A^j_j(h, b).

A^i_j(h, b) is what move b of player j is worth to player i, averaged over what everybody
else does, us included (Eq. 5, with the other co-players as part of the game).

**The gradient.** Let A^i_t be player i's usual advantage estimate, such as GAE. Given the
history, our action and j's, its mean is Q^i - V^i. So for every pair, Theorem 3 gives the
policy gradient E[Σ_t gamma^t F_t ∇log pi(a_t | h_t)] with

    F_t = A^i_t + beta Σ_{j != i} ( [Σ_{k <= t} A^i_j(h_k, b_k)] A^j_t           "q2"
                                  + [Σ_{k <= t} A^j_j(h_k, b_k)] A^i_t           "q1"
                                  + the advantage of W_ij ),                     "w"

where W_ij(h) is the value of the stream of rewards A^i_j(h_t, b_t) A^j_j(h_t, b_t).

The "q2" sum is a ledger for each co-player: how much *its* moves have helped us so far. If
they helped, we choose what is good for that player. AdAlign's term has one sum for all
co-players, of our own advantages A^i_k. Those also contain the effects of our own moves and
of everybody else's, so it repays a player for what others did.

**Less noise.** Given the history, our move a_t is worth A^j_i(h_t, a_t) to player j on
average, and A^i_i(h_t, a_t) to us. So for all earlier rounds k < t we can use these two
instead of the samples A^j_t and A^i_t, and the gradient stays the same:

    [Σ_{k < t} A^i_j(h_k, b_k)] A^j_i(h_t, a_t)       what j did to us, times what we do to j
    [Σ_{k < t} A^j_j(h_k, b_k)] A^i_i(h_t, a_t)

This matters a lot in a large game, where one move explains only a tiny part of A^j_t: all the
rest of it is noise to us. Only the round k = t itself needs the samples, because they show
how two moves of the same round work together. ``same_round`` turns that part off.

**What has to be learned**, from what AdAlign's update uses too: every player's
observations, moves and payoffs, and never anyone's probabilities.

- A^j_j(h, b), what a player's move does for itself. ``PlayerCritic`` is one network for all
  players. It learns the mean of A^j_t given what j saw and did.
- A^i_j(h, b), what it does to us, and with i and j swapped, what we do to j. In a large
  game this is tiny: in Commons Harvest, one
  co-player's move explains about 0.0002 of the variance of A^i_t. Networks that got both
  players' observations learned only noise, and the ledgers add that noise up. So
  ``LeastSquares`` fits only a few numbers c_k:

      A^i_j(h, b) ≈ Σ_k c_k x_k(h, b),   with Σ_b pi_j(b | h) x_k(h, b) = 0.

  The features x_k say what in this game may matter, such as how far away j is. Because they
  average to 0 over j's moves, nothing that only depends on the state can leak into the
  ledgers, where it would add up.

``tests/agents/test_sdi_ppo.py`` checks all this against exact gradients.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from sdi.agents.sdi_agent import PARTS


class PlayerValues(NamedTuple):
    """What ``PlayerCritic`` says about every player and round, ``(B, N, T, ...)``.

    Attributes:
        means: the mean of A^i_t given what the player saw. It would be 0 if the advantages
            came from a perfect critic.
        moves: A^i_i(h, a), what each of its moves adds to that, ``(B, N, T, A)``. It is 0 on
            average over the player's policy.
        log_probs: our guess of that policy, ``(B, N, T, A)``.
    """

    means: Tensor
    moves: Tensor
    log_probs: Tensor


class Effects(NamedTuple):
    """What the move of every co-player j did to every player i, ``(B, N, N, T)``.

    Attributes:
        on_us: A^i_j(h_t, b_t).
        on_them: A^j_j(h_t, b_t).
        alignment: W_ij(h_t).
    """

    on_us: Tensor
    on_them: Tensor
    alignment: Tensor


class Picture(nn.Module):
    """A small network for Melting Pot's pictures, which draw each cell in 8 x 8 pixels."""

    def __init__(self, height: int, width: int, size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=8),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * (height // 8) * (width // 8), 256),
            nn.ReLU(),
            nn.Linear(256, size),
        )

    def forward(self, pictures: Tensor) -> Tensor:
        """``(..., size)`` from ``(..., H, W, 3)``, with values from 0 to 255."""
        images = pictures.flatten(0, -4).permute(0, 3, 1, 2).float() / 255
        return self.network(images).view(*pictures.shape[:-3], -1)


class PlayerCritic(nn.Module):
    """Predicts ``PlayerValues`` from what the player itself saw.

    Args:
        n_features: the length of the vector that describes what the player knows.
        picture: height and width of its picture, if it also gets that.
    """

    def __init__(
        self,
        n_features: int,
        n_actions: int,
        hidden_size: int,
        picture: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.picture = Picture(*picture, size=64) if picture else None
        # Start at 0, so that the agent starts as plain PPO instead of with a random ledger.
        self.last = nn.Linear(hidden_size, 1 + 2 * n_actions)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        self.network = nn.Sequential(
            nn.Linear(n_features + (64 if picture else 0), hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            self.last,
        )

    def forward(self, features: Tensor, pictures: Tensor | None = None) -> PlayerValues:
        """``features``: ``(B, N, T, D)``. ``pictures``: ``(B, N, T, H, W, 3)``."""
        if self.picture is not None:
            features = torch.cat([features, self.picture(pictures)], dim=-1)
        means, moves, logits = self.network(features).split(
            [1, self.n_actions, self.n_actions], dim=-1
        )
        log_probs = logits.log_softmax(dim=-1)
        # Only the moves that are played teach this policy, see ``player_loss``.
        average = (log_probs.detach().exp() * moves).sum(dim=-1, keepdim=True)
        return PlayerValues(means[..., 0], moves - average, log_probs)


def played(values: Tensor, actions: Tensor) -> Tensor:
    """The entry of the move that was played, ``(...)`` from ``(..., A)``."""
    return values.gather(-1, actions[..., None])[..., 0]


def player_loss(advantages: Tensor, actions: Tensor, values: PlayerValues) -> Tensor:
    """Least squares for ``means`` and ``moves``, maximum likelihood for ``log_probs``.

    ``advantages`` and ``actions`` have shape ``(B, N, T)``.
    """
    rest = advantages - values.means
    return (
        rest.square().mean()
        + (rest.detach() - played(values.moves, actions)).square().mean()
        - played(values.log_probs, actions).mean()
    )


class LeastSquares(nn.Module):
    """Linear regression y ≈ Σ_k c_k x_k on a stream of data, which forgets old data.

    It minimises Σ_n w_n (y_n - c·x_n)^2 + ridge |c|^2, so

        c = (Σ_n w_n x_n x_n^T + ridge I)^-1 Σ_n w_n x_n y_n,

    where w_n halves with every ``half_life`` calls of ``learn``. ``ridge`` keeps c at 0
    until there is data.
    """

    xx: Tensor
    xy: Tensor
    c: Tensor

    def __init__(self, n_features: int, ridge: float, half_life: float) -> None:
        super().__init__()
        self.ridge, self.keep = ridge, 0.5 ** (1 / half_life)
        size = n_features, n_features
        self.register_buffer("xx", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("xy", torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer("c", torch.zeros(n_features, dtype=torch.float64))

    def forward(self, x: Tensor) -> Tensor:
        """``(...)`` from ``(..., n_features)``."""
        return x @ self.c.to(x.dtype)

    @torch.no_grad()
    def learn(self, x: Tensor, y: Tensor) -> None:
        x, y = x.flatten(0, -2).double(), y.flatten().double()
        self.xx.mul_(self.keep).add_(x.T @ x)
        self.xy.mul_(self.keep).add_(x.T @ y)
        ridge = self.ridge * torch.eye(len(self.c), device=self.c.device)
        self.c.copy_(torch.linalg.solve(self.xx + ridge, self.xy))


def gae(rewards: Tensor, values: Tensor, gamma: float, lam: float) -> Tensor:
    """Generalised advantage estimates over the last axis.

    ``values`` has one more entry than ``rewards``: the value after the last round.
    """
    deltas = rewards + gamma * values[..., 1:] - values[..., :-1]
    advantages = torch.empty_like(deltas)
    future = torch.zeros_like(deltas[..., 0])
    for t in reversed(range(deltas.shape[-1])):
        advantages[..., t] = future = deltas[..., t] + gamma * lam * future
    return advantages


def alignment_advantages(
    effects: Effects, last: Tensor, gamma: float, lam: float
) -> Tensor:
    """The advantages of W_ij, ``(B, N, N, T)``, where ``last`` is W_ij after the last round."""
    values = torch.cat([effects.alignment, last[..., None]], dim=-1)
    return gae(effects.on_us * effects.on_them, values, gamma, lam)


def own_effects(effects: Effects) -> Tensor:
    """What every player's move did for itself, A^i_i(h_t, a_t), ``(B, N, T)``."""
    return torch.diagonal(effects.on_them, dim1=1, dim2=2).transpose(1, 2)


def others(x: Tensor) -> Tensor:
    """``x``, shape ``(B, N, N, ...)``, with 0 for i = j: a player owes itself nothing."""
    different = 1 - torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    return x * different.view(*different.shape, *[1] * (x.dim() - 3))


@torch.no_grad()
def shaping(
    centred: Tensor,
    effects: Effects,
    last: Tensor,
    gamma: float,
    lam: float,
    parts: Sequence[str] = PARTS,
    same_round: bool = True,
) -> Tensor:
    """What PPO's advantages need added, times beta: F_t = A^i_t + beta * shaping.

    Args:
        centred: every player's A^i_t, ``(B, N, T)``. We may subtract any function of what
            the player saw, such as their mean: ∇log pi(a_t | h_t) is 0 on average, so the
            gradient stays the same, with less noise.
        effects: of every co-player's moves.
        last: W_ij after the last round, ``(B, N, N)``. 0 if the episode is over.
        gamma, lam: for the advantages of W.
        parts: which of ``PARTS`` to use. All three give the gradient of Σ_j Align_ij.
        same_round: whether "q2" and "q1" count how two moves of the same round work
            together. Without it they are exact only if players take turns, but have no
            noise from the samples.

    Returns:
        Shape ``(B, N, T)``.
    """
    own = own_effects(effects)
    on_us, on_them, alignment = map(others, effects)
    total = torch.zeros_like(centred)
    if "q2" in parts:
        past = on_us.cumsum(dim=-1) - on_us
        total = total + (past * on_us.transpose(1, 2)).sum(dim=2)
        if same_round:
            # Without j's own effect, which has nothing to do with our move.
            total = total + torch.einsum("bijt,bjt->bit", on_us, centred - own)
    if "q1" in parts:
        now = on_them.sum(dim=2)
        total = total + (now.cumsum(dim=-1) - now) * own
        if same_round:
            total = total + now * centred
    if "w" in parts:
        stream = Effects(on_us, on_them, alignment)
        total = total + alignment_advantages(stream, others(last), gamma, lam).sum(2)
    return total


@torch.no_grad()
def diagnostics(
    centred: Tensor,
    effects: Effects,
    last: Tensor,
    gamma: float,
    lam: float,
    beta: float,
    parts: Sequence[str] = PARTS,
    same_round: bool = True,
) -> dict[str, Tensor]:
    """Whether our term is large enough to matter, and whether it means anything.

    Args: as for ``shaping``, in units of the advantages' spread, and ``centred`` without its
        mean given what the player saw. ``effects`` must come from before the critics learned
        from these rounds. Otherwise they may only repeat what they have seen.

    Returns:
        - ``size_q2``, ``size_q1``, ``size_w``: the spread of each part in use, times beta.
          The advantages have a spread of 1.
        - ``explained_us``: how much of the variance of A^i_t the moves of one co-player
          explain, beyond what we saw and did. At 0 or below, the ledgers are only noise.
        - ``explained_own``: the same for A^i_t and our own moves.
        - ``alignment``: Σ_j A^i_j A^j_j. Positive if the co-players' learning helps us.
        - ``negative_share``: how often 1 + beta Σ_{k < t} A^j_j(h_k, b_k) is negative. It
          stands for a ratio of probabilities, so a large share means that beta is too
          large for a first-order model.
    """
    n = centred.shape[1]
    pairs = n * (n - 1) * centred.shape[0] * centred.shape[2]
    own = own_effects(effects)
    us, them = others(effects.on_us), others(effects.on_them)
    past = them.cumsum(dim=-1) - them
    sizes = {
        f"sdi/size_{part}": beta
        * shaping(centred, effects, last, gamma, lam, [part], same_round).std()
        for part in parts
    }
    surprise = (centred - own)[:, :, None]
    return sizes | {
        "sdi/explained_us": (2 * us * surprise - us.square()).sum() / pairs,
        "sdi/explained_own": (2 * own * centred - own.square()).mean(),
        "sdi/alignment": (us * them).sum(dim=2).mean(),
        "sdi/negative_share": (1 + beta * past < 0).sum() / pairs,
    }
