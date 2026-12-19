"""The exact solver of the one model: keep a belief over opponents, plan against it.

The world is a ``RoundGame`` (``round_game.py``) and a set of ``Machines``
(``machines.py``): possible opponents k, each with a memory m of what was done to it. The
hidden state is s = (k, m). All we ever do is Bayes' rule on s and look-ahead.

**Belief.** After a round with seen acts (x0, x1),

    b'(s') ∝ (1 - h) sum_s b(s) P(x1 | s, x0) 1[s' = next(s, x0, x1)] + h f(s')

with f the prior over fresh opponents, f(k, start[k]) = prior[k]. The hazard h is the
chance per round that the opponent becomes someone new, with a clean memory. It is what
lets an old verdict be revised. ``P(x1 | s, x0)`` is the chance that it means each act
(``kind``) times the chance that the act comes out as x1.

**Objective.** Maximum entropy control with temperature alpha, in a game that goes on with
chance gamma each round. The payoff we count is

    u(s, x0, x1) = ours + care * regard(s) * theirs,

with ``care = 0`` the selfish agent. With ``care > 0`` the partner's payoff counts as much
as the partner, as we know it, values ours (Levine 1998): regard is inferred, not assumed.

**Plan.** With pi uniform as the prior over our two acts, for ``depth`` rounds ahead,

    Q(b, a)  = E[u + gamma V(b')]
    V(b)     = alpha log mean_a exp(Q(b, a) / alpha),       pi(a | b) ∝ exp(Q(b, a) / alpha)

where b' is the belief after the round, so the plan knows that it will learn. After
``depth`` rounds we use the value of knowing the opponent from then on,

    V(b) = sum_s b(s) V*(s),    V*(s) = the same recursion with s known, to convergence

(QMDP; Littman et al. 1995). It is an upper bound, and its weight gamma^depth shrinks: the
plan is exact as depth grows.

**Computation.** For a fixed string of seen acts the belief is linear before it is
normalized, so all that the tree needs are tables from s to each string, computed once:

    push(F)[s, x0, x1, rest] = P(x1 | s, x0) {(1 - h) F[next(s, x0, x1), rest]
                                              + h sum_s' f(s') F[s', rest]}

Pushing 1 gives the probability of each string, pushing V* the values at the leaves,
pushing the round's payoff the payoffs in between. One matrix product per game and the
tree is done, with nothing pruned or sampled.
"""

import numpy as np
import torch
from torch import Tensor

from sdi.inference.machines import Machines
from sdi.inference.round_game import RoundGame


def _reachable(
    start: np.ndarray, after_us: np.ndarray, after_them: np.ndarray
) -> np.ndarray:
    """Every memory that can occur from ``start``, before or after our act's half of a
    round, sorted."""
    found = np.zeros(len(after_us), dtype=bool)  # between rounds
    found[start] = True
    found[after_them[start, 0]] = True  # it acts first (Coin Game, when our coin is)
    while True:
        new = found.copy()
        for x0 in (0, 1):
            new[after_them[after_us[found, x0], x0]] = True
        if np.array_equal(new, found):
            break
        found = new
    halfway = found.copy()
    halfway[after_us[found]] = True
    return np.flatnonzero(halfway)


class MachinePlanner:
    """Belief and plan over ``machines`` in ``game`` (module docstring).

    Args:
        alpha: temperature, in payoff units.
        hazard: chance per round of a new opponent.
        depth: rounds of the tree, at least 1.
        care: weight on the partner's payoff, times its regard for ours. 0 is selfish.
        device, dtype: where and how precisely to compute.
    """

    def __init__(
        self,
        game: RoundGame,
        machines: Machines,
        *,
        alpha: float,
        hazard: float,
        depth: int,
        care: float = 0.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if alpha <= 0 or depth < 1 or not 0 <= hazard < 1:
            raise ValueError("need alpha > 0, depth >= 1 and a hazard in [0, 1)")
        self.game, self.machines = game, machines
        self.alpha, self.hazard, self.depth, self.care = alpha, hazard, depth, care
        self.device, self.dtype = torch.device(device), dtype

        # The states s: every (k, m) that some string of acts can reach.
        k, m = machines.kind.shape
        first = np.arange(k) * m
        after_us = (machines.after_us + first[:, None, None]).reshape(-1, 2)
        after_them = (machines.after_them + first[:, None, None, None]).reshape(
            -1, 2, 2
        )
        self.states = _reachable(first + machines.start, after_us, after_them)
        place = np.zeros(k * m, dtype=int)  # 0 for states that never hold any belief
        place[self.states] = np.arange(len(self.states))
        fresh = np.zeros(k * m)
        fresh[first + machines.start] = machines.prior
        self.fresh = self._tensor(fresh[self.states])
        self.kind = self._tensor(machines.kind.ravel()[self.states])
        self.after_us = self._index(place[after_us[self.states]])
        self.after_them = self._index(place[after_them[self.states]])
        # next_state[s, x0, x1]
        self.next_state = torch.stack(
            [self.after_them[self.after_us[:, x0], x0] for x0 in (0, 1)], dim=1
        )
        self.executed = self._tensor(game.executed)
        # reply[s, x0, x1] = P(x1 | s, x0)
        decides = (
            self.kind[self.after_us] if game.turns else self.kind[:, None].expand(-1, 2)
        )
        meant = torch.stack([decides, 1 - decides], dim=-1)
        self.reply = meant @ self.executed
        regard = self._tensor(machines.regard.ravel()[self.states])
        ours, theirs = self._tensor(game.ours), self._tensor(game.theirs)
        paid = ours + care * regard[:, None, None] * theirs
        self.known_value = self._solve_known(paid)
        self._strings, self._paid = [torch.ones_like(self.fresh)], []
        reward = self.reply * paid
        value = self.known_value
        for _ in range(depth):
            self._paid.append(reward.flatten(1))
            self._strings.append(self.push(self._strings[-1]))
            reward = self.push(reward)
            value = self.push(value)
        self._leaves = value.flatten(1)
        self._strings = [x.reshape(len(x), -1) for x in self._strings]

    def _tensor(self, x: np.ndarray) -> Tensor:
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def _index(self, x: np.ndarray) -> Tensor:
        return torch.as_tensor(x, device=self.device).long()

    def push(self, f: Tensor) -> Tensor:
        """``push(F)`` of the module docstring: one more round in front of ``f``."""
        stay = f[self.next_state]  # [s, x0, x1, rest]
        renewed = torch.tensordot(self.fresh, f, dims=1)
        reply = self.reply.reshape(*self.reply.shape, *[1] * (f.dim() - 1))
        return reply * ((1 - self.hazard) * stay + self.hazard * renewed)

    def soft(self, q: Tensor) -> Tensor:
        """``alpha log mean_a exp(q / alpha)`` over the last axis."""
        return self.alpha * (torch.logsumexp(q / self.alpha, -1) - np.log(q.shape[-1]))

    def _solve_known(self, paid: Tensor) -> Tensor:
        """V*(s): the soft Bellman backup with the opponent known, to convergence."""
        value = torch.zeros_like(self.fresh)
        now = (self.reply * paid).sum(-1)
        for _ in range(5000):
            ahead = now + self.game.gamma * self.push(value).sum(-1)  # [s, x0]
            new = self.soft(ahead @ self.executed.T)
            gap = (new - value).abs().max()
            value = new
            if gap < 1e-4 * self.alpha:
                break
        return value

    # Belief -------------------------------------------------------------------------

    def start(self, batch: int) -> Tensor:
        """The prior, one row per game."""
        return self.fresh.expand(batch, -1).clone()

    def _moved(self, belief: Tensor, to: Tensor) -> Tensor:
        return torch.zeros_like(belief).scatter_add_(1, to, belief)

    def after_our_act(self, belief: Tensor, x0: np.ndarray) -> Tensor:
        """The opponent's memory takes in our seen act ``x0[game]``."""
        x0 = torch.as_tensor(x0, device=self.device).long()
        return self._moved(belief, self.after_us[:, x0].T)

    def after_their_act(
        self, belief: Tensor, x0: np.ndarray, x1: np.ndarray, shown: Tensor
    ) -> Tensor:
        """Its memory takes in its own act ``x1[game]``, and the hazard mixes in someone
        new. ``shown`` is how likely each hidden state made what we saw."""
        x0, x1 = (torch.as_tensor(x, device=self.device).long() for x in (x0, x1))
        new = self._moved(belief * shown, self.after_them[:, x0, x1].T)
        new = new / new.sum(-1, keepdim=True)
        return (1 - self.hazard) * new + self.hazard * self.fresh

    def update(
        self,
        belief: Tensor,
        x0: np.ndarray,
        x1: np.ndarray,
        evidence: np.ndarray | None = None,
    ) -> Tensor:
        """The belief after a round with seen acts ``x0``, ``x1`` (one per game).

        Args:
            evidence: ``[game, act]``, how likely what we saw is if it meant that act.
                By default the chance that the act came out as ``x1``.
        """
        likely = (
            self.executed[:, torch.as_tensor(x1, device=self.device).long()].T
            if evidence is None
            else self._tensor(evidence)
        )
        if self.game.turns:
            belief = self.after_our_act(belief, x0)
        shown = likely[:, :1] * self.kind + likely[:, 1:] * (1 - self.kind)
        if not self.game.turns:
            belief = belief * shown
            belief, shown = self.after_our_act(belief, x0), torch.ones_like(self.fresh)
        return self.after_their_act(belief, x0, x1, shown)

    def predict(self, belief: Tensor) -> Tensor:
        """``P(its next seen act = x1 | our seen act x0)``, ``[game, x0, x1]``."""
        return torch.tensordot(belief, self.reply, dims=1)

    # Plan ---------------------------------------------------------------------------

    def action_values(self, belief: Tensor, executed: Tensor | None = None) -> Tensor:
        """``Q(b, a)``, ``[game, act]``. ``executed`` ([game, act, x0]) replaces the
        chance of our act coming out, in this round only."""
        games = len(belief)
        value = belief @ self._leaves  # every value here is times its string's chance
        q = value
        for j in reversed(range(self.depth)):
            ahead = belief @ self._paid[j] + self.game.gamma * value
            by_act = ahead.reshape(games, -1, 2, 2).sum(-1)  # [game, string, x0]
            chance = (belief @ self._strings[j]).clamp_min(1e-30)
            if j == 0 and executed is not None:
                q = torch.einsum("gax,gsx->gsa", executed, by_act)
            else:
                q = by_act @ self.executed.T
            q = q / chance[..., None]
            value = chance * self.soft(q)
        return q[:, 0]

    def policy(self, belief: Tensor, executed: Tensor | None = None) -> np.ndarray:
        """``pi(a | b)``, ``[game, act]``."""
        q = self.action_values(belief, executed)
        return (q / self.alpha).softmax(-1).cpu().numpy().astype(float)


def seen_from_outside(
    planner: MachinePlanner,
    rng: np.random.Generator,
    *,
    games: int = 150,
    rounds: int = 50,
) -> np.ndarray:
    """Which machines we look like: how likely each is, ``(K,)``, to someone who watches
    us play and starts from the same prior.

    We are not a machine of the family. But others may be like us, and to a partner we are
    what our play looks like. So the prior of an agent that expects people like itself
    puts some of its mass here. We play ``games`` games against machines of the prior and
    as many against ourselves; the watcher uses Bayes' rule over each whole game (hazard
    0), and its final beliefs are averaged.
    """
    game, machines = planner.game, planner.machines
    k_of = torch.as_tensor(planner.states // machines.kind.shape[1])
    watcher = MachinePlanner(
        game, machines, alpha=planner.alpha, hazard=0.0, depth=1, dtype=torch.float64
    )

    def seen(meant: np.ndarray) -> np.ndarray:
        """Acts as they come out, from the chance that each was meant to be kind."""
        unkind = (rng.random(games) >= meant).astype(int)
        return (rng.random(games) < game.executed[unkind, 1]).astype(int)

    total = np.zeros(len(machines))
    for mirror in (False, True):
        ours, theirs = planner.start(games), planner.start(games)
        view = watcher.start(games)
        k = rng.choice(len(machines), size=games, p=machines.prior)
        m = machines.start[k]
        x1 = np.zeros(games, dtype=int)  # with turns: the other's act before ours
        for _ in range(rounds):
            x0 = seen(planner.policy(ours)[:, 0])
            if game.turns:  # we answer its last act
                view = watcher.update(view, x1, x0)
            heard = machines.after_us[k, m, x0]
            if mirror:
                if game.turns:
                    theirs = planner.update(theirs, x1, x0)
                meant = planner.policy(theirs)[:, 0]
            else:
                meant = machines.kind[k, heard if game.turns else m]
            x1 = seen(meant)
            m = machines.after_them[k, heard, x0, x1]
            ours = planner.update(ours, x0, x1)
            if not game.turns:
                view = watcher.update(view, x1, x0)
                if mirror:
                    theirs = planner.update(theirs, x1, x0)
        belief = view.mean(0).cpu()
        total += np.bincount(k_of, belief, minlength=len(machines))
    return total / total.sum()
