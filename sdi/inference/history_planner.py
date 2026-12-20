"""Plan against a belief over opponent types, exactly, on the tree of histories.

The forward and the backward pass together. Forward: from the first round, follow every
possible pair of executed moves, and at each history h keep the belief b_h(k) over the
types and the memory m_h^k of each type (``opponent_types.py``):

    p(x1 | h, k) = types[k].predict(m_h^k, s_h)
    b_{h x}(k)  ∝ b_h(k) p(x1 | h, k)

Backward: a soft Bellman backup over those histories (Levine 2018, arXiv:1805.00909, the
variational version, which takes the plain expectation over what we do not control),

    Q(h, a) = sum_{x0, x1} K(x0 | a) sum_k b_h(k) p(x1 | h, k) [r_k(x0, x1) + V(h x)]
    V(h)    = alpha log sum_a (1 / A) exp(Q(h, a) / alpha),      V = 0 after the end
    pi(a | h) ∝ exp(Q(h, a) / alpha)

with K the action error. The planner therefore knows that its moves change both what it
will believe and what the opponent will think of it.

The goal is in the reward. With (u0, u1) the two payoffs of the round,

    r_k(x0, x1) = u0(x0, x1) + care[k] u1(x0, x1).

``care = 0`` is the selfish goal. ``care[k] = 1`` for the reciprocator type alone is the
reciprocator's own goal (Kleiman-Weiner et al. 2025, Eq. 2): value the partner's payoff
as far as it is believed to be a reciprocator. The weight is tied to what the partner is,
not to the belief, so the planner gains nothing from fooling itself. In the donation
game, planning one round ahead with that goal is the reciprocator (the tests check it).

That goal has a hole. A reciprocator that does not trust us defects exactly like AllD, so
if both are possible the planner keeps giving to AllD, for the sake of a friend it may
be. With ``if_returned`` the partner's payoff counts only in the rounds it cooperates,

    r_k(x0, x1) = u0(x0, x1) + care[k] 1[x1 = C] u1(x0, x1),

so giving to a partner that never gives back is worth nothing. This is ours, not the
paper's: it values what the partner does, and not only what it is.

A history is numbered in base A^2, one digit ``A x0 + x1`` per round, latest last, so the
tree has A^(2t) histories before round t. Exact, and only for short games.

``Planner`` is for long games: during play it keeps the belief and the memories, and each
round it grows the tree from where the game is, for the next ``depth`` rounds only.

An opponent that may change (``hazard`` h). Each round, with probability h, the opponent
is replaced by a new one drawn from the prior. Two models of what the new one remembers:

- ``runs = 1`` (the first one built): it has the memory its type would have had from
  round 0. The hidden variable is still only the type, b'(k) = (1 - h) Bayes(b)(k) +
  h prior(k). Cheap, but a "new" reciprocator is assumed to remember every defection.
- ``runs > 1``: it starts with a clean memory and its first observation is START, as a
  new player would. The hidden variable is then the pair (type k, round r the opponent
  arrived), a *run*, as in Bayesian online changepoint detection (Adams and MacKay
  2007, arXiv:0710.3742, with our type's memory as the run's sufficient statistic):

      b'(k, r)     ∝ (1 - h) b(k, r) p(x1 | h, k, m^{k, r})    for the runs so far
      b'(k, t + 1) ∝ h prior(k)                                the run starting now

  m^{k, r} is type k's memory of the rounds since r only. A game of T rounds has T
  possible runs, so we keep the ``runs`` likeliest (each game its own) and drop the
  rest, renormalising: exact with ``runs`` >= T, tested against listing every sequence
  of changes. Beliefs and memories then have one entry per (run slot, type), numbered
  ``slot * K + k``, and ``born`` says which slot started this round.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sdi.envs import COOPERATE, START, IteratedMatrixGame
from sdi.inference.forward_filter import filter_step, log_prior
from sdi.inference.opponent_models import noise_kernel, soft_value
from sdi.inference.opponent_types import OpponentType

MAX_ROOTS = 4096
"""Games planned at once, to bound the memory a tree takes."""


@dataclass(frozen=True, eq=False)
class Round:
    """Every history before one round: ``belief[h, k]`` and ``said[h, k, x]``, how
    likely type k makes executed move x."""

    belief: np.ndarray
    said: np.ndarray


def last_states(n_actions: int, t: int) -> np.ndarray:
    """``s_h`` for every history h before round t: the last joint move, or START."""
    if t == 0:
        return np.array([START])
    joint = n_actions**2
    return 1 + np.arange(joint**t) % joint


def history_tree(
    env: IteratedMatrixGame, types: Sequence[OpponentType], prior: np.ndarray
) -> list[Round]:
    """The forward pass over a whole game: one ``Round`` per round of ``env``.

    The game needs action errors, so that no history rules out every type.
    """
    return grow_tree(
        env,
        types,
        log_prior(prior, len(types))[None],
        [k.start(1) for k in types],
        np.array([START]),
        env.n_rounds,
    )


def _seen(state: np.ndarray, born: np.ndarray, slot: int) -> np.ndarray:
    """What the opponent of run ``slot`` saw before this round: START if it just
    arrived."""
    return np.where(born == slot, START, state)


def _said(
    types: Sequence[OpponentType],
    memories: Sequence[np.ndarray],
    state: np.ndarray,
    born: np.ndarray,
) -> np.ndarray:
    """``e[game, slot * K + k, x]``: each run's prediction of the executed move."""
    n = len(types)
    return np.stack(
        [
            types[c % n].predict(m, _seen(state, born, c // n))
            for c, m in enumerate(memories)
        ],
        axis=1,
    )


def _remember(
    types: Sequence[OpponentType],
    memories: Sequence[np.ndarray],
    state: np.ndarray,
    next_state: np.ndarray,
    born: np.ndarray,
    evidence: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Every run's memory after the round (``update``, or ``update_soft`` if there is
    only ``evidence`` of the moves)."""
    n = len(types)
    out = []
    for c, m in enumerate(memories):
        seen = _seen(state, born, c // n)
        kind = types[c % n]
        if evidence is None:
            out.append(kind.update(m, seen, next_state))
        else:
            soft = kind.update_soft  # ty: ignore[missing-attribute]
            out.append(soft(m, seen, next_state, evidence))
    return out


def _change(
    types: Sequence[OpponentType],
    log_belief: np.ndarray,
    memories: Sequence[np.ndarray],
    hazard: float,
    log_prior: np.ndarray | None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """The opponent may be replaced before the next round (module docstring).

    Args:
        log_belief: after Bayes' rule, ``[game, slots * K]``.
        memories: after the round, one per (slot, type).

    Returns:
        The belief and memories before the next round, and ``born[game]``: the slot of
        the run that starts now, or -1.
    """
    games = np.arange(len(log_belief))
    born = np.full(len(log_belief), -1)
    memories = list(memories)
    if hazard == 0:
        return log_belief, memories, born
    if log_prior is None:
        raise ValueError("a hazard needs the prior")
    n = len(types)
    runs = log_belief.shape[1] // n
    if runs == 1:
        mixed = (1 - hazard) * np.exp(log_belief) + hazard * np.exp(log_prior)
        return np.log(mixed), memories, born
    with np.errstate(divide="ignore"):
        slots = log_belief.reshape(len(games), runs, n) + np.log1p(-hazard)
        mass = np.log(np.exp(slots).sum(axis=2))
        # The new run takes the place of the least likely one, if it is likelier.
        victim = mass.argmin(axis=1)
        replace = mass[games, victim] < np.log(hazard)
        slots[replace, victim[replace]] = np.log(hazard) + log_prior
        flat = slots.reshape(len(games), -1)
        flat = flat - np.log(np.exp(flat).sum(axis=1, keepdims=True))
    born = np.where(replace, victim, -1)
    for c, m in enumerate(memories):
        fresh = (born == c // n).reshape(-1, *[1] * (m.ndim - 1))
        if fresh.any():
            memories[c] = np.where(fresh, types[c % n].start(len(games)), m)
    return flat, memories, born


def grow_tree(
    env: IteratedMatrixGame,
    types: Sequence[OpponentType],
    log_belief: np.ndarray,
    memories: Sequence[np.ndarray],
    state: np.ndarray,
    rounds: int,
    *,
    hazard: float = 0.0,
    log_prior: np.ndarray | None = None,
    born: np.ndarray | None = None,
) -> list[Round]:
    """The forward pass from any point of a batch of games.

    Args:
        types: the K types.
        log_belief: ``log b[game, k]`` now, or ``[game, slot * K + k]`` with several
            runs (module docstring).
        memories: each type's memory now, one per column of ``log_belief``.
        state: the state now, one per game.
        rounds: how many rounds to follow.
        hazard, log_prior: if ``hazard`` > 0, the belief along the tree also allows a
            change of opponent each round, as ``Planner``'s filter does (``_change``).
        born: the slot of the run that starts now in each game, if any.

    Returns:
        One ``Round`` per round. Histories are numbered as in the module docstring, with
        the game as the first digit.
    """
    n = env.n_actions
    joint = n * n
    if log_belief.shape[1] != len(memories) or len(memories) % len(types):
        raise ValueError("one belief column and one memory per (run, type)")
    born = np.full(len(state), -1) if born is None else born
    tree = []
    for t in range(rounds):
        said = _said(types, memories, state, born)
        tree.append(Round(np.exp(log_belief), said))
        if t + 1 == rounds:
            break
        parent = np.repeat(np.arange(len(state)), joint)
        nxt = 1 + np.arange(len(parent)) % joint
        theirs = (nxt - 1) % n
        log_belief = filter_step(log_belief[parent], said[parent, :, theirs])
        memories = _remember(
            types, [m[parent] for m in memories], state[parent], nxt, born[parent]
        )
        log_belief, memories, born = _change(
            types, log_belief, memories, hazard, log_prior
        )
        state = nxt
    return tree


def plan(
    env: IteratedMatrixGame,
    tree: Sequence[Round],
    *,
    alpha: float,
    care: np.ndarray,
    depth: int | None = None,
    if_returned: bool = False,
    tail: float = 0.0,
    beyond: int = 0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """The backward pass (equations in the module docstring).

    Args:
        env: the game ``tree`` was built for. The tree's last round is the end.
        alpha: temperature, finite and > 0.
        care: ``care[k]``, the weight on the partner's payoff if it is of type k.
        depth: rounds planned ahead, replanned every round; None for the whole game.
            1 is no planning: only this round counts.
        if_returned: count the partner's payoff only when it cooperates.
        tail: for a plan that stops before the game does. The last planned round then
            stands for itself and for up to ``tail`` more rounds like it (never more
            than the game has left): its reward counts 1 + tail times. A leaf value
            that costs nothing: a history where the opponent still cooperates at the
            horizon is worth more than one where it has stopped, in proportion to the
            rounds it stands for. 0 is "nothing after the plan counts".
        beyond: rounds of the game after the tree's last one.

    Returns:
        ``policy[t][h, a]`` of intended moves, and ``V[h]`` at the first round.
    """
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {alpha}")
    rounds = len(tree)
    depth = rounds if depth is None else depth
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")
    care = np.asarray(care, dtype=float)
    if care.shape != (tree[0].belief.shape[1],):
        raise ValueError(f"care needs one weight per type, got shape {care.shape}")

    n = env.n_actions
    kernel = noise_kernel(env)
    u0, u1 = env.stage.payoffs
    if if_returned:
        u1 = np.where(np.arange(n) == COOPERATE, u1, 0.0)  # u1[x0, x1], by x1
    reward = u0 + care[:, None, None] * u1  # [k, x0, x1]
    joint = [r.belief[:, :, None] * r.said for r in tree]  # [h, k, x1]
    now = [np.einsum("hky,kxy->hx", p, reward) for p in joint]  # this round, per x0
    moves = [p.sum(axis=1) for p in joint]  # p(x1 | h)

    def backup(t: int, v: np.ndarray | None) -> np.ndarray:
        paid = now[t]
        if v is None:  # the last planned round
            paid = (1 + min(tail, rounds - 1 - t + beyond)) * paid
        else:
            paid = paid + np.einsum("hy,hxy->hx", moves[t], v.reshape(-1, n, n))
        return paid @ kernel.T  # Q[h, a]

    policy: list[np.ndarray] = [np.empty(0)] * rounds
    v = None
    for t in range(rounds - 1, -1, -1):
        if t + depth >= rounds:  # the plan reaches the end: carry V over
            q = backup(t, v)
            v = soft_value(q, alpha)
        else:
            ahead = None
            for i in range(t + depth - 1, t, -1):
                ahead = soft_value(backup(i, ahead), alpha)
            q = backup(t, ahead)
        policy[t] = np.exp((q - soft_value(q, alpha)[:, None]) / alpha) / n
    return policy, soft_value(q, alpha)


class Planner:
    """``plan`` for games of any length, looking ``depth`` rounds ahead.

    It is a function of a memory, like an ``OpponentType``, but from its own seat. Its
    memory is one row of numbers per game: the round, its log belief over the types, and
    the memory of each type. So it can play, and it can also be on another planner's
    list (``PlannerType``).

    Args:
        env: the game as the planner models it. Needs action errors.
        types: the opponent types it considers.
        prior: ``prior[k]``.
        care: ``care[k]``, as in ``plan``.
        alpha: temperature.
        depth: rounds planned ahead. Nothing after them counts.
        if_returned: as in ``plan``.
        hazard: chance per round that the opponent becomes a new type, drawn from the
            prior. The filter is then the forward pass of an HMM over the type, with
            transition (1 - h) I + h 1 prior^T (Rabiner 1989; course lecture 15):

                b'(k) = (1 - h) Bayes(b)(k) + h prior(k).

            Types keep their memories through a change (an approximation: a new ToM
            partner would start its belief afresh; ``runs`` removes it). The plan still
            assumes no change in the next ``depth`` rounds, unless ``hazard_in_plan``.
            0, the default, is the plain filter.
        runs: with more than 1, an opponent that arrives mid-game starts with a clean
            memory, and the filter keeps this many runs (module docstring). About
            ``runs`` times the cost. Needs a hazard.
        hazard_in_plan: the tree's beliefs also allow changes, so the plan expects them
            too (``grow_tree``).
        tail: the tree's last round stands for up to this many more rounds (``plan``),
            never more than the game has left.
        soft_intended: ``update_soft`` combines the evidence with each type's intended
            move, not its executed one, so action errors count once (its docstring).
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        types: Sequence[OpponentType],
        *,
        prior: np.ndarray,
        care: np.ndarray,
        alpha: float,
        depth: int,
        if_returned: bool = False,
        hazard: float = 0.0,
        hazard_in_plan: bool = False,
        tail: float = 0.0,
        soft_intended: bool = False,
        runs: int = 1,
    ) -> None:
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        if not 0 <= hazard < 1:
            raise ValueError(f"hazard must be in [0, 1), got {hazard}")
        if runs < 1 or (runs > 1 and hazard == 0):
            raise ValueError(f"runs must be 1, or more with a hazard; got {runs}")
        self.runs = runs
        self.hazard = hazard
        self.hazard_in_plan = hazard_in_plan
        self.tail = tail
        # K^-1 turns a type's executed move back into its intended one: e = pi K.
        self._undo = np.linalg.inv(noise_kernel(env)) if soft_intended else None
        self.env = env
        self.types = types
        self.care = care
        self.alpha = alpha
        self.depth = depth
        self.if_returned = if_returned
        self._log_prior = log_prior(prior, len(types))
        starts = [k.start(1) for k in types]
        self._kinds = [(m.shape[1:], m.dtype) for m in starts]

    def _join(
        self, t: int, log_belief: np.ndarray, memories, born: np.ndarray
    ) -> np.ndarray:
        n = len(log_belief)
        flat = [np.asarray(m, dtype=float).reshape(n, -1) for m in memories]
        head = np.column_stack([np.full(n, float(t)), born])
        return np.hstack([head, log_belief, *flat])

    def _split(
        self, memory: np.ndarray
    ) -> tuple[int, np.ndarray, list[np.ndarray], np.ndarray]:
        """The round, ``log b[game, slot * K + k]``, the memories, and ``born``."""
        t = int(memory[0, 0])
        if np.any(memory[:, 0] != t):
            raise ValueError("the games of a batch must be in the same round")
        columns = self.runs * len(self.types)
        at = 2 + columns
        memories = []
        for shape, dtype in self._kinds * self.runs:
            size = int(np.prod(shape))
            part = memory[:, at : at + size].astype(dtype)
            memories.append(part.reshape(len(memory), *shape))
            at += size
        return t, memory[:, 2 : 2 + columns], memories, memory[:, 1].astype(int)

    def start(self, batch_size: int) -> np.ndarray:
        """The memory before the first round: the prior, and the types' own starts."""
        log_belief = np.full((batch_size, self.runs * len(self.types)), -np.inf)
        log_belief[:, : len(self.types)] = self._log_prior
        memories = [k.start(batch_size) for k in self.types] * self.runs
        return self._join(0, log_belief, memories, np.full(batch_size, -1))

    def belief(self, memory: np.ndarray) -> np.ndarray:
        """``b[game, k]``: the type of the opponent now, whenever it arrived."""
        b = np.exp(self._split(memory)[1])
        return b.reshape(len(b), self.runs, -1).sum(axis=1)

    def arrived(self, memory: np.ndarray) -> np.ndarray:
        """``b[game, slot]``: the belief over the run slots (slot 0 starts as the
        opponent of round 0)."""
        b = np.exp(self._split(memory)[1])
        return b.reshape(len(b), self.runs, -1).sum(axis=2)

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        """One step of the filter, and of every type's memory."""
        t, log_belief, memories, born = self._split(memory)
        theirs = (next_state - 1) % self.env.n_actions
        games = np.arange(len(state))
        said = _said(self.types, memories, state, born)[games, :, theirs]
        memories = _remember(self.types, memories, state, next_state, born)
        log_belief, memories, born = _change(
            self.types,
            filter_step(log_belief, said),
            memories,
            self.hazard,
            self._log_prior,
        )
        return self._join(t + 1, log_belief, memories, born)

    def predictive(self, memory: np.ndarray) -> np.ndarray:
        """The filter's prediction of the opponent's next move, from every state.

            p(x | s) = sum_k b(k) p(x | s, m_k, k),    e[game, s, x],

        executed moves, states from our side. A planner that only needs "how will it
        answer?" can take this table and leave out the types (``FilterBackupAgent``).
        The table is right for the next round only: the types' memories, and so their
        answers, change with what happens after it.
        """
        _, log_belief, memories, born = self._split(memory)
        b = np.exp(log_belief)
        n = len(memory)
        out = np.zeros((n, self.env.n_states, self.env.n_actions))
        for s in range(self.env.n_states):
            said = _said(self.types, memories, np.full(n, s), born)
            out[:, s] = np.einsum("gc,gcx->gx", b, said)
        return out

    def update_soft(
        self,
        memory: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        evidence: np.ndarray,
    ) -> np.ndarray:
        """One step of the filter when moves are not seen, only evidence about them.

        For games played through two behaviours (the Coin Game): ``evidence[game,
        player, x]`` is the likelihood of what was seen if ``player`` intended move
        ``x`` of the matrix game. The filter is then

            b'(k) ∝ b(k) Σ_x p_k(x | memory) evidence[1, x],

        with p_k the type's prediction of its executed move. That prediction already
        has the model's action errors, and the evidence has the real game's, so errors
        count twice: a slightly more forgiving filter (with ``soft_intended`` the
        type's intended move is used and they count once). ``next_state`` is the most
        likely executed state; types read it as in ``update``. Every type needs an
        ``update_soft`` method with these arguments.
        """
        t, log_belief, memories, born = self._split(memory)
        moves = _said(self.types, memories, state, born)  # [game, run, x]
        if self._undo is not None:
            # A counting type may predict a move more surely than any intention could
            # make it; its intended move is then that move for certain.
            moves = np.clip(moves @ self._undo, 0.0, 1.0)
            moves = moves / moves.sum(axis=2, keepdims=True)
        said = np.einsum("gcx,gx->gc", moves, evidence[:, 1])
        memories = _remember(self.types, memories, state, next_state, born, evidence)
        log_belief, memories, born = _change(
            self.types,
            filter_step(log_belief, said),
            memories,
            self.hazard,
            self._log_prior,
        )
        return self._join(t + 1, log_belief, memories, born)

    def policy(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """``pi[game, a]``, its intended move now. Games with the same past are planned
        once."""
        rows, back = np.unique(
            np.column_stack([state, memory]), axis=0, return_inverse=True
        )
        parts = []
        for i in range(0, len(rows), MAX_ROOTS):
            part = rows[i : i + MAX_ROOTS]
            t, log_belief, memories, born = self._split(part[:, 1:])
            rounds = min(self.depth, self.env.n_rounds - t)
            tree = grow_tree(
                self.env,
                self.types,
                log_belief,
                memories,
                part[:, 0].astype(int),
                rounds,
                hazard=self.hazard if self.hazard_in_plan else 0.0,
                log_prior=self._log_prior,
                born=born,
            )
            policy, _ = plan(
                self.env,
                tree,
                alpha=self.alpha,
                care=np.tile(self.care, self.runs),
                if_returned=self.if_returned,
                tail=self.tail,
                beyond=self.env.n_rounds - t - rounds,
            )
            parts.append(policy[0])
        return np.concatenate(parts)[back.ravel()]


class PlannerType:
    """A ``Planner`` as an opponent type: "someone like me", one level down.

    It costs a tree inside every node of our tree, so the depths multiply.

    Args:
        env: the iterated game. Its noise is the opponent's action error.
        planner: what the opponent runs, in its own seat.
    """

    def __init__(self, env: IteratedMatrixGame, planner: Planner) -> None:
        self._planner = planner
        self._kernel = noise_kernel(env)
        self._view = env.observe(np.arange(env.n_states), 1)

    def start(self, batch_size: int) -> np.ndarray:
        return self._planner.start(batch_size)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._planner.policy(memory, self._view[state]) @ self._kernel

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return self._planner.update(memory, self._view[state], self._view[next_state])
