"""Opponent types generated, not listed: every small finite automaton.

The opponent is a Moore machine (Rubinstein 1986, "Finite automata play the repeated
prisoner's dilemma", J. Econ. Theory 39). It has a node n; each node intends one move;
our executed move of the round sends it to the next node:

    intended move   b_t     = out[n_t]
    executed move   x_t     ~ K(. | b_t)                 K the action error
    next node       n_{t+1} = next[n_t, x0_t]            x0 our executed move, n_0 = 0

So a machine is an ``OpponentType`` (``opponent_types.py``) whose memory is its node. The
node moves on our executed move only, which both players see, so we can compute it for
every machine and the filter stays Bayes' rule over machines. And the node is a state our
move changes for as long as the machine says: Grim's second node is never left.

Two nodes already give AllC, AllD, tit for tat, Grim and win-stay-lose-shift (its node
is its own last intended move). Three add the ones that count: tit for two tats, punish
twice, forgive once.

Two machines can be the same behaviour (nodes renamed, or a node never reached), so
``machines`` keeps one machine per behaviour, the one with the fewest nodes.

The prior that needs no data is by size (``size_prior``): the behaviours with n nodes
share a mass proportional to ``decay ** (n - 1)``. This is ours: a plain "simpler first".

Reading only our move is a choice. A machine that also read its own executed move would
tell its slips from its intentions, at the cost of 4 inputs per node instead of 2 (1024
two-node machines instead of 64, and 3^12 transition tables at three nodes).
"""

import itertools

import numpy as np

from sdi.envs import COOPERATE, DEFECT, IteratedMatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel


def machines(max_nodes: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Every behaviour that a machine of at most ``max_nodes`` nodes can have, once.

    Two machines of at most n nodes are the same behaviour iff they intend the same move
    after every sequence of our moves of length up to 2n - 1 (Moore 1956), so that list
    of moves is the behaviour's signature.

    Returns:
        ``(out, nxt)``: for each behaviour, ``out[n]`` the move node n intends and
        ``nxt[n, x0]`` the node after our move x0. Fewest nodes first.
    """
    if max_nodes < 1:
        raise ValueError(f"max_nodes must be at least 1, got {max_nodes}")
    probes = [
        p
        for length in range(2 * max_nodes)
        for p in itertools.product((0, 1), repeat=length)
    ]
    seen: set[tuple[int, ...]] = set()
    outs, nexts = [], []
    for n in range(1, max_nodes + 1):
        for out in itertools.product((0, 1), repeat=n):
            for flat in itertools.product(range(n), repeat=2 * n):
                nxt = np.array(flat).reshape(n, 2)
                signature = tuple(_intends(out, nxt, p) for p in probes)
                if signature not in seen:
                    seen.add(signature)
                    outs.append(np.array(out))
                    nexts.append(nxt)
    return outs, nexts


def _intends(out, nxt: np.ndarray, ours) -> int:
    """The move the machine intends after our moves ``ours``."""
    node = 0
    for x0 in ours:
        node = nxt[node, x0]
    return out[node]


def size_prior(outs: list[np.ndarray], decay: float = 0.5) -> np.ndarray:
    """``p[k]``: the behaviours with n nodes share a mass ∝ ``decay ** (n - 1)``."""
    if not 0 < decay <= 1:
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    sizes = np.array([len(o) for o in outs])
    p = np.zeros(len(outs))
    for n in np.unique(sizes):
        p[sizes == n] = decay ** (n - 1) / (sizes == n).sum()
    return p / p.sum()


class AutomatonType:
    """One machine (module docstring). Its memory is its node, one integer per game.

    Args:
        env: the iterated game, two actions. Its noise is the opponent's action error.
        out: ``out[n]``, the move node n intends.
        nxt: ``nxt[n, x0]``, the node after our executed move x0.
    """

    def __init__(self, env: IteratedMatrixGame, out: np.ndarray, nxt: np.ndarray):
        self.out = np.asarray(out)
        self.nxt = np.asarray(nxt)
        if self.nxt.shape != (len(self.out), 2):
            raise ValueError(f"nxt must have shape ({len(self.out)}, 2)")
        self._kernel = noise_kernel(env)
        self._executed = self._kernel[self.out]  # [node, x]
        self._ours = executed_moves(env)[0]

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros(batch_size, dtype=int)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._executed[memory]

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return self.nxt[memory, self._ours[next_state]]


def automaton_types(env: IteratedMatrixGame, max_nodes: int) -> list[AutomatonType]:
    """One type per behaviour of ``machines(max_nodes)``, in its order."""
    return [AutomatonType(env, o, n) for o, n in zip(*machines(max_nodes), strict=True)]


def machine_log_likelihoods(
    types: list[AutomatonType], states: np.ndarray
) -> np.ndarray:
    """``log p(game g | machine k)``, shape (G, K): ``maxent_types.game_log_likelihoods``
    for machines, all at once (there can be thousands).

    Args:
        states: ``states[g, t]`` from our side, ``START`` first, shape (G, T + 1).
    """
    states = np.asarray(states)
    size = max(len(k.out) for k in types)
    out = np.zeros((len(types), size), dtype=int)
    nxt = np.zeros((len(types), size, 2), dtype=int)
    for i, k in enumerate(types):
        out[i, : len(k.out)] = k.out
        nxt[i, : len(k.out)] = k.nxt
    log_said = np.log(types[0]._kernel)  # [intended move, executed move]
    ours, theirs = types[0]._ours, (states - 1) % 2
    machine = np.arange(len(types))
    node = np.zeros((len(states), len(types)), dtype=int)
    total = np.zeros((len(states), len(types)))
    for t in range(states.shape[1] - 1):
        total += log_said[out[machine, node], theirs[:, t + 1, None]]
        node = nxt[machine, node, ours[states[:, t + 1], None]]
    return total


def learned_prior(
    log_likelihoods: np.ndarray,
    centre: np.ndarray,
    pseudo_games: float,
    *,
    iterations: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """The prior over types that best explains recorded games, by MAP-EM (Dempster,
    Laird and Rubin 1977; Bishop 2006, Sec. 9.2), pulled towards a hand-set prior p0:

        E-step:  r[g, k] ∝ w_k p(game g | k)
        M-step:  w_k <- (sum_g r[g, k] + c p0_k) / (G + c)

    as if c = ``pseudo_games`` more games had been seen, shared out as p0 says (a
    Dirichlet prior on w centred on p0). With thousands of machines a pseudo-count per
    type would outweigh the data, so the count is for all of them together.

    Args:
        log_likelihoods: ``log p(game g | type k)``, shape (G, K).
        centre: p0, shape (K,).
    """
    n_games, n_types = log_likelihoods.shape
    counts = pseudo_games * np.asarray(centre, dtype=float) / np.sum(centre)
    log_w = np.full(n_types, -np.log(n_types))
    last = -np.inf
    for _ in range(iterations):
        joint = log_w + log_likelihoods
        top = joint.max(axis=1, keepdims=True)
        per_game = top[:, 0] + np.log(np.exp(joint - top).sum(axis=1))
        finite = np.isfinite(log_w)
        objective = per_game.sum() + np.sum(counts[finite] * log_w[finite])
        w = (np.exp(joint - per_game[:, None]).sum(axis=0) + counts) / (
            n_games + pseudo_games
        )
        with np.errstate(divide="ignore"):
            log_w = np.log(w)
        if objective - last < tol:
            break
        last = objective
    return np.exp(log_w)


def punishes(out: np.ndarray, nxt: np.ndarray) -> bool:
    """Does it answer like a reciprocator at the start: cooperate first, cooperate again
    if we cooperate, defect if we defect?"""
    return (
        out[0] == COOPERATE
        and out[nxt[0, COOPERATE]] == COOPERATE
        and out[nxt[0, DEFECT]] == DEFECT
    )
