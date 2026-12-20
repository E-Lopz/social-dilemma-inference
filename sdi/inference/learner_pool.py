"""Experiment, not in the report: one policy for a learner we are not told.

The report (and ``sdi/inference/learning_game.py``) faces one known learner. Here the
learner is drawn from a list, and our policy must do well without knowing which one it got.
Learners differ in where they start and in how fast they learn; one with eta = 0 is an
opponent that never learns.

With p(h) the chance of learner h, we maximise
sum_h p(h) L_h(pi). The learner is a part of the state that our policy cannot see, so the
same messages run on states (h, x), and N and N Q* are summed over h before the division:

    Q*(x, a) = sum_h p(h) N_h(x) Q*_h(x, a) / sum_h p(h) N_h(x).

The weights p(h) N_h(x) / sum are Bayes' rule, the belief in h on reaching x: with no
learning this is the forward filter and the soft backup (the tests check it). The belief
is as good as the state's memory: the full history gives the exact posterior.

``pool`` only builds that larger game. The messages, the gradient and ``solve`` are the ones
of ``learning_game.py``, unchanged.
"""

import dataclasses
from collections.abc import Sequence

import numpy as np

from sdi.inference.learning_game import LearningGame


def pool(games: Sequence[LearningGame], prior: Sequence[float]) -> LearningGame:
    """One game against a learner drawn from ``prior``, which our policy is not told.

    The games may differ only in the learner: its first policy ``phi0`` and its learning
    rate ``eta``. States are numbered (round, learner, state), so every round is still one slice.
    """
    p = np.asarray(prior, dtype=float)
    if len(p) != len(games) or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError(f"prior must be a distribution over {len(games)}, got {prior}")
    one, H, X = games[0], len(games), games[0].n_states
    for g in games[1:]:
        same = all(
            getattr(g, f) == getattr(one, f)
            for f in ("rounds", "gamma", "alpha", "rho", "weights")
        ) and all(
            np.array_equal(getattr(g, f), getattr(one, f))
            for f in ("next_state", "rewards", "kernel")
        )
        if not same or g.seen is not None:
            raise ValueError(
                "the games of a pool may differ only in the learner's phi0 and eta"
            )
    seen = np.concatenate([np.tile(np.arange(s.start, s.stop), H) for s in one.rounds])
    learner = np.concatenate(
        [np.repeat(np.arange(H), s.stop - s.start) for s in one.rounds]
    )
    number = np.zeros((H, X + 1), dtype=np.int64)
    number[learner, seen] = np.arange(H * X)
    number[:, X] = H * X  # the game is over
    etas = np.array([g.eta for g in games])
    return dataclasses.replace(
        one,
        eta=one.eta if np.all(etas == one.eta) else etas[learner][:, None],
        rounds=tuple(slice(H * s.start, H * s.stop) for s in one.rounds),
        next_state=number[learner[:, None, None], one.next_state[seen]],
        rewards=one.rewards[seen],
        phi0=np.stack([g.phi0 for g in games])[learner, seen],
        last=one.last[seen],
        features=one.features[seen],
        initial=tuple(p),
        seen=seen,
    )
