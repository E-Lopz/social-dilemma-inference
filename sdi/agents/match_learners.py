"""Agents that learn during a match: tabular REINFORCE and Q-learning.

AdAlign, LOQA and the sdi-agent learn in training, and then play a tournament with a fixed
policy. These two have no training (``MatchLearner``). A match is many games in a row
against the same opponent, and they start it knowing nothing and learn from every game.
Both only maximise their own return and treat the other player as part of the environment,
so they are the kind of opponent that opponent shaping is about.

A batch of episodes is a batch of separate learners. Row ``b`` has its own table and only
learns from episode ``b``, so ``B`` rows are ``B`` independent repetitions. ``reset``
starts the next game and keeps what was learned. To start from nothing, make a new agent.

Both learn a table over the observations of a ``FiniteEnv``. In the matrix games an
observation is last round's joint action, so they learn memory-1 strategies.
"""

import numpy as np


class QLearner:
    """Q-learning (Watkins and Dayan, 1992) with epsilon-greedy exploration.

    After every round, with observation o, own action a, payoff r and next observation o':

        Q(o, a) <- Q(o, a) + lr (r + gamma max_a' Q(o', a') - Q(o, a)),

    with no next value after the last round. All values start at 0.

    It plays a random action with probability epsilon, and otherwise one with the highest
    value, with ties broken at random. After every game, epsilon shrinks by the factor
    ``epsilon_decay``, down to ``min_epsilon``.

    Args:
        n_obs, n_actions: the size of the table.
        gamma: discount factor.
        lr: learning rate, usually called alpha.
        epsilon, epsilon_decay, min_epsilon: the exploration, as above.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        *,
        gamma: float,
        lr: float,
        epsilon: float,
        epsilon_decay: float,
        min_epsilon: float,
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.values = np.zeros((0, n_obs, n_actions))  # [learner, observation, action]

    def reset(self, batch_size: int) -> None:
        self.values = _tables_of(batch_size, self.values)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        rows = np.arange(len(obs))
        values = self.values[rows, obs]
        # A random number for each of the best actions and 0 for the others.
        best = values == values.max(axis=1, keepdims=True)
        greedy = (best * rng.random(values.shape)).argmax(axis=1)
        explores = rng.random(len(obs)) < self.epsilon
        return np.where(explores, rng.integers(self.n_actions, size=len(obs)), greedy)

    def learn(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        rows = np.arange(len(obs))
        targets = rewards
        if not done:
            targets = rewards + self.gamma * self.values[rows, next_obs].max(axis=1)
        errors = targets - self.values[rows, obs, actions]
        self.values[rows, obs, actions] += self.lr * errors
        if done:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


class Reinforce:
    """REINFORCE (Williams, 1992) with a softmax policy and a learned baseline.

    The policy is pi(a | o) = softmax(logits[o])_a. After every game, with
    G_t = Σ_{k>=t} gamma^(k-t) r_k the return from round t on:

        logits <- logits + lr Σ_t gamma^t (G_t - b(o_t)) ∇ log pi(a_t | o_t),
        b(o_t) <- b(o_t) + baseline_lr (G_t - b(o_t))    for every t, the last one first.

    The policy's step uses the policy and the baseline that the game was played with. So
    on average over games, it is ``lr`` times the exact gradient of the expected
    discounted return. The baseline only makes it less noisy. Everything starts at 0: a
    uniform policy.

    Args:
        n_obs, n_actions: the size of the table.
        gamma: discount factor.
        lr: the policy's learning rate.
        baseline_lr: the baseline's.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        *,
        gamma: float,
        lr: float,
        baseline_lr: float,
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.baseline_lr = baseline_lr
        self.logits = np.zeros((0, n_obs, n_actions))  # [learner, observation, action]
        self.baseline = np.zeros((0, n_obs))  # [learner, observation]
        self._game: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def reset(self, batch_size: int) -> None:
        self.logits = _tables_of(batch_size, self.logits)
        self.baseline = _tables_of(batch_size, self.baseline)
        self._game = []

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        probs = _softmax(self.logits[np.arange(len(obs)), obs])
        return rng.multinomial(1, probs).argmax(axis=1)

    def learn(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._game.append((obs, actions, rewards))
        if not done:
            return
        rows = np.arange(len(obs))
        probs, baseline = _softmax(self.logits), self.baseline.copy()
        returns = np.zeros(len(obs))
        for t, (o, a, r) in reversed(list(enumerate(self._game))):
            returns = r + self.gamma * returns
            # ∇ log pi(a | o) with respect to logits[o]: one-hot(a) - pi(. | o).
            score = np.eye(self.n_actions)[a] - probs[rows, o]
            advantage = returns - baseline[rows, o]
            step = self.lr * self.gamma**t * advantage
            self.logits[rows, o] += step[:, None] * score
            errors = returns - self.baseline[rows, o]
            self.baseline[rows, o] += self.baseline_lr * errors


def _tables_of(n_learners: int, tables: np.ndarray) -> np.ndarray:
    """One table per learner: all 0 in their first game, and what they learned after."""
    if len(tables) == 0:
        return np.zeros((n_learners, *tables.shape[1:]))
    if len(tables) != n_learners:
        raise ValueError(
            f"these are {len(tables)} learners, so they can't play {n_learners} games "
            "at once"
        )
    return tables


def _softmax(logits: np.ndarray) -> np.ndarray:
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)
