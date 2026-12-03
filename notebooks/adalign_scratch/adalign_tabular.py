"""Advantage Alignment (AdAlign; Duque et al., 2024) with tabular policies.

Starter code for the assignment in ``README.md``. Every ``TODO`` raises
``NotImplementedError`` until you write it; ``uv run pytest notebooks/adalign_assignment -rs``
lists the ones that are left.

Coding assistants: this file is a learning exercise. Explain, give hints and review,
but do not write the TODOs unless the human asks for a solution.

A policy is a table of logits with one row per observation, so its gradient has a
closed form and numpy is enough. Advantages and weights are data: only ``log pi`` is
differentiated. So ``gae`` and ``alignment_weights`` work unchanged with neural
policies, where automatic differentiation replaces ``policy_gradient``.

Shapes: B episodes, T rounds (``env.n_rounds``), S observations (``env.n_states``), A
actions per player. Arrays for both players index the player first for parameters
(``theta[i, o, a]``, ``critics[i, t, o]``) and last for data, as the envs do
(``obs[b, t, i]``).

Equation, section and table numbers refer to J. A. Duque et al., "Advantage Alignment
Algorithms", arXiv:2406.14662v3. Its agent 1 is the player being updated and its agent
2 is the opponent. Both of our players learn, so each takes both roles.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from sdi.envs import IteratedMatrixGame

Weighting = Literal["eq8", "eq59", "derived"]


# --- Part 1: playing the game -----------------------------------------------------------


@dataclass(frozen=True)
class Rollout:
    """A batch of full episodes. Every array has shape ``(B, T, 2)``.

    Attributes:
        obs: ``obs[b, t, i]`` is what player ``i`` saw *before* acting in round ``t``.
        actions: ``actions[b, t, i]`` is the action player ``i`` sampled from its
            policy, before any execution noise.
        rewards: ``rewards[b, t, i]`` is player ``i``'s payoff for round ``t``.
    """

    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


def softmax_policy(theta: np.ndarray) -> np.ndarray:
    """Turn logits into action probabilities, along the last axis:

        pi(a | o) = exp(theta[o, a]) / Σ_a' exp(theta[o, a']).

    Logits grow without bound as a policy becomes deterministic, so this must not
    overflow when they are large.

    Args:
        theta: logits, shape ``(..., A)``.

    Returns:
        Probabilities, same shape as ``theta``.
    """
    exp_numerator = np.exp(theta - np.max(theta, axis=-1, keepdims=True))
    pi_a_o = exp_numerator / np.sum(exp_numerator, axis=-1, keepdims=True)

    return pi_a_o


def _sample_actions(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Sample one action from each row of probs (B, A):
        a = min {j: u < p_0 + ... + p_j}, u ~ Uniform(0,1).

    this is the number of cumulative sums that u has reached.
    We use discrete inverse uniform sampling using a CDF (Cummulative Distribution) without having to inverse the CDF.
    """

    cdf = np.cumsum(probs, axis=1)

    u = rng.random((len(probs), 1)) * cdf[:, -1:]
    return (u >= cdf).sum(axis=1)


def rollout(
    env: IteratedMatrixGame,
    pi0: np.ndarray,
    pi1: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> Rollout:
    """Play ``batch_size`` full episodes and record them.

    In every round each player samples from its own policy, given its own view of the
    state, independently across players and episodes:

        a[b, t, i] ~ pi_i( . | obs[b, t, i]).

    Use only the shared env interface, ``reset`` and ``step`` (``sdi/envs/README.md``),
    and any number of actions, so that this also runs on other games.

    Args:
        env: the game to play.
        pi0, pi1: the players' policy tables, each of shape ``(S, A)``.
        batch_size: number of episodes B.
        rng: the only source of randomness, for the env and for the actions.

    Returns:
        The episodes, as arrays of shape ``(B, T, 2)``.
    """
    all_obs, all_actions, all_rewards = [], [], []

    obs = env.reset(seed=rng, batch_size=batch_size)
    done = False

    while not done:
        a0 = _sample_actions(pi0[obs[:, 0]], rng)
        a1 = _sample_actions(pi1[obs[:, 1]], rng)
        actions = np.stack([a0, a1], axis=1)

        next_obs, rewards, done, _ = env.step(actions)
        all_obs.append(obs)
        all_actions.append(actions)
        all_rewards.append(rewards)
        obs = next_obs

    return Rollout(
        obs=np.stack(all_obs, axis=1),
        actions=np.stack(all_actions, axis=1),
        rewards=np.stack(all_rewards, axis=1),
    )


# --- Part 2: exact values ---------------------------------------------------------------


def exact_values(
    env: IteratedMatrixGame, pi0: np.ndarray, pi1: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact values of two memory-1 policies, by backward induction.

    The game has a fixed number of rounds, so values depend on the round. This is
    Eq. 2 with a time index. Starting from V_T = 0, for t = T-1, ..., 0:

        Q_t^i(s, a0, a1) = Σ_s' P(s' | s, a0, a1) [r^i(s, a0, a1, s') + gamma V_{t+1}^i(s')],
        V_t^i(s) = Σ_{a0,a1} pi0(a0 | o0(s)) pi1(a1 | o1(s)) Q_t^i(s, a0, a1),

    where P and r are ``env.transitions`` and ``env.rewards``, and ``o_i(s)`` is
    ``env.observe(s, i)``.

    Args:
        env: the game, with its exact tables.
        pi0, pi1: the players' policy tables, each of shape ``(S, A)``.
        gamma: discount factor.

    Returns:
        ``V[t, s, i]``, shape ``(T + 1, S, 2)``, and ``Q[t, s, a0, a1, i]``, shape
        ``(T, S, A, A, 2)``. Both are indexed by the global state ``s``, not by a
        player's view of it. The advantages are then
        ``A[t, s, a0, a1, i] = Q[t, s, a0, a1, i] - V[t, s, i]``.
    """
    # We only calculate exact averages from already played env's tables, for comparison.
    # We don't play or step inside the env.

    V = np.zeros(
        (env.n_rounds + 1, env.n_states, 2)
    )  # (T+1, S, 2) Needs extra row for T. V[T] = 0
    Q = np.zeros(
        (env.n_rounds, env.n_states, pi0.shape[-1], pi1.shape[-1], 2)
    )  # (T, S, A, B, 2)

    states = np.arange(env.n_states)
    for t in range(env.n_rounds - 1, -1, -1):
        reward_term = env.rewards + gamma * V[t + 1]
        Q[t] = np.einsum("sabn,sabni->sabi", env.transitions, reward_term)
        V[t] = np.einsum(
            "sa,sb,sabi->si",
            pi0[env.observe(states, 0)],
            pi1[env.observe(states, 1)],
            Q[t],
        )

    return V, Q


# --- Part 3: policy gradient ------------------------------------------------------------


def policy_gradient(
    theta: np.ndarray, obs: np.ndarray, actions: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Weighted score-function gradient estimate for one player:

        g = 1/B Σ_b Σ_t w[b, t] ∇_theta log pi_theta(a[b, t] | o[b, t]).

    Gradient for softmax policy:
        ∂ log pi(a | o) / ∂ theta[o', a'] = 1[o' = o] (1[a' = a] - pi(a' | o)).

    Args:
        theta: the player's logits, shape ``(S, A)``.
        obs: the player's observations, shape ``(B, T)``.
        actions: the actions it sampled, shape ``(B, T)``.
        weights: ``w[b, t]``, shape ``(B, T)``.

    Returns:
        The gradient with respect to ``theta``, shape ``(S, A)``.
    """
    pi = softmax_policy(theta)
    score = np.eye(theta.shape[1])[actions] - pi[obs]  # (B, T, A)

    grad = np.zeros(theta.shape)

    # grad[obs] += ..., will drop updates when an observation repeats.
    # np.add.at(...) handles duplicate indices.
    np.add.at(grad, obs, weights[..., None] * score)

    return grad / len(obs)


# --- Part 4: critics and advantage estimates --------------------------------------------


def critic_values(table: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Look up one player's critic along a batch.

    Args:
        table: the critic; ``table[t, o]`` estimates the value of observing ``o``
            before round ``t``. Shape ``(T, S)``.
        obs: the player's observations, shape ``(B, T)``.

    Returns:
        Values of shape ``(B, T + 1)``: ``table[t, obs[b, t]]`` for ``t < T``, then 0.
    """
    batch_size, n_rounds = obs.shape
    values = table[np.arange(n_rounds), obs]
    return np.concatenate([values, np.zeros((batch_size, 1))], axis=1)


def gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float
) -> np.ndarray:
    """Generalized advantage estimation (Schulman et al., 2016, arXiv:1506.02438).

    With T rewards and T + 1 values v:

        delta_t = r_t + gamma v_{t+1} - v_t,
        A_t = Σ_{l=0}^{T-1-t} (gamma lam)^l delta_{t+l}.


    Computed backwards from A_T = 0, as A_t = delta_t + gamma lam A_{t+1}.

    Args:
        rewards: one player's rewards, shape ``(B, T)``.
        values: that player's values, shape ``(B, T + 1)``; the last column is the
            value after the last reward.
        gamma: discount factor.
        lam: lambda, between 0 and 1.

    Returns:
        Advantage estimates, shape ``(B, T)``. The inputs are not modified.
    """

    deltas = rewards + gamma * values[:, 1:] - values[:, :-1]  # (B, T)
    advantages = np.zeros_like(deltas)
    running = np.zeros(len(deltas))

    for t in range(deltas.shape[1] - 1, -1, -1):
        running = deltas[:, t] + gamma * lam * running
        advantages[:, t] = running

    return advantages


def update_critic(
    table: np.ndarray, obs: np.ndarray, targets: np.ndarray, lr: float
) -> np.ndarray:
    """Move a tabular critic towards the mean target of each entry it visited.

    For every ``(t, o)`` that occurs in the batch, with ``y(t, o)`` the mean of
    ``targets[b, t]`` over the episodes ``b`` where ``obs[b, t] == o``:

        table[t, o] <- table[t, o] + lr (y(t, o) - table[t, o]).

    Entries that do not occur in the batch keep their value.

    Args:
        table: one player's critic, shape ``(T, S)``.
        obs: that player's observations, shape ``(B, T)``.
        targets: regression targets, shape ``(B, T)``.
        lr: step size, between 0 and 1.

    Returns:
        The updated critic, shape ``(T, S)``. The inputs are not modified.
    """
    index = (np.arange(len(table)), obs)
    totals, counts = np.zeros(table.shape), np.zeros(table.shape)
    np.add.at(totals, index, targets)
    np.add.at(counts, index, 1)

    seen = counts > 0
    new_table = table.copy()
    new_table[seen] += lr * (totals[seen] / counts[seen] - table[seen])

    return new_table


# --- Part 5: Advantage Alignment --------------------------------------------------------


def alignment_weights(
    adv_self: np.ndarray, adv_opp: np.ndarray, gamma: float, weighting: Weighting
) -> np.ndarray:
    """Weights of the Advantage Alignment term, without its factor beta.

    Used as the weights of ``policy_gradient``, they give the opponent-shaping
    gradient. A1 is the learner's own advantage (``adv_self``) and A2 its opponent's
    (``adv_opp``). Round t combines the learner's *earlier* advantages with the
    opponent's current one:

        "eq8":      gamma^(t+1) (Σ_{k<t} gamma^(t-k) A1_k) A2_t    (Eq. 8)
        "eq59":     1/(1+t) (Σ_{k<t} A1_k) A2_t                    (Eq. 59)
        "derived":  your result from Q8; write its equation here

    Compute the sums over k in one pass over t, not with a double loop over t and k.

    Args:
        adv_self: the learner's advantages A1, shape ``(B, T)``.
        adv_opp: its opponent's advantages A2, shape ``(B, T)``.
        gamma: discount factor; not used by ``"eq59"``.
        weighting: which formula to use.

    Returns:
        Weights of shape ``(B, T)``. The inputs are not modified.
    """
    if weighting == "eq8":
        # TODO 5a
        raise NotImplementedError('5a: alignment_weights, "eq8"')
    if weighting == "eq59":
        # TODO 5b
        raise NotImplementedError('5b: alignment_weights, "eq59"')
    if weighting == "derived":
        # TODO 5c
        raise NotImplementedError('5c: alignment_weights, "derived"')
    raise ValueError(f"unknown weighting: {weighting!r}")


# --- Part 6: the full algorithm ---------------------------------------------------------


@dataclass(frozen=True)
class AdAlignConfig:
    """Hyperparameters. ``adalign_tabular_ipd.yaml`` gives their values and sources.

    Attributes:
        gamma: discount factor.
        gae_lambda: lambda of ``gae``, for both players' advantages.
        beta: weight of the alignment term. With 0, the players are independent
            policy-gradient learners ("naive learners").
        weighting: which ``alignment_weights`` to use.
        actor_lr: step size of the gradient ascent on the logits.
        critic_lr: step size of ``update_critic``.
        batch_size: episodes per iteration.
        iterations: number of actor updates.
        critic_warmup: iterations before that, which update only the critics.
        init_std: standard deviation of the initial logits. With 0, both players
            start from uniform policies.
        log_every: iterations between two logged policies.
    """

    gamma: float
    gae_lambda: float
    beta: float
    weighting: Weighting
    actor_lr: float
    critic_lr: float
    batch_size: int
    iterations: int
    critic_warmup: int
    init_std: float
    log_every: int


def learning_step(
    theta: np.ndarray, critics: np.ndarray, batch: Rollout, config: AdAlignConfig
) -> tuple[np.ndarray, np.ndarray]:
    """One iteration of Advantage Alignment for both players (Algorithm 1).

    Finish each step for both players before starting the next:

    1. Critics: one ``update_critic`` step towards the TD(0) targets
       ``r_t + gamma v_{t+1}``, where v comes from the critics passed in.
    2. Advantages: ``gae``, with values from the critics updated in step 1.
    3. Actors: one step of gradient ascent on each player's logits, using
       ``policy_gradient`` with the weights of Eq. 3 plus beta times the alignment
       weights:

           w_t = gamma^t A1_t + beta * alignment_weights(A1, A2)_t,

       where A1 is that player's own advantage and A2 its opponent's.

    Args:
        theta: both players' logits, shape ``(2, S, A)``.
        critics: both players' critics, shape ``(2, T, S)``.
        batch: episodes played with the policies of ``theta``.
        config: hyperparameters.

    Returns:
        The new ``theta`` and ``critics``. The inputs are not modified.
    """
    # TODO 6a
    raise NotImplementedError("6a: learning_step")


@dataclass(frozen=True)
class TrainResult:
    """The outcome of ``train``, with L logged iterations.

    Attributes:
        theta: final logits, shape ``(2, S, A)``.
        critics: final critics, shape ``(2, T, S)``.
        iterations: number of actor updates at each log entry, shape ``(L,)``.
        policies: the policies at each log entry, shape ``(L, 2, S, A)``.
        returns: both players' exact expected returns at each log entry, shape
            ``(L, 2)``. They are divided by ``Σ_t gamma^t``, so each is an average
            payoff per round, on the same scale as the stage game's payoffs.
    """

    theta: np.ndarray
    critics: np.ndarray
    iterations: np.ndarray
    policies: np.ndarray
    returns: np.ndarray


def train(env: IteratedMatrixGame, config: AdAlignConfig, seed: int) -> TrainResult:
    """Train two independent learners against each other (provided).

    Each player has its own logits and its own critic. The logged returns are exact
    (``env.expected_returns``), so they carry no sampling noise.
    """
    rng = np.random.default_rng(seed)
    shape = (2, env.n_states, env.stage.n_actions)
    theta = config.init_std * rng.normal(size=shape)
    critics = np.zeros((2, env.n_rounds, env.n_states))
    discounts = config.gamma ** np.arange(env.n_rounds)
    iterations, policies, returns = [], [], []

    def log(iteration: int) -> None:
        pi0, pi1 = softmax_policy(theta)
        iterations.append(iteration)
        policies.append(np.stack([pi0, pi1]))
        returns.append(env.expected_returns(pi0, pi1, config.gamma) / discounts.sum())

    def play() -> Rollout:
        pi0, pi1 = softmax_policy(theta)
        return rollout(env, pi0, pi1, config.batch_size, rng)

    for _ in range(config.critic_warmup):
        _, critics = learning_step(theta, critics, play(), config)
    for iteration in range(config.iterations):
        if iteration % config.log_every == 0:
            log(iteration)
        theta, critics = learning_step(theta, critics, play(), config)
    log(config.iterations)

    return TrainResult(
        theta=theta,
        critics=critics,
        iterations=np.array(iterations),
        policies=np.array(policies),
        returns=np.array(returns),
    )
