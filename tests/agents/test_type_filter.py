"""Tests for the agent that filters the opponent's type and plans on its belief.

The ground truth never calls the agent, the filter or the backup. ``Tree`` walks every
history of a short game, carrying for each type the unnormalised weight

    w_h(theta) = prior(theta) prod_t p(s_{t+1} | s_t, a_t, theta),

read from ``env.transitions``, ``env.rewards``, ``env.observe`` and the type tables.
From those it computes, by recursion on the histories:

- the exact posterior policy of the model with the type in it (Levine 2018,
  arXiv:1805.00909, Sec. 2.3), p(a_t | history, all rounds from t on are optimal);
- the best policy for the soft return when the type is unknown, which plans on the
  tree of histories;
- the soft return any policy really gets,
  J(pi) = E[sum_t r_t - alpha log(A pi_t(a_t | history))].
"""

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, GRIM, TFT, WSLS, FixedAgent, gtft
from sdi.agents.type_filter import TypeFilterAgent
from sdi.envs import START, IteratedMatrixGame, MatrixGame, prisoners_dilemma
from sdi.inference.forward_filter import forward_filter
from sdi.inference.soft_bellman import soft_backup

PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
TYPES = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "GTFT03": gtft(0.3)}
TABLES = np.array(list(TYPES.values()))
PRIOR = np.array([0.2, 0.3, 0.4, 0.1])
RULES = ["exact", "sample", "average"]


class Tree:
    """Brute force over the histories of a short game against an unknown type."""

    def __init__(self, env, tables, prior, alpha):
        self.env, self.alpha, self.prior = env, alpha, np.asarray(prior)
        o1 = env.observe(np.arange(env.n_states), 1)
        seen = np.asarray(tables)[:, o1]  # [theta, s, b]
        # step[theta, s, a, s'] = p(s' | s, a, theta), and the same times the reward.
        self.step = np.einsum("ksb,sabu->ksau", seen, env.transitions)
        self.paid = np.einsum(
            "ksb,sabu,sabu->ksau", seen, env.transitions, env.rewards[..., 0]
        )

    def _children(self, s, a, weight):
        """(next state, weights after it) for every next state that can happen."""
        for nxt in range(self.env.n_states):
            after = weight * self.step[:, s, a, nxt]
            if after.sum() > 0:
                yield nxt, after

    def exact(self, t=0, s=START, weight=None, out=None, history=()):
        """Sum over the future of p * exp(reward / alpha), per type, and the posterior
        policy at every history, stored in ``out[history]``."""
        weight = self.prior if weight is None else weight
        if t == self.env.n_rounds:
            return np.ones(len(weight))
        A = self.env.n_actions
        per_action = np.zeros((A, len(weight)))  # [a, theta]
        for a in range(A):
            for nxt in range(self.env.n_states):
                p = self.step[:, s, a, nxt]
                if p.sum() == 0:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(p > 0, self.paid[:, s, a, nxt] / p, 0.0)
                future = self.exact(t + 1, nxt, weight * p, out, (*history, a, nxt))
                per_action[a] += p * np.exp(r / self.alpha) * future / A
        if out is not None:
            mass = per_action @ weight
            out[history] = mass / mass.sum()
        return per_action.sum(axis=0)

    def best(self, t=0, s=START, weight=None, out=None, history=()):
        """Value of the best policy for the soft return from this history on, with
        its Q stored in ``out[history]``."""
        weight = self.prior if weight is None else weight
        if t == self.env.n_rounds:
            return 0.0
        belief = weight / weight.sum()
        A = self.env.n_actions
        q = np.zeros(A)
        for a in range(A):
            q[a] = belief @ self.paid[:, s, a].sum(axis=-1)
            for nxt, after in self._children(s, a, weight):
                p_next = belief @ self.step[:, s, a, nxt]
                q[a] += p_next * self.best(t + 1, nxt, after, out, (*history, a, nxt))
        if out is not None:
            out[history] = q
        return self.alpha * np.log(np.mean(np.exp(q / self.alpha)))

    def soft_return(self, policy_at, t=0, s=START, weight=None, history=()):
        """J of the policy ``policy_at(history) -> pi[a]``."""
        weight = self.prior if weight is None else weight
        if t == self.env.n_rounds:
            return 0.0
        belief = weight / weight.sum()
        pi = policy_at(history)
        total = 0.0
        for a in range(self.env.n_actions):
            if pi[a] == 0:
                continue
            value = belief @ self.paid[:, s, a].sum(axis=-1)
            value -= self.alpha * np.log(self.env.n_actions * pi[a])
            for nxt, after in self._children(s, a, weight):
                p_next = belief @ self.step[:, s, a, nxt]
                value += p_next * self.soft_return(
                    policy_at, t + 1, nxt, after, (*history, a, nxt)
                )
            total += pi[a] * value
        return total


def make(rule, n_rounds=3, noise=0.1, alpha=0.7, types=TYPES, prior=PRIOR):
    env = IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)
    agent = TypeFilterAgent(env, types, alpha=alpha, rule=rule, prior=prior)
    tree = Tree(env, np.array(list(types.values())), prior, alpha)
    return env, agent, tree


def policy_at(env, agent, tables, prior):
    """The agent's policy as a function of the history (a_0, s_1, a_1, s_2, ...)."""

    def at(history):
        states, actions = (START, *history[1::2]), history[0::2]
        belief = forward_filter(env, tables, states, actions, prior)
        with np.errstate(divide="ignore"):
            log_belief = np.log(belief[-1])[None]
        return agent.policy(log_belief, len(actions), np.array([states[-1]]))[0]

    return at


# --- the exact rule is the exact posterior ----------------------------------------------


@pytest.mark.parametrize("noise", [0.05, 0.2])
@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_exact_rule_is_the_posterior_policy_at_every_history(noise, alpha):
    env, agent, tree = make("exact", noise=noise, alpha=alpha)
    truth = {}
    tree.exact(out=truth)
    at = policy_at(env, agent, TABLES, PRIOR)
    assert len(truth) == 1 + 8 + 64  # histories before rounds 0, 1 and 2
    for history, expected in truth.items():
        assert at(history) == pytest.approx(expected, abs=1e-10)


def test_exact_rule_is_a_mixture_tilted_by_the_values():
    """pi = sum_theta w(theta) pi^theta with w ∝ b exp(V^theta / alpha)."""
    env, agent, _ = make("exact")
    backups = [soft_backup(env, t, agent.alpha, "exact") for t in TYPES.values()]
    belief = np.array([0.4, 0.1, 0.3, 0.2])
    for t in range(env.n_rounds):
        for s in range(env.n_states):
            v = np.array([b.v[t, s] for b in backups])
            w = belief * np.exp((v - v.max()) / agent.alpha)
            w /= w.sum()
            expected = sum(w[k] * backups[k].policy[t, s] for k in range(4))
            got = agent.policy(np.log(belief)[None], t, np.array([s]))[0]
            assert got == pytest.approx(expected, abs=1e-12)


# --- one type: every rule is the backup against it --------------------------------------


@pytest.mark.parametrize("rule", RULES)
def test_with_one_type_the_policy_is_the_backup_against_it(rule):
    env, agent, _ = make(rule, types={"TFT": TFT}, prior=np.array([1.0]))
    method = "exact" if rule == "exact" else "variational"
    backup = soft_backup(env, TFT, agent.alpha, method)
    for t in range(env.n_rounds):
        got = agent.policy(np.zeros((env.n_states, 1)), t, np.arange(env.n_states))
        assert got == pytest.approx(backup.policy[t], abs=1e-12)


# --- the average rule against the best policy on the tree -------------------------------


def test_average_rule_overvalues_and_is_exact_in_the_last_round():
    """Q of the average rule assumes the type is revealed after the move, so it is
    never below the Q of the best policy, and equal when no round is left."""
    env, agent, tree = make("average")
    truth = {}
    tree.best(out=truth)
    last = env.n_rounds - 1
    for history, q_best in truth.items():
        states, actions = (START, *history[1::2]), history[0::2]
        belief = forward_filter(env, TABLES, states, actions, PRIOR)
        t = len(actions)
        q_average = belief[-1] @ agent.q[:, t, states[-1]]
        assert np.all(q_average >= q_best - 1e-12)
        if t == last:
            assert q_average == pytest.approx(q_best, abs=1e-12)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_no_rule_beats_the_best_policy_on_the_tree(rule, noise):
    types = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "GRIM": GRIM, "WSLS": WSLS}
    prior = np.full(5, 0.2)
    env = IteratedMatrixGame(PD, n_rounds=4, noise=noise)
    agent = TypeFilterAgent(env, types, alpha=0.5, rule=rule, prior=prior)
    tables = np.array(list(types.values()))
    tree = Tree(env, tables, prior, 0.5)

    at = policy_at(env, agent, tables, prior)
    best = tree.best()
    assert tree.soft_return(at) <= best + 1e-12
    # What exact inference expects, alpha log p(optimal), is never below it.
    assert 0.5 * np.log(tree.exact() @ prior) >= best - 1e-12


def test_exact_inference_expects_what_the_backups_say():
    """alpha log p(optimal) = alpha log sum_theta prior exp(V_0^theta(START) / alpha)."""
    env, agent, tree = make("exact")
    v = np.array(
        [soft_backup(env, t, agent.alpha, "exact").v[0, START] for t in TYPES.values()]
    )
    expected = agent.alpha * np.log(PRIOR @ np.exp(v / agent.alpha))
    assert agent.alpha * np.log(tree.exact() @ PRIOR) == pytest.approx(expected)


# --- playing ----------------------------------------------------------------------------


def play(env, agents, batch, seed):
    """Play one batch; returns the observations (T + 1, B, 2), the intended actions
    (T, B, 2) and the total rewards (B, 2)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed + 1, batch_size=batch)
    for agent in agents:
        agent.reset(batch)
    seen, acted, total, done = [obs], [], np.zeros((batch, 2)), False
    while not done:
        actions = np.stack(
            [agents[0].act(obs[:, 0], rng), agents[1].act(obs[:, 1], rng)], axis=1
        )
        obs, rewards, done, _ = env.step(actions)
        seen.append(obs)
        acted.append(actions)
        total += rewards
    return np.array(seen), np.array(acted), total


@pytest.mark.parametrize("seat", [0, 1])
def test_beliefs_in_play_are_the_filter_on_what_it_saw(seat):
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    agent = TypeFilterAgent(env, TYPES, alpha=0.7, rule="average", prior=PRIOR)
    agents = [agent, FixedAgent(TFT)] if seat == 0 else [FixedAgent(TFT), agent]
    seen, acted, _ = play(env, agents, batch=20, seed=0)
    for g in range(20):
        # The last observation comes after the last act, so the agent has not used it.
        expected = forward_filter(
            env, TABLES, seen[:-1, g, seat], acted[:-1, g, seat], PRIOR
        )[-1]
        assert agent.beliefs[g] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("name", ["ALLC", "ALLD", "TFT"])
def test_it_finds_out_who_it_is_playing(seat, name):
    env = IteratedMatrixGame(PD, n_rounds=40, noise=0.05)
    types = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "WSLS": WSLS}
    # The sample rule keeps mixing its own moves, which tells the types apart.
    agent = TypeFilterAgent(env, types, alpha=1.0, rule="sample")
    other = FixedAgent(types[name])
    play(env, [agent, other] if seat == 0 else [other, agent], batch=200, seed=1)
    assert agent.beliefs[:, list(types).index(name)].mean() > 0.9


@pytest.mark.parametrize("rule", RULES)
def test_sampled_return_with_one_type_matches_the_exact_one(rule):
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.1)
    agent = TypeFilterAgent(env, {"WSLS": WSLS}, alpha=0.7, rule=rule)
    method = "exact" if rule == "exact" else "variational"
    backup = soft_backup(env, WSLS, 0.7, method)
    expected = env.expected_returns(backup.policy, WSLS)
    _, _, total = play(env, [agent, FixedAgent(WSLS)], batch=20000, seed=2)
    sem = total.std(axis=0) / np.sqrt(len(total))
    assert np.all(np.abs(total.mean(axis=0) - expected) < 4 * sem)


def test_misuse_is_rejected():
    env = IteratedMatrixGame(PD, n_rounds=2, noise=0.1)
    with pytest.raises(ValueError, match="rule must be one of"):
        TypeFilterAgent(env, TYPES, alpha=1.0, rule="greedy")
    with pytest.raises(ValueError, match="at least one type"):
        TypeFilterAgent(env, {}, alpha=1.0, rule="exact")
    payoffs = PD.payoffs.copy()
    payoffs[1, 0, 0] = 5.0
    lopsided = MatrixGame(payoffs=payoffs, action_names=PD.action_names)
    with pytest.raises(ValueError, match="symmetric"):
        TypeFilterAgent(
            IteratedMatrixGame(lopsided, n_rounds=2), TYPES, alpha=1.0, rule="exact"
        )

    agent = TypeFilterAgent(env, TYPES, alpha=1.0, rule="exact")
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="call reset first"):
        agent.act(np.array([START]), rng)
    agent.reset(1)
    with pytest.raises(ValueError, match="must be START"):
        agent.act(np.array([1]), rng)
    agent.act(np.array([START]), rng)
    agent.act(np.array([1]), rng)
    with pytest.raises(RuntimeError, match="episodes are over"):
        agent.act(np.array([1]), rng)
