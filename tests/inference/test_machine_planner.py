"""The one model's exact solver against brute force, and the rule against familiar players."""

from itertools import product

import numpy as np
import pytest
import torch

from sdi.inference.machine_planner import MachinePlanner
from sdi.inference.machines import (
    Machines,
    answer_tables,
    named_rules,
    random_machines,
    reaction_rules,
)
from sdi.inference.round_game import RoundGame, coin_race, kind_actions, round_game
from sdi.training.experiment import make_env

NOISE = 0.05
PD = dict(R=2, S=-1, T=3, P=0)


def pd(noise: float = NOISE) -> RoundGame:
    env = make_env("prisoners_dilemma", payoffs=PD, n_rounds=20, noise=noise)
    return round_game(env)


def planner(machines: Machines, game: RoundGame | None = None, **settings):
    settings = {"alpha": 0.1, "hazard": 0.03, "depth": 2} | settings
    return MachinePlanner(game or pd(), machines, dtype=torch.float64, **settings)


def table(p: MachinePlanner, x: torch.Tensor) -> np.ndarray:
    """Numbers per state as ``[k, m]``, 0 for memories that cannot occur."""
    full = np.zeros(p.machines.kind.size)
    full[p.states] = x.numpy()
    return full.reshape(p.machines.kind.shape)


def brute_update(p: MachinePlanner, b: np.ndarray, x0: int, x1: int):
    """(P(x1 | b, x0), new belief) for a belief [k, m], by loops."""
    mach, game = p.machines, p.game
    new, chance = np.zeros_like(b), 0.0
    for k, m in zip(*np.nonzero(b), strict=True):
        heard = mach.after_us[k, m, x0]
        kind = mach.kind[k, heard if game.turns else m]
        c = kind * game.executed[0, x1] + (1 - kind) * game.executed[1, x1]
        new[k, mach.after_them[k, heard, x0, x1]] += b[k, m] * c
        chance += b[k, m] * c
    new = (1 - p.hazard) * new / chance
    new[np.arange(len(mach)), mach.start] += p.hazard * mach.prior
    return chance, new


def brute_value(
    p: MachinePlanner, b: np.ndarray, depth: int
) -> tuple[np.ndarray, float]:
    """Q and V by recursion on explicit beliefs."""
    if depth == 0:
        known = table(p, p.known_value)
        return np.zeros(2), float((b * known).sum())
    game, by_act = p.game, np.zeros(2)
    for x0, x1 in product((0, 1), repeat=2):
        chance, new = brute_update(p, b, x0, x1)
        paid = game.ours[x0, x1]
        if p.care:
            # the regard of the states that made x1
            joint = 0.0
            for k, m in zip(*np.nonzero(b), strict=True):
                heard = p.machines.after_us[k, m, x0] if game.turns else m
                kind = p.machines.kind[k, heard]
                c = kind * game.executed[0, x1] + (1 - kind) * game.executed[1, x1]
                joint += b[k, m] * c * p.machines.regard[k, m]
            paid = paid + p.care * game.theirs[x0, x1] * joint / chance
        by_act[x0] += chance * (paid + game.gamma * brute_value(p, new, depth - 1)[1])
    q = game.executed @ by_act
    return q, p.alpha * np.log(np.mean(np.exp((q - q.max()) / p.alpha))) + q.max()


@pytest.mark.parametrize("care", [0.0, 0.7])
@pytest.mark.parametrize("turns", [False, True])
@pytest.mark.parametrize("family", ["rules", "machines"])
def test_belief_and_plan_match_brute_force(family, turns, care):
    game = pd()
    game = RoundGame(game.executed, game.ours, game.theirs, 0.9, turns)
    machines = (
        reaction_rules(game, 6, seed=1)
        if family == "rules"
        else random_machines(6, seed=1, cells=3)
    )
    p = planner(machines, game, depth=3, care=care)
    b = p.start(1)
    slow = table(p, b[0])
    for x0, x1 in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 0)]:
        q, _ = brute_value(p, slow, 3)
        np.testing.assert_allclose(p.action_values(b)[0].numpy(), q, atol=1e-9)
        chance, slow = brute_update(p, slow, x0, x1)
        assert p.predict(b)[0, x0, x1].item() == pytest.approx(chance)
        b = p.update(b, np.array([x0]), np.array([x1]))
        np.testing.assert_allclose(table(p, b[0]), slow, atol=1e-12)


def test_cold_plan_is_the_best_of_all_policies():
    """With alpha near 0 the tree finds the best of all 32 rules for two rounds."""
    machines = random_machines(5, seed=3, cells=3)
    p = planner(machines, alpha=1e-4, hazard=0.0)
    game, best = p.game, np.full(2, -np.inf)
    known = table(p, p.known_value)
    prior = table(p, p.start(1)[0])
    for rule in product((0, 1), repeat=5):
        total = 0.0
        for x0, x1 in product((0, 1), repeat=2):
            c1, b1 = brute_update(p, prior, x0, x1)
            c1 *= game.executed[rule[0], x0]
            then = 0.0
            for y0, y1 in product((0, 1), repeat=2):
                c2, b2 = brute_update(p, b1, y0, y1)
                c2 *= game.executed[rule[1 + 2 * x0 + x1], y0]
                then += c2 * (game.ours[y0, y1] + game.gamma * (b2 * known).sum())
            total += c1 * (game.ours[x0, x1] + game.gamma * then)
        best[rule[0]] = max(best[rule[0]], total)
    q = p.action_values(p.start(1))[0].numpy()
    np.testing.assert_allclose(q, best, atol=2e-3)


def test_the_rule_contains_familiar_players():
    """Each named setting plays the strategy it is named after."""
    names = ["AllC", "AllD", "TFT", "STFT", "Grim", "Tit for two tats", "WSLS"]
    m = named_rules(pd(), names)
    rng = np.random.default_rng(0)
    for _ in range(20):
        us, them = rng.integers(2, size=(2, 8))
        cell, seen = m.start.copy(), []
        k = np.arange(len(names))
        for x0, x1 in zip(us, them, strict=True):
            seen.append(m.kind[k, cell].round())
            cell = m.after_them[k, m.after_us[k, cell, x0], x0, x1]
        kind = np.array(seen)
        unkind_before = np.cumsum(us) - us > 0
        last, last2 = np.r_[0, us[:-1]], np.r_[0, 0, us[:-2]]
        np.testing.assert_array_equal(kind[:, 0], 1)
        np.testing.assert_array_equal(kind[:, 1], 0)
        np.testing.assert_array_equal(kind[:, 2], 1 - last)
        np.testing.assert_array_equal(kind[1:, 3], (1 - last)[1:])
        np.testing.assert_array_equal(kind[:, 4], ~unkind_before)
        np.testing.assert_array_equal(kind[:, 5], 1 - last * last2)
        np.testing.assert_array_equal(kind[1:, 6], (us == them)[:-1])


def test_a_forgiven_defector_is_a_new_person():
    """After a long string of unkind acts, a few kind ones bring the belief back."""
    p = planner(reaction_rules(pd(0.025), 300, seed=0), pd(0.025), hazard=0.02)
    b = p.start(1)
    for x1 in [1] * 15:
        b = p.update(b, np.array([1]), np.array([x1]))
    assert p.predict(b)[0, 0, 0] < 0.2
    for _ in range(4):
        b = p.update(b, np.array([0]), np.array([0]))
    assert p.predict(b)[0, 0, 0] > 0.8


def test_kind_is_read_off_the_payoffs():
    stag = make_env("stag_hunt", payoffs=dict(R=4, S=0, T=3, P=2), n_rounds=5)
    np.testing.assert_array_equal(kind_actions(stag), [0, 1])


def test_coin_race_matches_played_games():
    """The chance of robbing a coin, against games played with the two behaviours."""
    from sdi.agents.coin_baselines import always_cooperate, always_defect

    env = make_env("coin_game", height=3, width=3, n_rounds=40, penalty=2, noise=0.1)
    table = coin_race(env, 0.1)
    rng = np.random.default_rng(0)
    acts = [always_cooperate(env), always_defect(env)]
    n = 4000
    for act in (0, 1):
        obs, done = env.reset(seed=rng, batch_size=n), False
        theirs = env.unpack(obs[:, 0])[3] == 1
        said, robbed = table[act, obs[:, 0]], np.full(n, np.nan)
        while not done:
            p = np.stack([acts[act][obs[:, 0]], acts[0][obs[:, 1]]], axis=1)
            moves = (rng.random((n, 2, 1)) > p.cumsum(-1)[..., :-1]).sum(-1)
            coin = env.unpack(obs[:, 0])[2]
            obs, _, done, _ = env.step(moves)
            now = env.unpack(obs[:, 0])
            over = np.isnan(robbed) & ((now[0] == coin) | (now[1] == coin))
            robbed[over] = (now[0] == coin)[over]
        use = theirs & ~np.isnan(robbed)
        assert robbed[use].mean() == pytest.approx(said[use].mean(), abs=0.03)


@pytest.mark.parametrize("rounds", [1, 2])
def test_answer_tables_predict_like_one_belief_per_situation(rounds):
    """Many drawn tables against exact Bayes: a grid over the chance of being kind in
    each situation, which only the rounds played from that situation inform."""
    game, rng = pd(0.1), np.random.default_rng(0)
    p = planner(answer_tables(40_000, 1, rounds=rounds), game, hazard=0.0, depth=1)
    grid = (np.arange(400) + 0.5) / 400
    belief, seen = p.start(1), {}
    history: tuple[int, ...] = ()
    for _ in range(12):
        row = seen.setdefault(history, np.ones_like(grid) / len(grid))
        said = grid * game.executed[0, 0] + (1 - grid) * game.executed[1, 0]
        chance = p.predict(belief)[0, 0, 0].item()
        assert chance == pytest.approx(row @ said, abs=0.03)
        x0, x1 = rng.integers(2), int(rng.random() > 0.8)
        row = row * (said if x1 == 0 else 1 - said)
        seen[history] = row / row.sum()
        belief = p.update(belief, np.array([x0]), np.array([x1]))
        history = (*history, 2 * int(x0) + x1)[-rounds:]


@pytest.mark.parametrize("rounds", [1, 2])
def test_answer_tables_need_not_reward_harm(rounds):
    tables = answer_tables(200, 0, rounds=rounds, neutral=False)
    cells = tables.kind.shape[1]
    kind = {m: tables.kind[:, m] for m in range(cells)}
    for m in range(1, cells):
        if (m - 1) % 4 < 2:  # we were kind last round; m + 2: the same, but we were not
            assert np.all(kind[m] >= kind[m + 2])
    drawn = answer_tables(200, 0, rounds=rounds)
    assert np.allclose(np.sort(drawn.kind), np.sort(tables.kind))
