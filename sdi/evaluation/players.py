"""Building a tournament's players, and the tournament itself, from a config.

A config (see ``configs/tournament_ipd.yaml``) has:

- ``env``: the game, for ``sdi.training.experiment.make_env``, without its ``noise``.
- ``noise``: the action-error rates. One table is made per rate, because errors change
  the ranking: tit for tat does well without them and badly with them, since one
  mistake starts a feud.
- ``n_games``: episodes per sampled match.
- ``learning_games`` and ``n_learners``: the same for matches with a player that learns
  during them (``tournament``). Only needed if the field has one.
- ``players``: name to settings. ``kind`` picks a builder from ``PLAYER_KINDS`` and the
  other settings are that builder's.

To enter a new agent (AdAlign, LOQA, our own), write a builder that returns a
``Player`` and add it to ``PLAYER_KINDS``. Nothing else changes. Agents that
``sdi.training`` trained enter with ``kind: trained`` and their saved run. Agents that
learn during their matches enter with ``kind: match_learner``.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch

from sdi.agents import extortion, memory_one
from sdi.agents.bayesian_tom import BayesianReciprocator, SymmetricGameBeliefs
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.coin_baselines import always_cooperate, always_defect, uniform_random
from sdi.agents.match_learners import QLearner, Reinforce
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import CoinGame, Env, FiniteEnv, IteratedMatrixGame
from sdi.evaluation.tournament import (
    Player,
    Tournament,
    fixed_player,
    format_table,
    tournament,
)
from sdi.training.experiment import load_run, make_env

# Saved runs are named relative to the repository, as in sdi/training/README.md.
REPO = Path(__file__).resolve().parents[2]

# Builds one player: (its name, the game, the players built before it, its settings).
PlayerBuilder = Callable[..., Player]

COIN_BASELINES = {
    "always_cooperate": always_cooperate,
    "always_defect": always_defect,
    "uniform_random": uniform_random,
}

MATCH_LEARNERS = {"q_learning": QLearner, "reinforce": Reinforce}


def _two_action_matrix_game(env: Env, kind: str) -> IteratedMatrixGame:
    if not isinstance(env, IteratedMatrixGame) or env.n_actions != 2:
        raise ValueError(f"{kind} players need a two-action iterated matrix game")
    return env


def memory_one_player(
    name: str, env: Env, others: Mapping[str, Player], *, p: list[float]
) -> Player:
    """A memory-1 strategy: ``p`` is the probability of cooperating
    ``[first round, after CC, CD, DC, DD]``, as ``sdi.agents.fixed.memory_one``."""
    _two_action_matrix_game(env, "memory_one")
    return fixed_player(name, memory_one(*p))


def extortion_player(
    name: str, env: Env, others: Mapping[str, Player], *, chi: float
) -> Player:
    """Zero-determinant extortion for the game's own payoffs
    (``sdi.agents.fixed.extortion``); the game must be a Prisoner's Dilemma."""
    game = _two_action_matrix_game(env, "extortion")
    (R, S), (T, P) = game.stage.payoffs[0]
    return fixed_player(name, extortion(R=R, S=S, T=T, P=P, chi=chi))


def coin_baseline_player(
    name: str, env: Env, others: Mapping[str, Player], *, strategy: str
) -> Player:
    """One of the LOQA league's hand-coded players (``sdi.agents.coin_baselines``)."""
    if not isinstance(env, CoinGame):
        raise ValueError("coin_baseline players need the Coin Game")
    return fixed_player(name, COIN_BASELINES[strategy](env))


def bayesian_tom_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    prior: float,
    knows: list[str] | None = None,
    min_noise: float | None = None,
) -> Player:
    """The Bayesian Reciprocator (Kleiman-Weiner et al. 2025; ``docs/bayesian_tom.md``).

    In a matrix game it is told a list of strategies its opponent might be. The other
    players are not told this, so the field should also have opponents that are not on
    its list; the player's note says which are on it.

    Args:
        prior: prior probability that a player is a reciprocator.
        knows: matrix games only: names of the memory-1 players it reasons about.
            They must come before it in the config.
        min_noise: the error rate the agent assumes is the game's, but at least this.
            Its model needs a positive rate, so this is what it assumes in a game
            without errors. Required in a matrix game; in the Coin Game it may be left
            out, and then the game itself must have errors.

    In the Coin Game the agent has its own fixed types (``CoinGameReciprocator``).
    """
    if isinstance(env, CoinGame):
        if knows is not None:
            raise ValueError("knows is for matrix games only")
        coin_noise = env.noise if min_noise is None else max(env.noise, min_noise)
        if coin_noise <= 0:  # say it here, not at the first match
            raise ValueError(
                f"{name}: the noise it assumes must be positive; give it a positive "
                "min_noise to play a game without errors"
            )
        return Player(
            name, lambda: CoinGameReciprocator(env, prior=prior, noise=coin_noise)
        )

    game = _two_action_matrix_game(env, "bayesian_tom")
    if not knows or min_noise is None:
        raise ValueError("in a matrix game, bayesian_tom needs knows and min_noise")
    strategies: dict[str, np.ndarray] = {}
    for other in knows:
        table = others[other].table if other in others else None
        if table is None or table.shape != (5, 2):
            raise ValueError(
                f"{name} knows {other}, which is not a memory-1 player listed before it"
            )
        strategies[other] = table
    noise = max(game.noise, min_noise)

    def make() -> BayesianReciprocator:
        # SymmetricGameBeliefs is the paper's model in the donation game and our
        # extension elsewhere (see its docstring), so one class covers both.
        return BayesianReciprocator(
            SymmetricGameBeliefs(strategies, game=game.stage, noise=noise, prior=prior)
        )

    return Player(name, make, note=f"told its opponent may be {', '.join(knows)}")


def _rules(env: Env) -> tuple:
    """What makes two games the same, apart from their action errors."""
    if isinstance(env, IteratedMatrixGame):
        return ("matrix game", env.stage.payoffs.tolist(), env.n_rounds)
    if isinstance(env, CoinGame):
        return ("coin game", env.height, env.width, env.n_rounds, env.penalty)
    raise ValueError(f"trained players can't enter a {type(env).__name__} yet")


def trained_player(
    name: str, env: Env, others: Mapping[str, Player], *, run: str, policy: int = 0
) -> Player:
    """A policy that ``sdi.training`` trained, from the folder of its saved run.

    The run must have trained on this game. Only its action errors may differ, so the
    same agent can enter every table, and its note says which errors it trained with.
    A tabular policy is a fixed table, so its matches against other fixed players are
    exact. A GRU policy is sampled.

    Args:
        run: the run's folder, relative to the repository, such as
            ``outputs/adalign_tabular/adalign_tabular_donation_game/seed0``.
        policy: which of the run's policies plays: 0 or 1 after two learners, and 0
            after self-play.
    """
    folder = REPO / run
    # A run saves its final policies at the end, so a run still training has none.
    if not (folder / "policy0.pt").exists():
        raise ValueError(
            f"{name}: {run} has no final policy. Train it first, with the script and "
            "config that its folder names (see sdi/training/README.md)."
        )
    saved = load_run(folder)
    if _rules(saved.env) != _rules(env):
        raise ValueError(f"{name}: {run} trained on another game")
    if not 0 <= policy < len(saved.policies):
        raise ValueError(
            f"{name}: {run} has policies 0 to {len(saved.policies) - 1}, not {policy}"
        )
    network = saved.policies[policy]
    errors = saved.env.noise
    trained = f"with action-error rate {errors}" if errors else "without action errors"
    note = f"trained {trained}, in {run}"
    if saved.networks == "tabular":
        # A tabular policy only sees the current observation: its table is pi[obs, a].
        obs = torch.as_tensor(saved.encode(np.arange(saved.env.n_states)))
        with torch.no_grad():
            logits, _ = network(obs[:, None])
        table = logits[:, 0].double().softmax(dim=-1).numpy()
        return fixed_player(name, table, note)
    return Player(name, lambda: PolicyAgent(network, saved.encode), note=note)


def match_learner_player(
    name: str, env: Env, others: Mapping[str, Player], *, algorithm: str, **settings
) -> Player:
    """An agent that learns during its matches (``sdi.agents.match_learners``).

    Args:
        algorithm: ``q_learning`` or ``reinforce``.
        settings: that algorithm's own, such as its learning rate.
    """
    if not isinstance(env, FiniteEnv):
        raise ValueError("match_learner players need a game with finitely many states")
    if algorithm not in MATCH_LEARNERS:
        raise ValueError(
            f"{name}: unknown algorithm {algorithm}; have {list(MATCH_LEARNERS)}"
        )
    learner, size = MATCH_LEARNERS[algorithm], (env.n_states, env.n_actions)
    return Player(
        name,
        lambda: learner(*size, **settings),
        note="learns during its matches, from nothing against each opponent",
    )


PLAYER_KINDS: dict[str, PlayerBuilder] = {
    "memory_one": memory_one_player,
    "extortion": extortion_player,
    "coin_baseline": coin_baseline_player,
    "bayesian_tom": bayesian_tom_player,
    "trained": trained_player,
    "match_learner": match_learner_player,
}


def make_players(env: Env, config: Mapping[str, Mapping]) -> list[Player]:
    """The players that a config's ``players`` section describes, in its order."""
    players: dict[str, Player] = {}
    for name, settings in config.items():
        settings = dict(settings)
        kind = settings.pop("kind")
        if kind not in PLAYER_KINDS:
            raise ValueError(f"{name}: unknown kind {kind}; have {list(PLAYER_KINDS)}")
        players[name] = PLAYER_KINDS[kind](name, env, players, **settings)
    return list(players.values())


def run(config: dict, seed: int) -> dict[float, Tournament]:
    """One tournament per error rate of the config, by error rate.

    The players are built again for each rate, since some depend on the game's noise.
    Every rate uses the same seed.
    """
    results = {}
    for noise in config["noise"]:
        env = make_env(**config["env"], noise=noise)
        players = make_players(env, config["players"])
        results[noise] = tournament(
            env,
            players,
            seed=seed,
            n_games=config["n_games"],
            learning_games=config.get("learning_games"),
            n_learners=config.get("n_learners"),
        )
    return results


def report(results: Mapping[float, Tournament]) -> str:
    """The tables of ``run`` as text."""
    return "\n\n".join(
        f"action-error rate {noise}\n{format_table(result)}"
        for noise, result in results.items()
    )
