"""Building a tournament's players, and the tournament itself, from a config.

A config (see ``configs/tournament_ipd.yaml``) has:

- ``env``: the game, for ``sdi.training.experiment.make_env``, without its ``noise``.
- ``noise``: the action-error rates. One table is made per rate, because errors change
  the ranking: tit for tat does well without them and badly with them, since one
  mistake starts a feud.
- ``n_games``: episodes per sampled match.
- ``players``: name to settings. ``kind`` picks a builder from ``PLAYER_KINDS`` and the
  other settings are that builder's.

To enter a new agent (AdAlign, LOQA, our own), write a builder that returns a
``Player`` and add it to ``PLAYER_KINDS``. Nothing else changes. Agents that
``sdi.training`` trained enter with ``kind: trained`` and their saved run.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch

from sdi.agents import extortion, memory_one
from sdi.agents.bayesian_tom import BayesianReciprocator, SymmetricGameBeliefs
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.coin_baselines import always_cooperate, always_defect, uniform_random
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
)
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import CoinGame, Env, IteratedMatrixGame
from sdi.evaluation.seeds import with_seed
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


def maxent_reputation_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    alpha: float,
    kappa: float,
    grid: Mapping[str, list[float]],
    rho: float = 1.0,
    aspiration: float = 0.0,
    noise: float | None = None,
    prior: str | None = None,
    loo_prior: str | None = None,
    loo_opponents: list[str] | None = None,
) -> Player:
    """The max-ent reputation agent (``sdi.agents.maxent_reputation``).

    It plans exactly over a grid of opponent types, so the game must be short (the
    planner refuses large ones). One planner is built per prior and shared by the
    agents the player makes.

    Args:
        alpha, kappa: temperature and trust in the opponent model (0 expectation, 1 exact).
        grid: values of each feature weight; the types are their product.
        rho, aspiration: reputation forgetting rate and WSLS aspiration.
        noise: the error rate it assumes; ``None`` means the game's.
        prior: an EM prior saved by ``save_prior``, relative to the repository, or
            ``None`` for the uniform prior.
        loo_prior: leave-one-out priors, a path with ``{opponent}`` in it (as
            ``prior_loo_{opponent}.npz`` of ``scripts/maxent_em.py``): the prior fitted
            on the EM games without the games against that opponent. Needs ``loo_opponents``.
        loo_opponents: the opponents the EM data contains. Against each of them the
            player uses their leave-one-out prior, so it never plays on a prior fitted
            on its opponent's own games. Against every other opponent (players that are
            not in the EM data) it uses ``prior``, the prior fitted on all the data,
            which is already out of sample for them.
    """
    game = _two_action_matrix_game(env, "maxent_reputation")
    if not np.array_equal(game.stage.payoffs[1], game.stage.payoffs[0].T):
        raise ValueError(f"{name}: maxent_reputation needs a symmetric game")
    if (loo_prior is None) != (loo_opponents is None):
        raise ValueError(f"{name}: loo_prior and loo_opponents go together")
    if loo_prior is not None and prior is None:
        raise ValueError(f"{name}: loo_prior needs the full prior for other opponents")

    def locate(spec: str | None) -> str | None:
        if spec is None:
            return None
        path = REPO / spec
        if not path.exists():
            raise ValueError(f"{name}: prior {spec} does not exist")
        return str(path)

    # A path per opponent that has its own prior; checked now, not at the first match.
    loo_paths = {
        opponent: locate(loo_prior.replace("{opponent}", opponent))
        for opponent in (loo_opponents or [])
    }
    planners: dict[str | None, MaxEntReputationPlanner] = {}

    def planner_for(path: str | None) -> MaxEntReputationPlanner:
        if path not in planners:  # built on first use: most tables never need all
            config = MaxEntReputationConfig(
                alpha=alpha,
                kappa=kappa,
                grid=grid,
                rho=rho,
                aspiration=aspiration,
                noise=noise,
                prior=path,
            )
            planners[path] = MaxEntReputationPlanner(game, config)
        return planners[path]

    full = locate(prior)
    note = f"kappa {kappa}, " + (f"prior {prior}" if prior else "uniform prior")
    if loo_paths:
        note += f", leave-one-out against {', '.join(loo_paths)}"

    def make_against(opponent: str) -> MaxEntReputationAgent:
        return MaxEntReputationAgent(planner_for(loo_paths.get(opponent, full)))

    return Player(
        name,
        lambda: MaxEntReputationAgent(planner_for(full)),
        note=note,
        make_against=make_against,
    )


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


PLAYER_KINDS: dict[str, PlayerBuilder] = {
    "memory_one": memory_one_player,
    "extortion": extortion_player,
    "coin_baseline": coin_baseline_player,
    "bayesian_tom": bayesian_tom_player,
    "trained": trained_player,
    "maxent_reputation": maxent_reputation_player,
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
    config = with_seed(config, seed)  # {seed} in a path, such as a prior or a run
    results = {}
    for noise in config["noise"]:
        env = make_env(**config["env"], noise=noise)
        players = make_players(env, config["players"])
        results[noise] = tournament(env, players, seed=seed, n_games=config["n_games"])
    return results


def report(results: Mapping[float, Tournament]) -> str:
    """The tables of ``run`` as text."""
    return "\n\n".join(
        f"action-error rate {noise}\n{format_table(result)}"
        for noise, result in results.items()
    )
