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

from sdi.agents import ALLC, ALLD, FixedAgent, extortion, memory_one
from sdi.agents.bayesian_tom import BayesianReciprocator, SymmetricGameBeliefs
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator, behaviour_payoffs
from sdi.agents.coin_baselines import (
    CoinGrim,
    always_cooperate,
    always_defect,
    opportunist,
    tit_for_tat,
    uniform_random,
)
from sdi.agents.coin_planner import CoinPlannerAgent, read_behaviours
from sdi.agents.filter_backup import FilterBackupAgent
from sdi.agents.mixture_filter import MixtureFilterAgent
from sdi.agents.planner_agent import PlannerAgent
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.reactive_agent import STRENGTHS, CoinReactiveAgent, ReactiveAgent
from sdi.agents.state_agent import StateAgent
from sdi.agents.stress_opponents import QLearner, Switcher
from sdi.agents.table_filter import TableFilterAgent, pseudo_count_prior
from sdi.agents.tom_automata import MachineGameBeliefs, MachineReciprocatorType
from sdi.agents.tom_type import CoinReciprocatorType, ReciprocatorType
from sdi.agents.type_filter import TypeFilterAgent
from sdi.envs import CoinGame, Env, IteratedMatrixGame, MatrixGame
from sdi.evaluation.tournament import (
    Player,
    Tournament,
    fixed_player,
    format_table,
    tournament,
)
from sdi.inference.automaton_types import (
    automaton_types,
    learned_prior,
    machine_log_likelihoods,
    machines,
    size_prior,
)
from sdi.inference.history_planner import Planner, PlannerType
from sdi.inference.learner_types import TypeAgent, learner_type
from sdi.inference.maxent_types import (
    em_prior,
    game_log_likelihoods,
    game_log_likelihoods_soft,
)
from sdi.inference.maxent_types import grid as maxent_grid
from sdi.inference.opponent_types import (
    GrimType,
    OpponentType,
    StrangerType,
    TableType,
    UnknownTableType,
)
from sdi.training.experiment import load_run, make_env
from sdi.training.rollout import play

# Saved runs are named relative to the repository, as in sdi/training/README.md.
REPO = Path(__file__).resolve().parents[2]

# Builds one player: (its name, the game, the players built before it, its settings).
PlayerBuilder = Callable[..., Player]

COIN_BASELINES = {
    "always_cooperate": always_cooperate,
    "always_defect": always_defect,
    "uniform_random": uniform_random,
    # Ours, not the LOQA league's (sdi/agents/coin_baselines.py).
    "tit_for_tat": tit_for_tat,
    "generous_tit_for_tat": lambda game: tit_for_tat(game, generosity=1 / 3),
    "opportunist": opportunist,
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
    if strategy == "grim":
        return Player(name, lambda: CoinGrim(env), note="ours: never forgives")
    if strategy not in COIN_BASELINES:
        raise ValueError(f"{name}: unknown strategy {strategy}")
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
    strategies = _known_tables(name, others, knows)
    noise = max(game.noise, min_noise)

    def make() -> BayesianReciprocator:
        # SymmetricGameBeliefs is the paper's model in the donation game and our
        # extension elsewhere (see its docstring), so one class covers both.
        return BayesianReciprocator(
            SymmetricGameBeliefs(strategies, game=game.stage, noise=noise, prior=prior)
        )

    return Player(name, make, note=f"told its opponent may be {', '.join(knows)}")


def _known_tables(
    name: str, others: Mapping[str, Player], knows: list[str]
) -> dict[str, np.ndarray]:
    """The tables of the memory-1 players ``name`` is told about."""
    tables: dict[str, np.ndarray] = {}
    for other in knows:
        table = others[other].table if other in others else None
        if table is None or table.shape != (5, 2):
            raise ValueError(
                f"{name} knows {other}, which is not a memory-1 player listed before it"
            )
        tables[other] = table
    return tables


def type_filter_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    knows: list[str],
    alpha: float,
    rule: str,
    min_noise: float,
) -> Player:
    """Our agent that filters the opponent's type and plans on its belief
    (``sdi.agents.type_filter.TypeFilterAgent``), with a uniform prior.

    Like the ToM agent it is told a list of strategies its opponent might be, so the
    field should also have opponents that are not on it.

    Args:
        knows: names of the memory-1 players it reasons about. They must come before
            it in the config.
        alpha: temperature of its backups.
        rule: how it acts on its belief: ``exact``, ``sample`` or ``average``.
        min_noise: the error rate it assumes is the game's, but at least this. With a
            positive rate no opponent can contradict every type on its list.
    """
    game = _two_action_matrix_game(env, "type_filter")
    types = _known_tables(name, others, knows)
    assumed = IteratedMatrixGame(
        game.stage, game.n_rounds, noise=max(game.noise, min_noise)
    )
    return Player(
        name,
        lambda: TypeFilterAgent(assumed, types, alpha=alpha, rule=rule),
        note=f"told its opponent may be {', '.join(knows)}",
    )


def table_filter_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    alpha: float,
    rule: str,
    n_grid: int,
    min_noise: float,
    expects: list[float] | None = None,
    strength: float = 0.0,
) -> Player:
    """Our agent that learns the opponent's memory-1 table as it plays
    (``sdi.agents.table_filter.TableFilterAgent``). Unlike the ToM and type-filter
    agents it is not told who is in the field.

    Args:
        alpha: temperature of its backup.
        rule: the table it plans against: ``mean`` or ``sample``.
        n_grid: values each probability of the opponent's table can take.
        min_noise: the error rate it assumes is the game's, but at least this.
        expects: the strategy its prior leans towards, as ``memory_one``'s ``p``:
            the probability of cooperating ``[first round, after CC, CD, DC, DD]``.
            Left out, the prior is uniform.
        strength: how many imagined observations per situation ``expects`` is worth
            (``pseudo_count_prior``).
    """
    game = _two_action_matrix_game(env, "table_filter")
    if (expects is None) != (strength == 0):
        raise ValueError(f"{name}: give both expects and a positive strength, or none")
    assumed = IteratedMatrixGame(
        game.stage, game.n_rounds, noise=max(game.noise, min_noise)
    )
    prior = None
    note = "told nothing about its opponents"
    if expects is not None:
        grid = np.linspace(0.0, 1.0, n_grid)
        prior = pseudo_count_prior(grid, np.array(expects, dtype=float), strength)
        note = (
            f"starts out expecting p = {expects}, worth {strength:g} observations each"
        )
    return Player(
        name,
        lambda: TableFilterAgent(
            assumed, alpha=alpha, rule=rule, n_grid=n_grid, prior=prior
        ),
        note=note,
    )


def mixture_filter_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    alpha: float,
    min_noise: float,
    knows: list[str] | None = None,
    learners: list[str] | None = None,
    learner_prior: float | None = None,
    depth: int = 0,
) -> Player:
    """Our agent with one belief over fixed strategies and learners
    (``sdi.agents.mixture_filter.MixtureFilterAgent``). It covers both agents
    above: with ``knows`` only it is the type filter, with ``learners`` only it is
    told nothing about the field.

    Args:
        alpha: temperature of its backups.
        min_noise: the error rate it assumes is the game's, but at least this.
        knows: names of the memory-1 players on its list. They must come before it
            in the config.
        learners: the learners on its list, each ``none``, ``reactive`` or ``one``:
            how much of the last round the opponent is assumed to react to.
        learner_prior: prior probability that the opponent is none of ``knows``,
            shared equally by the learners; the rest is shared equally by ``knows``.
            Left out, every entry of the list starts equal. A learner that has seen
            nothing predicts a coin flip, so a large share makes the agent open as
            against a random opponent.
        depth: rounds it looks ahead on its belief; 0 is the ``average`` rule.
    """
    game = _two_action_matrix_game(env, "mixture_filter")
    types = _known_tables(name, others, knows or [])
    learners = list(learners or [])
    assumed = IteratedMatrixGame(
        game.stage, game.n_rounds, noise=max(game.noise, min_noise)
    )
    prior = None
    if learner_prior is not None:
        if not (types and learners and 0 < learner_prior < 1):
            raise ValueError(
                f"{name}: learner_prior needs knows, learners and a value in (0, 1)"
            )
        prior = np.concatenate(
            [
                np.full(len(types), (1 - learner_prior) / len(types)),
                np.full(len(learners), learner_prior / len(learners)),
            ]
        )
    told = f"told its opponent may be {', '.join(knows)}" if knows else "told nothing"
    if learners:
        told += f"; learners: {', '.join(learners)}"
    if learner_prior is not None:
        told += f" (prior {learner_prior:g})"
    return Player(
        name,
        lambda: MixtureFilterAgent(
            assumed, types, learners=learners, alpha=alpha, depth=depth, prior=prior
        ),
        note=f"{told}; looks {depth} ahead",
    )


def history_planner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    prior: float,
    min_noise: float,
    alpha: float,
    care: float,
    depth: int,
    knows: list[str] | None = None,
    level: int = 1,
    partner_priors: list[float] | None = None,
    stranger: float = 0.0,
    if_returned: bool = False,
    hazard: float = 0.0,
    plan_with: str = "tree",
    hazard_in_plan: bool = False,
    learn_from: list[str] | None = None,
    learn_partners: list[str] | None = None,
    n_games: int = 20,
    data_seed: int = 0,
    catch_all: list[float] | None = None,
    catch_all_mass: float = 0.05,
    pseudo_count: float = 0.0,
    unknown_table: float = 0.0,
    learners: list[dict] | None = None,
    learner_mass: float = 0.1,
    tail: float = 0.0,
    assumed_noise: float | None = None,
    centred: bool = False,
    grim: float = 0.0,
    soft_intended: bool = False,
    assumed_rounds: int | None = None,
    flat: bool = False,
    runs: int = 1,
    care_for_all: bool = False,
) -> Player:
    """Our planner that knows its opponent may be modelling it back
    (``sdi.inference.history_planner.Planner``).

    Args:
        prior, knows, min_noise: as ``bayesian_tom_player``; with the same values it has
            the ToM agent's own model of who it may face.
        alpha: temperature.
        care: weight on the partner's payoff if it is a reciprocator (or a copy of us):
            0 is selfish, 1 the ToM agent's goal.
        depth: rounds planned ahead.
        level: 1 lists ToM and the strategies. Level n also lists the planner of level
            n - 1. Everyone it cares about has an equal share of ``prior``.
        partner_priors: how much a ToM partner may trust others at the start, one ToM
            type per value. Left out, it is assumed to start from our own ``prior``.
        stranger: prior of ``StrangerType``, taken evenly from all the others; 0 leaves
            it out.
        if_returned: count the partner's payoff only when it cooperates.
        hazard: chance per round that the opponent changes type (``Planner``).
        plan_with: ``"tree"`` plans on the tree of histories (``Planner``);
            ``"backup"`` keeps its filter and plans with ``soft_backup`` against the
            filter's prediction (``FilterBackupAgent``; IPD only, no ``care``).
        hazard_in_plan: the plan's look-ahead also expects type changes (``Planner``).
        learn_from: earlier players to learn the prior over the types from, by EM
            (``maxent_types.em_prior``), in place of the weights above. Each plays
            ``n_games`` games against each of ``learn_partners`` (earlier players; a
            uniformly random player if left out), seed ``data_seed``. Every type keeps at
            least 0.1% of the prior, so none is ruled out. IPD only.
        pseudo_count: MAP-EM, as if each type had also been seen in this many games
            (``em_prior``).
        unknown_table: prior of ``UnknownTableType`` (any memory-1 strategy, learned
            from counts that fade with rho = 1 - hazard), taken evenly from the others;
            0 leaves it out.
        learners: opponents that learn during the game (``sdi.inference.learner_types``),
            one type per entry: ``{rule: q, lr, gamma, epsilon, q0}`` or ``{rule: model,
            gamma, alpha}``. They share ``learner_mass`` of the prior, with no care. IPD
            only.
        grim: prior of ``GrimType`` (cooperates until we defect once, then never
            again), taken evenly from all the others; 0 leaves it out. The one type for
            which a defection cannot be undone. IPD only.
        tail: the tree's last round stands for this many more rounds (``plan``).
        runs: more than 1: an opponent that arrives mid-game has a clean memory, and
            the filter keeps this many runs (``Planner``). Needs ``hazard``.
        care_for_all: ``care`` is the weight on the payoff of every type, not only of
            the reciprocators. Meant for use with ``if_returned``: the planner then
            values the payoff of whoever cooperates, whatever it is. IPD only.
        soft_intended: Coin Game only: action errors count once in the filter
            (``Planner``).
        flat: every type starts equally likely, whatever ``prior`` and the other shares
            say: a prior that nothing was chosen for. IPD only.
        assumed_rounds: how long it thinks the game is (to test an agent that does not
            know when the game ends); left out, the game's own length. IPD only.
        assumed_noise: the error rate it assumes, whatever the game's is (to test a
            wrong assumption); left out, ``max(game's, min_noise)``. IPD only.
        centred: MAP-EM's pseudo-games are shared out as the hand-set weights say
            (``em_prior``'s ``centre``), not equally. IPD only.
        catch_all: if given, add VM's max-ent types (``maxent_types.grid``), one per point
            of ``catch_all`` ^ 4, sharing ``catch_all_mass`` of the prior, with no care.
            With ``learn_from`` EM sets their share too. IPD only.
    """
    if plan_with not in ("tree", "backup"):
        raise ValueError(f"{name}: plan_with must be 'tree' or 'backup'")
    if isinstance(env, CoinGame):
        if knows or level != 1 or plan_with != "tree":
            raise ValueError(
                f"{name}: in the Coin Game, no knows, level 1 and the tree only"
            )
        return _coin_planner_player(
            name,
            env,
            prior=prior,
            min_noise=min_noise,
            alpha=alpha,
            care=care,
            depth=depth,
            partner_priors=partner_priors,
            stranger=stranger,
            if_returned=if_returned,
            hazard=hazard,
            hazard_in_plan=hazard_in_plan,
            others=others,
            learn_from=learn_from,
            learn_partners=learn_partners,
            n_games=n_games,
            data_seed=data_seed,
            pseudo_count=pseudo_count,
            unknown_table=unknown_table,
            tail=tail,
            soft_intended=soft_intended,
            runs=runs,
        )
    game = _two_action_matrix_game(env, "history_planner")
    if level < 1:
        raise ValueError(f"{name}: level must be at least 1, got {level}")
    strategies = _known_tables(name, others, knows or [])
    noise = max(game.noise, min_noise) if assumed_noise is None else assumed_noise
    assumed = IteratedMatrixGame(game.stage, assumed_rounds or game.n_rounds, noise)

    if not 0.0 <= stranger < 1.0:
        raise ValueError(f"{name}: stranger must be in [0, 1), got {stranger}")

    def make_planner(level: int) -> Planner:
        friends: list[OpponentType] = [
            ReciprocatorType(
                assumed,
                SymmetricGameBeliefs(
                    strategies, game=game.stage, noise=noise, prior=trust
                ),
            )
            for trust in partner_priors or [prior]
        ]
        if level > 1:
            friends.append(PlannerType(assumed, make_planner(level - 1)))
        n, k = len(friends), len(strategies)
        types = [*friends, *(TableType(assumed, t) for t in strategies.values())]
        weights = [prior / n] * n + [(1 - prior) / k] * k
        if stranger > 0:
            types.append(StrangerType(assumed))
            weights = [(1 - stranger) * w for w in weights] + [stranger]
        if unknown_table > 0:
            types.append(UnknownTableType(assumed, forget=1 - hazard))
            weights = [(1 - unknown_table) * w for w in weights] + [unknown_table]
        if grim > 0:
            types.append(GrimType(assumed))
            weights = [(1 - grim) * w for w in weights] + [grim]
        if learners:
            extra = [learner_type(assumed, **dict(entry)) for entry in learners]
            types += extra
            weights = [(1 - learner_mass) * w for w in weights]
            weights += [learner_mass / len(extra)] * len(extra)
        if catch_all:
            extra = maxent_grid(assumed, catch_all)
            types += extra
            weights = [(1 - catch_all_mass) * w for w in weights]
            weights += [catch_all_mass / len(extra)] * len(extra)
        if flat:
            weights = [1 / len(types)] * len(types)
        if learn_from:
            weights = _learned_prior(
                types,
                assumed,
                others,
                learn_from,
                learn_partners,
                n_games,
                data_seed,
                pseudo_count,
                centre=np.array(weights) if centred else None,
            )
        return Planner(
            assumed,
            types,
            prior=np.array(weights),
            care=np.array(
                [care] * n + [care if care_for_all else 0.0] * (len(types) - n)
            ),
            alpha=alpha,
            depth=depth,
            if_returned=if_returned,
            hazard=hazard,
            hazard_in_plan=hazard_in_plan,
            tail=tail,
            runs=runs,
        )

    return Player(
        name,
        lambda: (
            PlannerAgent(make_planner(level))
            if plan_with == "tree"
            else FilterBackupAgent(make_planner(level))
        ),
        note=f"told its opponent may be a reciprocator or {', '.join(knows or [])}",
    )


def _coin_planner_player(
    name: str,
    env: CoinGame,
    *,
    prior: float,
    min_noise: float,
    alpha: float,
    care: float,
    depth: int,
    partner_priors: list[float] | None,
    stranger: float,
    if_returned: bool,
    hazard: float,
    hazard_in_plan: bool,
    others: Mapping[str, Player],
    learn_from: list[str] | None,
    learn_partners: list[str] | None,
    n_games: int,
    data_seed: int,
    pseudo_count: float,
    unknown_table: float,
    tail: float = 0.0,
    soft_intended: bool = False,
    runs: int = 1,
) -> Player:
    """The planner on the Coin Game, through its two behaviours (``CoinPlannerAgent``).
    Its types are the coin reciprocator, one per value of ``partner_priors``, Always
    Cooperate and Always Defect, and optionally the stranger. ``learn_from`` and the
    rest learn the prior by EM as in the IPD, from recorded board games read as
    evidence about the behaviours (``read_behaviours``, ``game_log_likelihoods_soft``).
    """
    noise = max(env.noise, min_noise)
    payoffs = behaviour_payoffs(env)
    behaviours = MatrixGame(
        payoffs=np.stack([payoffs, payoffs.T]), action_names=("cooperate", "defect")
    )
    assumed = IteratedMatrixGame(behaviours, env.n_rounds, noise)
    friends: list[OpponentType] = [
        CoinReciprocatorType(assumed, payoffs, trust)
        for trust in partner_priors or [prior]
    ]
    types = [*friends, TableType(assumed, ALLC), TableType(assumed, ALLD)]
    n = len(friends)
    weights = [prior / n] * n + [(1 - prior) / 2] * 2
    if stranger > 0:
        types.append(StrangerType(assumed))
        weights = [(1 - stranger) * w for w in weights] + [stranger]
    if unknown_table > 0:
        types.append(UnknownTableType(assumed, forget=1 - hazard))
        weights = [(1 - unknown_table) * w for w in weights] + [unknown_table]
    if learn_from:
        rng = np.random.default_rng(data_seed)
        if learn_partners:
            makers = [others[p].make for p in learn_partners]
        else:
            makers = [lambda: FixedAgent(uniform_random(env))]
        observations = np.concatenate(
            [
                play(env, [make(), others[p].make()], n_games, rng).obs[:, :, 0]
                for p in learn_from
                for make in makers
            ]
        )
        states, evidence = read_behaviours(env, noise, observations)
        w, _ = em_prior(
            game_log_likelihoods_soft(types, states, evidence),
            pseudo_count=pseudo_count,
        )
        w = np.maximum(w, 1e-3)
        weights = list(w / w.sum())

    def make() -> CoinPlannerAgent:
        planner = Planner(
            assumed,
            types,
            prior=np.array(weights),
            care=np.array([care] * n + [0.0] * (len(types) - n)),
            alpha=alpha,
            depth=depth,
            if_returned=if_returned,
            hazard=hazard,
            hazard_in_plan=hazard_in_plan,
            tail=tail,
            soft_intended=soft_intended,
            runs=runs,
        )
        return CoinPlannerAgent(env, planner, noise=noise)

    return Player(
        name,
        make,
        note="plans on Always Cooperate / Always Defect; told its opponent may be a "
        "reciprocator or one of them",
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


def reactive_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    alpha: float,
    hazard: float,
    min_noise: float,
    weights: list[float] | None = None,
    strength: float | None = None,
) -> Player:
    """Our second design (``sdi.agents.reactive_agent.ReactiveAgent``): learns how the
    opponent answers the last round, with changepoints. Told nothing about the field.

    Args:
        alpha: temperature.
        hazard: chance per round that the opponent changes.
        min_noise: the error rate it assumes is the game's, but at least this.
        weights: prior over its archetypes (reciprocal, nice, nasty, unknown); equal
            if left out.
        strength: how sure each sharp archetype (reciprocal, nice, nasty) is of its
            table, in moves seen; ``STRENGTHS`` if left out.
    """
    strengths = None
    if strength is not None:
        strengths = {**STRENGTHS, "reciprocal": strength, "nice": strength}
        strengths["nasty"] = strength
    if isinstance(env, CoinGame):
        noise = max(env.noise, min_noise)
        payoffs = behaviour_payoffs(env)
        stage = MatrixGame(
            payoffs=np.stack([payoffs, payoffs.T]), action_names=("cooperate", "defect")
        )
        behaviours = IteratedMatrixGame(stage, env.n_rounds, noise)
        return Player(
            name,
            lambda: CoinReactiveAgent(
                env,
                behaviours,
                noise=noise,
                alpha=alpha,
                hazard=hazard,
                weights=weights,
                strengths=strengths,
            ),
            note=f"told nothing; learns how behaviours answer, hazard {hazard:g}",
        )
    game = _two_action_matrix_game(env, "reactive")
    assumed = IteratedMatrixGame(
        game.stage, game.n_rounds, noise=max(game.noise, min_noise)
    )
    return Player(
        name,
        lambda: ReactiveAgent(
            assumed, alpha=alpha, hazard=hazard, weights=weights, strengths=strengths
        ),
        note=f"told nothing; learns a memory-1 table, hazard {hazard:g}",
    )


def switcher_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    first: str,
    then: str,
    at: int,
    fresh: bool = False,
) -> Player:
    """Plays the player named ``first`` for ``at`` rounds, then the one named ``then``
    (``sdi.agents.stress_opponents.Switcher``). Both must come earlier in the config.
    With ``fresh`` the second one has not watched the game before it takes over."""
    for other in (first, then):
        if other not in others:
            raise ValueError(f"{name}: no earlier player named {other}")
    a, b = others[first], others[then]
    return Player(
        name,
        lambda: Switcher(a.make(), b.make(), at, fresh),
        note=f"{first} for {at} rounds, then {then}",
    )


def q_learner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    lr: float,
    gamma: float,
    epsilon: float,
    q0: float,
) -> Player:
    """Learns during the game by tabular Q-learning on the last round
    (``sdi.agents.stress_opponents.QLearner``)."""
    game = _two_action_matrix_game(env, "q_learner")
    return Player(
        name,
        lambda: QLearner(game, lr=lr, gamma=gamma, epsilon=epsilon, q0=q0),
        note=f"Q-learning in the game, lr {lr:g}, gamma {gamma:g}",
    )


def shaper_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    run: str,
    method: str,
) -> Player:
    """A policy of the learning game (``sdi/inference/learning_game.py``), saved by
    ``scripts/train_shapers.py``: one per method and action-error rate."""
    game = _two_action_matrix_game(env, "shaper")
    path = REPO / run / f"{method}_noise{game.noise}.npz"
    if not path.exists():
        raise ValueError(f"{name}: no {path}. Run scripts/train_shapers.py first.")
    with np.load(path) as saved:
        pi, next_state = saved["pi"], saved["next_state"]
    return Player(
        name,
        lambda: StateAgent(pi, next_state),
        note=f"shaper, {method}, in {run}",
        states=pi,
    )


def _recorded_states(
    game: IteratedMatrixGame,
    others: Mapping[str, Player],
    players: list[str],
    partners: list[str] | None,
    n_games: int,
    seed: int,
) -> np.ndarray:
    """States from the partner's side (seat 0) of games where each of ``players`` (seat
    1) meets each partner, ``START`` first; the last round's outcome is not recorded."""
    rng = np.random.default_rng(seed)
    if partners:
        makers = [others[p].make for p in partners]
    else:
        table = np.full((game.n_states, game.n_actions), 1 / game.n_actions)
        makers = [lambda: FixedAgent(table)]
    return np.concatenate(
        [
            play(game, [make(), others[p].make()], n_games, rng).obs[:, :, 0]
            for p in players
            for make in makers
        ]
    )


def _learned_prior(
    types: list,
    game: IteratedMatrixGame,
    others: Mapping[str, Player],
    players: list[str],
    partners: list[str] | None,
    n_games: int,
    seed: int,
    pseudo_count: float = 0.0,
    floor: float = 1e-3,
    centre: np.ndarray | None = None,
) -> list[float]:
    """The prior over ``types`` that best explains recorded games of ``players``, by EM,
    with at least ``floor`` on every type."""
    states = _recorded_states(game, others, players, partners, n_games, seed)
    w, _ = em_prior(
        game_log_likelihoods(types, states), pseudo_count=pseudo_count, centre=centre
    )
    w = np.maximum(w, floor)
    return list(w / w.sum())


def maxent_planner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    values: list[float],
    min_noise: float,
    alpha: float,
    depth: int,
    forget: float = 0.9,
    learn_from: list[str] | None = None,
    n_games: int = 20,
    data_seed: int = 0,
    hazard: float = 0.0,
) -> Player:
    """Our history planner on max-ent opponent types (``sdi.inference.maxent_types``),
    VM's idea: one type per point of the grid ``values`` ^ 4, selfish (no care).

    Args:
        values: the weights each feature may take.
        learn_from: earlier memory-1 players to learn the prior from by EM: each plays
            ``n_games`` games against a uniformly random player (seed ``data_seed``), and
            EM fits the weights of the grid's types to them. Left out, the prior is
            uniform over the grid.
        min_noise, alpha, depth, hazard: as ``history_planner_player``.
        forget: rho of the types' reputation memory.
    """
    game = _two_action_matrix_game(env, "maxent_planner")
    noise = max(game.noise, min_noise)
    assumed = IteratedMatrixGame(game.stage, game.n_rounds, noise)
    types = maxent_grid(assumed, values, forget=forget)
    prior = np.full(len(types), 1 / len(types))
    if learn_from:
        _known_tables(name, others, learn_from)  # memory-1 players only, as documented
        states = _recorded_states(assumed, others, learn_from, None, n_games, data_seed)
        prior, _ = em_prior(game_log_likelihoods(types, states))
        prior = np.clip(prior, 1e-6, None)  # keep every type possible
        prior /= prior.sum()

    def make() -> PlannerAgent:
        return PlannerAgent(
            Planner(
                assumed,
                types,
                prior=prior,
                care=np.zeros(len(types)),
                alpha=alpha,
                depth=depth,
                hazard=hazard,
            )
        )

    told = (
        f"learned its prior from {', '.join(learn_from)}"
        if learn_from
        else "flat prior"
    )
    return Player(name, make, note=f"max-ent types, {told}")


def automaton_planner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    max_nodes: int,
    min_noise: float,
    alpha: float,
    depth: int,
    decay: float = 0.5,
    hazard: float = 0.0,
    hazard_in_plan: bool = False,
    stranger: float = 0.0,
    prior: float = 0.0,
    partner_priors: list[float] | None = None,
    knows: list[str] | None = None,
    care: float = 0.0,
    if_returned: bool = False,
    learn_from: list[str] | None = None,
    learn_partners: list[str] | None = None,
    n_games: int = 20,
    data_seed: int = 0,
    pseudo_games: float = 0.0,
    keep: int | None = None,
    tom_machines: str | None = None,
    tom_nodes: int = 2,
) -> Player:
    """Our history planner on generated types: every automaton of up to ``max_nodes``
    nodes (``sdi.inference.automaton_types``), in place of a list of named strategies.

    Args:
        max_nodes: 2 gives 26 behaviours, 3 gives 1054.
        decay: the hand-set prior over the machines is by size (``size_prior``).
        min_noise, alpha, depth, hazard, hazard_in_plan, stranger, if_returned: as
            ``history_planner_player``.
        prior, partner_priors, knows, care: with ``prior`` > 0, ToM reciprocators join
            the machines, one per value of ``partner_priors``, sharing ``prior``; they
            are the only types cared about. A reciprocator still reasons about the
            named strategies ``knows``: that list is inside its own model, not ours.
        learn_from, learn_partners, n_games, data_seed: learn the prior from recorded
            games by EM, as ``history_planner_player``. The games are data: no type is
            made from them.
        pseudo_games: MAP-EM, as if this many more games had been seen, shared out as
            the hand-set prior says (``em_prior``'s ``centre``).
        keep: after the prior is set, keep only this many machines, the likeliest.
            The tree visits every type at every node, so thousands are slow.
        tom_machines: if given, the reciprocators reason about the machines of up to
            ``tom_nodes`` nodes in place of ``knows``
            (``sdi.agents.tom_automata``), so no named strategy is left anywhere in
            the model. ``"flat"`` gives every machine an equal share, as the named
            strategies have; ``"size"`` shares by ``size_prior``.
    """
    game = _two_action_matrix_game(env, "automaton_planner")
    noise = max(game.noise, min_noise)
    assumed = IteratedMatrixGame(game.stage, game.n_rounds, noise)
    friends: list[OpponentType] = []
    if tom_machines not in (None, "flat", "size"):
        raise ValueError(f"{name}: tom_machines must be 'flat' or 'size'")
    if prior > 0 and tom_machines:
        outs, nexts = machines(tom_nodes)
        friends = [
            MachineReciprocatorType(
                assumed,
                MachineGameBeliefs(
                    outs,
                    nexts,
                    game=game.stage,
                    noise=noise,
                    prior=trust,
                    weights=size_prior(outs, decay) if tom_machines == "size" else None,
                ),
            )
            for trust in partner_priors or [prior]
        ]
    elif prior > 0:
        strategies = _known_tables(name, others, knows or [])
        friends = [
            ReciprocatorType(
                assumed,
                SymmetricGameBeliefs(
                    strategies, game=game.stage, noise=noise, prior=trust
                ),
            )
            for trust in partner_priors or [prior]
        ]
    found = automaton_types(assumed, max_nodes)
    n = len(friends)
    weights = np.concatenate(
        [
            np.full(n, prior / max(n, 1)),
            (1 - prior) * size_prior([k.out for k in found]),
        ]
    )
    extra: list[OpponentType] = []
    if stranger > 0:
        extra = [StrangerType(assumed)]
        weights = np.append((1 - stranger) * weights, stranger)
    if learn_from:
        states = _recorded_states(
            assumed, others, learn_from, learn_partners, n_games, data_seed
        )
        log_likelihoods = np.hstack(
            [
                game_log_likelihoods(friends, states),
                machine_log_likelihoods(found, states),
                game_log_likelihoods(extra, states),
            ]
        )
        weights = learned_prior(log_likelihoods, weights, pseudo_games)
        weights = np.maximum(weights, 0.01 / len(weights))
    if keep is not None and keep < len(found):
        of_machines = weights[n : n + len(found)]
        best = np.sort(np.argsort(of_machines)[::-1][:keep])
        found = [found[i] for i in best]
        weights = np.concatenate(
            [weights[:n], of_machines[best], weights[n + len(of_machines) :]]
        )
    weights = weights / weights.sum()
    types = [*friends, *found, *extra]

    def make() -> PlannerAgent:
        return PlannerAgent(
            Planner(
                assumed,
                types,
                prior=weights,
                care=np.array([care] * n + [0.0] * (len(types) - n)),
                alpha=alpha,
                depth=depth,
                if_returned=if_returned,
                hazard=hazard,
                hazard_in_plan=hazard_in_plan,
            )
        )

    told = "learned prior" if learn_from else "prior by size"
    with_tom = " and ToM reciprocators" if friends else ""
    if friends and tom_machines:
        with_tom += " that reason about machines"
    return Player(
        name,
        make,
        note=f"{len(found)} automata of up to {max_nodes} nodes{with_tom}, {told}",
    )


def learner_player(
    name: str, env: Env, others: Mapping[str, Player], *, rule: str, **settings
) -> Player:
    """An opponent that learns during the game, played from a learner type
    (``sdi.inference.learner_types.learner_type``): ``rule`` "q", "model" (learns how
    its partner answers and soft-plans against it) or "pg", with that type's settings."""
    game = _two_action_matrix_game(env, "learner")
    kind = learner_type(game, rule, **settings)
    return Player(
        name, lambda: TypeAgent(kind), note=f"learns during the game ({rule})"
    )


PLAYER_KINDS: dict[str, PlayerBuilder] = {
    "memory_one": memory_one_player,
    "extortion": extortion_player,
    "coin_baseline": coin_baseline_player,
    "bayesian_tom": bayesian_tom_player,
    "type_filter": type_filter_player,
    "table_filter": table_filter_player,
    "history_planner": history_planner_player,
    "maxent_planner": maxent_planner_player,
    "automaton_planner": automaton_planner_player,
    "learner": learner_player,
    "mixture_filter": mixture_filter_player,
    "trained": trained_player,
    "reactive": reactive_player,
    "switcher": switcher_player,
    "q_learner": q_learner_player,
    "shaper": shaper_player,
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
        results[noise] = tournament(env, players, seed=seed, n_games=config["n_games"])
    return results


def report(results: Mapping[float, Tournament]) -> str:
    """The tables of ``run`` as text."""
    return "\n\n".join(
        f"action-error rate {noise}\n{format_table(result)}"
        for noise, result in results.items()
    )
