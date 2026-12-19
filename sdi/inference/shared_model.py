"""One description of the world, and the two ways of solving it.

A config such as ``configs/shared_model.yaml`` says what we assume about a game:

    types      who the opponent may be, and how likely each is      p(k)
    hazard     how often it becomes someone else                    p(k' | k)
    care       whose payoff we count besides our own                r_k(x0, x1)
    alpha      how strongly we prefer the better move, as a share of the gap between the
               game's best and worst payoff

That fixes the graphical model and the objective, so it fixes the best policy. What is
left is how to compute it:

    ``SharedModel.agent(env)``   exact: Bayes' rule, and a soft Bellman backup on a tree of
                                 the next ``depth`` rounds
    ``SharedModel.world(env)``   sampled: games drawn from the same model, for
                                 ``sdi.training.learned_planner`` to learn from

Both are built from the same ``Planner`` object, so they cannot drift apart: the belief
that labels a training game is the belief the exact agent would hold in it.

What still differs is the solver, not the question. The exact agent looks ``depth``
rounds ahead and the network to the end of the game. In the Coin Game the exact agent
also chooses between two behaviours, and the network among the four moves.

The names of the types mean the same in every game; each game has its own version:

    tom               the Bayesian Reciprocator (Kleiman-Weiner et al. 2025)
    always_cooperate, always_defect, tit_for_tat
    coin_stranger     cooperates with an unknown probability, whatever we do
    reactive_stranger some unknown memory-1 strategy: it answers what we do

In the Coin Game "cooperate" is the behaviour Always Cooperate and "what we did" is what
we last showed (``coin_planner.shown_state``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from sdi.agents import ALLC, ALLD, memory_one
from sdi.agents.bayesian_tom import SymmetricGameBeliefs
from sdi.agents.bayesian_tom_coin import behaviour_payoffs
from sdi.agents.coin_planner import CoinPlannerAgent
from sdi.agents.planner_agent import PlannerAgent
from sdi.agents.tom_type import CoinReciprocatorType, ReciprocatorType
from sdi.envs import CoinGame, Env, IteratedMatrixGame, MatrixGame
from sdi.inference.behaviour_world import BehaviourWorld
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_types import (
    OpponentType,
    StrangerType,
    TableType,
    UnknownTableType,
)
from sdi.inference.type_world import TypeWorld

TABLES = {
    "always_cooperate": ALLC,
    "always_defect": ALLD,
    "tit_for_tat": memory_one(1, 1, 0, 1, 0),
}
TYPE_NAMES = ("tom", *TABLES, "coin_stranger", "reactive_stranger")


@dataclass(frozen=True)
class SharedModel:
    """What we assume about the opponent, and what we want (module docstring).

    Attributes:
        types: prior of each type, names from ``TYPE_NAMES``. Must sum to 1.
        hazard: chance per round that the opponent becomes a fresh draw from the prior.
        alpha: temperature as a share of the game's payoff range (``temperature``). A
            plain number would mean something else in every game.
        min_noise: the error rate assumed is the game's, but at least this.
        care: weight on the partner's payoff by type; types left out have 0.
        if_returned: count the partner's payoff only while it cooperates.
        trust: the reciprocator's own prior that its partner is a reciprocator.
    """

    types: Mapping[str, float]
    hazard: float
    alpha: float
    min_noise: float
    care: Mapping[str, float] = field(default_factory=dict)
    if_returned: bool = True
    trust: float = 0.5

    def __post_init__(self) -> None:
        unknown = (set(self.types) | set(self.care)) - set(TYPE_NAMES)
        if unknown:
            raise ValueError(f"unknown types {sorted(unknown)}; have {TYPE_NAMES}")
        if set(self.care) - set(self.types):
            raise ValueError("care names a type that is not in the model")
        prior = np.array(list(self.types.values()), dtype=float)
        if np.any(prior <= 0) or not np.isclose(prior.sum(), 1.0):
            raise ValueError(f"the prior must be positive and sum to 1, got {prior}")
        if not self.alpha > 0:
            raise ValueError("alpha must be positive")
        if not self.min_noise > 0:
            raise ValueError("min_noise must be positive: a slip is never impossible")

    @classmethod
    def load(cls, path: Path) -> "SharedModel":
        """The model in a YAML file whose keys are this class's attributes."""
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def temperature(self, env: Env) -> float:
        """The temperature in this game's payoffs: ``alpha (max u - min u)``, with u our
        payoff of one round. In the Coin Game a round is a step of the two behaviours."""
        game = self.assumed(env)
        if isinstance(game, CoinGame):
            payoffs = behaviour_payoffs(game)
        else:
            payoffs = game.stage.payoffs[0]
        return float(self.alpha * (payoffs.max() - payoffs.min()))

    def assumed(self, env: Env) -> IteratedMatrixGame | CoinGame:
        """``env`` with the error rate the model assumes."""
        if isinstance(env, CoinGame):
            return CoinGame(
                env.height,
                env.width,
                env.n_rounds,
                env.penalty,
                max(env.noise, self.min_noise),
            )
        if isinstance(env, IteratedMatrixGame) and env.n_actions == 2:
            return IteratedMatrixGame(
                env.stage, env.n_rounds, max(env.noise, self.min_noise)
            )
        raise ValueError(
            "the shared model is for two-action matrix games and the Coin Game"
        )

    def planner(self, env: Env, *, depth: int) -> Planner:
        """The model as a ``Planner``: its filter is exact, its plan ``depth`` deep. For
        the Coin Game it is on the matrix game of the two behaviours."""
        game = self.assumed(env)
        if isinstance(game, CoinGame):
            payoffs = behaviour_payoffs(game)
            stage = MatrixGame(
                payoffs=np.stack([payoffs, payoffs.T]),
                action_names=("cooperate", "defect"),
            )
            rounds = IteratedMatrixGame(stage, game.n_rounds, game.noise)
            tom = CoinReciprocatorType(rounds, payoffs, self.trust)
        else:
            rounds = game
            listed = {n: t for n, t in TABLES.items() if n in self.types}
            tom = None
            if "tom" in self.types:
                beliefs = SymmetricGameBeliefs(
                    listed, game=game.stage, noise=game.noise, prior=self.trust
                )
                tom = ReciprocatorType(rounds, beliefs)

        def build(name: str) -> OpponentType:
            if name == "tom":
                assert tom is not None
                return tom
            if name == "coin_stranger":
                return StrangerType(rounds)
            if name == "reactive_stranger":
                return UnknownTableType(rounds, forget=1 - self.hazard)
            return TableType(rounds, TABLES[name])

        return Planner(
            rounds,
            [build(name) for name in self.types],
            prior=np.array(list(self.types.values()), dtype=float),
            care=np.array([float(self.care.get(name, 0.0)) for name in self.types]),
            alpha=self.temperature(env),
            depth=depth,
            if_returned=self.if_returned,
            hazard=self.hazard,
            hazard_in_plan=True,
        )

    def agent(self, env: Env, *, depth: int) -> PlannerAgent | CoinPlannerAgent:
        """The exact agent."""
        planner = self.planner(env, depth=depth)
        game = self.assumed(env)
        if isinstance(game, CoinGame):
            return CoinPlannerAgent(game, planner, noise=game.noise, keep_shown=True)
        return PlannerAgent(planner)

    def world(self, env: Env, *, depth: int = 1) -> TypeWorld | BehaviourWorld:
        """The sampler of training games. ``depth`` only matters if its planner is also
        asked to play."""
        agent = self.agent(env, depth=depth)
        if isinstance(agent, CoinPlannerAgent):
            return BehaviourWorld(agent.game, agent)
        return TypeWorld(agent.planner)
