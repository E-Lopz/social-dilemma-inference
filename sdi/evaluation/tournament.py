"""Round-robin tournaments: every player against every other, and against a copy of itself.

The method is Axelrod's (1980, "Effective choice in the Prisoner's Dilemma", J. Conflict
Resolution 24). The result is a table: row = player, column = opponent, cell = the row
player's average payoff per round. LOQA and Advantage Alignment report this table for
the Coin Game and call it a league.

How to read one:

- the average of a row is how the player does against this field. It depends on who was
  invited, so a report should say who the field is;
- the diagonal is a player against a copy of itself: can it cooperate with its own kind?
- a low value in a row shows who exploits that player; a high value in a column shows
  that the column's player is easy to exploit.

Exact before approximate: a pair of fixed policies in a ``FiniteEnv`` is scored with
``expected_returns``, with no sampling. Every other pair is played with
``sdi.training.rollout.play``.
"""

import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from sdi.agents import FixedAgent
from sdi.agents.policy_agent import Agent
from sdi.envs import Env, FiniteEnv
from sdi.training.rollout import play


@dataclass(frozen=True)
class Player:
    """One entry of a tournament.

    This is all the tournament needs from an agent, so any agent of the shared
    interface (``sdi.agents.policy_agent.Agent``) can enter, learned or fixed.

    Attributes:
        name: unique in a tournament; also seeds the player's matches.
        make: returns a new agent. It is called once per seat, because an agent keeps
            its own side of the episodes, so a player needs two agents to meet itself.
        table: for a fixed policy, its table ``pi[obs, action]``. Two players with
            tables are scored exactly.
        note: anything a reader of the table should know, such as which opponents the
            agent was told about.
        make_against: optional, for a player that depends on who it faces (it gets the
            opponent's name and returns a new agent). Used in place of ``make`` in
            sampled matches. Its table, if any, must not depend on the opponent.
    """

    name: str
    make: Callable[[], Agent]
    table: np.ndarray | None = None
    note: str = ""
    make_against: Callable[[str], Agent] | None = None

    def agent(self, opponent: str) -> Agent:
        """A new agent to play the player called ``opponent``."""
        if self.make_against is None:
            return self.make()
        return self.make_against(opponent)


def fixed_player(name: str, table: np.ndarray, note: str = "") -> Player:
    """A player that plays a fixed policy table, with ``FixedAgent``."""
    return Player(name, lambda: FixedAgent(table), table, note)


@dataclass(frozen=True)
class Tournament:
    """The table of a tournament. All arrays are ``[row player, column player]``.

    Attributes:
        names: the players, in the order of both axes.
        payoffs: the row player's average payoff per round against the column player.
        sem: standard error of each payoff, 0 where it is exact.
        exact: whether the payoff is exact (two fixed policies) or sampled.
        notes: each player's ``note``, by name, for those that have one.
    """

    names: tuple[str, ...]
    payoffs: np.ndarray
    sem: np.ndarray
    exact: np.ndarray
    notes: dict[str, str]

    @property
    def averages(self) -> np.ndarray:
        """Each player's average payoff against the field, itself included (as Axelrod)."""
        return self.payoffs.mean(axis=1)


def match_seed(seed: int, first: str, second: str) -> np.random.SeedSequence:
    """The seed of one match, from the tournament's seed and the two names.

    A match's random numbers then do not depend on who else plays, so adding or
    removing a player leaves every other cell of the table unchanged.
    """
    return np.random.SeedSequence(
        [seed, zlib.crc32(first.encode()), zlib.crc32(second.encode())]
    )


def _sampled_match(
    env: Env, first: Player, second: Player, n_games: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of each seat's payoff per round, over ``n_games``."""
    agents = [first.agent(second.name), second.agent(first.name)]
    rewards = play(env, agents, n_games, rng).rewards
    per_game = rewards.mean(axis=1)  # [game, seat]
    if first is second:
        # Both seats are the same player, so each game gives one number: their mean.
        # (The two seats of a game are correlated, so they are not 2 * n_games samples.)
        per_game = per_game.mean(axis=1, keepdims=True).repeat(2, axis=1)
    return per_game.mean(axis=0), per_game.std(axis=0, ddof=1) / np.sqrt(n_games)


def tournament(
    env: Env, players: Sequence[Player], *, seed: int, n_games: int
) -> Tournament:
    """Play every pair of players, including each player against a copy of itself.

    Each pair plays once, the earlier player of ``players`` in seat 0, and the match
    fills both of its cells. This assumes a symmetric game, where a player's payoff
    does not depend on its seat; all our games are.

    Args:
        env: the game. Its execution noise is the tournament's action-error rate.
        players: the field.
        seed: seeds every sampled match, through ``match_seed``.
        n_games: episodes per sampled match.
    """
    names = tuple(player.name for player in players)
    if len(set(names)) != len(names):
        raise ValueError(f"player names must be unique, got {names}")
    if n_games < 2:
        raise ValueError(f"need at least 2 games for a standard error, got {n_games}")

    n = len(players)
    payoffs, sem = np.zeros((n, n)), np.zeros((n, n))
    exact = np.zeros((n, n), dtype=bool)
    for i, first in enumerate(players):
        for j, second in enumerate(players[i:], start=i):
            if (
                isinstance(env, FiniteEnv)
                and first.table is not None
                and second.table is not None
            ):
                returns = env.expected_returns(first.table, second.table)
                mean, error = returns / env.n_rounds, np.zeros(2)
                if i == j:
                    mean = np.full(2, mean.mean())
                exact[i, j] = exact[j, i] = True
            else:
                rng = np.random.default_rng(match_seed(seed, first.name, second.name))
                mean, error = _sampled_match(env, first, second, n_games, rng)
            payoffs[i, j], payoffs[j, i] = mean
            sem[i, j], sem[j, i] = error
    notes = {player.name: player.note for player in players if player.note}
    return Tournament(names, payoffs, sem, exact, notes)


def format_table(result: Tournament) -> str:
    """The table as text: one row per player, its payoff against each opponent, and
    its average against the field."""
    width = max(8, *(len(name) + 2 for name in result.names))
    lines = [
        " " * width
        + "".join(f"{name:>{width}}" for name in result.names)
        + f"{'average':>{width}}"
    ]
    for name, row, average in zip(
        result.names, result.payoffs, result.averages, strict=True
    ):
        # Rounded first and + 0.0, so that a tiny negative number prints as 0.00.
        numbers = [round(float(x), 2) + 0.0 for x in (*row, average)]
        cells = "".join(f"{x:>{width}.2f}" for x in numbers)
        lines.append(f"{name:<{width}}{cells}")
    if result.exact.all():
        lines.append("all payoffs are exact")
    else:
        lines.append(
            f"largest standard error of a sampled payoff: {result.sem.max():.3f}; "
            "payoffs between two fixed strategies are exact"
        )
    lines.extend(f"{name}: {note}" for name, note in result.notes.items())
    return "\n".join(lines)
