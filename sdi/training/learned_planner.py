"""Training the learned filter and planner (``sdi.agents.learned_planner``) on samples
of the graphical model (``sdi.inference.type_world``).

Two losses, one per message of the model.

**Forward message, the filter.** In a sampled game the type k_t is known. The belief head
q(k | h_t) is trained as a classifier of it, with the cross-entropy

    L_filter = E_{h_t, k_t} [ -log q(k_t | h_t) ]
             = E_{h_t} [ KL( p(k | h_t) || q(k | h_t) ) ] + const.

The constant is the entropy of the true posterior, which does not depend on q. So the
loss is smallest exactly at q = p(k | h_t): the classifier *is* the filter, with the sum
of Bayes' rule replaced by one pass of a network (amortised inference). It is the
forward KL, so no ELBO is needed; that is possible because we can sample (k, h) jointly.
The expectation is over the histories the training games visit, so the filter is only
trained where the behaviour policy goes.

**The same without the label.** A real opponent does not tell its type, but everybody sees
its moves. The move head m(x | h_t) is trained on the opponent's next executed move x_t,

    L_move = E[ -log m(x_t | h_t) ],    smallest at  p(x | h_t) = sum_k b_t(k) p(x | h_t, k),

the filter's own prediction. So it needs the belief only as far as types would act
differently next: two types that play the same from here on are not told apart, and need
not be.

**Backward message, the planner.** The exact backup (``history_planner.plan``) is

    Q(h, a) = E[ r + gamma V(h') | h, a ],    V(h) = alpha log mean_a exp(Q(h, a) / alpha),

a fixed point Q = L Q of the soft Bellman operator L. Fitted Q iteration replaces the
expectation by sampled games and the table by a regression onto a target computed with
a frozen copy of the network (``target``):

    y_t = r_t + gamma [ V(h_{t+1}) + lambda c_{t+1} (y_{t+1} - Q(h_{t+1}, a_{t+1})) ]
    L_Q = E[ (Q(h_t, a_t) - y_t)^2 ]

lambda = 0 is the one-step target r + gamma V(h'), the sampled operator itself. A larger
lambda looks further along the sampled game before it trusts the network, which a game
of 49 rounds needs to learn in reasonable time: where the game went on with move
a_{t+1}, the network's Q(h_{t+1}, a_{t+1}) is replaced by what was then observed,
y_{t+1}. How far to trust that is c, and there are two rules (``targets``):

- ``"tree"``: c = pi(a_{t+1} | h_{t+1}), the tree backup (Precup et al. 2000; Sutton and
  Barto 2018, Sec. 7.5). V is an average over moves with weights pi, so swapping one
  move's Q for its sample with that same weight keeps the true Q a fixed point whoever
  chose the move (an exploring move, an older policy in the replay), with no importance
  weights. The trace is long where
  the policy is sure and short where it is not.
- ``"sampled"``: c = 1 for a move of the policy and 0 for an exploring one (Watkins'
  cut), with y_{t+1} - alpha log(A pi(a_{t+1} | h_{t+1})) in place of y_{t+1}, the soft
  value estimated from the one move played (soft actor-critic, Haarnoja et al. 2018,
  arXiv:1801.01290, Eq. 3). It is only right for moves drawn from the *current* pi. With
  replayed games and a sharp policy (alpha small against the gaps in Q, many near-ties)
  a move the current policy finds unlikely gets a large bonus, and learning fails: on
  the Coin Game it did, on the IPD it did not (``docs/learned_planner.md``).

The reward r_t is ``plan``'s with the type known (``TypeWorld``), so E[r | h, a] is the
reward ``plan`` backs up, and with gamma = 1 the fixed point is ``plan``'s Q on the whole
game. The tests check that on a game short enough to enumerate.
"""

from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor

from sdi.agents.learned_planner import BeliefQNetwork, soft_policy


class World(Protocol):
    """A sampler of games against hidden opponent types: ``TypeWorld`` for the matrix
    games, ``sdi.inference.board_world.BoardWorld`` for the Coin Game."""

    env: Any
    n_types: int
    n_inputs: int
    kind: np.ndarray
    theirs: np.ndarray
    foreseen: np.ndarray

    def reset(self, batch_size: int, rng: np.random.Generator) -> np.ndarray: ...

    def encode(self, state: np.ndarray) -> np.ndarray: ...

    def belief(self) -> np.ndarray: ...

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class LearnedPlannerConfig:
    """Settings of one training run.

    Attributes:
        alpha: temperature, as the planner's.
        gamma: discount. 1 plans to the end of the game; 0 is one round ahead.
        lam: lambda of the targets (module docstring).
        targets: ``"tree"`` or ``"sampled"``, how far a target trusts the sampled game
            (module docstring).
        epsilon: share of moves drawn uniformly instead of from the policy, in training
            games. They show the network what happens off its own path.
        filter_weight: weight of the filter loss. 0 leaves the belief head untrained
            and the GRU to the Q loss alone.
        move_weight: weight of the loss on the opponent's next move. 0 leaves the output
            out of the network.
        value_unit: unit of the Q loss. ``"alpha"`` measures values in temperatures,
            ((Q - y) / alpha)^2: a difference of one alpha in Q changes the odds of two
            moves by a factor e, whatever the game pays. So one ``q_weight`` does for
            every game. ``"payoff"`` is the plain squared error, whose size follows the
            game's payoffs.
        q_weight: weight of the Q loss. 0 trains the filter only, on uniform play.
        iterations, batch_size: rounds of sampling, and games sampled in each.
        updates: gradient steps per round of sampling, each on ``batch_size`` games
            drawn from the last ``replay`` rounds. Sampling is the slow part (the types
            are simulated in numpy), so each game is used about ``updates`` times.
            Games played by a slightly older policy bias the lambda targets a little;
            1 and 1 is the unbiased setting.
        replay: rounds of sampling kept.
        lr: Adam's step size.
        target_every: gradient steps between copies of the network into the target.
        hidden, memory: the network's (``BeliefQNetwork``).
    """

    alpha: float = 0.1
    gamma: float = 1.0
    lam: float = 0.8
    targets: str = "tree"
    epsilon: float = 0.1
    filter_weight: float = 1.0
    move_weight: float = 0.0
    q_weight: float = 1.0
    value_unit: str = "payoff"
    iterations: int = 3000
    batch_size: int = 256
    updates: int = 1
    replay: int = 1
    lr: float = 1e-3
    target_every: int = 25
    hidden: int = 64
    memory: str = "gru"

    def __post_init__(self) -> None:
        if self.value_unit not in ("payoff", "alpha"):
            raise ValueError(
                f"value_unit must be payoff or alpha, got {self.value_unit}"
            )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Games:
    """A batch of sampled games. T rounds, K types.

    Attributes:
        inputs: the encoded observation before round t, shape (B, T, D).
        actions: our intended moves, (B, T).
        explored: whether the move was an exploring one, (B, T).
        goal: the reward the planner maximises, (B, T).
        own: our own payoff, (B, T).
        kinds: the true type in round t, (B, T).
        exact: the exact belief before round t, (B, T, K).
        log_belief: the network's belief before round t, (B, T, K).
        theirs: the opponent's executed move in round t, (B, T).
        foreseen: the exact prediction of it before round t, (B, T, X).
    """

    inputs: Tensor
    actions: Tensor
    explored: Tensor
    goal: Tensor
    own: Tensor
    kinds: Tensor
    exact: Tensor
    log_belief: Tensor
    theirs: Tensor
    foreseen: Tensor


def sample_games(
    world: World,
    network: BeliefQNetwork | None,
    batch_size: int,
    rng: np.random.Generator,
    *,
    alpha: float,
    epsilon: float,
    exact_play: bool = False,
    agent: Any = None,
) -> Games:
    """Play ``batch_size`` games in ``world``.

    Our moves come from ``network``'s soft policy, mixed with ``epsilon`` of uniform
    play; with no network they are uniform. With ``exact_play`` they are the world's
    own planner's (slow: it grows a tree every round), and with ``agent`` they are that
    agent's (shared interface, it is given the world's states as observations): both
    for reference scores. The network's belief is recorded either way.
    """
    n_actions, rounds = world.env.n_actions, world.env.n_rounds
    device = (
        torch.device("cpu") if network is None else next(network.parameters()).device
    )
    state = world.reset(batch_size, rng)
    if agent is not None:
        agent.reset(batch_size)
    memory = None
    rows: list[tuple] = []
    for t in range(rounds):
        exact, kinds = world.belief(), world.kind.copy()
        log_belief = np.full_like(exact, -np.log(world.n_types))
        policy = np.full((batch_size, n_actions), 1 / n_actions)
        if network is not None:
            with torch.no_grad():
                now = torch.as_tensor(
                    world.encode(state), dtype=torch.float32, device=device
                )[:, None]
                lb, q, memory = network(now, t, memory)
            log_belief = lb[:, 0].cpu().numpy()
            policy = soft_policy(q[:, 0].double(), alpha).cpu().numpy()
        if exact_play:
            policy = world.planner.policy(world.memory, state)  # ty: ignore[missing-attribute]
        explored = rng.random(batch_size) < epsilon
        draws = rng.random((batch_size, 1))
        actions = (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
        if agent is not None:
            actions = agent.act(state, rng)
        actions = np.where(explored, rng.integers(n_actions, size=batch_size), actions)
        before = world.encode(state)
        state, goal, own = world.step(actions)
        row = (before, actions, explored, goal, own, kinds, exact, log_belief)
        rows.append((*row, world.theirs, world.foreseen))
    cols = [np.stack(c, axis=1) for c in zip(*rows, strict=True)]
    kinds = [torch.float32, None, None, torch.float32, torch.float32, None]
    kinds += [torch.float32, torch.float32, None, torch.float32]
    return Games(
        *(
            torch.as_tensor(c, dtype=d, device=device)
            for c, d in zip(cols, kinds, strict=True)
        )
    )


def soft_value(q: Tensor, alpha: float) -> Tensor:
    """``alpha log mean_a exp(Q / alpha)`` over the last axis."""
    return alpha * (torch.logsumexp(q / alpha, dim=-1) - np.log(q.shape[-1]))


def q_targets(
    q: Tensor,
    actions: Tensor,
    explored: Tensor,
    rewards: Tensor,
    *,
    alpha: float,
    gamma: float,
    lam: float,
    targets: str = "tree",
) -> Tensor:
    """``y[b, t]`` of the module docstring, from the target network's ``q[b, t, a]``.

    The value after the last round is 0. ``explored`` is only used by ``"sampled"``.
    """
    if targets not in ("tree", "sampled"):
        raise ValueError(f"targets must be 'tree' or 'sampled', got {targets!r}")
    v = soft_value(q, alpha)
    taken = q.gather(-1, actions[..., None])[..., 0]
    log_pi = (q / alpha).log_softmax(dim=-1).gather(-1, actions[..., None])[..., 0]
    surprise = alpha * (log_pi + np.log(q.shape[-1]))  # alpha log(A pi(a_t | h_t))
    rounds = q.shape[1]
    y = torch.empty_like(rewards)
    y[:, -1] = rewards[:, -1]
    for t in range(rounds - 2, -1, -1):
        if targets == "tree":
            ahead = v[:, t + 1] + lam * log_pi[:, t + 1].exp() * (
                y[:, t + 1] - taken[:, t + 1]
            )
        else:
            g = y[:, t + 1] - surprise[:, t + 1]
            trust = torch.where(explored[:, t + 1], 0.0, lam)
            ahead = (1 - trust) * v[:, t + 1] + trust * g
        y[:, t] = rewards[:, t] + gamma * ahead
    return y


def losses(
    network: BeliefQNetwork,
    target: BeliefQNetwork,
    games: Games,
    config: LearnedPlannerConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    """The filter, next-move and Q losses on a batch of games (module docstring). The
    next-move loss is 0 for a network without that output."""
    z, _ = network.read(games.inputs)
    log_belief, q = network.belief(z).log_softmax(dim=-1), network.q(z)
    move_loss = torch.zeros((), device=q.device)
    if network.move is not None:
        log_move = network.next_move(z)
        move_loss = -log_move.gather(-1, games.theirs[..., None]).mean()
    filter_loss = -log_belief.gather(-1, games.kinds[..., None]).mean()
    with torch.no_grad():
        _, q_target, _ = target(games.inputs)
        y = q_targets(
            q_target,
            games.actions,
            games.explored,
            games.goal,
            alpha=config.alpha,
            gamma=config.gamma,
            lam=config.lam,
            targets=config.targets,
        )
    q_taken = q.gather(-1, games.actions[..., None])[..., 0]
    error = (q_taken - y) ** 2
    if config.value_unit == "alpha":
        error = error / config.alpha**2
    return filter_loss, move_loss, error.mean()


def filter_error(games: Games) -> Tensor:
    """``KL(exact || learned)`` in nats for every game and round, shape (B, T)."""
    exact = games.exact.double()
    log_exact = torch.log(exact.clamp_min(1e-300))
    return (exact * (log_exact - games.log_belief.double())).sum(dim=-1)


def move_error(network: BeliefQNetwork, games: Games) -> Tensor:
    """``KL(exact prediction || network's)`` of the opponent's next move, in nats, for
    every game and round, shape (B, T)."""
    with torch.no_grad():
        log_move = network.next_move(network.read(games.inputs)[0]).double()
    exact = games.foreseen.double()
    return (exact * (exact.clamp_min(1e-300).log() - log_move)).sum(dim=-1)


def train(
    world: World,
    config: LearnedPlannerConfig,
    seed: int,
    *,
    log_every: int = 0,
    device: str = "cpu",
) -> tuple[BeliefQNetwork, list[dict]]:
    """Train a network in ``world``.

    Each gradient step uses fresh games, played by the current network. With
    ``q_weight`` 0 the games are uniform play and only the filter is trained.

    Returns:
        The network (on the CPU), and a log with one entry every ``log_every`` steps: the losses,
        our own payoff per round in the training games, and the filter's error.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = world.env
    network = BeliefQNetwork(
        world.n_inputs,
        env.n_actions,
        world.n_types,
        env.n_rounds,
        hidden=config.hidden,
        memory=config.memory,
        n_moves=env.n_actions if config.move_weight > 0 else 0,
    )
    target = BeliefQNetwork(
        world.n_inputs,
        env.n_actions,
        world.n_types,
        env.n_rounds,
        hidden=config.hidden,
        memory=config.memory,
        n_moves=env.n_actions if config.move_weight > 0 else 0,
    )
    network, target = network.to(device), target.to(device)
    target.load_state_dict(network.state_dict())
    optimiser = torch.optim.Adam(network.parameters(), lr=config.lr)
    log = []
    kept: list[Games] = []
    steps = 0
    for step in range(config.iterations):
        games = sample_games(
            world,
            network if config.q_weight > 0 else None,
            config.batch_size,
            rng,
            alpha=config.alpha,
            epsilon=config.epsilon,
        )
        kept = [*kept, games][-config.replay :]
        for _ in range(config.updates):
            batch = games
            if len(kept) > 1:
                pick = torch.randint(
                    len(kept) * config.batch_size, (config.batch_size,), device=device
                )
                batch = Games(
                    *(
                        torch.cat([getattr(g, f) for g in kept])[pick]
                        for f in Games.__dataclass_fields__
                    )
                )
            filter_loss, move_loss, q_loss = losses(network, target, batch, config)
            loss = config.filter_weight * filter_loss + config.q_weight * q_loss
            if config.move_weight > 0:
                loss = loss + config.move_weight * move_loss
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
            optimiser.step()
            steps += 1
            if steps % config.target_every == 0:
                target.load_state_dict(network.state_dict())
        if log_every and (step + 1) % log_every == 0:
            with torch.no_grad():
                log_belief, _, _ = network(games.inputs)
            seen = Games(**{**games.__dict__, "log_belief": log_belief})
            log.append(
                {
                    "step": step + 1,
                    "games": (step + 1) * config.batch_size,
                    "filter_loss": filter_loss.item(),
                    "move_loss": move_loss.item(),
                    "q_loss": q_loss.item(),
                    "own": games.own.mean().item(),
                    "filter_kl": filter_error(seen).mean().item(),
                }
            )
    return network.cpu().eval(), log
