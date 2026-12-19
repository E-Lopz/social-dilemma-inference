"""Training the one model's network on games against drawn opponents.

Three losses on the same games, one per head (``sdi/agents/one_network.py``).

**What it will do next.** The log-loss of the opponent's next executed action,

    L_next = E[-log p(x_t | h_t)],   smallest at  p(x_t | h_t) = sum_s b_t(s) P(x_t | s),

the prediction of the exact belief b_t. So this head learns Bayes' rule without ever
being told who the opponent was: only what it did.

**What our actions are worth.** The exact solver's recursion, with the network's memory
z_t in the place of the belief. A slow copy of the network gives the right-hand side:

    Q'(h_t, a) = sum_x0 K(x0 | a) sum_x1 p(x1 | h_t) {r(x0, x1) + gamma V(h_t, x0, x1)}
    V(h)       = sum_a pi(a | h) {Q(h, a) - alpha log(A pi(a | h))}

with K the action errors, p its own prediction of the opponent, and V(h_t, x0, x1) its
value after reading the observation that x0 and x1 would bring. So every action is
evaluated at every history, against every answer and every new coin, as in the exact
tree; nothing hangs on what happened to be played. It needs the rules of the game, as the exact solver does, and
nothing about the opponent.

The exact solver has V = alpha log mean_a exp(Q / alpha). That is the largest value of the
V above, reached at pi ∝ exp(Q / alpha): for any other pi, V is a lower bound (the ELBO of
control as inference, Levine 2018, Sec. 4.1). We take pi from its own head. With a
learned Q the log-mean-exp would pick out the actions whose values are too high by
mistake, at every step of a long game; a policy that lags behind Q does not.

One backup looks one step ahead, and trust lost now is paid for many rounds later. A small
error per step, repeated at each of them, is a large error in what a game is worth. So a
target also takes in how much the backup moved every value further down the same game,

    y_t(a) = Q'(h_t, a) + gamma c_t D_{t+1},
    D_t    = V'(h_t) - V(h_t) + gamma c_t D_{t+1},        V' = V of Q',
    c_t    = min(1, pi(a_t | h_t) / mu(a_t | h_t)),

as long as the game does what our policy pi would do: c is Retrace's cut (Munos et al.
2016), with mu the chance that the sampled game gave its action. Where the two are the
same this is the value of playing pi to the end of the sampled game. Without the cut,
games played by someone else make the recursion diverge.
D is 0 where the recursion already holds, so it changes how fast we get there and not
where. Since we do not know when a game ends, sampled games are cut and not ended.
Errors are measured in temperatures, |Q - y| / alpha, so one recipe fits games with
different payoffs; the Huber loss keeps the largest (more than the payoff range) from drowning the rest.

**What to do.** The policy head follows the targets, with the same kind of loss as the
prediction of the opponent:

    L_act = E[-sum_a pi_y(a) log pi(a | h_t)],        pi_y ∝ exp(y_t / alpha).
"""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from sdi.agents.one_network import OneNetwork
from sdi.inference.machine_worlds import World


@dataclass(frozen=True)
class Recipe:
    """How to train. The same for every game.

    Attributes:
        iterations: times that we sample games and then learn.
        batch: games per sample and per gradient step.
        plan_batch: how many of those the losses on values and policies use. Their
            targets cost much more than the prediction's, and have no noise.
        steps: steps per sampled game.
        updates: gradient steps per sample, on games of the last ``replay`` samples.
        epsilon: share of random actions in the sampled games.
        guests: share of the sampled games that a drawn opponent plays from our seat.
            The network's own games only show what its present policy leads to: one that
            always robs never sees what a long friendship pays.
        q_weight: weight of the value loss; the next-action loss has weight 1.
        lr: Adam's step size, falling linearly to a tenth of it.
        follow: share of the network that its slow copy takes in at each gradient step.
        hidden: width of the network.
    """

    iterations: int = 800
    batch: int = 1024
    plan_batch: int = 128
    steps: int = 64
    updates: int = 16
    replay: int = 4
    epsilon: float = 0.1
    guests: float = 0.5
    q_weight: float = 0.02
    lr: float = 1e-3
    follow: float = 0.02
    hidden: int = 128


def value_of(q: Tensor, log_pi: Tensor, alpha: float) -> Tensor:
    """``V = sum_a pi (q - alpha log(A pi))`` over the last axis (module docstring)."""
    return (log_pi.exp() * (q - alpha * (log_pi + math.log(q.shape[-1])))).sum(-1)


@torch.no_grad()
def targets(
    world: World,
    slow: OneNetwork,
    obs: Tensor,
    actions: Tensor,
    chances: Tensor,
    *,
    alpha: float,
) -> Tensor:
    """``y[game, t, a]`` for every observation of the games ``obs[game, 0..T]``, in which
    we did ``actions[game, t]``, drawn with ``chances`` (mu of the module docstring)."""
    z = slow.read(world.views[obs])[0]
    memory = z[..., : slow.sizes["hidden"]].flatten(0, 1)
    log_pi = slow.act(z).log_softmax(-1)
    value = value_of(slow.values(z), log_pi, alpha)
    answers = slow.next(z).softmax(-1)
    # Every pair of executed actions after every history: [history * A * A].
    n = world.n_actions
    pair = torch.arange(n * n, device=obs.device).repeat(obs.numel())
    history = torch.arange(obs.numel(), device=obs.device).repeat_interleave(n * n)
    then, chance, reward = world.ahead(obs.flatten()[history], pair // n, pair % n)
    row, which = chance.nonzero(as_tuple=True)
    parts = []  # some 400,000 boards to read in the Coin Game: in parts, to save memory
    for seen, i in zip(
        then[row, which].split(2**16), history[row].split(2**16), strict=True
    ):
        read = slow.read_one(world.views[seen], memory[i])
        log_next_pi = slow.act(read).log_softmax(-1)
        parts.append(value_of(slow.values(read), log_next_pi, alpha))
    v = torch.cat(parts) * chance[row, which]
    worth = reward + world.gamma * torch.zeros_like(reward).index_add(0, row, v)
    by_act = (worth.view(*obs.shape, n, n) * answers[..., None, :]).sum(-1)
    backup = by_act @ world.errors.T
    moved = value_of(backup, log_pi, alpha) - value  # V' - V
    pi = log_pi[:, :-1].exp().gather(-1, actions[..., None])[..., 0]
    follow = world.gamma * (pi / chances).clamp(max=1.0)
    ahead = torch.zeros_like(value)
    for t in reversed(range(actions.shape[1])):
        ahead[:, t] = follow[:, t] * (moved[:, t + 1] + ahead[:, t + 1])
    return backup + ahead[..., None]


@torch.no_grad()
def sample(world: World, network: OneNetwork, recipe: Recipe) -> tuple[Tensor, ...]:
    """Games played by the network, or by a guest, with some random actions:
    ``obs[game, 0..T]``, and ``[game, t]`` our actions, the chance each had, our
    payoffs and the opponent's actions."""
    obs, rows = world.reset(recipe.batch), []
    memory = world.views.new_zeros(recipe.batch, network.sizes["hidden"])
    seen = [obs]
    guest = torch.arange(recipe.batch, device=obs.device) < recipe.guests * recipe.batch
    for _ in range(recipe.steps):
        read = network.read_one(world.views[obs], memory)
        memory = read[:, : memory.shape[1]]
        actions, chance = world.suggest()
        own = network.act(read).softmax(-1)
        actions = torch.where(guest, actions, torch.multinomial(own, 1)[:, 0])
        chance = torch.where(guest[:, None], chance, own)
        random = torch.rand(len(obs), device=obs.device) < recipe.epsilon
        anything = torch.randint(world.n_actions, actions.shape, device=obs.device)
        actions = torch.where(random, anything, actions)
        chance = (1 - recipe.epsilon) * chance + recipe.epsilon / world.n_actions
        chance = chance.gather(-1, actions[:, None])[:, 0]
        obs, reward, theirs = world.step(actions)
        rows.append((actions, chance, reward, theirs))
        seen.append(obs)
    return torch.stack(seen, 1), *(torch.stack(x, 1) for x in zip(*rows, strict=True))


def train(
    world: World,
    recipe: Recipe,
    *,
    alpha: float,
    seed: int,
    play: World | None = None,
    log: Callable[[dict], None] | None = None,
) -> OneNetwork:
    """Train a network in ``world`` on its device. ``play`` is the same world for playing
    the games, if they should be played elsewhere: one step of 1,000 games is so little
    work that a CPU does it faster than a GPU. Returns the slow copy: it is an average
    of the last weights, so it plays more steadily than any one of them."""
    torch.manual_seed(seed)
    device = world.views.device
    network = OneNetwork(
        world.views.shape[1],
        world.n_actions,
        recipe.hidden,
        step_unit=world.payoff_range,
        game_unit=world.payoff_range / (1 - world.gamma) ** 0.5,
    ).to(device)
    slow = copy.deepcopy(network)
    slow.gru.flatten_parameters()
    play = world if play is None else play
    player = copy.deepcopy(slow).to(play.views.device)
    optimiser = torch.optim.Adam(network.parameters(), lr=recipe.lr)
    total = recipe.iterations * recipe.updates
    falling = torch.optim.lr_scheduler.LinearLR(optimiser, 1.0, 0.1, total)
    kept: list[tuple[Tensor, ...]] = []
    for i in range(recipe.iterations):
        player.load_state_dict(slow.state_dict())
        games = tuple(x.to(device) for x in sample(play, player, recipe))
        own = games[3][int(recipe.guests * recipe.batch) :].mean().item()
        kept = [*kept, games][-recipe.replay :]
        pool = [torch.cat(x) for x in zip(*kept, strict=True)]
        for _ in range(recipe.updates):
            pick = torch.randint(len(pool[0]), (recipe.batch,), device=device)
            obs, actions, chances, _, theirs = (x[pick] for x in pool)
            read, _ = network.read(world.views[obs])
            log_next = network.next(read[:, :-1]).log_softmax(-1)
            next_loss = -log_next.gather(-1, theirs[..., None]).mean()
            read = read[: recipe.plan_batch]
            q, log_pi = network.values(read), network.act(read).log_softmax(-1)
            part = (x[: recipe.plan_batch] for x in (obs, actions, chances))
            y = targets(world, slow, *part, alpha=alpha)
            q_loss = torch.nn.functional.huber_loss(
                q / alpha, y / alpha, delta=world.payoff_range / alpha
            )
            act_loss = -((y / alpha).softmax(-1) * log_pi).sum(-1).mean()
            optimiser.zero_grad()
            (next_loss + act_loss + recipe.q_weight * q_loss).backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            falling.step()
            for old, new in zip(slow.parameters(), network.parameters(), strict=True):
                old.data.lerp_(new.data, recipe.follow)
        if log is not None and (i + 1) % 25 == 0:
            log(
                {
                    "iteration": i + 1,
                    "own": own,
                    "value": y.mean().item(),
                    "next_loss": next_loss.item(),
                    "act_loss": act_loss.item(),
                    "q_loss": q_loss.item(),
                }
            )
    return slow
