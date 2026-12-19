"""Training the one model's network on games against drawn opponents.

Three losses on the same games, for the two heads (``sdi/agents/one_network.py``).

**What it will do next.** The log-loss of the opponent's next executed action,

    L_next = E[-log p(x_t | h_t)],   smallest at  p(x_t | h_t) = sum_s b_t(s) P(x_t | s),

the prediction of the exact belief b_t. So this head learns Bayes' rule without ever
being told who the opponent was: only what it did.

**What our actions are worth.** The exact solver's recursion, with the network's memory
z_t in the place of the belief. A slow copy of the network gives the right-hand side:

    Q'(h_t, a) = sum_x0 K(x0 | a) sum_x1 p(x1 | h_t) {r(x0, x1) + gamma V(h_t, x0, x1)}
    V(h)       = alpha log mean_a exp(Q(h, a) / alpha)

with K the action errors, p its own prediction of the opponent, and V(h_t, x0, x1) its
value after reading the observation that x0 and x1 would bring. So every action is
evaluated at every history, against every answer and every new coin, as in the exact
tree; nothing hangs on what happened to be played. It needs the rules of the game, as the exact solver does, and
nothing about the opponent.

One backup looks one step ahead, and trust lost now is paid for many rounds later. So a
target also takes in how much the backup moved the values further down the same game,

    y_t(a) = Q'(h_t, a) + gamma lam D_{t+1},
    D_t    = V'(h_t) - V(h_t) + gamma lam D_{t+1},        V' = V of Q'.

D is 0 where the recursion already holds, so it changes how fast we get there and not
where. Since we do not know when a game ends, sampled games are cut and not ended.
Errors are measured in temperatures, |Q - y| / alpha, so one recipe fits games with
different payoffs; the Huber loss keeps the first, large ones from drowning the rest.

**What to do.** A value is worth hundreds of temperatures and a choice hangs on one or two.
So the policies are compared as well, with the same kind of loss as the opponent's:

    L_act = E[-sum_a pi_y(a) log pi(a | h_t)],    pi ∝ exp(Q / alpha), pi_y ∝ exp(y / alpha).

It has the same solution as the value loss and puts the precision where choices are close.
"""

import copy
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
        lam: how far targets follow the sampled game.
        epsilon: share of random actions in the sampled games.
        guests: share of the sampled games that a drawn opponent plays from our seat.
            The network's own games only show what its present policy leads to: one that
            always robs never sees what a long friendship pays.
        q_weight: weight of the value loss; the next-action loss has weight 1.
        lr: Adam's step size, falling linearly to a tenth of it.
        follow: share of the network that its slow copy takes in at each gradient step.
        hidden: width of the network.
    """

    iterations: int = 400
    batch: int = 2048
    plan_batch: int = 256
    steps: int = 64
    updates: int = 16
    replay: int = 4
    lam: float = 0.95
    epsilon: float = 0.1
    guests: float = 0.5
    q_weight: float = 0.1
    lr: float = 1e-3
    follow: float = 0.02
    hidden: int = 128


def soft_value(q: Tensor, alpha: float) -> Tensor:
    """``alpha log mean_a exp(q / alpha)`` over the last axis."""
    uniform = torch.log(torch.tensor(float(q.shape[-1])))
    return alpha * (torch.logsumexp(q / alpha, -1) - uniform)


@torch.no_grad()
def targets(
    world: World, slow: OneNetwork, obs: Tensor, *, alpha: float, lam: float
) -> Tensor:
    """``y[game, t, a]`` for every observation of the games ``obs[game, t]``."""
    z = slow.read(world.views[obs])[0]
    memory = z[..., : slow.sizes["hidden"]].flatten(0, 1)
    value = soft_value(slow.values(z), alpha)
    answers = slow.next(z).softmax(-1)
    flat = obs.flatten()
    by_act = []
    for x0 in range(world.n_actions):
        total = torch.zeros_like(value)
        for x1 in range(world.n_actions):
            then, chance, reward = world.ahead(flat, x0, x1)
            row, which = chance.nonzero(as_tuple=True)
            read = slow.read_one(world.views[then[row, which]], memory[row])
            v = soft_value(slow.values(read), alpha) * chance[row, which]
            worth = reward + world.gamma * torch.zeros_like(reward).index_add(0, row, v)
            total += answers[..., x1] * worth.view_as(total)
        by_act.append(total)
    backup = torch.stack(by_act, -1) @ world.errors.T
    moved = soft_value(backup, alpha) - value  # V' - V
    ahead = torch.zeros_like(value)
    for t in reversed(range(obs.shape[1] - 1)):
        ahead[:, t] = world.gamma * lam * (moved[:, t + 1] + ahead[:, t + 1])
    return backup + ahead[..., None]


@torch.no_grad()
def sample(
    world: World, network: OneNetwork, recipe: Recipe, alpha: float
) -> tuple[Tensor, ...]:
    """Games played by the network's soft policy, or by a guest, with some random actions:
    ``obs[game, 0..T]``, and our payoffs and the opponent's actions ``[game, t]``."""
    obs, memory, rows = world.reset(recipe.batch), None, []
    seen = [obs]
    guest = torch.arange(recipe.batch, device=obs.device) < recipe.guests * recipe.batch
    for _ in range(recipe.steps):
        q, _, memory = network(world.views[obs][:, None], memory)
        policy = (q[:, 0] / alpha).softmax(-1)
        actions = torch.multinomial(policy, 1)[:, 0]
        actions = torch.where(guest, world.suggest(), actions)
        random = torch.rand(len(obs), device=obs.device) < recipe.epsilon
        anything = torch.randint(world.n_actions, actions.shape, device=obs.device)
        actions = torch.where(random, anything, actions)
        obs, reward, theirs = world.step(actions)
        rows.append((reward, theirs))
        seen.append(obs)
    return torch.stack(seen, 1), *(torch.stack(x, 1) for x in zip(*rows, strict=True))


def train(
    world: World,
    recipe: Recipe,
    *,
    alpha: float,
    seed: int,
    log: Callable[[dict], None] | None = None,
) -> OneNetwork:
    """Train a network in ``world`` on its device."""
    torch.manual_seed(seed)
    device = world.views.device
    network = OneNetwork(
        world.views.shape[1],
        world.n_actions,
        recipe.hidden,
        step_unit=world.payoff_range,
        game_unit=world.payoff_range / (1 - world.gamma),
    ).to(device)
    slow = copy.deepcopy(network)
    slow.gru.flatten_parameters()
    optimiser = torch.optim.Adam(network.parameters(), lr=recipe.lr)
    total = recipe.iterations * recipe.updates
    falling = torch.optim.lr_scheduler.LinearLR(optimiser, 1.0, 0.1, total)
    kept: list[tuple[Tensor, ...]] = []
    for i in range(recipe.iterations):
        games = sample(world, network, recipe, alpha)
        own = games[1][int(recipe.guests * recipe.batch) :].mean().item()
        kept = [*kept, games][-recipe.replay :]
        pool = [torch.cat(x) for x in zip(*kept, strict=True)]
        for _ in range(recipe.updates):
            pick = torch.randint(len(pool[0]), (recipe.batch,), device=device)
            obs, _, theirs = (x[pick] for x in pool)
            q, log_next, _ = network(world.views[obs])
            next_loss = -log_next[:, :-1].gather(-1, theirs[..., None]).mean()
            q = q[: recipe.plan_batch]
            y = targets(
                world, slow, obs[: recipe.plan_batch], alpha=alpha, lam=recipe.lam
            )
            q_loss = torch.nn.functional.huber_loss(q / alpha, y / alpha)
            ours = (y / alpha).softmax(-1)
            act_loss = -(ours * (q / alpha).log_softmax(-1)).sum(-1).mean()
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
                    "next_loss": next_loss.item(),
                    "act_loss": act_loss.item(),
                    "q_loss": q_loss.item(),
                }
            )
    return network
