"""Training on Melting Pot's Commons Harvest Open, inside AdAlign's public code.

Their code (github.com/jduquevan/advantage-alignment, by the paper's authors) does the
simulation, the networks and PPO for all three methods. It has no licence, so we import it
and change it from outside, and never copy it. Here ``train`` is their ``train.py``,
imported as a module.

For every method, so that the comparison stays fair:

- ``fix_crashes``: two crashes with the package versions that we can install.
- ``speed_up``: two slow spots. What is learned stays the same.
- ``with_metrics``: more numbers and the videos in the logs.

Only for ours: ``with_shaping`` adds the term of ``sdi/agents/sdi_ppo.py`` to PPO's
advantages, where AdAlign adds its own.

Two things about their code hold for all three methods. An episode is cut into pieces of 15
rounds, which is also how far back the policies see. So AdAlign's sums and our ledgers
start again in every piece. And a reward arrives with the next observation, so their
critic's values include it.
"""

import copy
import json
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from sdi.agents import sdi_ppo

N_ACTIONS = 8
ZAP = 7  # the last of Melting Pot's eight actions
# The four steps, as (action, rows down, columns right) in the player's own picture.
STEPS = ((1, -1, 0), (2, 1, 0), (3, 0, -1), (4, 0, 1))
APPLE = (214, 88, 88)  # only apples have this colour, each one in 12 pixels of the map
PIXELS_PER_APPLE = 12

# A player sees 11 x 11 cells of 8 x 8 pixels, and itself in the last row but one, looking
# up. It sees every other seat in that seat's colour, and itself always in blue.
CELL, CELLS = 8, 11
MY_ROW, MY_COLUMN = 9, 5
SEATS = (
    (45, 110, 220),
    (125, 50, 200),
    (205, 5, 165),
    (245, 65, 65),
    (245, 130, 0),
    (195, 180, 0),
    (125, 185, 65),
)
PICTURE = (CELL * CELLS, CELL * CELLS)


# --- what the players did ---------------------------------------------------------------


def apples_on_map(world: Tensor) -> Tensor:
    """How many apples a picture of the whole map shows, ``(...)`` from ``(..., H, W, 3)``."""
    colour = torch.tensor(APPLE, device=world.device)
    return (world == colour).all(dim=-1).sum(dim=(-1, -2)) / PIXELS_PER_APPLE


def equality(returns: Tensor) -> Tensor:
    """1 if all players get the same, and 1/N if one player gets everything.

    This is 1 minus the Gini coefficient of ``returns``, shape ``(..., N)``, as in Perolat
    et al. (2017), who study this game's dilemma. It is nan if nobody got anything.
    """
    differences = (
        (returns[..., :, None] - returns[..., None, :]).abs().sum(dim=(-1, -2))
    )
    return 1 - differences / (2 * returns.shape[-1] * returns.sum(dim=-1))


# --- for every method -------------------------------------------------------------------


def fix_crashes() -> None:
    """Both crashes come only after a while: at step 60 or so, and at step 100."""
    import tensorflow as tf
    from torchrl.envs.common import EnvBase

    # From torchrl 0.7 on, the name that their code uses to restart single games is gone.
    if not hasattr(EnvBase, "_reset_keys"):
        EnvBase._reset_keys = property(lambda env: env.reset_keys)
    # Melting Pot's bots run in TensorFlow. If it sees the GPU, it takes all the memory
    # that is left at the first evaluation, and PyTorch gets none.
    tf.config.set_visible_devices([], "GPU")


def for_their_resume(path: Path) -> None:
    """Rewrites a saved agent in the format that their code resumes from.

    Their ``save_checkpoint`` saves ``agent.state_dict()``, with keys such as ``actor.…``,
    but their resume reads ``actor_state_dict``, ``critic_state_dict`` and
    ``target_state_dict``, as their ``evaluation.py`` does. It restores these three
    networks, and not the self-supervised module, which our runs don't train
    (``use_ss_loss=False``).
    """
    networks: dict[str, dict] = {}
    for key, value in torch.load(path, map_location="cpu").items():
        network, _, name = key.partition(".")
        networks.setdefault(f"{network}_state_dict", {})[name] = value
    torch.save(networks, path)


def forward_by_network(
    models, observations, actions, full_maps, device, full_seq=0, *, past_ks_vs
):
    """What their ``call_models_forward`` computes, with the same arguments, but faster.

    Theirs makes one copy of the network per player and game. Most of these are the same
    network, so we run each network once, on all of its players.
    """
    players: dict = {}
    for index, model in enumerate(models):
        players.setdefault(model, []).append(index)
    order, logits, keys, values = [], [], [], []
    for model, rows in players.items():
        order += rows
        past = tuple(x[rows].transpose(0, 1) for x in past_ks_vs)  # layers first
        output, new = model(
            observations[rows].to(device).float(),
            actions[rows].long(),
            None,
            full_seq,
            past,
            batched=True,
        )
        logits.append(output)
        keys.append(new["k"])
        values.append(new["v"])
    back = torch.tensor(order, device=device).argsort()
    return torch.cat(logits)[back], {
        "k": torch.cat(keys, dim=1)[:, back].transpose(0, 1),
        "v": torch.cat(values, dim=1)[:, back].transpose(0, 1),
    }


def one_past_agent_at_a_time(buffer):
    """Their replay buffer of past agents, as a class, but loading each agent on its turn.

    Every game has one past agent in the last two seats. Theirs draws 100 of them, builds
    100 networks and copies all to the GPU. We draw the same 100, but keep one network.
    """

    class OneAtATime(buffer):
        player = None

        def sample_mini_buffer(self) -> None:
            self.mini_buffer_index = 0
            self.mini_buffer_agents = np.random.randint(
                0, len(self), size=self.mini_buffer_size
            )

        def get_mini_buffer_agent(self):
            if self.player is None:
                self.player = super().sample().to(self.main_cfg["device"])
            index = super().get_mini_buffer_agent()
            states = self.agents_batched_state_dicts.items()
            self.player.load_state_dict(
                {k: torch.as_tensor(v[index]) for k, v in states}
            )
            return self.player

    return OneAtATime


def speed_up(train, use_ss_loss: bool) -> None:
    """Make their training two to three times as fast, and learn the same."""
    train.call_models_forward = forward_by_network
    name = "GPUMemoryFriendlyAgentReplayBuffer"
    setattr(train, name, one_past_agent_at_a_time(getattr(train, name)))
    if not use_ss_loss:
        # Only the self-supervised loss uses these samples, and the paper's runs don't have
        # it. Copying them to the GPU took more time than learning.
        train.ReplayBuffer.sample = lambda self, batch_size: {}
        train.ReplayBuffer.add_trajectory_batch = lambda self, trajectory: None


class CoPlayer(NamedTuple):
    """Seats taken by a trained agent that doesn't learn: ``NAME:SEATS:AGENT`` on the command line.

    Attributes:
        name: for the metrics, such as ``adalign``.
        seats: how many seats it takes.
        agent: its ``agent.pt``, as their ``save_checkpoint`` writes it.
    """

    name: str
    seats: int
    agent: Path


def co_player(spec: str) -> CoPlayer:
    """``NAME:SEATS:AGENT``, such as ``adalign:3:runs/adalign_seed42/.../agent.pt``."""
    name, seats, agent = spec.split(":", 2)
    return CoPlayer(name, int(seats), Path(agent).resolve())


class CoLearner(NamedTuple):
    """Seats taken by another method, which learns in the same games.

    Attributes:
        name: its method, such as ``adalign``, also the prefix of its metrics.
        seats: how many seats it takes.
        algorithm: its training class.
        settings: its method's config, as dotted keys such as ``training.aa_weight``.
    """

    name: str
    seats: int
    algorithm: type
    settings: dict


def with_metrics(
    train,
    algorithm,
    co_players: tuple[CoPlayer, ...] = (),
    co_learners: tuple[CoLearner, ...] = (),
    name: str = "learner",
):
    """Their training algorithm, which also logs what happens in the game.

    Others can share the games: first ``co_learners``, which learn by their own methods,
    then ``co_players``, which don't learn. The learner keeps the first seats, the only
    ones that its update learns from. This uses what their code does with the seats of
    past copies of the learner, which the others replace.

    Each co-learner starts from a new network, with its own optimisers, config and
    instance of its training class, which their loop never sees. Our ``train_step`` runs
    its update on the same games, after the learner's, with the co-learner's seats as the
    ones it learns from: as theirs, its actor and critic losses use only its own seats,
    and its critic also estimates the other seats' advantages for AdAlign's term.
    """

    class Measured(algorithm):
        returns: Tensor | None = None  # of each player in the game so far
        groups: tuple[tuple[str, slice], ...] = ()  # names and seats, with the others
        updates: tuple = ()  # the co-learners': names, trainings and seat types

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            if co_players or co_learners:
                self.seat()

        def seat(self) -> None:
            learner, device = self.agents[0], self.agents[0].device
            others = [(co.name, co.seats, *self.co_learner(co)) for co in co_learners]
            for co in co_players:
                agent = train.instantiate_agent(self.main_cfg).to(device)
                agent.load_state_dict(torch.load(co.agent, map_location=device))
                frozen = agent.eval().requires_grad_(False)
                others.append((co.name, co.seats, frozen, None))
            learners = self.num_agents - sum(seats for _, seats, _, _ in others)
            if learners < 1:
                raise ValueError("the others take every seat")
            self.agents = [learner] * learners
            groups, updates = [(name, slice(0, learners))], []
            for other, seats, agent, update in others:
                mine = range(len(self.agents), len(self.agents) + seats)
                self.agents += [agent] * seats
                groups.append((other, slice(mine.start, mine.stop)))
                if update is not None:
                    # Their update learns only from the seats of type 0, with on_policy_only.
                    types = [int(s not in mine) for s in range(self.num_agents)]
                    updates.append((other, update, types))
            self.seat_types = [0] * learners + [1] * (self.num_agents - learners)
            self.groups, self.updates = tuple(groups), tuple(updates)

        def co_learner(self, co: CoLearner):
            """A new agent of the co-learner's method, and its own training."""
            cfg, applied = copy.deepcopy(self.main_cfg), {}
            for key, value in co.settings.items():
                *path, last = key.split(".")
                node = cfg
                for part in path:
                    node = node[part]
                node[last] = value
                applied[key] = node[last]
            print(
                f"sdi: {co.name} learns in {co.seats} seats, with {applied}", flush=True
            )
            agent = train.instantiate_agent(cfg).to(self.agents[0].device)
            update = co.algorithm(
                env=self.env,
                agents=[agent] * self.num_agents,
                main_cfg=cfg,
                train_cfg=cfg["training"],
                sum_rewards=self.sum_rewards,
                clip_grad_norm=self.clip_grad_norm,
                replay_buffer=self.replay_buffer,
            )
            return agent, update

        def gen_sim(self, state):
            trajectory, state = super().gen_sim(state)
            self.world = state["RGB"]
            return trajectory, state

        def by_player(self, x: Tensor) -> Tensor:
            """From their ``(B * N, ...)`` to our ``(B, N, ...)``."""
            return x.reshape(self.batch_size, self.num_agents, *x.shape[1:])

        def train_step(self, trajectory, agents, step, *args, **kwargs):
            if self.groups:
                # Without past copies of the learner, their loop gives every seat to it.
                self.agent_types = self.seat_types
            if self.updates and step % self.train_cfg.save_every == 0:
                # Their loop saves only the learner's agent, before the step's update.
                run = Path(self.train_cfg.checkpoint_dir) / train.wandb.run.id
                for other, update, _ in self.updates:
                    state = update.agents[0].state_dict()
                    torch.save(state, run / f"step_{step}" / f"agent_{other}.pt")
            metrics = super().train_step(trajectory, agents, step, *args, **kwargs)
            for other, update, types in self.updates:
                update.agent_types = types
                theirs = update.train_step(
                    trajectory, update.agents, step, *args, **kwargs
                )
                metrics |= {f"{other}/{key}": value for key, value in theirs.items()}
            # Their code starts every piece with a reward of 0, so we leave that one out.
            rewards = self.by_player(trajectory.data["rewards"])[..., 1:]
            moves = trajectory.data["actions"][:, 1:]
            for name, seats in self.groups:
                metrics[f"game/return_{name}"] = 1000 * rewards[:, seats].mean()
                zaps = self.by_player(moves)[:, seats] == ZAP
                metrics[f"game/zaps_{name}"] = zaps.float().mean()
            pieces = self.trajectory_len // self.cxt_len
            # All games restart, as at the first step that their loop runs, also on resume.
            if step % pieces == 0 or self.returns is None:
                self.returns = torch.zeros_like(rewards[..., 0])
            self.returns += rewards.sum(dim=-1)
            over = kwargs["dones"].bool() | ((step + 1) % pieces == 0)
            if over.any():
                metrics["game/equality"] = equality(self.returns[over]).nanmean()
                self.returns[over] = 0
            return metrics | {
                # Per player and 1000 rounds, about as long as an episode.
                "game/return": 1000 * rewards.mean(),
                "game/apples_on_map": apples_on_map(self.world).mean(),
                "game/zaps": (moves == ZAP).float().mean(),
            }

        def evaluate(self, agent, step):
            metrics = super().evaluate(agent, step)
            videos = Path(self.train_cfg.video_dir) / train.wandb.run.id
            return metrics | {
                f"video/{file.stem}": train.wandb.Video(str(file))
                for file in sorted((videos / f"step_{step}").glob("*.mp4"))
            }

    return Measured


def log_to(train, path: Path, about: dict) -> None:
    """Name the W&B run, and also write its numbers to a JSON-lines file.

    Args:
        train: their module.
        path: the file.
        about: arguments for ``wandb.init``, such as ``name``. Its ``config`` is added to
            theirs.
    """
    wandb, start = train.wandb, time.time()
    init = wandb.init

    def init_and_hook(*args, config, **kwargs):
        kwargs |= about | {"config": config | about["config"]}
        run = init(*args, **kwargs)
        log = wandb.log  # wandb.init replaces it, so we can only hook in here

        def both(data, step=None, **kwargs):
            numbers = {"step": step, "hours": (time.time() - start) / 3600}
            for key, value in data.items():
                if isinstance(value, int | float) or getattr(value, "ndim", 1) == 0:
                    numbers[key] = float(value)
            with path.open("a") as file:
                file.write(json.dumps(numbers) + "\n")
            log(data, step=step, **kwargs)

        wandb.log = both
        return run

    wandb.init = init_and_hook


# --- only for ours ----------------------------------------------------------------------


class Scene(NamedTuple):
    """What the players' pictures show that may decide how one player affects another.

    Attributes:
        apples: how many apples player i sees, ``(B, N, T)``.
        distance: how many cells apart i and j are, ``(B, N, N, T)``, in the view of
            either. 99 if neither sees the other.
        in_beam: whether a zap of j would hit i, ``(B, N, N, T)``.
        bites: whether each of i's moves leads onto an apple, ``(B, N, A, T)``.
    """

    apples: Tensor
    distance: Tensor
    in_beam: Tensor
    bites: Tensor


def read_pictures(pictures: Tensor) -> Scene:
    """Read the scene from every player's own picture, ``(B, N, T, 88, 88, 3)``."""
    cells = pictures.unflatten(-2, (CELLS, CELL)).unflatten(-4, (CELLS, CELL))
    cells = cells.transpose(-4, -3)  # (..., row, column, 8, 8, 3)

    def pixels(colour) -> Tensor:
        """How many pixels of each cell have this colour."""
        colour = torch.tensor(colour, device=pictures.device)
        return (cells == colour).all(dim=-1).sum(dim=(-1, -2))

    apples = pixels(APPLE) > 0
    bites = torch.zeros((*apples.shape[:-2], N_ACTIONS), device=apples.device)
    for move, down, right in STEPS:
        bites[..., move] = apples[..., MY_ROW + down, MY_COLUMN + right]
    # Where i sees j, on axes (B, i, j, T).
    places = torch.stack([pixels(colour) for colour in SEATS[: pictures.shape[1]]], 2)
    seen, cell = (places >= 4).flatten(-2).max(dim=-1)
    row, column = cell // CELLS, cell % CELLS
    distance = (row - MY_ROW).abs() + (column - MY_COLUMN).abs()
    distance = torch.where(seen, distance, 99)
    # A zap reaches 3 cells ahead, and 1 cell to both sides of that.
    ahead = (row >= MY_ROW - 3) & (row < MY_ROW)
    hits = seen & ahead & ((column - MY_COLUMN).abs() <= 1)
    return Scene(
        apples.sum(dim=(-1, -2)),
        torch.minimum(distance, distance.transpose(1, 2)),
        hits.transpose(1, 2),
        bites.transpose(-1, -2),
    )


def how_far(scene: Scene) -> Tensor:
    """One-hot, ``(B, N, N, T, 4)``: up to 2, 4 or 7 cells away, or further."""
    ends = torch.tensor([2, 4, 7], device=scene.distance.device)
    return F.one_hot(torch.bucketize(scene.distance, ends), 4).float()


COSTS = ("meal_within_2", "meal_within_4", "meal_within_7", "meal_beyond", "zap")


def what_j_did(scene: Scene, log_probs: Tensor, moves: Tensor) -> Tensor:
    """The features x_k of A^i_j(h, b), ``(B, N, N, T, 5)``, in the order of ``COSTS``.

    The first four say whether j ate an apple, for each distance from us. So their numbers
    c_k say how many apples we lose for each one that j eats there. The last one is how many
    apples we see if j's zap hits us. So its number is what being zapped costs us per apple
    in view. From each feature we subtract its average over j's moves.

    Args:
        scene: what the players saw.
        log_probs: our guess of their policies, ``(B, N, T, A)``.
        moves: ``(B, N, T)``.
    """
    surprise = F.one_hot(moves, N_ACTIONS) - log_probs.exp()
    meal = (surprise * scene.bites.transpose(-1, -2)).sum(dim=-1)
    hit = scene.in_beam * scene.apples[:, :, None] * surprise[:, None, ..., ZAP]
    return torch.cat([how_far(scene) * meal[:, None, :, :, None], hit[..., None]], -1)


def repaid(scene: Scene, on_us: Tensor, moves: Tensor) -> dict[str, Tensor]:
    """Whether the players repay each other: what they do to those who harmed or helped them.

    Args:
        scene: what the players saw.
        on_us: what every co-player j did to every player i, ``(B, N, N, T)``.
        moves: ``(B, N, T)``.

    Returns:
        - ``zaps_after_harm``, ``zaps_after_help``: how often a player zaps if a co-player is
          in its beam who harmed or helped it before.
        - ``meals_after_harm``, ``meals_after_help``: how often a player eats if it stands
          next to an apple, and a co-player within 4 cells harmed or helped it before.
    """
    ledger = on_us.cumsum(dim=-1) - on_us  # before this round
    bites = scene.bites.transpose(-1, -2)
    ate = sdi_ppo.played(bites, moves)
    zapped = (moves == ZAP).float()
    result = {}
    for name, did, could in (
        ("zaps", zapped, scene.in_beam.transpose(1, 2)),  # j in i's beam
        ("meals", ate, bites.any(dim=-1)[:, :, None] & (scene.distance <= 4)),
    ):
        did = did[:, :, None].expand_as(ledger)
        result[f"sdi/{name}_after_harm"] = did[could & (ledger < 0)].mean()
        result[f"sdi/{name}_after_help"] = did[could & (ledger > 0)].mean()
    return result


class Games(NamedTuple):
    """What ``PlayerCritic`` learns from: pieces of B games, from all players' sides.

    Attributes:
        advantages: A^i_t in apples, ``(B, N, T - 1)``. The last round has none, because
            nothing is known of what follows.
        moves: ``(B, N, T - 1)``.
        features: the output of their critic's encoder at each observation, ``(B, N, T, D)``.
        pictures: the observations, ``(B, N, T, H, W, 3)``.
        over: whether the game ended after this piece, ``(B,)``.
    """

    advantages: Tensor
    moves: Tensor
    features: Tensor
    pictures: Tensor
    over: Tensor


class RecentGames:
    """The last ``size`` batches of games, to learn from each one several times."""

    def __init__(self, size: int) -> None:
        self.batches: deque[Games] = deque(maxlen=size)

    def add(self, games: Games) -> None:
        self.batches.append(games)

    def sample(self) -> Games:
        """As many games as in one batch, each from a random batch."""
        n_games = len(self.batches[-1].over)
        batches = torch.randint(len(self.batches), (n_games,)).tolist()
        games = torch.randint(n_games, (n_games,)).tolist()
        picked = [
            Games(*(x[game] for x in self.batches[batch]))
            for batch, game in zip(batches, games, strict=True)
        ]
        return Games(*map(torch.stack, zip(*picked, strict=True)))


def with_shaping(train, algorithm, settings: dict):
    """Their training algorithm with our shaping instead of AdAlign's term.

    Args:
        train: their module.
        algorithm: their training algorithm, as a class.
        settings: the config's ``sdi`` section.
    """
    beta, parts = settings["beta"], settings["parts"]
    same_round = settings["same_round"]

    class SDI(algorithm):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            device = self.agents[0].device
            self.critic = sdi_ppo.PlayerCritic(
                self.main_cfg.hidden_size, N_ACTIONS, settings["hidden_size"], PICTURE
            ).to(device)
            self.critic_optimizer = torch.optim.Adam(
                self.critic.parameters(), settings["lr"]
            )
            # The critic's weights, averaged over its last updates. They are less noisy.
            self.average = AveragedModel(
                self.critic, multi_avg_fn=get_ema_multi_avg_fn(settings["average"])
            )
            regression = settings["ridge"], settings["half_life"]
            self.costs = sdi_ppo.LeastSquares(len(COSTS), *regression).to(device)
            self.alignment = sdi_ppo.LeastSquares(8, *regression).to(device)
            self.recent = RecentGames(settings["recent_batches"])
            # The regression on 1 is a running mean. Of the squared advantages, here.
            self.square = sdi_ppo.LeastSquares(1, 0, settings["half_life_spread"])
            self.square.to(device)
            if self.main_cfg.resume:
                self.resume(device)

        def states(self) -> dict[str, dict]:
            """What a checkpoint keeps of ours: the averaged critic and the regressions."""
            networks = {"critic": self.average, "costs": self.costs}
            networks |= {"alignment": self.alignment}
            return {name: x.state_dict() for name, x in networks.items()}

        def resume(self, device) -> None:
            """Loads what ``train_step`` saved with the checkpoint that their code resumes from.

            Their code takes the latest ``step_N`` folder that has ``agent.pt``, and so do
            we. A checkpoint keeps our critic's averaged weights only, so the critic that we
            train starts from them, with a new optimiser, as theirs do. The recent games and
            the running mean of the squared advantages start again as at step 0, and are full
            again within about 100 steps (``recent_batches`` and ``half_life_spread``).
            """
            run = Path(self.train_cfg.checkpoint_dir) / self.main_cfg.run_id
            steps = [d for d in run.glob("step_*") if (d / "agent.pt").exists()]
            if not steps:
                return  # their code starts from scratch, and so do we
            latest = max(steps, key=lambda d: int(d.name.split("_")[1]))
            path = latest / "sdi_critics.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"{path}: our part of the checkpoint is missing"
                )
            states = torch.load(path, map_location=device)
            self.average.load_state_dict(states["critic"])
            self.critic.load_state_dict(self.average.module.state_dict())
            self.costs.load_state_dict(states["costs"])
            self.alignment.load_state_dict(states["alignment"])
            print(f"sdi: resumed our critic and regressions from {latest}", flush=True)

        @torch.no_grad()
        def games(self, trajectory, over: Tensor) -> Games:
            """What our updates need from their trajectory."""
            data, cfg = trajectory.data, self.train_cfg
            values, _ = self.get_trajectory_values(
                self.agents, data["obs"], data["actions"]
            )
            advantages = train.compute_gae_advantages(
                data["rewards"], values, cfg.gamma, cfg.lmbda
            )
            # The shared encoder's output at each observation, which comes after the last
            # move in its input. A player's policy is a function of its own.
            tokens, _ = self.agents[0].critic.encoder(
                data["obs"], data["actions"][:, :-1], None, batched=True
            )
            return Games(
                self.by_player(advantages),
                # actions[:, t + 1] is the move of round t.
                self.by_player(data["actions"][:, 1:-1]),
                self.by_player(tokens[:, 1::2]),
                self.by_player(data["obs"]).to(torch.uint8),
                over.bool(),
            )

        def ledgers(self, games: Games, scale: Tensor):
            """The arguments of ``shaping``, in units of ``scale``, and two more things.

            The first is what these games teach the regressions, which must not have learned
            from them yet. The second is how often we zap a co-player who harmed or helped us.
            """
            cfg = self.train_cfg
            values = self.average(games.features, games.pictures)
            scene = read_pictures(games.pictures)
            # All rounds but the last, which has no advantage.
            before = sdi_ppo.PlayerValues(*(x[:, :, :-1] for x in values))
            played = Scene(*(x[..., :-1] for x in scene))
            own = sdi_ppo.played(before.moves, games.moves)
            centred = games.advantages - before.means
            did = what_j_did(played, before.log_probs, games.moves)

            far = how_far(scene)
            state = torch.cat([far, far * scene.apples[:, :, None, :, None] / 10], -1)
            alignment = self.alignment(state)
            last = alignment[..., -1] * ~games.over[:, None, None]
            effects = sdi_ppo.Effects(
                self.costs(did),
                own[:, None].expand(did.shape[:-1]),
                alignment[..., :-1],
            )
            # W learns from its own lambda-returns.
            returns = effects.alignment + sdi_ppo.alignment_advantages(
                effects, last, cfg.gamma, cfg.lmbda
            )
            different = ~torch.eye(len(SEATS), dtype=torch.bool, device=did.device)
            ours = (centred - own)[:, :, None].expand(did.shape[:-1])
            lessons = {
                self.costs: (did[:, different], ours[:, different]),
                self.alignment: (state[:, different, :-1], returns[:, different]),
            }
            effects = sdi_ppo.Effects(
                effects.on_us / scale,
                effects.on_them / scale,
                effects.alignment / scale**2,
            )
            data = centred / scale, effects, last / scale**2, cfg.gamma, cfg.lmbda
            return data, lessons, repaid(played, effects.on_us, games.moves)

        def actor_losses(self, trajectory, old_log_ps):
            """PPO's clipped loss, as their method of this name, with our F_t."""
            data, cfg = trajectory.data, self.train_cfg
            for agent in self.agents:
                agent.train()
            log_ps, entropy = self.get_trajectory_log_ps(
                self.agents, data["obs"], data["actions"]
            )
            if old_log_ps is None:
                old_log_ps = log_ps.detach()
            ratios = (log_ps - old_log_ps).clamp(-10, 10).exp()
            clipped = ratios.clamp(1 - cfg.clip_range, 1 + cfg.clip_range)
            ratios, clipped = self.by_player(ratios), self.by_player(clipped)
            surrogates = torch.min(
                self.weights * clipped[..., :-1], self.weights * ratios[..., :-1]
            )
            losses = -surrogates.mean(dim=(0, 2))
            return {
                "losses": losses,
                "losses_1": losses,
                "losses_2": torch.zeros_like(losses).detach(),
                "log_ps": log_ps,
                "old_log_ps": old_log_ps,
                "entropy": self.by_player(entropy).mean(dim=(0, 2)),
            }

        def train_step(self, trajectory, agents, step, *args, **kwargs):
            cfg = self.train_cfg
            games = self.games(trajectory, kwargs["dones"])
            advantages = games.advantages
            shift, scale = advantages.mean(), advantages.std() + 1e-8
            if not cfg.normalize_advantages:
                shift, scale = torch.zeros_like(shift), torch.ones_like(scale)
            self.weights = (advantages - shift) / scale
            # Ours is a product of two effects. Dividing it by the spread of one batch would
            # blow it up whenever nobody eats in that batch.
            ones = torch.ones_like(advantages)[..., None]
            self.square.learn(ones, advantages.square())
            with torch.no_grad():
                spread = self.square(ones[0, 0, 0]).sqrt()
                data, lessons, answers = self.ledgers(games, spread)
            self.weights += beta * sdi_ppo.shaping(*data, parts, same_round)
            metrics = super().train_step(trajectory, agents, step, *args, **kwargs)
            metrics |= sdi_ppo.diagnostics(*data, beta, parts, same_round) | answers
            metrics |= {
                f"sdi/cost_{name}": cost
                for name, cost in zip(COSTS, self.costs.c.clone(), strict=True)
            }

            for regression, lesson in lessons.items():
                regression.learn(*lesson)
            self.recent.add(games)
            for update in range(settings["updates"]):
                games = self.recent.sample() if update else games
                values = self.critic(games.features, games.pictures)
                values = sdi_ppo.PlayerValues(*(x[:, :, :-1] for x in values))
                loss = sdi_ppo.player_loss(games.advantages, games.moves, values)
                self.critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg.clip_grad_norm
                )
                self.critic_optimizer.step()
                self.average.update_parameters(self.critic)
            if step % cfg.save_every == 0:
                folder = Path(cfg.checkpoint_dir) / train.wandb.run.id / f"step_{step}"
                torch.save(self.states(), folder / "sdi_critics.pt")
            return metrics | {"sdi/critic_loss": loss.detach()}

    return SDI
