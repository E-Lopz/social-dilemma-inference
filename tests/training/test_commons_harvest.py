"""Our changes to AdAlign's code that can be checked without it."""

from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from sdi.training.commons_harvest import (
    APPLE,
    SEATS,
    ZAP,
    CoLearner,
    CoPlayer,
    Games,
    RecentGames,
    Scene,
    apples_on_map,
    co_player,
    equality,
    for_their_resume,
    forward_by_network,
    how_far,
    read_pictures,
    repaid,
    what_j_did,
    with_metrics,
    with_shaping,
)

CONFIG = Path(__file__).parents[2] / "configs" / "commons_harvest.yaml"


def test_equality():
    everyone = torch.full((7,), 3.0)
    one = torch.tensor([7.0, 0, 0, 0, 0, 0, 0])
    nobody = torch.zeros(7)
    result = equality(torch.stack([everyone, one, nobody]))
    torch.testing.assert_close(result[:2], torch.tensor([1.0, 1 / 7]))
    assert result[2].isnan()


def test_apples_are_counted_by_their_colour():
    world = torch.zeros(2, 144, 192, 3, dtype=torch.uint8)
    world[0, :3, :4] = torch.tensor(APPLE, dtype=torch.uint8)  # 12 pixels, 1 apple
    world[0, 50:53, 50:54] = torch.tensor(APPLE, dtype=torch.uint8)
    world[1, 0, 0] = torch.tensor((214, 88, 89), dtype=torch.uint8)  # another colour
    assert apples_on_map(world).tolist() == [2, 0]


class FakeNetwork(torch.nn.Module):
    """Adds its own number to the inputs, with one layer of fake keys and values."""

    def __init__(self, number: float) -> None:
        super().__init__()
        self.number = number
        self.calls = 0

    def forward(self, observations, actions, maps, full_seq, past, batched):
        self.calls += 1
        assert batched
        keys, values = past  # layers first
        output = observations.sum(dim=1, keepdim=True) + actions.sum() * 0 + self.number
        return output, {"k": keys + self.number, "v": values - self.number}


def test_every_player_gets_its_own_network_and_row():
    a, b = FakeNetwork(100.0), FakeNetwork(200.0)
    models = [a, b, a, a, b]
    observations = torch.arange(10.0).view(5, 2)
    actions = torch.zeros(5, 1)
    past = torch.arange(15.0).view(5, 3, 1), -torch.arange(15.0).view(5, 3, 1)
    logits, new = forward_by_network(
        models, observations, actions, None, "cpu", past_ks_vs=past
    )
    numbers = torch.tensor([m.number for m in models])
    torch.testing.assert_close(logits[:, 0], observations.sum(dim=1) + numbers)
    torch.testing.assert_close(new["k"], past[0] + numbers.view(5, 1, 1))
    torch.testing.assert_close(new["v"], past[1] - numbers.view(5, 1, 1))
    assert (a.calls, b.calls) == (1, 1)


def test_recent_games_stay_whole_and_old_ones_leave():
    torch.manual_seed(0)
    recent = RecentGames(size=3)
    for batch in range(5):
        # Every field of game g in this batch holds the number 10 * batch + g.
        number = 10 * batch + torch.arange(4.0)
        recent.add(Games(*[number[:, None].expand(4, 2).clone() for _ in range(5)]))
    seen = set()
    for _ in range(50):
        games = recent.sample()
        for field in games:
            assert field.shape == (4, 2)
            assert torch.equal(field, games.advantages)
        seen |= set(games.advantages[:, 0].tolist())
    assert seen == {10.0 * batch + game for batch in (2, 3, 4) for game in range(4)}


def scene_of_three():
    """Player 1 stands 2 cells in front of player 0 and 1 to the right, and looks at it.

    Player 0 sees 2 apples and player 1 sees 1. Nobody sees player 2, who is out.
    """
    pictures = torch.zeros(1, 3, 1, 88, 88, 3, dtype=torch.uint8)

    def draw(player, row, column, colour):
        cell = pictures[
            0, player, 0, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8
        ]
        cell[2:5, 2:6] = torch.tensor(colour, dtype=torch.uint8)

    for player in (0, 1):
        draw(player, 9, 5, (50, 100, 200))  # everyone sees itself in blue
    draw(0, 7, 6, SEATS[1])
    draw(1, 7, 6, SEATS[0])
    draw(0, 0, 0, APPLE)
    draw(0, 3, 10, APPLE)
    draw(1, 8, 5, APPLE)
    return read_pictures(pictures)


def test_pictures_show_who_is_where():
    scene = scene_of_three()
    assert scene.apples[0, :, 0].tolist() == [2, 1, 0]
    far = 99
    assert scene.distance[0, :, :, 0].tolist() == [
        [far, 3, far],
        [3, far, far],
        [far, far, far],
    ]
    hit = scene.in_beam[0, :, :, 0]
    assert hit.nonzero().tolist() == [[0, 1], [1, 0]]


def test_steps_that_lead_onto_an_apple():
    bites = scene_of_three().bites
    assert bites.shape == (1, 3, 8, 1)
    # Only player 1 has one next to it, in front.
    assert bites.nonzero().tolist() == [[0, 1, 1, 0]]


def test_meals_and_zaps_are_compared_with_the_policy():
    scene = scene_of_three()
    log_probs = torch.full((1, 3, 1, 8), 1 / 8).log()
    did = what_j_did(scene, log_probs, torch.tensor([[[ZAP], [1], [1]]]))
    # Player 1 eats the apple in front of it, at distance 3 from player 0, and doesn't zap.
    torch.testing.assert_close(did[0, 0, 1, 0], torch.tensor([0, 7 / 8, 0, 0, -2 / 8]))
    # Player 0 zaps player 1, who sees 1 apple. It has nothing to eat.
    torch.testing.assert_close(did[0, 1, 0, 0], torch.tensor([0, 0, 0, 0, 7 / 8]))
    # Nobody sees player 2. It would count as far away, but it has nothing to eat either.
    assert did[0, 0, 2, 0].tolist() == [0, 0, 0, 0, 0]
    assert how_far(scene)[0, 0, 2, 0].tolist() == [0, 0, 0, 1]


def test_the_features_average_to_zero_over_the_moves():
    scene = scene_of_three()
    torch.manual_seed(0)
    policy = torch.rand(1, 3, 1, 8).softmax(dim=-1)
    features = [
        what_j_did(scene, policy.log(), torch.full((1, 3, 1), move))
        for move in range(8)
    ]
    assert all(x.any() for x in features)
    average = sum(
        policy[:, None, ..., move, None] * features[move] for move in range(8)
    )
    torch.testing.assert_close(average, torch.zeros_like(average), atol=1e-6, rtol=0)


def test_what_players_do_is_counted_by_what_the_other_did_before():
    """Player 1 harms player 0 and gets help. Then player 0 zaps it, and it eats."""
    scene = Scene(*(x.repeat_interleave(2, dim=-1) for x in scene_of_three()))
    on_us = torch.zeros(1, 3, 3, 2)
    on_us[0, 0, 1], on_us[0, 1, 0] = -0.1, 0.1
    moves = torch.tensor([[[ZAP, ZAP], [0, 1], [ZAP, ZAP]]])
    rates = repaid(scene, on_us, moves)
    # In the first round there is no ledger yet. Player 2 sees nobody.
    assert rates["sdi/zaps_after_harm"] == 1
    assert rates["sdi/zaps_after_help"] == 0
    assert rates["sdi/meals_after_help"] == 1
    assert rates["sdi/meals_after_harm"].isnan()  # player 0 has nothing to eat


def test_a_resumed_run_starts_from_the_critic_and_regressions_of_its_last_checkpoint(
    tmp_path,
):
    class Theirs:
        """What our class uses of theirs when it is made."""

        def __init__(self, resume: bool) -> None:
            self.agents = [SimpleNamespace(device=torch.device("cpu"))]
            self.main_cfg = SimpleNamespace(hidden_size=8, resume=resume, run_id="abc")
            self.train_cfg = SimpleNamespace(checkpoint_dir=str(tmp_path))

    ours = with_shaping(None, Theirs, yaml.safe_load(CONFIG.read_text())["sdi"])
    torch.manual_seed(0)
    saved = {}
    for step in (500, 1000):
        old = ours(resume=False)
        with torch.no_grad():
            for weight in old.critic.parameters():
                weight.add_(step)
        old.average.update_parameters(old.critic)
        old.costs.learn(torch.randn(20, 5), torch.randn(20))
        old.alignment.learn(torch.randn(20, 8), torch.randn(20))
        folder = tmp_path / "abc" / f"step_{step}"
        folder.mkdir(parents=True)
        (folder / "agent.pt").touch()  # theirs, which tells their code to resume
        saved[step] = old.states()
        torch.save(saved[step], folder / "sdi_critics.pt")
    (tmp_path / "abc" / "step_1500").mkdir()  # not saved yet

    new = ours(resume=True)
    for name, state in new.states().items():
        for key, value in state.items():
            torch.testing.assert_close(value, saved[1000][name][key])
    for key, value in new.critic.state_dict().items():
        torch.testing.assert_close(value, saved[1000]["critic"][f"module.{key}"])
    fresh = ours(resume=False)
    assert not torch.equal(fresh.costs.c, new.costs.c)


def test_a_saved_agent_is_rewritten_for_their_resume(tmp_path):
    def agent() -> torch.nn.ModuleDict:
        parts = ("actor", "critic", "target", "ss_module")
        return torch.nn.ModuleDict({name: torch.nn.Linear(3, 2) for name in parts})

    saved, path = agent(), tmp_path / "agent.pt"
    torch.save(saved.state_dict(), path)  # as their save_checkpoint does
    for_their_resume(path)
    loaded, networks = agent(), torch.load(path)
    for name in ("actor", "critic", "target"):  # as their resume does
        loaded[name].load_state_dict(networks[f"{name}_state_dict"])
        for key, value in loaded[name].state_dict().items():
            torch.testing.assert_close(value, saved[name].state_dict()[key])


def test_co_players_take_the_last_seats_and_only_the_learner_learns(tmp_path):
    class Agent(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self) -> None:
            super().__init__()
            self.actor = torch.nn.Linear(2, 2)

    saved = {name: Agent() for name in ("adalign", "ppo")}
    for name, agent in saved.items():
        torch.save(agent.state_dict(), tmp_path / f"{name}.pt")
    learner, seen = Agent(), {}

    class Theirs:
        def __init__(self) -> None:
            self.agents, self.num_agents, self.batch_size = [learner] * 7, 7, 1
            self.main_cfg = SimpleNamespace()
            self.trajectory_len = self.cxt_len = 15
            self.agent_types = [0] * 7  # as their loop sets it without past copies

        def train_step(self, trajectory, agents, step, *args, **kwargs):
            seen["types"] = list(self.agent_types)
            return {}

    assert co_player("ppo:3:/a/b:c/agent.pt") == CoPlayer(
        "ppo", 3, Path("/a/b:c/agent.pt")
    )
    co_players = (
        CoPlayer("adalign", 3, tmp_path / "adalign.pt"),
        CoPlayer("ppo", 2, tmp_path / "ppo.pt"),
    )
    train = SimpleNamespace(instantiate_agent=lambda cfg: Agent())
    algorithm = with_metrics(train, Theirs, co_players)()
    seats = algorithm.agents
    assert seats[:2] == [learner, learner]
    assert seats[2] is seats[3] is seats[4] and seats[5] is seats[6]
    for seat, name in ((2, "adalign"), (5, "ppo")):
        torch.testing.assert_close(seats[seat].actor.weight, saved[name].actor.weight)
        assert not any(w.requires_grad for w in seats[seat].parameters())

    # In every round, seats 0 and 1 get 1 apple, AdAlign's seats 2 and PPO's 3.
    rewards = torch.tensor([1.0, 1, 2, 2, 2, 3, 3])[:, None].expand(7, 4)
    actions = torch.zeros(7, 5)
    actions[5:, 1:] = ZAP
    trajectory = SimpleNamespace(data={"rewards": rewards, "actions": actions})
    algorithm.world = torch.zeros(1, 144, 192, 3, dtype=torch.uint8)
    metrics = algorithm.train_step(trajectory, seats, 0, dones=torch.zeros(1))
    assert seen["types"] == [0, 0, 1, 1, 1, 1, 1]
    for name, apples in (("learner", 1), ("adalign", 2), ("ppo", 3)):
        assert metrics[f"game/return_{name}"] == 1000 * apples
    assert metrics["game/zaps_ppo"] == 1 and metrics["game/zaps_learner"] == 0


def test_co_learners_learn_from_their_own_seats_with_their_own_settings(tmp_path):
    class Agent(torch.nn.Module):
        device = torch.device("cpu")

        def __init__(self) -> None:
            super().__init__()
            self.actor = torch.nn.Linear(2, 2)

    learner, cfgs, ran = Agent(), [], []

    class Theirs:
        def __init__(
            self,
            *,
            env,
            agents,
            main_cfg,
            train_cfg,
            sum_rewards,
            clip_grad_norm,
            replay_buffer,
        ) -> None:
            self.env, self.agents, self.main_cfg = env, agents, main_cfg
            self.train_cfg, self.sum_rewards = train_cfg, sum_rewards
            self.clip_grad_norm, self.replay_buffer = clip_grad_norm, replay_buffer
            self.num_agents, self.batch_size = len(agents), 1
            self.trajectory_len = self.cxt_len = 15
            self.agent_types = [0] * 7  # as their loop sets it without past copies

        def train_step(self, trajectory, agents, step, *args, **kwargs):
            ran.append((self, list(self.agent_types), agents[0], kwargs))
            return {"actor_loss": torch.tensor(float(len(ran)))}

    def instantiate_agent(cfg):
        cfgs.append(cfg)
        return Agent()

    train = SimpleNamespace(
        instantiate_agent=instantiate_agent,
        wandb=SimpleNamespace(run=SimpleNamespace(id="run")),
    )
    co_learners = (
        CoLearner("adalign", 3, Theirs, {"training.actor_loss_mode": "integrated_aa"}),
        CoLearner("ppo", 3, Theirs, {"training.kl_threshold": 0.01}),
    )
    main_cfg = {"training": {"actor_loss_mode": "naive", "kl_threshold": 0.05}}
    host = with_metrics(train, Theirs, co_learners=co_learners, name="sdi")(
        env="env",
        agents=[learner] * 7,
        main_cfg=main_cfg,
        train_cfg=SimpleNamespace(save_every=500, checkpoint_dir=str(tmp_path)),
        sum_rewards=False,
        clip_grad_norm=10,
        replay_buffer="buffer",
    )

    seats = host.agents
    assert seats[0] is learner
    assert seats[1] is seats[2] is seats[3] and seats[4] is seats[5] is seats[6]
    assert len({id(learner), id(seats[1]), id(seats[4])}) == 3

    assert main_cfg == {"training": {"actor_loss_mode": "naive", "kl_threshold": 0.05}}
    assert host.main_cfg is main_cfg
    (_, adalign, _), (_, ppo, _) = host.updates[0], host.updates[1]
    assert adalign.main_cfg["training"] == {
        "actor_loss_mode": "integrated_aa",
        "kl_threshold": 0.05,
    }
    assert ppo.main_cfg["training"] == {
        "actor_loss_mode": "naive",
        "kl_threshold": 0.01,
    }
    # Each new agent is built from its own method's config.
    assert cfgs == [adalign.main_cfg, ppo.main_cfg]
    for update, agent in ((adalign, seats[1]), (ppo, seats[4])):
        assert update.env == "env" and update.replay_buffer == "buffer"
        assert update.clip_grad_norm == 10 and update.sum_rewards is False
        assert update.agents[0] is agent

    (step_dir := tmp_path / "run" / "step_500").mkdir(parents=True)
    # In every round, seat 0 gets 1 apple, AdAlign's seats 2 and PPO's 3.
    rewards = torch.tensor([1.0, 2, 2, 2, 3, 3, 3])[:, None].expand(7, 4)
    trajectory = SimpleNamespace(
        data={"rewards": rewards, "actions": torch.zeros(7, 5)}
    )
    host.world = torch.zeros(1, 144, 192, 3, dtype=torch.uint8)
    metrics = host.train_step(trajectory, host.agents, 500, dones=torch.zeros(1))

    assert [(who, types, agent) for who, types, agent, _ in ran] == [
        (host, [0, 1, 1, 1, 1, 1, 1], learner),
        (adalign, [1, 0, 0, 0, 1, 1, 1], seats[1]),
        (ppo, [1, 1, 1, 1, 0, 0, 0], seats[4]),
    ]
    assert all("dones" in kwargs for *_, kwargs in ran)
    assert metrics["actor_loss"] == 1
    assert metrics["adalign/actor_loss"] == 2 and metrics["ppo/actor_loss"] == 3
    for name, apples in (("sdi", 1), ("adalign", 2), ("ppo", 3)):
        assert metrics[f"game/return_{name}"] == 1000 * apples
    for name, agent in (("adalign", seats[1]), ("ppo", seats[4])):
        saved = torch.load(step_dir / f"agent_{name}.pt")
        torch.testing.assert_close(saved["actor.weight"], agent.actor.weight)
    files = sorted(tmp_path.rglob("*"))

    host.train_step(trajectory, host.agents, 501, dones=torch.zeros(1))
    assert sorted(tmp_path.rglob("*")) == files
