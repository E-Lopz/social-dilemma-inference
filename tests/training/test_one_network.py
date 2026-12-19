"""The network's training, against the exact solver."""

import torch

from sdi.agents.one_network import OneNetwork
from sdi.inference.machine_planner import MachinePlanner
from sdi.inference.machine_worlds import make_world
from sdi.inference.machines import named_rules
from sdi.inference.round_game import RoundGame, round_game
from sdi.training.experiment import make_env
from sdi.training.one_network import Recipe, targets, train


def tiny(names: list[str]):
    env = make_env(
        "prisoners_dilemma", payoffs=dict(R=2, S=-1, T=3, P=0), n_rounds=5, noise=0.05
    )
    game: RoundGame = round_game(env)
    machines = named_rules(game, names)
    world = make_world(
        env, game, machines, hazard=0.05, noise=0.05, device="cpu", seed=0
    )
    exact = MachinePlanner(game, machines, alpha=0.2, hazard=0.05, depth=6)
    return world, exact


def test_read_one_is_read():
    net = OneNetwork(5, 2, 16)
    x, z = torch.randn(7, 5), torch.randn(7, 16)
    torch.testing.assert_close(
        net.read_one(x, z), net.read(x[:, None], z[None])[0][:, 0]
    )


def test_targets_with_one_opponent_are_the_bellman_backup():
    """Against one opponent whose next act the network gets wrong or right, the target after
    the last observation, from which no sampled game goes on, is the backup by hand."""
    world, _ = tiny(["TFT"])
    net = OneNetwork(5, 2, 16)
    obs = torch.tensor([[0, 1, 4, 2]])
    played = torch.zeros(1, 3, dtype=torch.long)
    y = targets(world, net, obs, played, torch.ones(1, 3), alpha=0.2)
    z, memory = net.read(world.views[obs])
    answer = net.next(z[:, -1]).softmax(-1)[0]
    by_act = torch.zeros(2)
    for x0 in (0, 1):
        for x1 in (0, 1):
            then, _, paid = world.ahead(*torch.tensor([[4], [x0], [x1]]))
            read = net.read(world.views[then], memory)[0][:, 0]
            pi = net.act(read).softmax(-1)
            v = (pi * (net.values(read) - 0.2 * (2 * pi).log())).sum()
            by_act[x0] += (answer[x1] * (paid + world.gamma * v)).item()
    torch.testing.assert_close(y[0, 3], world.errors @ by_act, atol=1e-5, rtol=1e-5)


def test_the_network_learns_the_exact_agent():
    """Two opponents, an unkind one and a reciprocator: after a short training the
    network predicts and plays as the exact agent does."""
    world, exact = tiny(["AllD", "TFT"])
    recipe = Recipe(
        iterations=400, batch=128, steps=16, updates=4, lr=3e-3, follow=0.1, hidden=32
    )
    net = train(world, recipe, alpha=0.2, seed=0)
    rounds = [(0, 0), (1, 0), (0, 1), (0, 0)]
    belief, memory, obs = exact.start(1), None, 0
    for x0, x1 in rounds:
        with torch.no_grad():
            log_pi, log_next, memory = net(world.views[torch.tensor([[obs]])], memory)
        policy = log_pi[0, 0].exp()
        want = torch.as_tensor(exact.policy(belief)[0], dtype=torch.float32)
        torch.testing.assert_close(policy, want, atol=0.15, rtol=0)
        said = exact.predict(belief)[0, 0]
        torch.testing.assert_close(log_next[0, 0].exp(), said, atol=0.06, rtol=0)
        belief = exact.update(belief, [x0], [x1])
        obs = 1 + 2 * x0 + x1
