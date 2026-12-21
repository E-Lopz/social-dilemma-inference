"""Our changes to AdAlign's code that can be checked without it."""

import torch

from sdi.training.commons_harvest import (
    APPLE,
    SEATS,
    ZAP,
    Games,
    RecentGames,
    Scene,
    apples_on_map,
    equality,
    forward_by_network,
    how_far,
    read_pictures,
    repaid,
    what_j_did,
)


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
