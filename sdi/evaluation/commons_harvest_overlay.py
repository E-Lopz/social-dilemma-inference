"""What a Commons Harvest video shows on top of the map, and the data it needs.

Melting Pot gives the picture of the whole map, not where the players are. Each player has a
colour of its own (``SEATS``), so a player is the 8 x 8 pixel cell of the map that holds most
pixels of its colour. Who ate an apple is the player standing where an apple vanished.

Everything drawn on top of the map is drawn at the size of the video and anti-aliased: a
``Pen`` draws a small piece at four times the size and shrinks it. The map itself is only
enlarged by a whole number, with nearest-neighbour, so its pixels stay sharp.

A ``Game`` is everything a video needs, and what ``gameG_frames.npz`` stores. Rounds are
counted as in the maps: ``rewards[t]`` is what the players got going from the map of round t
to that of round t + 1.
"""

import itertools
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sdi.training.commons_harvest import APPLE, CELL, PIXELS_PER_APPLE, SEATS

ABSENT = -1
SS = 4  # a Pen draws this many times larger, then shrinks
INK = (25, 25, 25)  # #191919
GREY = (102, 102, 102)  # #666666
RULE = (217, 217, 217)
BOT_RING = (10, 165, 160)
COST = (214, 60, 60)  # #d63c3c
GIFT = (37, 125, 225)  # #257de0
BEAM = (252, 252, 106)
GROUND = (158, 194, 101)  # where apples regrow
LOST = (150, 25, 25)
CROSS = (130, 130, 130)
EAT_LIFE, ZAP_LIFE, PATCH_LIFE = 1.0, 1.0, 2.0  # seconds of video
WINDOW = 15  # rounds that an arrow adds up
# Sums of the ledger over WINDOW rounds, in apples. Of all of them for one focus player in
# a game (n = 5940), 5% are above ARROW_MIN, and ARROW_FULL is the 99th percentile.
ARROW_MIN, ARROW_FULL = 0.2, 1.5
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"
FALLBACK_FONT = "DejaVuSans.ttf"


@dataclass
class Game:
    """One recorded game of N players.

    Attributes:
        worlds: the maps, ``(T, H, W, 3)`` as uint8.
        apples_left: apples on each map, ``(T,)``.
        positions: cell ``(row, column)`` of each player, ``(T, N, 2)``; ``ABSENT`` if the
            player is out of the game or was not found.
        rewards: apples eaten by each player in each round, ``(T, N)``.
        focal: which players are ours, ``(N,)``.
        colours: each player's colour, ``(N, 3)``.
        ledger: what co-player j's move did to player i, ``(T, N, N)`` in apples, or None.
        kind: ``self_play`` or the scenario, or "" if unknown.
    """

    worlds: np.ndarray
    apples_left: np.ndarray
    positions: np.ndarray
    rewards: np.ndarray
    focal: np.ndarray
    colours: np.ndarray
    ledger: np.ndarray | None = None
    kind: str = ""

    @property
    def rounds(self) -> int:
        return len(self.worlds)

    @property
    def players(self) -> int:
        return self.positions.shape[1]


def cells_of(worlds: np.ndarray) -> np.ndarray:
    """The maps cut in cells, ``(T, rows, columns, CELL, CELL, 3)``."""
    t, h, w = worlds.shape[:3]
    rows, columns = h // CELL, w // CELL
    cut = worlds.reshape(t, rows, CELL, columns, CELL, 3)
    return cut.transpose(0, 1, 3, 2, 4, 5)


def apple_cells(worlds: np.ndarray) -> np.ndarray:
    """Which cells hold an apple, ``(T, rows, columns)`` booleans."""
    count = (cells_of(worlds) == APPLE).all(axis=-1).sum(axis=(-1, -2))
    return count == PIXELS_PER_APPLE


def find_positions(worlds: np.ndarray, players: int = len(SEATS)) -> np.ndarray:
    """Cell ``(row, column)`` of each player on each map, ``(T, N, 2)``; ``ABSENT`` if unseen."""
    cells = cells_of(worlds)
    positions = np.full((len(worlds), players, 2), ABSENT, dtype=np.int16)
    for i in range(players):
        count = (cells == SEATS[i]).all(axis=-1).sum(axis=(-1, -2))
        flat = count.reshape(len(worlds), -1)
        best = flat.argmax(axis=1)
        found = flat.max(axis=1) > 0
        row, column = np.divmod(best, count.shape[2])
        positions[found, i] = np.stack([row, column], axis=1)[found]
    return positions


def infer_rewards(worlds: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Apples eaten by each player in each round, ``(T, N)``: the last round has none.

    An apple that is on the map of round t and not on that of round t + 1 was eaten by the
    player who stands there in round t + 1.
    """
    apples = apple_cells(worlds)
    rewards = np.zeros((len(worlds), positions.shape[1]))
    gone = apples[:-1] & ~apples[1:]
    for t, row, column in zip(*np.nonzero(gone), strict=True):
        at = (positions[t + 1] == (row, column)).all(axis=1)
        rewards[t, at] += 1
    return rewards


def patches_of(world: np.ndarray) -> list[np.ndarray]:
    """The patches: 8-connected groups of the cells that hold apples, each a ``(K, 2)`` array."""
    todo = {tuple(cell) for cell in np.argwhere(apple_cells(world[None])[0])}
    patches = []
    while todo:
        stack, patch = [todo.pop()], []
        while stack:
            row, column = stack.pop()
            patch.append((row, column))
            for step in itertools.product((-1, 0, 1), repeat=2):
                near = (row + step[0], column + step[1])
                if near in todo:
                    todo.remove(near)
                    stack.append(near)
        patches.append(np.array(sorted(patch)))
    return sorted(patches, key=lambda cells: tuple(cells[0]))


def patch_losses(worlds: np.ndarray, patches: list[np.ndarray]) -> list[int]:
    """The first round in which each patch has no apple left, or -1 if it never does."""
    apples = apple_cells(worlds)
    lost = []
    for cells in patches:
        left = apples[:, cells[:, 0], cells[:, 1]].any(axis=1)
        gone = np.flatnonzero(~left)
        lost.append(int(gone[0]) if len(gone) else -1)
    return lost


def save_game(game: Game, path: Path) -> None:
    """Writes ``game`` to ``path`` (``gameG_frames.npz``)."""
    extra = {} if game.ledger is None else {"ledger": game.ledger}
    np.savez_compressed(
        path,
        worlds=game.worlds,
        apples_left=game.apples_left,
        positions=game.positions,
        rewards=game.rewards,
        focal=game.focal,
        colours=game.colours,
        kind=game.kind,
        **extra,
    )


def load_game(path: Path) -> Game:
    """Reads a ``gameG_frames.npz``. Older files miss what is found again from the maps."""
    with np.load(path) as saved:
        data = {key: saved[key] for key in saved.files}
    worlds = data["worlds"]
    positions = data.get("positions", find_positions(worlds))
    n = positions.shape[1]
    return Game(
        worlds=worlds,
        apples_left=data["apples_left"],
        positions=positions,
        rewards=data.get("rewards", infer_rewards(worlds, positions)),
        focal=data.get("focal", np.ones(n, dtype=bool)),
        colours=data.get("colours", np.array(SEATS[:n])),
        ledger=data.get("ledger"),
        kind=str(data["kind"]) if "kind" in data else "",
    )


# --- drawing -------------------------------------------------------------------------------


@cache
def font(size: int) -> ImageFont.FreeTypeFont:
    """Helvetica at ``size`` pixels, or DejaVu Sans if this machine has no Helvetica."""
    return ImageFont.truetype(
        HELVETICA if Path(HELVETICA).exists() else FALLBACK_FONT, size
    )


class Pen:
    """Anti-aliased drawing in a box of a picture: draws ``SS`` times larger, then shrinks.

    Coordinates are those of the picture. Use it as ``with Pen(picture, box) as pen:``.
    """

    def __init__(self, picture: Image.Image, box: tuple[float, float, float, float]):
        x0, y0, x1, y1 = (int(v) for v in box)
        self.picture = picture
        self.x0, self.y0 = max(x0, 0), max(y0, 0)
        self.x1, self.y1 = min(x1 + 1, picture.width), min(y1 + 1, picture.height)
        size = (max(self.x1 - self.x0, 1) * SS, max(self.y1 - self.y0, 1) * SS)
        self.layer = Image.new("RGBA", size, (255, 255, 255, 0))
        self.draw = ImageDraw.Draw(self.layer)

    def __enter__(self) -> "Pen":
        return self

    def __exit__(self, *error) -> None:
        if error[0] is None and self.x1 > self.x0 and self.y1 > self.y0:
            size = (self.x1 - self.x0, self.y1 - self.y0)
            small = self.layer.resize(size, Image.Resampling.LANCZOS)
            self.picture.paste(small, (self.x0, self.y0), small)

    def point(self, xy: tuple[float, float]) -> tuple[float, float]:
        return (xy[0] - self.x0) * SS, (xy[1] - self.y0) * SS

    def line(self, points, width: float, colour, alpha: float = 1.0) -> None:
        """A polyline with round ends."""
        fill = (*colour, round(255 * alpha))
        scaled = [self.point(p) for p in points]
        w = max(round(width * SS), 1)
        self.draw.line(scaled, fill=fill, width=w, joint="curve")
        for x, y in (scaled[0], scaled[-1]):
            self.draw.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=fill)

    def ring(self, centre, radius: float, width: float, colour, alpha: float = 1.0):
        x, y = self.point(centre)
        r, w = radius * SS, max(round(width * SS), 1)
        fill = (*colour, round(255 * alpha))
        self.draw.ellipse((x - r, y - r, x + r, y + r), outline=fill, width=w)

    def dot(self, centre, radius: float, colour, alpha: float = 1.0) -> None:
        x, y = self.point(centre)
        r = radius * SS
        self.draw.ellipse(
            (x - r, y - r, x + r, y + r), fill=(*colour, round(255 * alpha))
        )

    def polygon(self, points, colour, alpha: float = 1.0) -> None:
        fill = (*colour, round(255 * alpha))
        self.draw.polygon([self.point(p) for p in points], fill=fill)

    def pill(self, box, fill, outline, alpha: float = 1.0) -> None:
        """A rounded rectangle ``(x0, y0, x1, y1)``."""
        x0, y0 = self.point(box[:2])
        x1, y1 = self.point(box[2:])
        self.draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=(y1 - y0) / 2,
            fill=(*fill, round(255 * alpha)),
            outline=(*outline, round(255 * alpha)),
            width=SS,
        )

    def text(self, xy, text: str, size: int, colour, alpha: float = 1.0, halo: int = 0):
        """Centred text, with a white outline ``halo`` pixels wide."""
        a = round(255 * alpha)
        self.draw.text(
            self.point(xy),
            text,
            (*colour, a),
            font(size * SS),
            anchor="mm",
            stroke_width=halo * SS,
            stroke_fill=(255, 255, 255, a),
        )


@dataclass(frozen=True)
class View:
    """Where a game's map is in the picture: top left corner and whole-number scale."""

    x: int
    y: int
    scale: int

    @property
    def cell(self) -> int:
        return CELL * self.scale

    def centre(self, row: float, column: float) -> tuple[float, float]:
        return self.x + (column + 0.5) * self.cell, self.y + (row + 0.5) * self.cell


def draw_world(picture: Image.Image, world: np.ndarray, view: View) -> None:
    """The map, every pixel a square of ``view.scale`` pixels."""
    size = (world.shape[1] * view.scale, world.shape[0] * view.scale)
    picture.paste(
        Image.fromarray(world).resize(size, Image.Resampling.NEAREST), (view.x, view.y)
    )


def ring_colour(game: Game, i: int) -> tuple[int, int, int]:
    """Dark for our players, teal for the bots."""
    return INK if game.focal[i] else BOT_RING


def draw_rings(
    picture: Image.Image, game: Game, r: int, view: View, focus: int
) -> None:
    """A ring around each player; in self-play the focus player's is thick."""
    cell = view.cell
    selfplay = bool(game.focal.all())
    for i in range(game.players):
        row, column = game.positions[r, i]
        if row == ABSENT:
            continue
        x, y = view.centre(row, column)
        thick = selfplay and i == focus
        width = cell * (0.2 if thick else 0.09)
        radius = cell * 0.8
        reach = radius + width
        box = (x - reach, y - reach, x + reach, y + reach)
        with Pen(picture, box) as pen:
            pen.ring((x, y), radius, width + 3, (255, 255, 255), 0.85)
            pen.ring((x, y), radius, width, ring_colour(game, i))


def label_box(
    view: View, cell: np.ndarray, text: str
) -> tuple[float, float, float, float]:
    """Where the label ``text`` goes: above a cell, or below it at the top of the map."""
    size = round(view.cell * 0.42)
    width = font(size).getlength(text) + size
    height = size * 1.7
    x, y = view.centre(*cell)
    y -= view.cell * 1.15 + height / 2
    if y - height / 2 < view.y:
        y += view.cell * 2.3 + height
    x = min(max(x, view.x + width / 2), view.x + 192 * view.scale - width / 2)
    return x - width / 2, y - height / 2, x + width / 2, y + height / 2


def draw_names(
    picture: Image.Image, game: Game, r: int, view: View, focus: int, name: str
) -> tuple[float, float, float, float] | None:
    """The name of the agent over the focus player of a self-play game; returns its box."""
    if not game.focal.all() or game.positions[r, focus, 0] == ABSENT:
        return None
    box = label_box(view, game.positions[r, focus], name)
    size = round(view.cell * 0.42)
    with Pen(picture, box) as pen:
        pen.pill(box, (255, 255, 255), INK, 0.95)
        pen.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), name, size, INK)
    return box


def arrow_sums(game: Game, r: int, focus: int) -> np.ndarray:
    """What each co-player's moves did to the focus player in the last ``WINDOW`` rounds."""
    assert game.ledger is not None
    return game.ledger[max(0, r - WINDOW + 1) : r + 1, focus, :].sum(axis=0)


def bend_of(start, end, others, radius: float) -> float:
    """How far to bend the arrow sideways, so that it passes no other player's ring."""
    start, end = np.array(start), np.array(end)
    side = np.array([-(end - start)[1], (end - start)[0]])
    side = side / max(np.linalg.norm(side), 1e-9)
    best, best_hits = 0.0, None
    for factor in (0, 1, -1, 2, -2, 3, -3):
        offset = factor * radius
        control = (start + end) / 2 + side * offset * 2
        t = np.linspace(0, 1, 24)[:, None]
        curve = (1 - t) ** 2 * start + 2 * t * (1 - t) * control + t**2 * end
        hits = sum(
            (np.linalg.norm(curve - np.array(o), axis=1) < radius).any() for o in others
        )
        if best_hits is None or hits < best_hits:
            best, best_hits = offset, hits
        if hits == 0:
            break
    return best


def draw_arrows(
    picture: Image.Image,
    game: Game,
    r: int,
    view: View,
    focus: int,
) -> None:
    """Arrows from the co-players to the focus player: red if they cost it apples."""
    sums = arrow_sums(game, r, focus)
    here = {
        i: np.array(view.centre(*game.positions[r, i]))
        for i in range(game.players)
        if game.positions[r, i, 0] != ABSENT
    }
    if focus not in here:
        return
    ring = view.cell * 0.8
    for j, total in enumerate(sums):
        if j == focus or j not in here or abs(total) < ARROW_MIN:
            continue
        direction = here[focus] - here[j]
        length = np.linalg.norm(direction)
        if length < 2.8 * ring:
            continue
        unit = direction / length
        start = here[j] + unit * ring * 1.1
        end = here[focus] - unit * ring * 1.1
        others = [p for i, p in here.items() if i not in (j, focus)]
        bend = bend_of(start, end, others, ring)
        control = (start + end) / 2 + np.array([-unit[1], unit[0]]) * bend * 2
        width = view.cell * (0.1 + 0.25 * min(abs(total) / ARROW_FULL, 1))
        head = max(width * 2.6, view.cell * 0.5)
        tangent = end - control
        tangent = tangent / np.linalg.norm(tangent)
        base = end - tangent * head
        t = np.linspace(0, 1, 30)[:, None]
        curve = (1 - t) ** 2 * start + 2 * t * (1 - t) * control + t**2 * base
        normal = np.array([-tangent[1], tangent[0]])
        colour = COST if total < 0 else GIFT
        points = np.vstack([curve, end, start])
        pad = head + width
        box = (*(points.min(axis=0) - pad), *(points.max(axis=0) + pad))
        with Pen(picture, box) as pen:
            pen.line(curve, width, colour, 0.9)
            pen.polygon(
                [end, base + normal * head * 0.55, base - normal * head * 0.55],
                colour,
                0.9,
            )


# --- events --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """Something that happens in a round: ``eat``, ``zap`` or ``patch`` (a patch is lost)."""

    kind: str
    round: int
    player: int = -1
    cell: tuple[int, int] = (0, 0)
    patch: int = -1
    value: int = 1


def events_of(game: Game, patches: list[np.ndarray]) -> list[Event]:
    """The events of a game, each in the first round whose map shows it."""
    events = []
    for t in range(game.rounds - 1):
        for i in range(game.players):
            here, before = game.positions[t + 1, i], game.positions[t, i]
            if game.rewards[t, i] > 0:
                cell = here if here[0] != ABSENT else before
                if cell[0] != ABSENT:
                    value = int(game.rewards[t, i])
                    events.append(Event("eat", t + 1, i, tuple(cell), value=value))
            if here[0] == ABSENT and before[0] != ABSENT:
                events.append(Event("zap", t + 1, i, tuple(before)))
    for k, lost in enumerate(patch_losses(game.worlds, patches)):
        if lost > 0:
            events.append(Event("patch", lost, patch=k))
    return sorted(events, key=lambda event: event.round)


def hull_of(points: np.ndarray) -> np.ndarray:
    """The convex hull of 2-D ``points``, in order (Andrew's monotone chain)."""
    pts = sorted({tuple(p) for p in points.tolist()})

    def turn(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence):
        chain: list[tuple[float, float]] = []
        for p in sequence:
            while len(chain) >= 2 and turn(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def draw_event(
    picture: Image.Image,
    event: Event,
    age: float,
    game: Game,
    patches: list[np.ndarray],
    view: View,
    avoid: tuple[float, float, float, float] | None = None,
) -> None:
    """One event, ``age`` of its life old (0 new, 1 gone): it fades, and a ``+1`` rises.

    A ``+1`` is left out where it would cover the box ``avoid``.
    """
    alpha = 1 - age
    cell = view.cell
    if event.kind == "patch":
        cells = patches[event.patch]
        corners = np.concatenate(
            [cells + (dy, dx) for dy in (0, 1) for dx in (0, 1)]
        ).astype(float)
        hull = hull_of(corners[:, ::-1])
        centre = hull.mean(axis=0)
        hull = centre + (hull - centre) * 1.0 + np.sign(hull - centre) * 0.3
        points = [(view.x + x * cell, view.y + y * cell) for x, y in hull]
        top = (min(p[0] for p in points) + max(p[0] for p in points)) / 2
        size = round(cell * 0.5)
        label = (top, max(min(p[1] for p in points) - size * 1.7, view.y + size))
        pad = cell
        box = (
            min(p[0] for p in points) - pad,
            label[1] - size,
            max(p[0] for p in points) + pad,
            max(p[1] for p in points) + pad,
        )
        width = font(size).getlength("patch lost") + size
        with Pen(picture, box) as pen:
            pen.line([*points, points[0]], cell * 0.14, LOST, alpha)
            pen.pill(
                (
                    label[0] - width / 2,
                    label[1] - size,
                    label[0] + width / 2,
                    label[1] + size,
                ),
                (255, 255, 255),
                LOST,
                alpha,
            )
            pen.text(label, "patch lost", size, LOST, alpha)
        return
    x, y = view.centre(*event.cell)
    if event.kind == "zap":
        half = cell * 0.4
        with Pen(
            picture, (x - half * 2, y - half * 2, x + half * 2, y + half * 2)
        ) as pen:
            pen.line(
                [(x - half, y - half), (x + half, y + half)], cell * 0.16, CROSS, alpha
            )
            pen.line(
                [(x - half, y + half), (x + half, y - half)], cell * 0.16, CROSS, alpha
            )
        return
    size = round(cell * 0.8)
    top = max(y - cell * 1.2 - age * cell * 1.4, view.y + size)  # inside the map
    if (
        avoid
        and avoid[0] < x + cell
        and x - cell < avoid[2]
        and avoid[1] < top + size / 2
        and top - size / 2 < avoid[3]
    ):
        return
    colour = tuple(int(c) for c in game.colours[event.player])
    with Pen(picture, (x - cell * 2, top - size, x + cell * 2, top + size)) as pen:
        pen.text(
            (x, top), f"+{event.value}", size, colour, alpha, halo=max(cell // 8, 2)
        )


# --- panels --------------------------------------------------------------------------------


def apple_sprite(world: np.ndarray) -> np.ndarray:
    """The pixels of one cell of ``world`` that holds an apple."""
    row, column = np.argwhere(apple_cells(world[None])[0])[0]
    return cells_of(world[None])[0, row, column]


def legend_items(
    game: Game, arrows: bool, generic: bool = False, agent: str = "our agent"
) -> list[tuple[str, str]]:
    """``(kind, text)`` of each line of the legend.

    ``generic`` words the rings for a video of two agents, where none is "ours".
    """
    items = [
        ("apple", "Apple"),
        ("ground", "Ground where apples regrow"),
        ("beam", "Zap beam: the player it hits is out for a few rounds"),
    ]
    if generic:
        items += [
            ("focus", "Thick ring: the player we follow (arrows point to it)"),
            ("ours", "Thin rings: the other six, copies of the same agent"),
        ]
    elif game.focal.all():
        items += [
            ("focus", f"{agent[0].upper() + agent[1:]}, which the arrows point to"),
            ("ours", f"Other copies of {agent}"),
        ]
    else:
        zaps = {
            "commons_harvest__open_0": " and zap",
            "commons_harvest__open_1": " and never zap",
        }
        bots = "Bots that harvest greedily" + zaps.get(game.kind, "")
        items += [("ours", "Our players"), ("bot", bots)]
    if arrows:
        items += [
            ("cost", "Cost our agent apples (our critic's estimate, last 15 rounds)"),
            (
                "gift",
                "Left apples to our agent (our critic's estimate, last 15 rounds)",
            ),
        ]
    return items


def draw_legend(
    picture: Image.Image,
    game: Game,
    items: list[tuple[str, str]],
    box: tuple[float, float, float],
    row: float,
    size: int,
    columns: int = 1,
) -> float:
    """The legend in ``columns`` columns, from ``box`` = ``(x, y, width)``. Returns the y below it."""
    x, y, width = box
    draw = ImageDraw.Draw(picture)
    sw = int(row * 0.78)
    rows = -(-len(items) // columns)
    for k, (kind, text) in enumerate(items):
        column, line = divmod(k, rows)
        left = int(x + column * width / columns)
        mid = y + (line + 0.5) * row
        square = (left, int(mid - sw / 2), left + sw, int(mid - sw / 2) + sw)
        if kind == "apple":
            cell = Image.fromarray(apple_sprite(game.worlds[0]))
            picture.paste(cell.resize((sw, sw), Image.Resampling.NEAREST), square[:2])
            draw.rectangle(square, outline=RULE)
        elif kind in ("ground", "beam"):
            draw.rectangle(
                square, fill=GROUND if kind == "ground" else BEAM, outline=RULE
            )
        elif kind in ("focus", "ours", "bot"):
            colour = BOT_RING if kind == "bot" else INK
            width_ = sw * (0.2 if kind == "focus" else 0.1)
            around = (left - 2, mid - sw / 2 - 2, left + sw + 2, mid + sw / 2 + 2)
            with Pen(picture, around) as pen:
                pen.ring((left + sw / 2, mid), sw / 2 - width_ / 2, width_, colour)
        else:
            colour = COST if kind == "cost" else GIFT
            head, end = sw * 0.55, left + sw * 1.4
            with Pen(picture, (left - 2, mid - sw / 2, end + 2, mid + sw / 2)) as pen:
                pen.line([(left, mid), (end - head, mid)], sw * 0.2, colour)
                tip = [(end, mid), (end - head, mid - head * 0.55)]
                pen.polygon([*tip, (end - head, mid + head * 0.55)], colour)
        draw.text((left + row * 1.65, mid), text, INK, font(size), anchor="lm")
    return y + rows * row


def draw_chart(
    picture: Image.Image,
    box: tuple[int, int, int, int],
    series: list[tuple[np.ndarray, tuple[int, int, int], str | None]],
    upto: int,
    rounds: int,
    top: float,
    title: str,
    size: int,
) -> None:
    """Lines of ``values[: upto + 1]`` against the round, in ``box`` (left, top, right, bottom).

    ``series`` is ``(values, colour, label)``; a label is written under the title, in the
    colour of its line.
    """
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(picture)
    draw.text((x0, y0), title, INK, font(size), anchor="la")
    label_x = x1
    for _, colour, label in reversed(series):
        if label:
            width = font(size).getlength(label)
            draw.text((label_x, y0), label, INK, font(size), anchor="ra")
            draw.line(
                (
                    label_x - width - size * 1.6,
                    y0 + size * 0.55,
                    label_x - width - size * 0.4,
                    y0 + size * 0.55,
                ),
                fill=colour,
                width=max(size // 6, 2),
            )
            label_x -= width + size * 2.2
    small = round(size * 0.85)
    px0, px1 = x0 + size * 2.2, x1
    py0, py1 = y0 + size * 2.0, y1 - size * 1.5
    for value in (0, top):
        y = py1 - value / top * (py1 - py0)
        draw.line((px0, y, px1, y), fill=RULE, width=1)
        draw.text((px0 - size * 0.4, y), f"{value:g}", GREY, font(small), anchor="rm")
    draw.text((px0, py1 + size * 0.3), "0", GREY, font(small), anchor="la")
    draw.text(
        (px1, py1 + size * 0.3), f"round {rounds - 1}", GREY, font(small), anchor="ra"
    )
    for values, colour, _ in series:
        last = min(upto, len(values) - 1)
        index = np.arange(last + 1)
        xs = px0 + index / max(rounds - 1, 1) * (px1 - px0)
        ys = py1 - values[: last + 1] / top * (py1 - py0)
        with Pen(picture, (px0 - size, py0 - size, px1 + size * 3, py1 + size)) as pen:
            pen.line(list(zip(xs, ys, strict=True)), max(size / 5, 2), colour)
            pen.ring((xs[-1], ys[-1]), size * 0.28, size * 0.28, colour)


def draw_bars(
    picture: Image.Image,
    box: tuple[int, int, int, int],
    game: Game,
    values: np.ndarray,
    top: float,
    title: str,
    size: int,
    focus: int,
) -> None:
    """A bar for each player in its own colour, ``values`` long out of ``top``."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(picture)
    draw.text((x0, y0), title, INK, font(size), anchor="la")
    first = y0 + size * 1.8
    row = (y1 - first) / game.players
    name = [f"Player {i + 1}" for i in range(game.players)]
    if game.focal.all():
        name[focus] += " (circled)"
    else:
        name = [n + ("" if game.focal[i] else " (bot)") for i, n in enumerate(name)]
    left = x0 + max(font(size).getlength(n) for n in name) + size * 0.8
    full = x1 - left - size * 2
    for i, value in enumerate(values):
        mid = first + (i + 0.5) * row
        colour = tuple(int(c) for c in game.colours[i])
        draw.text((x0, mid), name[i], INK, font(size), anchor="lm")
        draw.rectangle(
            (left, mid - row * 0.3, left + max(value / top * full, 0), mid + row * 0.3),
            fill=colour,
        )
        end = left + value / top * full + size * 0.4
        draw.text((end, mid), f"{value:g}", INK, font(size), anchor="lm")


def draw_strips(
    picture: Image.Image,
    box: tuple[float, float, float],
    rows: list[tuple[str | None, list[float], float, tuple[int, int, int]]],
    size: int,
) -> float:
    """Dot strips of apples per player, on one shared axis. Returns the y below the axis.

    Each row is ``(name, values, this, colour)``: one light dot per value (lightly jittered
    up and down), the mean as a short line, and ``this`` as a large dot in ``colour``.
    ``box`` is ``(x, y, width)``.
    """
    x0, y0, width = box
    x1 = x0 + width
    draw = ImageDraw.Draw(picture)
    named = any(name for name, *_ in rows)
    left = x0 + (
        max(font(size).getlength(n or "") for n, *_ in rows) + size if named else 0
    )
    left += size * 2  # room for the labels at the ends
    x1 -= size * 2
    every = [v for _, values, this, _ in rows for v in (*values, this)]
    low, high = 5 * math.floor(min(every) / 5), 5 * math.ceil(max(every) / 5)

    def at(value: float) -> float:
        return left + (value - low) / (high - low) * (x1 - left)

    row = size * 4.6
    small = font(round(size * 0.9))
    for k, (name, values, this, colour) in enumerate(rows):
        top = y0 + k * row
        mid = top + row / 2
        if name:
            draw.text((x0, mid), name, INK, font(size), anchor="lm")
        mean = float(np.mean(values))
        jitter = np.random.default_rng(0).uniform(-1, 1, len(values)) * size * 0.55
        with Pen(picture, (left - size * 3, top, x1 + size * 3, top + row)) as pen:
            for value, up in zip(values, jitter, strict=True):
                pen.dot((at(value), mid + up), size * 0.26, (160, 160, 160), 0.65)
            pen.line(
                [(at(mean), mid - size * 0.95), (at(mean), mid + size * 0.95)],
                size * 0.16,
                GREY,
            )
            pen.dot((at(this), mid), size * 0.62, colour)
        draw.text((at(this), mid - size * 1.15), "this game", INK, small, anchor="mb")
        text = f"mean of {len(values)} test games"
        draw.text((at(mean), mid + size * 1.15), text, GREY, small, anchor="mt")
    axis = y0 + len(rows) * row
    draw.line((left, axis, x1, axis), fill=GREY, width=1)
    for tick in range(low, high + 1, 5 if high - low <= 40 else 10):
        draw.line((at(tick), axis, at(tick), axis + size * 0.4), fill=GREY, width=1)
        draw.text((at(tick), axis + size * 0.5), f"{tick}", GREY, small, anchor="mt")
    caption = "Apples per player in a game"
    draw.text(
        ((left + x1) / 2, axis + size * 1.8), caption, INK, font(size), anchor="mt"
    )
    return axis + size * 3
