"""Records Commons Harvest games as videos and stills, for talks and posters.

A game is played as ``play`` in ``sdi/evaluation/commons_harvest.py`` plays it: ``self_play``
(seven copies of our agent, which sample their moves) or a test scenario of Melting Pot (five
copies of our agent and two bots, which play their most likely moves). The difference is that
here we keep the picture of the whole map at every round.

The map is pixel art, so every picture is scaled by a whole number with nearest-neighbour
and nothing is smoothed. For each game we write:

- ``gameG_1080p.mp4`` and ``gameG_4k.mp4``: one frame per round, H.264, which QuickTime,
  Keynote and PowerPoint open.
- ``gameG_roundR.png``: the clean map of a round, at least 14043 px wide (A0 landscape at
  300 dpi), lossless.
- ``gameG_strip.png``: those rounds side by side with a caption, at least 14043 px wide.
- ``gameG_roundR.svg``, ``.pdf``, ``gameG_strip.svg``, ``.pdf``: the same as vector
  graphics, where every native pixel is an exact filled square, so they print sharp at any
  size. Only the strip's SVG has captions; the PDFs have no text (print shops can refuse
  unembedded fonts) and the captions are in ``gameG_captions.txt``.
- ``gameG_frames.npz``: the native frames and the apples left, to render again with
  ``render_frames`` (Melting Pot games cannot be replayed from a seed).
- ``gameG.json``: the numbers of the game.

Like ``play``, recording needs AdAlign's code and its dependencies; rendering from a
``frames.npz`` does not. Melting Pot gives different games even for one seed, so record
several games and pick one.
"""

import json
import math
import subprocess
import zlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sdi.evaluation.commons_harvest import SCENARIOS, SELF_PLAY, load_agent, their_code
from sdi.evaluation.commons_harvest_ledger import ledger
from sdi.evaluation.commons_harvest_overlay import (
    ABSENT,
    GREY,
    INK,
    RULE,
    Game,
    Pen,
    View,
    draw_arrows,
    draw_bars,
    draw_chart,
    draw_event,
    draw_legend,
    draw_names,
    draw_rings,
    draw_strips,
    draw_world,
    events_of,
    find_positions,
    font,
    infer_rewards,
    label_box,
    legend_items,
    load_game,
    patches_of,
    save_game,
)
from sdi.training.commons_harvest import SEATS, apples_on_map

SIZES = {"1080p": (1920, 1080), "4k": (3840, 2160)}
STILL_ROUNDS = (0, 100, 250, 500)
STILL_WIDTH = 14043  # at least, in pixels: A0 landscape at 300 dpi
STRIP_WIDTH = 14043
DPI = 300
MAP_MM = 300  # width of a still in the vector files
STRIP_MAP_MM = 200  # width of one map in the strip of the vector files
SEAM = 0.03  # native pixels that a shape reaches over its right and lower neighbour
TEXT_COLOUR = INK
TEXT_HEIGHT = 0.03  # of the frame height
HEADER_HEIGHT = 0.055  # of the frame height
SNAPSHOT_SCALE = 20  # a map pixel becomes 20 x 20: 3840 pixels wide, 280 dpi at 35 cm
SNAPSHOT_TEXT = 0.02  # of the map width: about 20 pt when the map is printed 35 cm wide


def checkpoint_of(run: Path, step: int | None) -> tuple[int, Path]:
    """The step and the file of a run's last checkpoint, or of the one at ``step``."""
    found = {
        int(path.parent.name.removeprefix("step_")): path
        for path in run.glob("checkpoint/*/step_*/agent.pt")
    }
    if not found:
        raise FileNotFoundError(f"no checkpoint/*/step_*/agent.pt in {run}")
    step = max(found) if step is None else step
    if step not in found:
        raise FileNotFoundError(f"{run} has no step {step}, only {sorted(found)}")
    return step, found[step].resolve()


@torch.no_grad()
def record(
    adalign: str, overrides: tuple[str, ...], checkpoint: str, kind: str, seed: int
) -> dict:
    """Plays one game of ``kind`` and keeps the whole map of every round.

    Returns:
        ``worlds``: the maps, ``(T, H, W, 3)`` as uint8, one for each round played.
        ``eaten``: the apples that each of our players ate.
        ``rewards``: what our players got going from each map to the next, ``(T, N)``.
        ``ledger``: ``(T, N, N)``, only in self-play, if the checkpoint's folder has
            ``sdi_critics.pt``.
    """
    train, evaluation, config = their_code(adalign, overrides)
    agent = load_agent(adalign, overrides, checkpoint)
    train.seed_all(seed)
    length, rounds = config.max_cxt_len, config.env.max_env_steps
    ledger_of = None

    if kind == SELF_PLAY:
        from torchrl.envs import SerialEnv

        env = SerialEnv(1, lambda: train.MeltingpotEnv("commons_harvest__open"))
        state = env.reset()
        worlds, rewards = [], []
        step = env.step

        def step_and_keep(actions):
            """The env's step, which also keeps the map and the rewards that it returns."""
            result = step(actions)
            worlds.append(result["next"]["RGB"][0])
            rewards.append(result["next"]["agents"]["reward"].reshape(-1))
            return result

        # Every round, without a change in what the agents see or do. The maps that the
        # agents saw are the reset one and every step's, except the last one.
        worlds.append(state["RGB"][0])
        env.step = step_and_keep
        pieces = []
        for _ in range(rounds // length):
            players = [agent] * config.env.num_agents
            piece, state = train._gen_sim(state, env, 1, length, players, config)
            pieces.append(piece.data)
        env.close()
        worlds = torch.stack(worlds[:-1])
        rewards = torch.stack(rewards)
        eaten = rewards.sum(dim=0)
        critics = Path(checkpoint).parent / "sdi_critics.pt"
        if critics.exists():
            ledger_of = ledger(agent, config, critics, pieces)
    else:
        info = evaluation.evaluate_agents_on_scenario(
            [agent] * 5,
            kind,
            num_frames=-1,
            cxt_len=length,
            return_trajectories=True,
            return_k_trajectories=1,
            run_until_done=True,
            max_env_steps=rounds,
        )[kind]
        data = info["trajectories"][0].data
        # They fill the rounds after the end of a game with ones.
        played = ~(data["full_maps"][0] == 1).flatten(1).all(dim=-1)
        worlds = data["full_maps"][0][played]
        eaten = (data["rewards"] * played).sum(dim=1)
        # The reward of round t + 1 is for the move of round t.
        rewards = data["rewards"][:, 1:].T[: len(worlds)]
        rewards = torch.cat([rewards, rewards.new_zeros(len(worlds) - len(rewards), 5)])
    return {
        "worlds": worlds.round().clamp(0, 255).to(torch.uint8).numpy(),
        "eaten": eaten.tolist(),
        "rewards": rewards.numpy(),
        "ledger": ledger_of,
    }


def enlarge(world: np.ndarray, scale: int) -> np.ndarray:
    """``world`` with every pixel repeated ``scale`` times in both directions."""
    return world.repeat(scale, axis=0).repeat(scale, axis=1)


def frame(
    world: np.ndarray,
    size: tuple[int, int],
    left: str | None,
    right: str | None,
    text_font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """One video frame: the map as large as a whole scale allows, centred, on white.

    With ``left`` or ``right``, a header bar with that text is above the map and the
    scale has to fit in what is left of the height.
    """
    width, height = size
    header = round(HEADER_HEIGHT * height) if left or right else 0
    scale = min(width // world.shape[1], (height - header) // world.shape[0])
    big = enlarge(world, scale)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    top = header + (height - header - big.shape[0]) // 2
    start = (width - big.shape[1]) // 2
    canvas[top : top + big.shape[0], start : start + big.shape[1]] = big
    if header:
        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)
        margin = header // 2
        if left:
            draw.text((margin, header // 2), left, TEXT_COLOUR, text_font, anchor="lm")
        if right:
            draw.text(
                (width - margin, header // 2),
                right,
                TEXT_COLOUR,
                text_font,
                anchor="rm",
            )
        canvas = np.asarray(image)
    return canvas


def open_encoder(ffmpeg: str, path: Path, size: tuple[int, int], fps: int):
    """An ffmpeg process that reads raw RGB frames and writes an H.264 file to ``path``.

    High profile, 4:2:0 and BT.709 colours (tagged, so players show the same colours), and
    the index at the front of the file, so that it opens at once.
    """
    command = [
        *(ffmpeg, "-y", "-loglevel", "error"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}"),
        *("-r", str(fps), "-i", "-"),
        *(
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        ),
        *("-c:v", "libx264", "-profile:v", "high", "-crf", "12", "-preset", "slow"),
        *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
        *("-color_range", "tv", "-movflags", "+faststart", "-r", str(fps), str(path)),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def write_videos(
    worlds: np.ndarray,
    apples: Sequence[int],
    out: Path,
    name: str,
    fps: int,
    label: str | None,
) -> None:
    """Writes ``NAME_1080p.mp4`` and ``NAME_4k.mp4``, one frame per round."""
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    processes = {
        key: open_encoder(ffmpeg, out / f"{name}_{key}.mp4", size, fps)
        for key, size in SIZES.items()
    }
    fonts = {key: font(round(TEXT_HEIGHT * size[1])) for key, size in SIZES.items()}
    for round_, (world, left) in enumerate(zip(worlds, apples, strict=True)):
        right = f"Round {round_} · {left} apples left" if label else None
        for key, process in processes.items():
            picture = frame(world, SIZES[key], label, right, fonts[key])
            process.stdin.write(picture.tobytes())
    for key, process in processes.items():
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {name}_{key}.mp4:\n{error}")


def caption_of(round_: int, left: int) -> str:
    """The caption of a still."""
    return f"Round {round_} · {left} apples left"


def caption_size(captions: Sequence[str], panel: float, total: float) -> float:
    """Font size: 1.2% of the strip's width, but every caption fits under its map."""
    longest = max(font(100).getlength(caption) for caption in captions)
    return min(0.012 * total, 100 * 0.95 * panel / longest)


def num(value: float) -> str:
    """A short decimal text of ``value``, with at most three decimals."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def shapes_of(world: np.ndarray, left: float = 0.0) -> dict[int, list[tuple]]:
    """Rectangles ``(x, y, w, h)`` that cover ``world`` exactly, by colour ``0xRRGGBB``.

    A rectangle is a run of equal colour along a row, and equal runs on rows below each
    other are one rectangle. Each reaches ``SEAM`` pixels over its right and lower
    neighbour, except at the map's edge, so no viewer shows a hairline between shapes.
    ``left`` moves everything to the right.
    """
    height, width = world.shape[:2]
    pixels = world.astype(np.uint32)
    codes = (pixels[..., 0] << 16) | (pixels[..., 1] << 8) | pixels[..., 2]
    shapes: dict[int, list[tuple]] = defaultdict(list)
    started: dict[tuple[int, int, int], int] = {}  # (x, width, colour) -> first row

    def close(key: tuple[int, int, int], end: int) -> None:
        x, w, code = key
        y = started.pop(key)
        grow_w = SEAM if x + w < width else 0
        grow_h = SEAM if end < height else 0
        shapes[code].append((left + x, y, w + grow_w, end - y + grow_h))

    for y, row in enumerate(codes):
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        ends = np.r_[starts[1:], width]
        runs = {
            (int(s), int(e - s), int(row[s])) for s, e in zip(starts, ends, strict=True)
        }
        for key in sorted(started.keys() - runs):
            close(key, y)
        for key in sorted(runs - started.keys()):
            started[key] = y
    for key in sorted(started):
        close(key, height)
    return dict(sorted(shapes.items()))


def merge_shapes(parts: Sequence[dict[int, list[tuple]]]) -> dict[int, list[tuple]]:
    """The shapes of several maps as one dict, by colour."""
    merged: dict[int, list[tuple]] = defaultdict(list)
    for part in parts:
        for code, rects in part.items():
            merged[code].extend(rects)
    return dict(sorted(merged.items()))


def rgb(code: int) -> tuple[int, int, int]:
    """The red, green and blue of ``0xRRGGBB``."""
    return code >> 16, (code >> 8) & 255, code & 255


def svg_text(
    shapes: dict[int, list[tuple]],
    size: tuple[float, float],
    mm_per_pixel: float,
    captions: Sequence[tuple[float, float, str]] = (),
    font_size: float = 0,
) -> str:
    """An SVG where one native pixel is one unit and ``mm_per_pixel`` millimetres.

    One path per colour. ``captions`` are ``(x, y, text)``, centred on ``x``.
    """
    width, height = size
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{num(width * mm_per_pixel)}mm" '
        f'height="{num(height * mm_per_pixel)}mm" viewBox="0 0 {num(width)} {num(height)}" '
        'shape-rendering="crispEdges">',
    ]
    for code, rects in shapes.items():
        d = "".join(
            f"M{num(x)} {num(y)}h{num(w)}v{num(h)}h-{num(w)}z" for x, y, w, h in rects
        )
        lines.append(f'<path fill="#{code:06x}" d="{d}"/>')
    lines += [
        f'<text x="{num(x)}" y="{num(y)}" font-family="Helvetica, Arial, sans-serif" '
        f'font-size="{num(font_size)}" fill="#191919" text-anchor="middle" '
        f'dominant-baseline="central">{text}</text>'
        for x, y, text in captions
    ]
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def pdf_bytes(
    shapes: dict[int, list[tuple]], size: tuple[float, float], mm_per_pixel: float
) -> bytes:
    """A minimal PDF 1.4 page where every shape is a filled rectangle (``re``, ``f``).

    The page is ``size`` native pixels of ``mm_per_pixel`` millimetres; a ``cm`` puts the
    origin at the top left, so the shapes keep their native coordinates.
    """
    unit = mm_per_pixel * 72 / 25.4  # points per native pixel
    width, height = size[0] * unit, size[1] * unit
    lines = [f"{unit:.8f} 0 0 -{unit:.8f} 0 {height:.4f} cm"]
    for code, rects in shapes.items():
        r, g, b = rgb(code)
        lines.append(f"{r / 255:.6f} {g / 255:.6f} {b / 255:.6f} rg")
        lines += [f"{num(x)} {num(y)} {num(w)} {num(h)} re" for x, y, w, h in rects]
        lines.append("f")
    content = zlib.compress("\n".join(lines).encode(), 9)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.4f} {height:.4f}] "
        "/Contents 4 0 R /Resources << >> >>".encode(),
        f"<< /Length {len(content)} /Filter /FlateDecode >>\nstream\n".encode()
        + content
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def write_vector_still(world: np.ndarray, path: Path) -> int:
    """Writes ``path.svg`` and ``path.pdf`` of one map, without text. Returns the shapes."""
    height, width = world.shape[:2]
    shapes = shapes_of(world)
    mm = MAP_MM / width
    path.with_suffix(".svg").write_text(svg_text(shapes, (width, height), mm))
    path.with_suffix(".pdf").write_bytes(pdf_bytes(shapes, (width, height), mm))
    return sum(len(rects) for rects in shapes.values())


def write_snapshot(
    game: Game,
    round_: int,
    out: Path,
    name: str,
    focus: int,
    agent: str,
    legend: bool = True,
    ledger_arrows: bool = True,
) -> Path:
    """One round as a picture for a poster, to explain the game.

    The map, with the rings, the agent's name and, in self-play, the ledger arrows, as in the
    talk videos (the arrows unless ``ledger_arrows`` is False), and the legend under it
    unless ``legend`` is False. Writes
    ``NAME_snapshot_roundR.png`` at 300 dpi and the same picture as a PDF, and returns the
    PNG's path.
    """
    r = min(round_, game.rounds - 1)
    height, width = game.worlds.shape[1:3]
    map_w, map_h = width * SNAPSHOT_SCALE, height * SNAPSHOT_SCALE
    size = round(SNAPSHOT_TEXT * map_w)
    row = round(1.8 * size)
    m = size
    arrows = ledger_arrows and game.ledger is not None and bool(game.focal.all())
    items = legend_items(game, arrows, agent=agent) if legend else []
    below = m + len(items) * row if items else 0
    picture = Image.new("RGB", (map_w + 2 * m, map_h + 2 * m + below), "white")
    view = View(m, m, SNAPSHOT_SCALE)
    draw_world(picture, game.worlds[r], view)
    if arrows:
        draw_arrows(picture, game, r, view, focus)
    draw_rings(picture, game, r, view, focus)
    draw_names(picture, game, r, view, focus, agent)
    if items:
        draw_legend(picture, game, items, (m, map_h + 2 * m, map_w), row, size)
    path = out / f"{name}_snapshot_round{r}.png"
    picture.save(path, dpi=(DPI, DPI))
    picture.save(path.with_suffix(".pdf"), resolution=DPI)
    return path


def write_stills(
    worlds: np.ndarray,
    apples: Sequence[int],
    rounds: Sequence[int],
    out: Path,
    name: str,
) -> None:
    """Writes each round's clean map as PNG, SVG and PDF, and a captioned strip.

    The strip is ``NAME_strip.png`` and ``.svg``, and ``.pdf`` without captions, which are
    in ``NAME_captions.txt``.
    """
    rounds = [r for r in rounds if r < len(worlds)]
    if not rounds:
        return
    height, width = worlds.shape[1:3]
    scale = math.ceil(STILL_WIDTH / width)
    for r in rounds:
        big = enlarge(worlds[r], scale)
        Image.fromarray(big).save(out / f"{name}_round{r}.png", dpi=(DPI, DPI))
        del big
        shapes = write_vector_still(worlds[r], out / f"{name}_round{r}")
        print(f"{name}_round{r}: {shapes} shapes", flush=True)

    # The smallest scale for which the strip is wide enough; a gap is a tenth of a map.
    def gap(s: int) -> int:
        return max(1, width * s // 10)

    count = len(rounds)
    strip_scale = next(
        s
        for s in range(1, STRIP_WIDTH)
        if count * width * s + (count - 1) * gap(s) >= STRIP_WIDTH
    )
    strip_width = count * width * strip_scale + (count - 1) * gap(strip_scale)
    captions = [caption_of(r, apples[r]) for r in rounds]
    (out / f"{name}_captions.txt").write_text("\n".join(captions) + "\n")
    size = int(caption_size(captions, width * strip_scale, strip_width))
    caption_font = font(size)
    band = round(2.2 * size)
    strip = np.full((height * strip_scale + band, strip_width, 3), 255, dtype=np.uint8)
    image = Image.fromarray(strip)
    draw = ImageDraw.Draw(image)
    for i, (r, caption) in enumerate(zip(rounds, captions, strict=True)):
        left = i * (width * strip_scale + gap(strip_scale))
        image.paste(Image.fromarray(enlarge(worlds[r], strip_scale)), (left, 0))
        draw.text(
            (left + width * strip_scale // 2, height * strip_scale + band // 2),
            caption,
            TEXT_COLOUR,
            caption_font,
            anchor="mm",
        )
    image.save(out / f"{name}_strip.png", dpi=(DPI, DPI))
    del image, strip

    # The same strip as vector graphics, in native pixels: the maps and a band of text.
    pitch = width + width / 10
    shapes = merge_shapes(
        [shapes_of(worlds[r], i * pitch) for i, r in enumerate(rounds)]
    )
    total = count * width + (count - 1) * width / 10
    mm = STRIP_MAP_MM / width
    text_size = caption_size(captions, width, total)
    band_units = 2.2 * text_size
    placed = [
        (i * pitch + width / 2, height + band_units / 2, caption)
        for i, caption in enumerate(captions)
    ]
    (out / f"{name}_strip.svg").write_text(
        svg_text(shapes, (total, height + band_units), mm, placed, text_size)
    )
    (out / f"{name}_strip.pdf").write_bytes(pdf_bytes(shapes, (total, height), mm))


# --- the video for a talk ------------------------------------------------------------------

FPS = 30
TITLE_SECONDS, END_SECONDS = 3, 4
SLOW_ROUNDS = 150  # played at 7.5 rounds per second; the rest at 30 (4x as fast)
SLOW_FRAMES = 4  # frames of one slow round
ARROWS = (
    "Arrows: what each player's moves in the last 15 rounds cost or left to our agent, as "
    "estimated by the critic our agent learned in training. The agent does not see this "
    "while it plays."
)
SENTENCE = (
    "{who} harvest apples. An apple grows back only next to other apples, so a patch "
    "whose last apple is eaten never comes back."
)


def frame_of(round_: int) -> int:
    """The first frame of a round: ``SLOW_FRAMES`` frames each at first, then one."""
    return SLOW_FRAMES * min(round_, SLOW_ROUNDS) + max(round_ - SLOW_ROUNDS, 0)


def wrapped(text: str, text_font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """``text`` cut into lines that are at most ``width`` pixels wide."""
    lines: list[str] = []
    for word in text.split():
        if lines and text_font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


class Talk:
    """Draws the frames of the video of one game, or of two games side by side.

    A frame is a white picture with a header bar and, for each game, its map with rings
    around the players, arrows and events. With one game the right panel has the legend, the
    line of apples left and the bars of apples eaten; with two, the lines of both games are
    below the maps. The part of a frame that is the same for every frame of a round is kept.
    """

    def __init__(
        self,
        games: Sequence[Game],
        size: tuple[int, int],
        title: str,
        labels: Sequence[str],
        agents: Sequence[str],
        extras: "Extras",
        focus: int,
        reference: Sequence[float] | None,
        reference_label: str | None,
    ):
        self.games, self.size, self.title, self.labels = games, size, title, labels
        self.agents, self.extras = agents, extras
        self.focus, self.reference, self.reference_label = (
            focus,
            reference,
            reference_label,
        )
        width, height = size
        self.margin = round(0.015 * height)
        self.header = round(0.07 * height)
        self.body, self.small = round(0.02 * height), round(0.017 * height)
        self.rounds = max(game.rounds for game in games)
        self.patches = [patches_of(game.worlds[0]) for game in games]
        self.events = [
            events_of(game, patches)
            for game, patches in zip(games, self.patches, strict=True)
        ]
        self.arrows = [
            game.ledger is not None and bool(game.focal.all()) for game in games
        ]
        self.items = legend_items(games[0], any(self.arrows), len(games) > 1, agents[0])
        self.legend_row = round(0.034 * height)
        self.top = max(
            [max(game.apples_left.max() for game in games), *(reference or [0])]
        )
        self.top = math.ceil(self.top / 10) * 10
        self.eaten = [np.cumsum(g.rewards, axis=0) - g.rewards for g in games]
        self.most = max(g.rewards.sum(axis=0).max() for g in games)
        self.colours = [INK, (196, 115, 10)]
        self.views = self.place_maps()
        self.cached: tuple[int, Image.Image] | None = None

    # layout

    def place_maps(self) -> list[View]:
        """The maps: as large as a whole scale allows, and a panel of a quarter at the right."""
        width, height = self.size
        m, head = self.margin, self.header
        map_h, map_w = (self.games[0].worlds.shape[1], self.games[0].worlds.shape[2])
        if len(self.games) == 1:
            scale = min(
                (0.75 * width - 2 * m) // map_w, (height - head - 2 * m) // map_h
            )
            y = head + m + (height - head - 2 * m - map_h * scale) // 2
            return [View(m, int(y), int(scale))]
        chart = round(0.22 * height)
        caption = round(0.045 * height)
        scale = min(
            (width - 3 * m) // (2 * map_w),
            (height - head - caption - chart - 4 * m) // map_h,
        )
        gap = (width - 2 * map_w * scale) // 3
        block = caption + map_h * scale + m + chart
        y = head + m + (height - head - 2 * m - block) // 2 + caption
        self.chart_box = (
            m,
            y + map_h * scale + m,
            width - m,
            y + map_h * scale + m + chart,
        )
        return [View(gap + k * (map_w * scale + gap), y, int(scale)) for k in range(2)]

    def panel(self) -> tuple[int, int, int]:
        """Left, width and top of the right panel of one game."""
        view = self.views[0]
        left = view.x + 192 * view.scale + 2 * self.margin
        return left, self.size[0] - self.margin - left, self.header + self.margin

    # pieces

    def header_bar(
        self,
        picture: Image.Image,
        text: str | None,
        right: str | None,
        speed: bool = False,
    ) -> None:
        """The header: ``text`` at the left; at the right the round counter, then tags."""
        draw = ImageDraw.Draw(picture)
        mid = self.header // 2
        size = round(0.036 * self.size[1])
        if text:
            draw.text((self.margin, mid), text, INK, font(size), anchor="lm")
            draw.line((0, self.header, self.size[0], self.header), fill=RULE, width=2)
        x = self.size[0] - self.margin
        if right:
            draw.text((x, mid), right, GREY, font(self.body), anchor="rm")
            x -= (
                font(self.body).getlength(self.counter(self.rounds - 1)) + self.body * 2
            )
        for tag in (["4x speed"] if speed else []) + (
            [self.extras.tag] if self.extras.tag else []
        ):
            x -= self.pill(picture, tag, x) + self.small

    def pill(self, picture: Image.Image, text: str, right: float) -> float:
        """A tag ending at ``right``. Returns its width."""
        size = self.small
        width = font(size).getlength(text) + size * 1.2
        box = (right - width, self.header / 2 - size, right, self.header / 2 + size)
        with Pen(picture, box) as pen:
            pen.pill(box, (255, 255, 255), GREY)
            pen.text(((box[0] + box[2]) / 2, self.header / 2), text, size, GREY)
        return width

    def counter(self, round_: int) -> str:
        return f"Round {round_} of {self.rounds - 1}"

    def series(
        self,
    ) -> list[tuple[np.ndarray, tuple[int, int, int], str | None]]:
        """The lines of apples left: of each game, and the reference in grey."""
        colours = self.colours
        named = len(self.games) > 1 or self.reference is not None
        lines = [
            (
                game.apples_left.astype(float),
                colours[k],
                self.labels[k] if named else None,
            )
            for k, game in enumerate(self.games)
        ]
        if self.reference is not None:
            lines.append(
                (
                    np.asarray(self.reference, float),
                    (150, 150, 150),
                    self.reference_label,
                )
            )
        return lines

    def base(self, round_: int) -> Image.Image:
        """Everything of the frame of ``round_`` that does not move within the round."""
        if self.cached and self.cached[0] == round_:
            return self.cached[1]
        width, height = self.size
        picture = Image.new("RGB", self.size, "white")
        self.header_bar(
            picture, self.title, self.counter(round_), round_ >= SLOW_ROUNDS
        )
        draw = ImageDraw.Draw(picture)
        for k, (game, view) in enumerate(zip(self.games, self.views, strict=True)):
            r = min(round_, game.rounds - 1)
            draw_world(picture, game.worlds[r], view)
            if self.arrows[k]:
                draw_arrows(picture, game, r, view, self.focus)
            draw_rings(picture, game, r, view, self.focus)
            if len(self.games) > 1:
                mid = view.y - self.margin - self.body
                draw.text(
                    (view.x, mid), self.labels[k], INK, font(self.body), anchor="lm"
                )
        upto = round_
        if len(self.games) == 1:
            left, pw, top = self.panel()
            bottom = draw_legend(
                picture,
                self.games[0],
                self.items,
                (left, top, pw),
                self.legend_row,
                self.small,
            )
            chart_h = round(0.25 * height)
            chart = (
                left,
                int(bottom + self.margin * 2),
                left + pw,
                int(bottom + self.margin * 2 + chart_h),
            )
            draw_chart(
                picture,
                chart,
                self.series(),
                upto,
                self.rounds,
                self.top,
                "Apples left on the map",
                self.body,
            )
            bars_top = chart[3] + self.margin * 2
            r = min(round_, self.games[0].rounds - 1)
            draw_bars(
                picture,
                (left, bars_top, left + pw, height - self.margin),
                self.games[0],
                self.eaten[0][r],
                self.most,
                "Apples eaten so far",
                self.body,
                self.focus,
            )
        else:
            draw_chart(
                picture,
                self.chart_box,
                self.series(),
                upto,
                self.rounds,
                self.top,
                "Apples left on the map",
                self.body,
            )
        self.cached = (round_, picture)
        return picture

    # frames

    def round_frame(self, k: int, round_: int) -> np.ndarray:
        """Frame ``k`` of the video's rounds, which shows ``round_``."""
        picture = self.base(round_).copy()
        for g, (game, view) in enumerate(zip(self.games, self.views, strict=True)):
            r = min(round_, game.rounds - 1)
            avoid = self.name_box(g, r)
            for event in self.events[g]:
                if event.round > r:
                    break
                life = {"eat": 1.0, "zap": 1.0, "patch": 2.0}[event.kind]
                age = (k - frame_of(event.round)) / FPS / life
                if 0 <= age < 1:
                    draw_event(picture, event, age, game, self.patches[g], view, avoid)
            draw_names(picture, game, r, view, self.focus, self.agents[g])
        return np.asarray(picture)

    def name_box(self, g: int, r: int):
        """Where the name of game ``g``'s agent is in round ``r``, or None."""
        game = self.games[g]
        if not game.focal.all() or game.positions[r, self.focus, 0] == ABSENT:
            return None
        return label_box(self.views[g], game.positions[r, self.focus], self.agents[g])

    def title_card(self) -> np.ndarray:
        """The title, one sentence on the game, the legend, and the first map(s)."""
        width, height = self.size
        picture = Image.new("RGB", self.size, "white")
        draw = ImageDraw.Draw(picture)
        m = self.margin * 3
        n = len(self.games)
        scale = min((width // 2 - m) // 192, (height - (n + 1) * m) // (n * 144))
        left = width - m - 192 * scale
        game = self.games[0]
        who = (
            "Seven copies of our agent"
            if game.focal.all()
            else "Five of our players and two bots that eat greedily"
        )
        size, row = round(0.03 * height), 0.045 * height
        lines = wrapped(SENTENCE.format(who=who), font(size), left - 2 * m)
        lines = [(line, INK) for line in lines]
        if any(self.arrows):
            lines += [("", INK)] + [
                (line, INK) for line in wrapped(ARROWS, font(size), left - 2 * m)
            ]
        if self.extras.note:
            lines += [("", INK)] + [
                (line, GREY)
                for line in wrapped(self.extras.note, font(size), left - 2 * m)
            ]
        title = 0.11 * height
        text = title + len(lines) * size * 1.4 + m + len(self.items) * row
        y = (height - text) / 2
        draw.text((m, y), self.title, INK, font(round(0.075 * height)), anchor="la")
        y += title
        for line, colour in lines:
            draw.text((m, y), line, colour, font(size), anchor="la")
            y += size * 1.4
        legend = (m, y + m, left - 2 * m)
        draw_legend(picture, game, self.items, legend, row, round(0.024 * height))
        stack = n * 144 * scale + (n - 1) * m
        for k, game in enumerate(self.games):
            top = (height - stack) // 2 + k * (144 * scale + m)
            placed = View(left, top, scale)
            draw_world(picture, game.worlds[0], placed)
            draw_rings(picture, game, 0, placed, self.focus)
            if n > 1:
                label = self.labels[k]
                draw.text((left, top - 8), label, GREY, font(self.small), anchor="ld")
        self.header_bar(picture, None, None)
        return np.asarray(picture)

    def end_card(self) -> np.ndarray:
        """Apples eaten by each player, apples left, and where the game is among many."""
        width, height = self.size
        picture = Image.new("RGB", self.size, "white")
        self.header_bar(picture, self.title, None)
        draw = ImageDraw.Draw(picture)
        n, m = len(self.games), self.margin
        column = (width - 2 * m) / n
        small = font(round(0.026 * height))
        note = (
            wrapped(self.extras.note, font(self.body), width - 4 * m)
            if self.extras.note
            else []
        )
        bottom = height - 3 * m - len(note) * self.body * 1.4
        for k, line in enumerate(note):
            y = bottom + k * self.body * 1.4 + m
            draw.text((3 * m, y), line, GREY, font(self.body))
        spread = any(spread is not None for spread in self.extras.spreads)
        strips = []
        for k, game in enumerate(self.games):
            left = int(m + k * column + 2 * m)
            right = int(m + (k + 1) * column - 2 * m)
            y = self.header + 3 * m
            if n > 1:
                draw.text((left, y), self.labels[k], INK, font(round(0.036 * height)))
                y += round(0.07 * height)
            draw.text((left, y), f"After {game.rounds - 1} rounds", GREY, small)
            y += round(0.06 * height)
            rows = [("Apples left at the end", f"{game.apples_left[-1]}")]
            if self.reference is not None:
                name = self.reference_label or "Reference"
                rows.append((f"{name}, apples left", f"{self.reference[-1]:g}"))
            if n == 1:
                bars = (left, y, int(0.6 * width), bottom)
                x = int(0.66 * width)
            else:
                bars = (left, y, right, y + round((0.28 if spread else 0.42) * height))
                x = left
            draw_bars(
                picture, bars, game, game.rewards.sum(axis=0), self.most,
                "Apples eaten by each player", round(0.026 * height), self.focus,
            )  # fmt: skip
            y = bars[1] + 2 * m if n == 1 else bars[3] + 2 * m
            for text, value in rows:
                if n > 1:
                    draw.text((x, y), f"{text}: {value}", GREY, small)
                    y += 0.045 * height
                    continue
                draw.text((x, y), text, GREY, small)
                huge = font(round((0.08 if spread else 0.12) * height))
                draw.text((x, y + 0.05 * height), value, INK, huge)
                y += (0.17 if spread else 0.24) * height
            if self.extras.spreads[k] is not None:
                ours = game.rewards.sum(axis=0)[game.focal].mean()
                colour = self.colours[k]
                strips.append(
                    (
                        self.agents[k] if n > 1 else None,
                        self.extras.spreads[k],
                        float(ours),
                        colour,
                    )
                )
                if n == 1:
                    draw_strips(
                        picture, (x, y, width - m - x), strips, round(0.02 * height)
                    )
        if n > 1 and strips:
            draw_strips(
                picture,
                (3 * m, 0.65 * height, width - 6 * m),
                strips,
                round(0.02 * height),
            )
        return np.asarray(picture)


_TALK: Talk | None = None


def render_spec(spec: tuple[int, int]) -> bytes:
    """The frame ``(k, round)`` of the video, as raw RGB. Runs in a worker process."""
    assert _TALK is not None
    return _TALK.round_frame(*spec).tobytes()


@dataclass
class Extras:
    """A tag for the header, a note for the cards, and the apples per player in test games."""

    tag: str | None
    note: str | None
    spreads: Sequence[list[float] | None]


@dataclass
class TalkOptions:
    """What the video for a talk shows besides the game."""

    focus: int = 0
    agent: str = "our agent"
    compare_agent: str | None = None
    reference: list[float] | None = None
    reference_label: str | None = None
    tag: str | None = None
    note: str | None = None
    spread: list[float] | None = None
    compare_spread: list[float] | None = None
    sizes: Sequence[str] = tuple(SIZES)
    workers: int = 8
    snapshots: Sequence[int] = ()  # rounds to draw with ``write_snapshot``
    snapshot_legend: bool = True  # the legend under each snapshot
    snapshot_arrows: bool = True  # the ledger arrows on each snapshot, in self-play


def write_talk(
    games: Sequence[Game],
    out: Path,
    name: str,
    labels: Sequence[str],
    options: TalkOptions,
) -> None:
    """Writes ``NAME_1080p.mp4`` and ``NAME_4k.mp4`` for a talk: title card, game, end card.

    Rounds before ``SLOW_ROUNDS`` take ``SLOW_FRAMES`` frames each; the rest one. The
    frames of a size are drawn by several processes, a batch at a time.
    """
    import imageio_ffmpeg

    global _TALK
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    rounds = max(game.rounds for game in games)
    specs = [(k, r) for r in range(rounds) for k in range(frame_of(r), frame_of(r + 1))]
    agents = [options.agent, options.compare_agent or options.agent]
    captions = (
        [labels[0]]
        if len(games) == 1
        else [agents[0][0].upper() + agents[0][1:], labels[1]]
    )
    for key in options.sizes:
        size = SIZES[key]
        _TALK = Talk(
            games,
            size,
            labels[0],
            captions,
            agents,
            Extras(options.tag, options.note, [options.spread, options.compare_spread]),
            options.focus,
            options.reference,
            options.reference_label,
        )
        process = open_encoder(ffmpeg, out / f"{name}_{key}.mp4", size, FPS)
        process.stdin.write(_TALK.title_card().tobytes() * (TITLE_SECONDS * FPS))
        batch = 4 * options.workers
        with get_context("fork").Pool(options.workers) as pool:
            for start in range(0, len(specs), batch):
                chunk = specs[start : start + batch]
                for picture in pool.map(render_spec, chunk, chunksize=4):
                    process.stdin.write(picture)
        process.stdin.write(_TALK.end_card().tobytes() * (END_SECONDS * FPS))
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {name}_{key}.mp4:\n{error}")
        print(f"{name}_{key}.mp4: {len(specs)} round frames", flush=True)


def game_of(recorded: dict, players: int, kind: str) -> Game:
    """The ``Game`` of what ``record`` returns, for ``players`` players in all."""
    worlds = recorded["worlds"]
    positions = find_positions(worlds, players)
    rewards = infer_rewards(worlds, positions)
    ours = recorded["rewards"].shape[1]
    rewards[:, :ours] = recorded["rewards"]
    apples = apples_on_map(torch.from_numpy(worlds)).round().int().numpy()
    return Game(
        worlds=worlds,
        apples_left=apples,
        positions=positions,
        rewards=rewards,
        focal=np.arange(players) < ours,
        colours=np.array(SEATS[:players]),
        ledger=recorded["ledger"],
        kind=kind,
    )


def render(
    game: Game,
    out: Path,
    name: str,
    fps: int,
    label: str | None,
    stills: Sequence[int],
    video: bool,
    options: TalkOptions | None,
) -> None:
    """Writes the videos (if ``video``) and the stills of one game.

    The videos are for a talk, or the plain ones, a frame for each round, if ``options`` is None.
    """
    apples = game.apples_left.tolist()
    if video and options is None:
        write_videos(game.worlds, apples, out, name, fps, label)
    elif video:
        write_talk([game], out, name, [label or "Commons Harvest"], options)
    write_stills(game.worlds, apples, stills, out, name)
    if options is not None:
        for r in options.snapshots:
            write_snapshot(
                game,
                r,
                out,
                name,
                options.focus,
                options.agent,
                options.snapshot_legend,
                options.snapshot_arrows,
            )


def render_frames(
    frames: Path,
    out: Path,
    fps: int,
    label: str | None,
    stills: Sequence[int],
    video: bool,
    options: TalkOptions | None,
) -> None:
    """Renders a game that ``record_games`` saved as ``gameG_frames.npz``."""
    out.mkdir(parents=True, exist_ok=True)
    name = frames.stem.removesuffix("_frames")
    render(load_game(frames), out, name, fps, label, stills, video, options)


def render_compare(
    frames: Path,
    other: Path,
    out: Path,
    labels: Sequence[str],
    options: TalkOptions,
) -> None:
    """A talk video of two saved games side by side, ``A_vs_B_1080p.mp4`` and ``_4k``."""
    out.mkdir(parents=True, exist_ok=True)
    names = [path.stem.removesuffix("_frames") for path in (frames, other)]
    write_talk(
        [load_game(frames), load_game(other)], out, "_vs_".join(names), labels, options
    )


def record_games(
    adalign: Path,
    overrides: Sequence[str],
    checkpoint: Path,
    kind: str,
    seed: int,
    games: int,
    out: Path,
    fps: int,
    label: str | None,
    stills: Sequence[int],
    video: bool = True,
    options: TalkOptions | None = None,
) -> None:
    """Records ``games`` games, with seeds ``seed``, ``seed + 1``, ... , into ``out``."""
    if kind not in (SELF_PLAY, *SCENARIOS):
        raise ValueError(f"kind must be {SELF_PLAY} or one of {SCENARIOS}, not {kind}")
    out = out.resolve()  # their_code changes the working directory
    out.mkdir(parents=True, exist_ok=True)
    for g in range(games):
        recorded = record(
            str(adalign.resolve()),
            tuple(overrides),
            str(checkpoint.resolve()),
            kind,
            seed + g,
        )
        game = game_of(recorded, len(SEATS), kind)
        name = f"game{g}"
        save_game(game, out / f"{name}_frames.npz")
        found = (game.positions[..., 0] != ABSENT).mean()
        print(f"{name}: players found on {found:.1%} of player-rounds", flush=True)
        render(game, out, name, fps, label, stills, video, options)
        apples = game.apples_left.tolist()
        about = {
            "checkpoint": str(checkpoint),
            "kind": kind,
            "seed": seed + g,
            "rounds": game.rounds,
            "apples_left": apples,
            "apples_eaten": recorded["eaten"],
        }
        (out / f"{name}.json").write_text(json.dumps(about))
        print(
            f"{name}: {game.rounds} rounds, {apples[0]} apples at the start",
            flush=True,
        )
