"""Record Commons Harvest games of a trained checkpoint as videos and stills.

    python scripts/record_commons_harvest.py --adalign PATH --run outputs/commons_harvest/sdi_seed0 \
        --out outputs/video --games 3 --label "Ours"

It plays ``--games`` games of ``--kind`` (``self_play`` or a test scenario) with the last
checkpoint of the run, or that of ``--step``, and writes 1080p and 4K videos for a talk (a
title card, the game with rings, events, arrows and panels, and an end card), stills of the
rounds in ``--stills`` (PNG, SVG and PDF), and a strip of them. ``--plain`` writes the old
simple video instead, a frame for each round at ``--fps``. ``sdi/evaluation/
commons_harvest_video.py`` says what each file is. It runs on the CPU and needs AdAlign's
dependencies, as training does.

Every game is also saved as ``gameG_frames.npz``. To make videos and stills of it again,
without a checkpoint or AdAlign:

    python scripts/record_commons_harvest.py --from-frames out/game0_frames.npz \
        --out outputs/again --stills 0 100 250 500 --label "Ours"

Two saved games side by side, with one round counter:

    python scripts/record_commons_harvest.py --from-frames out/game0_frames.npz \
        --compare other/game0_frames.npz --label "Ours" --compare-label "AdAlign" --out outputs/vs
"""

import argparse
import json
from pathlib import Path

import yaml

from sdi.evaluation.commons_harvest import SELF_PLAY
from sdi.evaluation.commons_harvest_video import (
    SIZES,
    STILL_ROUNDS,
    TalkOptions,
    checkpoint_of,
    record_games,
    render_compare,
    render_frames,
)


def read_list(path: Path | None) -> list[float] | None:
    """The numbers in a JSON file, or None if there is no file."""
    return json.loads(path.read_text()) if path else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adalign", type=Path, help="needed to record")
    parser.add_argument("--run", type=Path, help="needed to record")
    parser.add_argument(
        "--from-frames", type=Path, help="render this gameG_frames.npz, do not record"
    )
    parser.add_argument("--no-video", action="store_true", help="stills only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="game g uses seed + g")
    parser.add_argument("--step", type=int, help="default: the last checkpoint")
    parser.add_argument(
        "--kind",
        default=SELF_PLAY,
        help="self_play, commons_harvest__open_0 or commons_harvest__open_1",
    )
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--fps", type=int, default=15, help="of the plain video")
    parser.add_argument("--label", help="the title in the header bar")
    parser.add_argument("--plain", action="store_true", help="the old simple video")
    parser.add_argument("--agent", default="our agent", help="name over the ring")
    parser.add_argument(
        "--compare-agent", help="name of the second game's agent (default: --agent)"
    )
    parser.add_argument("--focus", type=int, default=0, help="our agent in self-play")
    parser.add_argument(
        "--reference", type=Path, help="JSON list: apples left per round"
    )
    parser.add_argument("--reference-label", help="name of the reference line")
    parser.add_argument("--tag", help="a small tag in the header bar")
    parser.add_argument(
        "--note", help="a sentence under the description and on the end card"
    )
    parser.add_argument(
        "--spread", type=Path, help="JSON list: apples per player in test games"
    )
    parser.add_argument(
        "--compare-spread", type=Path, help="the same for the second game"
    )
    parser.add_argument("--compare", type=Path, help="a second gameG_frames.npz")
    parser.add_argument("--compare-label", help="name of the second game")
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--workers", type=int, default=8, help="to draw frames")
    parser.add_argument("--stills", type=int, nargs="+", default=STILL_ROUNDS)
    parser.add_argument(
        "--snapshots", type=int, nargs="+", default=[],
        help="rounds to draw for a poster, with rings, arrows and the legend",
    )  # fmt: skip
    parser.add_argument(
        "--no-snapshot-legend",
        action="store_true",
        help="draw the snapshots without the legend under the map",
    )
    parser.add_argument(
        "--no-snapshot-arrows",
        action="store_true",
        help="draw the snapshots without the ledger arrows",
    )
    args, extra = parser.parse_known_args()
    video = not args.no_video
    options = None
    if not args.plain:
        reference = read_list(args.reference)
        options = TalkOptions(
            args.focus,
            args.agent,
            args.compare_agent,
            reference,
            args.reference_label,
            args.tag,
            args.note,
            read_list(args.spread),
            read_list(args.compare_spread),
            args.sizes,
            args.workers,
            args.snapshots,
            not args.no_snapshot_legend,
            not args.no_snapshot_arrows,
        )
    if args.compare:
        if not (args.from_frames and options):
            parser.error("--compare needs --from-frames, and not --plain")
        labels = [args.label or "Commons Harvest", args.compare_label or "Game 2"]
        render_compare(args.from_frames, args.compare, args.out, labels, options)
        return
    if args.from_frames:
        render_frames(
            args.from_frames,
            args.out,
            args.fps,
            args.label,
            args.stills,
            video,
            options,
        )
        return
    if not (args.adalign and args.run):
        parser.error("--adalign and --run are needed, unless you give --from-frames")
    about = yaml.safe_load((args.run / "run.yaml").read_text())
    _, checkpoint = checkpoint_of(args.run, args.step)
    overrides = [x for x in about["overrides"] if not x.startswith("--")]
    record_games(
        args.adalign,
        [*overrides, "device=cpu", *extra],
        checkpoint,
        args.kind,
        args.seed,
        args.games,
        args.out,
        args.fps,
        args.label,
        args.stills,
        video,
        options,
    )


if __name__ == "__main__":
    main()
