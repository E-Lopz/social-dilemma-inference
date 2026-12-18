"""Experiment 4: self-play recovery of the max-ent reputation agent (exact).

    uv run python scripts/maxent_self_play.py --config configs/maxent_self_play.yaml --seed 0

Saves ``recovery.csv``, ``results.json`` and ``config.yaml`` in
``outputs/maxent_reputation/self_play/<config name>/seed<seed>/``. Nothing is sampled, so
the seed only names the folder. See ``sdi/evaluation/maxent_dynamics.py``.
"""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.maxent_dynamics import save_json, save_rows, self_play_table
from sdi.evaluation.seeds import with_seed

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "maxent_reputation"
    )
    args = parser.parse_args()

    config = with_seed(
        yaml.safe_load(args.config.read_text(encoding="utf-8")), args.seed
    )  # {seed} in a path
    rows = self_play_table(config)
    out = args.out / "self_play" / args.config.stem / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_rows(rows, out / "recovery.csv")
    save_json({"seed": args.seed, "rows": rows}, out / "results.json")

    print(
        f"{'pair':20s} {'noise':>5s} {'kappa':>6s} {'slip k=1':>9s} {'slip k=2':>9s} {'return0':>8s}"
    )
    for r in rows:
        print(
            f"{r['pair']:20s} {r['noise']:5.3f} {r['kappa_label']:>6s} "
            f"{r.get('recovery_slip_k1_pooled', float('nan')):9.3f} {r.get('recovery_slip_k2_pooled', float('nan')):9.3f} "
            f"{r['return0']:8.3f}"
        )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
