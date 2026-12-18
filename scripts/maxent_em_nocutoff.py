"""EM recovery on the planted data without the 0.3 distance cutoff of the nearest-strategy readout.

    uv run python scripts/maxent_em_nocutoff.py --config configs/maxent_em.yaml --seed 0

Refits the planted-data prior of ``scripts/maxent_em.py`` (same seed, same games) and gives each
type to the nearest planted strategy however far it is. The cutoff leaves out types whose nearest
strategy is a planted one but that differ from it off the path the data covers; this readout
counts them. Prints the weights and the true shares as JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.fixed import memory_one
from sdi.evaluation import maxent_experiments as mx
from sdi.inference.maxent_opponent import make_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # the same stream as run_em's planted data (first of the three spawned seeds)
    rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(3)[0])
    noise = float(cfg["noise"])
    game, tree, phi = mx._setup(cfg, noise)
    field = mx.build_field(cfg["field"], cfg["game"]["payoffs"])
    lambdas = make_grid(cfg["grid"])
    pl, em = cfg["planted"], cfg["em"]
    probe = memory_one(*cfg["probe"])
    train = mx.planted_data(tree, game, field, pl["mixture"], probe, pl["n_games"], rng)
    ll = mx._log_lik(tree, phi, lambdas, train, noise)
    fit = mx.fit_prior(ll, pl.get("pseudocount", 0.0), em["n_iterations"], em["tol"])
    dist = {n: mx.type_distances(tree, phi, lambdas, field[n]) for n in pl["mixture"]}
    nearest = mx.mass_nearest(fit.weights, dist, tolerance=np.inf)
    true = {n: float(np.mean(train.labels == n)) for n in pl["mixture"]}
    print(json.dumps({"seed": args.seed, "no_cutoff": nearest, "true": true}))


if __name__ == "__main__":
    main()
