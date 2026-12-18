"""Seed-generic configs: ``{seed}`` in a string of a config is replaced by the run's seed.

A config can then name the files of another stage by seed (``.../seed{seed}/prior_em.npz``)
and run for any seed unchanged. A config with a literal ``seed0`` still works. Only
``{seed}`` is replaced, so other placeholders such as ``{opponent}`` are left for later.
"""

from typing import Any


def with_seed(config: Any, seed: int) -> Any:
    """A copy of a config (nested dicts and lists) with ``{seed}`` replaced in every string."""
    if isinstance(config, str):
        return config.replace("{seed}", str(seed))
    if isinstance(config, dict):
        return {key: with_seed(value, seed) for key, value in config.items()}
    if isinstance(config, list):
        return [with_seed(value, seed) for value in config]
    return config
