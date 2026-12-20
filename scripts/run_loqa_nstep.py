# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "jax[cpu]==0.4.28",
#     "flax==0.8.4",
#     "optax==0.2.2",
#     "numpy<2",
#     "hydra-core==1.3.2",
#     "wandb",
# ]
# ///
"""Train LOQA with its own code and the paper's n-step opponent, and save the final policy.

    git submodule update --init third_party/loqa
    uv run scripts/run_loqa_nstep.py --game donation --seed 42

The tables of ``LOQA-paper`` and ``LOQA-tab`` in ``configs/learning_tournament.yaml`` come from
here. The settings are those of ``scripts/run_loqa_jax_ipd.sh`` with Table 3's n-step opponent
(N = 2). Their ``ipd.py`` has no option for the number of updates, for other payoffs or for
saving the policy, so those three are edited in memory; the submodule's files do not change.
Like the .sh, it declares their old JAX inline and not in our pyproject.toml.

``--game paper`` is the paper's IPD (-1, -3, 0, -2, 50 rounds), ``donation`` ours (2, -1, 3, 0,
49 rounds). Saves P(C) at START, CC, CD, DC, DD (own move first) in
``outputs/loqa_nstep/<game>_<seed>.json``.

JAX runs on one thread: with more, sums are added in another order, their last digit changes,
and 500 updates later so does the policy. Another machine can still differ in that way.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATES = {"START": [0, 0, 0, 0], "CC": [1, 0, 1, 0], "CD": [1, 0, 0, 1],
          "DC": [0, 1, 1, 0], "DD": [0, 1, 0, 1]}  # fmt: skip


def edited(source: str, game: str) -> str:
    def swap(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"expected once in their ipd.py: {old}")
        source = source.replace(old, new)

    if game == "donation":  # R, S, T, P of configs/adalign_tabular_donation_game.yaml
        swap("jp.array([-1., -3., 0, -2.])", "jp.array([2., -1., 3., 0.])")
        swap("jp.array([-1., 0., -3, -2.])", "jp.array([2., 3., -1., 0.])")
    swap("for i in range(500000):", "for i in _iterations(state):")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=["paper", "donation"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--loqa", type=Path, default=REPO / "third_party" / "loqa")
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "loqa_nstep")
    args = parser.parse_args()
    code, out = args.loqa.resolve() / "ipd.py", args.out.resolve()
    if not code.exists():
        parser.error(f"{code} not found: git submodule update --init third_party/loqa")
    source = edited(code.read_text(encoding="utf-8"), args.game)
    out.mkdir(parents=True, exist_ok=True)

    def iterations(state):
        # Their log of iteration n comes after n + 1 updates, so the .sh does n + 1 too.
        yield from range(args.iterations + 1)
        import jax
        import jax.numpy as jp

        key, p = jax.random.PRNGKey(0), []
        for obs in STATES.values():
            obs = {"obs": jp.array(obs, dtype=float), "rng": key, "t": 0}
            p.append(float(jp.exp(state["agent0"](obs)["logp"][0])))
        result = {"game": args.game, "seed": args.seed, "p": p, "order": list(STATES)}
        result["iterations"] = args.iterations + 1
        path = out / f"{args.game}_{args.seed}.json"
        path.write_text(json.dumps(result) + "\n", encoding="utf-8")
        print("saved", path, p, flush=True)

    rounds = 50 if args.game == "paper" else 49
    sys.argv = [
        "ipd.py", "wandb.state=disabled", "hp=logits", "hp.eval_every=500",
        "hp.batch_size=2048", f"hp.game_length={rounds}", "hp.qvalue.mode=mean",
        "hp.qvalue.train.lr_loss_qvalue=1e-2", "hp.actor.train.lr_loss_actor=1e-3",
        "hp.actor.train.entropy_beta=0.0", f"hp.seed={args.seed}",
        "hp.agent_replay_buffer.mode=disabled", "hp.epsilon_greedy=0.2",
        "hp.qvalue.replay_buffer.mode=disabled",
        "hp.differentiable_opponent.method=n_step",
        f"hydra.run.dir={(out / f'hydra_{args.game}_{args.seed}').as_posix()}",
    ]  # fmt: skip
    # Run it as if it were started by itself, in its own folder: hydra reads __main__.
    os.environ["XLA_FLAGS"] = (
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )
    sys.dont_write_bytecode = True  # keep the submodule clean
    os.chdir(code.parent)
    sys.path.insert(0, str(code.parent))
    module = type(sys)("__main__")
    module.__file__, module._iterations = str(code), iterations
    sys.modules["__main__"] = module
    exec(compile(source, str(code), "exec"), module.__dict__)


if __name__ == "__main__":
    main()
