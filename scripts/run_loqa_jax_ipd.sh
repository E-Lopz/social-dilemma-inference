#!/usr/bin/env bash
# Run LOQA's own JAX code on the IPD (third_party/loqa/ipd.py), as reference for our port.
#
#   bash scripts/run_loqa_jax_ipd.sh 42          # seed 42, 7,000 iterations
#   bash scripts/run_loqa_jax_ipd.sh 42 500      # seed 42, 500 iterations
#   LOQA_TAG=nstep bash scripts/run_loqa_jax_ipd.sh 42 7000 hp.differentiable_opponent.method=n_step
#
# Arguments after ITERATIONS are extra Hydra overrides, added after the README's. Set
# LOQA_TAG to keep such runs apart: their logs go to outputs/loqa_jax/<LOQA_TAG>/.
#
# The training command is their README.md line 28, with wandb off. The paper trains for
# 4,500 iterations (Section 6.1) but its Figure 1 caption says 7,000, so 7,000 is the
# default, as in configs/loqa_tabular_ipd.yaml. Their loop runs up to 500,000 and has no
# flag to stop earlier, so this script stops it once it has logged iteration N (their log
# at i comes after update i, so that is N + 1 updates).
#
# Every 100 iterations it prints P(C), P(D) per state ("state: CC, ... p_0: [P(C) P(D)]").
# Log: outputs/loqa_jax/seed<SEED>.log. Read it with:
#   grep -E "^iteration|p_0" outputs/loqa_jax/seed42.log | tail -6
#
# Their repo pins no versions; these are versions from its time (May 2024) that run it
# (jax.tree_map was removed in later JAX). By default uv puts them in a throwaway env:
# nothing is added to our pyproject.toml. To use your own venv instead, point
# LOQA_JAX_PYTHON at its python:
#   LOQA_JAX_PYTHON=~/venv-loqa-jax/bin/python bash scripts/run_loqa_jax_ipd.sh 42
set -euo pipefail

seed=${1:?usage: run_loqa_jax_ipd.sh SEED [ITERATIONS] [HYDRA OVERRIDES...]}
iterations=${2:-7000}
shift $(($# < 2 ? $# : 2))
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/outputs/loqa_jax${LOQA_TAG:+/$LOQA_TAG}"
mkdir -p "$out"

if [[ -n "${LOQA_JAX_PYTHON:-}" ]]; then
    python=("$LOQA_JAX_PYTHON")
else
    python=(uv run --no-project --python 3.12
        --with "jax[cpu]==0.4.28" --with "flax==0.8.4" --with "optax==0.2.2"
        --with "numpy<2" --with "hydra-core==1.3.2" --with wandb python)
fi

cd "$root/third_party/loqa"
export PYTHONDONTWRITEBYTECODE=1  # keep the submodule clean
"${python[@]}" -u -W ignore ipd.py wandb.state=disabled \
    hp=logits hp.eval_every=100 hp.batch_size=2048 hp.game_length=50 \
    hp.qvalue.mode=mean hp.qvalue.train.lr_loss_qvalue=1e-2 \
    hp.actor.train.lr_loss_actor=1e-3 hp.actor.train.entropy_beta=0.0 \
    hp.seed="$seed" hp.agent_replay_buffer.mode=disabled hp.epsilon_greedy=0.2 \
    hp.qvalue.replay_buffer.mode=disabled "$@" \
    hydra.run.dir="$out/seed$seed" 2>&1 |
    tee "$out/seed$seed.log" |
    # Stop after the full log of iteration N; python then dies on its next print.
    awk -v n="$iterations" '$0 == "iteration " n {seen = 1} seen && /^Episodes 0:/ {exit}' ||
    true
echo "done: $out/seed$seed.log"
