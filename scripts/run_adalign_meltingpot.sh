#!/usr/bin/env bash
# Train, or evaluate, the Advantage Alignment authors' Melting Pot agents (Commons Harvest
# Open) with THEIR code: third_party/advantage-alignment/train.py @ 2065e43, unchanged.
# Linux or macOS only (Melting Pot's engine, dmlab2d, has no Windows wheel).
#
#   bash scripts/run_adalign_meltingpot.sh train SEED            # AdAlign, the paper's setting
#   ADALIGN_MODE=ppo bash scripts/run_adalign_meltingpot.sh train SEED
#   bash scripts/run_adalign_meltingpot.sh train SEED training.total_steps=200   # extra Hydra
#   bash scripts/run_adalign_meltingpot.sh eval SEED [--repeats 100] [--scenarios NAME ...]
#
# Environment variables:
#   ADALIGN_MODE     adalign (default) | ppo | ppo_sr (PPO with summed rewards)
#   ADALIGN_TAG      output folder name, default = the mode
#   ADALIGN_DEVICE   cuda (default) or cpu
#   ADALIGN_MP_PYTHON  python of an existing venv to use instead of the throwaway env.
#                    Needed on the GX10 (Linux aarch64): PyPI's aarch64 torch has no CUDA, so
#                    install a CUDA aarch64 torch yourself, plus the packages below.
#   ADALIGN_TORCH_INDEX  extra index for torch in the throwaway env, e.g.
#                    https://download.pytorch.org/whl/cpu for a small CPU-only env.
#
# Everything goes under outputs/adalign_mp/<tag>/seed<SEED>/: wandb/, memmap/ (replay
# buffers), hydra/, videos/, checkpoints/<random run id>/step_<n>/agent.pt, eval/ (the score table
# normalized_scores.csv and .md). wandb is disabled. The seed is required.
#
# Settings: configs/meltingpot_adalign.yaml lists every override on top of their
# configs/meltingpot_new.yaml, each with its source. In short, from the paper (arXiv
# 2406.14662v3): batch size 512 (Table 4; their yaml has 128) and 34,000 steps (Sec. 5.4;
# theirs runs until stopped). Everything else in Table 4 is already their yaml's value.
# PPO is their actor_loss_mode=naive, PPO with summed rewards adds sum_rewards=true.
# docs/decisions.md (2026-12-19) has the full comparison.
#
# Their repo pins no versions. These are from its time (April 2025), and run it: torch
# 2.6.0, torchrl 0.7.2 / tensordict 0.7.2 (the first torchrl releases with MeltingpotEnv
# are 0.6; 0.8 came after the repo's last commit), dm-meltingpot 2.4.0 (Dec 2024), numpy
# 1.26.4 (their requirements.txt). By default uv puts them in a throwaway env, so nothing is
# added to our pyproject.toml.
set -euo pipefail

cmd=${1:?usage: run_adalign_meltingpot.sh train|eval SEED [ARGS...]}
seed=${2:?usage: run_adalign_meltingpot.sh train|eval SEED [ARGS...]}
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${ADALIGN_MODE:-adalign}
tag=${ADALIGN_TAG:-$mode}

if [[ ! -f "$root/third_party/advantage-alignment/train.py" ]]; then
    echo "submodule missing: git submodule update --init third_party/advantage-alignment" >&2
    exit 1
fi

if [[ -n "${ADALIGN_MP_PYTHON:-}" ]]; then
    python=("$ADALIGN_MP_PYTHON")
else
    index=()
    if [[ -n "${ADALIGN_TORCH_INDEX:-}" ]]; then
        index=(--extra-index-url "$ADALIGN_TORCH_INDEX")
    fi
    python=(uv run --no-project --python 3.12 "${index[@]}"
        --with "torch==2.6.0" --with "torchrl==0.7.2" --with "tensordict==0.7.2"
        --with "dm-meltingpot==2.4.0" --with "numpy==1.26.4"
        --with "hydra-core==1.3.2" --with "wandb==0.19.9" --with "einops==0.8.1"
        --with "imageio==2.37.0" --with imageio-ffmpeg --with "pyarrow==19.0.1"
        --with "pandas==2.2.3" --with tqdm --with pyyaml python)
fi

export PYTHONDONTWRITEBYTECODE=1  # keep the submodule clean
export WANDB_MODE=disabled
extra=()
if [[ -n "${ADALIGN_DEVICE:-}" ]]; then
    extra=(--device "$ADALIGN_DEVICE")
fi
exec "${python[@]}" -u "$root/scripts/adalign_meltingpot.py" "$cmd" \
    --mode "$mode" --tag "$tag" --seed "$seed" "${extra[@]}" "$@"
