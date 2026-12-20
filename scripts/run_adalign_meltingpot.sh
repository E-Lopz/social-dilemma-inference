#!/usr/bin/env bash
# Train, or evaluate, the Advantage Alignment authors' Melting Pot agents (Commons Harvest
# Open) with THEIR code: third_party/advantage-alignment/train.py @ 2065e43, unchanged.
# Linux only in practice (Melting Pot's engine, dmlab2d, has Linux and macOS wheels, no
# Windows).
#
#   bash scripts/run_adalign_meltingpot.sh train SEED           # AdAlign, the paper profile
#   ADALIGN_MODE=ppo bash scripts/run_adalign_meltingpot.sh train SEED
#   bash scripts/run_adalign_meltingpot.sh train SEED training.total_steps=200   # extra Hydra
#   bash scripts/run_adalign_meltingpot.sh eval SEED [--repeats 100] [--scenarios a,b]
#   bash scripts/run_adalign_meltingpot.sh sweep [--seeds 42 43 ...]    # train seeds in turn
#   bash scripts/run_adalign_meltingpot.sh select [--seeds 42 43 ...]   # score all, pick best
#
# sweep and select use the paper's seeds, 42 to 51 (their deleted sweep scripts), unless
# --seeds is given. sweep trains one seed after the other (24 hours each on an L40S in the
# paper); on a cluster, launch one `train` per seed instead. select evaluates the FINAL
# checkpoint of every seed (100 repeats per scenario), writes the per-seed table, the best
# seed, and the mean and standard error over seeds to
# outputs/adalign_mp/<tag>/<mode>/summary.{csv,md,json}. Best of 10 is the paper's protocol
# (Fig. 4) and is optimistic; the mean and its standard error are the honest number. Use
# the same rule for every method. `--scenarios` takes a comma-separated list, and any
# argument the CLI does not know is a Hydra override.
#
# Environment variables:
#   ADALIGN_MODE     adalign (default) | ppo | ppo_sr (PPO with summed rewards)
#   ADALIGN_PROFILE  paper (default) | repo. configs/meltingpot_adalign.yaml says what each is.
#   ADALIGN_TAG      output folder name, default "main"
#   ADALIGN_DEVICE   cuda (default) or cpu
#   ADALIGN_MP_PYTHON  python of an existing venv to use instead of the throwaway env (GX10,
#                    see below).
#   ADALIGN_TORCH_INDEX  extra index for torch in the throwaway env, e.g.
#                    https://download.pytorch.org/whl/cpu for a small CPU-only env, or
#                    https://download.pytorch.org/whl/cu130 for CUDA 13.
#
# Everything goes under outputs/adalign_mp/<tag>/<mode>/seed<SEED>/: launch.json (mode,
# profile, seed, overrides), wandb/, memmap/ (replay buffers, DELETE after each run: with the
# paper profile it is about 9 GB per run (measured), with the repo profile about 250 GB apparent
# size, see docs/decisions.md), hydra/, videos/, checkpoints/<random run id>/step_<n>/
# agent.pt, eval/ (normalized_scores.csv and .md, which also say which checkpoint, step and
# mode they scored). wandb is disabled. The seed is required. If a seed folder has several
# runs, eval raises unless you pass --run-id <run id> or --checkpoint <agent.pt>.
#
# Settings: configs/meltingpot_adalign.yaml lists every override on top of their
# configs/meltingpot_new.yaml, each with its source. docs/decisions.md (2026-12-19) has the
# comparison with the paper.
#
# Versions. Their repo pins only numpy. These are the set that resolves on Linux x86_64 and
# aarch64 and that we ran their train and evaluation with: python 3.12, torch 2.9.1, torchrl
# 0.10.1, tensordict 0.10.0, tensorflow 2.20.0, dmlab2d 1.0.2, dm-meltingpot 2.4.0, numpy
# 1.26.4. (torchrl and tensordict 0.7.x have no aarch64 wheels, and torch 2.6 has no kernels
# for the GX10's Blackwell GPU. On python 3.12 only dmlab2d 1.0.2 exists anyway.) By default
# uv puts them in a throwaway env: nothing is added to our pyproject.toml.
#
# Not PyTorch only: dm-meltingpot is an sdist that downloads Melting Pot's assets when it
# is installed (it needs the network), and it depends on tensorflow, which runs the
# scenarios' background bots. That is unavoidable, for training and for evaluation.
#
# GX10 (Linux aarch64, GB10 GPU) setup, once:
#   1. sudo apt-get install libgl1 libglib2.0-0     # opencv needs libGL
#   2. uv venv --python 3.12 ~/venv-adalign-mp
#      uv pip install --python ~/venv-adalign-mp/bin/python \
#          --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 \
#          --index-strategy unsafe-best-match "torch==2.9.1" "torchrl==0.10.1" \
#          "tensordict==0.10.0" "tensorflow==2.20.0" "dm-meltingpot==2.4.0" "numpy==1.26.4" \
#          "hydra-core==1.3.2" "wandb==0.19.9" "einops==0.8.1" "imageio==2.37.0" \
#          imageio-ffmpeg "pyarrow==19.0.1" "pandas==2.2.3" tqdm pyyaml
#   3. ~/venv-adalign-mp/bin/python -c "import torch; print(torch.cuda.is_available(),
#      torch.cuda.get_device_capability())"   # must print True and a capability, or stop
#   4. a tiny run on the GPU:
#      ADALIGN_MP_PYTHON=~/venv-adalign-mp/bin/python bash scripts/run_adalign_meltingpot.sh \
#          train 0 env.batch=2 training.batch_size=4 training.total_steps=2 \
#          env.max_env_steps=30 training.eval_every=1000 rb_size=200 agent_rb_size=10
#   5. then the real runs, with ADALIGN_MP_PYTHON set as in 4.
set -euo pipefail

usage="usage: run_adalign_meltingpot.sh train|eval SEED [ARGS...] | sweep|select [ARGS...]"
cmd=${1:?$usage}
mode=${ADALIGN_MODE:-adalign}
profile=${ADALIGN_PROFILE:-paper}
tag=${ADALIGN_TAG:-main}
root=$(cd "$(dirname "$0")/.." && pwd)

case "$cmd" in
    train | eval)
        seed=${2:?$usage}
        shift 2
        seed_args=(--seed "$seed")
        ;;
    sweep | select)
        shift 1
        seed_args=()
        ;;
    *)
        echo "$usage" >&2
        exit 1
        ;;
esac

if [[ ! -f "$root/third_party/advantage-alignment/train.py" ]]; then
    echo "submodule missing: git submodule update --init third_party/advantage-alignment" >&2
    exit 1
fi

if [[ -n "${ADALIGN_MP_PYTHON:-}" ]]; then
    python=("$ADALIGN_MP_PYTHON")
else
    index=()
    if [[ -n "${ADALIGN_TORCH_INDEX:-}" ]]; then
        index=(--extra-index-url "$ADALIGN_TORCH_INDEX" --index-strategy unsafe-best-match)
    fi
    python=(uv run --no-project --python 3.12 ${index[@]+"${index[@]}"}
        --with "torch==2.9.1" --with "torchrl==0.10.1" --with "tensordict==0.10.0"
        --with "tensorflow==2.20.0" --with "dm-meltingpot==2.4.0" --with "numpy==1.26.4"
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
    --mode "$mode" --profile "$profile" --tag "$tag" \
    ${seed_args[@]+"${seed_args[@]}"} ${extra[@]+"${extra[@]}"} "$@"
