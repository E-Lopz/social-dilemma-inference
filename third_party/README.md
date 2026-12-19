# third_party

Reference implementations, pinned as git submodules. Never copy their code into `sdi/`;
patches and adapters go in our own package.

Add one with:

```bash
git submodule add <repo-url> third_party/<name>
git -C third_party/<name> checkout <commit>
git add .gitmodules third_party/<name>
```

then record the repo, the commit and why that commit in `docs/decisions.md`.

After cloning this repo: `git submodule update --init`.

Pinned:

- `evolution/`: Bayesian theory of mind agent (Kleiman-Weiner et al. 2025),
  github.com/maxkw/evolution. It has no license file, so it is only ever run from here,
  never copied. It needs NumPy < 2 and its own dependencies, which stay out of
  `pyproject.toml`: `scripts/tom_reference.py` declares them inline and runs in its own
  environment, locked in `scripts/tom_reference.py.lock`:

  ```bash
  uv run --script scripts/tom_reference.py --config configs/tom_reference.yaml --seed 0
  ```

- `advantage-alignment/`: Advantage Alignment (Duque et al. 2024), the authors' PyTorch code,
  github.com/jduquevan/advantage-alignment @ `2065e43`. It only has Melting Pot's Commons
  Harvest Open (AdAlign, and PPO as `actor_loss_mode: naive`). It runs unchanged from
  here, in a throwaway environment with versions of April 2025 (Linux or macOS only):

  ```bash
  bash scripts/run_adalign_meltingpot.sh train 0                    # AdAlign, seed 0
  ADALIGN_MODE=ppo bash scripts/run_adalign_meltingpot.sh train 0   # PPO baseline
  bash scripts/run_adalign_meltingpot.sh eval 0                     # normalized scores
  ```

  The paper's settings are in `configs/meltingpot_adalign.yaml`.

Melting Pot is a pip dependency (`uv sync --extra meltingpot`), not a submodule.
