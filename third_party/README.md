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

To pin once the upstream repo is confirmed:

- Advantage Alignment (Duque et al. 2024) reference code.

Melting Pot is a pip dependency (`uv sync --extra meltingpot`), not a submodule.
