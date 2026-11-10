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

To pin once the upstream repos are confirmed:

- Advantage Alignment (Duque et al. 2024) reference code.
- Bayesian theory of mind agent (Kleiman-Weiner et al. 2025) reference code.

Melting Pot is a pip dependency (`uv sync --extra meltingpot`), not a submodule.
