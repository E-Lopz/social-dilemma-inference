# sdi/agents

One module per agent: the control-as-inference agent (exact and variational), the AdAlign
reproduction (Duque et al. 2024), the Bayesian theory-of-mind reproduction
(Kleiman-Weiner et al. 2025), and RL baselines.

- Reproductions follow the paper's setup (payoffs, discount, horizon, hyperparameters) and
  record any gap from the paper's numbers in `docs/decisions.md`.
- Upstream reference code lives in `third_party/` as submodules; adapters live here.
