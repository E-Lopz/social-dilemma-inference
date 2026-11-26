# Decisions log

A dated record of the choices that shape the project, so anyone (or any coding assistant)
can see what was decided, when, by whom, and why, without digging through PR threads.

What goes here:

- Choices shared between workstreams: environment and agent interfaces, evaluation protocol,
  the deep learning backend.
- Reproduction outcomes: whether our version of a paper's method matches its reported results,
  and any gap.
- Pinned third-party code: which repo, which commit, and why.

One row per decision, newest first. Keep the reason short; link the PR if there was a
discussion. Sign with initials: FEL = Francisco Emiliano Lopez, VM = Vivaik Malik,
KK = Kains Kavuluri.

| Date | Area | Decision | By |
|---|---|---|---|
| 2026-11-25 | envs | Every env has `n_actions` (actions per player), so generic agent code asks every game the same way. `IteratedMatrixGame` gets it as a property returning `stage.n_actions` (additive; `stage.n_actions` still works); `CoinGame` has it directly, since it has no stage game. | FEL |
| 2026-11-23 | envs | Iterated Stag Hunt = `IteratedMatrixGame` over `stag_hunt(R, S, T, P)`, same layout as the PD. Requires R > T ≥ P > S: no temptation (R > T) but stag is risky (P > S), so (Stag, Stag) and (Hare, Hare) are both equilibria. T = P is allowed. We do not enforce that (Hare, Hare) is the safer equilibrium (T + P > R + S); the payoff config decides. No Stag Hunt payoffs are sourced yet; payoffs are required arguments, as for the PD. | VM |
| 2026-11-23 | envs | In every two-action matrix game, action 0 is the cooperative action (C in the PD, Stag in the Stag Hunt) and action 1 the other (D, Hare). So `COOPERATE`, the state numbering (CC, CD, DC, DD) and memory-1 strategies carry over between games unchanged. | VM |
| 2026-11-21 | envs | Env interface: every env is a batched simulator, `reset(seed=..., batch_size=...)` and `step(actions) -> obs, rewards, done, info`, with one column per player. Small games also expose exact tables, `transitions[s, a0, a1, s']` and `rewards[s, a0, a1, s', i]`. Each player observes the state from its own side. Details in `sdi/envs/README.md`. | KK |
| 2026-11-21 | envs | IPD = `IteratedMatrixGame` over `prisoners_dilemma(R, S, T, P)`: fixed number of rounds, state = last executed joint action (`START, CC, CD, DC, DD`), optional execution noise as in Kleiman-Weiner et al. 2025. Payoffs are required arguments, never defaults. | KK |
| 2026-11-21 | agents | No IPD payoffs are assumed for the reproductions until sourced. AdAlign (arXiv v3, §5.1, App. B.1) gives 16 rounds, γ = 0.9 and batch 2048, but no payoff matrix. The ToM paper sets payoffs by a benefit/cost ratio; its mapping to R/S/T/P is not in the main text (check github.com/maxkw/evolution). | KK |
