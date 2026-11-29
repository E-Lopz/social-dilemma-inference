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
| 2026-11-29 | agents | Agent interface: one agent per seat, `reset(batch_size)` and `act(obs, rng) -> actions` on int arrays of shape `(B,)`, all randomness from the passed `numpy.random.Generator`; the obs is already from the seat's side, so one agent works in either seat. First implementation: `FixedAgent` (memory-1 strategies). Learning updates are not yet specified. Proposed, to be confirmed by FEL and KK. Details in `sdi/agents/README.md`. | VM |
| 2026-11-25 | envs | Every env has `n_actions` (actions per player), so generic agent code asks every game the same way. `IteratedMatrixGame` gets it as a property returning `stage.n_actions` (additive; `stage.n_actions` still works); `CoinGame` has it directly, since it has no stage game. | FEL |
| 2026-11-25 | envs | Coin Game rules follow LOQA (github.com/MiladInk/loqa @ `32f50c9`, `coin_game.py`): 3 x 3 torus in LOQA's config, 4 moves and no stay, one coin, +1 to each taker and `-penalty` to the owner if the other player took it (so both on the coin gives the owner 1 - penalty), new coin after a pickup only, uniform over cells without a player, owner alternating; players may share a cell; player 1's observation is swapped. Why LOQA: its code is available and we based ours on it; AdAlign has no public Coin Game code (github.com/jduquevan/advantage-alignment @ `2065e43`). When reproducing AdAlign, take into account that its exact Coin Game setup is not published, so check our rules against its paper. | FEL |
| 2026-11-25 | envs | Coin Game penalty: we use 2, as LOQA and every implementation we read (LOLA, POLA, M-FOS, JaxMARL). `penalty` stays a required argument, like the IPD payoffs, so configs set 2 and name LOQA as the source; it must be > 1, else there is no dilemma. When reproducing AdAlign, take into account that its paper (arXiv 2406.14662v3, Sec. 5.2) says 3, and evaluates on episodes of 16 steps (Fig. 2 caption; LOQA's config uses 50). | FEL |
| 2026-11-25 | envs | Coin Game state includes, for each colour, who took the last coin of that colour (nobody yet, player 0 or player 1; on a tie, the player who does not own it), as LOQA's `prev_coin_takers`. Like the IPD's memory-1 state, with one coin as one round of the dilemma: without it, a policy on the state cannot retaliate, and exact results and best responses would only cover memoryless strategies. Chosen over "only the most recent pickup" because it matches the reference and keeps a robbery in memory until that colour is taken again. 3 x 3 = 9 values, 13122 states at 3 x 3. It is not in `encode` (the network input), matching LOQA's observation. | FEL |
| 2026-11-25 | envs | Coin Game has the same execution `noise` as the IPD (a random other move), so the Bayesian ToM agent, which needs every action to have nonzero likelihood, can be run on it. | FEL |
| 2026-11-25 | envs | Coin Game exact tables are sparse and factored: `SparseTables` (`sdi/envs/tables.py`), a noise kernel `K[a, e]` plus successor lists `next_states/next_probs[s, e0, e1, k]` per executed joint move, `rewards[s, e0, e1, i]` and an `initial[s]` distribution. Why: a dense `P[s, a0, a1, s']` (about 13k states with memory) is several GB, and folding noise into the successor lists multiplies them by 16. Each game keeps its own table format for now: the IPD stays dense, the Coin Game is sparse. Revisit when inference code is written, if handling two formats gets in the way. `tests/envs/test_tables.py` already checks the sparse code against the IPD written in sparse form. | FEL |
| 2026-11-23 | envs | Iterated Stag Hunt = `IteratedMatrixGame` over `stag_hunt(R, S, T, P)`, same layout as the PD. Requires R > T ≥ P > S: no temptation (R > T) but stag is risky (P > S), so (Stag, Stag) and (Hare, Hare) are both equilibria. T = P is allowed. We do not enforce that (Hare, Hare) is the safer equilibrium (T + P > R + S); the payoff config decides. No Stag Hunt payoffs are sourced yet; payoffs are required arguments, as for the PD. | VM |
| 2026-11-23 | envs | In every two-action matrix game, action 0 is the cooperative action (C in the PD, Stag in the Stag Hunt) and action 1 the other (D, Hare). So `COOPERATE`, the state numbering (CC, CD, DC, DD) and memory-1 strategies carry over between games unchanged. | VM |
| 2026-11-21 | envs | Env interface: every env is a batched simulator, `reset(seed=..., batch_size=...)` and `step(actions) -> obs, rewards, done, info`, with one column per player. Small games also expose exact tables, `transitions[s, a0, a1, s']` and `rewards[s, a0, a1, s', i]`. Each player observes the state from its own side. Details in `sdi/envs/README.md`. | KK |
| 2026-11-21 | envs | IPD = `IteratedMatrixGame` over `prisoners_dilemma(R, S, T, P)`: fixed number of rounds, state = last executed joint action (`START, CC, CD, DC, DD`), optional execution noise as in Kleiman-Weiner et al. 2025. Payoffs are required arguments, never defaults. | KK |
| 2026-11-21 | agents | No IPD payoffs are assumed for the reproductions until sourced. AdAlign (arXiv v3, §5.1, App. B.1) gives 16 rounds, γ = 0.9 and batch 2048, but no payoff matrix. The ToM paper sets payoffs by a benefit/cost ratio; its mapping to R/S/T/P is not in the main text (check github.com/maxkw/evolution). | KK |
