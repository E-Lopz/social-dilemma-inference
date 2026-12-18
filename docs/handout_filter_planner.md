# Forward filter + planner: the whole investigation

Handout for the team, FEL, 2026-12-18. Branches `feat/forward-filtering` (everything up to
A\*) and `feat/learning-opponents` (learners, heatmaps, this handout). Nothing is pushed.
Numbers are mean payoff per round for our agent (per step in the Coin Game), with a 95%
interval over seeds where given. Details are in the reports listed at the end.

## 1. The answer in one page

We built an agent for repeated social dilemmas by **control as inference** (Levine 2018):

1. **Filter forward:** keep a belief over *who* the opponent is, updated by Bayes' rule
   from its moves.
2. **Plan backward:** a soft Bellman backup over the next few rounds, against that belief,
   and play π ∝ exp(Q/α).

What made it work, in the order we found it:

| Step | What it adds | Why it matters |
|---|---|---|
| Opponent types with memory | a ToM-like type keeps a belief about *us*, which we can compute | the planner sees that defecting now costs trust later |
| Tree planner (Design A) | plans over the next 4 rounds, carrying every type's memory | a plain next-move table can't show trust changing |
| Hazard h = 0.02 (A-h) | the opponent may become a new type at any round | reads switchers, forgives errors |
| MAP-EM prior (A\*) | prior over types learned from recorded games | calibrated to a population, not a guess |
| Learner types (A\* + learners) | types whose memory is what they have learned | the planner shapes how the opponent learns |

**Best design per game:**

| Game | Best | Score (no error / 0.1) | Runner-up |
|---|---|---|---|
| IPD, 31 opponents, new seeds | A\* + learners | 1.506 / 1.136 | A\* 1.439 / 1.122 |
| IPD, 16 opponents with learning planners | A\* + learners | 1.390 / 1.052 | A-h + learners 1.315 / 1.017 |
| Coin Game, new seeds | Design B (no error), A-h (with errors) | 0.231 / 0.173 | — |

ToM (Kleiman-Weiner et al. 2025, our version) is the reference: it is never the best.

## 2. The graphical model

Everything is one hidden Markov model, read two ways.

```
θ          opponent type (ToM, AllC, a table, a learner ...), drawn from the prior
m_t        the type's memory: its belief about us (ToM), counts, Q-values ...
s_t        last round's moves, seen by both players
a_t, b_t   our move, its move;  b_t ~ p_θ(b | s_t, m_t)
m_{t+1} = f_θ(m_t, s_t, s_{t+1})      deterministic, from shared moves only
θ_{t+1} = θ_t with prob. 1 - h, else a fresh draw from the prior   (hazard)
```

**Why m_t is the key.** f_θ reads only moves both players saw, so for each θ we can compute
m_t exactly. Then:

- **Filter:** b(θ | h_t) ∝ p(θ) Π_t p_θ(b_t | s_t, m_t). With the hazard it is an HMM
  forward pass: b' = (1 - h) Bayes(b) + h prior. Exact, cheap (10-22 types).
- **Only executed moves matter.** Our own slips have the same probability whatever θ is,
  so they cancel from Bayes' rule. The belief depends only on what both players saw.
- **Planner:** a tree over the next 4 rounds of histories. Along each branch it updates
  the belief *and* every type's memory. So in a branch where we defect, the ToM type
  trusts us less afterwards, and the backward pass prices that in. This is a soft Bellman
  backup on the belief MDP (history, belief).

Pictures: `docs/figures/design_a_who.svg` (Design A), `design_b_how.svg` (Design B),
`design_ah_best.svg` (A-h), `design_final.svg` (A\*).

## 3. How we got here

### 3.1 The forward filter (2026-12-09 to 12-11)

- **Type filter:** Bayes' rule over a list of fixed strategies. Correct, but against an
  opponent not on the list it becomes confident in the closest wrong entry.
- **Adding counting learners to the list** fixed unlisted fixed players (Random 0.66 →
  1.33), but cost against reactive ones (ToM 1.84 → 1.58). Lesson: **a learner that has
  seen nothing says "my move changes nothing", and against that, defecting is best.**
  Cooperating first needs an expectation of reciprocity.
- **So we added "a partner like me"**: a ToM reciprocator type, with its belief about us as
  memory. That is the first row of the table in section 1, and it is what everything
  below builds on.

### 3.2 Two designs (2026-12-17)

| | Design A: who is the opponent? | Design B: how does it answer? |
|---|---|---|
| Hidden variable | type θ (with memory) | memory-1 table φ, with changepoints |
| Prior | a list of types | mixture of archetypes (reciprocal, nice, nasty, unknown) |
| Filter | Bayes over θ | Adams-MacKay changepoint filter (HMM over run length) |
| Plan | tree over 4 rounds, memories carried | soft backup on 5 states, against the mean table |
| Good at | partners who reason about us | any memory-1 player; opponents that change |
| Weak at | players off the list | partners with long memory, under errors |

Both match ToM or better in the IPD. Design A on the Coin Game *is* ToM (same model, same
moves), as the exact test predicts.

### 3.3 Which is best? The hazard (2026-12-17)

5 seeds, opponent groups (listed, off-list, switchers, learners, other agents). The winner
under errors was **A-h: Design A plus Design B's one idea, that the opponent may change**
(h = 0.02). IPD at error 0.025: A-h 1.270, Design B 1.221, ToM 1.175.

Why the hazard helps, two ways:
- **Switchers:** against opponents that change strategy mid-game, A's score rose from
  0.47 to 0.70 (B: 0.89).
- **Forgiveness:** a reciprocator's error looks like a defection for a moment. Without a
  hazard A stays convinced; with one, its belief drifts back to the prior. It is generous
  tit-for-tat's idea, but derived from the model.

### 3.4 Can the filter feed a plain soft backup? (2026-12-18)

We gave the filter's next-move prediction to the plain soft backup instead of the tree.
**It loses 0.2-0.5 per round.** After ten rounds of cooperation the table says "it still
cooperates 60% right after we defect", so a defection looks almost free. A reciprocator's
trust drops for many rounds, which only the tree (carrying memories) sees. **The planner
needs the types themselves, not only the filter's table.**

### 3.5 Vivaik's max-ent types (2026-12-18)

A log-linear opponent over four features (nice, reciprocal, WSLS, reputation), 81 types, and
a prior learned by EM. Inside our filter and tree: as good as our types on fixed strategies
(EM found their tables from data), but 0.19 vs 1.72 against ToM. The reputation feature
can't stand in for a real belief about us. **What we kept: EM for the prior.**

### 3.6 The best version: A\* (2026-12-18)

Screened one change at a time (seeds 0-2), confirmed on new seeds 10-14 and 11 held-out
opponents.

- **MAP-EM prior.** Plain EM forgot the wary ToM (it never appeared in the data): 1.48 →
  0.19 against it at error 0.1. A Dirichlet prior (20 pseudo-games per type) keeps a
  share for types with no data. This is MAP estimation (Bishop 2006, Sec. 2.2.1).
- **The plan expects changes too**, so the backward pass assumes what the filter assumes.
  Tiny but consistent (+0.005 to +0.008).
- **The size of h barely matters** (0.01 to 0.05 within noise), but h = 0 loses 0.03-0.07.

| IPD, new seeds, 31 opponents | No error | 0.025 | 0.1 |
|---|---|---|---|
| **A\*** | **1.439** ±0.005 | **1.274** ±0.007 | **1.122** ±0.009 |
| A-h | 1.392 ±0.004 | 1.272 ±0.006 | 1.090 ±0.007 |
| Design B with changepoints | 1.430 ±0.003 | 1.222 ±0.011 | 1.052 ±0.009 |
| ToM | 1.331 ±0.003 | 1.146 ±0.007 | 1.028 ±0.008 |

A\* is best on the held-out opponents at every error rate. Its one cost: WaryToM at error
0.1 (0.35 vs 1.54 for A-h), because the learned prior gives the wary type only 4.5%.

### 3.7 The Coin Game

The board has 13,122 states, so we plan on a two-behaviour game instead: each step a player
picks a walk, Always Cooperate or Always Defect (a Prisoner's Dilemma per step, R ≈ 0.35,
T ≈ 0.64). A board move is **soft evidence** about the walk: e(b) = P(move | walk b), and
the filter becomes b'(k) ∝ b(k) Σ_x p_k(x) e(x). Lesson: **α is in payoff units**; a step
pays a tenth of an IPD round, so α = 0.02, not 0.1.

| Coin Game, new seeds | No error | 0.1 |
|---|---|---|
| Design B | **0.231** | 0.169 |
| A-h | 0.211 | **0.171** |
| A-h, plan expects changes | 0.212 | **0.173** |
| A\* (EM prior) | 0.191 | **0.172** |
| ToM | 0.196 | 0.152 |

**A\* is worse here:** EM gave 43% to the "stranger" (a biased coin) because the Random
player's games and noisy board moves look like a coin. It exploits the easy opponents and
cooperates less with reciprocators. A learned prior is only as good as its data.

### 3.8 Weaknesses, and one more fix to the model

Where we still lose: Repentant (we never test it again once it defects), opponents that
switch often (Design B adapts faster), WaryToM (A\* only), and learners. We tried a type for
"any memory-1 strategy", learned from counts so the tree can plan to probe
(`UnknownTableType`): +0.003 to +0.007, not adopted.

### 3.9 Opponents that learn (2026-12-18, new branch)

**A learner is one more type: its memory is what it has learned, its memory update is its
learning rule.** Nothing else changes: the filter infers how it learns, the tree sees how
our moves change what it learns, so it plans to teach it (opponent shaping, in one game).

| Learner type | Memory | Plays |
|---|---|---|
| Q-learner | Q(o, b) | epsilon-greedy |
| Learning planner (LOQA-like) | counts of how we answer | soft-optimal against that model of us |
| Policy gradient (held out) | logits | softmax |

12 learner types join the prior (10%, or set by EM for A\*). New seeds, 16 opponents:

| | No error | 0.025 | 0.1 |
|---|---|---|---|
| A-h | 1.125 | 1.017 | 0.969 |
| A\* | 1.138 | 1.030 | 0.938 |
| A-h + learners | 1.315 | 1.192 | 1.017 |
| **A\* + learners** | **1.390** | **1.252** | **1.052** |

- Ahead on 5 of 5 seeds at every rate. The filter finds the right learner (35-70% of the
  belief on its exact settings).
- **Shaping needs look-ahead:** against the patient learning planner, a 1-round plan gets
  0.16 (it learns to defect), a 4-round plan gets 1.50 (it learns to cooperate).
- It carries over to learners with unlisted settings, **not to a kind we never modelled**
  (policy gradient: no gain).
- Costs: about 7 times slower; A-h + learners loses against Grim (1.78 → 1.29) because it
  sometimes defects to test whether the opponent learns.

**Against the full 31-opponent IPD field** (no learning planners in it, two Q-learners),
new seeds 10-14:

| | No error | 0.025 | 0.1 |
|---|---|---|---|
| A-h | 1.392 | 1.272 | 1.090 |
| A\* | 1.439 | 1.274 | 1.122 |
| A-h + learners | 1.412 | 1.293 | 1.108 |
| **A\* + learners** | **1.506** | **1.338** | **1.136** |

- A\* + learners is the best design on this field too, ahead of A\* on 5 of 5 seeds at every
  rate (+0.067, +0.065, +0.014). The gain shrinks with errors.
- Where it gains: the learners (Myopic 0.71 → 1.42), and opponents that drift like one
  (MaxEnt-EM-h 0.55 → 1.36, Repentant, Burnout, MostlyC).
- **The learned prior protects it.** A-h + learners loses against Grim, Firm and Reactive
  (about 2.0 → 1.3) because it probes. A\* + learners does not (Grim stays at 2.02).
- Costs: against the planners Robust and ToM-like opponents, with errors (Robust 1.64 →
  1.43, TrustingToM 1.49 → 1.24, ToM 1.74 → 1.60 at 0.1). And it is about 7 times slower.

## 4. Every design against every opponent

Red outline: the best design against that opponent.

![IPD round robin](figures/round_robin_ipd.svg)

![Coin Game round robin](figures/round_robin_coin_game.svg)

## 5. What we learned

1. **The filter is only as good as its types.** Bayes' rule is exact; the list is the
   model. Off-list opponents get matched to the closest wrong type.
2. **Memory in the type is what makes planning work.** A type that knows how the opponent
   thinks about us lets the tree price trust. A table of next moves can't.
3. **Never be certain.** The hazard (an HMM over types) gives change detection and
   forgiveness for free, and the exact value barely matters.
4. **Priors decide the opening.** A flat prior defects first (to tell a reciprocator from a
   pushover) and gets punished. A prior learned from a population fixes that, with
   pseudo-counts for what the data never showed.
5. **Learning opponents fit the same model.** Their learning rule is just a memory update,
   and look-ahead is what turns modelling them into shaping them.

## 6. What did not work

| Idea | Result |
|---|---|
| Counting learners with a flat start, among the types | defect first, punished by reactive opponents |
| Look-ahead without a reciprocator type | probes, and loses against Grim and ToM |
| Filter + plain soft backup | −0.2 to −0.5: a table can't show trust changing |
| Max-ent types instead of ours | −0.14 to −0.16: lose against ToM |
| Max-ent types as a catch-all | no effect, 8 times slower |
| Plain EM (no pseudo-counts) | forgets types absent from the data |
| EM prior in the Coin Game | worse than A-h (0.191 vs 0.211) |
| "Any memory-1 strategy" type | no real gain |

## 7. How far to trust this

- **The field is ours.** We chose the opponents. Groups, held-out opponents and new seeds
  limit this, but a different population can change the order (a field of wary reasoners
  favours A-h over A\*).
- **Screen, then confirm.** Every variant was chosen on seeds 0-2 and checked on seeds
  10-14; the reported finals are the confirmations.
- **Short games** (49-50 rounds), two games, one board size.
- **Learning within one game only.** LOQA and Advantage Alignment learn across thousands of
  games. Our AdAlign and naive runs ended up defecting and play frozen.

## 8. Open decisions and next steps

1. Which design to put forward for the IPD: A\* + learners (best on both fields) or A\*
   (close with errors, 7 times faster, no probing cost against planners).
2. Keep A-h for the Coin Game, or find better data for its EM prior.
3. Learning across games: carry a learner's memory between games, and let the tree look
   past the end of one.
4. Learner types in the Coin Game, on the two-behaviour game.
5. Design B's weakness under errors (one-round memory) is still open.

## 9. Where things are

| What | Where |
|---|---|
| Filter + tree planner (types, hazard, plan) | `sdi/inference/history_planner.py` |
| Opponent types (ToM reciprocator, table, stranger, unknown table) | `sdi/inference/opponent_types.py` |
| Learner types | `sdi/inference/learner_types.py` |
| Max-ent types, EM prior | `sdi/inference/maxent_types.py` |
| Design B | `sdi/agents/reactive_agent.py` |
| Coin Game planner, soft evidence | `sdi/agents/coin_planner.py` |
| Filter + plain backup | `sdi/agents/filter_backup.py` |
| Players from configs | `sdi/evaluation/players.py` |
| Comparison with intervals | `sdi/evaluation/compare.py`, `scripts/compare_designs.py` |
| Heatmaps | `scripts/plot_round_robin.py` |
| Final configs | `configs/final_ipd.yaml`, `configs/final_coin_game.yaml`, `configs/final_learners_ipd.yaml` |
| Reports | `docs/forward_filtering_handout.md`, `docs/planner_report.md`, `docs/design_comparison.md`, `docs/final_report.md`, `docs/learning_opponents.md`, `docs/overnight_report.md` |

```
uv run python scripts/compare_designs.py --config configs/final_ipd.yaml --report
uv run python scripts/compare_designs.py --config configs/final_learners_ipd.yaml --report
uv run python scripts/compare_designs.py --config configs/final_coin_game.yaml --report
```

## 10. Words we use

| Word | Meaning |
|---|---|
| Type θ | one hypothesis about the opponent: how it picks moves and updates its memory |
| Memory m | what the opponent keeps track of: its belief about us, counts, Q-values |
| Hazard h | chance per round that the opponent becomes a new type, drawn from the prior |
| Care | weight on the partner's payoff when the partner is a friend that cooperated |
| α | temperature of the soft policy, in payoff units |
| Executed move | the move actually played, after an action error |
| MAP-EM | EM for the prior with pseudo-counts, so unseen types keep a share |
| Shaping | choosing moves to change what a learning opponent learns |
