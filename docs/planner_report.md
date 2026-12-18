# Two designs for playing social dilemmas by inference: report

FEL, 2026-12-17. One seed (0), a prototype study. Numbers are payoffs per round (IPD) or
per step (Coin Game) for the row player, averaged over the opponents listed.

## The short answer

- **Design A, "who is the opponent?"** (the history planner) now plays the Coin Game. With
  the ToM agent's model of the field it plays like ToM, move for move. It is as good as ToM
  there, no better, because the two share the same model.
- **The IPD fixes from round one do not all carry over.** In the Coin Game a wary partner
  looks the same as Always Defect, so adding a wary ToM guess hurts. The stranger type
  helps a lot against a player we added that defects only now and then.
- **Design B, "how does the opponent answer?"** (the reactive agent) is told nothing about
  the field. It learns how the opponent reacts to the last round, and it notices when the
  opponent changes. With a prior that says most partners reciprocate, it matches ToM and
  Design A in the IPD and beats them in the Coin Game.
- **Its main weakness is the prior.** With a flat prior it opens by defecting and never
  recovers against partners that punish. That is not a bug: under a flat prior, defecting
  first is the only way to tell a reciprocator from a pushover. The fix is a prior that
  matches the population, which can be learned across matches (empirical Bayes). That last
  step is not built yet.

| Payoff against the field (no error / 0.025 / 0.1) | IPD, 49 rounds | Coin Game, 50 steps |
|---|---|---|
| ToM (Kleiman-Weiner et al., our version) | 1.40 / 1.17 / 1.06 | 0.213 / 0.201 / 0.172 |
| Design A, Caring (ToM's model, plans 4 ahead) | 1.37 / 1.23 / 1.11 | 0.210 / 0.200 / 0.171 |
| Design A, Robust (round-one fixes) | 1.42 / 1.30 / **1.27** | 0.233 / 0.226 / **0.195** |
| Design A, Robust-coin (round two: no wary guess) | — | 0.239 / 0.226 / 0.175 |
| Design B, flat prior | 1.06 / 1.07 / 1.07 | 0.212 / 0.207 / 0.189 |
| Design B, informed prior | **1.42** / 1.22 / 1.10 | **0.248** / **0.235** / 0.194 |
| Grim (hand-coded, for scale) | 1.40 / 1.08 / 0.99 | 0.246 / 0.233 / 0.197 |

The field is the non-learning players. In the IPD that is 11: AllC, AllD, GTFT, WSLS, TFT,
Forgiver, Extort2, Grim, Random, ToM, WaryToM. In the Coin Game it is 9: Always Cooperate,
Always Defect, Random, TFT, GTFT, Opportunist, Grim, ToM, WaryToM. In the IPD, ToM and
Design A are told the list of the first seven. Design B is told nothing in either game.

## 1. The two designs

Both follow Levine (2018): **filter forward** to get a belief about the opponent, then
**plan backward** with the soft Bellman backup, π ∝ exp(Q/α). They differ in what the
hidden variable is.

### Design A: who is the opponent?

![Design A](figures/design_a_who.svg)

- θ is the opponent's type, fixed for the game: ToM (a reciprocator with a belief about us),
  Always C, Always D, a "stranger" (a biased coin, for anything off the list), ...
- m_t is the opponent's memory (for ToM, its belief about us). We can compute it, because
  it uses only moves both players saw. That is what lets the planner see that a defection
  now costs trust later.
- The filter is Bayes' rule over θ. The plan is a tree over the next 4 rounds (4^4
  histories), with the reward "own payoff + partner's payoff if the partner is a friend that
  cooperated".
- What it is good at: few types, exact inference, and planning that sees the effect of our
  move on the opponent's belief.
- What it needs: a list of types. Off the list it can be badly wrong (round one fixed some of
  this with the stranger type).

### Design B: how does the opponent answer?

![Design B](figures/design_b_how.svg)

- φ_s = P(opponent cooperates | context s), where s is the last round (CC, CD, DC, DD) or the
  start. This covers every memory-1 player (AllC, AllD, TFT, GTFT, WSLS, Grim's table,
  extortioners, Random) with five numbers.
- Prior: a mixture of archetypes k (reciprocal, nice, nasty, unknown), each a Beta per
  context, on a 21-point grid. A mixture of conjugate priors is still easy to update exactly.
- r_t is the run length, the number of rounds since the opponent last changed. With
  probability h (the hazard) it drops to 0 and a new (k, φ) is drawn. The filter over r_t is
  the online changepoint detector of Adams & MacKay (2007). It is an HMM forward pass, the
  α-recursion from the course (lecture 15). It is exact and costs one Beta grid per possible
  run length.
- The plan is the soft Bellman backup on a 5-state MDP, against the posterior mean table
  (certainty equivalence). That is cheap: about 5 × 2 × remaining rounds operations per move.
- What it is good at: no list of types, any memory-1 player, and a "start over" signal when
  the opponent changes.
- What it gives up: it does not see that our move changes the opponent's *belief* (ToM's
  memory is longer than one round), and it plans as if its guess were the truth.

### How each is put on the Coin Game

The Coin Game has 13,122 states, so neither design plans on the board. Both reuse the trick
of our Coin Game ToM agent: each step a player chooses between two walks, **Always Cooperate**
(go for your own coin, keep away from the other's) and **Always Defect** (go for any coin).
Those two walks form a Prisoner's Dilemma per step (`behaviour_payoffs`): about
R = 0.35, S = -0.27, T = 0.64, P = 0 at no error. A board move tells us about the walk only
when the coin is the partner's, so it is *soft evidence*: e(b) = P(move | walk b). The filter
becomes b'(k) ∝ b(k) Σ_x p_k(x) e(x) (`Planner.update_soft`), and Design B's grid likelihood
becomes φ e(C) + (1 - φ) e(D).

One lesson: **α is in payoff units.** A Coin Game step pays about a tenth of an IPD round, so
α = 0.1 (fine in the IPD) makes the agent close to random in the Coin Game. α = 0.02 works.

## 2. Tests (what is checked, and against what)

| Claim | Test |
|---|---|
| Coin Game ToM type keeps the same belief as the ToM agent | `test_coin_planner.py`: exact match against random moves, error 0.1 |
| A move says nothing when the coin is the mover's own | `test_coin_planner.py` |
| The soft filter is Bayes' rule | `test_coin_planner.py`, against a direct computation |
| The stranger counts only clear evidence | `test_coin_planner.py` |
| The Coin Game planner learns Always Defect and cooperates with ToM, both seats | `test_coin_planner.py` |
| New opponents are made of the two walks; Grim never forgives | `test_coin_baselines.py` |
| Changepoint filter is exact | `test_reactive_agent.py`, against listing every way to cut the moves into segments (hazard 0 and 0.2) |
| The batched backup is the soft Bellman backup | `test_reactive_agent.py`, against `soft_backup` |
| It defects against AllD and AllC, cooperates with TFT; a hazard sees a switch sooner | `test_reactive_agent.py` |
| With a flat prior it opens by defecting; with the informed prior it cooperates | `test_reactive_agent.py` |
| The Coin Game version learns Always Defect, both seats | `test_reactive_agent.py` |

All of these pass, as does the full suite (`uv run pytest`: 968 passed, 5 skipped).

## 3. Results

### IPD: does Design B, told nothing, keep up with agents told the field?

`configs/tournament_ipd_reactive.yaml`, 400 games per sampled match. Payoff of the row
player against selected opponents:

| no error | AllC | AllD | WSLS | TFT | Extort2 | Grim | Random | ToM | WaryToM | self |
|---|---|---|---|---|---|---|---|---|---|---|
| ToM | 2.00 | -0.02 | 2.00 | 2.00 | 0.05 | 2.00 | 1.38 | 2.00 | -0.02 | 2.00 |
| Robust (A) | 2.12 | -0.02 | 1.98 | 2.00 | 0.31 | 1.76 | 1.29 | 1.99 | 0.19 | 1.98 |
| Reactive-flat (B) | 3.00 | -0.05 | 1.55 | 1.87 | 0.26 | -0.01 | 1.46 | -0.01 | 0.02 | 0.09 |
| Reactive (B) | 2.02 | -0.02 | 2.02 | 2.02 | 0.19 | 2.02 | 1.38 | 2.02 | -0.02 | 1.96 |

| error 0.1 | AllC | TFT | Grim | Random | ToM | WaryToM | self |
|---|---|---|---|---|---|---|---|
| ToM | 1.89 | 0.78 | 0.39 | 1.23 | 1.77 | 0.17 | 1.77 |
| Robust (A) | 2.27 | 1.52 | 0.23 | 1.15 | 1.63 | 1.46 | 1.72 |
| Reactive (B) | 2.35 | 1.55 | 0.38 | 1.24 | 0.94 | 0.18 | 0.67 |

What this says:

- **The flat prior fails in an instructive way.** Against AllC it gets the most (3.00), but it
  defects first against everyone, so Grim, ToM and itself never cooperate with it again.
- **With the informed prior, Design B matches the agents told the field** (1.42 vs 1.40 for
  ToM and 1.42 for Robust at no error), with no list of types.
- **Under errors Design B falls behind Robust** (1.10 vs 1.27 at 0.1). The losses are against
  ToM (0.94) and itself (0.67). Those partners keep a belief about us that is longer than one
  round. Design B models them with a memory of one round, so after an error it misreads
  their slow recovery. Design A models ToM exactly, so it does not.
- Robust (A) is the most robust agent in the IPD. It wins most against WaryToM (1.46), where
  its wary ToM guess pays off, as designed in round one.

### Coin Game: Design A extended, Design B, and new opponents

`configs/tournament_coin_game_planner.yaml`, 500 games per sampled match. Mutual
cooperation pays 0.35 per step:

| no error | Always C | Always D | Random | TFT | Opportunist | Grim | ToM | WaryToM | Robust-coin | Reactive |
|---|---|---|---|---|---|---|---|---|---|---|
| ToM | 0.35 | -0.00 | 0.16 | 0.35 | 0.02 | 0.35 | 0.35 | -0.01 | 0.35 | 0.34 |
| Caring (A) | 0.35 | -0.01 | 0.18 | 0.35 | -0.01 | 0.34 | 0.35 | -0.00 | 0.35 | 0.33 |
| Robust (A) | 0.49 | -0.00 | 0.45 | 0.22 | 0.21 | 0.08 | 0.29 | -0.00 | 0.15 | 0.17 |
| Robust-coin (A) | 0.35 | -0.01 | 0.25 | 0.35 | 0.17 | 0.34 | 0.35 | -0.01 | 0.35 | 0.34 |
| Reactive-flat (B) | 0.64 | -0.02 | 0.53 | 0.20 | 0.27 | -0.01 | -0.02 | -0.02 | -0.02 | -0.01 |
| Reactive (B) | 0.35 | -0.01 | 0.30 | 0.35 | 0.20 | 0.35 | 0.35 | -0.01 | 0.35 | 0.34 |
| Grim (hand-coded) | 0.35 | -0.01 | 0.25 | 0.35 | 0.24 | 0.35 | 0.35 | -0.01 | 0.35 | 0.34 |

| error 0.1 | Always C | Random | TFT | Opportunist | Grim | ToM | Robust-coin | Reactive |
|---|---|---|---|---|---|---|---|---|
| ToM | 0.30 | 0.15 | 0.28 | 0.02 | 0.23 | 0.29 | 0.26 | 0.13 |
| Robust (A) | 0.44 | 0.34 | 0.23 | 0.12 | 0.04 | 0.29 | 0.20 | 0.09 |
| Robust-coin (A) | 0.32 | 0.21 | 0.27 | 0.06 | 0.16 | 0.30 | 0.27 | 0.14 |
| Reactive (B) | 0.44 | 0.31 | 0.26 | 0.16 | 0.10 | 0.20 | 0.18 | 0.09 |

What this says:

- **Design A on the Coin Game is ToM.** Caring and ToM agree within 0.03 on every cell, as the
  exact test predicts. That is the expected result: the two share the same model.
- **The Opportunist exposes Design A's list.** It cooperates except when one step takes our
  coin. ToM and Caring read its thefts as a friend's errors and keep cooperating, so they
  get 0.02 and -0.01. In 3 games out of 4 Caring ends the game believing it faces ToM. The
  stranger type (Robust-coin) catches it (0.17), and Design B learns it (0.20).
- **Round one's Robust does not carry over.** Its wary ToM guess cannot be told from Always
  Defect in the Coin Game, so it treats cooperators as defectors it can rob. That gains
  against Always C (0.49) but loses against Grim (0.08) and itself (0.04). Without that
  guess (Robust-coin) it is the best Design A agent at no error.
- **Design B with the informed prior is the best agent at no error** (0.248) and ties
  Robust at 0.1 (0.194 vs 0.195). It cooperates with every reciprocator, gets the most from
  Random among the cooperative agents, and keeps most of its coins from the Opportunist.
- **But simple Grim is as good as any of them** (0.246, 0.233, 0.197). In this field, most
  partners reciprocate and errors are rare. A rule that cooperates and punishes forever
  loses little. What inference buys is robustness: in the IPD at error 0.025, Grim falls to
  1.08 while Robust keeps 1.30.

### Against learners: AdAlign and a naive learner

`configs/tournament_coin_game_learners.yaml`. Both learners are GRU policies from our own
self-play runs (seed 0, 2000 iterations, the team's configs). Neither reached cooperation:
in self-play both get about 0.01 per step, and against Always Cooperate both take 0.63, the
same as Always Defect (0.64). So **our AdAlign run is not the cooperative agent of the
paper.** It is our run with the team's settings, not a failed reproduction claim. Longer
training, more seeds, or the 10-critic-update config (stopped here for time) may differ.

| no error | vs AdAlign | vs Naive | AdAlign gets from it |
|---|---|---|---|
| ToM | 0.00 | 0.00 | 0.01 |
| Caring (A) | 0.01 | 0.00 | 0.01 |
| Robust-coin (A) | 0.01 | 0.00 | 0.01 |
| Reactive (B) | 0.00 | -0.01 | 0.02 |
| Always Cooperate | -0.26 | -0.26 | 0.63 |

All our agents spot the defector within a few steps and give away almost nothing. That is
all this table can show. Whether our agents can lead a learner to cooperate (what AdAlign is
for) needs a learner that is still learning while it plays, which a tournament of frozen
policies does not test.

## 4. Weaknesses and fixes, round two

| # | Weakness (seen where) | Fix | Status |
|---|---|---|---|
| 1 | The wary ToM guess is Always Defect in the Coin Game (Robust: self 0.04, Grim 0.08) | Leave `partner_priors` out in the Coin Game (Robust-coin) | Done: field 0.239, self 0.35 |
| 2 | A rare exploiter looks like a friend's errors (Opportunist: ToM 0.02, Caring -0.01) | Keep the stranger type, which counts only clear evidence | Done: 0.17 against it |
| 3 | α is in payoff units (Caring-a0.1: field 0.196 vs 0.210) | α = 0.02 in the Coin Game, written next to the player | Done (convention, documented) |
| 4 | Design B's flat prior defects first and is punished (IPD self 0.09; Coin Game self 0.02) | Informed prior: reciprocal weight 0.7, archetypes sure of their tables (`strength: 20`) | Done by hand; learning it across matches (EM on w) not built |
| 5 | Design B misreads partners with longer memories under errors (IPD at 0.1: ToM 0.94, self 0.67) | Not fixed. Candidates: a context "after an error" (two rounds of memory, 17 states); or Thompson sampling instead of the mean table | Open |
| 6 | Design A cannot use moves that say nothing: half the Coin Game steps reveal nothing, but the tree counts each step as a round | Not fixed. It would need a tree over "revealing" steps only | Open; small effect so far (Design A matches ToM) |

What we did not do, to avoid overengineering: no deeper trees, no learned opponent models,
no extra types per opponent we met. Every fix above is a setting or one small option.

## 5. Where the designs come from

- **Control as inference** (Levine 2018, arXiv 1805.00909): the soft Bellman backup and π ∝
  exp(Q/α), in both designs.
- **Bayesian theory of mind** (Kleiman-Weiner et al. 2025): Design A's ToM type and goal.
- **Type-based reasoning** (Albrecht, Crandall & Ramamoorthy 2016, arXiv 1507.07688): Design A
  is a type-based agent; that line of work also shows how a wrong list of types hurts.
- **Bayesian policy reuse** (BPR+, Hernandez-Leal et al. 2016; Bayes-Pepper, arXiv
  1809.04240): detect that an opponent switched and re-learn; Design B's hazard does this
  inside the model instead of with a separate test.
- **Online changepoint detection** (Adams & MacKay 2007, arXiv 0710.3742): Design B's filter.
- **"Grain of truth"** (Kalai & Lehrer 1993): Bayesian learners reach equilibrium play only if
  the prior puts weight on the truth. Our flat-prior failure is a small instance: the prior
  put too little weight on reciprocators.
- **Posterior sampling** (PSRL, Osband et al. 2013, arXiv 1306.0940): the natural next step
  for Design B instead of certainty equivalence (not built).
- **From the course (IFT6269):** conjugate Beta priors and mixtures of them; exchangeability
  and hierarchical models (why the archetype weights can be learned across matches); HMM
  forward filtering and EM / Baum-Welch (lecture 15: the run-length filter is an HMM
  α-recursion, and learning w would be EM); sum-product on a factor graph (lecture 16: the
  filter over (r, φ) sums out the grid per run).

Literature details beyond the ones we use in code (for example exact results in BPR+ or
Bayes-Pepper) were collected by a search assistant and not checked line by line.

## 6. Caveats

- One seed. The tournament prints standard errors (at most about 0.01 per cell); differences
  smaller than about 0.02 should not be read as real.
- The informed prior (reciprocal 0.7, strength 20) was chosen by looking at a few matches
  against this field. It is a hand-set prior, not learned. Learning it across matches is the
  honest version.
- Both Coin Game agents work through two walks. Neither can do anything the two walks cannot.
  For example, they cannot block a partner or wait near a coin.
- AdAlign and the naive learner are our own training runs (seed 0, 2000 iterations), not the
  papers' checkpoints, and both ended up defecting. They are frozen when they play us.
