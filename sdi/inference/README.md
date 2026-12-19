# sdi/inference

Inference in the graphical model of a game (Levine 2018): forward filtering, soft Bellman
backup (backward messages), then variational methods.

- Exact methods are checked against brute force on small games before anything relies on them.
- Variational results are compared against exact wherever both run.
- Write the equation each function implements in its docstring, with the reference.

## Forward filtering

`forward_filter.py` is the forward pass. The state is observed, so the only hidden thing
is who the opponent is: one of a finite list of types (fixed policy tables). The filter
keeps a belief over the types and updates it by Bayes' rule after every round, with the
likelihood of the new state under each type read from the env's transition table:

    b_{t+1}(theta) ∝ b_t(theta) * sum_b pi_theta(b | o1(s_t)) P[s_t, a_t, b, s_{t+1}]

`type_likelihood` builds that table, `filter_step` is one update, and `forward_filter`
runs a whole game. The tests check it against brute force (the opponent's hidden moves
summed out by enumeration) and against the Bayesian ToM beliefs on fixed strategies.

The backward pass below plans against one known opponent. Together they give an agent
that does not need to be told its opponent: `sdi/agents/type_filter.py`.

Without a list: the opponent can be any memory-1 table, with each of its probabilities on
a grid. A round only says something about the row the opponent played from, so the
belief is one small belief per row instead of one over every table
(`row_likelihood`, `factored_filter_step`, `mean_table`). This is learning the table by
counting, with the noise allowed for. The tests check it against the filter above run on
every combination of rows. The agent is `sdi/agents/table_filter.py`.

### One list for fixed types and learners

`opponent_models.py` is the redesign of the two parts above, as one. An entry of the
list is anything that says how likely each executed move of the opponent is after each
thing it may have observed. A fixed table does (`executed_table`). So does a learner
that counts what the opponent did (`CountingLearner`), and its table changes as it
sees more. The filter treats both the same: multiply the entry's weight by what it
said about the move that came.

Two things to understand:

- **Only the opponent's executed move matters.** One round is our slip times the
  opponent's executed move. Our slip is the same under every entry, so it cancels.
  The belief no longer depends on what we intended, only on what both players saw.
- **A learner with fewer contexts learns faster.** There are three: `none` (the
  opponent does the same whatever happened), `reactive` (it answers our last move)
  and `one` (full memory-1). The first pools every round into one count, the last
  splits them over five. The belief over the list picks the one that fits. This is
  Context Tree Weighting (Veness et al. 2011) at depth one.

The tests check fixed tables against `type_likelihood` and `soft_backup`, and a
learner against the average over the opponents it stands for.
The agent is `sdi/agents/mixture_filter.py`.

Not done yet: types that model us back (the ToM reciprocator, or a planner like us),
opponents that change during the game, and the Coin Game.

### Types with a memory

`opponent_types.py` is for opponents that a table cannot describe. A type is three things:
what it remembers at the start (`start`), its next move given the last round and its
memory (`predict`), and how a round changes its memory (`update`).

- **The memory is not hidden from us.** It only depends on moves both players saw, so we
  compute it for each type. Who the opponent is stays the only thing to infer.
- **Our move changes the memory.** That is how a planner can see that a defection costs
  reputation, and not only the next round.

`TableType` has no memory, and then the filter is the type filter above (tested).
`GrimType` remembers one thing, whether we ever defected. `ReciprocatorType`, in
`sdi/agents/tom_type.py`, remembers what the ToM agent believes about us.

### Planning on the belief

`history_planner.py` joins the two passes, exactly. Forward, it follows every possible
history and keeps the belief and each type's memory. Backward, it runs the soft Bellman
backup over those histories. So the plan knows that a move changes what we will believe
and what the opponent will think of us. The number of histories grows as 4^t: short
games only.

- **The goal is one weight per type**, `care`: how much the partner's payoff counts if it
  is of that type. All 0 is selfish. 1 on the reciprocator is the ToM agent's own goal.
- **`depth` is how far it plans.** The ToM agent is this planner with the caring goal and
  depth 1 (tested after every history).

- **"Someone like me" is built in levels.** `PolicyType` turns a planner's policy into an
  opponent type, so the planner of level 2 can have the one of level 1 on its list. A copy
  of us is then recognised by its moves, and an unanswered gift says "not like me".

- **Long games: `Planner`.** It keeps the belief and the memories during play and grows a
  tree of `depth` rounds from where the game is. `PlannerAgent` (`sdi/agents/`) plays it.
- **Two guards against a wrong model.** `StrangerType` is for opponents like nothing on the
  list. `if_returned` counts the partner's payoff only when it cooperates, because a friend
  that does not trust us yet looks exactly like one that never will.
- **When moves are not seen, only evidence about them: `Planner.update_soft`.** In the Coin
  Game the planner's actions are behaviours, and a board move only says how likely each
  behaviour was. The filter becomes b'(k) ∝ b(k) Σ_x p_k(x) e(x); each type needs an
  `update_soft`. `CoinReciprocatorType` (`sdi/agents/tom_type.py`) is the Coin Game's ToM.

    uv run python scripts/compare_goals.py --config configs/compare_goals_ipd.yaml
    uv run python scripts/compare_goals.py --config configs/compare_priors_ipd.yaml
    uv run python scripts/compare_goals.py --config configs/compare_levels_ipd.yaml

Two more parts of the filter:

- **Type changes: `hazard`.** With hazard h the opponent may become a new type each round,
  drawn from the prior, so the filter is an HMM forward pass:
  b'(k) = (1 - h) Bayes(b)(k) + h prior(k). `Planner.predictive` gives the filter's
  next-move table, which `sdi/agents/filter_backup.py` hands to the plain soft backup.
- **Max-ent types and an EM prior: `maxent_types.py`** (VM's draft). Each type is a
  log-linear reaction rule over four features (nice, reciprocal, win-stay-lose-shift,
  reputation), one per point of a grid. `em_prior` learns the prior over the grid from
  recorded games, reusing the filter's likelihoods (`game_log_likelihoods`). The player kind
  is `maxent_planner`. Results: `docs/design_comparison.md`.
- **A learned prior: `learn_from` in `history_planner_player`.** The same `em_prior` learns
  the prior over the planner's own types from recorded games; `pseudo_count` makes it MAP-EM, so
  types the games never show keep a share. With `hazard_in_plan`, the tree's beliefs also allow
  type changes. Together they are the best design so far: `docs/final_report.md`.
- **Opponents that learn: `learner_types.py`.** A learner is a type whose memory is what it
  has learned (Q-values, a model of us, policy logits) and whose memory update is its
  learning rule. The filter infers how it learns; the tree sees how our moves change what it
  learns, so it plans to shape it. `learners` in `history_planner_player` adds them to the
  prior; player kind `learner` plays one as an opponent. Results: `docs/learning_opponents.md`.

## One model, two solvers

`shared_model.py` reads `configs/shared_model.yaml`: who the opponent may be, how likely, how
often it changes, and whose payoff we count. Both agents are built from it, in every game.

- **`SharedModel.agent(env)` is the exact agent**, the `Planner` above.
- **`SharedModel.world(env)` is the practice games of the learned agent**, sampled from that
  same `Planner`: `type_world.py` for matrix games, `behaviour_world.py` for the Coin Game.

Why one file: exact inference can only check a network that was asked the same question. With
two descriptions, a difference in score could be bad learning or just another goal.
`board_world.py` draws partners from a separate list instead, so it has no exact agent.

    uv run python scripts/compare_solvers.py --config configs/learned_shared.yaml \
        --game prisoners_dilemma --noise 0.025 --player exact --seed 0 --against 0

## The one model: no list of opponents

The newest design, for all three games (`docs/one_model_report.md`, `configs/one_model.yaml`).
Every opponent is a small machine that remembers what we did to it (`machines.py`). The
machines are draws from one reaction rule with unknown numbers, so no strategy is named.

- `round_game.py`: what both solvers know of a game. Kind and unkind are read from payoffs.
- `machine_planner.py`: the exact solver, a belief over the machines and a planning tree. Checked
  against brute force.
- `machine_worlds.py`: the same model as a simulator, from which the network learns.

Why machines: a finite memory lets one filter and one planner serve every opponent, from
Always Defect to a learner, and lets the plan see what a defection does to trust.

## Soft Bellman backup

`soft_bellman.py` computes, for a fixed opponent, our policy by a backward pass over the
rounds (Levine 2018, Sec. 2.3 and 3): `soft_backup` returns the policy, Q and V,
`state_distribution` the states the policy visits, and `soft_return` its soft return.
Exact and variational share the same recursion and differ in one line: exact takes the
log-sum-exp over the opponent's moves and the noise (so it is optimistic about them),
variational takes their plain expectation.

    uv run python scripts/soft_bellman_ipd.py --config configs/soft_bellman_ipd.yaml
