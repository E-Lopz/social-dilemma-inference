# Plan: an opponent that learns between games (option 3)

Extends the max-ent reputation agent (`docs/results_maxent_reputation.md`) with the
update node of the learning-game report (`report.pdf`, Sec. 4): the opponent changes its
policy between games, from the game it just played, and our agent keeps an exact belief
about how. Decided with VM, 2026-12-18.

## Model

- **Match.** K games of T rounds against one opponent; execution noise eps as before.
- **Learner (the update node, report F5).** The opponent plays the max-ent policy
  `pi_lam(b | h) = sigma(+-lam . dphi(h))` (`maxent_opponent`, `dphi = phi(h, C) - phi(h, D)`).
  After each game it takes one REINFORCE step on its own return, from the executed moves:

      lam <- clip(lam + eta * sum_t (1[x_t = C] - sigma(z_t)) dphi(h_t) G2_t, +-clip),
      G2_t = sum_{s >= t} r2(o_s, x_s)   (undiscounted return-to-go, no baseline).

  At eps = 0 its mean is `grad_lam V2` (policy-gradient theorem). Plain gradient, not the
  report's KL step: the Fisher matrix from one game is often singular (opening is seen
  once). `eta = 0` is the fixed type of the current agent.
- **Belief (exact).** Hypotheses `(lam_0, eta)` on grid x eta-grid. We see every executed
  move, so each hypothesis' current `lam_k` is known exactly (replay the update), and Bayes
  reweights by the game likelihood (`game_log_likelihoods`). Hypotheses whose weight falls
  below `exp(-prune)` of the best are dropped (the only approximation; `prune = inf` is exact).
- **Agent A (adaptive).** Before each game: `filter_tree` + `tree_backup` (kappa = 0) over the
  current hypotheses. Knows the opponent changes; does not try to change it.
- **Agent B (shaping; report Sec. 4.5, Eq. 11).** This game's tree policy maximises

      J(theta) = V_BA(theta) + beta * sum_m w_m V(theta; lam_m + eta_m E_theta[update_m]),

  `V_BA` = soft value against the Bayes-adaptive predictive (its maximiser is A's policy),
  the second term = next game's soft value against each of the top-M hypotheses after its
  expected update (enumerated exactly over the 4^T paths). Our next-game policy is held at
  theta (report A5); the mean update replaces the sampled one (report Prop. 3 / C6, O(eta^2)).
  Adam on the tree logits from A's policy, torch float64.
- **Baselines.** No memory (belief reset each game = current agent), fixed-type memory
  (eta-grid {0}), TFT, WSLS, AllD.

## Code

| file | content |
|---|---|
| `sdi/inference/learning_opponent.py` | `delta_features`, `learner_update`, `LearnerBelief` |
| `sdi/inference/shaping.py` | torch: `policy_value`, `type_coop`, `expected_update`, `optimize_policy` |
| `sdi/agents/learning_aware.py` | `MaxEntLearner` (opponent), `LearningAwareAgent` (A, B, baselines) |
| `sdi/evaluation/learning_match.py` | `play_match`, memory-1 opponent wrapper, experiment runner |
| `scripts/learning_match.py`, `configs/learning_match.yaml` | the experiment |

## Checks (exact before approximate)

1. `eta = 0` belief over games = static filter over the concatenated games.
2. The hypothesis equal to the true learner tracks its `lam` exactly.
3. `policy_value` of A's policy = `tree_backup`'s root value; against a fixed type =
   `tree_eval.soft_return`.
4. `expected_update` = brute-force enumeration with `learner_update`; at eps = 0 it equals
   `grad_lam V2` by finite differences.
5. `beta = 0`: the gradient of J at A's policy is ~0. Autograd gradient of J = finite
   differences.

## Experiment

Learners starting at three grid types (defector, cautious, reciprocator) x eta-grid,
plus TFT / WSLS / AllD; agents: no-memory, fixed-memory, A, B. K = 20 games, 3 match
seeds, eps = 0.05. Report: payoff per game over the match, the opponent's cooperation in
the last games, our last-round defection rate, and the posterior over eta.
