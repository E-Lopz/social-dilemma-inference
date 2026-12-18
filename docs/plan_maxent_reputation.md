# Implementation plan: the max-ent reputation agent

Branch `feat/maxent-reputation`. Design: `docs/idea_maxent_reputation.md` (this plan overrides
it where they differ; the differences are listed in §0). Repo rules: `CLAUDE.md`. Deadline: poster
Mon 2026-12-21, report Wed 2026-12-23. Version 2: revised after an independent review (all its
blockers and should-fixes are in).

## 0. Decisions fixed here (differences from the idea doc)

1. **Five features, not four.** With weights in [-3, 3], `nice` and `reciprocal` can't represent
   tit-for-tat: its first move (C) and its answer to our D (D) pull `nice` in opposite
   directions. So `nice` is split: `opening` (cooperates in round 0) and `nice` (cooperates
   later). With it, ALLC, ALLD, TFT, WSLS, GRIM, Forgiver and Random are corners of the grid (§2.3).
2. **No discount.** Finite horizon, undiscounted, as in `sdi/inference/soft_bellman.py`.
3. **Trust knob κ:** Q = (α/κ) log E[exp(κ X / α)]; κ = 0 is the expectation (clamped, honest),
   κ = 1 is Levine's exact inference. Its effect grows as κ/α, so sweeps use log-spaced κ.
4. **Short games.** Exact planning needs them; the tournament config's IPD has 49 rounds. Every
   experiment here uses a 6-round donation game (R, S, T, P = 2, -1, 3, 0), with new configs for
   the baselines that must enter (tabular AdAlign and naive learners trained on the same game).
5. **Exact evaluation** uses the new `tree_eval` (with noise), not `sdi/training/exact.py`
   (no noise, sampled policies).
6. **EM data** are games of the memory-1 field only (not ToM or AdAlign games), drawn exactly
   from the match distribution (§5 `sample_histories`).
7. **Defaults (config values, change freely):** α = 0.1; ρ = 1 (no forgetting); aspiration 0;
   grid `opening` {-3, 0, 3}, `nice` {-3, ..., 3}, `reciprocal`, `wsls`, `reputation` {0, 1, 2, 3}
   (3·7·4·4·4 = 1,344 types); EM pseudocount 1/J; T = 6.

## 1. Conventions every module follows

- **Moves:** C = 0, D = 1 (`sdi.envs.COOPERATE`, `DEFECT`). "Own" and "ours" are the modelling
  agent; "other" is its opponent.
- **Histories:** `sdi/inference/history_tree.py` (written, tested, read it first). A history at
  level t is indexed by its joint codes j_k = 2·own_k + other_k read as a base-4 number (first
  round most significant); child = 4i + j; `swap(t)` maps a history to the other player's view of
  it; `swap_joint` swaps one joint code. **Quantities on the tree are lists indexed by level:
  `x[t]` has leading axis 4^t.** Per-round quantities (features, coop, policy, q) have T entries
  (levels 0..T-1); per-history quantities that also live at the end (log_post, v, reach) have
  T + 1 entries (levels 0..T). An agent gets j from its observation as `obs - 1` (`obs` is
  0 = START before round 0), in either seat.
- **A tree policy** is `policy[t]` of shape (4^t, 2), t = 0..T-1, indexed by histories in **its
  owner's own view**. `TreeBackup.policy` is one (the planner's view).
- **Executed moves, not intended ones,** make the history: both players see and are paid for
  executed moves (`sdi/envs/iterated.py`). Noise ε flips each executed move independently:
  K(e | a) = 1 - ε if e = a, else ε. **Never build histories from `Rollout.obs`/`actions`:**
  `obs` misses the last round and `actions` are intended moves.
- **Payoffs from our view:** two-action symmetric games only. Own payoff of joint (own, other) is
  `payoffs[0, own, other]`, the other's is `payoffs[1, own, other]`. Check
  `np.array_equal(payoffs[1], payoffs[0].T)` and raise `ValueError` otherwise.
- **Docstrings carry the equations** they implement, with the reference (CLAUDE.md). Levine 2018
  = arXiv:1805.00909 (exact inference Secs. 2.3-2.4, variational Sec. 3). Jaynes 1957 for
  max-ent. Dempster, Laird & Rubin 1977 for EM. Cite only these and the repo's existing
  references; invent no reference.
- **Seeds:** every random function takes a `numpy.random.Generator`; no global randomness.
- **Tooling:** run everything through uv: in Bash, `export PATH="/c/Users/ritch/.local/bin:$PATH"`
  first, then `uv run pytest <your tests>`, `uv run ruff format <your files>`, `uv run ruff check
  <your files>`. **Only format and lint your own files.** Never `pip install`, never `uv add`,
  never commit, never edit files you don't own (§9).
- **Style:** match the existing modules (read `soft_bellman.py` and its tests): frozen dataclasses
  for results, `ValueError` with a clear message on bad input, short plain-English docstrings,
  numpy for exact code, tests whose ground truth is computed independently of the code under test.
- **Wave-1 code and tests import only existing modules and `history_tree.py`,** never each other.
  Where a wave-1 test needs (1 - ε)p + ε(1 - p), compute it inline.

## 2. Module A: `sdi/inference/maxent_opponent.py` (opponent model and filtering)

### 2.1 Features

`FEATURES = ("opening", "nice", "reciprocal", "wsls", "reputation")`, F = 5, in this order.

```python
@dataclass(frozen=True)
class FeatureConfig:
    rho: float = 1.0         # reputation forgetting, in (0, 1]
    aspiration: float = 0.0  # WSLS "win" iff the other's last payoff > aspiration

def feature_table(tree: HistoryTree, payoffs: np.ndarray, config: FeatureConfig
                  ) -> list[np.ndarray]:
    """phi[t][i, b, f], shape (4^t, 2, F), for t = 0 .. tree.n_rounds - 1 (T entries)."""
```

For history i of level t (own moves o_k, other's moves x_k, k < t) and the other's next move b:

| f | φ_f(h, b) |
|---|---|
| opening | 1[b = C] · 1[t = 0] |
| nice | 1[b = C] · 1[t > 0] |
| reciprocal | t > 0: 1[b = o_{t-1}]; t = 0: 0 |
| wsls | t > 0: if `payoffs[1, o_{t-1}, x_{t-1}] > aspiration` then 1[b = x_{t-1}] else 1[b ≠ x_{t-1}]; t = 0: 0 |
| reputation | 1[b = C] · (2μ_h - 1), μ_h = (1 + Σ_{k<t} ρ^{t-1-k} 1[o_k = C]) / (2 + Σ_{k<t} ρ^{t-1-k}); μ = 1/2 at t = 0 |

`payoffs` is the stage game's `(2, 2, 2)` array, checked symmetric.
The aspiration must satisfy P ≤ aspiration < R for the `wsls` feature to be WSLS (0 works for
the donation game, not for a PD with negative payoffs or a stag hunt); set it per game.

### 2.2 Grid and model

```python
def make_grid(values: Mapping[str, Sequence[float]]) -> np.ndarray:
    """lambdas, shape (J, F): itertools.product over FEATURES in order (last fastest)."""
```
Every feature must be present; extra keys, empty lists or non-finite values raise.

The opponent model is Jaynes' max-ent distribution with these features, a log-linear model:

  π_λ(b | h) = exp(λ·φ(h, b)) / Σ_{b'} exp(λ·φ(h, b')),  so  P(b = C) = σ(z), z = λ·(φ(h, C) - φ(h, D)).

```python
def coop_probability(phi_t: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """P(intended b = C | h; λ) = σ(z), shape (N, J), for phi_t of shape (N, 2, F)."""

def log_observed_probs(phi_t: np.ndarray, lambdas: np.ndarray, noise: float) -> np.ndarray:
    """(N, 2, J): log ℓ_λ(b̃ | h), the log probability that the EXECUTED move is b̃, in log space:
    log ℓ(C) = logaddexp(log(1-ε) + log σ(z), log ε + log σ(-z)), log ℓ(D) the same with -z,
    log σ(z) = -logaddexp(0, -z); log(0) terms (ε = 0 or 1) handled as -inf without warnings.
    Every entry is finite for finite λ and ε in [0, 1)."""

def observed_coop(p: np.ndarray, noise: float) -> np.ndarray:
    """(1 - ε) p + ε (1 - p): probability that the executed move is C."""

def memory_one_tables(lambdas: np.ndarray, payoffs: np.ndarray, config: FeatureConfig
                      ) -> np.ndarray:
    """(J, 5, 2): each type as a memory-1 table pi[obs, a] in the OTHER player's own view (the
    convention of sdi/agents/fixed.py: obs 0 START, 1 + 2*own + other), with the reputation
    feature set to 0 (mu = 1/2). For comparing types with fixed strategies."""

def type_tree_policy(tree: HistoryTree, phi: list[np.ndarray], lam: np.ndarray
                     ) -> list[np.ndarray]:
    """The opponent of type lam (shape (F,)) as a tree policy in ITS OWN view: entry k of level
    t is its intended (P(C), P(D)) at our-view history swap(t)[k]. Full features, reputation
    included."""
```
For `memory_one_tables`: the other's own-view state s' = 1 + 2·x + o is our joint j = 2o + x
swapped (`HistoryTree.swap_joint`). START uses the t = 0 features; the four states use t > 0
features with last joint (o, x) and reputation 0.

### 2.3 Corners (tests check these with the default grid, ε = 0)

With `memory_one_tables`, each grid point is within 0.05 of the fixed strategy on every state.
The logit of C in the other's own-view states is: START `opening`; CC n + r + w; CD n - r - w;
DC n + r - w; DD n - r + w (n, r, w = nice, reciprocal, wsls weights), and σ(3) ≈ 0.953.

| strategy | opening | nice | reciprocal | wsls | reputation | logits CC, CD, DC, DD |
|---|---|---|---|---|---|---|
| ALLC | 3 | 3 | 0 | 0 | 0 | 3, 3, 3, 3 |
| ALLD | -3 | -3 | 0 | 0 | 0 | -3, -3, -3, -3 |
| TFT | 3 | 0 | 3 | 0 | 0 | 3, -3, 3, -3 |
| WSLS | 3 | 0 | 0 | 3 | 0 | 3, -3, -3, 3 |
| GRIM | 3 | -3 | 3 | 3 | 0 | 3, -9, -3, -3 |
| Forgiver | 3 | 3 | 3 | 3 | 0 | 9, -3, 3, 3 |
| RANDOM | 0 | 0 | 0 | 0 | 0 | 0, 0, 0, 0 |

### 2.4 Forward filtering over the tree

```python
@dataclass(frozen=True)
class Belief:
    log_post: list[np.ndarray]  # T + 1 entries; log_post[t]: (4^t, J), logsumexp over J is 0
    coop: list[np.ndarray]      # T entries; coop[t]: (4^t,), P(other's executed move = C | h)

def filter_tree(tree, phi, lambdas, log_prior, noise) -> Belief:
```
- log_post[0] = log_prior - logsumexp(log_prior). `log_prior` shape (J,), may contain -inf but
  not all -inf, no NaN or +inf.
- log ℓ from `log_observed_probs`. Child 4i + j, with the other's executed move x = j & 1:
  log_post[t+1][4i + j] = normalize(log_post[t][i] + log ℓ_λ(x | h_i)) for all four j.
  Our own move carries no information about λ: given h our intended move depends only on h, our
  noise is independent of λ, and moves are simultaneous, so
  p(child | h, λ) = p(own executed move | h) · ℓ_λ(x | h).
- coop[t][i] = Σ_λ exp(log_post[t][i, λ]) ℓ_λ(C | h_i).
- -inf entries of the prior stay -inf; no NaN may appear (test it).

```python
def game_log_likelihoods(tree, phi, lambdas, joints, noise) -> np.ndarray:
    """(G, J): L_gλ = Σ_t log ℓ_λ(x_t | h_t) for recorded games, joints shape (G, T') in the
    observer's ("our") view, 1 <= T' <= tree.n_rounds."""
```

### 2.5 Tests (`tests/inference/test_maxent_opponent.py`)

Ground truth never calls the module under test except the function being checked.
- Features: a direct per-history implementation in the test (plain loops) equals
  `feature_table` for every history of T = 4, with ρ ∈ {1, 0.6} and aspiration ∈ {0, 1.5}, for the
  donation game, the PD of `test_soft_bellman.py` and a stag hunt (symmetric). Include an explicit
  case where reputation ≠ 0 at t = 1 (±1/3 at ρ = 1).
- `make_grid`: order, shape, errors.
- `coop_probability` matches a direct softmax; `log_observed_probs` matches log of the direct
  formula where that is finite, stays finite for λ up to ±50 at ε = 0, and exp of its two rows
  sums to 1.
- The corners table of §2.3, every row, and the logits column.
- Filtering: for random small grids (seeded) and random log-priors (including some -inf entries),
  `log_post` at every history of T = 4 equals the posterior computed directly (prior × product of
  likelihoods over the whole history, normalized), and `coop` equals the direct predictive.
  ε ∈ {0, 0.1}. No NaN anywhere.
- Evidence: logsumexp_j(log_prior + L_g) equals Σ_t log P(x_t | h_t) computed from `Belief.coop`,
  and (log_prior + L_g) normalized equals `log_post[T'][tree.index_of(joints)]`.
- `type_tree_policy` equals a direct implementation (features computed in the other's view).
- Errors: asymmetric payoffs, bad ρ, bad shapes, all -inf prior, NaN prior.

## 3. Module B: `sdi/inference/bayes_adaptive.py` (planning with trust κ)

```python
@dataclass(frozen=True)
class TreeBackup:
    policy: list[np.ndarray]  # T entries; policy[t]: (4^t, 2), π_t(a | h): a tree policy, own view
    q: list[np.ndarray]       # T entries; q[t]: (4^t, 2)
    v: list[np.ndarray]       # T + 1 entries; v[t]: (4^t,); v[T] = 0

def tree_backup(tree, own_payoffs, coop, noise, alpha, kappa) -> TreeBackup:
```
- `own_payoffs`: (2, 2), `own_payoffs[own, other]`. `coop[t]`: (4^t,), P(other's executed move =
  C | h), T entries.
- With V_T = 0, for t = T-1 .. 0 and every history h at level t:

  X(ã, b̃) = r(ã, b̃) + V_{t+1}(4h + 2ã + b̃),  w(ã, b̃ | a) = K(ã | a) P(b̃ | h),

  Q_t(h, a) = Σ w X                              if κ = 0 (clamped: Levine Sec. 3),
  Q_t(h, a) = (α/κ) log Σ w exp(κ X / α)         if κ > 0 (κ = 1: exact, Levine Secs. 2.3-2.4),

  computed stably: normalize w per row; with m the max of X over the support (w > 0),
  Q = m + (α/κ) · log1p(Σ w · expm1(κ (X - m) / α)); outcomes with w = 0 are masked.
  Where the log1p argument is ≤ -½ (a tiny-weight best outcome, all else underflowing), use
  log Σ w exp(κ (X - m) / α) instead (found by the validator: the log1p form gave -inf there).

  V_t(h) = α log ½ Σ_a exp(Q_t(h, a) / α),  π_t(a | h) = ½ exp((Q_t(h, a) - V_t(h)) / α),
  renormalized to remove round-off.
- κ = 1: V_0(root) = α log Σ_τ p(τ) exp(R(τ)/α), our moves from the uniform prior (Levine's exact
  evidence; the world's dynamics include the opponent model). κ = 0: V_0(root) = J(π), the soft
  return of π (§5) in the world given by `coop`.
- Validation: α > 0 finite, κ ≥ 0 finite, ε ∈ [0, 1], `coop` values in [0, 1], shapes, own_payoffs
  finite (2, 2).

### 3.1 Tests (`tests/inference/test_bayes_adaptive.py`)

- **Cross-check with the tested `soft_backup`** (`sdi/inference/soft_bellman.py`): for every
  opponent of `tests/inference/test_soft_bellman.py` (ALLC, ALLD, TFT, GRIM, WSLS, RANDOM,
  FORGIVER, GTFT 0.3), ε ∈ {0, 0.1}, α ∈ {0.1, 1}, T ∈ {1, 3, 4}, for the PD of that test file
  (R, S, T, P = -1, -3, 0, -2) and the donation game (2, -1, 3, 0): build `coop[t][i] =
  (1-ε)p + ε(1-p)` with p = table[s', 0], s' = 0 at the root else 1 + swap_joint(last joint)
  (the OTHER's own view). Then κ = 0 must match `method="variational"` and κ = 1
  `method="exact"`: for history i at level t, with s = 0 if t = 0 else 1 + last_joint(t)[i]
  (OUR view, no swap), `policy[t][i] == sb.policy[t, s]` and `v[t][i] == sb.v[t, s]` (t ≤ T),
  to 1e-10.
- **Brute force, history-dependent world:** random `coop` arrays (seeded), T ∈ {1, 2, 3},
  ε ∈ {0, 0.2}, α ∈ {0.3, 1}: κ = 1 V_0 equals α log Σ_τ p(τ) e^{R/α}, enumerating every intended
  and executed move; κ = 0 V_0 equals J(π) by enumeration; κ = 2 equals a slow recursive
  reference written in the test.
- **Optimality (κ = 0):** on T = 2, J(π*) ≥ J(π) - 1e-12 for 200 random policies and all 2^5
  deterministic policies.
- **Monotone in κ:** V_0(κ_{i+1}) ≥ V_0(κ_i) - 1e-12 over κ ∈ {0, 1e-6, 0.01, 0.1, 0.5, 1, 3};
  κ = 1e-9 matches κ = 0 to 1e-6.
- **Deterministic world** (coop ∈ {0, 1}, ε = 0): q, v and policy identical for every κ.
- **Shift invariance:** payoffs + c change v_t by c·(T - t) and leave the policy unchanged, for
  κ ∈ {0, 0.5, 1}.
- Errors.

## 4. Module C: `sdi/inference/em_prior.py` (learning the prior)

```python
@dataclass(frozen=True)
class EMResult:
    weights: np.ndarray           # (J,), sums to 1
    objective: np.ndarray         # (steps + 1,): the MAP objective before and after each step
    log_likelihood: float         # Σ_g log Σ_j w_j exp(L_gj) at the final weights
    responsibilities: np.ndarray  # (G, J) at the final weights

def em_prior(log_lik, n_iterations, tol=1e-9, init=None, pseudocount=0.0) -> EMResult:
```
- Mixture with fixed components (the grid's types) and unknown weights (Dempster, Laird & Rubin
  1977). E-step r_gj ∝ w_j exp(L_gj), in log space. M-step w_j = (Σ_g r_gj + c) / (G + J c),
  the MAP estimate under a Dirichlet(1 + c) prior.
- Objective: Σ_g log Σ_j w_j e^{L_gj} + c Σ_j log w_j (plain log-likelihood when c = 0). EM never
  decreases it; the stopping rule uses it (stop when it rises by less than `tol`, or after
  `n_iterations` steps).
- Starts uniform unless `init` is given (a distribution, positive entries).
- Validation: `log_lik` (G, J) with entries finite or -inf, no row all -inf, no NaN; c ≥ 0.

Tests (`tests/inference/test_em_prior.py`): objective never decreases (random inputs, c ∈ {0, 0.5});
recovery of planted weights on synthetic data (L from known Bernoulli components, large G);
single-component data concentrate; c > 0 keeps every weight positive; responsibility rows sum to
1; agreement with a direct (non-log) implementation on a small case; errors.

## 5. Module D: `sdi/evaluation/tree_eval.py` (exact matches on the tree)

```python
def memory_one_to_tree(tree, table) -> list[np.ndarray]:
    """A memory-1 table pi[obs, a] (own view) as a tree policy: obs = 0 at the root, else
    1 + last joint."""

@dataclass(frozen=True)
class MatchStats:
    reach: list[np.ndarray]   # T + 1 entries; reach[t]: (4^t,), P(history), player 0's view
    returns: np.ndarray       # (2,), expected total payoff of each player
    per_round: np.ndarray     # (T, 2), expected payoff in each round
    joint_probs: np.ndarray   # (T, 4), P(executed joint of round t = j), player 0's view

def evaluate_match(tree, game, policy0, policy1) -> MatchStats:
def soft_return(tree, game, policy0, policy1, alpha) -> float:
def recovery(stats, k) -> float:
def recovery_slip(tree, game, policy0, policy1, k) -> tuple[np.ndarray, float]:
def sample_histories(stats, n, rng) -> np.ndarray:
```
- Forward pass: reach[0] = [1]; reach[t+1][4i + 2ã + b̃] = reach[t][i] Σ_{a,b} π0(a | i)
  π1(b | swap(t)[i]) K(ã | a) K(b̃ | b). Player 1's policy is looked up at `tree.swap(t)[i]`.
- `game` is an `IteratedMatrixGame` (two actions, symmetric), `game.n_rounds == tree.n_rounds`;
  ε = `game.noise`. Payoffs from `game.stage.payoffs` in player 0's view.
- `soft_return`: player 0's E[Σ_t r_t - α Σ_t KL(π0(· | h_t) ‖ uniform)], 0 log 0 = 0 (Levine
  Sec. 3). Experiments put our agent in seat 0 when they compute soft returns.
- `recovery(stats, k)`: Σ_t P(A_t, joint_{t+k} = CC) / Σ_t P(A_t), with A_t = {joint_{t-1} = CC,
  joint_t ∈ {CD, DC}}, over 1 ≤ t, t + k ≤ T - 1; computed exactly by summing reach over the
  level-(t + k + 1) histories whose rounds t - 1, t, t + k match; NaN if the denominator is 0.
- `recovery_slip(tree, game, policy0, policy1, k)`: as `recovery`, but A_t requires that exactly
  one player's round-t move was a slip (intended C, executed D) and the other's executed move was
  C. Exactly: P(A_t ∧ CC_{t+k}) = Σ_{h: last = CC} reach(h) Σ_{who slipped}
  π_who(C | h) ε · P(other's executed C | h) · g(child), with g(node) = P(joint_{t+k} = CC | node)
  computed by a backward recursion from level t + k. Returns (per-t values with NaN where
  undefined, pooled over t + k ≤ T - 2 to stay clear of the last round). Document both.
  Note: plain `recovery` pools over t + k ≤ T - 1 (it includes the last round), `recovery_slip`
  over t + k ≤ T - 2, so the two numbers are not directly comparable; say so in the write-up.
- `sample_histories(stats, n, rng)`: (n, T) joint codes in player 0's view, drawn from reach[T]
  (the exact match distribution); `HistoryTree.swap_joint` gives player 1's view.
- Tests (`tests/evaluation/test_tree_eval.py`): returns equal `game.expected_returns` for memory-1
  pairs (all fixed strategies, ε ∈ {0, 0.1}, T ∈ {1, 3, 5}); **random history-dependent tree
  policies for both players, T = 3, ε ∈ {0, 0.1}: reach, returns, per_round and joint_probs equal
  brute-force enumeration** over (a, b, ã, b̃) per round; swapping the players reverses returns
  and reach1[t] == reach0[t][swap(t)]; Monte Carlo with `rollout.play` and `FixedAgent` within 4
  standard errors (seeded); reach sums to 1 per level; `soft_return` by brute force; `recovery`
  and `recovery_slip` by brute force on T = 4; WSLS-WSLS recovers more than TFT-TFT at ε = 0.05,
  T = 6, k = 2 (both versions); `sample_histories` frequencies match reach[T] (chi-square or 4
  standard errors); errors.

## 6. Module E: `sdi/training/against_agent.py` (a learner trained against any agent)

```python
def train_against(env, learner: ActorCritic, partner: Agent, config: TrainConfig,
                  rng: np.random.Generator, weights_fn: WeightsFn = naive_weights,
                  partner_critic: ActorCritic | None = None) -> Iterator[LogEntry]:
```
- Learner plays seat 0 (`PolicyAgent(learner.policy, learner.encode)`); `partner` plays seat 1 and
  never changes.
- Mirror `sdi.training.loop.train` exactly (read it): `config` gives batch_size, iterations,
  critic_warmup and log_every. Warm-up: each critic (learner's, and partner_critic's if given) gets
  one update per warm-up batch. Per iteration: new batch; log every `log_every`; each critic takes
  its own `.config.critic_updates` updates; advantages (learner from its critic; partner from
  `partner_critic`, or zeros if None); `weights_fn(own, other, learner.config.gamma)`;
  `learner.update_actor`. `partner_critic`'s actor is never updated. A final log entry after the
  last iteration, as `train` does.
- Reuse `one_side`, `critic_bias`, `average_payoffs`, `LogEntry` from `sdi.training.loop`. Do not
  edit `loop.py` or any existing file.
- AdAlign's weights use the partner's advantages, so AdAlign needs `partner_critic`; with None
  they are zeros and AdAlign reduces to naive. Say so in the docstring. A memory-1 tabular partner
  critic cannot represent a history-dependent partner's values exactly; say so too.
- Log `critic_bias` side 1: the partner critic's bias, or NaN if None.
- Tests (`tests/training/test_against_agent.py`):
  - **Exact equivalence:** with p1 an ActorCritic built with actor_lr = 0, `train_against(learner,
    partner=PolicyAgent(p1.policy, p1.encode), partner_critic=p1)` gives learner parameters and
    log entries identical to `loop.train([learner, p1])` with the same seed and deep copies, for
    `naive_weights` and `adalign_weights` (fixed β). This catches order, RNG and seat bugs.
  - Seeded runs repeat exactly.
  - A tabular naive learner against ALLD (T = 3, ε = 0, batch 256, 300 iterations, actor_lr 0.1)
    ends with P(C) < 0.2 after START, CD and DD (the observations it visits).
  - The partner (`FixedAgent`) and `partner_critic`'s policy parameters are unchanged.
  - With `partner_critic`, an AdAlign run's final learner parameters differ from a naive run with
    the same seed.
  - Log entries have the documented shapes; side 1 is NaN without a partner critic.

## 7. Module G: `sdi/agents/maxent_reputation.py` and the tournament entry

```python
@dataclass(frozen=True)
class MaxEntReputationConfig:
    alpha: float
    kappa: float
    grid: Mapping[str, Sequence[float]]
    rho: float = 1.0
    aspiration: float = 0.0
    noise: float | None = None       # assumed noise; None means the game's
    prior: str | None = None         # path to an EM prior (.npz), None means uniform

def save_prior(path, weights, lambdas) -> None:     # np.savez: weights, lambdas, features (unicode)
def load_prior(path, lambdas) -> np.ndarray:        # log_prior (J,); allow_pickle=False; checks

class MaxEntReputationPlanner:
    """Builds the tree, features, grid, prior, belief (filter_tree) and backup once.
    Attributes: tree, lambdas, log_prior, phi, belief, backup, config, game."""
    def __init__(self, game: IteratedMatrixGame, config: MaxEntReputationConfig,
                 belief: Belief | None = None): ...   # a precomputed belief skips filtering
    def posterior_mean(self, joints: np.ndarray) -> np.ndarray:  # (F,) E[λ | history]

class MaxEntReputationAgent:  # the shared Agent interface
    def __init__(self, planner): ...
    def reset(self, batch_size: int) -> None: ...
    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...
```
- The planner refuses `4^T · J` above 2e8 (memory), with a clear error.
- `act`: round 0 requires every obs = 0 (START); later rounds append j = obs - 1 (obs in 1..4) to
  each episode's history index (child = 4i + j); samples from `backup.policy[t][i]` with one
  uniform per episode by inverse CDF, as `FixedAgent.act` does; raises after T rounds or if the
  batch size differs from `reset`'s.
- `load_prior` checks the stored lambdas equal the given grid and the feature names match
  `FEATURES`, and returns log weights (log 0 = -inf allowed).
- `posterior_mean`: Σ_λ post(λ | h) λ for a history given as joint codes (our view).
- Tournament: `maxent_reputation_player(name, env, others, *, alpha, kappa, grid, rho=1.0,
  aspiration=0.0, noise=None, prior=None)` in `sdi/evaluation/players.py`, added to
  `PLAYER_KINDS`; calls `_two_action_matrix_game` and checks symmetry; resolves `prior` against
  `REPO` as `trained_player` does; builds the planner once per call and shares it with the agents
  it makes; its note says κ and which prior.
- Tests (`tests/agents/test_maxent_reputation.py`): history tracking in both seats through
  `rollout.play`; sampling frequencies match the policy (seeded); errors (wrong obs, too many
  rounds, batch mismatch); prior save/load round trip and mismatch errors; `posterior_mean`
  against a direct computation; the builder builds and plays.
- **Integration tests** (`tests/agents/test_maxent_integration.py`), the strongest checks:
  1. κ = 1, small grid (about 8 types), T ∈ {2, 3}, ε = 0.1: V_0 equals α log Σ_λ p(λ) Σ_τ
     p(τ | λ) e^{R/α}, enumerated directly, with features from a direct implementation.
  2. κ = 0: V_0 equals Σ_λ p(λ) J(π vs λ), with `tree_eval.soft_return` and `type_tree_policy`.
  3. Delta prior on a corner with reputation 0 (TFT, also WSLS): `belief.coop[t][i]` equals
     (1-ε)·table[s', 0] + ε·table[s', 1] with table = `memory_one_tables[type]`, s' = 0 at the root
     else 1 + swap_joint(last); and the backup equals `soft_backup(game, table, α, method)` at
     κ ∈ {0, 1} (mapping as in §3.1).
  4. Monte Carlo returns against fixed strategies (`rollout.play`) agree with `evaluate_match`
     within 4 standard errors, with our agent in seat 0 and in seat 1, including asymmetric
     opponents (TFT, Extort2).

## 8. Experiments (Module H): scripts, configs, outputs

Outputs under `outputs/maxent_reputation/<experiment>/<config name>/seed<seed>/` with the config
copied in. Each script: `--config`, `--seed`, thin; the logic lives in
`sdi/evaluation/maxent_experiments.py`, with tests for every piece that computes a number.
Games and histories are always sampled with `tree_eval.sample_histories` (exact distribution).

**Order:** experiment 1(b) makes the prior that 2-6 use; experiment 3 picks the κ that 6 uses.

1. **EM** (`scripts/maxent_em.py`, `configs/maxent_em.yaml`):
   (a) planted: 400 games, T = 6, ε = 0.05, the opponent drawn 0.5 TFT, 0.3 ALLD, 0.2 WSLS per game,
   against a Random probe; the probe's view is recorded. EM (c = 0 here) on
   `game_log_likelihoods`. Report the learned mass near each planted strategy, where near means
   L∞ ≤ 0.15 between the type's full tree policy (`type_tree_policy`) and the strategy's
   `memory_one_to_tree`, over all histories; and the held-out log-likelihood (200 more games)
   under the learned versus the uniform prior. Expect the planted proportions within 0.1.
   (b) field: the memory-1 strategies of `tournament_ipd.yaml` (AllC, AllD, GTFT, WSLS, TFT,
   Forgiver, Extort2, Grim, Random), 200 games per ordered pair including self-pairs plus 200
   against a Random probe, ε = 0.05, both views recorded; pseudocount 1/J. Save the prior with
   `save_prior`. Also fit and save (i) leave-one-out priors (without each opponent's games) and
   (ii) the ablation's prior on its own grid (reputation {0}).
2. **Against fixed strategies** (`scripts/maxent_vs_fixed.py`): every field strategy × ε ∈
   {0, 0.05}; priors: uniform, EM, and leave-one-out (prior fitted without that opponent). Exact
   returns (`evaluate_match`), P(C) per round, belief trajectories (`posterior_mean` per round)
   on 5 sampled games per opponent. Calibration: V_0 versus Σ_opp w_opp J(π vs opp) with the
   field's mix as weights; per-opponent J reported separately. CSV + JSON.
3. **Trust sweep** (`scripts/maxent_trust.py`): κ ∈ {0, 0.003, 0.01, 0.03, 0.1, 0.3, 1}, EM prior
   (uniform as a second row), against each field strategy and in self-play, ε ∈ {0, 0.05}: payoff
   per opponent and the field average; calibration as in 2. Choose κ* on the ε = 0.05 field
   average and label it tuned. CSV.
4. **Self-play recovery** (`scripts/maxent_self_play.py`): ε ∈ {0.02, 0.05, 0.1}: `recovery_slip`
   (per t and pooled) and `recovery` for k = 1, 2, P(CC) per round, returns; pairs TFT-TFT,
   WSLS-WSLS, ours-ours, ablation-ablation (reputation grid {0}, its own prior), ours versus
   ablation; κ = 0 and κ*. CSV.
5. **Against learners** (`scripts/maxent_vs_learners.py`, configs): tabular naive and AdAlign
   learners (`train_against`; AdAlign with a tabular partner critic) against partners ours,
   ablation, ALLD, TFT, WSLS; T = 6, ε = 0; seeds 0-2; settings from
   `configs/*_tabular_donation_game.yaml` except `n_rounds: 6`. Learner's P(C) per observation and
   both payoffs over iterations; final learner-versus-partner returns exactly (learner table via
   `memory_one_to_tree`, then `evaluate_match`). Note the partner critic's bias against ours.
6. **Tournament** (`configs/tournament_ipd_6rounds.yaml`): the field of `tournament_ipd.yaml` on the
   6-round game, noise [0, 0.025, 0.1], n_games 5000; plus ours at κ = 0 and κ* (labelled tuned),
   with the EM prior (noted as fitted on this field) and with the uniform prior; plus tabular
   AdAlign and naive learners trained on the 6-round game (new configs
   `configs/{adalign,naive}_tabular_donation_game_6rounds.yaml`). Run with `scripts/tournament.py`.

Figures for the poster come after the numbers (a separate step; matplotlib is not a dependency
yet, the orchestrator adds it).

## 9. Waves, owners, validation

| Wave | Who | Owns (creates) |
|---|---|---|
| 0 | orchestrator | `history_tree.py` + tests (done), this plan |
| 1 | agent A (Sonnet) | `sdi/inference/maxent_opponent.py`, its tests |
| 1 | agent B (Sonnet) | `sdi/inference/bayes_adaptive.py`, its tests |
| 1 | agent C (Sonnet) | `sdi/inference/em_prior.py`, its tests |
| 1 | agent D (Sonnet) | `sdi/evaluation/tree_eval.py`, its tests |
| 1 | agent E (Sonnet) | `sdi/training/against_agent.py`, its tests |
| 1 | validators (Opus) | one per module: re-derive the math, review, run, add adversarial tests in `tests/<pkg>/test_<module>_validation.py` |
| 2 | agent G (Sonnet) | `sdi/agents/maxent_reputation.py`, its tests, the integration tests, the builder in `sdi/evaluation/players.py` |
| 2 | validator (Opus) | as above |
| 3 | agent H (Sonnet), split by experiment if useful | `sdi/evaluation/maxent_experiments.py`, scripts, configs of §8 |
| 3 | validator (Opus) | reviews experiment code and configs, reruns, checks numbers |
| end | orchestrator | full test suite, ruff, `ty`; README plan table; `sdi/inference/README.md`, `sdi/evaluation/README.md`, `sdi/training/README.md`, `sdi/agents/README.md`; `docs/decisions.md` (new `PLAYER_KINDS` entry, design choices); commits |

Rules: modules in a wave depend only on finished code. Every agent reports: files created, test
count and result, any deviation from this plan and why. Validators report issues as "file:line,
what is wrong, a failing input". Nothing is committed until a module's validator passes it.
