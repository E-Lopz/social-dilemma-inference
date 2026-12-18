# Idea: a max-ent model of the other player, with Bayes-adaptive soft planning

Draft, 2026-12-17 (VM, brainstorm with Claude). Nothing here is decided or implemented yet.

## One-sentence version

Our agent models the other player's *reaction rule* as a maximum-entropy distribution with a few
interpretable features (how nice, how reciprocal, how "win-stay-lose-shift", how much it cares
about our reputation). It learns a prior over those features from recorded games by EM, keeps an
exact Bayesian belief over them during a game, and plans by a soft Bellman backup that knows the
belief will keep updating. A trust knob κ sets how optimistic that planning is, from honest
(variational) to Levine's exact inference. Reciprocity and forgiveness should come out of the
planning instead of being hand-coded.

The pipeline: **EM → prior; forward filtering → belief; soft Bellman backup with trust κ → action.**

## Why

- Plain learners defect in the IPD (our naive baselines do).
- Opponent-shaping methods (LOLA, LOQA, AdAlign) cooperate, but have no explicit belief about the
  partner, so you can't read why they act.
- The Bayesian ToM agent (Kleiman-Weiner et al. 2025) has explicit beliefs, but its partner types
  and utility are fixed by hand.
- Here the agent *derives* its behaviour from a graphical model (Levine 2018), and every belief is
  readable at every step.

## Max-ent appears twice

1. **The other player's moves (the "conditions").** Among all distributions over the opponent's
   move that match chosen feature averages $\mathbb{E}[f(h, b)] = c$, the one with maximum
   entropy is log-linear (Jaynes 1957):

   $$\pi_\lambda(b \mid h) = \frac{\exp(\lambda^\top f(h, b))}{\sum_{b'} \exp(\lambda^\top f(h, b'))}.$$

   The weights $\lambda$ are the Lagrange multipliers of the constraints. Fitting them by maximum
   likelihood is the same as matching the feature averages. $\lambda$ is the opponent's **type**.

2. **Our own moves.** Levine's soft-optimal policy $\pi(a \mid h) \propto \exp(Q(h, a) / \alpha)$
   is the maximum-entropy policy for a given expected return (Levine 2018, Sec. 2-3).

## The model

Donation game (cooperating costs 1 and gives the other player 3), $T$ rounds, execution noise
$\varepsilon$ (an intended move is flipped with probability $\varepsilon$). $h$ is the shared
history of realised moves. We are player 1, with move $a$; the opponent plays $b$. Moves are
simultaneous, so the opponent's move in round $t$ depends only on $h_t$.

### Features of the opponent's reaction rule

All are computed from the shared history, so they need no extra hidden state. Each is 0 at the
start where it is undefined.

| Feature | $f(h, b)$ | Large $\lambda$ means |
|---|---|---|
| nice | $\mathbb{1}[b = C]$ | ALLC (negative: ALLD) |
| reciprocal | $\mathbb{1}[b = \text{our last move}]$ | TFT |
| win-stay-lose-shift | $\mathbb{1}[b = \text{its last move}]$ if its last payoff $> 0$, else $\mathbb{1}[b \ne \text{its last move}]$ | WSLS |
| reputation | $\mathbb{1}[b = C]\,(2\mu_h - 1)$ | cooperates with players it believes are cooperative |

$\mu_h$ is the opponent's belief that **we** cooperate: a Beta(1, 1) prior updated with our past
moves, with forgetting $\rho$ (old moves count less):

$$\mu_h = \frac{1 + \sum_{k<t} \rho^{t-1-k}\,\mathbb{1}[a_k = C]}{2 + \sum_{k<t} \rho^{t-1-k}}.$$

With $\lambda = 0$ the opponent is random. The fixed strategies in `sdi/agents/fixed.py` are corners
of this space. The win-stay-lose-shift feature uses "payoff above 0" as its aspiration. In the
donation game that is exactly WSLS (2 and 3 stay, -1 and 0 switch).

### Forward filtering: our belief about the opponent

Put the belief on a grid of $\lambda$ values (about 1,000 points for 4 features). That is exact
on the grid, with no approximation inside it. With noise, the likelihood of an observed move is

$$\ell_\lambda(\tilde b \mid h) = (1 - \varepsilon)\,\pi_\lambda(\tilde b \mid h) + \varepsilon\,\pi_\lambda(\neg \tilde b \mid h),$$

and after each round

$$p(\lambda \mid h_{t+1}) \propto p(\lambda \mid h_t)\,\ell_\lambda(\tilde b_t \mid h_t),
\qquad P(\tilde b \mid h) = \sum_\lambda p(\lambda \mid h)\,\ell_\lambda(\tilde b \mid h).$$

### Backward messages: planning (clamped, Levine Sec. 3)

The belief is a function of the history, so planning over histories is Bayes-adaptive. The agent
knows it will learn more about the opponent, which gives it a reason to probe. With $V_T = 0$:

$$Q_t(h, a) = \sum_{\tilde a, \tilde b} P(\tilde a \mid a)\,P(\tilde b \mid h)\,\big[r_1(\tilde a, \tilde b) + \gamma\,V_{t+1}(h \oplus (\tilde a, \tilde b))\big]$$

$$V_t(h) = \alpha \log \tfrac12 \sum_a \exp(Q_t(h, a) / \alpha), \qquad
\pi_t(a \mid h) = \tfrac12 \exp\big((Q_t(h, a) - V_t(h)) / \alpha\big).$$

This is the variational ("clamped") backup: the opponent's moves keep their predicted
probabilities, and only our moves are tilted by the evidence. Our soft Bellman PR does the same
thing against a *known* opponent.

**Why reciprocity can come out:** cooperating now raises $\mu$, which raises the opponent's future
cooperation if $\lambda_{\text{rep}} > 0$ in our belief. The backup sees that future payoff.
After mutual defection, if the belief says the opponent is Pavlov-like, cooperating is predicted
to restore cooperation. That is the "we both got 0, let's cooperate" story, derived from beliefs.

### Trust knob κ: how optimistic the planning is

Replace the expectation over the opponent and the noise in the backup by an entropic one:

$$Q^\kappa_t(h, a) = \tfrac{\alpha}{\kappa} \log \mathbb{E}\big[\exp\big(\kappa\,(r_1 + \gamma V_{t+1}) / \alpha\big)\big].$$

- $\kappa \to 0$ gives the clamped backup above (honest: the opponent keeps its predicted
  probabilities).
- $\kappa = 1$ gives Levine's exact inference (wishful: it plans as if the opponent and the noise
  will go its way).
- In between, the agent trusts partly.

This turns Levine's main lesson (exact inference is optimistic, Sec. 2.4) into a dial we can
measure in a social dilemma. Our soft Bellman PR showed the two ends against fixed opponents with
noise. Here the optimism is about the *other player's mind*. Hypothesis: some trust
($0 < \kappa < 1$) cooperates earlier with reciprocators and loses little to defectors, so it
beats both ends across a field of opponents. The backup stays exact for every $\kappa$.

### EM: learning the prior over opponent types

The belief needs a prior over the $\lambda$ grid. We learn it from recorded games by EM, treating
the prior as a categorical distribution $w$ over grid points (a mixture whose components are the
grid's types):

- **E-step:** for each recorded game $g$, the posterior over grid points,
  $r_{g,j} \propto w_j \prod_t \ell_{\lambda_j}(\tilde b_t \mid h_t)$. This is the same filter as
  above, run on the whole game.
- **M-step:** $w_j \leftarrow \frac{1}{G} \sum_g r_{g,j}$.

No step can lower the likelihood of the recorded games (the usual EM guarantee), and it needs no
new machinery beyond the filter.

- **Validation:** simulate games from a known mix (for example TFT, ALLD and WSLS, with noise),
  and check that the learned $w$ puts its mass near those corners and recovers the mixing
  proportions.
- **Data:** games from our tournament field (fixed strategies, the ToM agent, trained AdAlign).
  The learned prior is "the population our agent expects to meet", and it replaces the uniform
  prior in every experiment after this one.

## Checks first (repo rule: exact before approximate)

- Filtering: compare against the posterior computed directly from the whole history.
- Backup: on $T = 3$, compare against brute-force enumeration of all deterministic policies,
  and the soft value against the soft return of the policy.
- Trust knob: at $\kappa = 1$ the backup must equal the exact posterior's backward messages, and
  as $\kappa \to 0$ the clamped backup. Check both by brute force on $T = 3$.
- EM: the likelihood never decreases, and on simulated games the planted mix is recovered.

## Experiments, in order

1. **EM recovers planted types.** Simulated games from a known mix, then games from our
   tournament field. The output is the prior used in every experiment after this one.
2. **Against fixed strategies** (ALLC, ALLD, TFT, GRIM, WSLS, Random), with and without noise.
   Does the belief find each one, and does the agent respond well to it (exploit ALLC, cooperate
   with TFT, defect against ALLD)? Plot the belief over time: this is the interpretability panel.
3. **Trust sweep.** Sweep $\kappa$ from 0 to 1 against the whole field and in self-play. Plot
   payoff against $\kappa$ for each opponent and on average, plus how much the agent expected to
   get against what it got (the calibration gap from our soft Bellman PR).
4. **Self-play with noise (both adapt together).** After an accidental defection, how often and
   how fast does the pair get back to CC? Compare TFT-TFT (echoes), WSLS-WSLS (recovers by rule),
   ours-ours, and an ablation without the reputation feature.
5. **Against learners.** A naive learner first, then tabular AdAlign, trained *against* our agent
   (AdAlign needs a critic for our side). Does our agent teach the learner to cooperate, where a
   selfish max-ent planner teaches it to defect?
6. **Tournament entry** next to ToM, AdAlign and the fixed strategies.

Exact expected payoffs come from enumerating histories (`sdi/training/exact.py`), with no
sampling, for $T \le 6$ (5,461 histories).

## Known limits

- **Finite, known horizon:** the last rounds are defected (backward induction). Report it, or use
  $\gamma$ as a continuation probability.
- **The opponent model is misspecified** against learners and in self-play: they aren't log-linear
  in these features. That's a robustness test, not a bug.
- **Exact only for short games:** $T \le 6$-8, and a grid over 4 features.
- **Novelty unchecked.** The ingredients are classic (Bayesian best response, Bayes-adaptive
  planning, reputation in the finite IPD). Read before citing or claiming anything: Kreps,
  Milgrom, Roberts & Wilson 1982; Nowak & Sigmund 1993; Kalai & Lehrer 1993; Gmytrasiewicz & Doshi
  2005 (I-POMDP); Kleiman-Weiner et al. 2025.

## Code to reuse

- `sdi/inference/soft_bellman.py`: backup structure. It works over memory-1 states, so it needs a
  version over histories.
- `sdi/training/exact.py`: `every_episode` enumerates histories.
- `sdi/agents/fixed.py`: the opponents.
- `sdi/evaluation/tournament.py`: the field.
