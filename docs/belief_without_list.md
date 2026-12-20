# A belief without a list of named opponents

FEL, 2026-12-18. A literature survey, no experiments. Four parallel surveys (multi-agent RL,
objective-based models, sequence prediction, game theory and cognitive science), then mapped
onto our filter and tree planner. Citations were checked by web search; what could not be
checked is marked. Nothing here has been run.

## 1. The answer

**No field removes the prior over opponents. They change what it is a prior over.** We can
replace "a list of names" by "a generator of mechanisms", and keep the filter and the tree
planner exactly as they are.

Recommended, in this order:

1. **All small automata** in place of the named fixed strategies (TFT, Grim, WSLS, ...).
2. **A few mechanisms with continuous parameters** for what automata cannot do: the
   reciprocator with a belief about us, and the learner.
3. **A check that the model still fits**, for opponents like nothing in it.
4. Later, for the Coin Game: **a variational filter trained on samples from 1 and 2**.

Why the prior cannot go away: Bayesian learning only finds the right answer if the prior puts
weight on what is actually played (Kalai and Lehrer 1993, the "grain of truth"). And in the
reputation models where types come from (Kreps, Milgrom, Roberts, Wilson 1982), a small
prior weight on one reciprocating type is what supports cooperation. That is our own lesson
"a model that has seen nothing defects first", in theory form.

## 2. What any replacement must keep

From `docs/handout_filter_planner.md`:

- **A state our moves change.** The next-move table lost 0.2 to 0.5 per round: it cannot show
  trust dropping after a defection.
- **That state computed from public moves**, so the filter stays exact Bayes.
- **Reciprocity expected before any data.**
- **The `OpponentType` interface** (`start`, `predict`, `update`). Then only the hypothesis
  space changes, and every exact test we have still applies.

## 3. The options

| Belief over | State our moves change | In place of a list | Verdict for us |
|---|---|---|---|
| Next move ("strat B"), fictitious play | none, or one round | nothing | already tried: too little |
| Deeper context trees, PSRs | a longer history, or a vector of predictions | nothing, or recorded games | too slow for 50 rounds |
| Objective only (social value angle, inequity aversion) | none: preferences are fixed | a prior on 1-2 numbers | fails on rule players |
| Objective plus belief about us (inverse planning, I-POMDP) | its belief about us | a prior on the parameters | good for reasoners, costly if nested |
| **Small automata** | the automaton's node | a prior over machines | **first pick** |
| **Mechanisms with parameters** | trust, Q-values, attractions | a few families, priors on their numbers | **second pick** |
| Learning rule only (LOLA, LOQA, AdAlign) | what it has learned | one assumed rule, no belief | one family in the pick above |
| Learned latent (ToMnet, MeLIBA, LIAM, transformers) | a network's hidden state | a training population | the list comes back as training data |
| Our own strategies (S++, Bayesian policy reuse) | none explicit | a list of *our* strategies | moves the list, learns slowly |

Notes on the rows the team asked about:

- **Next move.** Conditional fictitious play is our memory-1 table. Same failure.
- **Policy and objective (Kains's idea).** As the whole belief it does not work here, for two
  reasons. Fixed preferences have no state, so nothing changes after we defect. And rule
  players are not optimisers: Grim is explained as "an odd goal plus noise". In human IPD
  data, social preferences explain the strategies people use no better than plain payoff
  maximisation (Dreber, Fudenberg, Rand 2014). It does work as the description of one
  mechanism: an opponent that plays soft-optimally for an objective, given what it has
  learned about us. That is our learning planner, and LOQA's assumption. So keep it as one
  family in pick 2, with its objective weights as the parameters.
- **Learned latents.** Our "type plus memory" is the same split as MeLIBA's permanent latent
  plus per-step latent (Zintgraf et al. 2021). They need no list at test time, only because
  they were trained on a population. Useful only once we have a generator to train on.

## 4. Pick 1: all small automata

The opponent is an unknown finite machine. It has a node; each node says C or D; the last
round's moves send it to the next node. TFT, Grim and WSLS are two nodes. AllC and AllD are
one.

- **Fits the interface as it is.** The memory is the node, moved by public moves. A defection
  that sends Grim to its punishing node is a node transition, and the tree already carries it.
- **Exact.** A machine that reads only our move has 26 different behaviours with up to two
  nodes and 1,054 with up to three (counted by `automaton_types.machines`, not from a
  paper). Bayes over all of them is cheap. A machine that reads both moves of the last round
  is, at two nodes, almost a deterministic memory-1 table, so it adds little; the memory
  that lasts several rounds starts at three nodes.
- **The prior** is either simplicity (fewer nodes, weight on each behaviour once) or our
  MAP-EM over recorded games. The second uses a population as *data*, not as a model.
- **Check before trusting it** (exact before approximate): on the named fixed strategies, the
  machine filter must agree with the type filter.

Where it comes from: Rubinstein (1986) for automata in the repeated PD; Carmel and Markovitch
(1996) learn the opponent as an automaton and plan against it; Panella and Gmytrasiewicz
(2016, 2017) put a prior over controllers of any size and sample. In experimental economics,
fitting a mixture of automata to play is standard (Dal Bo and Frechette 2011; Dvorak 2023),
and a few states explain most human play.

What it will not do: graded trust (the ToM reciprocator) and learners. Two nodes cannot count.
We expect it to lose against ToM the way the max-ent types did, hence pick 2.

Open risk: a flat prior over machines may not expect reciprocity. How much of the prior mass
answers a defection with a defection is the first thing to measure.

## 5. Pick 2: mechanisms with parameters

Choose *how* an opponent works, not *which* opponent it is, and infer its numbers on a grid
(Albrecht and Stone 2017, "parameterised types").

- **Reciprocator.** We already list ToM, WaryToM and TrustingToM as three names. They are
  three points of one family: the reciprocator with its prior trust in us and its temperature
  as parameters.
- **Learner.** Experience-weighted attraction (Camerer and Ho 1999) is one family with about
  four numbers that contains reinforcement learning and fictitious play. It could replace
  the 12 listed learner types.

A warning from our own results. The surveys also proposed a cheaper reciprocator: one number
for trust, a learning rate, a threshold. That is close to the max-ent type's reputation
feature, which scored 0.19 against ToM where our types scored 1.72. So parameterise the real
reciprocator, not a stand-in for it.

Open risk: can three or four parameters be told apart in 50 noisy rounds? Not known.

## 6. Pick 3: notice when nothing fits

We have `StrangerType` and the hazard. Two additions from the literature, both small:

- Test during play whether any hypothesis is still consistent with what was seen (Albrecht,
  Crandall, Ramamoorthy 2016).
- Infer a confidence number alongside the type: when the opponent departs from the model, the
  prediction widens instead of jumping to the nearest wrong type (Fisac et al. 2018).

## 7. Pick 4, later: a variational filter

Train a network to output the belief from the history, on opponents sampled from picks 1 and
2. A network trained this way approximates the Bayes posterior of the generator (Muller et al.
2022). This is the route to the Coin Game, where machines cannot be enumerated. It also suits
the project: on the IPD the exact posterior exists, so the variational one can be compared to
it.

## 8. Not recommended

- **Predictive state representations, deep context trees.** No latent at all, but they learn
  from data only. MC-AIXI needed about 10^4 steps on a far simpler opponent (Veness et al.
  2011).
- **Nested reasoning (I-POMDP, k-ToM).** Our `PlannerType` already is this. Each level
  multiplies the cost.
- **Zero-determinant strategies.** They need no belief, and cannot exploit or shape anyone.
  A possible fallback policy, not a model.

## 9. How far to trust this

- A survey. No design here has been run on our field.
- We found none of the list-free families tested on the IPD, except automaton learning in
  Carmel and Markovitch (details and year of the journal version not checked).
- Not checked: the internals of Kleiman-Weiner et al. (2025) beyond what we implemented, and
  the exact equations of influence learning (Hampton et al. 2008).

## 10. First results (screen, 2026-12-18)

Sections 1 to 9 are the survey as written before anything ran. This is what the prototype
of pick 1 then showed. Screening seeds 0-2 only, 31 opponents of `configs/final_ipd.yaml`,
100 games each, mean payoff per round. Not confirmed on seeds 10-14.

Exact designs (`configs/automata_ipd.yaml`, main checkout):

| Design | Named strategies in its model | No error | 0.025 | 0.1 |
|---|---|---|---|---|
| A\* (list, learned prior) | 7 tables + ToM | 1.438 ±0.015 | 1.270 ±0.007 | 1.120 ±0.009 |
| A-h+plan (list, hand prior) | 7 tables + ToM | 1.404 ±0.010 | 1.273 ±0.007 | 1.086 ±0.011 |
| Machines (2 nodes) + ToM, learned prior | ToM only | 1.417 ±0.003 | 1.265 ±0.018 | 1.108 ±0.015 |
| Machines (3 nodes, best 100) + ToM, learned prior | ToM only | 1.416 ±0.010 | 1.269 ±0.010 | 1.105 ±0.012 |
| Machines + ToM that reasons about machines, learned prior | **none** | 1.403 ±0.010 | 1.225 ±0.007 | 1.045 ±0.007 |
| Same, the ToM's machines weighted by size | **none** | 1.409 ±0.008 | 1.231 ±0.013 | 1.054 ±0.010 |
| Machines (2 nodes) + ToM, prior by size | ToM only | 1.153 ±0.005 | 1.135 ±0.021 | 1.087 ±0.014 |
| List, selfish (control) | 7 tables + ToM | 1.225 ±0.003 | 1.175 ±0.018 | 1.069 ±0.017 |
| Machines only, learned prior | none | 0.927 ±0.008 | 0.934 ±0.006 | 0.943 ±0.004 |
| Machines only, prior by size | none | 0.873 ±0.006 | 0.886 ±0.006 | 0.907 ±0.019 |

- **Machines can stand in for the named tables.** With the ToM types kept and the prior
  learned, the cost is 0.005 to 0.02.
- **Machines cannot stand in for the ToM type.** Alone they are 0.13 to 0.30 behind even the
  selfish control, which has the same goal but can still recognise a reciprocator. Against
  the reasoning agents they score 0.08 to 0.47; the control scores 1.04 to 1.34.
- **The prior has to be learned.** By size alone, 6% of the mass answers a defection with a
  defection; learned from the recorded games, 31%. EM puts its top weights on the machines
  that are AllC, AllD, TFT and Grim, without being given them.
- **Three nodes add nothing here** over two.
- "Machines + ToM" is not free of names: the ToM type still reasons about the seven named
  strategies inside its own model.
- **With no name left anywhere** (`sdi/agents/tom_automata.py`: the ToM type reasons about
  the 26 machines too) the cost against A\* is 0.03 with no errors, 0.04 at 0.025 and 0.07
  at 0.1. Almost all of it is against the reasoning agents (ToM, Caring, Robust, Reactive:
  1.94 against 1.99 with no errors, 1.00 to 1.08 against 1.41 at 0.1). Those agents use
  the named list, so our machine ToM is now an approximation of them and no longer a copy.
  How the ToM weights its machines (equally or by size) makes no clear difference.
- Names still enter in one place: the recorded games the prior is learned from are played
  by named players. That is data, not a model, but another population gives another prior.

Learned agent (`docs/learned_planner.md`, branch `feat/learned-filter`), trained on games
sampled from the machine models. One training seed each.

| Network | No error | 0.025 | 0.1 | Its exact planner |
|---|---|---|---|---|
| Machines only | 0.929 | 0.936 | 0.951 | 0.927 / 0.934 / 0.943 |
| Machines only, short horizon (gamma 0.75) | 0.898 | 0.909 | 0.922 | same |
| Machines + ToM | 1.207 | 1.163 | 1.090 | 1.417 / 1.265 / 1.108 |

- On the machine-only model the network equals its exact planner. Its filter is 0.08 nats
  from the exact belief (0.11 at error 0.1).
- On machines + ToM it is 0.21, 0.10 and 0.02 below its exact planner, and its filter is
  less accurate (0.16 to 0.17 nats). We have not looked into why.

## 11. References

- Albrecht, Crandall, Ramamoorthy (2016). Belief and truth in hypothesised behaviours. Artificial Intelligence 235.
- Albrecht, Stone (2017). Reasoning about hypothetical agent behaviours and their parameters. AAMAS. https://arxiv.org/abs/1906.11064
- Camerer, Ho (1999). Experience-weighted attraction learning in normal form games. Econometrica 67(4).
- Carmel, Markovitch (1996). Learning models of intelligent agents. AAAI. https://mlanthology.org/aaai/1996/carmel1996aaai-learning
- Dal Bo, Frechette (2011). The evolution of cooperation in infinitely repeated games. AER 101(1).
- Dreber, Fudenberg, Rand (2014). Who cooperates in repeated games. JEBO 98.
- Dvorak (2023). stratEst. Journal of the Economic Science Association. https://link.springer.com/article/10.1007/s40881-023-00141-7
- Fisac et al. (2018). Probabilistically safe robot planning with confidence-based human predictions. RSS. https://arxiv.org/abs/1806.00109
- Hampton, Bossaerts, O'Doherty (2008). Neural correlates of mentalizing-related computations during strategic interactions. PNAS.
- Kalai, Lehrer (1993). Rational learning leads to Nash equilibrium. Econometrica 61(5).
- Kreps, Milgrom, Roberts, Wilson (1982). Rational cooperation in the finitely repeated prisoners' dilemma. JET 27(2).
- Muller et al. (2022). Transformers can do Bayesian inference. ICLR. https://arxiv.org/abs/2112.10510
- Panella, Gmytrasiewicz (2017). Interactive POMDPs with finite-state models of other agents. JAAMAS 31(4). https://link.springer.com/doi/10.1007/s10458-016-9359-z
- Rubinstein (1986). Finite automata play the repeated prisoner's dilemma. JET 39(1).
- Veness, Ng, Hutter, Uther, Silver (2011). A Monte-Carlo AIXI approximation. JAIR 40. https://arxiv.org/abs/0909.0801
- Zintgraf et al. (2021). Deep interactive Bayesian RL via meta-learning. AAMAS. https://arxiv.org/abs/2101.03864
