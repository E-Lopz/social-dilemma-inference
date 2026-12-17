# Forward filtering: what we did, explored and propose

Handout for the team, 2026-12-11. Branch `feat/forward-filtering`. Nothing is committed yet.
All numbers are payoff per round, seed 0, one seed only. Details and full numbers are in
`docs/decisions.md` (rows of 2026-12-09 and 2026-12-10).

## 1. The question

Our agent does not know who it is playing. Forward filtering is how it finds out: it keeps
a belief over who the opponent might be and updates it from the moves it sees. The soft
Bellman backup then plans against that belief.

We had two versions and were unhappy with the second.

| | Type filter | Table filter |
|---|---|---|
| File | `sdi/agents/type_filter.py` | `sdi/agents/table_filter.py` |
| Opponent is | one of a list of fixed strategies | any memory-1 table, learned by counting |
| Weak spot | an opponent that is not on the list | starts from "cooperates half the time whatever I do", so it opens by defecting; fixed by a hand-set "expect tit for tat" prior |

## 2. What we concluded about the type filter

The filter itself is correct. Three things we changed around it:

1. **Only the opponent's executed move matters.** One round is "my slip" times "their
   executed move". My slip is the same whoever the opponent is, so it cancels. The belief
   then depends only on what both players saw, not on what I intended.
2. **A type does not have to be a fixed table.** Anything that predicts the opponent's next
   move from the history can be on the list.
3. **The belief ranks the list; it does not say the list is right.** Against an opponent
   that is not listed, the belief still becomes confident, in the closest wrong entry.

## 3. What we read

| Paper | Read | What we took from it |
|---|---|---|
| Albrecht, Crandall, Ramamoorthy 2016, "Belief and truth in hypothesised behaviours" | Sections 1-4 in full, key parts of 5-7 | Closest to our setting. A type is a black box from history to action probabilities. For opponents off the list, put a learner among the types. Starting weights matter in the long run. Plans on a tree of future histories with the belief updated inside. |
| Carmel and Markovitch 1997 | Full text | A learner that explores in the IPD falls into Grim's "defection sink". They offer no fix. |
| Veness et al. 2011 (Context Tree Weighting) | First half | A mixture over opponent models of different memory, each learning by counting. Source of our counting rule. |
| Zintgraf et al. 2021 (MeLIBA) | Sections 1-4 | In iterated Chicken the best play is to probe, then exploit. Opponents that learn across games are out of scope there. |
| Guez et al. 2012 (BAMCP) | Sections 1-6 | Planning on the belief by tree search. No repeated game tested. |
| Tian et al. 2019 (ROMMEO) | First half | Control as inference with an opponent model, but an optimistic one; cooperative games only. Not a belief filter. |
| Leike et al. 2016 (grain of truth) | Sections 1-2 | Theory only. Nothing usable for a small list. |
| Panella and Gmytrasiewicz 2015 | Two-page abstract only | Learns the opponent offline, then plans. Not within one game. |

We found no paper that does this for memory-1 opponents in the IPD specifically.

## 4. What we built

One agent that covers both old ones: `MixtureFilterAgent` in `sdi/agents/mixture_filter.py`,
with the opponent models in `sdi/inference/opponent_models.py`. The old agents are still in
the repo for comparison.

**One list, two kinds of entry.**

- A fixed strategy (TFT, AllC, ...), as before.
- A learner: it counts what the opponent did in each situation and predicts from the
  counts. There are three, with growing memory: `none` (the opponent does the same whatever
  happened), `reactive` (it answers my last move), `one` (full memory-1).

**Two levels of belief, updated from the same move.**

- Level 1, who is the opponent: one weight per entry, multiplied each round by how likely
  that entry said the observed move was.
- Level 2, inside a learner: one more count for what the opponent just did.

**Acting.** The agent plans against each entry's current table and mixes the plans by the
level 1 weights. With `depth` above 0 it first looks that many rounds ahead on the belief
(the backward pass, run over "what could they do next and what would I then believe").

**Tests** (786 pass in the whole repo):

- With fixed strategies only and depth 0, the new agent is the type filter's `average` rule,
  move for move.
- At full depth it is the best policy on the tree of histories, by brute force, with and
  without a learner.
- A learner equals the average over the opponents it stands for.

## 5. Results

Mean over the opponents that are not our own agents (the fixed strategies and ToM), at
action-error rate 0 / 0.025 / 0.1.

| Agent | IPD | Stag Hunt |
|---|---|---|
| ToM | 1.54 / 1.27 / 1.15 | 3.53 / 3.17 / 2.82 |
| Old: type filter, `average` | 1.48 / 1.35 / 1.21 | 3.52 / 3.16 / 2.83 |
| Old: table filter, `mean`, tit-for-tat prior | 1.58 / 1.32 / 1.17 | 3.48 / 3.07 / 2.75 |
| New: list + learners (10% share), depth 0 | 1.52 / 1.38 / 1.22 | 3.55 / 3.21 / 2.85 |
| New: list + learners, depth 2 | 1.47 / 1.36 / 1.22 | 3.55 / 3.21 / 2.85 |
| New: learners only (told nothing) | 1.17 / 1.17 / 1.15 | 2.77 / 2.78 / 2.65 |

IPD, no errors, the cells where the agents differ:

| Against | Type filter `average` | Table `mean` | New, depth 0 | New, depth 2 |
|---|---|---|---|---|
| Random (not listed) | 0.66 | 1.10 | 1.33 | 1.33 |
| AllD | -0.05 | -0.45 | -0.05 | -0.06 |
| AllC | 2.23 | 2.02 | 2.33 | 2.47 |
| Grim (not listed) | 1.48 | 2.01 | 1.36 | 1.06 |
| ToM | 1.84 | 2.02 | 1.58 | 1.29 |
| Itself | 1.89 | 1.96 | 1.46 | 1.20 |

## 6. What we learned

1. **The learners do their job for unlisted fixed opponents.** Random doubles, and the slow
   give-up against AllD is gone.
2. **They cost against opponents that react to us** (ToM, Grim, a copy of itself).
3. **Why.** A learner that has seen nothing predicts 50/50 in every situation. That is the
   same as believing "my move does not change what you do", and against that, defecting is
   best. Even at 10% this makes the agent defect a little more (it opens with cooperation in
   88% of games, against 96% without learners), and reactive opponents answer in kind. The
   learners never take over; a few percent is enough.
4. **No uninformed fix exists.** Any learner without a built-in expectation treats all
   situations alike, so it always says "defect" in a Prisoner's Dilemma. Cooperating first
   needs some expectation of reciprocity; the question is where it comes from.
5. **Lookahead does not pay.** It makes the agent try a defection to see the answer. That
   gains a little against AllC and loses against Grim, ToM and itself. The tree only fears
   what the list predicts, and Grim is not listed. In the Stag Hunt it changes nothing.
6. **Told nothing still fails** (0.02 against Grim and ToM), like the old uniform table
   filter.

## 7. Explored, not in the code

**The learners' starting share is a dial** (IPD, no errors, 1000 games per match, so rougher
than the tables above):

| Share | ToM | Itself | Grim | Random |
|---|---|---|---|---|
| none (type filter) | 1.83 | 1.89 | 1.47 | 0.65 |
| 0.1 (current configs) | 1.58 | 1.45 | 1.33 | 1.33 |
| 0.03 | 1.77 | 1.73 | 1.49 | 1.24 |
| 0.01 | 1.79 | 1.80 | 1.52 | 1.17 |
| 0.001 | 1.83 | 1.89 | 1.52 | 1.02 |

A tiny share keeps everything the type filter had and most of the gain against Random,
because each move the fixed strategies fail to predict multiplies the learners' weight by
about 20.

**Learners that start from the list's average** instead of 50/50 (scratch experiment):
1.83 against ToM, 1.53 against Grim, 1.69 with itself, 1.28 against Random at a 10% share.
It removes the cost of the opening. Set aside: it ties the learner to whichever strategies
happen to be listed.

**Still weak under either:** self-play with errors (0.54 to 0.93 at error 0.1 depending on
the share; the type filter gets 0.96, ToM gets 1.78 with itself). None of our agents has
"an agent like me" on its list.

## 8. Proposed next step

Add a "like me" entry, as ToM has, so that the expectation of reciprocity comes from "you
may be like me" and not from the listed strategies.

1. **The entry predicts with ToM's reciprocator rule** (`sdi/agents/bayesian_tom.py`, already
   tested). ToM avoids "a copy of a copy" by keeping two beliefs, what my partner is and
   what my partner thinks I am, both computed from moves both players saw. We can do the
   same now that our belief depends only on executed moves.
2. **Carry "what it thinks of me" through the lookahead.** ToM does not plan: it punishes
   because its belief in you drops when you defect. Our planner must see that belief move,
   or it will read the reciprocator as "cooperates whatever I do" and exploit it. One or two
   rounds of depth should be enough: defecting gains 1 now and loses a gift worth 3 next
   round.
3. **Shrink the learners' share** to a fallback (about 0.001 to 0.01).

Limits to keep in mind: "like me" would mean "a ToM reciprocator", not "a planner like us".
A selfish copy of our planner would defect in a game with a known last round, so a true
copy is a harder problem.

## 9. Open decisions

- Build section 8? Numbers to beat: 1.89 in self-play at no error and 0.96 at error 0.1 (type
  filter), 2.00 and 1.78 (ToM with itself).
- Which share for the learners. Any value is now chosen after looking at this field, and
  the log should say so.
- Keep or delete the old agents. The table filter with the tit-for-tat prior is still the
  best of ours against Grim, ToM and itself, so not yet.
- Default depth. On this evidence, 0.

## 10. Things we got wrong on the way

- "Redrawing the type every round loses exploration": not shown by the papers we read.
- "Lookahead is the answer to Grim": it makes Grim worse unless Grim is on the list.
- "The learners take the weight against adapting opponents": they do not; a few percent of
  weight is enough to cause the damage.

## 11. Where things are

| What | Where |
|---|---|
| Opponent models, counting learners | `sdi/inference/opponent_models.py` |
| The new agent | `sdi/agents/mixture_filter.py` |
| Tests | `tests/inference/test_opponent_models.py`, `tests/agents/test_mixture_filter.py` |
| Tournament entries | `configs/tournament_ipd_filter.yaml`, `configs/tournament_stag_hunt_filter.yaml` (`MixtureList`, `Mixture`, `MixtureDeep`, `MixtureLearners`) |
| Full results | `outputs/tournament/tournament_*_filter/seed0/results.json` |

    uv run python scripts/tournament.py --config configs/tournament_ipd_filter.yaml --seed 0

The IPD tournament takes about an hour: a learner replans in every game and every round.
