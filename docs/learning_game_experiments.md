# Beyond the report: learner tournaments

2026-12-19, FEL. Experiments on top of the reference in [learning_game.md](learning_game.md).
Nothing here is in the report "Opponent Shaping via Multi-Episode Control as Inference".

**Removed for now (2026-12-19):** one policy for a pool of learners, and the sampled `ratio` and
`mixture` shapers. Their code and results (this file with sections 2 and 3) are in commit 695e8f9. The short version: a
pool with opponents that never learn, or a higher gamma, brought the round robin of section 1 level
with Grim, but cost most of the shaping.

**What changes from the reference, one step at a time.**

| Step | Reference (the report) | Here |
|---|---|---|
| Episodes that count | one update ahead, or its geometric weights | ten equal episodes |
| Who we face | one known learner, uniform start | learners that start elsewhere, not told |
| The learner's rule | its exact values in every state | also REINFORCE from played episodes |

The shapers are the reference's methods, unchanged, taken out of the setting they
were solved for. First order was trained knowing the learner's
true policy (`opponent: given` in `configs/shapers_ipd.yaml`), not estimating it from its moves; the
exact solver knows it by definition.

## 1. Tournaments

**Against learners** (`configs/learning_tournament.yaml`): 49 rounds, ten episodes, the opponent
learns after each with eta 1. Discounted total per episode, which is what the shapers maximise,
computed exactly. Columns are where the learner starts.

| | Uniform | AllD | AllC | TFT | WSLS | Grim | mean |
|---|---|---|---|---|---|---|---|
| TFT | 18.4 | 13.2 | 19.9 | 19.8 | 19.8 | 19.7 | 18.4 |
| Grim | 19.0 | 12.1 | 19.9 | 19.7 | 19.8 | 19.7 | 18.4 |
| AdAlign (tabular) | 18.8 | 12.1 | 19.9 | 19.7 | 19.8 | 19.7 | 18.3 |
| Exact | 21.1 | 6.7 | 22.8 | 16.8 | 20.3 | 15.3 | 17.2 |
| First order | 16.9 | 8.3 | 18.7 | 16.1 | 16.7 | 14.8 | 15.2 |
| Ignore learning | 2.8 | 0.0 | 15.1 | 1.6 | 13.6 | 1.5 | 5.8 |
| *Exact, told each start* | 23.4 | 13.8 | 28.3 | 20.1 | 21.9 | 19.8 | 21.2 |

- All shapers were trained against the Uniform learner only. There, exact beats
  everyone else. Elsewhere they assume the wrong opponent, and TFT wins.
- The last row differs from "Exact" in three ways: it knows where each learner starts, plans for
  all ten episodes, and climbs from near TFT. It beats TFT in every column.
- In plain payoff per round the shapers do worse (exact 0.96, TFT 1.82): with gamma 0.9 they care
  little about the late rounds that this score counts in full.

**Which of the three matters?** Mean over the six columns (TFT: 18.4). "Not told" assumes the
Uniform learner everywhere.

| Climb starts from | Plans for | not told | told |
|---|---|---|---|
| uniform policy | one update | 16.8 | 15.3 |
| uniform policy | ten episodes | 11.7 | 18.2 |
| near TFT | one update | 18.3 | 17.2 |
| near TFT | ten episodes | **12.7** | **21.2** |

- Planning further ahead only helps if we know who we face. Told, it adds 3 to 4 points. Not told,
  it costs 5 to 6: the plan is tuned to a learner that is not there.
- Knowing the learner does not help a plan for a single update.
- The starting point is worth 1 to 3 points whatever else we do, so local optima matter too.
- Assuming one fixed learner can be enough: the plan for AllD (ten episodes, near TFT) scores 18.9
  against all six without being told. But it is the best of six assumptions, picked afterwards.

Few of these climbs converged (250 and 80 steps), so the scores are lower bounds.

**Against learners that learn from played episodes** (`configs/sampled_learner_tournament.yaml`).
The model's learner uses its exact values in every state, which no real opponent has. Here it is
a textbook policy gradient (REINFORCE) on a memory-1 policy, with the same saved shapers. Our
discounted total in the last 10 of 100 updates, eta 1, 16 learners per cell:

| Episodes per update | Opponent starts | Exact | First order | AdAlign | TFT | Grim |
|---|---|---|---|---|---|---|
| 64 | Uniform | 24.0 | 15.5 | 19.9 | 19.6 | 19.9 |
| 64 | mean of six | 19.6 | 13.8 | 18.5 | 18.8 | 18.8 |
| 16 | Uniform | 23.6 | 19.3 | 19.7 | 18.3 | 19.9 |
| 16 | mean of six | 17.0 | 14.3 | 17.0 | 18.1 | 17.2 |
| 1 | Uniform | 15.8 | 15.3 | 17.8 | 13.0 | 18.7 |
| 1 | mean of six | 10.5 | 11.3 | 16.5 | 15.7 | 16.4 |

- Shaping survives a learner that estimates well. At 64 episodes exact beats TFT from five of the
  six starts. It fails against AllD (0.05 against 14.0), which rarely tries to cooperate, so it has
  little to learn from.
- It does not survive a learner that updates after every single episode: its steps are mostly noise.
  Those cells are noisy too (standard error up to 3.3).
- The report's own sampled learner (Appendix A, `counting`) is harder to shape. It hardly moves in
  states it rarely visits. Exact gets 17.7 to 18.7 from Uniform, below Grim's 19.7 to 19.9.

**The usual round robin** (`configs/tournament_ipd_shapers.yaml`), where nobody learns between
games. Average payoff without errors: Grim 1.17, ToM 1.17, GTFT 1.15, AdAlign 1.10, TFT 1.06,
exact 0.69, first order 0.53. The shapers pay to teach opponents that
never learn. This is the wrong game for them.

**Does a longer horizon fix the round robin?** Raising gamma did for the pools, so we tried it on these
shapers (`configs/tournament_ipd_gamma.yaml`, no errors). Average per round against the 12 players that
are not shapers; three tournament seeds agree to 0.005, each shaper trained once:

| gamma, eta | Exact | First order |
|---|---|---|
| 0.9, 1 (as above) | 0.74 | 0.67 |
| 0.9, 0.2 | 0.72 | 0.70 |
| 0.98, 1 | 0.77 | 0.69 |
| 0.98, 0.2 | 0.75 | 0.71 |
| *Grim / ToM / TFT* | *1.45 / 1.45 / 1.42* | |

**No.** With action errors of 0.025 and 0.1 gamma moves them by at most 0.03 too. Every one of them opens
by defecting (99%), because the learner it trained against starts at random and never punishes. TFT, Grim
and ToM then give it about 0.1 per round instead of 2.

In a side run we trained Exact against a learner that starts as TFT or as Grim instead (seed 0):

| the learner starts as | gamma 0.9, eta 1 | gamma 0.98, eta 0.2 |
|---|---|---|
| random | 0.74 | 0.75 |
| TFT | 0.79 | 0.94 |
| Grim | 0.69 | 1.01 |

So the longer horizon helps only if the assumed opponent punishes, and even then it is far from 1.45. The
pools got there by also planning for several opponents and ten episodes.

## 2. One game for the figure

2026-12-20. `docs/figures/fig_asymmetric.pdf` (`configs/fig_asymmetric.yaml`) now uses one game
everywhere: 49 rounds, gamma 0.9, alpha 0.2, and two learners, slow (eta 0.2) and fast (eta 1). First
order estimates the learner's policy from its moves in every panel. Section 1 keeps its older
numbers: some of its exact climbs had stopped early, see the last paragraph.

The figure calls Exact the "Exact Shaped Backup": 1-step plans one update of the learner, 10-ep all
ten episodes.

**How good is the approximation?** (`configs/shaping_ablation_estimated.yaml`.) One learner that
starts uniform, one update. Share of what Exact gains over Ignore, mean over the five seeds (std at
most 0.5 points):

| eta | 0.1 | 0.2 | 0.5 | 1 |
|---|---|---|---|---|
| First order | 98% | 94% | 78% | 68% |
| q2 term only (AdAlign's Eq. 7) | 81% | 60% | 41% | 42% |

The error grows with the learner's rate, and the q2 term alone loses much more. Exact converged
from all 8 starts up to eta 0.5 and from 2 of 8 at eta 1 (the others end within 0.1 of it).

**Does it shape, and what if the assumption is wrong?** (`configs/learning_tournament_slow.yaml`,
`configs/learning_tournament_fast.yaml`.) Ten episodes, discounted payoff per round: the episode's
discounted total over sum_t gamma^t = (1 - 0.9^49) / (1 - 0.9) = 9.943, so mutual cooperation is
worth 2. The shapers plan for the Uniform learner; AdAlign was trained in self-play. "Right" is
against the Uniform learner, "wrong" is the mean against the five other starts.

| | slow, right | slow, wrong | fast, right | fast, wrong |
|---|---|---|---|---|
| Ignore | 0.90 | 1.02 | 0.28 | 0.64 |
| First order | 1.77 | 0.90 | 1.69 | 1.50 |
| Exact, one update | 1.83 | 1.07 | 2.22 | 1.77 |
| Exact, ten episodes | 2.05 | 0.95 | 2.36 | 1.04 |
| AdAlign (self-play) | 1.72 | 1.58 | 1.89 | 1.83 |
| Grim | 1.77 | 1.58 | 1.91 | 1.84 |
| TFT | 1.54 | 1.60 | 1.85 | 1.86 |

- Against the learner it planned for, Exact beats every fixed strategy at both rates, and planning
  ten episodes adds 0.14 to 0.22. Only Exact gets more than mutual cooperation pays, so only it
  exploits the learner: one update does against the fast one, ten episodes against both (barely
  against the slow one). The reference is Grim, the best of the six fixed strategies there. TFT is an
  easier one to beat.
- First order ties Grim against the slow learner and falls below it against the fast one, as the
  shares above predict.
- Against the wrong learner every shaper drops, and the ten-episode plan drops the most. The loss
  comes from the learners that start as TFT, Grim or AllD. Against AllC the shapers do better than
  planned.
- The slow learner hardly moves in ten episodes (from AllD, nobody in the table gets more than
  0.04), so its "wrong" column is close to playing fixed opponents.
- AdAlign plays close to Grim: a little below it against the Uniform learner, level elsewhere.

**Episode by episode** (`docs/figures/fig_asymmetric_curves.pdf`, the same policies against the
Uniform learner). What the averages above hide is where each policy leads the learner. Payoff per round
in the first and the last episode:

| | slow, first | slow, last | fast, first | fast, last |
|---|---|---|---|---|
| Ignore | 1.49 | 0.42 | 1.49 | -0.01 |
| First order | 1.34 | 1.90 | 1.23 | 1.75 |
| Exact, one update | 1.36 | 1.99 | 1.40 | 2.34 |
| Exact, ten episodes | 1.43 | 2.39 | 1.43 | 2.58 |
| AdAlign (self-play) | 1.09 | 2.00 | 1.09 | 2.00 |
| Grim | 1.32 | 2.00 | 1.32 | 2.00 |

- Ignore earns the most in the first episode and the least in the last: it exploits the learner, who
  learns to defect.
- Grim and AdAlign teach the learner to cooperate and stop there, at what mutual cooperation pays.
  Only Exact goes on to exploit it: ten episodes against both learners, one update only against the
  fast one.

**Estimated or told.** Told the learner's policy instead (`opponent: given`, the `First-order` row and
`configs/shaping_ablation_unified.yaml`), first order scores the same to within 0.002 per round, and the
shares in the first table do not change. This is an easy test of the estimate: the learner starts
uniform, which is also what the estimate says of a state it has never seen.

**Knows the learner's start.** A ten-episode plan for each of the six learners, each scored against its own
(`--assume <start> --start tft --steps 6000 6000`). Mean of the six: 1.89 slow and 2.15 fast, against
1.61 (Grim) and 1.86 (TFT) for the best fixed strategy on the same six. It is at least level with
TFT and Grim from every start; from TFT and Grim themselves it only ties them. The slow plans all
converged. Five of the six fast ones did not in 6000 steps, so 2.15 is a lower bound.

**Why some numbers moved from section 1.** The old Exact for the fast learner had stopped at 800
steps without converging; a climb from near TFT converges (`configs/shapers_fast90_ipd.yaml`) and
replaces it here. That is also why section 1 has both 17.2 and 16.8 for a one-update plan for
Uniform: the same plan and start, stopped at 800 and at 250 steps. The converged one gets 18.4
(these three are totals per episode, as in section 1).

## Reproduce

    uv run python scripts/train_shapers.py --config configs/shapers_ipd.yaml --seed 0 --method linear --noise 0.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament.yaml --seed 0 --eta 1.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament.yaml --seed 0 --eta 1.0 --assume Grim --start tft
    uv run python scripts/sampled_learner_tournament.py --config configs/sampled_learner_tournament.yaml --seed 0 --kind reinforce --eta 1.0 --episodes 64
    uv run python scripts/tournament.py --config configs/tournament_ipd_shapers.yaml --seed 0
    uv run python scripts/train_shapers.py --config configs/shapers_matched_ipd.yaml --seed 0 --method exact --noise 0.0
    uv run python scripts/tournament.py --config configs/tournament_ipd_gamma.yaml --seed 0

Section 2, for each seed of the project (the `--assume` runs once per start, with seed 42):

    uv run python scripts/shaping_ablation.py fixed --config configs/shaping_ablation_estimated.yaml
    uv run python scripts/shaping_ablation.py run --config configs/shaping_ablation_estimated.yaml --seed 42
    uv run python scripts/train_shapers.py --config configs/shapers_slow_estimated_ipd.yaml --seed 42 --method linear --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_fast_estimated_ipd.yaml --seed 42 --method linear --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_slow90_ipd.yaml --seed 42 --method linear --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_fast90_ipd.yaml --seed 0 --method exact --noise 0.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_slow.yaml --seed 42 --eta 0.2
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_slow.yaml --seed 42 --eta 0.2 --assume Grim --start tft --steps 6000 6000
    uv run scripts/plot_asymmetric.py --config configs/fig_asymmetric.yaml --out docs/figures/fig_asymmetric.pdf
    uv run scripts/plot_asymmetric.py --config configs/fig_asymmetric.yaml --panel-b curves --out docs/figures/fig_asymmetric_curves.pdf
