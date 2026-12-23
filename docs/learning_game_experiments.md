# Shaping one naive learner

FEL. The experiments of Section 6.3 of the report, on top of the reference in
[learning_game.md](learning_game.md).

**One game everywhere:** 49 rounds, R, S, T, P = 2, -1, 3, 0, gamma 0.9, alpha 0.2, no action errors,
and two learners, slow (eta 0.2) and fast (eta 1). Each shaper is trained against one learner that
starts uniform, then frozen and played while the learner updates after each of ten episodes. First
order estimates the learner's policy from its moves. The evaluation is exact, without sampling.

**Removed on 2026-12-22:** older work that the report does not use. That is the tournaments with other
settings and with REINFORCE learners, and the filter, planner, reactive and max-ent agents with their
studies. Code and results are in commit 2d743cb.

## 1. How good is the approximation?

One learner that starts uniform, one update (`configs/shaping_ablation_estimated.yaml`; the report's
Figure 2). Share of what Exact gains over Ignore, mean over the five seeds (std at
most 0.5 points):

| eta | 0.1 | 0.2 | 0.5 | 1 |
|---|---|---|---|---|
| First order | 98% | 94% | 78% | 68% |
| q2 term only (AdAlign's Eq. 7) | 81% | 60% | 41% | 42% |

The error grows with the learner's rate, and the q2 term alone loses much more. Exact converged
from all 8 starts up to eta 0.5 and from 2 of 8 at eta 1 (the others end within 0.1 of it).

## 2. Does it shape, and what if the assumption is wrong?

Ten episodes (`configs/learning_tournament_{slow,fast}.yaml`), discounted payoff per round: the episode's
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

## 3. Episode by episode

The report's Figures 3 and 4 (`docs/figures/fig_asym_b.pdf`, `fig_asym_c.pdf`): the same policies
against the Uniform learner (`configs/learning_tournament_asymmetric_{slow,fast}.yaml`). What the
averages above hide is where each policy leads the learner. Discounted payoff per round, five seeds:

| | slow, first | slow, last | learner, last | fast, first | fast, last | learner, last |
|---|---|---|---|---|---|---|
| Ignore | 1.49 | 0.42 | -0.12 | 1.49 | -0.01 | 0.02 |
| q2 term only | 1.29 | 1.56 | 1.37 | 1.12 | 1.26 | 1.87 |
| First order (q2 + q1 + w) | 1.34 | 1.90 | 0.97 | 1.23 | 1.75 | 1.33 |
| Exact, one update | 1.36 | 1.99 | 0.97 | 1.40 | 2.34 | 0.90 |
| Exact, ten episodes | 1.43 | 2.39 | 0.79 | 1.43 | 2.58 | 0.27 |
| AdAlign (self-play) | 1.09 | 2.00 | | 1.09 | 2.00 | |
| Grim | 1.32 | 2.00 | | 1.32 | 2.00 | |

- Ignore earns the most in the first episode and the least in the last: it exploits the learner, who
  learns to defect.
- The better a method approximates the exact gradient, the more it earns at the end. With q2 alone the
  fast learner even earns more than we do; q1 and w move the payoffs towards the exact solver's.
- Grim and AdAlign teach the learner to cooperate and stop there, at what mutual cooperation pays.
  Only Exact goes on to exploit it: ten episodes against both learners, one update only against the
  fast one.
- "q2 term only" is the theoretical AdAlign gradient in our estimator, not the AdAlign agent.
- **What each method plans for.** First order and q2 only plan one update ahead, with weight
  beta = eta (lambda = 1/2 in the report's Eq. 6). Only "Exact, ten episodes" plans for all ten.

## 4. Checks

**Estimated or told.** Told the learner's policy instead (`opponent: given`, the `First-order` row and
`configs/shaping_ablation_unified.yaml`), first order scores the same to within 0.002 per round, and the
shares in the first table do not change. This is an easy test of the estimate: the learner starts
uniform, which is also what the estimate says of a state it has never seen.

**Knows the learner's start.** A ten-episode plan for each of the six learners, each scored against its own
(`--assume <start> --start tft --steps 6000 6000`). Mean of the six: 1.89 slow and 2.15 fast, against
1.61 (Grim) and 1.86 (TFT) for the best fixed strategy on the same six. It is at least level with
TFT and Grim from every start; from TFT and Grim themselves it only ties them. The slow plans all
converged. Five of the six fast ones did not in 6000 steps, so 2.15 is a lower bound.

## Reproduce

For each seed of the project (42, 1337, 2024, 3407, 12345). `exact` and `ignore` use no sampling, so
seed 0 is enough for them. The `--assume` runs are once per start, with seed 42. The slow learner is
shown; for the fast one use the `fast` configs and `--eta 1.0`.

    uv run python scripts/shaping_ablation.py fixed --config configs/shaping_ablation_estimated.yaml
    uv run python scripts/shaping_ablation.py run --config configs/shaping_ablation_estimated.yaml --seed 42
    uv run python scripts/train_shapers.py --config configs/shapers_slow_estimated_ipd.yaml --seed 42 --method linear --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_slow_estimated_ipd.yaml --seed 42 --method eq7 --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_slow90_ipd.yaml --seed 0 --method exact --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_slow90_ipd.yaml --seed 0 --method ignore --noise 0.0
    uv run python scripts/train_shapers.py --config configs/shapers_fast90_ipd.yaml --seed 0 --method exact --noise 0.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_asymmetric_slow.yaml --seed 42 --eta 0.2
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_asymmetric_slow.yaml --seed 42 --eta 0.2 --assume Uniform --start tft --steps 6000 6000
    uv run scripts/plot_asymmetric_neurips.py --config configs/fig_asymmetric_clean.yaml --out-dir docs/figures --png-dir outputs/figures

`configs/learning_tournament_{slow,fast}.yaml` add the AdAlign, LOQA and naive rows of section 2 (train
those first, see `sdi/training/README.md`), and `configs/fig_asymmetric.yaml` draws them.
