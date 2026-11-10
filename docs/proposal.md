# Proposal

We want to use control as inference formulation [1] to develop policies and objectives to play
social dilemma games. We build up on seminal works in the field AdAlign [2], and methods modelling
theory of mind [3]. We will compare our ideas against [2, 3] on games such as Iterated Prisoners
Dilemma (IPD), Coin Game, Iterated Stag Hunt, and Melting pot to check scalability. We plan
on using control as inference to derive an agent for these social dilemma games from a graphical
model, use variational inference methods, and compare them against exact inference and other RL
baselines. We will reproduce [2, 3] and implement forward-filtering as well as soft-bellman backup
algorithms as a starting point.

## References

[1] S. Levine. Reinforcement learning and control as probabilistic inference: Tutorial and review.
arXiv preprint arXiv:1805.00909, 2018. doi:[10.48550/arXiv.1805.00909](https://doi.org/10.48550/arXiv.1805.00909).

[2] J. A. Duque, M. Aghajohari, T. Cooijmans, R. Ciuca, T. Zhang, G. Gidel, and
A. Courville. Advantage alignment algorithms. arXiv preprint arXiv:2406.14662, 2024.
doi:[10.48550/arXiv.2406.14662](https://doi.org/10.48550/arXiv.2406.14662).

[3] M. Kleiman-Weiner, A. Vientós, D. G. Rand, and J. B. Tenenbaum. Evolving general
cooperation with a Bayesian theory of mind. Proceedings of the National Academy of Sciences,
122(25):e2400993122, 2025. doi:[10.1073/pnas.2400993122](https://doi.org/10.1073/pnas.2400993122).
