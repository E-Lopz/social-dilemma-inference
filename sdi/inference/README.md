# sdi/inference

Inference in the graphical model of a game (Levine 2018): forward filtering, soft Bellman
backup (backward messages), then variational methods.

- Exact methods are checked against brute force on small games before anything relies on them.
- Variational results are compared against exact wherever both run.
- Write the equation each function implements in its docstring, with the reference.
