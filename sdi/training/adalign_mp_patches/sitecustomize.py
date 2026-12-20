"""Compatibility patch so the Advantage Alignment authors' ``train.py`` runs on torchrl >= 0.7.

Python imports ``sitecustomize`` at start-up from ``sys.path``. ``run_train``
(``sdi/training/meltingpot_adalign.py``) puts this folder on ``PYTHONPATH`` of the process
that runs their ``train.py``, so the patch is applied before their code runs, and their
code stays unchanged.

Why. Their ``EnvironmentResetter.maybe_reset`` (``train.py`` line 643) does
``state[env._reset_keys[0]] = needs_resetting``. Up to torchrl 0.6, ``EnvBase.reset_keys``
cached its value in ``self.__dict__["_reset_keys"]`` (``torchrl/envs/common.py`` @ v0.6.0),
so ``env._reset_keys`` was the same list as ``env.reset_keys``. From 0.7 the cache moved
elsewhere and ``_reset_keys`` no longer exists; on a ``ParallelEnv`` the missing attribute
falls through to ``__getattr__``, which returns a dispatcher to the workers, and the run
crashes at the first episode reset with "TypeError: '_dispatch_caller_parallel' object is
not subscriptable". torchrl <= 0.7.2 has no Linux aarch64 wheels, so the GX10 needs a newer
torchrl. The patch restores ``_reset_keys`` as an alias of the public ``reset_keys``, which
is what it was.
"""


def _patch_reset_keys() -> None:
    try:
        from torchrl.envs.common import EnvBase
    except ImportError:  # not their environment: nothing to patch
        return
    if hasattr(EnvBase, "_reset_keys"):
        return
    EnvBase._reset_keys = property(lambda self: self.reset_keys)  # type: ignore[attr-defined]


_patch_reset_keys()
