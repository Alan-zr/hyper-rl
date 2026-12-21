"""Torchrun entry for Hyper-RL multi-node runs.

The multi-node adaptations must be installed before the upstream entry imports
the Hyper-RL runtime, so every trainer rank sees the same adapted validators,
rollout topology, and weight-publication behaviour. Afterwards this entry hands
control to the standard CLI, which reads the RL YAML path (plus overrides) from
``sys.argv`` exactly like ``scripts/train_rl.py``.
"""
from __future__ import annotations

from hyper_rl.launcher.multinode_patch import install

install()

from hyper_rl.cli import main  # pylint: disable=wrong-import-position


if __name__ == "__main__":
    main()
