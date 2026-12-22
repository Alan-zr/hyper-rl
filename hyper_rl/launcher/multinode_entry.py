# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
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
