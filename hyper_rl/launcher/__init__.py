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
"""Multi-node launch support for Hyper-RL.

- :mod:`hyper_rl.launcher.launch_multinode` starts one torchrun endpoint per
  Ray node and pins each rank to its ``rl_node_<rank>`` resource;
- :mod:`hyper_rl.launcher.multinode_entry` is the torchrun entry: it installs
  the runtime adaptations from :mod:`hyper_rl.launcher.multinode_patch` and
  then hands control to :func:`hyper_rl.cli.main`;
- :mod:`hyper_rl.launcher.tcp_proxy` provides the loopback relay used when
  every trainer node must reach a single-host vLLM server.
"""
