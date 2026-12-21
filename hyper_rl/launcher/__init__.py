"""Multi-node launch support for Hyper-RL.

- :mod:`hyper_rl.launcher.launch_multinode` starts one torchrun endpoint per
  Ray node and pins each rank to its ``rl_node_<rank>`` resource;
- :mod:`hyper_rl.launcher.multinode_entry` is the torchrun entry: it installs
  the runtime adaptations from :mod:`hyper_rl.launcher.multinode_patch` and
  then hands control to :func:`hyper_rl.cli.main`;
- :mod:`hyper_rl.launcher.tcp_proxy` provides the loopback relay used when
  every trainer node must reach a single-host vLLM server.
"""
