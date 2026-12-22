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
"""Launch the Hyper-RL trainer across Ray nodes.

Every node runs its own torchrun process (``--nnodes N``, ``--nproc-per-node P``)
so one Trainer rank block spans the whole cluster. Two rollout topologies share
this launcher:

- colocated single-node: the coordinator (rank 0) host owns the vLLM server on
  127.0.0.1; other nodes reach it through a loopback relay (default);
- cluster: an externally launched multi-node vLLM service is addressed directly
  (pass ``--no-relay`` and a config with ``rollout.vllm.deployment: cluster``).

Each node is pinned by its unique ``<resource-prefix><rank>`` Ray resource, so
the scheduler can only place rank k on the node that advertises it.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import ray

NPROC = 8
DEFAULT_NODES = 8
SERVER_PORT = 18500
RELAY_PORT = 18501
DIST_PORT = 29751
DEFAULT_MODULE = "hyper_rl.launcher.multinode_entry"
DEFAULT_RESOURCE_PREFIX = "rl_node_"

_STALE_ENV = (
    "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
    "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_USE_AGENT_STORE", "RANK_ID", "RANK_SIZE", "DEVICE_ID", "RANK_TABLE_FILE",
    "VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL", "VLLM_DP_SIZE", "VLLM_DP_MASTER_IP",
    "VLLM_DP_MASTER_PORT",
)


def _first_ip() -> str:
    addresses = subprocess.run(["hostname", "-I"], capture_output=True, text=True, check=False).stdout.split()
    return addresses[0] if addresses else ""


def _interface_for(ip: str) -> str:
    """Return the interface that owns ``ip`` (bond0, eno0, ...)."""
    output = subprocess.run(["ifconfig"], capture_output=True, text=True, check=False).stdout
    current = None
    for line in output.splitlines():
        if line and not line[0].isspace() and ":" in line:
            current = line.split(":", 1)[0]
        elif current and ip and f"inet {ip} " in line:
            return current
    return os.environ.get("HX_IFNAME", "eno0")


@ray.remote(num_cpus=1, max_retries=0)
def cleanup_node() -> str:
    """Kill only processes that belong to this launcher's rank block."""
    patterns = [
        "hyper_rl.launcher.tcp_proxy",
        "hyper_rl.launcher.multinode_entry",
        "torch.distributed.run --nnodes",
    ]
    killed = []
    for pattern in patterns:
        result = subprocess.run(["pkill", "-f", pattern], capture_output=True, text=True, check=False)
        if result.returncode == 0:
            killed.append(pattern)
    return f"cleaned={killed}"


def _node_environment(ip, extra_env, device_base, nproc, run_path):
    """Build the isolated environment for one torchrun process."""
    interface = _interface_for(ip)
    env = os.environ.copy()
    for name in _STALE_ENV:
        env.pop(name, None)
    if extra_env:
        env.update(extra_env)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(
            str(device_base + i) for i in range(nproc)
        ),
        "GLOO_SOCKET_IFNAME": interface,
        "IP_SOCKET_IFNAME": interface,
        "HCCL_SOCKET_IFNAME": interface,
        # Trainer and rollout service must not share host/NPU socket ranges.
        "HCCL_IF_BASE_PORT": "64600",
        "HCCL_HOST_SOCKET_PORT_RANGE": "60000-61999",
        "HCCL_NPU_SOCKET_PORT_RANGE": "64600-64799",
        "HCCL_EXEC_TIMEOUT": "3600",
        "HCCL_CONNECT_TIMEOUT": "3600",
        "TASK_QUEUE_ENABLE": "2",
        "VLLM_BATCH_INVARIANT": "0",
        "VLLM_ASCEND_ENABLE_NZ": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_SERVER_DEV_MODE": "1",
        # Large/DP rollouts can take longer than vLLM's 600 s default to load.
        "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HYPER_RL_FAILURE_DIR": str(run_path),
        "HX_BARRIER_TOKEN": run_path.name,
        "HYDRA_FULL_ERROR": "1",
        "HX_MULTINODE": "1",
    })
    env.pop("HYPER_RL_CONSISTENCY_PROFILE", None)
    env.pop("HYPER_RL_UNIFIED_EXECUTION", None)
    return env


@contextmanager
def _relay(rank, master_addr, workdir, env, log, use_relay):
    """Keep the node relay alive for the lifetime of torchrun."""
    if not use_relay:
        yield "no relay (direct endpoint)"
        return
    if rank == 0:
        relay_listen = f"{master_addr}:{RELAY_PORT}"
        relay_target = f"127.0.0.1:{SERVER_PORT}"
    else:
        relay_listen = f"127.0.0.1:{SERVER_PORT}"
        relay_target = f"{master_addr}:{RELAY_PORT}"

    with subprocess.Popen(
        [sys.executable, "-m", "hyper_rl.launcher.tcp_proxy",
         "--listen", relay_listen, "--target", relay_target],
        stdout=log, stderr=subprocess.STDOUT, env=env, cwd=workdir,
    ) as relay:
        try:
            yield f"relay {relay_listen} -> {relay_target}"
        finally:
            relay.terminate()
            try:
                relay.wait(timeout=10)
            except subprocess.TimeoutExpired:
                relay.kill()



@ray.remote(num_cpus=1, max_retries=0)
def run_node(rank: int, run_dir: str, workdir: str, master_addr: str, nnodes: int,
             config: str, overrides: list[str], nproc: int = NPROC,
             module: str = DEFAULT_MODULE,
             extra_env: dict | None = None,
             device_base: int = 0,
             use_relay: bool = True,
             resource_prefix: str = DEFAULT_RESOURCE_PREFIX) -> int:
    """Run one torchrun endpoint, with the loopback relay when requested."""
    run_path = Path(run_dir)
    log_path = run_path / f"node{rank}.log"
    with log_path.open("w") as log:
        # Only the node advertising <resource-prefix><rank> can satisfy the
        # resource request. Verify the placement at runtime instead of trusting it.
        runtime_node_id = ray.get_runtime_context().get_node_id()
        expected_node_id = next(
            (node["NodeID"] for node in ray.nodes()
             if node.get("Alive") and f"{resource_prefix}{rank}" in node.get("Resources", {})),
            None,
        )
        ip = _first_ip()
        placement = {
            "rank": rank,
            "node_id": runtime_node_id,
            "expected_node_id": expected_node_id,
            "ip": ip,
        }
        with (run_path / "placement.jsonl").open("a") as stream:
            stream.write(json.dumps(placement) + "\n")
        log.write(f"[placement] {json.dumps(placement)}\n")
        log.flush()
        print(f"node{rank}: placement {json.dumps(placement)}", flush=True)
        if expected_node_id is not None and runtime_node_id != expected_node_id:
            log.write(f"[placement] mismatch: expected {expected_node_id}, got {runtime_node_id}\n")
            return 91

        env = _node_environment(ip, extra_env, device_base, nproc, run_path)
        if not any(item.startswith("--train.checkpoint.output_dir") for item in overrides):
            overrides = [*overrides, f"--train.checkpoint.output_dir={run_path / 'checkpoints'}"]
        torchrun = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes", str(nnodes), "--node-rank", str(rank),
            "--nproc-per-node", str(nproc),
            "--master-addr", master_addr, "--master-port", str(DIST_PORT),
            "--module", module,
            config, *overrides,
        ]
        cann_env = Path("/usr/local/Ascend/cann/set_env.sh")
        if cann_env.is_file():
            command = ["bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh && exec "$@"',
                       "cann", *torchrun]
        else:
            command = torchrun
        with _relay(rank, master_addr, workdir, env, log, use_relay) as route:
            print(f"node{rank}: ifname={env['GLOO_SOCKET_IFNAME']} {route}", flush=True)
            print(f"node{rank}: {' '.join(command)}", flush=True)
            return subprocess.run(
                command, env=env, cwd=workdir, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode


def _drain(path: Path, offset: int) -> int:
    if not path.exists():
        return offset
    with path.open("rb") as stream:
        stream.seek(offset)
        chunk = stream.read()
    if chunk:
        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        sys.stdout.flush()
    return offset + len(chunk)


def _placement_owners(resource_prefix: str) -> dict[int, list[str]]:
    """Map each <resource-prefix><rank> resource to the alive node(s) advertising it."""
    owners: dict[int, list[str]] = {}
    for node in ray.nodes():
        if not node.get("Alive"):
            continue
        for key in node.get("Resources", {}):
            if key.startswith(resource_prefix):
                rank = int(key[len(resource_prefix):])
                owners.setdefault(rank, []).append(node["NodeID"])
    return owners


def _check_placement(nodes: int, resource_prefix: str) -> None:
    """Require exactly one distinct node per rank; fail loudly otherwise."""
    owners = _placement_owners(resource_prefix)
    for rank in range(nodes):
        node_ids = owners.get(rank, [])
        if len(node_ids) != 1:
            raise RuntimeError(
                f"{resource_prefix}{rank} must be advertised by exactly one alive node, "
                f"got {node_ids}"
            )
    node_ids = [owners[rank][0] for rank in range(nodes)]
    if len(set(node_ids)) != nodes:
        raise RuntimeError(f"Every rank must map to a distinct node, got {owners}")
    for rank in range(nodes):
        print(f"{resource_prefix}{rank} -> {owners[rank][0][:12]}")


def _wait_for_nodes(refs, run_dir):
    """Stream rank logs until all Ray tasks finish and report their exit codes."""
    offsets = {rank: 0 for rank in range(len(refs))}
    pending = set(refs)
    try:
        while pending:
            done, pending = ray.wait(list(pending), timeout=2.0)
            for rank in range(len(refs)):
                offsets[rank] = _drain(run_dir / f"node{rank}.log", offsets[rank])
            if done:
                pending = set(pending)
    except KeyboardInterrupt:
        print("\ninterrupted; node processes keep running until node tasks exit", flush=True)
        raise
    codes = ray.get(refs)
    for rank in range(len(refs)):
        offsets[rank] = _drain(run_dir / f"node{rank}.log", offsets[rank])
    print("exit codes: " + " ".join(f"node{rank}={code}" for rank, code in enumerate(codes)))
    return 0 if all(code == 0 for code in codes) else 1


def main() -> int:
    """Check Ray placement and launch the requested trainer ranks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-cleanup", action="store_true", help="Keep processes from earlier runs")
    parser.add_argument("--check", action="store_true", help="Only verify per-rank node placement")
    parser.add_argument("--nodes", type=int, default=DEFAULT_NODES, help="Number of Ray nodes to use")
    parser.add_argument("--nproc", type=int, default=NPROC, help="Trainer ranks per node")
    parser.add_argument("--device-base", type=int, default=0,
                        help="First NPU ID of the trainer block (e.g. 8 to keep 0-7 for rollout)")
    parser.add_argument("--no-relay", action="store_true",
                        help="Skip the loopback vLLM relay (cluster rollout uses a real endpoint)")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML")
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--module", default=DEFAULT_MODULE,
                        help=f"torchrun entry module (default {DEFAULT_MODULE})")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(),
                        help="Working directory for torchrun, logs and runs/ (default: cwd)")
    parser.add_argument("--master-addr", default=None,
                        help="Rendezvous address; defaults to HYPER_RL_MASTER_ADDR or this host's first IP")
    parser.add_argument("--resource-prefix", default=DEFAULT_RESOURCE_PREFIX,
                        help=f"Ray custom-resource prefix (default {DEFAULT_RESOURCE_PREFIX})")
    args, overrides = parser.parse_known_args()
    if args.nodes < 1:
        parser.error("--nodes must be positive")

    master_addr = args.master_addr or os.environ.get("HYPER_RL_MASTER_ADDR") or _first_ip()
    if not master_addr:
        print("cannot determine the rendezvous address; pass --master-addr", file=sys.stderr)
        return 2
    workdir = args.workdir.resolve()
    run_dir = workdir / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir={run_dir} master={master_addr} nodes={args.nodes} config={args.config}")

    ray.init(address="auto")
    try:
        _check_placement(args.nodes, args.resource_prefix)
    except RuntimeError as error:
        print(f"placement check failed: {error}", file=sys.stderr)
        return 2
    if args.check:
        return 0
    if not args.no_cleanup:
        print(ray.get([cleanup_node.options(
            resources={f"{args.resource_prefix}{rank}": 1}).remote()
            for rank in range(args.nodes)]))

    extra_env = {key: value for key, value in os.environ.items()
                 if key.startswith(("HX_", "HYPER_RL_"))}
    refs = [run_node.options(resources={f"{args.resource_prefix}{rank}": 1}).remote(
                rank, str(run_dir), str(workdir), master_addr, args.nodes,
                str(args.config), list(overrides),
                args.nproc, args.module, extra_env, args.device_base, not args.no_relay,
                args.resource_prefix)
            for rank in range(args.nodes)]
    return _wait_for_nodes(refs, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
