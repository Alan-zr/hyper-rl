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
"""Multi-node adaptations for the Hyper-RL runtime.

The upstream runtime assumes that every trainer rank runs on one host:
- `config.validate` requires rollout devices to equal the global trainer world;
- `trainer.build` rejects a local world that differs from the global world;
- every node's local rank 0 would launch a loopback vLLM server.

These patches keep the shared-endpoint contract while allowing trainer ranks on
additional nodes: one vLLM server runs on the coordinator host (or an external
cluster service is addressed directly), other nodes reach it through the
loopback relay (tcp_proxy), and the launcher-provided startup barrier aligns all
ranks before gloo builds its mesh. Install once per process, before importing
the trainer runtime (`hyper_rl.launcher.multinode_entry` does this).
"""
from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import tempfile
import time
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from hyper_rl.config import validate as validation
from hyper_rl.config.validate import model_parallel_size
from hyper_rl.rollout import topology as topology_module
from hyper_rl.trainer import build as build_module


def _local_world_size(global_world: int) -> int:
    return int(os.environ.get("LOCAL_WORLD_SIZE", str(global_world)))


def _startup_barrier(key: str, timeout_s: int = 1800) -> None:
    """Wait until every torchrun worker reached Python before gloo builds its mesh.

    Gloo's full mesh gives connection-refused peers only a few quick retries, so
    one rank that is still importing while the rest call init_process_group
    wedges the whole job. The barrier uses the shared work filesystem (one file
    per rank) provided by the launcher, so it needs no extra port.
    """
    try:
        if dist.is_initialized():
            return
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        token = os.environ["HX_BARRIER_TOKEN"]
        # Shared-filesystem rendezvous: HX_BARRIER_DIR wins, then the run
        # directory exported by the launcher, then a local temp directory.
        base = os.environ.get("HX_BARRIER_DIR") or os.path.join(
            os.environ.get("HYPER_RL_FAILURE_DIR", tempfile.gettempdir()), ".barrier"
        )
        directory = Path(base) / token
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{key}_rank{rank}").touch()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(list(directory.glob(f"{key}_rank*"))) >= world:
                return
            time.sleep(0.5)
        raise RuntimeError(
            "Trainer ranks did not reach the startup barrier: "
            f"seen={len(list(directory.glob(f'{key}_rank*')))}, world={world}, dir={directory}"
        )
    except KeyError:
        # Single-process tools without torchrun/launcher env keep the legacy path.
        return


@cache
def install() -> None:
    """Install the runtime adapters once per trainer process."""
    _install_validation()
    _install_topology()
    if os.environ.get("HX_MULTINODE") == "1":
        _install_ipc()
    _install_model_defaults()
    _install_host_optimizer()
    _install_publication()
    _install_startup_barrier()


def _install_validation():
    original_colocated = validation._validate_colocated_vllm

    def validate_colocated(vllm, accelerator, trainer_world_size, rollout_dp, rollout_tp):
        local_world = _local_world_size(trainer_world_size)
        if trainer_world_size <= 1:
            raise ValueError("Colocated rollout requires a multi-rank Trainer topology")
        if not bool(accelerator.get("reshard_after_forward", True)):
            raise ValueError(
                "Colocated rollout requires train.accelerator.reshard_after_forward=true"
            )
        if "visible_devices" in vllm:
            raise ValueError(
                "Colocated rollout derives its physical NPUs from the Trainer; "
                "remove rollout.vllm.visible_devices"
            )
        rollout_devices = rollout_dp * model_parallel_size(vllm)
        if rollout_devices > local_world or local_world % rollout_devices:
            raise ValueError(
                "Colocated rollout devices must divide each node's local Trainer world: "
                f"data_parallel_size={rollout_dp}, tensor_parallel_size={rollout_tp}, "
                f"rollout_devices={rollout_devices}, local_world_size={local_world}, "
                f"trainer_world_size={trainer_world_size}"
            )
        if trainer_world_size % local_world:
            raise ValueError(
                "Trainer world must be a multiple of the per-node local world: "
                f"world_size={trainer_world_size}, local_world_size={local_world}"
            )

    validation._validate_colocated_vllm = validate_colocated
    if original_colocated is None:  # pragma: no cover - defensive
        raise RuntimeError("Upstream colocated validator is missing")

    original_model_scope = validation._validate_model_scope

    def validate_model_scope(config, model):
        if model.family in ("deepseek_v41", "deepseek_v4"):
            # The upstream MoE branch only accepts colocated rollouts, which
            # cannot span hosts. Disjoint rollouts (external server NPUs on
            # global rank 0's host) keep the same GRPO/EP boundaries.
            validation._validate_router_replay(config, model)
            accelerator = validation.required_mapping(
                validation.required_mapping(config, "train"), "accelerator"
            )
            rollout = validation.required_mapping(config, "rollout")
            vllm = validation.optional_mapping(rollout, "vllm")
            if (
                rollout.get("engine") != "vllm"
                or vllm.get("deployment", "colocated") not in ("colocated", "disjoint", "cluster")
                or vllm.get("model_implementation", "native") not in ("native", "unified")
            ):
                raise ValueError(
                    "DeepSeek-V4(.1) requires vLLM native rollout (colocated, disjoint or cluster)"
                )
            if validation.required_mapping(config, "algorithm").get("name") != "grpo":
                raise ValueError("DeepSeek-V4(.1) currently supports GRPO only")
            for name in ("enable_expert_parallel", "enable_eplb"):
                if not isinstance(vllm.get(name, False), bool):
                    raise ValueError(f"rollout.vllm.{name} must be a boolean")
            if vllm.get("enable_eplb", False):
                raise ValueError("DeepSeek-V4(.1) does not support enable_eplb")
            validation._validate_moe_parallelism(accelerator, model)
            return None
        return original_model_scope(config, model)

    validation._validate_model_scope = validate_model_scope
    # resolve.py imports the validator directly; rebind its module-level name.
    try:
        resolve_module = import_module("hyper_rl.config.resolve")

        resolve_module._validate_model_scope = validate_model_scope
    except Exception:  # pragma: no cover - optional import surface
        pass

    def validate_shared(metadata, deployment, world_size, expected_devices):
        # The upstream signature includes global size, but device counts are local.
        del world_size
        if not metadata:
            raise ValueError("Shared rollout metadata is empty")
        if deployment == "cluster":
            # Externally launched multi-node service: only the endpoint is shared.
            endpoints = {(host, port) for _, host, port, _ in metadata}
            if len(endpoints) != 1:
                raise ValueError(
                    f"Cluster rollout requires the same endpoint on every rank: endpoints={endpoints!r}"
                )
            return
        for rank, (local_world, _, _, devices) in enumerate(metadata):
            colocated = deployment == "colocated"
            count = local_world if colocated else expected_devices
            device_ids = [device.strip() for device in str(devices).split(",")]
            if all(device_ids) and len(set(device_ids)) == len(device_ids) == int(count):
                continue
            if colocated:
                raise ValueError(
                    "Colocated rollout requires one unique visible NPU per local Trainer rank: "
                    f"rank={rank}, local_world_size={local_world}, devices={devices!r}"
                )
            raise ValueError(
                "Disjoint rollout requires DP x PCP x TP unique devices on every rank: "
                f"rank={rank}, devices={devices!r}, expected={expected_devices}"
            )
        endpoints = {(host, port) for _, host, port, _ in metadata}
        if len(endpoints) != 1:
            raise ValueError(
                f"Shared rollout requires the same endpoint on every rank: endpoints={endpoints!r}"
            )
        mappings = {devices for _, _, _, devices in metadata}
        if len(mappings) != 1:
            raise ValueError(
                f"Shared rollout requires the same full physical NPU set on every rank: mappings={mappings!r}"
            )

    build_module._validate_shared_vllm_metadata = validate_shared


def _install_topology():
    original_topology = topology_module.resolve_vllm_rollout_topology

    original_visible = topology_module._visible_rollout_devices

    def visible_rollout_devices(config, environment, deployment, parallel_sizes, trainer_world_size):
        """Allow a colocated rollout to use a prefix of each node's trainer NPUs."""
        data_parallel_size, _ = parallel_sizes
        rollout_count = data_parallel_size * topology_module.model_parallel_size(config)
        if deployment != "colocated":
            return original_visible(
                config, environment, deployment, parallel_sizes, trainer_world_size
            )
        if "visible_devices" in config:
            raise ValueError(
                "Colocated rollout derives its physical NPUs from the Trainer; "
                "remove rollout.vllm.visible_devices"
            )
        training_devices = topology_module._device_ids(
            environment.get(
                "ASCEND_RT_VISIBLE_DEVICES",
                ",".join(str(rank) for rank in range(trainer_world_size)),
            ),
            "ASCEND_RT_VISIBLE_DEVICES",
        )
        if len(training_devices) != trainer_world_size:
            raise ValueError(
                "Colocated rollout requires one visible NPU per trainer rank: "
                f"world_size={trainer_world_size}, devices={training_devices}"
            )
        if rollout_count > trainer_world_size or trainer_world_size % rollout_count:
            raise ValueError(
                "Colocated rollout devices must divide the Trainer world: "
                f"rollout_devices={rollout_count}, world_size={trainer_world_size}"
            )
        return training_devices[:rollout_count]

    topology_module._visible_rollout_devices = visible_rollout_devices

    def resolve_topology(config, environment):
        resolved = original_topology(config, environment)
        if str(config.get("deployment", "disjoint")) == "cluster":
            # The external service is owned by its launcher, never by a Trainer rank.
            return dataclasses.replace(resolved, server_owner=False)
        # Only the global coordinator launches/owns the single loopback server.
        owner = int(environment.get("RANK", os.environ.get("RANK", "0"))) == 0
        return dataclasses.replace(resolved, server_owner=owner)

    topology_module.resolve_vllm_rollout_topology = resolve_topology
    try:
        vllm_module = import_module("hyper_rl.rollout.vllm")

        vllm_module.resolve_vllm_rollout_topology = resolve_topology
    except Exception:  # pragma: no cover - optional import surface
        pass


def _install_ipc():
    # IPC publication assumes every trainer rank shares a device with one rollout
    # worker. Here only the rollout host's ranks do, so scope device ownership and
    # handle export to that host while every rank still joins the weight broadcast.
    ipc_module = import_module("hyper_rl.weight_sync.ipc")

    def device_order(physical_device_ids: list[Any]) -> tuple[Any, ...]:
        """Order the owner host devices by their visible IDs."""
        visible = tuple(
            value.strip()
            for value in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
            if value.strip()
        )
        owner_prefix = str(physical_device_ids[0]).rsplit("-", maxsplit=1)[0]
        owner_ids = [
            value for value in physical_device_ids
            if str(value).rsplit("-", maxsplit=1)[0] == owner_prefix
        ]
        by_id = {str(value).rsplit("-", maxsplit=1)[-1]: value for value in owner_ids}
        if (
            not visible
            or set(visible) != set(by_id)
            or len(by_id) != len(owner_ids)
            or len(by_id) != len(visible)
        ):
            raise RuntimeError(
                "IPC devices differ from ASCEND_RT_VISIBLE_DEVICES: "
                f"{visible}, {physical_device_ids}"
            )
        return tuple(by_id[value] for value in visible)

    def prepare(self, client: Any, destination_tp_size: int) -> ipc_module.IPCContext:
        """Resolve IPC ownership across all trainer ranks."""
        if destination_tp_size != self._tensor_parallel_size:
            raise ValueError("IPC destination size differs from rollout TP")
        endpoint = ipc_module.shared_endpoint(client)
        if self._context is not None:
            if endpoint != self._context.endpoint:
                raise RuntimeError("IPC rollout endpoint changed after transport initialization")
            return self._context
        # Load the Ascend extension only when the IPC transport is first used.
        engine = import_module("vllm_ascend.distributed.weight_transfer.npu_ipc_engine")
        device_id = engine.npu_generate_uuid()
        physical_ids = [None] * ipc_module.dist.get_world_size()
        ipc_module.dist.all_gather_object(physical_ids, device_id)
        ordered = device_order(physical_ids)
        worker_count = self._data_parallel_size * self._tensor_parallel_size
        workers = ipc_module.resolve_physical_worker_topology(
            ordered[:worker_count],
            data_parallel_size=self._data_parallel_size,
            tensor_parallel_size=self._tensor_parallel_size,
        )
        local_worker = next(
            (worker for worker in workers if worker.physical_device_id == device_id), None
        )
        self._context = ipc_module.IPCContext(endpoint, device_id, local_worker, workers)
        return self._context

    ipc_module.IPCWeightTransport._device_order = staticmethod(device_order)
    ipc_module.IPCWeightTransport.prepare = prepare

    # Trainer and rollout processes share the rollout host. Give the vLLM
    # server its own host-socket range so its HCCL setups cannot collide
    # with the trainer's process groups.
    try:
        vllm_module = import_module("hyper_rl.rollout.vllm")

        original_command = vllm_module.VLLMGenerationEngine._server_command

        def server_command(self, host: str, port: int) -> list[str]:
            """Apply launcher overrides to the server command."""
            command = original_command(self, host, port)
            # Upstream only disables FRACTAL_NZ for colocated rollout; direct
            # weight publication needs it disabled for disjoint deployment too.
            index = None
            for position, value in enumerate(command):
                if value == "--additional-config":
                    index = position + 1
            if index is not None:
                try:
                    additional = json.loads(command[index])
                except ValueError:
                    additional = {}
                additional.setdefault("weight_nz_mode", 0)
                command[index] = json.dumps(additional)
            else:
                command.extend(("--additional-config", json.dumps({"weight_nz_mode": 0})))
            # Crop checkpoints without Engram layers must not pass
            # --engram-config: vLLM rejects it for an empty n-gram layer set.
            try:
                rollout_config = Path(self._rollout_dir) / "config.json"
                if rollout_config.is_file():
                    model_config = json.loads(rollout_config.read_text(encoding="utf-8"))
                    text_config = model_config.get("text_config", {})
                    engram_layers = model_config.get(
                        "engram_layer_ids", text_config.get("engram_layer_ids", [])
                    )
                    if not engram_layers:
                        while "--engram-config" in command:
                            position = command.index("--engram-config")
                            del command[position:position + 2]
            except Exception:  # pragma: no cover - config surface may vary
                pass
            return command

        vllm_module.VLLMGenerationEngine._server_command = server_command

        original_environment = vllm_module.VLLMGenerationEngine._server_environment

        def server_environment(self, visible_devices: str) -> dict[str, str]:
            """Reserve a separate socket range for the server."""
            environment = original_environment(self, visible_devices)
            environment["HCCL_HOST_SOCKET_PORT_RANGE"] = os.environ.get(
                "HX_SERVER_HOST_SOCKET_PORT_RANGE", "62000-63999"
            )
            return environment

        vllm_module.VLLMGenerationEngine._server_environment = server_environment

        # Keep the vLLM server output in its own file: it otherwise lands in
        # the multi-GB node0.log together with 128 trainer ranks.
        original_launch_client = vllm_module.VLLMGenerationEngine._launch_client

        def launch_client(self, visible_devices: str, host: str, port: int) -> Any:
            """Capture server output separately when a run directory is available."""
            run_dir = os.environ.get("HYPER_RL_FAILURE_DIR")
            if not run_dir:
                return original_launch_client(self, visible_devices, host, port)
            log_path = Path(run_dir) / "vllm_server.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                connection = vllm_module.socket.create_connection((host, port), timeout=0.2)
            except OSError:
                pass
            else:
                connection.close()
                raise RuntimeError(
                    f"Configured vLLM endpoint is already in use before launch: {host}:{port}"
                )
            with open(log_path, "ab", buffering=0) as server_log:
                process = vllm_module.subprocess.Popen(  # pylint: disable=R1732
                    self._server_command(host, port),
                    env=self._server_environment(visible_devices),
                    shell=False,
                    start_new_session=True,
                    stdout=server_log,
                    stderr=vllm_module.subprocess.STDOUT,
                )
            client = vllm_module._VLLMHTTPClient(
                process,
                f"http://{host}:{port}",
                self._model.name,
                request_timeout=float(self._config.get("request_timeout", 600)),
                router_capture_spec=self._router_capture_spec,
            )
            try:
                client.wait_ready(float(self._config.get("startup_timeout", 300)))
                self._verify_worker_numerical_policies(client)
            except Exception:
                client.close()
                raise
            return client

        vllm_module.VLLMGenerationEngine._launch_client = launch_client
    except Exception:  # pragma: no cover - optional import surface
        pass


def _install_model_defaults():
    # Host Engram requires an explicit model_init_dtype in the build context,
    # but hyper_rl's model target never passes one. Default it to float32, which
    # the external Host state requires together with fp32 main parameters.
    # HX_FREEZE_PATTERNS (JSON list of FQN globs) additionally forwards a
    # freeze_config to the builder so hyper_parallel freezes matching subtrees
    # before planning/FSDP (used by the full-weight frozen-expert smoke).
    try:
        _auto_model = import_module("hyper_parallel.models").HyperAutoModelForCausalLM

        _freeze_patterns = json.loads(os.environ.get("HX_FREEZE_PATTERNS", "[]"))

        def _make_default_init(_orig):
            def _patched(cls, *args, **kwargs):
                kwargs.setdefault("model_init_dtype", os.environ.get("HX_MODEL_INIT_DTYPE", "float32"))
                if _freeze_patterns:
                    kwargs.setdefault("freeze_config", list(_freeze_patterns))
                return _orig(cls, *args, **kwargs)
            return _patched

        for _name in ("from_pretrained", "from_config"):
            for _owner in _auto_model.__mro__:
                if _name in _owner.__dict__:
                    _original = _owner.__dict__[_name].__func__
                    setattr(_owner, _name, classmethod(_make_default_init(_original)))
                    break
    except Exception:  # pragma: no cover - optional import surface
        pass


def _install_host_optimizer():
    # --- Host Engram (engram_storage_backend=host) integration -------------
    # hyper_rl builds a dense AdamW over every model parameter and never calls
    # the external Host state hooks. Mirror hyper_parallel's own trainer:
    #   * optimizer = external.build_optimizer(excluded host params + SparseAdam)
    #   * step = prepare dense grads -> joint sparse/dense clip -> step
    #   * residency check tolerates CPU-resident Host table parameters.
    # Only activates when the model actually carries external Host state.
    try:
        _gmes = import_module("hyper_parallel.models.external_state").get_model_external_state
        optim = import_module("hyper_parallel.components.optim.mixed_precision_optimizer")
        _F16 = optim.Float16OptimizerWithFloat16Params
        _MPO = optim.MixedPrecisionOptimizer
        _SkipDTensorDispatch = import_module("hyper_parallel").SkipDTensorDispatch
        _opt_module = import_module("hyper_rl.workers.engine.optimizer")
        _res_module = import_module("hyper_rl.workers.engine.residency")

        _HOST_MODE = {"active": False}

        def _external_of(obj):
            """Resolve external Host state; hyper_rl passes workers, not models, to optimizer_step."""
            candidates = [obj]
            for attr in ("actor_model", "critic_model", "model"):
                candidate = getattr(obj, attr, None)
                if candidate is not None and candidate is not obj:
                    candidates.append(candidate)
            for candidate in candidates:
                state = _gmes(candidate)
                if state is not None:
                    return state
            for candidate in candidates:
                try:
                    for module in candidate.modules():
                        state = getattr(module, "_hp_external_state", None)
                        if state is not None:
                            return state
                except Exception:  # pragma: no cover - defensive scan
                    pass
            return None

        _original_build = _opt_module.build_role_optimizer

        def _build_role_optimizer(runtime_config, model):
            external = _external_of(model)
            if external is None:
                return _original_build(runtime_config, model)
            _HOST_MODE["active"] = True

            def wrap_dense(dense_raw):
                if getattr(runtime_config.optimizer, "fp32_main_params", False):
                    return _F16(dense_raw, model)
                return dense_raw

            optimizer = external.build_optimizer(runtime_config.optimizer, wrap_dense=wrap_dense)
            lr_scheduler = None
            if runtime_config.lr_scheduler is not None:
                lr_scheduler = runtime_config.lr_scheduler.build(
                    optimizer=optimizer,
                    train_iters=runtime_config.training.train_iters,
                ).get_lr_scheduler()
            return optimizer, lr_scheduler

        _opt_module.build_role_optimizer = _build_role_optimizer
        build_module.build_role_optimizer = _build_role_optimizer

        _original_step = _opt_module.optimizer_step

        def _optimizer_step(model, optimizer, max_grad_norm):
            external = _external_of(model)
            if external is not None:
                _HOST_MODE["active"] = True
            if external is None:
                return _original_step(model, optimizer, max_grad_norm)
            dense = getattr(optimizer, "dense", optimizer)
            if isinstance(dense, _MPO):
                dense.prepare_grads()
            # Joint sparse+dense norm and clipping; dense grads are already
            # token-normalized by hyper_rl's token-mean loss, so divisor=1.
            try:
                preparation = external.prepare_optimizer_step(
                    max_norm=max_grad_norm, gradient_divisor=1.0,
                )
            except RuntimeError as error:
                if "Non-finite" not in str(error):
                    raise
                # A numerically poisoned batch must not kill a long run. The
                # guard is collective-consistent (stage_check/all_reduce), so
                # every rank skips this optimizer step, drops all pending
                # gradients and returns to ACCUMULATING for the next batch.
                logging.getLogger("multinode_patch").warning(
                    "optimizer step skipped (non-finite gradients): %s", error,
                )
                try:
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    try:
                        dense.zero_grad(set_to_none=True)
                    except Exception:
                        pass
                return 0.0
            with _SkipDTensorDispatch():
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            norm = preparation.global_norm
            return float(norm.item()) if hasattr(norm, "item") else float(norm)

        _opt_module.optimizer_step = _optimizer_step
        try:
            _actor_module = import_module("hyper_rl.workers.actor")
            _critic_module = import_module("hyper_rl.workers.critic")
            _actor_module.optimizer_step = _optimizer_step
            _critic_module.optimizer_step = _optimizer_step
        except Exception:
            pass

        _original_validate = _res_module.TrainingResidency.validate_optimizer_device_residency

        def _validate_optimizer_device_residency(optimizer, device):
            try:
                return _original_validate(optimizer, device)
            except RuntimeError as exc:
                if _HOST_MODE["active"] and "on cpu" in str(exc):
                    return None
                raise

        _res_module.TrainingResidency.validate_optimizer_device_residency = staticmethod(
            _validate_optimizer_device_residency)
    except Exception:  # pragma: no cover - optional import surface
        pass


def _install_publication():
    # Optional: skip the post-update weight publication on the final step.
    # For max_steps=1 runs nothing consumes the new weights, and on node0 the
    # publication gather (18GB fused expert params) cannot fit next to the
    # awake vLLM weights. Enabled only via HX_SKIP_FINAL_PUBLISH=1.
    if os.environ.get("HX_SKIP_FINAL_PUBLISH") == "1":
        try:

            _co = import_module("hyper_rl.trainer.colocate_async")

            _log = logging.getLogger("multinode_patch")
            _original_publish_and_resume = _co.ColocateAsyncTrainer._publish_policy_and_resume

            def _publish_policy_and_resume(self):
                if self.state.global_step >= self.state.max_steps:
                    _log.warning(
                        "HX_SKIP_FINAL_PUBLISH: skipping final-step weight publication "
                        "(step=%s max_steps=%s)", self.state.global_step, self.state.max_steps)
                    return None
                return _original_publish_and_resume(self)

            _co.ColocateAsyncTrainer._publish_policy_and_resume = _publish_policy_and_resume
        except Exception:  # pragma: no cover - optional import surface
            pass

    # SyncTrainer path (what this project's GRPO runs actually use): log NPU
    # memory right before the publication push, and optionally skip it on the
    # final step (HX_SKIP_FINAL_PUBLISH=1; with max_steps reached nothing
    # consumes the new weights).
    def _dump_npu_memory_snapshot(npu) -> None:
        """Log the largest active allocations so publication ballast is visible."""

        _logger = logging.getLogger("multinode_patch")
        try:
            segs = npu.memory_snapshot()
        except Exception as exc:  # pragma: no cover - device surface
            _logger.warning("memory_snapshot unavailable: %s", exc)
            return
        shapes = collections.Counter()
        for seg in segs:
            for blk in seg.get("blocks", []):
                if "active" not in str(blk.get("state", "")):
                    continue
                size = int(blk.get("requested_size") or blk.get("size") or 0)
                if size <= 0:
                    continue
                shapes[round(size / 2**20, 1)] += size  # MiB-rounded bucket
        if not shapes:
            _logger.warning("memory_snapshot: no active blocks reported")
            return
        rows = sorted(shapes.items(), key=lambda kv: kv[1], reverse=True)[:15]
        summary = ", ".join(f"~{mib:.0f}MiB(x{int(total/2**20/mib) if mib else 0})"
                            for mib, total in rows)
        _logger.warning("memory_snapshot active top blocks: %s", summary)

    try:


        _sync = import_module("hyper_rl.trainer.sync")

        _log = logging.getLogger("multinode_patch")
        _skip_final_sync = os.environ.get("HX_SKIP_FINAL_PUBLISH") == "1"
        _original_train_step = _sync.SyncTrainer._train_step

        def _train_step(self, *args, **kwargs):
            publication = self.publication
            original_publish = publication.publish
            max_steps = getattr(getattr(self, "state", None), "max_steps", None)

            def publish(next_step):
                try:
                    npu = torch.npu  # pylint: disable=no-member
                    _log.warning(
                        "pre-publication NPU memory: allocated=%.2fGiB reserved=%.2fGiB "
                        "step=%s max_steps=%s",
                        npu.memory_allocated() / 2**30, npu.memory_reserved() / 2**30,
                        next_step, max_steps,
                    )
                    if os.environ.get("HX_MEM_SNAPSHOT") == "1":
                        _dump_npu_memory_snapshot(npu)
                except Exception:  # pragma: no cover - device surface
                    pass
                if _skip_final_sync and max_steps is not None and next_step >= max_steps:
                    _log.warning(
                        "HX_SKIP_FINAL_PUBLISH: skipping final-step weight publication (step=%s)",
                        next_step)
                    return None
                return original_publish(next_step)

            publication.publish = publish
            try:
                return _original_train_step(self, *args, **kwargs)
            finally:
                publication.publish = original_publish

        _sync.SyncTrainer._train_step = _train_step
    except Exception:  # pragma: no cover - optional import surface
        pass


def _install_startup_barrier():
    # The barrier must run right before initialize_distributed, after every
    # rank finished its (variable-latency) imports and device setup.
    try:
        original_setup_runtime = build_module._TrainerBuilder._setup_runtime

        def _setup_runtime(builder):
            _startup_barrier("hyperrl_setup_barrier")
            return original_setup_runtime(builder)

        build_module._TrainerBuilder._setup_runtime = _setup_runtime
    except Exception:  # pragma: no cover - optional import surface
        pass
