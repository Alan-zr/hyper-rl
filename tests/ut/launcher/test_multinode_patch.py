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
"""Test runtime adapters against isolated trainer, transport and model implementations."""
import os
import runpy
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch


@dataclass
class Topology:
    """Minimal resolved topology for ownership checks."""

    server_owner: bool = False


class TestAdapters(TestCase):
    """Install hooks on fresh module doubles so other trainers remain unaffected."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        env = patch.dict(os.environ, {
            "HX_MULTINODE": "1", "HX_SKIP_FINAL_PUBLISH": "1", "HX_MEM_SNAPSHOT": "1",
            "HX_BARRIER_TOKEN": "run", "HX_BARRIER_DIR": str(self.root),
            "RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "2",
            "ASCEND_RT_VISIBLE_DEVICES": "1,0", "HX_FREEZE_PATTERNS": '["experts.*"]',
        })
        env.start()
        self.addCleanup(env.stop)
        self.validation = MagicMock()
        self.validation.model_parallel_size.return_value = 1
        self.validation.required_mapping.side_effect = lambda obj, key: obj[key]
        self.validation.optional_mapping.side_effect = lambda obj, key: obj.get(key, {})
        self.topology = MagicMock()
        self.topology.resolve_vllm_rollout_topology.return_value = Topology()
        self.topology.model_parallel_size.return_value = 1
        self.topology._device_ids.side_effect = lambda devices, field: tuple(devices.split(","))
        self.build = MagicMock()
        self.ipc = MagicMock()
        self.ipc.IPCWeightTransport = type("Transport", (), {"_device_order": Mock(), "prepare": Mock()})
        self.server = MagicMock()
        self.server.VLLMGenerationEngine = type("Engine", (), {
            "_verify_worker_numerical_policies": Mock(),
            "_server_command": Mock(return_value=["serve", "--engram-config", "cfg"]),
            "_server_environment": Mock(return_value={}), "_launch_client": Mock(return_value="client"),
        })
        self.sync = MagicMock()
        self.sync.SyncTrainer._train_step.side_effect = lambda trainer, step: trainer.publication.publish(step)
        self.external = MagicMock()
        self.optim = MagicMock()
        self.optim.build_role_optimizer.return_value = "standard"
        self.optim.optimizer_step.return_value = 2.0
        self.model = type("Model", (), {"from_config": classmethod(lambda cls, **kwargs: kwargs)})
        self.torch = MagicMock()
        self.torch.distributed.is_initialized.return_value = False
        self.torch.npu.memory_snapshot.return_value = [{"blocks": [{"state": "active", "size": 2 ** 20}]}]
        self.modules = {
            "hyper_rl.rollout.vllm": self.server, "hyper_rl.weight_sync.ipc": self.ipc,
            "hyper_rl.trainer.sync": self.sync, "hyper_rl.workers.engine.optimizer": self.optim,
            "hyper_parallel.models.external_state": self.external,
            "hyper_parallel.models": SimpleNamespace(HyperAutoModelForCausalLM=self.model),
            "hyper_parallel": SimpleNamespace(SkipDTensorDispatch=nullcontext),
            "hyper_parallel.components.optim.mixed_precision_optimizer": SimpleNamespace(
                MixedPrecisionOptimizer=Mock, Float16OptimizerWithFloat16Params=Mock),
            "vllm_ascend.distributed.weight_transfer.npu_ipc_engine": SimpleNamespace(npu_generate_uuid=lambda: "a-1"),
        }
        spec = find_spec("hyper_rl.launcher.multinode_patch")
        self.adapter = module_from_spec(spec)
        with patch.dict(sys.modules, {
            "torch": self.torch, "torch.distributed": self.torch.distributed,
            "hyper_rl.config": SimpleNamespace(validate=self.validation), "hyper_rl.config.validate": self.validation,
            "hyper_rl.rollout": SimpleNamespace(topology=self.topology), "hyper_rl.rollout.topology": self.topology,
            "hyper_rl.trainer": SimpleNamespace(build=self.build), "hyper_rl.trainer.build": self.build,
        }):
            spec.loader.exec_module(self.adapter)
        self.adapter.import_module = lambda name: self.modules.setdefault(name, MagicMock())
        self.adapter.install()

    def test_shared(self):
        """Check local cardinality and shared endpoints independently."""
        validate = self.build._validate_shared_vllm_metadata
        valid = (2, "server", 80, "0,1")
        for mode in ("colocated", "disjoint", "cluster"):
            validate([valid, valid], mode, 4, 2)
            with self.assertRaisesRegex(ValueError, "endpoint"):
                validate([valid, (2, "other", 80, "0,1")], mode, 4, 2)
        for mode in ("colocated", "disjoint"):
            with self.assertRaisesRegex(ValueError, "unique"):
                validate([(2, "server", 80, "1,1")], mode, 4, 2)
        with self.assertRaisesRegex(ValueError, "physical NPU"):
            validate([valid, (2, "server", 80, "1,0")], "colocated", 4, 2)
        with self.assertRaisesRegex(ValueError, "empty"):
            validate([], "cluster", 4, 2)

    def test_topology(self):
        """Only rank zero owns an internal server, and external servers have no trainer owner."""
        resolve = self.topology.resolve_vllm_rollout_topology
        self.assertTrue(resolve({}, {"RANK": "0"}).server_owner)
        self.assertFalse(resolve({}, {"RANK": "2"}).server_owner)
        self.assertFalse(resolve({"deployment": "cluster"}, {"RANK": "0"}).server_owner)
        visible = self.topology._visible_rollout_devices
        self.assertEqual(visible({}, {}, "colocated", (1, 1), 2), ("0",))
        with self.assertRaisesRegex(ValueError, "visible_devices"):
            visible({"visible_devices": "1"}, {}, "colocated", (1, 1), 2)
        validate = self.validation._validate_colocated_vllm
        validate({}, {}, 4, 2, 1)
        for world, size in [(1, 1), (4, 3), (3, 1)]:
            with self.assertRaises(ValueError):
                validate({}, {}, world, size, 1)
        with self.assertRaisesRegex(ValueError, "reshard"):
            validate({}, {"reshard_after_forward": False}, 4, 1, 1)

    def test_model_scope(self):
        """Keep the algorithm and expert load balancing restrictions."""
        model = SimpleNamespace(family="deepseek_v41")
        config = {"train": {"accelerator": {}}, "algorithm": {"name": "grpo"},
                  "rollout": {"engine": "vllm", "vllm": {"deployment": "cluster"}}}
        self.validation._validate_model_scope(config, model)
        self.validation._validate_moe_parallelism.assert_called_once()
        config["rollout"]["vllm"]["enable_eplb"] = True
        with self.assertRaisesRegex(ValueError, "enable_eplb"):
            self.validation._validate_model_scope(config, model)
        config["algorithm"]["name"] = "ppo"
        with self.assertRaisesRegex(ValueError, "GRPO"):
            self.validation._validate_model_scope(config, model)
        self.assertEqual(self.model.from_config()["freeze_config"], ["experts.*"])

    def test_ipc(self):
        """Select only workers on the first host and reuse a stable endpoint."""
        transport = self.ipc.IPCWeightTransport()
        transport._context = None
        transport._tensor_parallel_size = 2
        transport._data_parallel_size = 1
        self.ipc.dist.get_world_size.return_value = 4
        self.ipc.dist.all_gather_object.side_effect = lambda ids, value: ids.__setitem__(
            slice(None), ["a-0", value, "b-0", "b-1"])
        self.ipc.shared_endpoint.return_value = "url"
        self.ipc.IPCContext.return_value = SimpleNamespace(endpoint="url")
        context = transport.prepare(None, 2)
        self.assertEqual(self.ipc.resolve_physical_worker_topology.call_args.args[0], ("a-1", "a-0"))
        self.assertIs(transport.prepare(None, 2), context)
        self.ipc.dist.all_gather_object.assert_called_once()
        with self.assertRaisesRegex(ValueError, "destination"):
            transport.prepare(None, 1)
        with self.assertRaisesRegex(RuntimeError, "IPC devices"):
            transport._device_order(["a-0", "b-1"])

    def test_server(self):
        """Drop empty Engram configuration and isolate server networking and logs."""
        engine = self.server.VLLMGenerationEngine()
        engine._rollout_dir = self.root
        engine._config = {}
        engine._model = SimpleNamespace(name="test")
        engine._router_capture_spec = None
        (self.root / "config.json").write_text("{}", encoding="utf8")
        self.server.socket.create_connection.side_effect = OSError
        with patch.dict(os.environ, {"HYPER_RL_FAILURE_DIR": str(self.root)}):
            client = engine._launch_client("0", "host", 80)
        call = self.server.subprocess.Popen.call_args
        self.assertNotIn("--engram-config", call.args[0])
        self.assertIn("--additional-config", call.args[0])
        self.assertIn("HCCL_HOST_SOCKET_PORT_RANGE", call.kwargs["env"])
        engine._verify_worker_numerical_policies.assert_called_once_with(client)

    def test_publication(self):
        """Restore publication after each step, including exceptions."""
        publish = Mock(return_value="sent")
        trainer = SimpleNamespace(publication=SimpleNamespace(publish=publish), state=SimpleNamespace(max_steps=2))
        step = self.sync.SyncTrainer._train_step
        self.assertEqual(step(trainer, 1), "sent")
        self.assertIsNone(step(trainer, 2))
        publish.assert_called_once_with(1)
        publish.side_effect = RuntimeError("transfer")
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            step(trainer, 1)
        self.assertIs(trainer.publication.publish, publish)

    def test_optimizer(self):
        """Step finite gradients once, then clear a rejected batch without stepping."""
        external = self.external.get_model_external_state.return_value
        external.prepare_optimizer_step.return_value.global_norm = 3.0
        config = SimpleNamespace(optimizer=SimpleNamespace(fp32_main_params=False), lr_scheduler=None)
        model = SimpleNamespace()
        optimizer, scheduler = self.optim.build_role_optimizer(config, model)
        self.assertIsNone(scheduler)
        self.assertEqual(self.optim.optimizer_step(model, optimizer, 1), 3.0)
        external.prepare_optimizer_step.side_effect = RuntimeError("Non-finite norm")
        self.assertEqual(self.optim.optimizer_step(model, optimizer, 1), 0.0)
        optimizer.step.assert_called_once()
        self.assertEqual(optimizer.zero_grad.call_count, 2)

    def test_barrier(self):
        """Use the current run token and reject a missing peer."""
        self.adapter._startup_barrier("test")
        self.assertTrue((self.root / "run" / "test_rank0").is_file())
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}), self.assertRaisesRegex(RuntimeError, "world=2"):
            self.adapter._startup_barrier("test", timeout_s=0)

    def test_default_publication(self):
        """Without the opt-in skip flag even the last step must publish."""
        sync = MagicMock()
        sync.SyncTrainer._train_step.side_effect = lambda trainer: trainer.publication.publish(1)
        self.modules["hyper_rl.trainer.sync"] = sync
        with patch.dict(os.environ, {"HX_SKIP_FINAL_PUBLISH": "0"}):
            self.adapter._install_publication()
        trainer = SimpleNamespace(publication=Mock(), state=SimpleNamespace(max_steps=1))
        sync.SyncTrainer._train_step(trainer)
        trainer.publication.publish.assert_called_once_with(1)

    def test_entry(self):
        """Apply the adapters before invoking the standard CLI."""
        calls = []
        with patch.dict(sys.modules, {
            "hyper_rl.launcher.multinode_patch": SimpleNamespace(install=lambda: calls.append("install")),
            "hyper_rl.cli": SimpleNamespace(main=lambda: calls.append("main")),
        }):
            runpy.run_module("hyper_rl.launcher.multinode_entry", run_name="__main__")
        self.assertEqual(calls, ["install", "main"])

    def test_ordinary_model(self):
        """Leave optimizer construction and stepping to the standard worker without host state."""
        self.external.get_model_external_state.return_value = None
        model = SimpleNamespace()
        self.assertEqual(self.optim.build_role_optimizer(None, model), "standard")
        self.assertEqual(self.optim.optimizer_step(model, None, 1), 2.0)
