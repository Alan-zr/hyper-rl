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
"""Exercise launcher placement, process lifetime and log forwarding without Ray."""
import subprocess
import sys
from contextlib import ExitStack
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch


class TestLauncher(TestCase):
    """Run Ray tasks locally with isolated environment and process handles."""

    def setUp(self):
        self.ray = MagicMock()
        self.ray.remote.side_effect = lambda **kwargs: lambda fn: fn
        spec = find_spec("hyper_rl.launcher.launch_multinode")
        self.launcher = module_from_spec(spec)
        with patch.dict(sys.modules, {"ray": self.ray}):
            spec.loader.exec_module(self.launcher)
        self.ray.nodes.return_value = [
            {"Alive": False},
            {"Alive": True, "NodeID": "worker", "Resources": {"rl_node_0": 1}},
        ]
        self.ray.get_runtime_context.return_value.get_node_id.return_value = "worker"
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))

    def test_relay_cleanup_and_exit_status(self):
        """Return torchrun failures and terminate even a stuck relay."""
        with patch.object(subprocess, "run") as run, patch.object(subprocess, "Popen") as start:
            run.return_value.stdout = "eth0: flags\n    inet eth0: address"
            run.return_value.returncode = 7
            relay = start.return_value.__enter__.return_value
            relay.wait.side_effect = subprocess.TimeoutExpired("proxy", 10)
            for rank in (0, 1):
                result = self.launcher.run_node(
                    rank, self.root, self.root, "master", 2, "config", [], nproc=2,
                    device_base=4, extra_env={"HX_EXTRA": "yes"},
                )
                self.assertEqual(result, 7)
                env = run.call_args.kwargs["env"]
                self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
                self.assertEqual(env["HX_EXTRA"], "yes")
                self.assertIn("master:18501", start.call_args.args[0])
                self.assertIn(f"--train.checkpoint.output_dir={self.root / 'checkpoints'}", run.call_args.args[0])
            self.assertEqual(relay.terminate.call_count, 2)
            self.assertEqual(relay.kill.call_count, 2)

    def test_direct_and_misplaced(self):
        """Preserve an explicit checkpoint path and reject an unexpected worker."""
        with patch.object(subprocess, "run") as run, patch.object(subprocess, "Popen") as start:
            run.return_value.stdout = ""
            run.return_value.returncode = 0
            args = (0, self.root, self.root, "master", 1, "config", ["--train.checkpoint.output_dir=out"])
            self.assertEqual(self.launcher.run_node(*args, use_relay=False), 0)
            self.assertEqual(run.call_args.args[0][-1], "--train.checkpoint.output_dir=out")
            self.ray.get_runtime_context.return_value.get_node_id.return_value = "other"
            self.assertEqual(self.launcher.run_node(*args), 91)
            start.assert_not_called()
            self.assertIn("tcp_proxy", self.launcher.cleanup_node())

    def test_dispatch(self):
        """Check placement, submit a job and propagate failed ranks."""
        argv = ["launch", "--config", "config", "--nodes", "1", "--workdir", str(self.root),
                "--master-addr", "master", "--run-id", "test"]
        self.ray.wait.return_value = (["done"], [])
        self.ray.get.return_value = [1]
        with patch.object(sys, "argv", argv), patch.object(self.launcher, "cleanup_node"), \
                patch.object(self.launcher, "run_node") as task:
            self.assertEqual(self.launcher.main(), 1)
            task.options.assert_called_once_with(resources={"rl_node_0": 1})
            argv.append("--check")
            self.assertEqual(self.launcher.main(), 0)
            self.ray.nodes.return_value = []
            self.assertEqual(self.launcher.main(), 2)

    def test_drain(self):
        """Only emit bytes appended since the last read."""
        path = self.root / "node.log"
        self.assertEqual(self.launcher._drain(path, 0), 0)
        path.write_bytes(b"abcdef")
        with patch.object(sys, "stdout") as output:
            self.assertEqual(self.launcher._drain(path, 3), 6)
            output.write.assert_called_once_with("def")
