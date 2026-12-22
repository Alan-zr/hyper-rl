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
"""Test bidirectional relay forwarding without binding a socket."""
import asyncio
import sys
from unittest import TestCase
from unittest.mock import AsyncMock, MagicMock, patch

from hyper_rl.launcher import tcp_proxy


class TestProxy(TestCase):
    """Verify data transfer and connection cleanup."""

    def test_forward(self):
        """Forward both byte streams until EOF."""
        client = MagicMock(read=AsyncMock(side_effect=[b"request", b""]))
        remote = MagicMock(read=AsyncMock(side_effect=[b"reply", b""]))
        source = MagicMock(drain=AsyncMock())
        target = MagicMock(drain=AsyncMock())
        with patch.object(asyncio, "open_connection", return_value=(remote, target)):
            asyncio.run(tcp_proxy._handle(client, source, "host", 80))
        target.write.assert_called_once_with(b"request")
        source.write.assert_called_once_with(b"reply")
        source.close.assert_called_once()
        target.close.assert_called_once()

    def test_failed_connection(self):
        """Release the incoming connection on a refused target."""
        writer = MagicMock()
        with patch.object(asyncio, "open_connection", side_effect=OSError):
            asyncio.run(tcp_proxy._handle(None, writer, "host", 80))
        writer.close.assert_called_once()

    def test_main(self):
        """Use the specified listener address and serve until shutdown."""
        server = MagicMock(serve_forever=AsyncMock())
        with patch.object(sys, "argv", ["proxy", "--listen", "local:10", "--target", "host:20"]), \
                patch.object(asyncio, "start_server", return_value=server) as start:
            tcp_proxy.main()
        self.assertEqual(start.call_args.kwargs["port"], 10)
        server.serve_forever.assert_awaited_once()
