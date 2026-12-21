"""Minimal loopback TCP forwarder used to reach the single vLLM server from peers.

Run as ``python -m hyper_rl.launcher.tcp_proxy --listen HOST:PORT --target HOST:PORT``.
The launcher starts one instance per node in relay topologies: the coordinator
listens on its routable address and forwards to the server's loopback port,
while every other node listens on loopback and forwards to the coordinator.
"""
from __future__ import annotations

import argparse
import asyncio


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(1 << 16)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def _handle(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter,
                  target_host: str, target_port: int) -> None:
    try:
        remote_reader, remote_writer = await asyncio.open_connection(target_host, target_port)
    except OSError:
        client_writer.close()
        return
    await asyncio.gather(
        _pump(client_reader, remote_writer),
        _pump(remote_reader, client_writer),
        return_exceptions=True,
    )


async def _serve(listen_host: str, listen_port: int, target_host: str, target_port: int) -> None:
    server = await asyncio.start_server(
        lambda r, w: _handle(r, w, target_host, target_port),
        host=listen_host, port=listen_port, reuse_address=True, backlog=512,
    )
    print(f"proxy {listen_host}:{listen_port} -> {target_host}:{target_port}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    listen_host, listen_port = args.listen.rsplit(":", 1)
    target_host, target_port = args.target.rsplit(":", 1)
    asyncio.run(_serve(listen_host, int(listen_port), target_host, int(target_port)))


if __name__ == "__main__":
    main()
