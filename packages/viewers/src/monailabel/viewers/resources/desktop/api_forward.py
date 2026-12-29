# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pass the viewer's loopback connections to the server's socket, byte for byte."""

import asyncio
import sys
from contextlib import suppress

BLOCK = 65536


async def exchange(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    server_reader: asyncio.StreamReader,
    server_writer: asyncio.StreamWriter,
) -> None:
    """Copy both ways until the server side ends; the caller closes both."""

    async def send() -> None:
        try:
            while data := await client_reader.read(BLOCK):
                server_writer.write(data)
                await server_writer.drain()
            # A viewer that has finished sending still receives its response.
            if server_writer.can_write_eof():
                server_writer.write_eof()
        except OSError:
            server_writer.transport.abort()

    sending = asyncio.ensure_future(send())
    try:
        while data := await server_reader.read(BLOCK):
            client_writer.write(data)
            await client_writer.drain()
    finally:
        sending.cancel()


async def forward(port: int, path: str) -> None:
    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        server_writer = None
        try:
            server_reader, server_writer = await asyncio.open_unix_connection(path)
            await exchange(reader, writer, server_reader, server_writer)
        except OSError:
            # The viewer sees a closed connection and reports it like any network error.
            pass
        finally:
            writer.close()
            if server_writer is not None:
                server_writer.close()

    servers = [await asyncio.start_server(serve, "127.0.0.1", port)]
    # A name such as localhost can resolve to the IPv6 loopback address first.
    with suppress(OSError):
        servers.append(await asyncio.start_server(serve, "::1", port))
    await asyncio.gather(*(server.serve_forever() for server in servers))


if __name__ == "__main__":
    asyncio.run(forward(int(sys.argv[1]), sys.argv[2]))
