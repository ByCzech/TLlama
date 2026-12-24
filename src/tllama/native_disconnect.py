"""Keep worker cancellation active after a non-streaming client disconnect."""

import asyncio

import anyio
from starlette.requests import ClientDisconnect

from tllama.residency import _settle_owned


async def inference_until_disconnect(http_request, inference):
    async def disconnected():
        while (await http_request.receive())['type'] != 'http.disconnect':
            pass

    scope = anyio.CancelScope()

    async def owned_work():
        # Keep the owner's stop intent active at transport checkpoints even
        # if an inner AnyIO/HTTPX operation consumes one cancellation.
        with scope:
            return await inference()
        raise asyncio.CancelledError

    work = asyncio.create_task(owned_work())
    watcher = asyncio.create_task(disconnected())

    async def cleanup():
        scope.cancel()
        if not watcher.done():
            watcher.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)

    try:
        done, _ = await asyncio.wait((work, watcher), return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            return await work
        await watcher
        raise ClientDisconnect()
    finally:
        await _settle_owned(asyncio.create_task(cleanup()))
