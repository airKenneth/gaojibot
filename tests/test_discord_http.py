from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from tests.async_helpers import wait_until
from tests.fake_discord import BOT, FakeDiscord, message
from src.discord_api import DiscordAPIError, RestClient, Upload


class DiscordRestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = await FakeDiscord().__aenter__()
        self.client = RestClient(self.fake.token, base_url=self.fake.base_url)

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.fake.__aexit__()

    async def test_startup_snapshot_and_basic_routes(self):
        self.assertEqual((await self.client.current_user()).id, "TEST_BOT")
        guilds = await self.client.guilds()
        guild = await self.client.guild(guilds[0].id)
        self.assertEqual(guild.name, "TEST_GUILD_NAME")
        self.assertEqual(guild.owner_id, "TEST_OWNER")
        self.assertEqual(guild.roles[0].permissions, 8)
        self.assertEqual(guild.roles[0].bot_id, "TEST_BOT")
        self.assertEqual(guild.channels[0].type, 0)
        await self.client.trigger_typing("TEST_CHANNEL")
        await self.client.delete_message("TEST_CHANNEL", "TEST_MESSAGE")
        self.assertEqual(await self.client.download_attachment(self.fake.origin + "/attachment"), b"TEST_ATTACHMENT_DATA")
        self.assertIsNone(self.fake.download_auth)
        self.assertEqual(self.fake.requests[-2]["path"], "/channels/TEST_CHANNEL/typing")
        self.assertEqual(self.fake.requests[-1]["method"], "DELETE")

    async def test_guild_list_rejects_non_array_json(self):
        with patch.object(self.client, "_request", return_value=None), \
                self.assertRaisesRegex(ValueError, "Discord /users/@me/guilds returned an invalid JSON array"):
            await self.client.guilds()

    async def test_guild_list_pagination(self):
        page = [{"id": f"TEST_GUILD_{i}", "name": "TEST_GUILD_NAME"} for i in range(200)]
        self.fake.responses[("GET", "/users/@me/guilds")].extend([
            (200, page, {}), (200, [{"id": "TEST_LAST", "name": "TEST_NAME"}], {}),
        ])
        result = await self.client.guilds()
        self.assertEqual(len(result), 201)
        self.assertEqual(self.fake.requests[1]["query"], {"limit": "200", "after": "TEST_GUILD_199"})

    async def test_nonce_reply_and_allowed_mentions(self):
        allowed = {"parse": [], "users": ["TEST_USER"], "replied_user": True}
        result = await self.client.create_message("TEST_CHANNEL", "TEST_BODY", nonce="TEST_ROW.0",
                                                  allowed_mentions=allowed, reply_to="TEST_QUOTED")
        payload = self.fake.requests[-1]["payload"]
        self.assertEqual(result.content, "TEST_BODY")
        self.assertEqual(payload, {"content": "TEST_BODY", "nonce": "TEST_ROW.0", "enforce_nonce": True,
                                   "allowed_mentions": allowed,
                                   "message_reference": {"message_id": "TEST_QUOTED", "fail_if_not_exists": False}})

    async def test_multipart_attachments_and_retry_keep_same_nonce_and_bytes(self):
        path = "/channels/TEST_CHANNEL/messages"
        self.fake.responses[("POST", path)].append((429, {"retry_after": 0.01, "global": False}, {}))
        await self.client.create_message("TEST_CHANNEL", "TEST_BODY", nonce="TEST_ROW.1", allowed_mentions={"parse": []},
                                         attachments=(Upload("TEST_IMAGE.png", b"TEST_IMAGE", "image/png", "TEST_ALT"),
                                                      Upload("TEST_FILE.txt", b"TEST_FILE")))
        first, second = self.fake.requests
        self.assertEqual(first["payload"], second["payload"])
        self.assertEqual(first["files"], second["files"])
        self.assertEqual(second["payload"]["attachments"], [
            {"id": 0, "filename": "TEST_IMAGE.png", "description": "TEST_ALT"},
            {"id": 1, "filename": "TEST_FILE.txt"},
        ])
        self.assertEqual(second["files"]["files[0]"], ("TEST_IMAGE.png", "image/png", b"TEST_IMAGE"))
        self.assertEqual(second["files"]["files[1]"][2], b"TEST_FILE")

    async def test_429_retry_after(self):
        self.fake.responses[("GET", "/users/@me")].append((429, {"retry_after": 0.06, "global": False}, {}))
        self.assertEqual((await self.client.current_user()).id, BOT["id"])
        self.assertGreaterEqual(self.fake.requests[1]["at"] - self.fake.requests[0]["at"], 0.05)

    async def test_exhausted_bucket_waits_and_major_channels_are_independent(self):
        path = "/channels/TEST_CHANNEL/messages"
        self.fake.responses[("POST", path)].append((200, message(), {
            "X-RateLimit-Bucket": "TEST_BUCKET", "X-RateLimit-Remaining": "0", "X-RateLimit-Reset-After": "0.08",
        }))
        async def send(channel):
            return await self.client.create_message(channel, "TEST", nonce="TEST_ROW.0", allowed_mentions={"parse": []})

        clock = [100.0]
        sleep_started, release_sleep, other_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
        sleep_delays = []
        same_task = None
        original_sleep = asyncio.sleep
        original_request = self.client._client.request

        async def controlled_sleep(delay):
            if asyncio.current_task() is same_task:
                sleep_delays.append(delay)
                sleep_started.set()
                await release_sleep.wait()
            else:
                await original_sleep(delay)

        async def observe_request(method, url, **kwargs):
            if url.endswith("/channels/TEST_OTHER_CHANNEL/messages"):
                other_started.set()
            return await original_request(method, url, **kwargs)

        with patch("src.discord_api.http.time", SimpleNamespace(monotonic=lambda: clock[0])), \
                patch("src.discord_api.http.asyncio.sleep", new=controlled_sleep), \
                patch.object(self.client._client, "request", new=observe_request):
            await send("TEST_CHANNEL")
            same_task = asyncio.create_task(send("TEST_CHANNEL"), name="same-channel-retry")
            await asyncio.wait_for(sleep_started.wait(), timeout=1)
            other_task = asyncio.create_task(send("TEST_OTHER_CHANNEL"), name="other-major-channel")
            try:
                await asyncio.wait_for(other_started.wait(), timeout=1)
                self.assertFalse(same_task.done())
                await wait_until(lambda: any(request["path"].endswith("TEST_OTHER_CHANNEL/messages")
                                             for request in self.fake.requests), timeout=1)
            finally:
                clock[0] = 101.0
                release_sleep.set()
            await asyncio.gather(same_task, other_task)

        paths = [request["path"] for request in self.fake.requests]
        self.assertEqual(paths, [path, "/channels/TEST_OTHER_CHANNEL/messages", path])
        self.assertEqual(len(sleep_delays), 1)
        self.assertAlmostEqual(sleep_delays[0], 0.08)

    async def test_routes_sharing_bucket_and_concurrent_callers_wait(self):
        headers = {"X-RateLimit-Bucket": "TEST_SHARED", "X-RateLimit-Remaining": "1", "X-RateLimit-Reset-After": "0.08"}
        for method in ("GET", "POST"):
            self.fake.responses[(method, "/users/@me")].append((200, BOT, headers))
        # Discover Discord's bucket identity on two route keys.
        await self.client.current_user()
        await self.client._request("POST", "/users/@me", "/users/@me")
        self.fake.responses[("GET", "/users/@me")].append((200, BOT, {**headers, "X-RateLimit-Remaining": "0"}))
        await self.client.current_user()
        await asyncio.gather(self.client.current_user(), self.client._request("POST", "/users/@me", "/users/@me"))
        exhausted = self.fake.requests[2]["at"]
        self.assertTrue(all(request["at"] - exhausted >= 0.07 for request in self.fake.requests[3:]))

    async def test_global_429_blocks_other_routes(self):
        self.fake.responses[("GET", "/users/@me")].append((429, {"retry_after": 0.15, "global": True}, {}))
        task = asyncio.create_task(self.client.current_user())
        try:
            # Wait until the client has consumed the 429 before starting another route.
            await wait_until(lambda: self.client._global_until, timeout=2, interval=.001)
            await self.client.trigger_typing("TEST_CHANNEL")
            await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        first = self.fake.requests[0]["at"]
        self.assertTrue(all(request["at"] - first >= 0.14 for request in self.fake.requests[1:]))

    async def test_errors_keep_status_code_and_do_not_leak_body(self):
        self.fake.responses[("DELETE", "/channels/TEST_CHANNEL/messages/TEST_MESSAGE")].append(
            (403, {"code": 50013, "message": "TEST_PRIVATE_REMOTE_BODY"}, {}))
        with self.assertRaises(DiscordAPIError) as caught:
            await self.client.delete_message("TEST_CHANNEL", "TEST_MESSAGE")
        self.assertEqual((caught.exception.status, caught.exception.code), (403, 50013))
        self.assertNotIn("TEST_PRIVATE", str(caught.exception))
        bad = RestClient("TEST_BAD_TOKEN", base_url=self.fake.base_url)
        try:
            with self.assertRaises(DiscordAPIError) as auth:
                await bad.current_user()
            self.assertEqual(auth.exception.status, 401)
        finally:
            await bad.aclose()

    async def test_lost_send_is_not_replayed(self):
        self.fake.drop_response = True
        with self.assertRaises(httpx.TransportError):
            await self.client.create_message("TEST_CHANNEL", "TEST_BODY", nonce="TEST_ROW.0", allowed_mentions={"parse": []})
        self.assertEqual(len(self.fake.requests), 1)
