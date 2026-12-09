"""Discord REST v10, with shared route buckets and explicit 429 retries only."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import json
import time
from typing import Any

import httpx

from .errors import DiscordAPIError
from .events import Guild, GuildSummary, Message, User, parse_channel, parse_guild, parse_message, parse_user


# Bound stalled HTTP transport phases independently of operation deadlines.
DISCORD_HTTP_TRANSPORT_TIMEOUT_SECONDS = 30
# Bound complete HTTP exchanges, including response-body transfer.
DISCORD_HTTP_EXCHANGE_DEADLINE_SECONDS = 30


def _json_array(value: Any, route: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"Discord {route} returned an invalid JSON array")
    return value


def _json_object(value: Any, route: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Discord {route} returned an invalid JSON object")
    return value


@dataclass(frozen=True)
class Upload:
    filename: str
    data: bytes = field(repr=False)
    content_type: str = "application/octet-stream"
    description: str | None = None


@dataclass
class _Bucket:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    remaining: int | None = None
    reset_at: float = 0


class RestClient:
    def __init__(self, token: str, *, base_url: str = "https://discord.com/api/v10"):
        self._token = token
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=DISCORD_HTTP_TRANSPORT_TIMEOUT_SECONDS
        )
        self._routes: dict[tuple[str, str], _Bucket] = {}
        self._buckets: dict[tuple[str, str], _Bucket] = {}
        self._global_until = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, method: str, path: str, route: str, major: str = "", *,
                       payload: dict | None = None, uploads: tuple[Upload, ...] = (),
                       params: dict | None = None):
        key = (method + " " + route, major)
        while True:
            bucket = self._routes.setdefault(key, _Bucket())
            async with bucket.lock:
                if self._routes[key] is not bucket:
                    continue
                while True:
                    until = max(self._global_until, bucket.reset_at if bucket.remaining == 0 else 0)
                    delay = until - time.monotonic()
                    if delay <= 0:
                        break
                    await asyncio.sleep(delay)
                options = {"json": payload} if payload is not None else {}
                if uploads:
                    options = {"files": [
                        ("payload_json", (None, json.dumps(payload), "application/json")),
                        *((f"files[{i}]", (upload.filename, upload.data, upload.content_type))
                          for i, upload in enumerate(uploads)),
                    ]}
                # A total deadline, not just httpx's per-read idle timeout.
                async with asyncio.timeout(DISCORD_HTTP_EXCHANGE_DEADLINE_SECONDS):
                    response = await self._client.request(
                        method, self.base_url + path, params=params,
                        headers={"Authorization": "Bot " + self._token}, **options,
                    )
                headers = response.headers
                if "X-RateLimit-Bucket" in headers:
                    identity = (headers["X-RateLimit-Bucket"], major)
                    shared = self._buckets.setdefault(identity, bucket)
                    self._routes[key] = shared
                else:
                    shared = bucket
                if "X-RateLimit-Remaining" in headers:
                    shared.remaining = int(headers["X-RateLimit-Remaining"])
                if "X-RateLimit-Reset-After" in headers:
                    shared.reset_at = time.monotonic() + float(headers["X-RateLimit-Reset-After"])
                if response.status_code == 429:
                    data = response.json()
                    until = time.monotonic() + data["retry_after"]
                    if data.get("global", False):
                        self._global_until = max(self._global_until, until)
                    else:
                        shared.remaining = 0
                        shared.reset_at = max(shared.reset_at, until)
                    continue
                if not 200 <= response.status_code < 300:
                    code = None
                    if response.headers.get("Content-Type", "").startswith("application/json"):
                        code = response.json().get("code")
                    raise DiscordAPIError(response.status_code, code, key[0])
                return response.json() if response.content else None

    async def current_user(self) -> User:
        """Call before starting the gateway: a rejected token must stop startup."""
        route = "/users/@me"
        result = await self._request("GET", route, route)
        return parse_user(_json_object(result, route))

    async def guilds(self) -> tuple[GuildSummary, ...]:
        result = []
        after = None
        while True:
            params = {"limit": 200}
            if after is not None:
                params["after"] = after
            page = _json_array(await self._request(
                "GET", "/users/@me/guilds", "/users/@me/guilds", params=params
            ), "/users/@me/guilds")
            result.extend(GuildSummary(item["id"], item["name"]) for item in page)
            if len(page) < 200:
                return tuple(result)
            after = page[-1]["id"]

    async def guild(self, guild_id: str) -> Guild:
        """A startup snapshot, including roles and channels (also after Resume)."""
        route = "/guilds/{guild_id}"
        guild_data = await self._request("GET", f"/guilds/{guild_id}", route, guild_id)
        guild = parse_guild(_json_object(guild_data, route))
        route = "/guilds/{guild_id}/channels"
        channels = _json_array(await self._request(
            "GET", f"/guilds/{guild_id}/channels", route, guild_id
        ), route)
        return replace(guild, channels=tuple(parse_channel(item) for item in channels))

    async def channel_messages(self, channel_id: str, *, after: str) -> list[dict]:
        """At most 100 raw messages after `after`, in Discord's order; read-back sorts them."""
        route = "/channels/{channel_id}/messages"
        result = await self._request("GET", f"/channels/{channel_id}/messages", route,
                                     channel_id, params={"after": after, "limit": 100})
        return _json_array(result, route)

    async def guild_member(self, guild_id: str, user_id: str) -> dict:
        route = "/guilds/{guild_id}/members/{user_id}"
        result = await self._request("GET", f"/guilds/{guild_id}/members/{user_id}", route, guild_id)
        return _json_object(result, route)

    async def create_message(self, channel_id: str, content: str, *, nonce: str,
                             allowed_mentions: dict, reply_to: str | None = None,
                             attachments: tuple[Upload, ...] = ()) -> Message:
        """Nonce is caller-owned and stable for this logical message part.

        Discord deduplicates it per author for a few minutes, not permanently.
        Transport failures propagate without automatic replay.
        """
        payload = {"content": content, "nonce": nonce, "enforce_nonce": True,
                   "allowed_mentions": allowed_mentions}
        if reply_to is not None:
            payload["message_reference"] = {"message_id": reply_to, "fail_if_not_exists": False}
        if attachments:
            payload["attachments"] = [
                {"id": i, "filename": upload.filename,
                 **({"description": upload.description} if upload.description is not None else {})}
                for i, upload in enumerate(attachments)
            ]
        route = "/channels/{channel_id}/messages"
        result = await self._request("POST", f"/channels/{channel_id}/messages", route,
                                     channel_id, payload=payload, uploads=attachments)
        return parse_message(_json_object(result, route))

    async def delete_message(self, channel_id: str, message_id: str) -> None:
        await self._request("DELETE", f"/channels/{channel_id}/messages/{message_id}",
                            "/channels/{channel_id}/messages/{message_id}", channel_id)

    async def trigger_typing(self, channel_id: str) -> None:
        await self._request("POST", f"/channels/{channel_id}/typing", "/channels/{channel_id}/typing", channel_id)

    async def download_attachment(self, url: str) -> bytes:
        """Fetch the signed attachment URL; never send the bot token to the CDN."""
        async with asyncio.timeout(DISCORD_HTTP_EXCHANGE_DEADLINE_SECONDS):
            response = await self._client.get(url)
        if not 200 <= response.status_code < 300:
            raise DiscordAPIError(response.status_code, None, "attachment")
        return response.content
