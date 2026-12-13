"""Admin model reads: catalog, usage and platform-scoped group settings."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

from src.plugins.ai_chat.admin import AdminServices
from src.plugins.ai_chat.admin_api.model_views import _group_model_overview
from src.plugins.ai_chat.conversation_keys import ScopeSettingAddress
from src.plugins.ai_chat.conversation_scope import ConversationScope
from src.plugins.ai_chat.model_catalog import ModelCatalog
from src.plugins.ai_chat.model_preferences import ModelPreferenceStore
from src.plugins.ai_chat.platform_types import AccountKey
from tests.admin_session_fixture import ApprovedClient, register_admin
from tests.test_llm_gateway import profile



class AdminModelRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.state_dir.cleanup)
        state_path = Path(self.state_dir.name)
        self.model_preferences = ModelPreferenceStore(state_path, namespace="models")
        self.reasoning_preferences = ModelPreferenceStore(state_path, namespace="reasoning")
        selected = profile("test_model")
        self.services = AdminServices(
            version="TEST",
            started_at=1,
            model_catalog=ModelCatalog({selected.name: selected}, default_profile=selected.name),
            model_preferences=self.model_preferences,
            reasoning_preferences=self.reasoning_preferences,
            usage_store=SimpleNamespace(daily_summary=lambda days: [{"days": days}]),
            settings=SimpleNamespace(
                admin_origin="https://test",
                alert_notify_enabled=False,
            ),
        )
        self.app = self.make_app(self.services)
        self.client = ApprovedClient(
            transport=httpx.ASGITransport(app=self.app), base_url="https://test"
        )
        self.addAsyncCleanup(self.client.aclose)

    def make_app(self, services):
        app = FastAPI()
        register_admin(app, services, test_case=self)
        return app

    async def request(self, method, path, *, version=None, json_body=None):
        headers = {"X-Test-Login": "yes"}
        if version is not None:
            headers["If-Match"] = str(version)
        return await self.client.request(method, "/bot-admin/api/v1" + path,
            headers=headers, json=json_body)

    async def test_reads_cover_local_usage_and_group_model_views(self):
        local = await self.request("GET", "/local-model")
        self.assertEqual(local.status_code, 200, local.text)
        self.assertFalse(local.json()["configured"])
        usage = await self.request("GET", "/usage")
        self.assertEqual(usage.status_code, 200, usage.text)
        self.assertEqual(usage.json(), {"items": [{"days": 14}], "configured": True})
        groups = await self.request("GET", "/group-models")
        self.assertEqual(groups.status_code, 200, groups.text)
        payload = groups.json()
        self.assertEqual(payload["default"]["profile"], "test_model")
        self.assertEqual([item["name"] for item in payload["profiles"]], ["test_model"])
        self.assertEqual(payload["scoped_items"], [])
        self.assertNotIn("items", payload)

    async def test_group_model_overview_lists_only_platform_scopes(self):
        selected = replace(profile("test_model", provider="openai"), reasoning_effort="medium")
        catalog = ModelCatalog({selected.name: selected}, default_profile=selected.name)
        discord_scope = ConversationScope(
            "discord", "group", "TEST_GUILD",
            account=AccountKey("discord", "TEST_DISCORD_APP", "test"),
        )
        preferences = SimpleNamespace(items=lambda: [
            ("group:TEST_LEGACY:default", "test_model"),
            (ScopeSettingAddress(discord_scope, "default").key, "test_model"),
        ])
        reasoning_preferences = SimpleNamespace(items=lambda: [
            (ScopeSettingAddress(discord_scope, "member-default").key, "low"),
        ])
        ledger = SimpleNamespace(list_scopes=lambda: [
            ConversationScope("onebot-v11", "group", "TEST_ONEBOT_GROUP"),
            discord_scope,
        ])

        result = _group_model_overview(catalog, preferences, reasoning_preferences, ledger)

        self.assertTrue(result["configured"])
        self.assertNotIn("items", result)
        [row] = result["scoped_items"]
        self.assertEqual(row["scope_key"], discord_scope.key)
        self.assertEqual(row["default_profile"], "test_model")
        self.assertEqual(row["member_reasoning_effort"], "low")
        self.assertFalse(_group_model_overview(None, None, None, None)["configured"])

    async def test_numeric_group_model_routes_are_gone(self):
        for path, body in (
            ("/group-models/TEST_GROUP/default", {"profile": "test_model"}),
            ("/group-models/TEST_GROUP/users/TEST_USER/reasoning-effort", {"effort": "low"}),
        ):
            with self.subTest(path=path):
                response = await self.request("PUT", path, version=0, json_body=body)
                self.assertIn(response.status_code, {404, 405}, response.text)
