"""Admin model settings routes use authenticated optimistic mutations."""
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


GROUP_ID = 900001
USER_ID = 900002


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
                enabled_groups={GROUP_ID},
                disabled_groups=set(),
                group_model_profiles={},
                admin_user_ids={USER_ID},
                vision_auto_describe=False,
                is_group_enabled=lambda group_id: group_id == GROUP_ID,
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
        item = groups.json()["items"][0]
        self.assertEqual(item["group_id"], GROUP_ID)
        self.assertEqual(item["default_profile"], "test_model")
        self.assertTrue(item["enabled"])

    async def test_group_model_overview_collects_and_classifies_all_sources(self):
        selected = replace(profile("test_model", provider="openai"), reasoning_effort="medium")
        catalog = ModelCatalog({selected.name: selected}, default_profile=selected.name)
        discord_scope = ConversationScope(
            "discord", "group", "TEST_GUILD",
            account=AccountKey("discord", "TEST_DISCORD_APP", "test"),
        )
        preference_items = [
            (f"group:{GROUP_ID}:user:{USER_ID}", "test_model"),
            (f"group:{GROUP_ID}:user:900003", "model-test_model"),
            (f"group:{GROUP_ID}:user:900004", "TEST_UNKNOWN_PROFILE"),
            (f"group:{GROUP_ID}:default", "test_model"),
            (f"group:{GROUP_ID}:enabled", "disabled"),
            (f"group:{GROUP_ID}:vision-auto-describe", "enabled"),
            (ScopeSettingAddress(discord_scope, "default").key, "test_model"),
        ]
        reasoning_items = [
            (f"group:{GROUP_ID}:user:900003", "high"),
            (f"group:{GROUP_ID}:member-default", "low"),
            (f"group:{GROUP_ID}:user:900004", "unsupported"),
        ]
        preferences = SimpleNamespace(
            items=lambda: preference_items,
            get_group_enabled_override=lambda group_id: False if group_id == GROUP_ID else None,
            get_group_vision_auto_describe_override=lambda group_id: True if group_id == GROUP_ID else None,
            get_group_default=lambda group_id: "test_model" if group_id == GROUP_ID else None,
        )
        reasoning_preferences = SimpleNamespace(items=lambda: reasoning_items)
        scopes = [
            ConversationScope("onebot-v11", "group", "900005"),
            ConversationScope("onebot-v11", "group", "NOT_A_GROUP_ID"),
            ConversationScope("discord", "group", "TEST_GUILD",
                              account=AccountKey("discord", "TEST_DISCORD_APP", "test")),
        ]
        ledger = SimpleNamespace(list_scopes=lambda: scopes)

        def members(group_id):
            if group_id == 900006:
                raise RuntimeError("TEST_MEMBER_LOOKUP_FAILURE")
            if group_id == GROUP_ID:
                return [{
                    "user_id": 900003, "nickname": "TEST_NICK", "card": "",
                    "display_name": "TEST_MEMBER", "last_seen": 100,
                }]
            return []

        user_profiles = SimpleNamespace(group_ids=lambda: {900006}, members=members)
        test_settings = SimpleNamespace(
            enabled_groups={GROUP_ID}, disabled_groups={900007},
            group_model_profiles={900008: "test_model"}, admin_user_ids={USER_ID},
            vision_auto_describe=False,
            is_group_enabled=lambda group_id: group_id != 900007,
        )

        result = _group_model_overview(
            catalog, preferences, reasoning_preferences, test_settings, ledger, user_profiles,
        )

        groups = {item["group_id"]: item for item in result["items"]}
        self.assertEqual(set(groups), {GROUP_ID, 900005, 900006, 900007, 900008})
        self.assertFalse(groups[GROUP_ID]["enabled"])
        self.assertIs(groups[GROUP_ID]["enabled_override"], False)
        self.assertEqual(groups[GROUP_ID]["enabled_source"], "dashboard")
        self.assertTrue(groups[GROUP_ID]["vision_auto_describe"])
        self.assertEqual(groups[GROUP_ID]["group_default_source"], "dashboard")
        self.assertEqual(groups[GROUP_ID]["member_reasoning_effort"], "low")
        overrides = {item["user_id"]: item for item in groups[GROUP_ID]["overrides"]}
        self.assertTrue(overrides[USER_ID]["recognized"])
        self.assertTrue(overrides[900003]["recognized"])
        self.assertFalse(overrides[900004]["recognized"])
        admins = {item["user_id"]: item for item in groups[GROUP_ID]["admins"]}
        members = {item["user_id"]: item for item in groups[GROUP_ID]["members"]}
        self.assertTrue(admins[USER_ID]["is_admin"])
        self.assertEqual(admins[USER_ID]["reasoning_effort_source"], "model")
        self.assertEqual(members[900003]["reasoning_effort_source"], "user")
        self.assertEqual(members[900004]["reasoning_effort_source"], "group")
        self.assertEqual(len(result["scoped_items"]), 1)
        self.assertFalse(_group_model_overview(None, None, None, None, None)["configured"])

    async def test_model_mutations_set_clear_and_advance_resource_versions(self):
        base = f"/group-models/{GROUP_ID}"
        changes = [
            ("PUT", base + "/default", {"profile": "test_model"}, "profile", "test_model"),
            ("PUT", base + f"/users/{USER_ID}", {"profile": "test_model"}, "profile", "test_model"),
            ("PUT", base + "/enabled", {"enabled": False}, "enabled", False),
            ("PUT", base + "/vision-auto-describe", {"enabled": True}, "vision_auto_describe", True),
            ("PUT", base + "/reasoning-effort", {"effort": "high"}, "effort", "high"),
            ("PUT", base + f"/users/{USER_ID}/reasoning-effort", {"effort": "low"}, "effort", "low"),
            ("PUT", base + "/default", {"profile": None}, "profile", None),
            ("PUT", base + f"/users/{USER_ID}", {"profile": None}, "profile", None),
            ("PUT", base + "/reasoning-effort", {"effort": None}, "effort", None),
            ("PUT", base + f"/users/{USER_ID}/reasoning-effort", {"effort": None}, "effort", None),
        ]
        for version, (method, path, body, field, expected) in enumerate(changes):
            with self.subTest(path=path, version=version, body=body):
                response = await self.request(method, path, version=version, json_body=body)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()[field], expected)
                self.assertEqual(response.json()["resource_version"], version + 1)
        self.assertEqual(self.model_preferences.get_group_default(GROUP_ID), None)
        self.assertEqual(self.model_preferences.get_explicit(f"group:{GROUP_ID}:user:{USER_ID}"), None)
        self.assertEqual(self.reasoning_preferences.get_group_member_default(GROUP_ID), None)
        self.assertEqual(self.reasoning_preferences.get_explicit(f"group:{GROUP_ID}:user:{USER_ID}"), None)

    async def test_invalid_ids_and_unavailable_preference_stores_are_rejected(self):
        services = replace(self.services, model_preferences=None, reasoning_preferences=None)
        app = self.make_app(services)
        async with ApprovedClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as client:
            async def send(path, body):
                return await client.put("/bot-admin/api/v1" + path,
                    headers={"X-Test-Login": "yes", "If-Match": "0"}, json=body)

            cases = (
                ("/group-models/0/default", {"profile": "test_model"}, 422),
                (f"/group-models/{GROUP_ID}/default", {"profile": "test_model"}, 503),
                (f"/group-models/{GROUP_ID}/enabled", {"enabled": True}, 503),
                (f"/group-models/{GROUP_ID}/vision-auto-describe", {"enabled": True}, 503),
                (f"/group-models/{GROUP_ID}/users/0", {"profile": "test_model"}, 422),
                (f"/group-models/{GROUP_ID}/users/{USER_ID}", {"profile": "test_model"}, 503),
                (f"/group-models/{GROUP_ID}/reasoning-effort", {"effort": "high"}, 503),
                (f"/group-models/{GROUP_ID}/users/{USER_ID}/reasoning-effort", {"effort": "low"}, 503),
            )
            for path, body, status in cases:
                with self.subTest(path=path):
                    response = await send(path, body)
                    self.assertEqual(response.status_code, status, response.text)
