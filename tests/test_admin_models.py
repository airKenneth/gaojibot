"""Admin model settings routes use authenticated optimistic mutations."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

from src.plugins.ai_chat.admin import AdminServices
from src.plugins.ai_chat.model_catalog import ModelCatalog
from src.plugins.ai_chat.model_preferences import ModelPreferenceStore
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
