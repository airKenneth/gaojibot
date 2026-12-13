from __future__ import annotations

from typing import Any

from ..llm_gateway import LLMGateway
from ..model_preferences import ModelPreferenceStore
from .scoped_model_views import scoped_model_rows


def _model_overview(
    catalog: Any,
    gateway: LLMGateway | None = None,
) -> dict[str, object]:
    if catalog is None:
        return {"default": "", "profiles": []}
    health = (
        gateway.health_snapshot()
        if gateway is not None
        else {}
    )
    return {
        "default": str(catalog.default_name),
        "profiles": [
            {
                "name": profile.name,
                "provider": profile.provider,
                "protocol": profile.protocol,
                "model": profile.model,
                "configured": profile.configured,
                "pricing": profile.pricing.to_mapping() if profile.pricing is not None else None,
                "reasoning_effort": profile.reasoning_effort or None,
                "supports_reasoning_effort": bool(profile.efforts),
                "circuit_breaker_enabled": profile.circuit_breaker_enabled,
                "health": health.get(
                    profile.name,
                    {
                        "status": "unknown",
                        "consecutive_failures": 0,
                        "retry_after_seconds": 0,
                    },
                ),
                "capabilities": {
                    "tools": profile.capabilities.tools,
                    "forced_tool_choice": profile.capabilities.forced_tool_choice,
                    "streaming": profile.capabilities.streaming,
                    "json_mode": profile.capabilities.json_mode,
                    "vision": profile.capabilities.vision,
                    "video": profile.capabilities.video,
                },
            }
            for profile in catalog.profiles
        ],
    }


def _group_model_overview(
    catalog: Any,
    preferences: ModelPreferenceStore | None,
    reasoning_preferences: ModelPreferenceStore | None,
    message_ledger: Any,
) -> dict[str, object]:
    if catalog is None:
        return {"default": {}, "profiles": [], "scoped_items": [], "configured": False}
    default_profile = catalog.default
    return {
        "default": {
            "profile": default_profile.name,
            "provider": default_profile.provider,
            "model": default_profile.model,
        },
        "profiles": _model_overview(catalog)["profiles"],
        "scoped_items": scoped_model_rows(
            catalog, preferences, reasoning_preferences, message_ledger
        ),
        "configured": True,
    }
