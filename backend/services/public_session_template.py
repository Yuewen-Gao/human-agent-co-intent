"""Factory for the public, single-participant Map Task session template."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from config.experiments import get_experiment_by_id
from config.grounding_treatment import GROUNDING_TREATMENT, GUIDE_SEES_FOLLOWER_DRAWING, maptask_agent_role
from config.map_sets import ACTIVE_MAP_SET, MAP_SETS, active_map_files


def _utc_now_iso_z() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def link_condition(value: Any) -> dict[str, Any] | None:
    """Return the session-owned Map Task assignment requested by a study link."""
    code = str(value or "").strip().upper()
    assignments = {
        "A": {"code": "A", "agentRole": "guide", "groundingTreatment": True},
        "B": {"code": "B", "agentRole": "guide", "groundingTreatment": False},
        "C": {"code": "C", "agentRole": "follower", "groundingTreatment": True},
        "D": {"code": "D", "agentRole": "follower", "groundingTreatment": False},
    }
    return assignments.get(code)


def create_public_maptask_session(
    session_key: str, map_set: str | None = None, study_condition: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build one new public Map Task session, retaining its requested map and condition."""
    normalized_key = session_key.strip() if isinstance(session_key, str) else ""
    if not normalized_key:
        raise ValueError("session_key is required")

    experiment_config = deepcopy(get_experiment_by_id("maptask") or {})
    participant_settings = experiment_config.setdefault("participant_settings", {})
    participant_settings["auto_start"] = True

    now = _utc_now_iso_z()
    session_id = str(uuid4())
    maps = [
        {
            "role": role,
            "filename": filename,
            "original_filename": filename,
            "file_path": f"/api/maps/{filename}",
        }
        for role, filename in active_map_files(map_set)
    ]
    # The condition is written into the session, so each session keeps its own record even if the
    # server defaults change later (the session's own values also take precedence over those defaults).
    condition: dict[str, Any] = {
        "guideSeesFollowerDrawing": bool(GUIDE_SEES_FOLLOWER_DRAWING),
        "mapSet": map_set if map_set in MAP_SETS else ACTIVE_MAP_SET,
        "agentRole": maptask_agent_role(),
    }
    if isinstance(GROUNDING_TREATMENT, bool):
        condition["groundingTreatment"] = GROUNDING_TREATMENT
    if isinstance(study_condition, dict):
        condition.update(study_condition)
    return {
        "session_id": session_id,
        "session_name": normalized_key,
        "experiment_type": "maptask",
        "experiment_config": experiment_config,
        "status": "waiting",
        "config": {},
        "params": {"duration": 30, "maps": maps},
        "interaction": {
            "communicationLevel": "Private Messaging",
            "communicationMedia": ["text"],
            "typeIndicator": "enabled",
            # C1: no Awareness Dashboard, so a human Guide does not see the Follower's drawing.
            "awarenessDashboard": {"enabled": False, "items": []},
            "messageLength": False,
            "agentPerceptionTimeWindow": 15,
            "rationales": "step_wise",
            **condition,
        },
        "created_at": now,
        "started_at": None,
        "duration_minutes": 30,
        "remaining_seconds": None,
        "participants": [
            {
                "id": str(uuid4()),
                "name": "Human",
                "participant_name": "Human",
                "type": "human",
                "role": "follower",
                "status": "offline",
                "experiment_params": {},
            },
            {
                "id": str(uuid4()),
                "name": "Agent",
                "participant_name": "Agent",
                "type": "ai",
                "role": "guide",
                "status": "offline",
                "experiment_params": {},
            },
        ],
        "pending_offers": [],
        "completed_trades": [],
    }
