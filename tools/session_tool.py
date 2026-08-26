"""
ThinkFirst session management tools.

Provides shared session state management, event logging, and Neural
Engagement Composite (NEC) scoring for the ThinkFirst tutoring system.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ibm_watsonx_orchestrate.agent_builder.tools import tool

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DEFAULT_SESSION: dict[str, Any] = {
    "session_id": "",
    "topic": "",
    "baseline_familiarity": "medium",
    "turn_count": 0,
    "max_turns": 10,
    "difficulty_level": 2,
    "scaffold_level": 3,
    "last_prompt": "",
    "learner_response": "",
    "correctness_score": 0.0,
    "explanation_quality": 0.0,
    "reasoning_depth": 0.0,
    "misconception_detected": False,
    "misconception_detail": None,
    "frustration_signal": False,
    "mastery_estimate": 0.0,
    "next_difficulty": 2,
    "next_action": None,
    "scaffold_adjustment": 0,
    "concept_progression": {
        "concepts": [],
        "current_index": 0,
        "current_concept": "",
        "status": "in_progress",
    },
    "cognitive_load_estimate": "medium",
}


def _session_path(session_id: str) -> Path:
    return DATA_DIR / f"session_{session_id}.json"


def _events_path(session_id: str) -> Path:
    return DATA_DIR / f"events_{session_id}.jsonl"


def _load_session(session_id: str) -> dict[str, Any]:
    path = _session_path(session_id)
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    state = dict(DEFAULT_SESSION)
    state["session_id"] = session_id
    return state


def _save_session(session_id: str, state: dict[str, Any]) -> None:
    with open(_session_path(session_id), "w") as f:
        json.dump(state, f, indent=2)


@tool
def get_session(session_id: str) -> str:
    """
    Retrieve the current session state for a given session ID.

    If the session does not yet exist on disk, a default session state is
    created in memory (but not persisted) and returned so agents always have
    a valid baseline to work from.

    Args:
        session_id: Unique identifier for the learning session.

    Returns:
        JSON string of the full session state object.
    """
    state = _load_session(session_id)
    return json.dumps(state)


@tool
def update_session(session_id: str, updates: str) -> str:
    """
    Merge a set of key/value updates into the session state and persist it.

    Performs a shallow merge of the provided updates dict into the existing
    session state. Nested objects (e.g. concept_progression) are replaced
    wholesale if provided. The updated state is saved to disk and returned.

    Args:
        session_id: Unique identifier for the learning session.
        updates: JSON string of fields to update (partial or full session keys).

    Returns:
        JSON string of the complete updated session state.
    """
    state = _load_session(session_id)
    try:
        patch = json.loads(updates)
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid JSON in updates: {exc}"})

    state.update(patch)
    _save_session(session_id, state)
    return json.dumps(state)


@tool
def log_event(session_id: str, event_type: str, data: str) -> str:
    """
    Append a structured event to the session event log.

    Each call appends one JSON line to data/events_{session_id}.jsonl with a
    UTC timestamp, event_type, and arbitrary payload data. Valid event types:
    "session_start", "question_shown", "learner_response",
    "concept_mastered", "session_end".

    Args:
        session_id: Unique identifier for the learning session.
        event_type: Category of event being logged.
        data: JSON string (or plain string) containing event payload details.

    Returns:
        JSON string with "status": "ok" and the logged event record.
    """
    try:
        payload = json.loads(data)
    except (json.JSONDecodeError, TypeError):
        payload = data

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "event_type": event_type,
        "data": payload,
    }

    with open(_events_path(session_id), "a") as f:
        f.write(json.dumps(event) + "\n")

    return json.dumps({"status": "ok", "event": event})


@tool
def compute_nec(session_id: str) -> str:
    """
    Compute the Neural Engagement Composite (NEC) score for a session.

    Reads the session event log and calculates a composite score (0-100) that
    reflects how deeply the learner engaged with the material:

        nec = (learning_gain * 0.4) + ((1 - hint_rate) * 0.3) + (retention * 0.3)

    Definitions:
    - learning_gain: final mastery_estimate (from session state), proxy for growth.
    - hint_rate: proportion of question turns where hint_embedded was True.
    - retention: proportion of responses with correctness_score >= 0.6.

    Args:
        session_id: Unique identifier for the learning session.

    Returns:
        JSON string with keys: nec (0-100), learning_gain, hint_rate,
        retention, turns_taken.
    """
    events_path = _events_path(session_id)
    state = _load_session(session_id)

    learning_gain: float = float(state.get("mastery_estimate", 0.0))

    hint_count = 0
    question_count = 0
    correct_responses = 0
    response_count = 0

    if events_path.exists():
        with open(events_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if ev.get("event_type") == "question_shown":
                    question_count += 1
                    ev_data = ev.get("data", {})
                    if isinstance(ev_data, dict) and ev_data.get("hint_embedded"):
                        hint_count += 1

                if ev.get("event_type") == "learner_response":
                    response_count += 1
                    ev_data = ev.get("data", {})
                    if isinstance(ev_data, dict):
                        score = float(ev_data.get("correctness_score", 0.0))
                        if score >= 0.6:
                            correct_responses += 1

    hint_rate: float = hint_count / question_count if question_count > 0 else 0.0
    retention: float = correct_responses / response_count if response_count > 0 else 0.0

    nec = (learning_gain * 0.4) + ((1.0 - hint_rate) * 0.3) + (retention * 0.3)
    nec_score = round(nec * 100, 1)

    return json.dumps(
        {
            "nec": nec_score,
            "learning_gain": round(learning_gain, 3),
            "hint_rate": round(hint_rate, 3),
            "retention": round(retention, 3),
            "turns_taken": state.get("turn_count", 0),
        }
    )
