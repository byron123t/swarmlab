from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from .grounding import compact_grounding, resolve_grounding_refs


EVENT_TYPES = {
    "debate",
    "forum",
    "town_hall",
    "candidate_qa",
    "voter_information",
    "prior_event_recap",
}


def normalize_campaign_events(
    value: Mapping[str, Any] | None,
    *,
    candidate_ids: tuple[str, ...] | list[str],
    rounds: int,
    grounding: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not value:
        return []
    raw_events = value.get("events", [])
    if not isinstance(raw_events, list):
        raise ValueError("campaign_events.events must be a list")
    candidates = set(candidate_ids)
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for position, raw in enumerate(raw_events):
        if not isinstance(raw, Mapping) or not raw.get("id"):
            raise ValueError(f"campaign event {position} needs an id")
        event = deepcopy(dict(raw))
        event_id = str(event["id"])
        if event_id in seen:
            raise ValueError(f"duplicate campaign event: {event_id}")
        seen.add(event_id)
        event_type = str(event.get("event_type", "forum"))
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported campaign event type: {event_type}")
        round_number = int(event.get("round", 1))
        if not 1 <= round_number <= rounds:
            raise ValueError(f"campaign event {event_id} round is outside the run")
        if not event.get("title"):
            raise ValueError(f"campaign event {event_id} needs a title")
        participants = event.get("participants", {})
        if not isinstance(participants, Mapping):
            raise ValueError(f"campaign event {event_id} participants must be an object")
        unknown = [str(key) for key in participants if str(key) not in candidates]
        if unknown:
            raise ValueError(
                f"campaign event {event_id} has unknown candidates: "
                + ", ".join(unknown)
            )
        normalized_participants: dict[str, dict[str, Any]] = {}
        for candidate_id, participant_raw in participants.items():
            if not isinstance(participant_raw, Mapping):
                raise ValueError(
                    f"campaign event {event_id} participant {candidate_id} must be an object"
                )
            participant = deepcopy(dict(participant_raw))
            participant.setdefault("performance_mean", 0.5)
            participant.setdefault("performance_sd", 0.08)
            participant.setdefault("statement", "Participated in the configured civic event.")
            normalized_participants[str(candidate_id)] = participant
        refs = [str(ref) for ref in event.get("source_refs", [])]
        event["grounding"] = compact_grounding(
            resolve_grounding_refs(grounding, refs)
        ) if refs else []
        event["source_refs"] = refs
        event["participants"] = normalized_participants
        event["event_type"] = event_type
        event["round"] = round_number
        event.setdefault("simulated", True)
        event.setdefault("topics", [])
        event.setdefault("reach", 0.34)
        event.setdefault("attendance_probability", 0.08)
        event.setdefault("max_opinion_effect", 0.035)
        event.setdefault("turnout_attention", 1.0)
        result.append(event)
    return sorted(result, key=lambda row: (int(row["round"]), str(row["id"])))
