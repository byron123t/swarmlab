from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


FACTOR_DIRECTIONS = ("more_likely", "less_likely", "unchanged")
FACTOR_PERSISTENCE = ("momentary", "temporary", "durable")
PARTICIPATION_LABELS = (
    "strongly_decreased",
    "slightly_decreased",
    "unchanged",
    "slightly_increased",
    "strongly_increased",
)


def cognition_tool_fields(candidate_ids: list[str]) -> dict[str, Any]:
    """Return provider-neutral syntax for one resident's checkpoint cognition."""

    return {
        "interpretation": {
            "type": "string",
            "maxLength": 320,
            "description": (
                "A concise first-person interpretation grounded in this resident's "
                "visible context, personality, experiences, and current activity."
            ),
        },
        "decision_factors": {
            "type": "array",
            "maxItems": 4,
            "description": (
                "Only new candidate considerations caused by this checkpoint. Use an "
                "empty array when the resident's candidate evaluation did not change."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "candidate": {"type": "string", "enum": list(candidate_ids)},
                    "direction": {
                        "type": "string",
                        "enum": list(FACTOR_DIRECTIONS),
                    },
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "persistence": {
                        "type": "string",
                        "enum": list(FACTOR_PERSISTENCE),
                    },
                    "reason": {"type": "string", "maxLength": 240},
                },
                "required": [
                    "candidate",
                    "direction",
                    "importance",
                    "confidence",
                    "persistence",
                    "reason",
                ],
                "additionalProperties": False,
            },
        },
        "participation_motivation": {
            "type": "string",
            "enum": list(PARTICIPATION_LABELS),
            "description": (
                "How this checkpoint changed motivation to participate, independently "
                "of candidate choice."
            ),
        },
        "salient_source_id": {
            "type": "string",
            "maxLength": 160,
            "description": (
                "The visible message_id, event_id, or media_id most responsible; use "
                "'none' when nothing visible was salient."
            ),
        },
        "public_action": {
            "type": "string",
            "enum": ["none", "reply", "share"],
            "description": (
                "An optional public action in addition to a private or offline primary "
                "action. Follow the supplied action policy."
            ),
        },
        "public_message_id": {
            "type": "string",
            "maxLength": 160,
            "description": "Exact visible message_id, or 'none'.",
        },
        "public_text": {
            "type": "string",
            "maxLength": 400,
            "description": "Resident-authored text, or an empty string.",
        },
    }


def normalize_decision_factors(
    arguments: Mapping[str, Any], candidate_ids: tuple[str, ...]
) -> list[dict[str, Any]]:
    allowed = set(candidate_ids)
    result: list[dict[str, Any]] = []
    raw_factors = arguments.get("decision_factors", [])
    if not isinstance(raw_factors, list):
        return result
    for raw in raw_factors[:4]:
        if not isinstance(raw, Mapping):
            continue
        candidate = str(raw.get("candidate", ""))
        direction = str(raw.get("direction", "unchanged"))
        if candidate not in allowed or direction not in FACTOR_DIRECTIONS:
            continue
        persistence = str(raw.get("persistence", "temporary"))
        if persistence not in FACTOR_PERSISTENCE:
            persistence = "temporary"
        result.append(
            {
                "candidate": candidate,
                "direction": direction,
                "importance": max(0.0, min(1.0, float(raw.get("importance", 0.0)))),
                "confidence": max(0.0, min(1.0, float(raw.get("confidence", 0.5)))),
                "persistence": persistence,
                "reason": str(raw.get("reason", "")).strip()[:240],
            }
        )
    return result


def decision_factor_signal(
    factors: list[Mapping[str, Any]],
    *,
    positive_candidate_id: str,
    negative_candidate_id: str,
) -> tuple[float, float]:
    """Convert candidate-specific factors to a bounded compatibility-axis signal."""

    weighted = 0.0
    weight = 0.0
    confidences: list[float] = []
    for factor in factors:
        direction = str(factor.get("direction", "unchanged"))
        if direction == "unchanged":
            continue
        candidate = str(factor.get("candidate", ""))
        if candidate == positive_candidate_id:
            candidate_sign = 1.0
        elif candidate == negative_candidate_id:
            candidate_sign = -1.0
        else:
            continue
        direction_sign = 1.0 if direction == "more_likely" else -1.0
        importance = max(0.0, min(1.0, float(factor.get("importance", 0.0))))
        confidence = max(0.0, min(1.0, float(factor.get("confidence", 0.5))))
        factor_weight = max(0.05, importance)
        weighted += candidate_sign * direction_sign * importance * confidence
        weight += factor_weight
        confidences.append(confidence)
    signal = max(-1.0, min(1.0, weighted / max(1.0, weight)))
    confidence = sum(confidences) / len(confidences) if confidences else 0.5
    return signal, confidence


def participation_signal(label: str) -> float:
    return {
        "strongly_decreased": -1.0,
        "slightly_decreased": -0.4,
        "unchanged": 0.0,
        "slightly_increased": 0.4,
        "strongly_increased": 1.0,
    }.get(str(label), 0.0)


def cognition_trace(arguments: Mapping[str, Any], candidate_ids: tuple[str, ...]) -> dict[str, Any]:
    """Return a normalized, JSON-safe cognition fragment for logs and memory."""

    return {
        "interpretation": str(
            arguments.get("interpretation", arguments.get("observation", ""))
        ).strip()[:320],
        "decision_factors": deepcopy(normalize_decision_factors(arguments, candidate_ids)),
        "participation_motivation": str(
            arguments.get("participation_motivation", "unchanged")
        ),
    }


def validate_cognition_arguments(
    action: str,
    arguments: Mapping[str, Any],
    *,
    candidate_ids: tuple[str, ...],
    visible_message_ids: set[str],
) -> list[str]:
    errors: list[str] = []
    if action == "cast_vote":
        if not isinstance(arguments.get("will_vote"), bool):
            errors.append("will_vote must be boolean")
        if str(arguments.get("choice", "")) not in {*candidate_ids, "undecided"}:
            errors.append("choice must be a configured candidate or undecided")
        if not str(arguments.get("reason", "")).strip():
            errors.append("reason is required")
        return errors
    if not str(arguments.get("interpretation", "")).strip():
        errors.append("interpretation is required")
    raw_factors = arguments.get("decision_factors")
    if not isinstance(raw_factors, list):
        errors.append("decision_factors must be an array")
    elif len(normalize_decision_factors(arguments, candidate_ids)) != len(
        raw_factors[:4]
    ):
        errors.append("one or more decision_factors are invalid")
    if str(arguments.get("participation_motivation", "")) not in PARTICIPATION_LABELS:
        errors.append("participation_motivation is invalid")
    public_action = str(arguments.get("public_action", ""))
    if public_action not in {"none", "reply", "share"}:
        errors.append("public_action is invalid")
    public_message_id = str(arguments.get("public_message_id", ""))
    public_text = str(arguments.get("public_text", ""))
    if public_action == "none":
        if public_message_id.lower() not in {"none", ""}:
            errors.append("public_message_id must be none when public_action is none")
        if public_text:
            errors.append("public_text must be empty when public_action is none")
    else:
        if public_message_id not in visible_message_ids:
            errors.append("public_message_id is not visible")
        if not public_text.strip():
            errors.append("public_text is required for a public action")
    return errors
