from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def race_context(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated, candidate-ID-agnostic two-candidate race definition."""

    raw_race = scenario.get("race", {})
    race = dict(raw_race) if isinstance(raw_race, Mapping) else {}
    raw_candidates = race.get("candidates", [])
    candidates = []
    for raw_candidate in raw_candidates:
        if not isinstance(raw_candidate, Mapping) or not raw_candidate.get("id"):
            continue
        candidate = dict(raw_candidate)
        candidate["id"] = str(candidate["id"])
        candidates.append(candidate)
    candidate_ids = [str(candidate["id"]) for candidate in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("race candidate IDs must be unique")
    candidate_by_id = {str(candidate["id"]): candidate for candidate in candidates}
    raw_axis = race.get("axis", {})
    axis = dict(raw_axis) if isinstance(raw_axis, Mapping) else {}
    positive_id = str(axis.get("positive", "positive"))
    negative_id = str(axis.get("negative", "negative"))
    if positive_id == negative_id:
        raise ValueError("race.axis positive and negative candidates must differ")
    for candidate_id, label in (
        (positive_id, "Positive candidate"),
        (negative_id, "Negative candidate"),
    ):
        candidate_by_id.setdefault(
            candidate_id,
            {"id": candidate_id, "name": label, "short_name": label},
        )
    locale = scenario.get("locale", {})
    locale = dict(locale) if isinstance(locale, Mapping) else {}
    jurisdiction = str(
        race.get("jurisdiction")
        or locale.get("name")
        or locale.get("jurisdiction")
        or "configured locale"
    )
    ordered = [candidate_by_id[positive_id], candidate_by_id[negative_id]]
    return {
        "title": str(race.get("title", "Configured two-candidate race")),
        "jurisdiction": jurisdiction,
        "election_date": race.get("election_date"),
        "positive_id": positive_id,
        "negative_id": negative_id,
        "candidate_ids": [positive_id, negative_id],
        "candidates": ordered,
        "candidate_by_id": candidate_by_id,
        "axis": {**axis, "positive": positive_id, "negative": negative_id},
    }


def locale_context(scenario: Mapping[str, Any]) -> dict[str, Any]:
    raw = scenario.get("locale", {})
    locale = dict(raw) if isinstance(raw, Mapping) else {}
    race = race_context(scenario)
    name = str(locale.get("name") or race["jurisdiction"])
    neighborhoods = locale.get("neighborhoods", [])
    if not isinstance(neighborhoods, list):
        raise ValueError("locale.neighborhoods must be a list")
    return {
        "name": name,
        "region": str(locale.get("region") or "the surrounding region"),
        "nearby_area": str(locale.get("nearby_area") or "the surrounding area"),
        "resident_label": str(locale.get("resident_label") or "local resident"),
        "neighborhoods": list(neighborhoods),
    }
