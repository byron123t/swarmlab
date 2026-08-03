from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


def _candidate_aliases(candidate: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("id", "name", "short_name"):
        value = str(candidate.get(key, "")).strip()
        if value:
            values.append(value)
    configured = candidate.get("aliases", [])
    if isinstance(configured, list):
        values.extend(str(value).strip() for value in configured if str(value).strip())
    return sorted(set(values), key=lambda value: (-len(value), value.casefold()))


def candidate_mentions(
    text: str,
    race: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Match configured candidate names without assigning stance or credibility."""

    matching = dict(config or {})
    if not bool(matching.get("enabled", True)):
        return ()
    flags = 0 if bool(matching.get("case_sensitive", False)) else re.IGNORECASE
    whole_words = bool(matching.get("whole_words", True))
    candidate_by_id = race.get("candidate_by_id", {})
    if not isinstance(candidate_by_id, Mapping):
        return ()
    found: list[str] = []
    for raw_candidate_id in race.get("candidate_ids", []):
        candidate_id = str(raw_candidate_id)
        candidate = candidate_by_id.get(candidate_id, {})
        if not isinstance(candidate, Mapping):
            continue
        for alias in _candidate_aliases(candidate):
            escaped = re.escape(alias)
            pattern = rf"(?<!\w){escaped}(?!\w)" if whole_words else escaped
            if re.search(pattern, text, flags=flags):
                found.append(candidate_id)
                break
    return tuple(found)


def resolve_event_semantics(
    text: str,
    race: Mapping[str, Any],
    *,
    operator_config: Mapping[str, Any] | None = None,
    explicit_candidate: str | None = None,
    explicit_mentions: list[str] | tuple[str, ...] | None = None,
    explicit_relevance: bool | None = None,
    legacy_political: bool = False,
) -> dict[str, Any]:
    """Resolve only configured textual relevance; never infer truth or direction."""

    candidate_ids = {str(value) for value in race.get("candidate_ids", [])}
    mentions: list[str] = []
    for value in explicit_mentions or ():
        candidate_id = str(value)
        if candidate_id in candidate_ids and candidate_id not in mentions:
            mentions.append(candidate_id)
    if explicit_candidate in candidate_ids and explicit_candidate not in mentions:
        mentions.append(str(explicit_candidate))
    config = dict(operator_config or {})
    matching = config.get("candidate_matching", {})
    matching = dict(matching) if isinstance(matching, Mapping) else {}
    for candidate_id in candidate_mentions(text, race, matching):
        if candidate_id not in mentions:
            mentions.append(candidate_id)
    relevant = (
        bool(explicit_relevance)
        if explicit_relevance is not None
        else bool(legacy_political or mentions)
    )
    return {
        "political_relevance": relevant,
        "candidate_mentions": tuple(mentions),
    }
