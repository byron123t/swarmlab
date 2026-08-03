from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


COLLECTIONS = (
    "facts",
    "claims",
    "quotes",
    "endorsements",
    "places",
    "past_events",
)

CLAIM_STATUSES = {
    "verified_fact",
    "attributed_claim",
    "corroborated",
    "disputed",
    "denied",
    "unverified",
}


def validate_grounding(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a portable, cited grounding snapshot."""

    if not value:
        return {
            "schema": "swarmlab-grounding-v1",
            "as_of": None,
            "sources": {},
            **{name: [] for name in COLLECTIONS},
        }
    result = deepcopy(dict(value))
    sources = result.get("sources", {})
    if not isinstance(sources, Mapping):
        raise ValueError("grounding.sources must be an object")
    for source_id, source in sources.items():
        if not isinstance(source, Mapping) or not source.get("url"):
            raise ValueError(f"grounding source {source_id!r} needs a URL")
    seen: set[str] = set()
    for collection in COLLECTIONS:
        rows = result.get(collection, [])
        if not isinstance(rows, list):
            raise ValueError(f"grounding.{collection} must be a list")
        for position, row in enumerate(rows):
            if not isinstance(row, Mapping) or not row.get("id"):
                raise ValueError(
                    f"grounding {collection} item {position} needs an id"
                )
            row_id = str(row["id"])
            if row_id in seen:
                raise ValueError(f"duplicate grounding id: {row_id}")
            seen.add(row_id)
            source_ids = row.get("source_ids", [])
            if not isinstance(source_ids, list) or not source_ids:
                raise ValueError(f"grounding item {row_id} needs source_ids")
            unknown = [str(item) for item in source_ids if str(item) not in sources]
            if unknown:
                raise ValueError(
                    f"grounding item {row_id} references unknown sources: "
                    + ", ".join(unknown)
                )
            if collection == "claims":
                status = str(row.get("status", "attributed_claim"))
                if status not in CLAIM_STATUSES:
                    raise ValueError(
                        f"grounding claim {row_id} has unsupported status {status!r}"
                    )
            if collection == "quotes" and not row.get("text"):
                raise ValueError(f"grounding quote {row_id} needs exact text")
            if collection == "endorsements" and not row.get("candidate"):
                raise ValueError(f"grounding endorsement {row_id} needs candidate")
    result.setdefault("schema", "swarmlab-grounding-v1")
    result.setdefault("as_of", None)
    for collection in COLLECTIONS:
        result.setdefault(collection, [])
    return result


def grounding_index(value: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    normalized = validate_grounding(value)
    sources = normalized.get("sources", {})
    result: dict[str, dict[str, Any]] = {}
    for source_id, source in sources.items():
        result[str(source_id)] = {
            "id": str(source_id),
            "kind": "source",
            "label": str(source.get("publisher", source_id)),
            "sources": [{"id": str(source_id), **deepcopy(dict(source))}],
        }
    for collection in COLLECTIONS:
        kind = collection[:-1] if collection.endswith("s") else collection
        for raw in normalized.get(collection, []):
            item = deepcopy(dict(raw))
            item["kind"] = kind
            item["sources"] = [
                {"id": str(source_id), **deepcopy(dict(sources[str(source_id)]))}
                for source_id in item.get("source_ids", [])
            ]
            result[str(item["id"])] = item
    return result


def resolve_grounding_refs(
    value: Mapping[str, Any] | None,
    refs: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    index = grounding_index(value)
    resolved: list[dict[str, Any]] = []
    for ref in refs:
        key = str(ref)
        if key not in index:
            raise ValueError(f"unknown grounding reference: {key}")
        resolved.append(deepcopy(index[key]))
    return resolved


def compact_grounding(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the auditable subset safe to carry through feeds and the dashboard."""

    result: list[dict[str, Any]] = []
    for row in rows:
        result.append(
            {
                key: deepcopy(value)
                for key, value in row.items()
                if key
                in {
                    "id",
                    "kind",
                    "text",
                    "label",
                    "speaker",
                    "subject",
                    "candidate",
                    "status",
                    "as_of",
                    "sources",
                }
            }
        )
    return result
