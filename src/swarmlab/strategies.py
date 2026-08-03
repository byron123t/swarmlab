from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .grounding import compact_grounding, resolve_grounding_refs, validate_grounding


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def load_strategy_library(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        library = json.load(handle)
    if not isinstance(library, dict):
        raise ValueError("strategy library must be a JSON object")
    candidates = library.get("candidates")
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("strategy library needs a candidates object")
    return library


def _load_json_value(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _expand_component_files(
    scenario: Mapping[str, Any], scenario_directory: Path
) -> dict[str, Any]:
    value = deepcopy(dict(scenario))
    files = value.get("component_files", {})
    if files is None:
        files = {}
    if not isinstance(files, Mapping):
        raise ValueError("component_files must be an object")
    shorthands = {
        "race_file": "race",
        "locale_file": "locale",
        "grounding_file": "grounding",
        "persona_priors_file": "persona_priors",
        "campaign_events_file": "campaign_events",
    }
    configured = {str(key): raw_path for key, raw_path in files.items()}
    for field, component in shorthands.items():
        if value.get(field):
            configured[component] = value[field]
    allowed = {
        "race",
        "locale",
        "timeline",
        "baseline",
        "initial_persona_survey",
        "initial_poll",
        "incumbency",
        "voting",
        "polling",
        "routine_life",
        "media",
        "llm_society",
        "social_diffusion",
        "run_variation",
        "population_adjustments",
        "segment_effects",
        "interest_rules",
        "interventions",
        "grounding",
        "persona_priors",
        "campaign_events",
    }
    for component, raw_path in configured.items():
        if component not in allowed:
            raise ValueError(f"unsupported scenario component file: {component}")
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = scenario_directory / path
        value[component] = _load_json_value(path.resolve())
    return value


def _package_index(library: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for candidate_id, candidate in library.get("candidates", {}).items():
        if not isinstance(candidate, dict):
            continue
        packages = candidate.get("packages", [])
        if not isinstance(packages, list):
            raise ValueError(f"strategy packages for {candidate_id} must be a list")
        for raw in packages:
            if not isinstance(raw, dict) or not raw.get("id"):
                raise ValueError(f"strategy package for {candidate_id} needs an id")
            key = f"{candidate_id}.{raw['id']}"
            if key in result:
                raise ValueError(f"duplicate strategy package: {key}")
            package = deepcopy(raw)
            package["candidate"] = str(candidate_id)
            package["candidate_name"] = candidate.get("name", candidate_id)
            package["slogan"] = candidate.get("slogan", "")
            result[key] = package
    return result


def _creative_index(
    packages: Mapping[str, Mapping[str, Any]],
    library: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for package_key, package in packages.items():
        creatives = package.get("creatives", [])
        if creatives and not isinstance(creatives, list):
            raise ValueError(f"strategy creatives for {package_key} must be a list")
        if not creatives:
            creatives = [
                {
                    "id": "default",
                    "creative_type": "policy_promotion",
                    "channel": "image",
                    "feed_variants": package.get("feed_variants", []),
                    "media_prompt": package.get("media_prompt", ""),
                }
            ]
        for raw in creatives:
            if not isinstance(raw, Mapping) or not raw.get("id"):
                raise ValueError(f"creative for {package_key} needs an id")
            creative = deepcopy(dict(raw))
            key = f"{package_key}.{creative['id']}"
            if key in result:
                raise ValueError(f"duplicate strategy creative: {key}")
            creative["key"] = key
            creative["package"] = package_key
            creative["candidate"] = package["candidate"]
            creative["candidate_name"] = package["candidate_name"]
            creative.setdefault("headline", package.get("headline", package_key))
            creative.setdefault("frame", package.get("frame", ""))
            creative.setdefault("feed_variants", package.get("feed_variants", []))
            creative.setdefault("media_prompt", package.get("media_prompt", ""))
            creative.setdefault("channel", "image")
            creative.setdefault("creative_type", "policy_promotion")
            result[key] = creative
    if library:
        for candidate_id, candidate in library.get("candidates", {}).items():
            if not isinstance(candidate, Mapping):
                continue
            top_level = candidate.get("creatives", [])
            if not isinstance(top_level, list):
                raise ValueError(f"candidate creatives for {candidate_id} must be a list")
            for raw in top_level:
                if not isinstance(raw, Mapping) or not raw.get("id"):
                    raise ValueError(f"candidate creative for {candidate_id} needs an id")
                raw_package = str(raw.get("package", ""))
                package_key = (
                    raw_package
                    if raw_package.startswith(f"{candidate_id}.")
                    else f"{candidate_id}.{raw_package}"
                )
                if package_key not in packages:
                    raise ValueError(
                        f"candidate creative {candidate_id}.{raw['id']} has unknown package {raw_package}"
                    )
                package = packages[package_key]
                creative = deepcopy(dict(raw))
                key = f"{candidate_id}.{creative['id']}"
                if key in result:
                    raise ValueError(f"duplicate strategy creative: {key}")
                creative["key"] = key
                creative["package"] = package_key
                creative["candidate"] = str(candidate_id)
                creative["candidate_name"] = package["candidate_name"]
                creative.setdefault("headline", package.get("headline", package_key))
                creative.setdefault("frame", package.get("frame", ""))
                creative.setdefault("feed_variants", package.get("feed_variants", []))
                creative.setdefault("media_prompt", package.get("media_prompt", ""))
                creative.setdefault("channel", "text")
                creative.setdefault("creative_type", "policy_promotion")
                result[key] = creative
    return result


def _creative_refs(creative: Mapping[str, Any]) -> list[str]:
    refs: list[str] = []
    for field in (
        "fact_refs",
        "claim_refs",
        "quote_refs",
        "endorsement_refs",
        "place_refs",
        "event_refs",
    ):
        values = creative.get(field, [])
        if not isinstance(values, list):
            raise ValueError(f"creative {creative.get('key')} {field} must be a list")
        refs.extend(str(value) for value in values)
    return list(dict.fromkeys(refs))


def _validate_creative_grounding(
    creative: Mapping[str, Any], grounding: Mapping[str, Any]
) -> list[dict[str, Any]]:
    refs = _creative_refs(creative)
    kind = str(creative.get("creative_type", "policy_promotion"))
    negative_kinds = {
        "policy_contrast",
        "record_critique",
        "attack",
        "attack_poster",
        "rebuttal",
    }
    if kind in negative_kinds and not any(
        creative.get(field)
        for field in ("fact_refs", "claim_refs", "quote_refs")
    ):
        raise ValueError(
            f"negative creative {creative.get('key')} needs a fact, claim, or quote reference"
        )
    if kind == "endorsement" and not creative.get("endorsement_refs"):
        raise ValueError(
            f"endorsement creative {creative.get('key')} needs endorsement_refs"
        )
    return compact_grounding(resolve_grounding_refs(grounding, refs)) if refs else []


def _idea_fields(key: str, package: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    ideas = package.get("ideas", [])
    if not isinstance(ideas, list) or not ideas:
        raise ValueError(f"strategy package {key} needs ideas")
    ids: list[str] = []
    texts: list[str] = []
    for position, idea in enumerate(ideas):
        if not isinstance(idea, dict) or not idea.get("text"):
            raise ValueError(f"idea {position} in {key} needs text")
        idea_id = str(idea.get("id", f"idea-{position}"))
        ids.append(f"{key}:{idea_id}")
        texts.append(str(idea["text"]))
    return ids, texts


def _candidate_briefs(library: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build symmetric, non-promotional candidate evidence for resident context.

    Briefs include every configured package for every candidate, independent of
    the campaign schedule.  They are context, not interventions: merely loading a
    brief must never change an agent's opinion.
    """

    briefs: dict[str, dict[str, Any]] = {}
    for candidate_id, raw_candidate in library.get("candidates", {}).items():
        if not isinstance(raw_candidate, Mapping):
            continue
        packages: list[dict[str, Any]] = []
        for raw_package in raw_candidate.get("packages", []):
            if not isinstance(raw_package, Mapping):
                continue
            ideas = []
            for raw_idea in raw_package.get("ideas", []):
                if not isinstance(raw_idea, Mapping) or not raw_idea.get("text"):
                    continue
                ideas.append(
                    {
                        "id": str(raw_idea.get("id", "idea")),
                        "text": str(raw_idea["text"]),
                        "topics": [
                            str(topic) for topic in raw_idea.get("topics", [])
                        ],
                    }
                )
            packages.append(
                {
                    "id": str(raw_package.get("id", "package")),
                    "headline": str(raw_package.get("headline", "")),
                    "frame": str(raw_package.get("frame", "")),
                    "ideas": ideas,
                }
            )
        briefs[str(candidate_id)] = {
            "id": str(candidate_id),
            "name": str(raw_candidate.get("name", candidate_id)),
            "slogan": str(raw_candidate.get("slogan", "")),
            "biography": str(raw_candidate.get("biography", "")),
            "evidence_kind": "candidate_supplied_self_description",
            "interpretation_note": (
                "Policy and biography material attributed to this candidate; "
                "not an independent endorsement or finding."
            ),
            "packages": packages,
        }
    return briefs


def expand_strategy_scenario(
    scenario: Mapping[str, Any], scenario_directory: Path
) -> dict[str, Any]:
    """Expand scheduled strategy packages into ordinary auditable interventions."""

    value = _expand_component_files(scenario, scenario_directory)
    library_name = value.get("strategy_library")
    if not library_name:
        return value
    library_path = Path(str(library_name))
    if not library_path.is_absolute():
        library_path = scenario_directory / library_path
    library = load_strategy_library(library_path.resolve())
    packages = _package_index(library)
    creatives = _creative_index(packages, library)
    grounding = validate_grounding(value.get("grounding"))
    value["grounding"] = grounding
    schedule = value.get("strategy_schedule", [])
    if not isinstance(schedule, list):
        raise ValueError("strategy_schedule must be a list")
    interventions = value.setdefault("interventions", [])
    if not isinstance(interventions, list):
        raise ValueError("interventions must be a list")

    manifest: list[dict[str, Any]] = []
    first_round: dict[str, int] = {}
    first_intervention: dict[str, str] = {}
    media = value.setdefault("media", {})
    if media is None:
        media = {}
        value["media"] = media
    if not isinstance(media, dict):
        raise ValueError("media must be an object")
    media_items = media.setdefault("items", [])
    if not isinstance(media_items, list):
        raise ValueError("media.items must be a list")
    configured_media_objects = {id(row) for row in media_items if isinstance(row, dict)}
    claimed_explicit_media: set[int] = set()
    for position, event in enumerate(schedule):
        if not isinstance(event, dict):
            raise ValueError(f"strategy schedule item {position} must be an object")
        creative_key = str(event.get("creative", ""))
        key = str(event.get("package", ""))
        if creative_key:
            if creative_key not in creatives:
                raise ValueError(f"unknown strategy creative: {creative_key}")
            creative = creatives[creative_key]
            key = str(creative["package"])
        else:
            if key not in packages:
                raise ValueError(f"unknown strategy package: {key}")
            package_creatives = [
                row for row in creatives.values() if row["package"] == key
            ]
            requested_type = event.get("creative_type")
            creative = next(
                (
                    row
                    for row in package_creatives
                    if requested_type and row.get("creative_type") == requested_type
                ),
                package_creatives[0],
            )
            creative_key = str(creative["key"])
        package = packages[key]
        round_number = int(event.get("round", 1))
        variants = creative.get("feed_variants", [])
        if not isinstance(variants, list) or not variants:
            raise ValueError(f"strategy creative {creative_key} needs feed_variants")
        variant_index = int(event.get("variant", position)) % len(variants)
        idea_ids, ideas = _idea_fields(key, package)
        resolved_grounding = _validate_creative_grounding(creative, grounding)
        intervention_id = str(
            event.get("id", f"strategy-{_slug(creative_key)}-r{round_number}")
        )
        channel = str(event.get("channel", creative.get("channel", "image")))
        creative_type = str(creative.get("creative_type", "policy_promotion"))
        source_refs = [row["id"] for row in resolved_grounding]
        media_id = (
            str(event.get("media_id", f"media-{_slug(creative_key)}-r{round_number}"))
            if channel == "image"
            else None
        )
        interventions.append(
            {
                "id": intervention_id,
                "round": round_number,
                "source": "user-supplied-candidate-strategy",
                "content_kind": (
                    "candidate_strategy_image"
                    if channel == "image"
                    else "candidate_strategy_text"
                ),
                "candidate": package["candidate"],
                "strategy_package": key,
                "creative_id": creative_key,
                "creative_type": creative_type,
                "headline": creative.get("headline", package.get("headline", key)),
                "text": str(variants[variant_index]),
                "stance": float(creative.get("stance", package.get("stance", 0.0))),
                "intensity": float(
                    creative.get("intensity", package.get("intensity", 0.15))
                ),
                "credibility": float(
                    event.get("credibility", creative.get("credibility", 0.56))
                ),
                "reach": float(
                    event.get(
                        "reach", creative.get("reach", package.get("reach", 0.42))
                    )
                ),
                "media_id": f"image:{media_id}" if media_id else None,
                "idea_ids": idea_ids,
                "ideas": ideas,
                "source_refs": source_refs,
                "grounding": resolved_grounding,
            }
        )
        first_round.setdefault(key, round_number)
        first_intervention.setdefault(key, intervention_id)
        if media_id:
            explicit_media = next(
                (
                    row
                    for row in media_items
                    if isinstance(row, dict)
                    and id(row) in configured_media_objects
                    and id(row) not in claimed_explicit_media
                    and (
                        str(row.get("creative", "")) == creative_key
                        or (
                            not row.get("creative")
                            and str(row.get("strategy_package", "")) == key
                        )
                    )
                ),
                None,
            )
            media_payload = {
                    "id": media_id,
                    "round": round_number,
                    "intervention_id": intervention_id,
                    "candidate": package["candidate"],
                    "strategy_package": key,
                    "creative_id": creative_key,
                    "creative_type": creative_type,
                    "caption": creative.get(
                        "headline", package.get("headline", creative_key)
                    ),
                    "feed_text": str(variants[variant_index]),
                    "prompt": str(creative.get("media_prompt", "")),
                    "reference_image": creative.get("reference_image"),
                    "stance": float(
                        creative.get("stance", package.get("stance", 0.0))
                    ),
                    "intensity": float(
                        creative.get("intensity", package.get("intensity", 0.15))
                    ),
                    "idea_ids": idea_ids,
                    "ideas": ideas,
                    "source_refs": source_refs,
                    "grounding": resolved_grounding,
                }
            if explicit_media is not None:
                claimed_explicit_media.add(id(explicit_media))
                configured = deepcopy(explicit_media)
                explicit_media.clear()
                explicit_media.update(media_payload)
                explicit_media.update(configured)
                media_id = str(explicit_media["id"])
                interventions[-1]["media_id"] = f"image:{media_id}"
            else:
                media_items.append(media_payload)
        manifest.append(
            {
                "id": intervention_id,
                "round": round_number,
                "package": key,
                "creative_id": creative_key,
                "creative_type": creative_type,
                "channel": channel,
                "candidate": package["candidate"],
                "headline": creative.get("headline", package.get("headline", key)),
                "frame": creative.get("frame", package.get("frame", "")),
                "text": str(variants[variant_index]),
                "idea_ids": idea_ids,
                "ideas": ideas,
                "media_id": media_id,
                "source_refs": source_refs,
                "grounding": resolved_grounding,
            }
        )

    if isinstance(media, dict):
        items = media.get("items", [])
        if not isinstance(items, list):
            raise ValueError("media.items must be a list")
        for item in items:
            if not isinstance(item, dict) or not item.get("strategy_package"):
                continue
            key = str(item["strategy_package"])
            if key not in packages:
                raise ValueError(f"unknown media strategy package: {key}")
            package = packages[key]
            idea_ids, ideas = _idea_fields(key, package)
            item.setdefault("id", f"media-{_slug(key)}")
            item.setdefault("round", first_round.get(key, 1))
            item.setdefault("intervention_id", first_intervention.get(key))
            item.setdefault("candidate", package["candidate"])
            item.setdefault("stance", package.get("stance", 0.0))
            item.setdefault("intensity", package.get("intensity", 0.15))
            item.setdefault("caption", package.get("headline", key))
            item.setdefault("prompt", package.get("media_prompt", ""))
            item["idea_ids"] = idea_ids
            item["ideas"] = ideas

    value["strategy_manifest"] = manifest
    value["candidate_briefs"] = _candidate_briefs(library)
    value["strategy_source"] = library.get("source", {})
    value["strategy_library_resolved"] = str(library_path.resolve())
    return value
