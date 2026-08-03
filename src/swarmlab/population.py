from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from .models import Agent, PopulationRecord, clamp
from .text import hashed_embedding


RACE_CODES = {
    "1": "white_alone",
    "2": "black_alone",
    "3": "american_indian_alaska_native_alone",
    "4": "alaska_native_alone",
    "5": "american_indian_alone",
    "6": "asian_alone",
    "7": "native_hawaiian_pacific_islander_alone",
    "8": "other_alone",
    "9": "two_or_more_races",
}

EMPLOYMENT_CODES = {
    "1": "civilian_at_work",
    "2": "civilian_absent",
    "3": "unemployed",
    "4": "armed_forces_at_work",
    "5": "armed_forces_absent",
    "6": "not_in_labor_force",
}


def _number(value: str | None, default: float = 0.0) -> float:
    try:
        return float(value or default)
    except (TypeError, ValueError):
        return default


def _age_band(age: float) -> str:
    if age < 18:
        return "under_18"
    if age < 25:
        return "18_24"
    if age < 35:
        return "25_34"
    if age < 45:
        return "35_44"
    if age < 55:
        return "45_54"
    if age < 65:
        return "55_64"
    return "65_plus"


def _education_band(code: float) -> str:
    if code <= 15:
        return "less_than_high_school"
    if code <= 17:
        return "high_school"
    if code <= 20:
        return "some_college_or_associate"
    if code == 21:
        return "bachelors"
    return "graduate_or_professional"


def _income_band(income: float) -> str:
    if income < 0:
        return "negative"
    if income < 25_000:
        return "0_24999"
    if income < 50_000:
        return "25000_49999"
    if income < 100_000:
        return "50000_99999"
    if income < 200_000:
        return "100000_199999"
    return "200000_plus"


def decode_pums_row(row: Mapping[str, str]) -> PopulationRecord | None:
    """Decode the small, documented subset of ACS PUMS used by SwarmLab."""

    age = _number(row.get("AGEP"), -1)
    weight = _number(row.get("PWGTP"), 0)
    if age < 18 or weight <= 0:
        return None
    hispanic_code = int(_number(row.get("HISP"), 1))
    grade_enrolled = row.get("SCHG", "").strip()
    if grade_enrolled in {"15", "16"}:
        student = "college"
    elif grade_enrolled:
        student = "other_school"
    else:
        student = "not_enrolled"
    traits = {
        "age_band": _age_band(age),
        "sex": {"1": "male", "2": "female"}.get(row.get("SEX", ""), "unknown"),
        "race": RACE_CODES.get(row.get("RAC1P", ""), "unknown"),
        "hispanic": "yes" if hispanic_code > 1 else "no",
        "education": _education_band(_number(row.get("SCHL"), 0)),
        "income_band": _income_band(_number(row.get("PINCP"), 0)),
        "employment": EMPLOYMENT_CODES.get(row.get("ESR", ""), "unknown"),
        "student": student,
        "state": row.get("ST", "unknown") or "unknown",
        "puma": row.get("PUMA", "unknown") or "unknown",
    }
    source_id = row.get("SERIALNO", "")
    return PopulationRecord(weight=weight, traits=traits, source_id=source_id)


def load_pums_csv(path: str | Path) -> list[PopulationRecord]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"AGEP", "PWGTP"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"PUMS input is missing columns: {', '.join(sorted(missing))}")
        records = [record for row in reader if (record := decode_pums_row(row))]
    if not records:
        raise ValueError("PUMS input contains no positive-weight adult person records")
    return records


def load_composition_json(path: str | Path) -> tuple[list[PopulationRecord], dict[str, object]]:
    """Expand an aggregate composition into weighted joint records.

    Explicit segments preserve the supplied joint structure. Additional margins are
    crossed independently, which is transparent and cheap but must not be mistaken
    for an empirically estimated joint distribution.
    """

    with Path(path).open(encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("composition input must contain a JSON object")
    raw_segments = document.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("composition input needs a non-empty segments list")
    margins = document.get("independent_margins", {})
    if not isinstance(margins, dict):
        raise ValueError("independent_margins must be an object")

    normalized_margins: list[tuple[str, list[tuple[str, float]]]] = []
    for trait, values in margins.items():
        if not isinstance(values, dict) or not values:
            raise ValueError(f"margin {trait} must be a non-empty object")
        weighted_values = [(str(value), float(weight)) for value, weight in values.items()]
        total = sum(weight for _, weight in weighted_values)
        if total <= 0:
            raise ValueError(f"margin {trait} has no positive mass")
        normalized_margins.append(
            (str(trait), [(value, weight / total) for value, weight in weighted_values])
        )

    records: list[PopulationRecord] = []
    source_total = sum(float(segment.get("weight", 0)) for segment in raw_segments)
    target_total = float(document.get("target_population", source_total))
    scale = target_total / source_total if source_total > 0 else 0
    if scale <= 0:
        raise ValueError("composition segments have no positive weight")
    margin_choices = [values for _, values in normalized_margins]
    for position, segment in enumerate(raw_segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("traits"), dict):
            raise ValueError(f"segment {position} needs a traits object")
        base_weight = float(segment.get("weight", 0)) * scale
        if base_weight <= 0:
            continue
        combinations = itertools.product(*margin_choices) if margin_choices else [()]
        for combination in combinations:
            traits = {str(key): str(value) for key, value in segment["traits"].items()}
            weight = base_weight
            for (trait, _), (value, share) in zip(normalized_margins, combination):
                if trait in traits:
                    raise ValueError(
                        f"segment {position} duplicates independent margin trait {trait}"
                    )
                traits[trait] = value
                weight *= share
            records.append(
                PopulationRecord(
                    weight=weight,
                    traits=traits,
                    interest_text=str(segment.get("interest_text", "")),
                    source_id=f"segment-{position}",
                )
            )
    metadata = {
        "name": document.get("name", Path(path).stem),
        "universe": document.get("universe", "unspecified"),
        "target_population": target_total,
        "sources": document.get("sources", []),
        "assumptions": document.get("assumptions", []),
        "facts_not_used_as_agent_traits": document.get("facts_not_used_as_agent_traits", {}),
        "joint_distribution_note": (
            "Segments are explicit joints; independent_margins are crossed under an "
            "independence assumption. Replace with raked local PUMS for production."
        ),
    }
    return records, metadata


def load_population(path: str | Path) -> tuple[list[PopulationRecord], dict[str, object]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return load_composition_json(path)
    return load_pums_csv(path), {
        "name": path.stem,
        "universe": "ACS PUMS adult person records",
        "joint_distribution_note": "Joint traits come from weighted PUMS person records.",
    }


def _rule_matches(traits: Mapping[str, str], rule: Mapping[str, object]) -> bool:
    expected = rule.get("when", {})
    if not isinstance(expected, Mapping):
        return False
    return all(traits.get(str(key)) == str(value) for key, value in expected.items())


def apply_weight_adjustments(
    records: Iterable[PopulationRecord], adjustments: Iterable[Mapping[str, object]]
) -> list[PopulationRecord]:
    """Apply explicit multiplicative presence/sampling assumptions to source weights."""

    rules = list(adjustments)
    adjusted: list[PopulationRecord] = []
    for record in records:
        factor = 1.0
        for rule in rules:
            if _rule_matches(record.traits, rule):
                rule_factor = float(rule.get("factor", 1.0))
                if not 0.0 <= rule_factor <= 1.0:
                    raise ValueError("population adjustment factors must be between 0 and 1")
                factor *= rule_factor
        weight = record.weight * factor
        if weight > 0:
            adjusted.append(
                PopulationRecord(
                    weight=weight,
                    traits=dict(record.traits),
                    interest_text=record.interest_text,
                    source_id=record.source_id,
                )
            )
    if not adjusted:
        raise ValueError("population adjustments removed the entire population")
    return adjusted


def _interest_text(
    traits: Mapping[str, str], interest_rules: Iterable[Mapping[str, object]]
) -> str:
    topics = [
        str(rule.get("text", ""))
        for rule in interest_rules
        if _rule_matches(traits, rule) and rule.get("text")
    ]
    return " ".join(topics) or "community services jobs housing health education transportation"


def _prior_mean(
    traits: Mapping[str, str], baseline: float, segment_effects: Iterable[Mapping[str, object]]
) -> float:
    mean = baseline
    for effect in segment_effects:
        trait = str(effect.get("trait", ""))
        if traits.get(trait) == str(effect.get("value", "")):
            mean += float(effect.get("delta", 0.0))
    return clamp(mean)


def _stable_signature(record: PopulationRecord) -> str:
    fields = "|".join(f"{key}={value}" for key, value in sorted(record.traits.items()))
    return hashlib.sha256(fields.encode("utf-8")).hexdigest()[:16]


def build_population(
    records: Iterable[PopulationRecord],
    count: int,
    *,
    seed: int = 1,
    baseline_mean: float = 0.0,
    baseline_sd: float = 0.22,
    segment_effects: Iterable[Mapping[str, object]] = (),
    interest_rules: Iterable[Mapping[str, object]] = (),
    weight_adjustments: Iterable[Mapping[str, object]] = (),
) -> list[Agent]:
    """Systematically sample weighted records into equal-expansion agents.

    Systematic probability-proportional-to-size sampling keeps the simulation small
    while preserving the source sample's joint trait combinations.
    """

    if count <= 0:
        raise ValueError("agent count must be positive")
    records = apply_weight_adjustments(records, weight_adjustments)
    grouped: dict[str, PopulationRecord] = {}
    weights: defaultdict[str, float] = defaultdict(float)
    for record in records:
        if record.weight <= 0:
            continue
        signature = _stable_signature(record)
        grouped.setdefault(signature, record)
        weights[signature] += record.weight
    if not weights:
        raise ValueError("population has no positive source weights")

    ordered = sorted(grouped)
    total_weight = sum(weights[signature] for signature in ordered)
    step = total_weight / count
    rng = random.Random(seed)
    target = rng.random() * step
    source_index = 0
    cumulative = weights[ordered[source_index]]
    selected: list[PopulationRecord] = []
    for _ in range(count):
        while target >= cumulative and source_index < len(ordered) - 1:
            source_index += 1
            cumulative += weights[ordered[source_index]]
        selected.append(grouped[ordered[source_index]])
        target += step

    agent_weight = total_weight / count
    effects = list(segment_effects)
    rules = list(interest_rules)
    agents: list[Agent] = []
    for index, record in enumerate(selected):
        prior = _prior_mean(record.traits, baseline_mean, effects)
        opinion = clamp(rng.gauss(prior, baseline_sd))
        interest_text = record.interest_text or _interest_text(record.traits, rules)
        agents.append(
            Agent(
                id=f"synthetic-{index:06d}",
                weight=agent_weight,
                traits=dict(record.traits),
                opinion=opinion,
                initial_opinion=opinion,
                confidence=rng.uniform(0.35, 0.8),
                susceptibility=rng.uniform(0.08, 0.32),
                activity=rng.uniform(0.55, 1.35),
                interests=hashed_embedding(interest_text),
                interest_text=interest_text,
            )
        )
    return agents
