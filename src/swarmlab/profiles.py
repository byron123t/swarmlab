from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import NormalDist
from typing import Any

from .models import Agent, PopulationRecord
from .population import apply_weight_adjustments


AGE_ORDER = {
    "18_24|college": 0,
    "18_24|not_enrolled": 1,
    "25_34|college": 2,
    "25_34|not_enrolled": 3,
    "35_44|not_enrolled": 4,
    "45_54|not_enrolled": 5,
    "55_64|not_enrolled": 6,
    "65_plus|not_enrolled": 7,
}

RACE_ORDER = {
    "white_alone": 0,
    "black_alone": 1,
    "asian_alone": 2,
    "two_or_more_races": 3,
    "other_combined": 4,
}

AGE_LABELS = {
    "18_24|college": "18–24 college-enrolled",
    "18_24|not_enrolled": "18–24 nonstudent",
    "25_34|college": "25–34 college-enrolled",
    "25_34|not_enrolled": "25–34 nonstudent",
    "35_44|not_enrolled": "35–44",
    "45_54|not_enrolled": "45–54",
    "55_64|not_enrolled": "55–64",
    "65_plus|not_enrolled": "65+",
}

RACE_LABELS = {
    "white_alone": "White",
    "black_alone": "Black",
    "asian_alone": "Asian",
    "two_or_more_races": "multiracial",
    "other_combined": "other-race",
}


def _race_bucket(value: str) -> str:
    if value in {
        "white_alone",
        "black_alone",
        "asian_alone",
        "two_or_more_races",
    }:
        return value
    return "other_combined"


def _age_student_bucket(traits: Mapping[str, str]) -> str:
    age = traits.get("age_band", "unknown")
    student = traits.get("student", "not_enrolled")
    if age not in {"18_24", "25_34"}:
        student = "not_enrolled"
    return f"{age}|{student}"


def profile_key(traits: Mapping[str, str]) -> tuple[str, str]:
    return _age_student_bucket(traits), _race_bucket(traits.get("race", "unknown"))


def profile_id(key: tuple[str, str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")
    return f"aa-{slug}"


def _weighted_distribution(
    rows: Iterable[tuple[PopulationRecord, float]], trait: str
) -> list[dict[str, Any]]:
    groups: defaultdict[str, float] = defaultdict(float)
    total = 0.0
    for record, weight in rows:
        groups[record.traits.get(trait, "unknown")] += weight
        total += weight
    if total <= 0:
        return []
    return [
        {"value": value, "share": weight / total}
        for value, weight in sorted(groups.items())
        if weight > 0
    ]


def _wilson_interval(p: float, n: int, confidence: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def build_profile_catalog(
    records: Iterable[PopulationRecord],
    adjustments: Iterable[Mapping[str, object]] = (),
    *,
    swarm_size: int = 600,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Build transparent demographic archetypes from an adjusted composition.

    Profiles are aggregate cells, never synthetic named individuals. The exact modeled
    shares come from the scenario weights. Intervals only describe finite-swarm
    approximation error and deliberately exclude source and model uncertainty.
    """

    if swarm_size <= 0:
        raise ValueError("swarm_size must be positive")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    adjusted = apply_weight_adjustments(records, adjustments)
    total = sum(record.weight for record in adjusted)
    grouped: defaultdict[tuple[str, str], list[tuple[PopulationRecord, float]]] = (
        defaultdict(list)
    )
    for record in adjusted:
        grouped[profile_key(record.traits)].append((record, record.weight))

    profiles: list[dict[str, Any]] = []
    for key, rows in sorted(
        grouped.items(),
        key=lambda item: (
            AGE_ORDER.get(item[0][0], 999),
            RACE_ORDER.get(item[0][1], 999),
            item[0],
        ),
    ):
        weight = sum(row_weight for _, row_weight in rows)
        share = weight / total
        low, high = _wilson_interval(share, swarm_size, confidence)
        interest_weights: defaultdict[str, float] = defaultdict(float)
        for record, row_weight in rows:
            if record.interest_text:
                interest_weights[record.interest_text] += row_weight
        interest_text = max(interest_weights, key=interest_weights.get) if interest_weights else ""
        age_label = AGE_LABELS.get(key[0], key[0].replace("_", " "))
        race_label = RACE_LABELS.get(key[1], key[1].replace("_", " "))
        profiles.append(
            {
                "id": profile_id(key),
                "label": f"{age_label}, {race_label}",
                "traits": {
                    "age_student_group": key[0],
                    "race_group": key[1],
                },
                "modeled_share": share,
                "represented_population": weight,
                "expected_swarm_agents": share * swarm_size,
                "finite_swarm_interval": {
                    "confidence": confidence,
                    "low": low,
                    "high": high,
                    "standard_error": math.sqrt(share * (1.0 - share) / swarm_size),
                },
                "within_profile_distributions": {
                    trait: _weighted_distribution(rows, trait)
                    for trait in ("sex", "hispanic", "nativity", "home_language", "race")
                },
                "representative_topics": list(dict.fromkeys(interest_text.split())),
                "description": (
                    f"Aggregate synthetic archetype for {age_label.lower()}, "
                    f"{race_label.lower()} residents in the modeled summer audience."
                ),
            }
        )

    return {
        "schema": "swarmlab-demographic-archetypes-v1",
        "profile_count": len(profiles),
        "represented_population": total,
        "swarm_size": swarm_size,
        "profiles": profiles,
        "uncertainty": {
            "interval": "Wilson score interval for a finite independently sampled swarm",
            "confidence": confidence,
            "covers": "Monte Carlo representation error at the configured swarm size",
            "does_not_cover": [
                "ACS or Census source sampling error",
                "summer-presence adjustment error",
                "independence assumptions between supplied margins",
                "political-opinion or behavioral-model error",
            ],
        },
        "warnings": [
            "Profiles are aggregate synthetic cells, not real residents or targeting records.",
            "Race and age/student structure are crossed; other displayed traits retain the supplied within-cell distributions.",
            "Political sentiment is intentionally absent from the demographic catalog and must come from explicit priors or observations.",
        ],
    }


def _weighted_quantile(values: list[tuple[float, float]], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    threshold = sum(weight for _, weight in ordered) * quantile
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def profile_sentiment(agents: Iterable[Agent]) -> dict[str, dict[str, Any]]:
    """Summarize the live modeled opinion distribution inside each archetype."""

    groups: defaultdict[tuple[str, str], list[Agent]] = defaultdict(list)
    for agent in agents:
        groups[profile_key(agent.traits)].append(agent)
    result: dict[str, dict[str, Any]] = {}
    for key, members in groups.items():
        total = sum(agent.weight for agent in members)
        mean = sum(agent.weight * agent.opinion for agent in members) / total
        variance = sum(
            agent.weight * (agent.opinion - mean) ** 2 for agent in members
        ) / total
        sd = math.sqrt(variance)
        effective_n = len(members)
        se = sd / math.sqrt(effective_n) if effective_n else 0.0
        opinions = [(agent.opinion, agent.weight) for agent in members]
        result[profile_id(key)] = {
            "sampled_agents": effective_n,
            "represented_population": total,
            "mean_opinion": mean,
            "standard_deviation": sd,
            "mean_95_interval": [max(-1.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se)],
            "quantiles": {
                "p10": _weighted_quantile(opinions, 0.10),
                "p25": _weighted_quantile(opinions, 0.25),
                "p50": _weighted_quantile(opinions, 0.50),
                "p75": _weighted_quantile(opinions, 0.75),
                "p90": _weighted_quantile(opinions, 0.90),
            },
            "race_axis_distribution": {
                "negative_lean": sum(
                    agent.weight for agent in members if agent.opinion < -0.2
                )
                / total,
                "undecided": sum(
                    agent.weight for agent in members if -0.2 <= agent.opinion <= 0.2
                )
                / total,
                "positive_lean": sum(
                    agent.weight for agent in members if agent.opinion > 0.2
                )
                / total,
            },
        }
    return result
