from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from statistics import NormalDist
from typing import Any

from .models import Agent, PopulationRecord
from .population import apply_weight_adjustments


DEFAULT_TRAITS = (
    "age_band",
    "student",
    "student_level",
    "race",
    "sex",
    "hispanic",
    "nativity",
    "home_language",
)


def _matches(traits: Mapping[str, str], condition: Mapping[str, Any]) -> bool:
    for raw_key, raw_expected in condition.items():
        value = traits.get(str(raw_key), "unknown")
        expected = raw_expected
        if isinstance(expected, Mapping) and "in" in expected:
            expected = expected["in"]
        if isinstance(expected, (list, tuple, set)):
            if value not in {str(item) for item in expected}:
                return False
        elif value != str(expected):
            return False
    return True


def _record_share(
    records: Iterable[PopulationRecord], condition: Mapping[str, Any]
) -> tuple[float, float]:
    rows = list(records)
    total = sum(row.weight for row in rows)
    matched = sum(row.weight for row in rows if _matches(row.traits, condition))
    return matched, matched / total if total else 0.0


def _agent_share(
    agents: Iterable[Agent], condition: Mapping[str, Any]
) -> tuple[int, float, float]:
    rows = list(agents)
    matched_rows = [row for row in rows if _matches(row.traits, condition)]
    total_weight = sum(row.weight for row in rows)
    matched_weight = sum(row.weight for row in matched_rows)
    return (
        len(matched_rows),
        matched_weight,
        matched_weight / total_weight if total_weight else 0.0,
    )


def _profile_share(
    profiles: Iterable[Mapping[str, Any]], condition: Mapping[str, Any]
) -> tuple[int, float, float]:
    rows = list(profiles)
    total_agents = sum(int(row.get("agent_count", 0)) for row in rows)
    total_population = sum(float(row.get("represented_population", 0.0)) for row in rows)
    matching = [
        row
        for row in rows
        if _matches(
            row.get("demographics", {})
            if isinstance(row.get("demographics"), Mapping)
            else {},
            condition,
        )
    ]
    count = sum(int(row.get("agent_count", 0)) for row in matching)
    represented = sum(float(row.get("represented_population", 0.0)) for row in matching)
    share = represented / total_population if total_population else (
        count / total_agents if total_agents else 0.0
    )
    return count, represented, share


def _wilson_interval(successes: int, n: int, confidence: float) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = successes / n
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _diagnostic_tolerance(target_share: float, n: int, confidence: float) -> float:
    if n <= 0:
        return 1.0
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    return max(1.0 / n, z * math.sqrt(target_share * (1.0 - target_share) / n))


def _audit_row(
    *,
    condition: Mapping[str, Any],
    baseline: list[PopulationRecord],
    target: list[PopulationRecord],
    agents: list[Agent],
    profiles: list[Mapping[str, Any]],
    confidence: float,
) -> dict[str, Any]:
    baseline_population, baseline_share = _record_share(baseline, condition)
    target_population, target_share = _record_share(target, condition)
    agent_count, represented_population, agent_share = _agent_share(agents, condition)
    persona_count, persona_population, persona_share = _profile_share(profiles, condition)
    tolerance = _diagnostic_tolerance(target_share, len(agents), confidence)
    return {
        "condition": dict(condition),
        "baseline_population": baseline_population,
        "baseline_share": baseline_share,
        "summer_target_population": target_population,
        "summer_target_share": target_share,
        "expected_agents": target_share * len(agents),
        "realized_agents": agent_count,
        "realized_population": represented_population,
        "realized_share": agent_share,
        "agent_error_percentage_points": 100.0 * (agent_share - target_share),
        "agent_95_interval": _wilson_interval(agent_count, len(agents), confidence),
        "diagnostic_tolerance_percentage_points": 100.0 * tolerance,
        "within_finite_swarm_diagnostic": abs(agent_share - target_share) <= tolerance,
        "persona_labeled_agents": persona_count,
        "persona_labeled_population": persona_population,
        "persona_labeled_share": persona_share,
        # Persona weights are the sum of their assigned resident agents. Aggregate
        # assigned-persona demographics therefore preserve the realized resident
        # panel exactly even when one narrative archetype represents members with
        # different secondary traits.
        "persona_assigned_agents": agent_count,
        "persona_assigned_population": represented_population,
        "persona_assigned_share": agent_share,
        "persona_error_percentage_points": 100.0 * (agent_share - target_share),
        "persona_label_error_percentage_points": 100.0
        * (persona_share - target_share),
    }


def build_demographic_audit(
    records: Iterable[PopulationRecord],
    agents: Iterable[Agent],
    persona_catalog: Mapping[str, Any],
    adjustments: Iterable[Mapping[str, object]] = (),
    *,
    config: Mapping[str, Any] | None = None,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare source, summer target, sampled residents, and persona weights."""

    baseline = list(records)
    population = list(agents)
    target = apply_weight_adjustments(baseline, adjustments)
    config = dict(config or {})
    raw_traits = config.get("traits", list(DEFAULT_TRAITS))
    traits = (
        [str(value) for value in raw_traits]
        if isinstance(raw_traits, list)
        else list(DEFAULT_TRAITS)
    )
    profiles = [
        row
        for row in persona_catalog.get("profiles", [])
        if isinstance(row, Mapping)
    ]

    margins: dict[str, list[dict[str, Any]]] = {}
    for trait in traits:
        values = sorted(
            {row.traits.get(trait, "unknown") for row in [*baseline, *target]}
            | {row.traits.get(trait, "unknown") for row in population}
            | {
                str(row.get("demographics", {}).get(trait, "unknown"))
                for row in profiles
                if isinstance(row.get("demographics"), Mapping)
            }
        )
        margins[trait] = [
            {
                "value": value,
                **_audit_row(
                    condition={trait: value},
                    baseline=baseline,
                    target=target,
                    agents=population,
                    profiles=profiles,
                    confidence=confidence,
                ),
            }
            for value in values
        ]

    cohorts: list[dict[str, Any]] = []
    raw_cohorts = config.get("cohorts", [])
    if isinstance(raw_cohorts, list):
        for position, spec in enumerate(raw_cohorts):
            if not isinstance(spec, Mapping) or not isinstance(spec.get("when"), Mapping):
                continue
            cohort_id = str(spec.get("id", f"cohort-{position + 1}"))
            cohorts.append(
                {
                    "id": cohort_id,
                    "label": str(spec.get("label", cohort_id)),
                    "note": str(spec.get("note", "")),
                    **_audit_row(
                        condition=spec["when"],
                        baseline=baseline,
                        target=target,
                        agents=population,
                        profiles=profiles,
                        confidence=confidence,
                    ),
                }
            )

    profile_by_id = {str(row.get("id")): row for row in profiles if row.get("id")}
    assignments = persona_catalog.get("agent_assignments", {})
    assignments = assignments if isinstance(assignments, Mapping) else {}
    raw_fidelity_traits = config.get(
        "persona_fidelity_traits", ["age_band", "student", "race"]
    )
    fidelity_traits = (
        [str(value) for value in raw_fidelity_traits]
        if isinstance(raw_fidelity_traits, list)
        else ["age_band", "student", "race"]
    )
    fidelity: dict[str, dict[str, Any]] = {}
    for trait in fidelity_traits:
        comparable = 0
        matches = 0
        for agent in population:
            profile = profile_by_id.get(str(assignments.get(agent.id, "")))
            demographics = profile.get("demographics", {}) if profile else {}
            if not isinstance(demographics, Mapping) or trait not in demographics:
                continue
            comparable += 1
            matches += int(agent.traits.get(trait) == str(demographics.get(trait)))
        fidelity[trait] = {
            "matched_agents": matches,
            "comparable_agents": comparable,
            "match_rate": matches / comparable if comparable else None,
        }

    rows = [row for values in margins.values() for row in values]
    return {
        "schema": "swarmlab-demographic-representativeness-v1",
        "confidence": confidence,
        "baseline_population": sum(row.weight for row in baseline),
        "summer_target_population": sum(row.weight for row in target),
        "simulated_agent_count": len(population),
        "persona_count": len(profiles),
        "agent_expansion_weight": (
            sum(row.weight for row in population) / len(population)
            if population
            else 0.0
        ),
        "margins": margins,
        "headline_cohorts": cohorts,
        "persona_assignment_fidelity": fidelity,
        "representativeness": {
            "all_margin_cells_within_finite_swarm_diagnostic": all(
                bool(row["within_finite_swarm_diagnostic"]) for row in rows
            ),
            "maximum_agent_error_percentage_points": max(
                (abs(float(row["agent_error_percentage_points"])) for row in rows),
                default=0.0,
            ),
            "maximum_persona_error_percentage_points": max(
                (abs(float(row["persona_error_percentage_points"])) for row in rows),
                default=0.0,
            ),
            "maximum_narrative_label_error_percentage_points": max(
                (
                    abs(float(row["persona_label_error_percentage_points"]))
                    for row in rows
                ),
                default=0.0,
            ),
        },
        "sampling": {
            "method": "systematic probability-proportional-to-size allocation with equal expansion weights",
            "interval": "Wilson interval and normal diagnostic tolerance for finite-swarm display",
            "warning": "The diagnostic band is a representation check, not a survey margin of error.",
        },
        "uncertainty_not_covered": [
            "Census or ACS source sampling error",
            "seasonal-presence assumption error",
            "independent-margin and joint-distribution error",
            "fictional lifestyle/persona-prior error",
            "political behavior, response, polling, or turnout error",
        ],
    }
