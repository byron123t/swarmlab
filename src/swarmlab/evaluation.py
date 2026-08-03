from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .text import cosine, hashed_embedding


def _normalized_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.casefold())


def reaction_diversity_report(
    events: list[Mapping[str, Any]],
    *,
    semantic_threshold: float = 0.88,
    phrase_share_warning: float = 0.15,
    semantic_share_warning: float = 0.20,
) -> dict[str, Any]:
    """Measure templating without prescribing what any resident should believe."""

    reactions = [
        event
        for event in events
        if event.get("event") == "llm_action"
        and not event.get("auxiliary_public_action")
        and str(event.get("observation", "")).strip()
    ]
    texts = [str(event.get("observation", "")).strip() for event in reactions]
    normalized = [" ".join(_normalized_words(text)) for text in texts]
    openings = [" ".join(value.split()[:6]) for value in normalized if value]
    opening_counts = Counter(openings)
    exact_counts = Counter(normalized)
    n = len(texts)
    embeddings = [hashed_embedding(text) for text in texts]
    parents = list(range(n))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    threshold = max(0.5, min(0.999, float(semantic_threshold)))
    for left in range(n):
        for right in range(left + 1, n):
            if cosine(embeddings[left], embeddings[right]) >= threshold:
                union(left, right)
    semantic_counts = Counter(find(index) for index in range(n))
    largest_opening = max(opening_counts.values(), default=0)
    largest_exact = max(exact_counts.values(), default=0)
    largest_semantic = max(semantic_counts.values(), default=0)
    opening_share = largest_opening / n if n else 0.0
    exact_share = largest_exact / n if n else 0.0
    semantic_share = largest_semantic / n if n else 0.0
    action_counts = Counter(str(event.get("action", "unknown")) for event in reactions)
    return {
        "schema": "swarmlab-reaction-diversity-v1",
        "reaction_count": n,
        "unique_normalized_reactions": len(exact_counts),
        "largest_exact_duplicate_share": exact_share,
        "largest_opening_phrase_share": opening_share,
        "largest_semantic_cluster_share": semantic_share,
        "semantic_threshold": threshold,
        "action_distribution": dict(sorted(action_counts.items())),
        "top_opening_phrases": [
            {"phrase": phrase, "count": count, "share": count / n if n else 0.0}
            for phrase, count in opening_counts.most_common(8)
        ],
        "warnings": [
            warning
            for warning, active in (
                (
                    "distinctive_opening_phrase_dominates_reactions",
                    opening_share > phrase_share_warning,
                ),
                (
                    "semantic_template_cluster_dominates_reactions",
                    semantic_share > semantic_share_warning,
                ),
            )
            if active
        ],
    }


def judge_rubric() -> dict[str, Any]:
    return {
        "schema": "swarmlab-resident-trace-judge-rubric-v1",
        "scale": {"minimum": 1, "maximum": 5},
        "dimensions": [
            "persona_fidelity",
            "context_grounding",
            "behavioral_naturalness",
            "distinctiveness",
            "explanation_state_consistency",
            "social_causality",
            "voting_coherence",
        ],
        "required_output": {
            "scores": "one numeric score per dimension",
            "evidence": "specific trace evidence for each score",
            "failure_labels": "zero or more concise labels",
            "suggested_repairs": "concrete repairs that do not prescribe ideology",
        },
        "default_acceptance": {
            "mean_score_at_least": 4.0,
            "each_dimension_at_least": 3.5,
            "manually_review_lowest_scoring": True,
        },
    }


def resident_judge_packet(
    *,
    personas: Mapping[str, Mapping[str, Any]],
    memories: Mapping[str, list[Mapping[str, Any]]],
    reasoning: Mapping[str, list[Mapping[str, Any]]],
    limit: int = 16,
) -> dict[str, Any]:
    """Build an anonymized packet for optional Codex/LLM qualitative review."""

    resident_ids = sorted(set(personas) | set(memories) | set(reasoning))
    aliases = {
        resident_id: f"resident-{ordinal:03d}"
        for ordinal, resident_id in enumerate(
            sorted(
                resident_ids,
                key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
            ),
            start=1,
        )
    }

    def anonymize(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(key): anonymize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [anonymize(item) for item in value]
        if isinstance(value, tuple):
            return [anonymize(item) for item in value]
        if isinstance(value, str):
            anonymized = value
            for resident_id, alias in aliases.items():
                anonymized = anonymized.replace(resident_id, alias)
            return anonymized
        return deepcopy(value)

    ranked = sorted(
        resident_ids,
        key=lambda agent_id: hashlib.sha256(agent_id.encode("utf-8")).hexdigest(),
    )[: max(1, min(64, int(limit)))]
    traces = []
    for agent_id in ranked:
        persona = personas.get(agent_id, {})
        traces.append(
            {
                "synthetic_resident": aliases[agent_id],
                "profile": {
                    key: anonymize(persona.get(key))
                    for key in (
                        "identity_and_life_stage",
                        "household",
                        "home",
                        "work_and_resources",
                        "daily_routine",
                        "issue_interests",
                        "media_and_trust",
                        "content_reception",
                        "relationships",
                        "civic_behavior",
                        "communication_style",
                    )
                    if key in persona
                },
                "recent_memories": [
                    anonymize(dict(row)) for row in memories.get(agent_id, [])[-12:]
                ],
                "reasoning": [
                    anonymize(dict(row)) for row in reasoning.get(agent_id, [])[-12:]
                ],
            }
        )
    return {
        "schema": "swarmlab-resident-trace-judge-packet-v1",
        "synthetic_only": True,
        "instruction": (
            "Judge whether each synthetic resident's behavior follows from the supplied "
            "profile and encountered context. Do not grade agreement with any candidate "
            "or preferred political outcome."
        ),
        "rubric": judge_rubric(),
        "traces": traces,
    }
