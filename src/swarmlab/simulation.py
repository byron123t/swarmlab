from __future__ import annotations

import hashlib
import math
import random
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict
from statistics import NormalDist
from typing import Any

from .models import Agent, Message, RoundMetric, clamp
from .events import normalize_campaign_events
from .event_semantics import resolve_event_semantics
from .evaluation import reaction_diversity_report, resident_judge_packet
from .personas import persona_for_agent
from .race import locale_context, race_context
from .resident_cognition import (
    cognition_trace,
    decision_factor_signal,
    normalize_decision_factors,
    participation_signal,
)
from .text import cosine, hashed_embedding, sentiment
from .voice import (
    build_persona_voice_profile,
    compose_persona_reply,
    compose_persona_routine_post,
)


class Simulation:
    """Graph diffusion plus optional LLM delegates over a weighted synthetic population."""

    def __init__(
        self,
        agents: list[Agent],
        scenario: Mapping[str, Any],
        persona_catalog: Mapping[str, Any] | None = None,
    ):
        if not agents:
            raise ValueError("simulation needs at least one agent")
        self.agents = agents
        self.agents_by_id = {agent.id: agent for agent in agents}
        self.scenario = dict(scenario)
        self.race = race_context(self.scenario)
        self.locale = locale_context(self.scenario)
        self.positive_candidate_id = str(self.race["positive_id"])
        self.negative_candidate_id = str(self.race["negative_id"])
        self.candidate_ids = tuple(str(value) for value in self.race["candidate_ids"])
        operator_events = self.scenario.get("operator_events", {})
        self.operator_event_config = (
            dict(operator_events) if isinstance(operator_events, Mapping) else {}
        )
        self.seed = int(self.scenario.get("seed", 1))
        self.rng = random.Random(self.seed)
        self.rounds = int(self.scenario.get("rounds", 10))
        if self.rounds < 1:
            raise ValueError("rounds must be positive")
        self.activation_probability = float(
            self.scenario.get("activation_probability", 0.2)
        )
        self.post_probability = float(self.scenario.get("post_probability", 0.08))
        routine = self.scenario.get("routine_life", {})
        if not isinstance(routine, Mapping):
            raise ValueError("routine_life must be an object")
        self.routine_post_probability = float(routine.get("post_probability", 0.035))
        self.routine_reply_probability = float(routine.get("reply_probability", 0.055))
        self.max_feed_items = int(self.scenario.get("max_feed_items", 6))
        self.message_lifetime = int(self.scenario.get("message_lifetime_rounds", 4))
        self.log_exposures = bool(self.scenario.get("log_exposures", False))
        diffusion = self.scenario.get("social_diffusion", {})
        if not isinstance(diffusion, Mapping):
            raise ValueError("social_diffusion must be an object")
        self.social_diffusion = dict(diffusion)
        self.intervention_feed_slots = max(
            0,
            min(
                self.max_feed_items,
                int(self.social_diffusion.get("intervention_feed_slots", 2)),
            ),
        )
        self.edge_influence: dict[tuple[str, str], float] = {}
        self.graph_stats: dict[str, Any] = {}
        self.messages: list[Message] = []
        self.posts_by_author: defaultdict[str, list[Message]] = defaultdict(list)
        self.events: list[dict[str, Any]] = []
        self.metrics: list[RoundMetric] = []
        self.seen: set[tuple[str, str]] = set()
        self._message_counter = 0
        self.current_round = 0
        self.completed = False
        self._injection_lock = threading.Lock()
        self._dynamic_interventions: list[dict[str, Any]] = []
        self.dynamic_intervention_history: list[dict[str, Any]] = []
        self.message_effects: dict[str, dict[str, Any]] = {}
        self.message_exposure_agents: defaultdict[str, set[str]] = defaultdict(set)
        self.message_seen_agents: defaultdict[str, set[str]] = defaultdict(set)
        self.root_exposure_agents: defaultdict[str, set[str]] = defaultdict(set)
        self.root_exposure_round_agents: defaultdict[
            tuple[str, int], set[str]
        ] = defaultdict(set)
        self.agent_root_exposure_count: defaultdict[
            tuple[str, str], int
        ] = defaultdict(int)
        self.message_exposure_round_agents: defaultdict[
            tuple[str, int], set[str]
        ] = defaultdict(set)
        self.message_round_turnout_effects: dict[str, dict[str, Any]] = {}
        self._round_turnout_before: dict[str, float] = {}
        self._round_opinion_before: dict[str, float] = {}
        self._round_likely_voter_weight = 0.0
        self.opinion_history: defaultdict[str, list[float]] = defaultdict(list)
        self.turnout_history: defaultdict[str, list[float]] = defaultdict(list)
        self.vote_overrides: dict[str, dict[str, Any]] = {}
        self.vote_intents: dict[str, dict[str, Any]] = {}
        self.ballots: dict[str, str] = {}
        self.vote_result: dict[str, Any] | None = None
        self.agent_reasoning: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        self.agent_memories: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        self.llm_delegate_cohorts: dict[str, list[str]] = {}
        self.agent_personas: dict[str, dict[str, Any]] = {}
        self.agent_persona_ids: dict[str, str] = {}
        self.agent_voice_profiles: dict[str, dict[str, Any]] = {}
        self.resident_instances: dict[str, dict[str, Any]] = {}
        self.persona_catalog = deepcopy(dict(persona_catalog or {}))
        self.current_activities: dict[str, str] = {}
        self.campaign_events = normalize_campaign_events(
            self.scenario.get("campaign_events"),
            candidate_ids=self.candidate_ids,
            rounds=self.rounds,
            grounding=self.scenario.get("grounding"),
        )
        self.event_outcomes: dict[str, dict[str, Any]] = {}
        self.initial_poll_report: dict[str, Any] = {"enabled": False}
        self.initial_persona_survey_report: dict[str, Any] = {"enabled": False}
        self._initialize_event_outcomes()
        self._initialize_personas()
        self._initialize_resident_instances()
        self._initialize_reasoning()
        survey_config = self.scenario.get("initial_persona_survey", {})
        survey_enabled = isinstance(survey_config, Mapping) and bool(
            survey_config.get("enabled", False)
        )
        if survey_enabled:
            self.initial_persona_survey_report = {
                "enabled": True,
                "status": "pending",
                "required_before_round_zero": True,
            }
            self.initial_poll_report = {
                "enabled": bool(
                    isinstance(self.scenario.get("initial_poll", {}), Mapping)
                    and self.scenario.get("initial_poll", {}).get("enabled", False)
                ),
                "status": "pending_initial_persona_survey",
                "applied_to_agents": False,
            }
        else:
            self._apply_incumbency_prior()
            self._evaluate_initial_poll_benchmark()
        self._build_network()

    def _initialize_event_outcomes(self) -> None:
        rng = random.Random(self.seed + 29_117)
        for event in self.campaign_events:
            scores: dict[str, float] = {}
            for candidate_id, participant in event.get("participants", {}).items():
                mean = float(participant.get("performance_mean", 0.5))
                sd = max(0.0, float(participant.get("performance_sd", 0.08)))
                scores[str(candidate_id)] = max(
                    0.0, min(1.0, rng.gauss(mean, sd))
                )
            self.event_outcomes[str(event["id"])] = {
                "event_id": str(event["id"]),
                "round": int(event["round"]),
                "event_type": str(event["event_type"]),
                "title": str(event["title"]),
                "simulated": bool(event.get("simulated", True)),
                "performance_scores": scores,
                "attendance_count": 0,
                "represented_attendance": 0.0,
                "weighted_opinion_delta": 0.0,
                "source_refs": list(event.get("source_refs", [])),
            }

    def _initialize_personas(self) -> None:
        profiles = {
            str(profile.get("id")): profile
            for profile in self.persona_catalog.get("profiles", [])
            if isinstance(profile, Mapping) and profile.get("id")
        }
        assignments = self.persona_catalog.get("agent_assignments", {})
        if not isinstance(assignments, Mapping):
            assignments = {}
        for agent in self.agents:
            profile_id = str(assignments.get(agent.id, ""))
            profile = profiles.get(profile_id)
            if profile is None:
                profile = persona_for_agent(agent, self.seed, locale=self.locale)
                profile_id = str(profile["id"])
            self.agent_personas[agent.id] = profile
            self.agent_persona_ids[agent.id] = profile_id
            self.agent_voice_profiles[agent.id] = build_persona_voice_profile(
                profile
            )

    def _initialize_resident_instances(self) -> None:
        for agent in self.agents:
            digest = hashlib.sha256(
                f"{self.seed}|{agent.id}|resident-instance".encode()
            ).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
            persona = self.agent_personas.get(agent.id, {})
            reception = (
                persona.get("content_reception", {})
                if isinstance(persona, Mapping)
                else {}
            )
            base_threshold = float(
                reception.get("share_threshold", 0.55)
                if isinstance(reception, Mapping)
                else 0.55
            )
            self.resident_instances[agent.id] = {
                "share_threshold": max(
                    0.05, min(0.95, base_threshold + rng.uniform(-0.09, 0.09))
                ),
                "attention_multiplier": rng.uniform(0.82, 1.18),
                "event_availability_multiplier": rng.uniform(0.72, 1.28),
                "daily_availability": [rng.uniform(0.72, 1.18) for _ in range(5)],
                "social_energy": rng.uniform(0.72, 1.24),
            }

    def _initialize_reasoning(self) -> None:
        """Start an auditable opinion ledger for every synthetic resident."""

        for agent in self.agents:
            persona = self.agent_personas.get(agent.id, {})
            persona_issues = (
                persona.get("issue_interests", [])
                if isinstance(persona, Mapping)
                else []
            )
            if not isinstance(persona_issues, list):
                persona_issues = []
            issue_copy = ", ".join(str(value) for value in persona_issues[:2])
            baseline_label = "synthetic idiosyncratic starting uncertainty"
            if issue_copy:
                baseline_label += f"; attentive to {issue_copy}"
            self.agent_reasoning[agent.id].append(
                {
                    "round": 0,
                    "factor_type": "idiosyncratic_prior",
                    "source_id": "synthetic-baseline",
                    "label": baseline_label,
                    "candidate": None,
                    "opinion_before": 0.0,
                    "opinion_after": agent.opinion,
                    "delta": agent.opinion,
                    "credibility": 0.0,
                    "relevance": 0.0,
                    "generation": 0,
                    "metadata": {
                        "candidate_evidence": False,
                        "demographic_candidate_inference": False,
                        "description": (
                            "Seeded resident-level variation; the sign is not "
                            "evidence of support for either candidate."
                        ),
                    },
                }
            )

    def apply_initial_persona_survey(self, report: Mapping[str, Any]) -> None:
        """Replace provisional random state with completed persona evaluations.

        The survey result is one independent evaluation per representative persona.
        Every member assigned to that persona receives its survey state; aggregate
        shares subsequently emerge from ordinary agent expansion weights.
        """

        if self.metrics or self.current_round:
            raise RuntimeError("initial persona survey must finish before round zero")
        if str(report.get("status", "")) != "complete":
            raise ValueError("initial persona survey report must be complete")
        raw_results = report.get("results", [])
        if not isinstance(raw_results, list):
            raise ValueError("initial persona survey results must be a list")
        responses: dict[str, dict[str, Any]] = {}
        result_meta: dict[str, dict[str, Any]] = {}
        for raw in raw_results:
            if not isinstance(raw, Mapping) or not raw.get("persona_id"):
                continue
            persona_id = str(raw["persona_id"])
            response = raw.get("response", {})
            if not isinstance(response, Mapping):
                continue
            responses[persona_id] = deepcopy(dict(response))
            result_meta[persona_id] = deepcopy(dict(raw))
        required = set(self.agent_persona_ids.values())
        missing = sorted(required - set(responses))
        if missing:
            raise ValueError(
                "initial persona survey is missing assigned personas: "
                + ", ".join(missing[:8])
            )
        incumbent_config = self.scenario.get("incumbency", {})
        incumbent_config = (
            incumbent_config if isinstance(incumbent_config, Mapping) else {}
        )
        incumbent = str(incumbent_config.get("incumbent_candidate", ""))
        persona_counts: defaultdict[str, int] = defaultdict(int)
        persona_weights: defaultdict[str, float] = defaultdict(float)
        preference_weights: defaultdict[str, float] = defaultdict(float)
        weighted_strength = 0.0
        weighted_confidence = 0.0
        weighted_stated_turnout = 0.0
        for agent in self.agents:
            persona_id = self.agent_persona_ids[agent.id]
            response = responses[persona_id]
            preferred = str(response.get("preferred_candidate", "undecided"))
            strength = max(
                0.0, min(1.0, float(response.get("preference_strength", 0.0)))
            )
            confidence = max(0.01, min(0.99, float(response.get("confidence", 0.0))))
            if preferred == self.positive_candidate_id:
                opinion = strength
            elif preferred == self.negative_candidate_id:
                opinion = -strength
            else:
                preferred = "undecided"
                opinion = 0.0
            agent.opinion = opinion
            agent.initial_opinion = opinion
            agent.confidence = confidence
            agent.persona_survey_turnout_probability = max(
                0.0, min(1.0, float(response.get("turnout_likelihood", 0.0)))
            )
            agent.incumbency_affinity = 0.0
            agent.incumbent_familiarity = 0.0
            incumbent_assessment = next(
                (
                    row
                    for row in response.get("candidate_assessments", [])
                    if isinstance(row, Mapping)
                    and str(row.get("candidate", "")) == incumbent
                ),
                {},
            )
            agent.incumbent_performance_evaluation = float(
                incumbent_assessment.get("fit_score", 0.0)
                if isinstance(incumbent_assessment, Mapping)
                else 0.0
            )
            agent.incumbency_opinion_shift = 0.0
            agent.incumbency_orientation = (
                "incumbent_preferring"
                if incumbent and preferred == incumbent
                else "change_preferring"
                if preferred in self.candidate_ids
                else "performance_conditional"
            )
            self.agent_reasoning[agent.id].clear()
            self.agent_reasoning[agent.id].append(
                {
                    "round": 0,
                    "factor_type": "initial_persona_survey",
                    "source_id": f"initial-persona-survey:{persona_id}:z-primary",
                    "label": str(response.get("primary_reason", "persona survey"))[:320],
                    "candidate": preferred if preferred in self.candidate_ids else None,
                    "opinion_before": 0.0,
                    "opinion_after": opinion,
                    "delta": opinion,
                    "credibility": confidence,
                    "relevance": strength,
                    "generation": 0,
                    "metadata": {
                        "persona_id": persona_id,
                        "secondary_reason": str(
                            response.get("secondary_reason", "")
                        )[:320],
                        "participation_reason": str(
                            response.get("participation_reason", "")
                        )[:240],
                        "turnout_likelihood": agent.persona_survey_turnout_probability,
                        "candidate_assessments": deepcopy(
                            response.get("candidate_assessments", [])
                        ),
                        "model": result_meta[persona_id].get("model"),
                        "cache_key": result_meta[persona_id].get("cache_key"),
                        "cache_hit": bool(result_meta[persona_id].get("cache_hit")),
                    },
                }
            )
            secondary_reason = str(response.get("secondary_reason", "")).strip()
            if secondary_reason:
                self.agent_reasoning[agent.id].append(
                    {
                        "round": 0,
                        "factor_type": "initial_persona_survey_secondary",
                        "source_id": (
                            f"initial-persona-survey:{persona_id}:a-secondary"
                        ),
                        "label": secondary_reason[:320],
                        "candidate": (
                            preferred if preferred in self.candidate_ids else None
                        ),
                        "opinion_before": opinion,
                        "opinion_after": opinion,
                        "delta": 0.0,
                        "credibility": confidence,
                        "relevance": strength,
                        "generation": 0,
                        "metadata": {
                            "persona_id": persona_id,
                            "contextual_only": True,
                        },
                    }
                )
            persona_counts[persona_id] += 1
            persona_weights[persona_id] += agent.weight
            preference_weights[preferred] += agent.weight
            weighted_strength += agent.weight * strength
            weighted_confidence += agent.weight * confidence
            weighted_stated_turnout += (
                agent.weight * agent.persona_survey_turnout_probability
            )

        enriched_results = []
        for raw in raw_results:
            if not isinstance(raw, Mapping) or not raw.get("persona_id"):
                continue
            persona_id = str(raw["persona_id"])
            enriched_results.append(
                {
                    **deepcopy(dict(raw)),
                    "agent_count": persona_counts[persona_id],
                    "represented_weight": persona_weights[persona_id],
                }
            )
        represented_population = sum(agent.weight for agent in self.agents)
        squared_weight_sum = sum(agent.weight * agent.weight for agent in self.agents)
        preference_share_total = (
            sum(
                preference_weights[value]
                for value in [*self.candidate_ids, "undecided"]
            )
            / represented_population
            if represented_population
            else 0.0
        )
        self.initial_persona_survey_report = {
            **deepcopy(dict(report)),
            "results": enriched_results,
            "applied_to_agents": True,
            "simulated_residents_initialized": len(self.agents),
            "represented_population": represented_population,
            "weighted_persona_poll": {
                "universe": "all represented residents before likely-voter weighting",
                "preference_shares": {
                    **{
                        candidate_id: preference_weights[candidate_id]
                        / represented_population
                        for candidate_id in self.candidate_ids
                    },
                    "undecided": preference_weights["undecided"]
                    / represented_population,
                },
                "mean_preference_strength": weighted_strength
                / represented_population,
                "mean_confidence": weighted_confidence / represented_population,
                "mean_stated_turnout_likelihood": weighted_stated_turnout
                / represented_population,
            },
            "weighting_method": (
                "persona response assigned to every member of that persona; "
                "aggregate polling uses each member's population expansion weight"
            ),
            "derivation_audit": {
                "assigned_agents": sum(persona_counts.values()),
                "total_agents": len(self.agents),
                "assigned_personas": len(persona_counts),
                "survey_responses": len(responses),
                "represented_population": represented_population,
                "preference_share_total": preference_share_total,
                "kish_effective_agent_count": (
                    represented_population * represented_population
                    / squared_weight_sum
                    if squared_weight_sum
                    else 0.0
                ),
                "largest_persona_population_share": (
                    max(persona_weights.values(), default=0.0)
                    / represented_population
                    if represented_population
                    else 0.0
                ),
                "all_agents_assigned_once": sum(persona_counts.values())
                == len(self.agents),
                "weights_nonnegative": all(agent.weight >= 0 for agent in self.agents),
                "aggregate_target_used": False,
                "external_poll_used": False,
            },
            "random_candidate_prior_applied": False,
            "external_poll_applied": False,
            "separate_incumbency_shift_applied": False,
        }
        self._update_turnout_probabilities()
        self._evaluate_initial_poll_benchmark()
        self.events.append(
            {
                "event": "initial_persona_survey_complete",
                "round": 0,
                "personas": len(responses),
                "simulated_residents": len(self.agents),
                "represented_population": represented_population,
                "model": report.get("model"),
                "fallback_model": report.get("fallback_model"),
                "cache_hits": report.get("cache_hits", 0),
                "provider_calls": report.get("provider_calls", 0),
                "candidate_brief_hash": report.get("candidate_brief_hash"),
            }
        )

    def _record_opinion_reason(
        self,
        agent: Agent,
        *,
        round_number: int,
        factor_type: str,
        source_id: str,
        label: str,
        before: float,
        candidate: str | None = None,
        credibility: float = 1.0,
        relevance: float = 1.0,
        generation: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        delta = agent.opinion - before
        inferred_candidate = candidate
        if inferred_candidate not in self.candidate_ids and abs(delta) > 1e-12:
            inferred_candidate = (
                self.positive_candidate_id
                if delta > 0
                else self.negative_candidate_id
            )
        row = {
            "round": int(round_number),
            "factor_type": str(factor_type),
            "source_id": str(source_id),
            "label": str(label)[:240],
            "candidate": inferred_candidate,
            "opinion_before": before,
            "opinion_after": agent.opinion,
            "delta": delta,
            "credibility": max(0.0, min(1.0, float(credibility))),
            "relevance": max(0.0, min(1.0, float(relevance))),
            "generation": max(0, int(generation)),
        }
        if metadata:
            row["metadata"] = deepcopy(dict(metadata))
        self.agent_reasoning[agent.id].append(row)

    def register_llm_delegate_cohorts(
        self, cohorts: Mapping[str, list[str]]
    ) -> None:
        """Register the rule agents represented by each expensive LLM delegate."""

        known = set(self.agents_by_id)
        normalized: dict[str, list[str]] = {}
        for delegate_id, member_ids in cohorts.items():
            if delegate_id not in known:
                continue
            normalized[delegate_id] = sorted(
                {member_id for member_id in member_ids if member_id in known}
            )
        self.llm_delegate_cohorts = normalized

    def _propagate_delegate_observation(
        self,
        delegate: Agent,
        *,
        delegate_opinion_delta: float,
        reported_sentiment: float,
        reported_sentiment_change: float | None,
        confidence: float,
        round_number: int,
        model: str,
        observation: str,
        salient_source_id: str | None,
    ) -> None:
        config = self.scenario.get("llm_society", {})
        if not isinstance(config, Mapping) or not config.get(
            "representative_cohort_updates", True
        ):
            return
        member_ids = self.llm_delegate_cohorts.get(delegate.id, [])
        if not member_ids:
            return
        multiplier = max(
            0.0,
            min(1.0, float(config.get("representative_update_multiplier", 0.75))),
        )
        max_shift = max(
            0.0, min(0.15, float(config.get("representative_max_shift", 0.045)))
        )
        represented_weight = 0.0
        weighted_delta = 0.0
        changed = 0
        label = observation or f"representative {model} resident interpretation"
        for member_id in member_ids:
            if member_id == delegate.id:
                continue
            member = self.agents_by_id[member_id]
            similarity = max(0.0, cosine(member.interests, delegate.interests))
            before = member.opinion
            # Propagate only the delegate's newly caused movement. Pulling every
            # cohort toward a delegate's absolute ideology at every checkpoint
            # creates artificial directional drift unrelated to the stimulus.
            proposed = (
                delegate_opinion_delta
                * multiplier
                * (0.7 + 0.3 * member.susceptibility)
                * (0.65 + 0.35 * similarity)
            )
            member.opinion = clamp(
                member.opinion + max(-max_shift, min(max_shift, proposed))
            )
            self._record_opinion_reason(
                member,
                round_number=round_number,
                factor_type="llm_representative_inference",
                source_id=(
                    salient_source_id
                    or f"delegate:{delegate.id}:{round_number}"
                ),
                label=label,
                before=before,
                credibility=confidence,
                relevance=0.65 + 0.35 * similarity,
                metadata={
                    "delegate_id": delegate.id,
                    "model": model,
                    "reported_sentiment_change": reported_sentiment_change,
                    "delegate_opinion_delta": delegate_opinion_delta,
                    "salient_source_id": salient_source_id,
                },
            )
            represented_weight += member.weight
            weighted_delta += member.weight * (member.opinion - before)
            changed += 1
        self.events.append(
            {
                "event": "llm_delegate_cohort_update",
                "round": round_number,
                "delegate_agent_id": delegate.id,
                "model": model,
                "cohort_agent_count": changed,
                "represented_weight": represented_weight,
                "weighted_opinion_delta": weighted_delta,
                "mean_opinion_delta": (
                    weighted_delta / represented_weight
                    if represented_weight
                    else 0.0
                ),
                "reported_candidate_sentiment": reported_sentiment,
                "reported_sentiment_change": reported_sentiment_change,
                "delegate_opinion_delta": delegate_opinion_delta,
                "salient_source_id": salient_source_id,
                "reported_confidence": confidence,
                "observation": observation,
            }
        )

    def persona_context(self, agent_id: str) -> dict[str, Any]:
        persona = self.agent_personas.get(agent_id)
        if persona is None:
            raise ValueError(f"unknown synthetic agent persona: {agent_id}")
        context = deepcopy(persona)
        context.pop("assigned_agent_ids", None)
        context["communication_style"] = deepcopy(
            self.agent_voice_profiles.get(
                agent_id, build_persona_voice_profile(persona)
            )
        )
        agent = self.agents_by_id[agent_id]
        context["archetype_demographics"] = deepcopy(
            context.get("demographics", {})
        )
        # Each resident inherits narrative/lifestyle context from its weighted
        # archetype, but Luna always receives that resident's sampled demographic
        # record as the authoritative demographic input.
        context["demographics"] = dict(agent.traits)
        context["behavioral_parameters"] = {
            "activity": agent.activity,
            "susceptibility": agent.susceptibility,
            "confidence": agent.confidence,
            "initial_opinion": agent.initial_opinion,
            "current_opinion": agent.opinion,
            "initial_turnout_probability": agent.initial_turnout_probability,
            "current_turnout_probability": agent.turnout_probability,
            "incumbency_affinity": agent.incumbency_affinity,
            "incumbent_familiarity": agent.incumbent_familiarity,
            "incumbent_performance_evaluation": agent.incumbent_performance_evaluation,
            "incumbency_opinion_shift": agent.incumbency_opinion_shift,
            "incumbency_orientation": agent.incumbency_orientation,
            "persona_survey_turnout_probability": agent.persona_survey_turnout_probability,
        }
        context["resident_instance"] = {
            "agent_id": agent_id,
            "persona_id": self.agent_persona_ids.get(agent_id),
            "current_activity": self.current_activities.get(agent_id),
            "archetype_agent_count": persona.get("agent_count"),
            "archetype_modeled_share": persona.get("modeled_share"),
            "demographic_traits": dict(agent.traits),
            "issue_interests": agent.interest_text,
            **deepcopy(self.resident_instances.get(agent_id, {})),
        }
        return context

    def _apply_incumbency_prior(self) -> None:
        """Apply a small, heterogeneous and auditable incumbent/change prior.

        Municipal incumbency research identifies an aggregate advantage, while
        homeownership and residential stability primarily support local attention
        and participation—not a universal pro-incumbent preference. The model
        therefore lets familiarity amplify a separate performance evaluation and
        retains substantial resident-level pro-change variance.
        """

        config = self.scenario.get("incumbency", {})
        if not isinstance(config, Mapping) or not config.get("enabled", False):
            return
        incumbent = str(config.get("incumbent_candidate", ""))
        if incumbent == self.positive_candidate_id:
            direction = 1.0
        elif incumbent == self.negative_candidate_id:
            direction = -1.0
        else:
            raise ValueError("incumbent_candidate must match one side of race.axis")

        rng = random.Random(self.seed + 17_041)
        affinity_mean = float(config.get("status_quo_affinity_mean", 0.12))
        affinity_sd = max(0.0, float(config.get("heterogeneity_sd", 0.5)))
        performance_mean = float(config.get("performance_prior_mean", 0.0))
        performance_sd = max(0.0, float(config.get("performance_prior_sd", 0.42)))
        performance_weight = float(config.get("performance_weight", 0.7))
        max_shift = max(0.0, min(0.35, float(config.get("max_opinion_shift", 0.12))))
        owner_delta = float(config.get("owner_affinity_delta", 0.08))
        residence_deltas = config.get("residence_affinity_deltas", {})
        pressure_deltas = config.get("cost_pressure_affinity_deltas", {})
        if not isinstance(residence_deltas, Mapping):
            residence_deltas = {}
        if not isinstance(pressure_deltas, Mapping):
            pressure_deltas = {}

        for agent in self.agents:
            persona = self.agent_personas.get(agent.id, {})
            home = persona.get("home", {}) if isinstance(persona, Mapping) else {}
            preferences = (
                persona.get("preferences", {}) if isinstance(persona, Mapping) else {}
            )
            if not isinstance(home, Mapping):
                home = {}
            if not isinstance(preferences, Mapping):
                preferences = {}
            tenure = str(home.get("tenure", "unknown"))
            years = str(home.get("years_at_address", "unknown"))
            pressure = str(home.get("cost_pressure", "unknown"))
            civic_tie = str(preferences.get("civic_tie", ""))

            affinity = affinity_mean + rng.gauss(0.0, affinity_sd)
            if tenure == "owner":
                affinity += owner_delta
            affinity += float(residence_deltas.get(years, 0.0))
            affinity += float(pressure_deltas.get(pressure, 0.0))

            familiarity = float(config.get("base_familiarity", 0.32))
            if tenure == "owner":
                familiarity += float(config.get("owner_familiarity_delta", 0.08))
            familiarity += float(
                config.get("residence_familiarity_deltas", {}).get(years, 0.0)
                if isinstance(config.get("residence_familiarity_deltas", {}), Mapping)
                else 0.0
            )
            if civic_tie != "votes but rarely attends meetings":
                familiarity += float(config.get("civic_tie_familiarity_delta", 0.08))
            familiarity = max(0.0, min(1.0, familiarity))

            performance = max(
                -1.0, min(1.0, rng.gauss(performance_mean, performance_sd))
            )
            score = clamp(affinity + performance_weight * familiarity * performance)
            shift = direction * max_shift * score
            agent.incumbency_affinity = clamp(affinity)
            agent.incumbent_familiarity = familiarity
            agent.incumbent_performance_evaluation = performance
            agent.incumbency_opinion_shift = shift
            agent.incumbency_orientation = (
                "incumbent_preferring"
                if score > 0.15
                else "change_preferring"
                if score < -0.15
                else "performance_conditional"
            )
            before = agent.opinion
            agent.opinion = clamp(agent.opinion + shift)
            self._record_opinion_reason(
                agent,
                round_number=0,
                factor_type="incumbency_prior",
                source_id=f"incumbency:{incumbent}",
                label=(
                    f"incumbent familiarity and performance assessment ({agent.incumbency_orientation})"
                ),
                before=before,
                candidate=(
                    incumbent
                    if shift * direction >= 0
                    else (
                        self.negative_candidate_id
                        if incumbent == self.positive_candidate_id
                        else self.positive_candidate_id
                    )
                ),
                credibility=familiarity,
                relevance=abs(score),
                metadata={
                    "familiarity": familiarity,
                    "performance_evaluation": performance,
                    "orientation": agent.incumbency_orientation,
                },
            )
            agent.initial_opinion = agent.opinion

    def _incumbency_summary(self) -> dict[str, Any]:
        config = self.scenario.get("incumbency", {})
        if not isinstance(config, Mapping) or not config.get("enabled", False):
            return {"enabled": False}
        total = sum(agent.weight for agent in self.agents)
        orientations: defaultdict[str, float] = defaultdict(float)
        for agent in self.agents:
            orientations[agent.incumbency_orientation] += agent.weight
        return {
            "enabled": True,
            "incumbent_candidate": config.get("incumbent_candidate"),
            "years_in_office": config.get("years_in_office"),
            "direct_shift_applied": not bool(
                self.initial_persona_survey_report.get("applied_to_agents", False)
            ),
            "handled_by": (
                "initial_persona_survey"
                if self.initial_persona_survey_report.get("applied_to_agents", False)
                else "incumbency_prior"
            ),
            "weighted_mean_opinion_shift": sum(
                agent.weight * agent.incumbency_opinion_shift for agent in self.agents
            )
            / total,
            "weighted_mean_familiarity": sum(
                agent.weight * agent.incumbent_familiarity for agent in self.agents
            )
            / total,
            "orientation_shares": {
                key: value / total for key, value in sorted(orientations.items())
            },
            "parameters": {
                key: value
                for key, value in config.items()
                if key not in {"evidence", "warning"}
            },
            "evidence": list(config.get("evidence", [])),
            "warning": config.get("warning"),
        }

    def _initial_poll_value_snapshot(
        self,
        opinions: Mapping[str, float],
        confidences: Mapping[str, float],
        *,
        weighting: str,
    ) -> dict[str, Any]:
        """Evaluate every resident against a configured round-zero poll target."""

        voting = self.scenario.get("voting", {})
        if not isinstance(voting, Mapping):
            voting = {}
        conviction_weight = float(voting.get("sentiment_conviction_weight", 0.12))
        neutral_penalty = float(voting.get("near_neutral_penalty", 0.035))
        positive = 0.0
        negative = 0.0
        undecided = 0.0
        total = 0.0
        for agent in self.agents:
            opinion = clamp(float(opinions[agent.id]))
            confidence = max(0.01, min(0.99, float(confidences[agent.id])))
            if weighting == "likely_voters":
                turnout = self._base_turnout_probability(agent)
                turnout += conviction_weight * abs(opinion)
                if abs(opinion) < 0.05:
                    turnout -= neutral_penalty
                multiplier = max(0.08, min(0.97, turnout))
            else:
                multiplier = 1.0
            represented = agent.weight * multiplier
            positive_support = self._candidate_support_probability(
                opinion, confidence, self.positive_candidate_id
            )
            negative_support = self._candidate_support_probability(
                opinion, confidence, self.negative_candidate_id
            )
            positive += represented * positive_support
            negative += represented * negative_support
            undecided += represented * max(
                0.0, 1.0 - positive_support - negative_support
            )
            total += represented
        return {
            "candidate_shares": {
                self.positive_candidate_id: positive / total if total else 0.0,
                self.negative_candidate_id: negative / total if total else 0.0,
            },
            "undecided_share": undecided / total if total else 1.0,
            "represented_weight": total,
        }

    def _initial_poll_persona_snapshots(self, weighting: str) -> list[dict[str, Any]]:
        """Return an auditable round-zero result for every assigned persona."""

        voting = self.scenario.get("voting", {})
        if not isinstance(voting, Mapping):
            voting = {}
        conviction_weight = float(voting.get("sentiment_conviction_weight", 0.12))
        neutral_penalty = float(voting.get("near_neutral_penalty", 0.035))
        groups: defaultdict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "agent_count": 0,
                "represented_weight": 0.0,
                "poll_weight": 0.0,
                "weighted_opinion": 0.0,
                "weighted_confidence": 0.0,
                "candidate_totals": defaultdict(float),
                "undecided_total": 0.0,
            }
        )
        for agent in self.agents:
            persona_id = str(self.agent_persona_ids.get(agent.id, "unassigned"))
            multiplier = 1.0
            if weighting == "likely_voters":
                turnout = self._base_turnout_probability(agent)
                turnout += conviction_weight * abs(agent.opinion)
                if abs(agent.opinion) < 0.05:
                    turnout -= neutral_penalty
                multiplier = max(0.08, min(0.97, turnout))
            poll_weight = agent.weight * multiplier
            support = {
                candidate_id: self._candidate_support_probability(
                    agent.opinion, agent.confidence, candidate_id
                )
                for candidate_id in self.candidate_ids
            }
            row = groups[persona_id]
            row["agent_count"] += 1
            row["represented_weight"] += agent.weight
            row["poll_weight"] += poll_weight
            row["weighted_opinion"] += poll_weight * agent.opinion
            row["weighted_confidence"] += poll_weight * agent.confidence
            for candidate_id, probability in support.items():
                row["candidate_totals"][candidate_id] += poll_weight * probability
            row["undecided_total"] += poll_weight * max(
                0.0, 1.0 - sum(support.values())
            )

        results: list[dict[str, Any]] = []
        for persona_id, row in sorted(groups.items()):
            poll_weight = float(row["poll_weight"])
            persona = next(
                (
                    profile
                    for profile in self.agent_personas.values()
                    if str(profile.get("id", "")) == persona_id
                ),
                {},
            )
            results.append(
                {
                    "persona_id": persona_id,
                    "alias": persona.get("alias"),
                    "agent_count": int(row["agent_count"]),
                    "represented_weight": float(row["represented_weight"]),
                    "poll_weight": poll_weight,
                    "candidate_shares": {
                        candidate_id: float(row["candidate_totals"][candidate_id])
                        / poll_weight
                        if poll_weight
                        else 0.0
                        for candidate_id in self.candidate_ids
                    },
                    "undecided_share": float(row["undecided_total"]) / poll_weight
                    if poll_weight
                    else 1.0,
                    "mean_opinion": float(row["weighted_opinion"]) / poll_weight
                    if poll_weight
                    else 0.0,
                    "mean_confidence": float(row["weighted_confidence"])
                    / poll_weight
                    if poll_weight
                    else 0.0,
                    "issue_interests": list(persona.get("issue_interests", []))
                    if isinstance(persona, Mapping)
                    else [],
                }
            )
        return results

    def _evaluate_initial_poll_benchmark(self) -> None:
        """Compare the synthetic population with a survey without changing it.

        An aggregate survey is evidence about a population, not evidence that any
        particular synthetic resident holds an opinion.  Applying an optimizer's
        offset to every resident would manufacture candidate movement and then make
        persona-level explanations misleading.  This method is intentionally read
        only: it validates the configured benchmark, polls every initialized agent,
        and records the disagreement for calibration work outside the simulation.
        """

        config = self.scenario.get("initial_poll", {})
        if not isinstance(config, Mapping) or not config.get("enabled", False):
            self.initial_poll_report = {
                "enabled": False,
                "role": "none",
                "applied_to_agents": False,
                "method": "resident priors evaluated without an external benchmark",
                "all_agents_initialized": len(self.agents),
            }
            return
        mode = str(config.get("mode", "benchmark_only"))
        if mode != "benchmark_only":
            raise ValueError(
                "initial_poll.mode must be benchmark_only; external polls cannot "
                "mutate synthetic resident preferences"
            )
        raw_shares = config.get("candidate_shares", {})
        if not isinstance(raw_shares, Mapping):
            raise ValueError("initial_poll.candidate_shares must be an object")
        unknown = set(str(key) for key in raw_shares) - set(self.candidate_ids)
        if unknown:
            raise ValueError(
                "initial_poll candidate IDs must match race candidates: "
                + ", ".join(sorted(unknown))
            )
        target_positive = float(raw_shares.get(self.positive_candidate_id, 0.0))
        target_negative = float(raw_shares.get(self.negative_candidate_id, 0.0))
        target_undecided = float(config.get("undecided_share", 0.0))
        if min(target_positive, target_negative, target_undecided) < 0.0:
            raise ValueError("initial_poll shares cannot be negative")
        target_total = target_positive + target_negative + target_undecided
        if target_total <= 0.0 or abs(target_total - 1.0) > 0.02:
            raise ValueError("initial_poll candidate and undecided shares must sum to 1")
        target_positive /= target_total
        target_negative /= target_total
        target_undecided /= target_total
        weighting = str(config.get("weighting", "all_residents"))
        if weighting not in {"all_residents", "likely_voters"}:
            raise ValueError(
                "initial_poll.weighting must be all_residents or likely_voters"
            )

        modeled = self._initial_poll_value_snapshot(
            {agent.id: agent.opinion for agent in self.agents},
            {agent.id: agent.confidence for agent in self.agents},
            weighting=weighting,
        )
        target = {
            "candidate_shares": {
                self.positive_candidate_id: target_positive,
                self.negative_candidate_id: target_negative,
            },
            "undecided_share": target_undecided,
        }
        self.initial_poll_report = {
            "enabled": True,
            "id": str(config.get("id", "configured-initial-poll")),
            "mode": mode,
            "role": "external_validation_benchmark",
            "applied_to_agents": False,
            "method": (
                "all initialized resident agents are polled from their own current "
                "state; the external survey is retained only for comparison and "
                "does not alter opinion, confidence, turnout, or reasoning"
            ),
            "weighting": weighting,
            "population": config.get("population"),
            "field_dates": config.get("field_dates"),
            "sample_size": config.get("sample_size"),
            "margin_of_error": config.get("margin_of_error"),
            "target": target,
            "modeled": modeled,
            "candidate_share_differences": {
                candidate_id: (
                    float(modeled["candidate_shares"][candidate_id])
                    - float(target["candidate_shares"][candidate_id])
                )
                for candidate_id in self.candidate_ids
            },
            "maximum_absolute_difference": max(
                abs(
                    float(modeled["candidate_shares"][candidate_id])
                    - float(target["candidate_shares"][candidate_id])
                )
                for candidate_id in self.candidate_ids
            )
            if self.candidate_ids
            else 0.0,
            "undecided_difference": (
                float(modeled["undecided_share"]) - target_undecided
            ),
            "opinion_offset": 0.0,
            "confidence_shift": 0.0,
            "simulated_residents_polled": len(self.agents),
            "persona_count_polled": len(set(self.agent_persona_ids.values())),
            "persona_results": self._initial_poll_persona_snapshots(weighting),
            "represented_population": sum(agent.weight for agent in self.agents),
            "source_refs": list(config.get("source_refs", [])),
            "warning": (
                str(config.get("warning", "")).strip()
                + " This benchmark is never used to force agent preferences."
            ).strip(),
        }

    def _base_turnout_probability(self, agent: Agent) -> float:
        voting = self.scenario.get("voting", {})
        if not isinstance(voting, Mapping):
            voting = {}
        age_adjustments = voting.get("age_turnout_adjustments", {})
        if not isinstance(age_adjustments, Mapping):
            age_adjustments = {}
        civic_adjustments = voting.get("civic_tie_adjustments", {})
        if not isinstance(civic_adjustments, Mapping):
            civic_adjustments = {}
        persona = self.agent_personas.get(agent.id, {})
        preferences = persona.get("preferences", {}) if isinstance(persona, Mapping) else {}
        civic_tie = preferences.get("civic_tie", "") if isinstance(preferences, Mapping) else ""
        probability = float(voting.get("base_turnout_probability", 0.64))
        probability += float(age_adjustments.get(agent.traits.get("age_band", ""), 0.0))
        probability += float(civic_adjustments.get(civic_tie, 0.0))
        probability += (agent.activity - 0.95) * float(
            voting.get("activity_turnout_weight", 0.08)
        )
        survey_config = self.scenario.get("initial_persona_survey", {})
        survey_config = (
            survey_config if isinstance(survey_config, Mapping) else {}
        )
        if agent.persona_survey_turnout_probability is not None:
            blend = max(
                0.0,
                min(1.0, float(survey_config.get("turnout_blend", 0.25))),
            )
            probability = (
                (1.0 - blend) * probability
                + blend * agent.persona_survey_turnout_probability
            )
        return max(0.08, min(0.94, probability))

    def _update_turnout_probabilities(self) -> None:
        voting = self.scenario.get("voting", {})
        if not isinstance(voting, Mapping):
            voting = {}
        conviction_weight = float(voting.get("sentiment_conviction_weight", 0.12))
        movement_weight = float(voting.get("sentiment_movement_weight", 0.06))
        exposure_weight = float(voting.get("exposure_mobilization_weight", 0.05))
        neutral_penalty = float(voting.get("near_neutral_penalty", 0.035))
        for agent in self.agents:
            base = self._base_turnout_probability(agent)
            conviction = abs(agent.opinion)
            movement = abs(agent.opinion - agent.initial_opinion)
            exposure_signal = 1.0 - math.exp(-agent.political_exposures / 8.0)
            probability = (
                base
                + conviction_weight * conviction
                + movement_weight * movement
                + exposure_weight * exposure_signal
            )
            if conviction < 0.05:
                probability -= neutral_penalty
            agent.turnout_probability = max(0.08, min(0.97, probability))
            if not self.turnout_history[agent.id]:
                agent.initial_turnout_probability = agent.turnout_probability

    def _record_same_round_turnout_effects(self, round_number: int) -> None:
        """Record turnout movement for each message's exposed cohort this round.

        The value is still observational when multiple stimuli share a round, but it
        avoids attributing all later five-day turnout movement to every prior exposure.
        """
        agents_by_id = {agent.id: agent for agent in self.agents}
        messages_by_id = {message.id: message for message in self.messages}
        for (message_id, exposure_round), agent_ids in (
            self.message_exposure_round_agents.items()
        ):
            if exposure_round != round_number:
                continue
            exposed_weight = 0.0
            weighted_delta = 0.0
            weighted_candidate_mobilization_delta = 0.0
            weighted_candidate_expected_vote_delta = 0.0
            candidate = getattr(messages_by_id.get(message_id), "candidate", None)
            for agent_id in agent_ids:
                agent = agents_by_id.get(agent_id)
                before = self._round_turnout_before.get(agent_id)
                opinion_before = self._round_opinion_before.get(agent_id)
                if agent is None or before is None or opinion_before is None:
                    continue
                turnout_delta = agent.turnout_probability - before
                exposed_weight += agent.weight
                weighted_delta += agent.weight * turnout_delta
                support_after = self._candidate_support_probability(
                    agent.opinion, agent.confidence, candidate
                )
                support_before = self._candidate_support_probability(
                    opinion_before, agent.confidence, candidate
                )
                weighted_candidate_mobilization_delta += (
                    agent.weight * turnout_delta * support_after
                )
                weighted_candidate_expected_vote_delta += agent.weight * (
                    agent.turnout_probability * support_after
                    - before * support_before
                )
            effect = self.message_round_turnout_effects.setdefault(
                message_id,
                {
                    "exposed_weight": 0.0,
                    "weighted_turnout_delta": 0.0,
                    "weighted_candidate_mobilization_delta": 0.0,
                    "weighted_candidate_expected_vote_delta": 0.0,
                    "rounds": [],
                },
            )
            effect["exposed_weight"] += exposed_weight
            effect["weighted_turnout_delta"] += weighted_delta
            effect["weighted_candidate_mobilization_delta"] += (
                weighted_candidate_mobilization_delta
            )
            effect["weighted_candidate_expected_vote_delta"] += (
                weighted_candidate_expected_vote_delta
            )
            effect["rounds"].append(
                {
                    "round": round_number,
                    "exposed_weight": exposed_weight,
                    "mean_turnout_delta": (
                        weighted_delta / exposed_weight if exposed_weight else 0.0
                    ),
                    "candidate_mobilization_delta_per_exposure": (
                        weighted_candidate_mobilization_delta / exposed_weight
                        if exposed_weight
                        else 0.0
                    ),
                    "candidate_expected_vote_delta_per_exposure": (
                        weighted_candidate_expected_vote_delta / exposed_weight
                        if exposed_weight
                        else 0.0
                    ),
                }
            )

    def _candidate_support_probability(
        self, opinion: float, confidence: float, candidate: object
    ) -> float:
        if candidate not in self.candidate_ids:
            return 0.0
        config = self.scenario.get("polling", {})
        if not isinstance(config, Mapping):
            config = {}
        temperature = max(0.04, float(config.get("opinion_temperature", 0.22)))
        undecided_ceiling = max(
            0.0, min(0.9, float(config.get("undecided_ceiling", 0.58)))
        )
        undecided_band = max(0.04, float(config.get("undecided_band", 0.2)))
        positive_preference = 1.0 / (1.0 + math.exp(-opinion / temperature))
        undecided = (
            undecided_ceiling
            * (1.0 - confidence)
            * math.exp(-abs(opinion) / undecided_band)
        )
        decided = 1.0 - max(0.0, min(0.85, undecided))
        preference = (
            positive_preference
            if candidate == self.positive_candidate_id
            else 1.0 - positive_preference
        )
        return decided * preference

    def _activity_for_round(self, agent: Agent, round_number: int) -> str:
        persona = self.agent_personas.get(agent.id, {})
        routine = persona.get("daily_routine", {}) if isinstance(persona, Mapping) else {}
        if not isinstance(routine, Mapping):
            routine = {}
        timeline = self.scenario.get("timeline", {})
        rounds_per_day = (
            int(timeline.get("rounds_per_day", 6))
            if isinstance(timeline, Mapping)
            else 6
        )
        slot = max(0, round_number - 1) % max(1, rounds_per_day)
        day = max(0, round_number - 1) // max(1, rounds_per_day) + 1
        day_fraction = slot / max(1, rounds_per_day)
        if day in {2, 3} and 0.28 <= day_fraction < 0.72:
            activity = str(routine.get("weekend_pattern", "weekend errands or rest"))
        elif day_fraction < 0.3:
            activity = str(routine.get("weekday_morning", "morning household routine"))
        elif day_fraction < 0.68:
            activity = str(routine.get("weekday_afternoon", "work, errands, or appointments"))
        else:
            activity = str(routine.get("weekday_evening", "evening at home"))
        places = routine.get("recurring_places", [])
        place_slots = {
            max(0, round(rounds_per_day * 0.35)),
            max(0, round(rounds_per_day * 0.7)),
        }
        if isinstance(places, list) and places and slot in place_slots:
            digest = hashlib.sha256(
                f"{agent.id}|{round_number}|activity".encode()
            ).digest()
            place = places[int.from_bytes(digest[:4], "big") % len(places)]
            activity = f"{activity}; possible stop at {place}"
        return activity

    def queue_intervention(self, intervention: Mapping[str, Any]) -> int | None:
        """Queue a bounded external ingest for the next available simulation round."""

        raw = dict(intervention)
        candidate = raw.get("candidate")
        if candidate and str(candidate) not in self.candidate_ids:
            raise ValueError(
                f"intervention candidate {candidate!r} is not in race.axis"
            )
        with self._injection_lock:
            target = max(self.current_round + 1, int(raw.get("round", 1)))
            if self.completed or target > self.rounds:
                return None
            raw["round"] = target
            self._dynamic_interventions.append(raw)
            self.dynamic_intervention_history.append(deepcopy(raw))
            return target

    def agent_context(
        self, agent_id: str, round_number: int, max_items: int = 6
    ) -> dict[str, Any]:
        agent = self.agents_by_id.get(agent_id)
        if agent is None:
            raise ValueError(f"unknown synthetic agent: {agent_id}")
        neighbor_ids = {self.agents[index].id for index in agent.neighbors}
        candidates = [
            message
            for message in self.messages
            if round_number - message.round < self.message_lifetime
            and (
                message.source_type == "intervention"
                or message.author in neighbor_ids
                or agent.id in self.message_seen_agents.get(message.id, set())
            )
        ]

        def context_score(message: Message) -> float:
            semantic = max(0.0, cosine(agent.interests, message.embedding))
            recency = math.exp(-0.35 * max(0, round_number - message.round))
            edge = (
                1.0
                if message.source_type == "intervention"
                else self.edge_influence.get((agent.id, message.author), 0.65)
            )
            return (
                (0.3 + 0.7 * semantic)
                * recency
                * (0.75 + 0.35 * edge)
                * (1.0 + min(0.3, math.log1p(message.engagement) * 0.04))
                * (0.94 ** max(0, message.generation))
            )

        candidates.sort(key=context_score, reverse=True)
        # Keep the root plus at most one substantive local reply per lineage.
        # Silent reshares must not fill the context, but hiding every descendant
        # also prevents agents from seeing and answering their neighbors.
        diverse_candidates: list[Message] = []
        selected_lineage_kinds: defaultdict[str, set[str]] = defaultdict(set)
        seen_text: set[str] = set()
        for message in candidates:
            root_id = message.root_id or message.id
            normalized_text = " ".join(message.text.lower().split())[:240]
            lineage_kind = (
                "root"
                if message.id == root_id
                else "reply"
                if message.diffusion_kind == "reply"
                else "reshare"
            )
            if normalized_text in seen_text:
                continue
            if lineage_kind == "reshare":
                continue
            if lineage_kind in selected_lineage_kinds[root_id]:
                continue
            if len(selected_lineage_kinds[root_id]) >= 2:
                continue
            selected_lineage_kinds[root_id].add(lineage_kind)
            seen_text.add(normalized_text)
            diverse_candidates.append(message)
            if len(diverse_candidates) >= max_items:
                break
        return {
            "agent_id": agent.id,
            "race": deepcopy(self.race),
            "locale": deepcopy(self.locale),
            "candidate_briefs": deepcopy(
                self.scenario.get("candidate_briefs", {})
                if isinstance(self.scenario.get("candidate_briefs", {}), Mapping)
                else {}
            ),
            "life_context": {
                "age_band": agent.traits.get("age_band"),
                "student": agent.traits.get("student"),
                "interests": agent.interest_text,
                "persona_id": self.agent_persona_ids.get(agent.id),
                "current_activity": self.current_activities.get(agent.id),
            },
            "persona_communication_style": deepcopy(
                self.agent_voice_profiles.get(
                    agent.id,
                    build_persona_voice_profile(
                        self.agent_personas.get(agent.id, {})
                    ),
                )
            ),
            "modeled_opinion": agent.opinion,
            "modeled_turnout_probability": agent.turnout_probability,
            "recent_private_memory": deepcopy(self.agent_memories.get(agent.id, [])[-6:]),
            "social_neighbors": [
                {
                    "agent_id": self.agents[index].id,
                    "persona_id": self.agent_persona_ids.get(
                        self.agents[index].id
                    ),
                    "current_activity": self.current_activities.get(
                        self.agents[index].id
                    ),
                    "tie_strength": self.edge_influence.get(
                        (agent.id, self.agents[index].id), 0.7
                    ),
                }
                for index in agent.neighbors[:8]
            ],
            "visible_civic_events": [
                {
                    "event_id": event["id"],
                    "event_type": event["event_type"],
                    "title": event["title"],
                    "round": event["round"],
                    "simulated": bool(event.get("simulated", True)),
                    "topics": list(event.get("topics", [])),
                    "participants": list(event.get("participants", {})),
                    "source_refs": list(event.get("source_refs", [])),
                }
                for event in self.campaign_events
                if 0 <= round_number - int(event["round"]) < self.message_lifetime
            ],
            "feed": [
                {
                    "message_id": message.id,
                    "author": message.author,
                    "source_type": message.source_type,
                    "text": message.text,
                    "candidate": message.candidate,
                    "political": message.political,
                    "political_relevance": message.political_relevance,
                    "candidate_mentions": list(message.candidate_mentions),
                    "stance": message.stance,
                    "credibility": message.source_credibility,
                    "strategy_package": message.strategy_package,
                    "creative_id": message.creative_id,
                    "creative_type": message.creative_type,
                    "event_id": message.event_id,
                    "source_refs": list(message.source_refs),
                    "grounding": [deepcopy(row) for row in message.grounding],
                    "media_id": message.media_id,
                    "media_url": message.media_url,
                    "content_kind": message.content_kind,
                    "idea_ids": list(message.idea_ids),
                    "parent_id": message.parent_id,
                    "root_id": message.root_id or message.id,
                    "diffusion_kind": message.diffusion_kind,
                    "generation": message.generation,
                    "lineage_role": (
                        "root"
                        if message.id == (message.root_id or message.id)
                        else message.diffusion_kind
                    ),
                    "round": message.round,
                    "author_persona_id": message.author_persona_id,
                    "target_persona_id": message.target_persona_id,
                    "persona_voice_id": message.persona_voice_id,
                }
                for message in diverse_candidates
            ],
        }

    def agent_action_policy(
        self,
        agent_id: str,
        round_number: int,
        *,
        priority_event: bool,
        visible_feed: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Sample a profile-conditioned opportunity to act publicly this turn."""

        agent = self.agents_by_id.get(agent_id)
        if agent is None:
            raise ValueError(f"unknown synthetic agent: {agent_id}")
        persona = self.agent_personas.get(agent_id, {})
        reception = (
            persona.get("content_reception", {})
            if isinstance(persona, Mapping)
            else {}
        )
        try:
            share_threshold = float(reception.get("share_threshold", 0.55))
        except (TypeError, ValueError):
            share_threshold = 0.55
        share_threshold = max(0.0, min(1.0, share_threshold))
        feed = [row for row in (visible_feed or []) if isinstance(row, Mapping)]
        neighbor_items = sum(
            str(row.get("source_type", "")) == "agent" for row in feed
        )
        recent_public_posts = sum(
            round_number - message.round <= 2
            for message in self.posts_by_author.get(agent_id, [])
        )
        probability = (
            0.025
            + 0.13 * max(0.0, min(1.5, agent.activity))
            + 0.18 * (1.0 - share_threshold)
            + (0.22 if priority_event else 0.0)
            + min(0.07, neighbor_items * 0.015)
        )
        if recent_public_posts:
            probability *= 0.48 ** min(3, recent_public_posts)
        probability = max(0.02, min(0.68, probability))
        digest = hashlib.sha256(
            f"{self.seed}|{agent_id}|{round_number}|public-action".encode("utf-8")
        ).digest()
        draw = int.from_bytes(digest[:8], "big") / float(2**64)
        return {
            "public_action_opportunity": draw < probability,
            "public_action_probability": probability,
            "sample_draw": draw,
            "priority_event_present": priority_event,
            "visible_feed_items": len(feed),
            "visible_neighbor_items": neighbor_items,
            "recent_public_posts": recent_public_posts,
            "allowed_public_actions": ["reply", "share"],
            "instruction": (
                "A public action opportunity was sampled from this resident's activity, "
                "share threshold, recent posting fatigue, and visible context. The model "
                "still chooses the relevant item and authors the content."
            ),
        }

    def register_vote(
        self,
        agent_id: str,
        choice: str,
        source: str = "llm",
        *,
        will_vote: bool | None = None,
        reason: str = "",
    ) -> bool:
        if choice not in {*self.candidate_ids, "abstain", "undecided"}:
            return False
        if not any(agent.id == agent_id for agent in self.agents):
            return False
        participating = choice != "abstain" if will_vote is None else bool(will_vote)
        normalized_choice = choice if participating else "abstain"
        self.vote_overrides[agent_id] = {
            "choice": normalized_choice,
            "source": source,
            "will_vote": participating,
            "candidate_choice": (
                normalized_choice if normalized_choice in self.candidate_ids else None
            ),
            "reason": reason[:300],
        }
        self.vote_result = None
        return True

    def register_vote_intent(
        self,
        agent_id: str,
        choice: str,
        *,
        will_vote: bool,
        source: str,
        reason: str = "",
    ) -> bool:
        """Record stated intent without bypassing the calibrated turnout draw."""

        if choice not in {*self.candidate_ids, "undecided"}:
            return False
        if agent_id not in self.agents_by_id:
            return False
        self.vote_intents[agent_id] = {
            "choice": choice,
            "will_vote": bool(will_vote),
            "source": str(source),
            "reason": str(reason)[:300],
        }
        self.vote_result = None
        return True

    def apply_llm_action(
        self,
        agent_id: str,
        action: str,
        arguments: Mapping[str, Any],
        round_number: int,
        model: str,
        *,
        stimulus: Mapping[str, Any] | None = None,
        _auxiliary: bool = False,
    ) -> dict[str, Any]:
        agent = self.agents_by_id.get(agent_id)
        if agent is None:
            return {"executed": False, "reason": "unknown agent"}
        supported_actions = {
            "cast_vote",
            "seek_information",
            "attend_local_activity",
            "attend_civic_event",
            "take_no_action",
            "share_feed_item",
            "reply_to_post",
            "ask_neighbors",
            "discuss_issue",
            "post_local_update",
        }
        if action not in supported_actions:
            return {"executed": False, "reason": "unsupported action"}
        stimulus = dict(stimulus or {})
        stimulus_id = str(stimulus.get("id", "")) or None
        stimulus_media_id = f"image:{stimulus_id}" if stimulus_id else None
        if action == "cast_vote":
            requested_choice = str(arguments.get("choice", "undecided"))
            will_vote = bool(arguments.get("will_vote", True))
            choice = requested_choice if will_vote else "abstain"
            voting = self.scenario.get("voting", {})
            voting = voting if isinstance(voting, Mapping) else {}
            intent_mode = str(voting.get("llm_intent_mode", "evidence"))
            if intent_mode == "override":
                executed = self.register_vote(
                    agent_id,
                    choice,
                    source=f"llm:{model}",
                    will_vote=will_vote,
                    reason=str(arguments.get("reason", "")),
                )
            else:
                executed = self.register_vote_intent(
                    agent_id,
                    requested_choice,
                    source=f"llm:{model}",
                    will_vote=will_vote,
                    reason=str(arguments.get("reason", "")),
                )
            event = {
                "event": "llm_vote",
                "round": round_number,
                "agent_id": agent_id,
                "persona_id": self.agent_persona_ids.get(agent_id),
                "choice": choice,
                "will_vote": will_vote,
                "candidate_choice": (
                    requested_choice
                    if will_vote and requested_choice in self.candidate_ids
                    else None
                ),
                "model": model,
                "intent_mode": intent_mode,
                "stimulus_media_id": stimulus_media_id,
                "executed": executed,
            }
            self.events.append(event)
            return event
        opinion_before = agent.opinion
        cognition = cognition_trace(arguments, self.candidate_ids)
        observation = str(cognition["interpretation"]).strip()[:320]
        decision_factors = normalize_decision_factors(arguments, self.candidate_ids)
        salient_source_id = str(arguments.get("salient_source_id", "")).strip()[:160] or None
        if salient_source_id and salient_source_id.lower() in {"none", "n/a", "null"}:
            salient_source_id = None
        reported_sentiment: float | None = None
        reported_confidence: float | None = None
        reported_sentiment_change: float | None = None
        llm_config = self.scenario.get("llm_society", {})
        llm_config = llm_config if isinstance(llm_config, Mapping) else {}
        if "decision_factors" in arguments:
            signal, reported_confidence = decision_factor_signal(
                decision_factors,
                positive_candidate_id=self.positive_candidate_id,
                negative_candidate_id=self.negative_candidate_id,
            )
            factor_scale = max(
                0.0,
                min(
                    0.4,
                    float(llm_config.get("decision_factor_axis_scale", 0.18)),
                ),
            )
            reported_sentiment_change = max(
                -0.4, min(0.4, signal * factor_scale)
            )
            reported_sentiment = clamp(agent.opinion + reported_sentiment_change)
        elif "candidate_sentiment" in arguments:
            reported_sentiment = clamp(
                float(arguments.get("candidate_sentiment", agent.opinion))
            )
            reported_confidence = max(
                0.0, min(1.0, float(arguments.get("confidence", 0.5)))
            )
            if "sentiment_change" in arguments:
                reported_sentiment_change = max(
                    -0.4,
                    min(0.4, float(arguments.get("sentiment_change", 0.0))),
                )
        if reported_sentiment is not None and reported_confidence is not None:
            update_weight = max(
                0.0,
                min(0.18, float(llm_config.get("sentiment_update_weight", 0.075))),
            )
            if reported_sentiment_change is not None:
                reported_sentiment_change = max(
                    -0.4,
                    min(0.4, float(reported_sentiment_change)),
                )
                change_weight = max(
                    0.0,
                    min(
                        0.8,
                        float(llm_config.get("sentiment_change_weight", 0.42)),
                    ),
                )
                proposed_change = (
                    reported_sentiment_change
                    * change_weight
                    * agent.susceptibility
                    * (0.35 + 0.65 * reported_confidence)
                )
                max_change = max(
                    0.0,
                    min(
                        0.15,
                        float(llm_config.get("max_delegate_opinion_change", 0.09)),
                    ),
                )
                agent.opinion = clamp(
                    agent.opinion
                    + max(-max_change, min(max_change, proposed_change))
                )
            else:
                response_weight = (
                    update_weight
                    * agent.susceptibility
                    * (0.35 + 0.65 * reported_confidence)
                )
                agent.opinion = clamp(
                    agent.opinion
                    + (reported_sentiment - agent.opinion) * response_weight
                )
            agent.political_exposures += 1
            self._record_opinion_reason(
                agent,
                round_number=round_number,
                factor_type="llm_resident_interpretation",
                source_id=(
                    salient_source_id
                    or f"llm:{model}:{round_number}:{agent_id}"
                ),
                label=observation or f"resident interpretation from {model}",
                before=opinion_before,
                credibility=reported_confidence,
                relevance=1.0,
                metadata={
                    "action": action,
                    "model": model,
                    "decision_factors": deepcopy(decision_factors),
                    "reported_sentiment_change": reported_sentiment_change,
                    "salient_source_id": salient_source_id,
                },
            )
            self._propagate_delegate_observation(
                agent,
                delegate_opinion_delta=agent.opinion - opinion_before,
                reported_sentiment=reported_sentiment,
                reported_sentiment_change=reported_sentiment_change,
                confidence=reported_confidence,
                round_number=round_number,
                model=model,
                observation=observation,
                salient_source_id=salient_source_id,
            )
        turnout_before = agent.turnout_probability
        motivation = participation_signal(
            str(arguments.get("participation_motivation", "unchanged"))
        )
        if abs(motivation) > 1e-12:
            motivation_step = max(
                0.0,
                min(
                    0.12,
                    float(llm_config.get("participation_motivation_step", 0.025)),
                ),
            )
            agent.turnout_probability = max(
                0.0,
                min(
                    1.0,
                    agent.turnout_probability
                    + motivation
                    * motivation_step
                    * (0.45 + 0.55 * agent.susceptibility),
                ),
            )
            self.events.append(
                {
                    "event": "llm_participation_update",
                    "round": round_number,
                    "agent_id": agent_id,
                    "model": model,
                    "motivation": str(
                        arguments.get("participation_motivation", "unchanged")
                    ),
                    "turnout_before": turnout_before,
                    "turnout_after": agent.turnout_probability,
                    "salient_source_id": salient_source_id,
                }
            )
        if not _auxiliary:
            memory = {
                "round": round_number,
                "action": action,
                "observation": observation,
                "query": str(arguments.get("query", ""))[:320],
                "salient_source_id": salient_source_id,
                "candidate_sentiment": reported_sentiment,
                "sentiment_change": reported_sentiment_change,
                "confidence": reported_confidence,
                "decision_factors": deepcopy(decision_factors),
                "participation_motivation": str(
                    arguments.get("participation_motivation", "unchanged")
                ),
                "public_action": str(arguments.get("public_action", "none")),
                "public_message_id": str(
                    arguments.get("public_message_id", "none")
                )[:160],
            }
            self.agent_memories[agent_id].append(memory)
            self.agent_memories[agent_id] = self.agent_memories[agent_id][-20:]
        if action in {
            "seek_information",
            "attend_local_activity",
            "attend_civic_event",
            "take_no_action",
        }:
            event = {
                "event": "llm_action",
                "round": round_number,
                "agent_id": agent_id,
                "persona_id": self.agent_persona_ids.get(agent_id),
                "action": action,
                "arguments": dict(arguments),
                "information_status": (
                    "private_verification_intent_only"
                    if action == "seek_information"
                    else None
                ),
                "event_id": (
                    str(arguments.get("event_id"))
                    if action == "attend_civic_event"
                    else None
                ),
                "model": model,
                "stimulus_media_id": stimulus_media_id,
                "observation": observation,
                "reported_candidate_sentiment": reported_sentiment,
                "reported_sentiment_change": reported_sentiment_change,
                "reported_confidence": reported_confidence,
                "decision_factors": deepcopy(decision_factors),
                "participation_motivation": str(
                    arguments.get("participation_motivation", "unchanged")
                ),
                "salient_source_id": salient_source_id,
                "opinion_before": opinion_before,
                "opinion_after": agent.opinion,
                "auxiliary_public_action": _auxiliary,
                "executed": True,
            }
            self.events.append(event)
            if not _auxiliary:
                public_event = self._apply_llm_public_companion(
                    agent_id=agent_id,
                    primary_action=action,
                    arguments=arguments,
                    round_number=round_number,
                    model=model,
                    stimulus=stimulus,
                    salient_source_id=salient_source_id,
                    observation=observation,
                )
                if public_event is not None:
                    event["public_action"] = public_event.get("action")
                    event["public_message_id"] = public_event.get("message_id")
            return event

        parent: Message | None = None
        voice = self.agent_voice_profiles.get(
            agent_id,
            build_persona_voice_profile(self.agent_personas.get(agent_id, {})),
        )
        political = False
        candidate: str | None = None
        strategy_package: str | None = None
        creative_id: str | None = None
        creative_type: str | None = None
        event_id: str | None = None
        source_refs: tuple[str, ...] = ()
        grounding: tuple[dict[str, Any], ...] = ()
        media_id: str | None = None
        media_url: str | None = None
        idea_ids: tuple[str, ...] = ()
        ideas: tuple[str, ...] = ()
        stance = 0.0
        if action in {"share_feed_item", "reply_to_post", "ask_neighbors"}:
            message_id = str(arguments.get("message_id", ""))
            parent = next((row for row in self.messages if row.id == message_id), None)
            if parent is None:
                return {"executed": False, "reason": "unknown feed message"}
            text_field = "text" if action in {"reply_to_post", "ask_neighbors"} else "comment"
            fallback = "Replying" if action in {"reply_to_post", "ask_neighbors"} else "Sharing"
            text = str(arguments.get(text_field, "")).strip() or f"{fallback}: {parent.text}"
            # A neutral root may merely report a candidate-relevant event. Once a
            # resident authors a reply or share, the message carries that
            # resident's own race-axis position through the graph.
            political = parent.political or parent.political_relevance
            candidate = parent.candidate
            strategy_package = parent.strategy_package
            creative_id = parent.creative_id
            creative_type = parent.creative_type
            event_id = parent.event_id
            source_refs = parent.source_refs
            grounding = parent.grounding
            media_id = parent.media_id
            media_url = parent.media_url
            idea_ids = parent.idea_ids
            ideas = parent.ideas
            stance = agent.opinion if political else 0.0
            if stimulus_id and not media_id:
                media_id = stimulus_media_id
                media_url = str(stimulus.get("url", "")) or None
                strategy_package = (
                    str(stimulus.get("strategy_package", "")) or strategy_package
                )
                creative_id = str(stimulus.get("creative_id", "")) or creative_id
                creative_type = (
                    str(stimulus.get("creative_type", "")) or creative_type
                )
                source_refs = tuple(
                    str(value) for value in stimulus.get("source_refs", source_refs)
                )
                idea_ids = tuple(
                    str(value) for value in stimulus.get("idea_ids", [])
                )
                ideas = tuple(str(value) for value in stimulus.get("ideas", []))
        elif action == "discuss_issue":
            text = str(arguments.get("text", "")).strip()
            candidate_value = str(arguments.get("candidate", "neutral"))
            candidate = (
                candidate_value if candidate_value in self.candidate_ids else None
            )
            political = candidate is not None or abs(float(arguments.get("stance", 0))) > 0.05
            stance = clamp(float(arguments.get("stance", agent.opinion))) if political else 0.0
            if stimulus_id:
                strategy_package = str(stimulus.get("strategy_package", "")) or None
                creative_id = str(stimulus.get("creative_id", "")) or None
                creative_type = str(stimulus.get("creative_type", "")) or None
                source_refs = tuple(
                    str(value) for value in stimulus.get("source_refs", [])
                )
                media_id = stimulus_media_id
                media_url = str(stimulus.get("url", "")) or None
                raw_idea_ids = stimulus.get("idea_ids", [])
                raw_ideas = stimulus.get("ideas", [])
                idea_ids = tuple(str(value) for value in raw_idea_ids)
                ideas = tuple(str(value) for value in raw_ideas)
        elif action == "post_local_update":
            text = str(arguments.get("text", "")).strip()
        if not text:
            return {"executed": False, "reason": "empty post"}
        text = text[:500]
        if political and stimulus_id and action == "discuss_issue":
            response_weight = min(0.16, 0.04 + 0.08 * agent.susceptibility)
            stimulus_before = agent.opinion
            agent.opinion = clamp(
                agent.opinion + (stance - agent.opinion) * response_weight
            )
            self._record_opinion_reason(
                agent,
                round_number=round_number,
                factor_type="llm_media_interpretation",
                source_id=stimulus_media_id or f"llm-media:{round_number}",
                label=observation or text,
                before=stimulus_before,
                candidate=candidate,
                credibility=reported_confidence or 0.5,
                relevance=1.0,
                metadata={"action": action, "model": model},
            )
        message = Message(
            id=self._next_message_id("llm-post"),
            round=round_number,
            author=agent.id,
            source_type="agent",
            text=text,
            stance=stance,
            sentiment=sentiment(text),
            intensity=0.12 if political else 0.04,
            credibility=0.48,
            reach=1.0,
            embedding=hashed_embedding(text),
            candidate=candidate,
            political=political,
            political_relevance=(
                political
                or bool(parent.political_relevance if parent else False)
                or bool(candidate)
            ),
            candidate_mentions=(
                parent.candidate_mentions
                if parent
                else ((candidate,) if candidate else ())
            ),
            content_kind=f"llm_{action}",
            strategy_package=strategy_package,
            creative_id=creative_id,
            creative_type=creative_type,
            event_id=event_id,
            source_refs=source_refs,
            grounding=grounding,
            media_id=media_id,
            media_url=media_url,
            idea_ids=idea_ids,
            ideas=ideas,
            generation=(parent.generation + 1) if parent else 0,
            parent_id=parent.id if parent else None,
            root_id=(parent.root_id or parent.id) if parent else None,
            diffusion_kind=(
                "reshare" if action == "share_feed_item" else
                "reply" if action in {"reply_to_post", "ask_neighbors"} else
                "original"
            ),
            author_persona_id=self.agent_persona_ids.get(agent_id),
            target_persona_id=(parent.target_persona_id if parent else None),
            persona_voice_id=str(voice.get("voice_id", "")) or None,
        )
        if message.root_id is None:
            message.root_id = message.id
        self.messages.append(message)
        self.posts_by_author[agent.id].append(message)
        event = {
            "event": "llm_action",
            "round": round_number,
            "agent_id": agent_id,
            "persona_id": self.agent_persona_ids.get(agent_id),
            "persona_voice_id": message.persona_voice_id,
            "action": action,
            "message_id": message.id,
            "parent_id": message.parent_id,
            "text": message.text,
            "candidate": candidate,
            "political": political,
            "strategy_package": strategy_package,
            "creative_id": creative_id,
            "creative_type": creative_type,
            "event_id": event_id,
            "source_refs": list(source_refs),
            "media_id": media_id,
            "media_url": media_url,
            "stimulus_media_id": stimulus_media_id,
            "idea_ids": list(idea_ids),
            "reply_to_agent": (
                parent.author if parent and parent.source_type == "agent" else None
            ),
            "generation": message.generation,
            "model": model,
            "observation": observation,
            "reported_candidate_sentiment": reported_sentiment,
            "reported_sentiment_change": reported_sentiment_change,
            "reported_confidence": reported_confidence,
            "decision_factors": deepcopy(decision_factors),
            "participation_motivation": str(
                arguments.get("participation_motivation", "unchanged")
            ),
            "salient_source_id": salient_source_id,
            "opinion_before": opinion_before,
            "opinion_after": agent.opinion,
            "auxiliary_public_action": _auxiliary,
            "executed": True,
        }
        self.events.append(event)
        return event

    def _apply_llm_public_companion(
        self,
        *,
        agent_id: str,
        primary_action: str,
        arguments: Mapping[str, Any],
        round_number: int,
        model: str,
        stimulus: Mapping[str, Any] | None,
        salient_source_id: str | None,
        observation: str,
    ) -> dict[str, Any] | None:
        """Execute the independently selected public half of one Luna turn."""

        if primary_action in {
            "post_local_update",
            "share_feed_item",
            "reply_to_post",
            "ask_neighbors",
            "discuss_issue",
        }:
            return None
        public_action = str(arguments.get("public_action", "none")).strip().lower()
        if public_action not in {"reply", "share"}:
            return None
        message_id = str(arguments.get("public_message_id", "")).strip()
        if message_id.lower() in {"", "none", "n/a", "null"}:
            return None
        parent = next((message for message in self.messages if message.id == message_id), None)
        if parent is None:
            self.events.append(
                {
                    "event": "llm_public_action_rejected",
                    "round": round_number,
                    "agent_id": agent_id,
                    "requested_action": public_action,
                    "message_id": message_id,
                    "reason": "message_not_visible_or_unknown",
                    "model": model,
                }
            )
            return None
        public_text = str(arguments.get("public_text", "")).strip()[:500]
        if not public_text:
            return None
        action = "reply_to_post" if public_action == "reply" else "share_feed_item"
        payload: dict[str, Any] = {
            "message_id": message_id,
            "observation": observation,
            "salient_source_id": salient_source_id or message_id,
        }
        if action == "reply_to_post":
            payload["text"] = public_text
        else:
            payload["comment"] = public_text
        return self.apply_llm_action(
            agent_id,
            action,
            payload,
            round_number,
            model,
            stimulus=stimulus,
            _auxiliary=True,
        )

    def _build_network(self) -> None:
        degree = min(int(self.scenario.get("network_degree", 8)), len(self.agents) - 1)
        if degree <= 0:
            self.graph_stats = {
                "nodes": len(self.agents),
                "directed_edges": 0,
                "mean_degree": 0.0,
                "reciprocal_edge_share": 0.0,
                "connected_components": len(self.agents),
            }
            return
        traits = self.scenario.get(
            "network_traits", ["state", "age_band", "education", "employment"]
        )
        if not isinstance(traits, list):
            raise ValueError("network_traits must be a list")
        buckets: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
        for index, agent in enumerate(self.agents):
            for trait in traits:
                value = agent.traits.get(str(trait))
                if value and value != "unknown":
                    buckets[(str(trait), value)].append(index)

        for index, agent in enumerate(self.agents):
            neighbors: set[int] = set()
            local_buckets = [
                buckets[(str(trait), agent.traits[str(trait)])]
                for trait in traits
                if agent.traits.get(str(trait)) not in (None, "unknown")
                and len(buckets[(str(trait), agent.traits[str(trait)])]) > 1
            ]
            attempts = 0
            homophily_share = max(
                0.0,
                min(1.0, float(self.social_diffusion.get("homophily_share", 0.62))),
            )
            homophily_target = max(1, round(degree * homophily_share))
            while local_buckets and len(neighbors) < homophily_target and attempts < degree * 20:
                candidate = self.rng.choice(self.rng.choice(local_buckets))
                if candidate != index:
                    neighbors.add(candidate)
                attempts += 1
            attempts = 0
            while len(neighbors) < degree and attempts < degree * 30:
                candidate = self.rng.randrange(len(self.agents))
                if candidate != index:
                    neighbors.add(candidate)
                attempts += 1
            agent.neighbors = sorted(neighbors)

        # Social ties are frequently reciprocal, while a configurable minority
        # remain one-way follows. This preserves weak bridges across homophilous
        # clusters without turning the graph into a global feed.
        reciprocity = max(
            0.0,
            min(1.0, float(self.social_diffusion.get("reciprocal_share", 0.72))),
        )
        neighbor_sets = [set(agent.neighbors) for agent in self.agents]
        for source_index, neighbors in enumerate(list(neighbor_sets)):
            for target_index in sorted(neighbors):
                if source_index not in neighbor_sets[target_index] and self.rng.random() < reciprocity:
                    neighbor_sets[target_index].add(source_index)
        for index, agent in enumerate(self.agents):
            agent.neighbors = sorted(neighbor_sets[index])

        edge_min = max(
            0.05, min(1.0, float(self.social_diffusion.get("edge_strength_min", 0.58)))
        )
        edge_max = max(
            edge_min,
            min(1.5, float(self.social_diffusion.get("edge_strength_max", 1.12))),
        )
        reciprocal_edges = 0
        homophilous_edges = 0
        for viewer_index, viewer in enumerate(self.agents):
            for author_index in viewer.neighbors:
                author = self.agents[author_index]
                matches = sum(
                    1
                    for trait in traits
                    if viewer.traits.get(str(trait)) not in {None, "unknown"}
                    and viewer.traits.get(str(trait)) == author.traits.get(str(trait))
                )
                similarity = matches / max(1, len(traits))
                jitter = self.rng.uniform(-0.06, 0.06)
                strength = edge_min + (edge_max - edge_min) * similarity + jitter
                self.edge_influence[(viewer.id, author.id)] = max(
                    edge_min, min(edge_max, strength)
                )
                if viewer_index in neighbor_sets[author_index]:
                    reciprocal_edges += 1
                if matches:
                    homophilous_edges += 1

        # Connected components are computed on the undirected projection and
        # persisted so a run can prove whether ideas had paths through the swarm.
        remaining = set(range(len(self.agents)))
        components = 0
        while remaining:
            components += 1
            stack = [remaining.pop()]
            while stack:
                node = stack.pop()
                linked = set(neighbor_sets[node])
                linked.update(
                    other
                    for other, values in enumerate(neighbor_sets)
                    if node in values
                )
                discovered = linked & remaining
                remaining.difference_update(discovered)
                stack.extend(discovered)
        edge_count = sum(len(agent.neighbors) for agent in self.agents)
        self.graph_stats = {
            "nodes": len(self.agents),
            "directed_edges": edge_count,
            "mean_degree": edge_count / len(self.agents),
            "minimum_degree": min(len(agent.neighbors) for agent in self.agents),
            "maximum_degree": max(len(agent.neighbors) for agent in self.agents),
            "reciprocal_edge_share": (
                reciprocal_edges / edge_count if edge_count else 0.0
            ),
            "homophilous_edge_share": (
                homophilous_edges / edge_count if edge_count else 0.0
            ),
            "connected_components": components,
            "configured_degree": degree,
            "intervention_feed_slots": self.intervention_feed_slots,
        }

    def _next_message_id(self, prefix: str) -> str:
        self._message_counter += 1
        return f"{prefix}-{self._message_counter:08d}"

    def _event_advantage(self, event: Mapping[str, Any]) -> float:
        scores = self.event_outcomes[str(event["id"])]["performance_scores"]
        if self.positive_candidate_id in scores and self.negative_candidate_id in scores:
            return float(scores[self.positive_candidate_id]) - float(
                scores[self.negative_candidate_id]
            )
        if self.positive_candidate_id in scores:
            return 2.0 * (float(scores[self.positive_candidate_id]) - 0.5)
        if self.negative_candidate_id in scores:
            return -2.0 * (float(scores[self.negative_candidate_id]) - 0.5)
        return 0.0

    def _event_attendance_probability(
        self, agent: Agent, event: Mapping[str, Any]
    ) -> float:
        persona = self.agent_personas.get(agent.id, {})
        civic = persona.get("civic_behavior", {}) if isinstance(persona, Mapping) else {}
        preferences = persona.get("preferences", {}) if isinstance(persona, Mapping) else {}
        media = persona.get("media_and_trust", {}) if isinstance(persona, Mapping) else {}
        probability = float(event.get("attendance_probability", 0.08))
        if isinstance(civic, Mapping):
            probability *= float(civic.get("event_attendance_multiplier", 1.0))
        if isinstance(preferences, Mapping):
            tie = str(preferences.get("civic_tie", ""))
            if tie == "frequent civic-meeting participant":
                probability *= 1.65
            elif tie == "votes but rarely attends meetings":
                probability *= 0.72
        if isinstance(media, Mapping) and "rare social media" in str(
            media.get("media_habit", "")
        ):
            probability *= 0.86
        probability *= float(
            self.resident_instances.get(agent.id, {}).get(
                "event_availability_multiplier", 1.0
            )
        )
        return max(0.0, min(0.92, probability * agent.activity))

    def _campaign_event_interventions(self, round_number: int) -> list[dict[str, Any]]:
        due = [event for event in self.campaign_events if event["round"] == round_number]
        result: list[dict[str, Any]] = []
        for event in due:
            event_id = str(event["id"])
            outcome = self.event_outcomes[event_id]
            advantage = self._event_advantage(event)
            topic_text = " ".join(str(topic) for topic in event.get("topics", []))
            topic_embedding = hashed_embedding(topic_text or str(event["title"]))
            attendance_count = 0
            represented = 0.0
            weighted_delta = 0.0
            for agent in self.agents:
                if self.rng.random() >= self._event_attendance_probability(agent, event):
                    continue
                attendance_count += 1
                represented += agent.weight
                before = agent.opinion
                relevance = max(0.0, cosine(agent.interests, topic_embedding))
                shift = (
                    advantage
                    * float(event.get("max_opinion_effect", 0.035))
                    * agent.susceptibility
                    * (0.5 + 0.5 * relevance)
                )
                agent.opinion = clamp(agent.opinion + shift)
                self._record_opinion_reason(
                    agent,
                    round_number=round_number,
                    factor_type="civic_event_attendance",
                    source_id=event_id,
                    label=str(event["title"]),
                    before=before,
                    credibility=float(event.get("credibility", 0.68)),
                    relevance=relevance,
                    metadata={"event_type": event["event_type"]},
                )
                agent.political_exposures += max(
                    0, int(round(float(event.get("turnout_attention", 1.0))))
                )
                weighted_delta += agent.weight * (agent.opinion - before)
            outcome["attendance_count"] = attendance_count
            outcome["represented_attendance"] = represented
            outcome["weighted_opinion_delta"] = weighted_delta
            outcome["mean_opinion_delta"] = (
                weighted_delta / represented if represented else 0.0
            )
            self.events.append(
                {
                    "event": "civic_event",
                    "round": round_number,
                    "event_id": event_id,
                    "event_type": event["event_type"],
                    "title": event["title"],
                    "simulated": bool(event.get("simulated", True)),
                    "attendance_count": attendance_count,
                    "represented_attendance": represented,
                    "performance_scores": deepcopy(outcome["performance_scores"]),
                    "weighted_opinion_delta": weighted_delta,
                    "mean_opinion_delta": (
                        weighted_delta / represented if represented else 0.0
                    ),
                    "source_refs": list(event.get("source_refs", [])),
                }
            )
            result.append(
                {
                    "id": f"event-{event_id}-notice",
                    "round": round_number,
                    "source": "configured-civic-event",
                    "text": str(event.get("summary", event["title"])),
                    "stance": 0.0,
                    "intensity": 0.04,
                    "credibility": float(event.get("credibility", 0.68)),
                    "reach": float(event.get("reach", 0.34)),
                    "political": False,
                    "content_kind": "civic_event_notice",
                    "creative_type": "event_notice",
                    "event_id": event_id,
                    "source_refs": list(event.get("source_refs", [])),
                    "grounding": deepcopy(event.get("grounding", [])),
                    "ideas": [str(topic) for topic in event.get("topics", [])],
                }
            )
            for candidate_id, participant in event.get("participants", {}).items():
                direction = 1.0 if candidate_id == self.positive_candidate_id else -1.0
                score = float(outcome["performance_scores"].get(candidate_id, 0.5))
                result.append(
                    {
                        "id": f"event-{event_id}-{candidate_id}",
                        "round": round_number,
                        "source": "configured-civic-event",
                        "text": str(participant.get("statement", "")),
                        "candidate": candidate_id,
                        "stance": direction * (0.45 + 0.25 * score),
                        "intensity": min(
                            0.16,
                            float(event.get("message_intensity", 0.09))
                            * (0.7 + score),
                        ),
                        "credibility": float(event.get("credibility", 0.64)),
                        "reach": float(event.get("reach", 0.34)),
                        "political": True,
                        "content_kind": "civic_event_response",
                        "creative_type": "event_recap",
                        "event_id": event_id,
                        "source_refs": list(event.get("source_refs", [])),
                        "grounding": deepcopy(event.get("grounding", [])),
                        "idea_ids": [
                            f"event:{event_id}:{candidate_id}:{index}"
                            for index, _topic in enumerate(event.get("topics", []))
                        ],
                        "ideas": [str(topic) for topic in event.get("topics", [])],
                    }
                )
        return result

    def _inject(self, round_number: int) -> list[Message]:
        injected: list[Message] = []
        interventions = self.scenario.get("interventions", [])
        if not isinstance(interventions, list):
            raise ValueError("interventions must be a list")
        with self._injection_lock:
            dynamic = [
                raw
                for raw in self._dynamic_interventions
                if int(raw.get("round", 1)) == round_number
            ]
            self._dynamic_interventions = [
                raw
                for raw in self._dynamic_interventions
                if int(raw.get("round", 1)) != round_number
            ]
        scheduled = (
            list(interventions)
            + self._campaign_event_interventions(round_number)
            + dynamic
        )
        for position, raw in enumerate(scheduled):
            if int(raw.get("round", 1)) != round_number:
                continue
            text = str(raw.get("text", "")).strip()
            if not text:
                raise ValueError(f"intervention {position} has no text")
            label = str(raw.get("id", f"intervention-{position}"))
            candidate = str(raw["candidate"]) if raw.get("candidate") else None
            if candidate and candidate not in self.candidate_ids:
                raise ValueError(
                    f"intervention candidate {candidate!r} is not in race.axis"
                )
            raw_mentions = raw.get("candidate_mentions", [])
            semantics = resolve_event_semantics(
                text,
                self.race,
                operator_config=self.operator_event_config,
                explicit_candidate=candidate,
                explicit_mentions=(raw_mentions if isinstance(raw_mentions, list) else []),
                explicit_relevance=(
                    bool(raw["political_relevance"])
                    if "political_relevance" in raw
                    else None
                ),
                legacy_political=bool(raw.get("political", True)),
            )
            content_kind = str(raw.get("content_kind", "campaign_feed"))
            raw_source_credibility = raw.get("source_credibility")
            if raw_source_credibility is None and content_kind != "custom_raw_event":
                raw_source_credibility = raw.get("credibility", 0.6)
            source_credibility = (
                max(0.0, min(1.0, float(raw_source_credibility)))
                if raw_source_credibility is not None
                else None
            )
            message = Message(
                id=self._next_message_id(label),
                round=round_number,
                author=str(raw.get("source", "experiment")),
                source_type="intervention",
                text=text,
                stance=clamp(float(raw.get("stance", 0.0))),
                sentiment=sentiment(text),
                intensity=max(0.0, min(1.0, float(raw.get("intensity", 0.35)))),
                credibility=max(0.0, min(1.0, float(raw.get("credibility", 0.6)))),
                source_credibility=source_credibility,
                reach=max(0.0, min(1.0, float(raw.get("reach", 0.5)))),
                embedding=hashed_embedding(text),
                candidate=candidate,
                political=bool(raw.get("political", True)),
                political_relevance=bool(semantics["political_relevance"]),
                candidate_mentions=tuple(semantics["candidate_mentions"]),
                content_kind=content_kind,
                strategy_package=(
                    str(raw["strategy_package"])
                    if raw.get("strategy_package")
                    else None
                ),
                creative_id=(
                    str(raw["creative_id"]) if raw.get("creative_id") else None
                ),
                creative_type=(
                    str(raw["creative_type"])
                    if raw.get("creative_type")
                    else None
                ),
                event_id=str(raw["event_id"]) if raw.get("event_id") else None,
                source_refs=tuple(str(value) for value in raw.get("source_refs", [])),
                grounding=tuple(
                    deepcopy(dict(value))
                    for value in raw.get("grounding", [])
                    if isinstance(value, Mapping)
                ),
                media_id=str(raw["media_id"]) if raw.get("media_id") else None,
                media_url=str(raw["media_url"]) if raw.get("media_url") else None,
                ingest_model=(
                    str(raw["ingest_model"]) if raw.get("ingest_model") else None
                ),
                idea_ids=tuple(str(value) for value in raw.get("idea_ids", [])),
                ideas=tuple(str(value) for value in raw.get("ideas", [])),
                turnout_attention=max(
                    0.0, min(3.0, float(raw.get("turnout_attention", 1.0)))
                ),
                author_persona_id=(
                    str(raw["author_persona_id"])
                    if raw.get("author_persona_id")
                    else None
                ),
                target_persona_id=(
                    str(raw["target_persona_id"])
                    if raw.get("target_persona_id")
                    else None
                ),
                persona_voice_id=(
                    str(raw["persona_voice_id"])
                    if raw.get("persona_voice_id")
                    else None
                ),
            )
            message.root_id = message.id
            message.diffusion_kind = "broadcast"
            self.messages.append(message)
            injected.append(message)
            self.events.append(
                {
                    "event": "injection",
                    "round": round_number,
                    "message_id": message.id,
                    "root_id": message.root_id,
                    "label": label,
                    "stance": message.stance,
                    "sentiment": message.sentiment,
                    "reach": message.reach,
                    "source_credibility": message.source_credibility,
                    "effective_broadcast_reach": min(
                        1.0,
                        message.reach
                        * float(
                            self.social_diffusion.get(
                                "broadcast_reach_multiplier", 1.12
                            )
                        ),
                    ),
                    "reserved_feed_slots": self.intervention_feed_slots,
                    "candidate": message.candidate,
                    "political": message.political,
                    "political_relevance": message.political_relevance,
                    "candidate_mentions": list(message.candidate_mentions),
                    "media_id": message.media_id,
                    "media_url": message.media_url,
                    "ingest_model": message.ingest_model,
                    "content_kind": message.content_kind,
                    "strategy_package": message.strategy_package,
                    "creative_id": message.creative_id,
                    "creative_type": message.creative_type,
                    "event_id": message.event_id,
                    "source_refs": list(message.source_refs),
                    "grounding": [deepcopy(row) for row in message.grounding],
                    "idea_ids": list(message.idea_ids),
                    "turnout_attention": message.turnout_attention,
                    "generation": message.generation,
                    "author_persona_id": message.author_persona_id,
                    "target_persona_id": message.target_persona_id,
                    "persona_voice_id": message.persona_voice_id,
                }
            )
        return injected

    def _content_affinity(self, agent: Agent, message: Message) -> float:
        persona = self.agent_personas.get(agent.id, {})
        reception = (
            persona.get("content_reception", {})
            if isinstance(persona, Mapping)
            else {}
        )
        affinities = (
            reception.get("format_affinities", {})
            if isinstance(reception, Mapping)
            else {}
        )
        if not isinstance(affinities, Mapping):
            return 0.5
        key = message.creative_type or message.content_kind
        return max(0.0, min(1.0, float(affinities.get(key, 0.5))))

    def _feed(self, agent: Agent, round_number: int) -> list[Message]:
        interventions = [
            message
            for message in self.messages
            if message.source_type == "intervention"
            and round_number - message.round < self.message_lifetime
            and (agent.id, message.id) not in self.seen
        ]
        local_posts: list[Message] = []
        for neighbor_index in agent.neighbors:
            neighbor = self.agents[neighbor_index]
            local_posts.extend(
                message
                for message in self.posts_by_author[neighbor.id]
                if round_number - message.round < self.message_lifetime
                and (agent.id, message.id) not in self.seen
            )
        candidates = [*interventions, *local_posts]
        self.rng.shuffle(candidates)

        def score(message: Message) -> float:
            semantic = max(0.0, cosine(agent.interests, message.embedding))
            recency = math.exp(-0.5 * max(0, round_number - message.round))
            popularity = 1.0 + math.log1p(message.engagement) * 0.15
            affinity = self._content_affinity(agent, message)
            edge_strength = (
                1.0
                if message.source_type == "intervention"
                else self.edge_influence.get((agent.id, message.author), 0.7)
            )
            generation_decay = float(
                self.social_diffusion.get("generation_feed_decay", 0.97)
            ) ** max(0, message.generation)
            return (
                (0.25 + 0.75 * semantic)
                * recency
                * popularity
                * (0.7 + 0.6 * affinity)
                * (0.72 + 0.36 * edge_strength)
                * generation_decay
            )

        candidates.sort(key=score, reverse=True)
        if not self.intervention_feed_slots or not interventions:
            return candidates[: self.max_feed_items]
        ranked_interventions = sorted(interventions, key=score, reverse=True)
        reserved = ranked_interventions[: self.intervention_feed_slots]
        reserved_ids = {message.id for message in reserved}
        remainder = [message for message in candidates if message.id not in reserved_ids]
        return [*reserved, *remainder[: self.max_feed_items - len(reserved)]]

    def _expose(self, agent: Agent, message: Message, round_number: int) -> bool:
        semantic = max(0.0, cosine(agent.interests, message.embedding))
        relevance = 0.2 + 0.8 * semantic
        affinity = self._content_affinity(agent, message)
        instance = self.resident_instances.get(agent.id, {})
        edge_strength = (
            1.0
            if message.source_type == "intervention"
            else self.edge_influence.get((agent.id, message.author), 0.7)
        )
        reach_multiplier = (
            float(self.social_diffusion.get("broadcast_reach_multiplier", 1.12))
            if message.source_type == "intervention"
            else float(self.social_diffusion.get("network_reach_multiplier", 1.0))
        )
        social_proof_weight = max(
            0.0, float(self.social_diffusion.get("social_proof_weight", 0.16))
        )
        social_proof = 1.0 + min(
            0.45, math.log1p(max(0.0, message.engagement)) * social_proof_weight
        )
        probability = min(
            1.0,
            message.reach
            * reach_multiplier
            * (0.65 + 0.35 * relevance)
            * (0.7 + 0.6 * affinity)
            * (0.72 + 0.36 * edge_strength)
            * social_proof
            * float(instance.get("attention_multiplier", 1.0)),
        )
        if self.rng.random() >= probability:
            return False
        self.seen.add((agent.id, message.id))
        self.message_seen_agents[message.id].add(agent.id)
        root_id = message.root_id or message.id
        prior_root_exposures = self.agent_root_exposure_count[(agent.id, root_id)]
        self.agent_root_exposure_count[(agent.id, root_id)] += 1
        repeat_decay = max(
            0.05,
            min(1.0, float(self.social_diffusion.get("repeat_exposure_decay", 0.38))),
        )
        novelty = max(0.06, repeat_decay ** prior_root_exposures)
        self.root_exposure_agents[root_id].add(agent.id)
        self.root_exposure_round_agents[(root_id, round_number)].add(agent.id)
        agent.exposures += 1
        if message.political:
            agent.political_exposures += max(
                0, int(round(message.turnout_attention))
            )

        before = agent.opinion
        if message.political:
            persona = self.agent_personas.get(agent.id, {})
            reception = (
                persona.get("content_reception", {})
                if isinstance(persona, Mapping)
                else {}
            )
            verification = float(
                reception.get("verification_tendency", 0.5)
                if isinstance(reception, Mapping)
                else 0.5
            )
            skepticism = float(
                reception.get("attack_skepticism", 0.5)
                if isinstance(reception, Mapping)
                else 0.5
            )
            effective_credibility = message.credibility
            if message.source_refs:
                effective_credibility *= 0.86 + 0.28 * verification
            elif message.creative_type in {
                "policy_contrast",
                "record_critique",
                "attack",
                "attack_poster",
                "rebuttal",
            }:
                effective_credibility *= 0.72 - 0.22 * verification
            if message.creative_type in {
                "record_critique",
                "attack",
                "attack_poster",
            }:
                effective_credibility *= 1.0 - 0.42 * skepticism
            difference = message.stance - agent.opinion
            distance = abs(difference)
            openness = max(0.05, 1.0 - distance / max(0.2, 2.0 * agent.confidence))
            arousal = 1.0 + 0.15 * abs(message.sentiment)
            influence = (
                agent.susceptibility
                * message.intensity
                * max(0.02, min(1.0, effective_credibility))
                * relevance
                * arousal
                * (0.35 + 0.65 * openness)
                * novelty
            )
            # Strongly dissonant messages can create a small reactance effect.
            direction = -0.12 if distance > 1.35 else 1.0
            agent.opinion = clamp(agent.opinion + difference * influence * direction)
            self._record_opinion_reason(
                agent,
                round_number=round_number,
                factor_type="social_message_exposure",
                source_id=message.id,
                label=(
                    message.ideas[0]
                    if message.ideas
                    else message.text
                ),
                before=before,
                candidate=message.candidate,
                credibility=effective_credibility,
                relevance=relevance,
                generation=message.generation,
                metadata={
                    "root_id": root_id,
                    "author": message.author,
                    "source_type": message.source_type,
                    "creative_type": message.creative_type,
                    "edge_strength": edge_strength,
                    "exposure_probability": probability,
                    "prior_root_exposures": prior_root_exposures,
                    "novelty_multiplier": novelty,
                },
            )
            agreement = 1.0 - min(1.0, abs(agent.opinion - message.stance) / 2.0)
            response_probability = self.post_probability
        else:
            agreement = 0.65
            if message.content_kind in {
                "custom_raw_event",
                "unverified_claim_response",
                "reported_event_response",
                "rule_reshare_unverified",
            }:
                response_probability = max(
                    self.routine_reply_probability,
                    self.post_probability * 0.8,
                    float(
                        self.social_diffusion.get(
                            "custom_event_response_probability", 0.18
                        )
                    ),
                )
            else:
                response_probability = self.routine_reply_probability
        if message.political:
            self.message_exposure_agents[message.id].add(agent.id)
            self.message_exposure_round_agents[(message.id, round_number)].add(
                agent.id
            )
            effect = self.message_effects.setdefault(
                message.id,
                {
                    "message_id": message.id,
                    "candidate": message.candidate,
                    "strategy_package": message.strategy_package,
                    "creative_id": message.creative_id,
                    "creative_type": message.creative_type,
                    "event_id": message.event_id,
                    "source_refs": list(message.source_refs),
                    "media_id": message.media_id,
                    "ingest_model": message.ingest_model,
                    "content_kind": message.content_kind,
                    "exposed_weight": 0.0,
                    "weighted_opinion_delta": 0.0,
                    "weighted_candidate_support_delta": {
                        candidate_id: 0.0 for candidate_id in self.candidate_ids
                    },
                    "candidate_poll_share_delta_direct": {
                        candidate_id: 0.0 for candidate_id in self.candidate_ids
                    },
                    "candidate_poll_share_delta_direct_by_round": {
                        candidate_id: {} for candidate_id in self.candidate_ids
                    },
                    "exposures": 0,
                },
            )
            effect["exposed_weight"] += agent.weight
            effect["weighted_opinion_delta"] += agent.weight * (
                agent.opinion - before
            )
            likely_voter_weight = self._round_likely_voter_weight
            for candidate_id in self.candidate_ids:
                support_before = self._candidate_support_probability(
                    before, agent.confidence, candidate_id
                )
                support_after = self._candidate_support_probability(
                    agent.opinion, agent.confidence, candidate_id
                )
                weighted_support_delta = (
                    agent.weight
                    * agent.turnout_probability
                    * (support_after - support_before)
                )
                direct_poll_delta = (
                    weighted_support_delta / likely_voter_weight
                    if likely_voter_weight
                    else 0.0
                )
                effect.setdefault("weighted_candidate_support_delta", {}).setdefault(
                    candidate_id, 0.0
                )
                effect["weighted_candidate_support_delta"][candidate_id] += (
                    weighted_support_delta
                )
                effect.setdefault("candidate_poll_share_delta_direct", {}).setdefault(
                    candidate_id, 0.0
                )
                effect["candidate_poll_share_delta_direct"][candidate_id] += (
                    direct_poll_delta
                )
                by_round = effect.setdefault(
                    "candidate_poll_share_delta_direct_by_round", {}
                ).setdefault(candidate_id, {})
                round_key = str(round_number)
                by_round[round_key] = float(by_round.get(round_key, 0.0)) + (
                    direct_poll_delta
                )
            effect["exposures"] += 1
        engage_probability = min(
            0.9,
            response_probability
            * agent.activity
            * float(instance.get("social_energy", 1.0))
            * (1.25 - float(instance.get("share_threshold", 0.55)))
            * (0.35 + 0.35 * relevance + 0.2 * agreement + 0.1 * abs(message.sentiment)),
        )
        engage_probability *= math.sqrt(novelty)
        if message.political:
            engage_probability = min(
                0.94,
                engage_probability
                * max(
                    0.0,
                    float(
                        self.social_diffusion.get(
                            "political_response_multiplier", 1.55
                        )
                    ),
                )
                * (0.78 + 0.3 * edge_strength),
            )
        max_generations = max(
            1, int(self.social_diffusion.get("max_generations", 8))
        )
        engaged = self.rng.random() < engage_probability
        if message.generation >= max_generations:
            engaged = False
        if engaged:
            message.engagement += agent.weight
        if self.log_exposures:
            self.events.append(
                {
                    "event": "exposure",
                    "round": round_number,
                    "agent_id": agent.id,
                    "message_id": message.id,
                    "opinion_before": before,
                    "opinion_after": agent.opinion,
                    "engaged": engaged,
                    "political": message.political,
                    "political_relevance": message.political_relevance,
                    "candidate_mentions": list(message.candidate_mentions),
                    "root_id": root_id,
                    "generation": message.generation,
                    "edge_strength": edge_strength,
                    "exposure_probability": probability,
                    "prior_root_exposures": prior_root_exposures,
                    "novelty_multiplier": novelty,
                }
            )
        return engaged

    def _create_post(self, agent: Agent, parent: Message, round_number: int) -> Message:
        selected_idea_ids: tuple[str, ...] = ()
        selected_ideas: tuple[str, ...] = ()
        activity = self.current_activities.get(agent.id, "going about the day")
        reported_event = parent.content_kind in {
            "custom_raw_event",
            "reported_event_response",
            "unverified_claim_response",
            "rule_reshare_unverified",
        }
        if reported_event:
            persona = self.agent_personas.get(agent.id, {})
            reception = (
                persona.get("content_reception", {})
                if isinstance(persona, Mapping)
                else {}
            )
            try:
                verification = float(reception.get("verification_tendency", 0.5))
            except (TypeError, ValueError):
                verification = 0.5
            digest = hashlib.sha256(
                f"{self.seed}|{agent.id}|{parent.root_id or parent.id}|claim-reaction".encode()
            ).digest()
            draw = int.from_bytes(digest[:8], "big") / float(2**64)
            skepticism = float(reception.get("attack_skepticism", 0.5))
            prior_alignment = 0.5 + 0.5 * abs(agent.opinion)
            skeptical_cutoff = 0.12 + 0.38 * verification + 0.28 * skepticism
            supportive_cutoff = skeptical_cutoff + 0.12 + 0.18 * prior_alignment
            reaction = (
                "skeptical"
                if draw < skeptical_cutoff
                else "supportive"
                if draw < supportive_cutoff
                else "mixed"
            )
            root = next(
                (
                    message
                    for message in self.messages
                    if message.id == (parent.root_id or parent.id)
                ),
                parent,
            )
            topic = root.text
            stance = agent.opinion if parent.political_relevance else 0.0
            content_kind = "reported_event_response"
            context_kind = "reported_event"
        elif not parent.political:
            reaction = "supportive"
            root = next(
                (
                    message
                    for message in self.messages
                    if message.id == (parent.root_id or parent.id)
                ),
                parent,
            )
            topic = root.text
            stance = 0.0
            content_kind = "routine_reply"
            context_kind = "routine"
        elif parent.ideas:
            scored = [
                (cosine(agent.interests, hashed_embedding(idea)), index, idea)
                for index, idea in enumerate(parent.ideas)
            ]
            _, index, idea = max(scored)
            alignment = abs(agent.opinion - parent.stance)
            if alignment < 0.35:
                reaction = "supportive"
            elif alignment < 0.85:
                reaction = "mixed"
            else:
                reaction = "skeptical"
            topic = idea
            stance = agent.opinion
            content_kind = "strategy_response"
            context_kind = "policy"
            selected_ideas = (idea,)
            if index < len(parent.idea_ids):
                selected_idea_ids = (parent.idea_ids[index],)
        else:
            alignment = abs(agent.opinion - parent.stance)
            reaction = "supportive" if alignment < 0.35 else (
                "mixed" if alignment < 0.85 else "skeptical"
            )
            root = next(
                (
                    message
                    for message in self.messages
                    if message.id == (parent.root_id or parent.id)
                ),
                parent,
            )
            topic = root.text
            stance = agent.opinion
            content_kind = "political_response"
            context_kind = "policy"
        persona = self.agent_personas.get(agent.id, {})
        configured_reply_probability = self.social_diffusion.get(
            "rule_authored_reply_probability"
        )
        if configured_reply_probability is None:
            reply_probability = (
                1.0
                if bool(self.social_diffusion.get("rule_authored_text", True))
                else 0.0
            )
        else:
            reply_probability = max(
                0.0, min(1.0, float(configured_reply_probability))
            )
        if reported_event:
            reply_probability = max(
                reply_probability,
                max(
                    0.0,
                    min(
                        1.0,
                        float(
                            self.social_diffusion.get(
                                "custom_event_authored_reply_probability",
                                reply_probability,
                            )
                        ),
                    ),
                ),
            )
        reply_digest = hashlib.sha256(
            f"{self.seed}|{agent.id}|{parent.id}|{round_number}|reply-or-reshare".encode(
                "utf-8"
            )
        ).digest()
        reply_draw = int.from_bytes(reply_digest[:8], "big") / float(2**64)
        rule_authored_text = reply_draw < reply_probability
        if rule_authored_text:
            text, voice = compose_persona_reply(
                persona,
                reaction=reaction,
                topic=topic,
                activity=activity,
                seed_key=f"{self.seed}|{agent.id}|{parent.id}|{round_number}",
                context_kind=context_kind,
            )
            diffusion_kind = "reply"
        else:
            root = next(
                (
                    message
                    for message in self.messages
                    if message.id == (parent.root_id or parent.id)
                ),
                parent,
            )
            text = root.text
            voice = self.agent_voice_profiles.get(
                agent.id, build_persona_voice_profile(persona)
            )
            stance = parent.stance if parent.political else 0.0
            content_kind = (
                "rule_reshare_unverified"
                if reported_event
                else "rule_reshare"
            )
            diffusion_kind = "reshare"
        message = Message(
            id=self._next_message_id("post"),
            round=round_number,
            author=agent.id,
            source_type="agent",
            text=text,
            stance=stance,
            sentiment=sentiment(text),
            intensity=0.16,
            credibility=(
                max(0.05, parent.credibility * 0.9)
                if not rule_authored_text
                else 0.5
            ),
            source_credibility=(
                parent.source_credibility if not rule_authored_text else None
            ),
            reach=1.0,
            embedding=hashed_embedding(text),
            candidate=parent.candidate,
            political=(
                parent.political
                or (rule_authored_text and parent.political_relevance)
            ),
            political_relevance=parent.political_relevance,
            candidate_mentions=parent.candidate_mentions,
            content_kind=content_kind,
            strategy_package=parent.strategy_package,
            creative_id=parent.creative_id,
            creative_type=parent.creative_type,
            event_id=parent.event_id,
            source_refs=parent.source_refs,
            grounding=parent.grounding,
            media_id=parent.media_id,
            media_url=parent.media_url,
            ingest_model=parent.ingest_model,
            idea_ids=selected_idea_ids,
            ideas=selected_ideas,
            generation=parent.generation + 1,
            parent_id=parent.id,
            root_id=parent.root_id or parent.id,
            diffusion_kind=diffusion_kind,
            author_persona_id=self.agent_persona_ids.get(agent.id),
            target_persona_id=parent.target_persona_id,
            persona_voice_id=str(voice.get("voice_id", "")) or None,
        )
        self.messages.append(message)
        self.posts_by_author[agent.id].append(message)
        self.events.append(
            {
                "event": "post",
                "round": round_number,
                "message_id": message.id,
                "author": agent.id,
                "parent_id": parent.id,
                "text": message.text,
                "action": (
                    "authored_reply"
                    if message.diffusion_kind == "reply"
                    else "reshare_without_comment"
                ),
                "reply_to_agent": (
                    parent.author
                    if parent.source_type == "agent"
                    and message.diffusion_kind == "reply"
                    else None
                ),
                "persona_id": self.agent_persona_ids.get(agent.id),
                "persona_voice_id": message.persona_voice_id,
                "stance": message.stance,
                "candidate": message.candidate,
                "political": message.political,
                "political_relevance": message.political_relevance,
                "candidate_mentions": list(message.candidate_mentions),
                "source_credibility": message.source_credibility,
                "content_kind": message.content_kind,
                "strategy_package": message.strategy_package,
                "creative_id": message.creative_id,
                "creative_type": message.creative_type,
                "event_id": message.event_id,
                "source_refs": list(message.source_refs),
                "media_id": message.media_id,
                "media_url": message.media_url,
                "idea_ids": list(message.idea_ids),
                "generation": message.generation,
                "diffusion_kind": message.diffusion_kind,
            }
        )
        return message

    def _routine_topics(self, agent: Agent) -> list[str]:
        topics = [word for word in agent.interest_text.split() if len(word) > 3]
        age = agent.traits.get("age_band", "")
        student = agent.traits.get("student", "")
        additions = {
            "18_24": ["rent", "work schedules", "bus timing", "summer events"],
            "25_34": ["housing", "work", "groceries", "transportation"],
            "35_44": ["childcare", "schools", "commutes", "parks"],
            "45_54": ["road conditions", "work", "taxes", "neighborhood events"],
            "55_64": ["healthcare", "utility bills", "retirement", "community events"],
            "65_plus": ["healthcare appointments", "park access", "road conditions", "community services"],
        }.get(age, ["weather", "groceries", "local services", "community events"])
        if student == "college":
            additions = ["summer classes", "rent", "part-time work", "bus timing"]
        return list(dict.fromkeys(topics + additions))

    def _create_routine_post(self, agent: Agent, round_number: int) -> Message:
        persona = self.agent_personas.get(agent.id)
        if persona is None:
            persona = persona_for_agent(agent, self.seed, locale=self.locale)
            self.agent_personas[agent.id] = persona
            self.agent_persona_ids[agent.id] = str(persona["id"])
            self.agent_voice_profiles[agent.id] = build_persona_voice_profile(
                persona
            )
        authored_persona = persona
        if not persona.get("normal_post_examples"):
            topics = self._routine_topics(agent)
            chosen = self.rng.sample(topics, k=min(2, len(topics)))
            subject = " and ".join(chosen) if chosen else "daily life"
            authored_persona = deepcopy(persona)
            authored_persona["normal_post_examples"] = [
                f"A routine {self.locale['name']} post about {subject}."
            ]
        text, voice = compose_persona_routine_post(
            authored_persona,
            activity=self.current_activities.get(agent.id, "going about the day"),
            seed_key=f"{self.seed}|{agent.id}|routine|{round_number}",
        )
        message = Message(
            id=self._next_message_id("life"),
            round=round_number,
            author=agent.id,
            source_type="agent",
            text=text,
            stance=0.0,
            sentiment=sentiment(text),
            intensity=0.04,
            credibility=0.48,
            reach=1.0,
            embedding=hashed_embedding(text),
            political=False,
            political_relevance=False,
            content_kind="routine_life",
            author_persona_id=self.agent_persona_ids.get(agent.id),
            persona_voice_id=str(voice.get("voice_id", "")) or None,
        )
        message.root_id = message.id
        self.messages.append(message)
        self.posts_by_author[agent.id].append(message)
        self.events.append(
            {
                "event": "routine_post",
                "round": round_number,
                "message_id": message.id,
                "author": agent.id,
                "text": text,
                "persona_id": self.agent_persona_ids.get(agent.id),
                "persona_voice_id": message.persona_voice_id,
                "activity": self.current_activities.get(agent.id),
                "political": False,
                "content_kind": message.content_kind,
            }
        )
        return message

    def _metric(
        self,
        round_number: int,
        exposures: int,
        posts: int,
        political_posts: int = 0,
        routine_posts: int = 0,
        active_agents: int = 0,
        daily_activities: int = 0,
        neighbor_conversations: int = 0,
        injections: int = 0,
    ) -> RoundMetric:
        total = sum(agent.weight for agent in self.agents)
        mean = sum(agent.weight * agent.opinion for agent in self.agents) / total
        variance = (
            sum(agent.weight * (agent.opinion - mean) ** 2 for agent in self.agents) / total
        )
        favorable = sum(agent.weight for agent in self.agents if agent.opinion > 0.2) / total
        unfavorable = sum(agent.weight for agent in self.agents if agent.opinion < -0.2) / total
        poll = self._poll_snapshot()
        return RoundMetric(
            round=round_number,
            mean_opinion=mean,
            favorable_share=favorable,
            unfavorable_share=unfavorable,
            undecided_share=max(0.0, 1.0 - favorable - unfavorable),
            polarization=math.sqrt(variance),
            exposures=exposures,
            agent_posts=posts,
            political_posts=political_posts,
            routine_posts=routine_posts,
            mean_turnout_probability=sum(
                agent.weight * agent.turnout_probability for agent in self.agents
            )
            / total,
            active_agents=active_agents,
            daily_activities=daily_activities,
            neighbor_conversations=neighbor_conversations,
            injections=injections,
            **poll,
        )

    def _poll_snapshot(self) -> dict[str, Any]:
        config = self.scenario.get("polling", {})
        if not isinstance(config, Mapping):
            config = {}
        temperature = max(0.04, float(config.get("opinion_temperature", 0.22)))
        undecided_ceiling = max(
            0.0, min(0.9, float(config.get("undecided_ceiling", 0.58)))
        )
        undecided_band = max(0.04, float(config.get("undecided_band", 0.2)))
        model_error = max(0.0, float(config.get("win_odds_model_error", 0.04)))
        likely_weight = 0.0
        positive_weight = 0.0
        negative_weight = 0.0
        undecided_weight = 0.0
        mean_margin = 0.0
        variance = 0.0
        expected_participants = 0.0
        for agent in self.agents:
            turnout = agent.turnout_probability
            preference = 1.0 / (1.0 + math.exp(-agent.opinion / temperature))
            undecided = (
                undecided_ceiling
                * (1.0 - agent.confidence)
                * math.exp(-abs(agent.opinion) / undecided_band)
            )
            undecided = max(0.0, min(0.85, undecided))
            represented_likely = agent.weight * turnout
            likely_weight += represented_likely
            positive_weight += represented_likely * (1.0 - undecided) * preference
            negative_weight += represented_likely * (1.0 - undecided) * (1.0 - preference)
            undecided_weight += represented_likely * undecided

            expected_margin = turnout * (2.0 * preference - 1.0)
            mean_margin += expected_margin
            variance += max(0.0, turnout - expected_margin * expected_margin)
            expected_participants += turnout
        model_variance = (model_error * max(1.0, expected_participants)) ** 2
        standard_deviation = math.sqrt(max(1e-9, variance + model_variance))
        positive_win = NormalDist().cdf(mean_margin / standard_deviation)
        return {
            "candidate_poll_shares": {
                self.positive_candidate_id: (
                    positive_weight / likely_weight if likely_weight else 0.0
                ),
                self.negative_candidate_id: (
                    negative_weight / likely_weight if likely_weight else 0.0
                ),
            },
            "poll_undecided_share": undecided_weight / likely_weight if likely_weight else 1.0,
            "candidate_win_probabilities": {
                self.positive_candidate_id: positive_win,
                self.negative_candidate_id: 1.0 - positive_win,
            },
        }

    def _record_agent_state(self) -> None:
        for agent in self.agents:
            self.opinion_history[agent.id].append(agent.opinion)
            self.turnout_history[agent.id].append(agent.turnout_probability)

    def refresh_current_round_metric(self) -> RoundMetric:
        """Recompute the pending round after blocking external agent actions."""
        if not self.metrics:
            raise RuntimeError("cannot refresh a simulation before round zero")
        previous = self.metrics[-1]
        self._update_turnout_probabilities()
        refreshed = self._metric(
            previous.round,
            previous.exposures,
            previous.agent_posts,
            previous.political_posts,
            previous.routine_posts,
            active_agents=previous.active_agents,
            daily_activities=previous.daily_activities,
            neighbor_conversations=previous.neighbor_conversations,
            injections=previous.injections,
        )
        self.metrics[-1] = refreshed
        for agent in self.agents:
            if self.opinion_history[agent.id]:
                self.opinion_history[agent.id][-1] = agent.opinion
            if self.turnout_history[agent.id]:
                self.turnout_history[agent.id][-1] = agent.turnout_probability
        return refreshed

    def run(
        self,
        on_round: Callable[["Simulation", RoundMetric], None] | None = None,
        before_round: Callable[["Simulation", int], None] | None = None,
    ) -> dict[str, Any]:
        survey_config = self.scenario.get("initial_persona_survey", {})
        if (
            isinstance(survey_config, Mapping)
            and survey_config.get("enabled", False)
            and not self.initial_persona_survey_report.get("applied_to_agents", False)
        ):
            raise RuntimeError(
                "initial persona survey must complete before round zero; no random fallback is allowed"
            )
        self.current_activities = {
            agent.id: self._activity_for_round(agent, 1) for agent in self.agents
        }
        self._update_turnout_probabilities()
        self.metrics.append(self._metric(0, 0, 0, 0, 0))
        self._record_agent_state()
        if on_round:
            on_round(self, self.metrics[-1])
        for round_number in range(1, self.rounds + 1):
            # External stimuli must become terminal and enter the queue before the
            # round number advances, so queue_intervention can target this round.
            if before_round:
                before_round(self, round_number)
            with self._injection_lock:
                self.current_round = round_number
            self._round_turnout_before = {
                agent.id: agent.turnout_probability for agent in self.agents
            }
            self._round_opinion_before = {
                agent.id: agent.opinion for agent in self.agents
            }
            self._round_likely_voter_weight = sum(
                agent.weight * agent.turnout_probability for agent in self.agents
            )
            self.current_activities = {
                agent.id: self._activity_for_round(agent, round_number)
                for agent in self.agents
            }
            injected = self._inject(round_number)
            timeline = self.scenario.get("timeline", {})
            rounds_per_day = (
                max(1, int(timeline.get("rounds_per_day", 6)))
                if isinstance(timeline, Mapping)
                else 6
            )
            day_index = min(4, max(0, (round_number - 1) // rounds_per_day))
            active = [
                agent
                for agent in self.agents
                if self.rng.random()
                < min(
                    1.0,
                    self.activation_probability
                    * agent.activity
                    * float(
                        self.resident_instances.get(agent.id, {}).get(
                            "daily_availability", [1.0] * 5
                        )[day_index]
                    ),
                )
            ]
            self.rng.shuffle(active)
            exposures = 0
            posts = 0
            political_posts = 0
            routine_posts = 0
            daily_activities = 0
            neighbor_conversations = 0
            activity_event_probability = float(
                self.scenario.get("routine_life", {}).get(
                    "activity_event_probability", 0.12
                )
                if isinstance(self.scenario.get("routine_life", {}), Mapping)
                else 0.12
            )
            for agent in active:
                if self.rng.random() < max(0.0, min(1.0, activity_event_probability)):
                    self.events.append(
                        {
                            "event": "daily_activity",
                            "round": round_number,
                            "agent_id": agent.id,
                            "persona_id": self.agent_persona_ids.get(agent.id),
                            "activity": self.current_activities.get(agent.id),
                            "political": False,
                        }
                    )
                    daily_activities += 1
                if self.rng.random() < min(
                    0.9, self.routine_post_probability * agent.activity
                ):
                    self._create_routine_post(agent, round_number)
                    posts += 1
                    routine_posts += 1
                posted = False
                for message in self._feed(agent, round_number):
                    engaged = self._expose(agent, message, round_number)
                    if (agent.id, message.id) in self.seen:
                        exposures += 1
                    if engaged and not posted:
                        response = self._create_post(agent, message, round_number)
                        posts += 1
                        if response.political:
                            political_posts += 1
                        else:
                            routine_posts += 1
                        if (
                            response.diffusion_kind == "reply"
                            and response.parent_id
                            and response.parent_id == message.id
                            and message.source_type == "agent"
                        ):
                            neighbor_conversations += 1
                        posted = True
            self._update_turnout_probabilities()
            self._record_same_round_turnout_effects(round_number)
            self.metrics.append(
                self._metric(
                    round_number,
                    exposures,
                    posts,
                    political_posts,
                    routine_posts,
                    active_agents=len(active),
                    daily_activities=daily_activities,
                    neighbor_conversations=neighbor_conversations,
                    injections=len(injected),
                )
            )
            self._record_agent_state()
            if round_number == self.rounds:
                # The final callback is itself the terminal commit barrier. Marking
                # completion here ensures summary() resolves every ballot inside it.
                with self._injection_lock:
                    self.completed = True
            if on_round:
                on_round(self, self.metrics[-1])
        with self._injection_lock:
            self.completed = True
        return self.summary()

    def _cohorts(self) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {}
        report_traits = self.scenario.get(
            "report_traits", ["age_band", "education", "income_band", "employment"]
        )
        min_agents = int(self.scenario.get("min_cohort_agents", 10))
        for trait in report_traits:
            groups: defaultdict[str, list[Agent]] = defaultdict(list)
            for agent in self.agents:
                groups[agent.traits.get(str(trait), "unknown")].append(agent)
            rows: list[dict[str, Any]] = []
            for value, agents in sorted(groups.items()):
                if len(agents) < min_agents:
                    continue
                weight = sum(agent.weight for agent in agents)
                initial = sum(agent.weight * agent.initial_opinion for agent in agents) / weight
                final = sum(agent.weight * agent.opinion for agent in agents) / weight
                rows.append(
                    {
                        "value": value,
                        "simulated_agents": len(agents),
                        "represented_population": weight,
                        "initial_mean": initial,
                        "final_mean": final,
                        "lift": final - initial,
                    }
                )
            result[str(trait)] = rows
        return result

    def _final_vote(self) -> dict[str, Any]:
        if self.vote_result is not None:
            return self.vote_result
        voting = self.scenario.get("voting", {})
        if not isinstance(voting, Mapping):
            voting = {}
        timeline = self.scenario.get("timeline", {})
        rounds_per_day = int(timeline.get("rounds_per_day", 6)) if isinstance(
            timeline, Mapping
        ) else 6
        half_life_days = float(voting.get("opinion_half_life_days", 1.25))
        half_life_rounds = max(1.0, half_life_days * rounds_per_day)
        rng = random.Random(self.seed + 81_337)
        totals = {
            **{candidate_id: 0.0 for candidate_id in self.candidate_ids},
            "abstain": 0.0,
            "undecided": 0.0,
        }
        llm_weight = 0.0
        agent_ballots: list[dict[str, Any]] = []
        response_counts = {
            "asked": len(self.agents),
            "will_vote_yes": 0,
            "will_vote_no": 0,
            "undecided": 0,
            "candidate_choices": {
                candidate_id: 0 for candidate_id in self.candidate_ids
            },
        }
        for agent in self.agents:
            history = self.opinion_history.get(agent.id, [agent.opinion])
            weights = [
                math.exp(-math.log(2) * (len(history) - 1 - index) / half_life_rounds)
                for index in range(len(history))
            ]
            temporal_opinion = sum(
                weight * opinion for weight, opinion in zip(weights, history)
            ) / sum(weights)
            override = self.vote_overrides.get(agent.id)
            intent = self.vote_intents.get(agent.id)
            turnout_probability_used = agent.turnout_probability
            if override:
                choice = override["choice"]
                will_vote = bool(override.get("will_vote", choice != "abstain"))
                source = str(override.get("source", "llm"))
                llm_weight += agent.weight
            else:
                if intent:
                    intent_weight = max(
                        0.0,
                        min(0.65, float(voting.get("llm_turnout_intent_weight", 0.22))),
                    )
                    if bool(intent.get("will_vote")):
                        turnout_probability_used += intent_weight * (
                            1.0 - turnout_probability_used
                        )
                    else:
                        turnout_probability_used *= 1.0 - intent_weight
                    llm_weight += agent.weight
                will_vote = rng.random() < turnout_probability_used
                source = "llm_intent+turnout_model" if intent else "heuristic"
                if not will_vote:
                    choice = "abstain"
                elif (
                    intent
                    and bool(intent.get("will_vote"))
                    and intent.get("choice") in self.candidate_ids
                ):
                    choice = str(intent["choice"])
                else:
                    uncertainty = (1.0 - agent.confidence) * 0.12
                    latent = temporal_opinion + rng.gauss(0.0, uncertainty)
                    if abs(latent) < 0.015 and rng.random() < 0.15:
                        choice = "undecided"
                    else:
                        choice = (
                            self.positive_candidate_id
                            if latent >= 0
                            else self.negative_candidate_id
                        )
            agent.vote_choice = choice
            self.ballots[agent.id] = choice
            totals[choice] += agent.weight
            response_counts["will_vote_yes" if will_vote else "will_vote_no"] += 1
            if will_vote:
                if choice in self.candidate_ids:
                    response_counts["candidate_choices"][choice] += 1
                else:
                    response_counts["undecided"] += 1
            reasoning = self._agent_reasoning_snapshot(agent, choice=choice)
            agent_ballots.append(
                {
                    "agent_id": agent.id,
                    "persona_id": self.agent_persona_ids.get(agent.id),
                    "represented_weight": agent.weight,
                    "turnout_probability": agent.turnout_probability,
                    "turnout_probability_used": turnout_probability_used,
                    "will_vote": will_vote,
                    "candidate_choice": (
                        choice if choice in self.candidate_ids else None
                    ),
                    "candidate_status": "undecided" if choice == "undecided" else None,
                    "source": source,
                    "current_opinion": agent.opinion,
                    "temporal_opinion": temporal_opinion,
                    "confidence": agent.confidence,
                    "primary_reason": reasoning.get("primary_factor"),
                    "secondary_reason": reasoning.get("secondary_factor"),
                    "turnout_factors": reasoning.get("turnout_factors"),
                    "explanation": reasoning.get("explanation"),
                    "llm_stated_reason": (
                        str(override.get("reason", ""))
                        if override
                        else str(intent.get("reason", ""))
                        if intent
                        else ""
                    ),
                }
            )
        votes_cast = sum(totals[candidate_id] for candidate_id in self.candidate_ids)
        electorate = sum(totals.values())
        represented_expected_participants = sum(
            agent.weight * agent.turnout_probability for agent in self.agents
        )
        persona_groups: defaultdict[str, list[Agent]] = defaultdict(list)
        for agent in self.agents:
            persona_groups[self.agent_persona_ids.get(agent.id, "unassigned")].append(agent)
        persona_turnout = []
        for persona_id, members in sorted(persona_groups.items()):
            weight = sum(agent.weight for agent in members)
            choice_weights: defaultdict[str, float] = defaultdict(float)
            for agent in members:
                choice_weights[agent.vote_choice or "unresolved"] += agent.weight
            member_votes = sum(
                choice_weights[candidate_id] for candidate_id in self.candidate_ids
            )
            persona_turnout.append(
                {
                    "persona_id": persona_id,
                    "agent_count": len(members),
                    "represented_population": weight,
                    "initial_mean_turnout_probability": sum(
                        agent.weight * agent.initial_turnout_probability
                        for agent in members
                    )
                    / weight,
                    "final_mean_turnout_probability": sum(
                        agent.weight * agent.turnout_probability for agent in members
                    )
                    / weight,
                    "expected_represented_participants": sum(
                        agent.weight * agent.turnout_probability for agent in members
                    ),
                    "realized_participation_share": 1.0
                    - choice_weights["abstain"] / weight,
                    "candidate_vote_share": {
                        candidate_id: (
                            choice_weights[candidate_id] / member_votes
                            if member_votes
                            else 0.0
                        )
                        for candidate_id in self.candidate_ids
                    },
                    "abstain_share": choice_weights["abstain"] / weight,
                    "unresolved_share": choice_weights["undecided"] / weight,
                }
            )
        self.vote_result = {
            "method": "dynamic persona-level turnout probability with LLM intent as bounded evidence plus recency-weighted synthetic choice",
            "opinion_half_life_days": half_life_days,
            "opinion_half_life_rounds": half_life_rounds,
            "represented_electorate": electorate,
            "represented_expected_participants": represented_expected_participants,
            "expected_participation_share": represented_expected_participants / electorate
            if electorate
            else 0.0,
            "represented_votes_cast": votes_cast,
            "candidate_ids": list(self.candidate_ids),
            "candidate_votes": {
                candidate_id: totals[candidate_id]
                for candidate_id in self.candidate_ids
            },
            "candidate_vote_share": {
                candidate_id: totals[candidate_id] / votes_cast if votes_cast else 0.0
                for candidate_id in self.candidate_ids
            },
            "winner": (
                max(self.candidate_ids, key=lambda candidate_id: totals[candidate_id])
                if votes_cast
                else None
            ),
            "abstain_share": totals["abstain"] / electorate if electorate else 0.0,
            "unresolved_share": totals["undecided"] / electorate if electorate else 0.0,
            "llm_delegate_votes": len(self.vote_overrides),
            "llm_delegate_intents": len(self.vote_intents),
            "llm_delegate_represented_weight": llm_weight,
            "agent_responses": response_counts,
            "agent_ballots": agent_ballots,
            "persona_turnout": persona_turnout,
            "turnout_probability_model": {
                "base": voting.get("base_turnout_probability", 0.64),
                "age_adjustments": voting.get("age_turnout_adjustments", {}),
                "civic_tie_adjustments": voting.get("civic_tie_adjustments", {}),
                "sentiment_conviction_weight": voting.get(
                    "sentiment_conviction_weight", 0.12
                ),
                "sentiment_movement_weight": voting.get(
                    "sentiment_movement_weight", 0.06
                ),
                "exposure_mobilization_weight": voting.get(
                    "exposure_mobilization_weight", 0.05
                ),
                "near_neutral_penalty": voting.get("near_neutral_penalty", 0.035),
            },
            "warning": "This is a synthetic terminal action, not a forecast or estimate of real turnout.",
        }
        return self.vote_result

    def _influence_attribution(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        agents_by_id = {agent.id: agent for agent in self.agents}
        messages_by_id = {message.id: message for message in self.messages}

        def empty_aggregate() -> dict[str, Any]:
            return {
                "candidate": None,
                "exposed_weight": 0.0,
                "weighted_opinion_delta": 0.0,
                "weighted_candidate_aligned_opinion_delta": 0.0,
                "weighted_turnout_delta_among_exposed": 0.0,
                "same_round_turnout_exposed_weight": 0.0,
                "weighted_turnout_delta_same_round_among_exposed": 0.0,
                "weighted_candidate_mobilization_delta_same_round": 0.0,
                "weighted_candidate_expected_vote_delta_same_round": 0.0,
                "engagement_weight": 0.0,
                "exposures": 0,
            }

        by_package: defaultdict[str, dict[str, Any]] = defaultdict(empty_aggregate)
        by_media: defaultdict[str, dict[str, Any]] = defaultdict(empty_aggregate)
        by_creative: defaultdict[str, dict[str, Any]] = defaultdict(empty_aggregate)
        by_event: defaultdict[str, dict[str, Any]] = defaultdict(empty_aggregate)
        for raw in self.message_effects.values():
            row = dict(raw)
            weight = float(row["exposed_weight"])
            message_id = str(row["message_id"])
            message = messages_by_id.get(message_id)
            exposed_agents = [
                agents_by_id[agent_id]
                for agent_id in self.message_exposure_agents.get(message_id, set())
                if agent_id in agents_by_id
            ]
            weighted_turnout_delta = sum(
                agent.weight
                * (agent.turnout_probability - agent.initial_turnout_probability)
                for agent in exposed_agents
            )
            same_round_turnout = self.message_round_turnout_effects.get(
                message_id, {}
            )
            same_round_turnout_weight = float(
                same_round_turnout.get("exposed_weight", 0.0)
            )
            weighted_same_round_turnout_delta = float(
                same_round_turnout.get("weighted_turnout_delta", 0.0)
            )
            weighted_candidate_mobilization_delta = float(
                same_round_turnout.get(
                    "weighted_candidate_mobilization_delta", 0.0
                )
            )
            weighted_candidate_expected_vote_delta = float(
                same_round_turnout.get(
                    "weighted_candidate_expected_vote_delta", 0.0
                )
            )
            candidate = row.get("candidate")
            candidate_direction = (
                1.0
                if candidate == self.positive_candidate_id
                else -1.0
                if candidate == self.negative_candidate_id
                else 0.0
            )
            row["round"] = message.round if message else None
            row["generation"] = message.generation if message else None
            row["engagement_weight"] = float(message.engagement if message else 0.0)
            row["engagement_rate"] = (
                row["engagement_weight"] / weight if weight else 0.0
            )
            row["mean_opinion_delta_per_exposure"] = (
                float(row["weighted_opinion_delta"]) / weight if weight else 0.0
            )
            row["weighted_candidate_aligned_opinion_delta"] = (
                candidate_direction * float(row["weighted_opinion_delta"])
            )
            row["mean_candidate_aligned_opinion_delta_per_exposure"] = (
                row["weighted_candidate_aligned_opinion_delta"] / weight
                if weight
                else 0.0
            )
            row["weighted_turnout_delta_among_exposed"] = weighted_turnout_delta
            row["mean_turnout_delta_among_exposed"] = (
                weighted_turnout_delta / weight if weight else 0.0
            )
            row["same_round_turnout_exposed_weight"] = (
                same_round_turnout_weight
            )
            row["weighted_turnout_delta_same_round_among_exposed"] = (
                weighted_same_round_turnout_delta
            )
            row["mean_turnout_delta_same_round_among_exposed"] = (
                weighted_same_round_turnout_delta / same_round_turnout_weight
                if same_round_turnout_weight
                else 0.0
            )
            row["weighted_candidate_mobilization_delta_same_round"] = (
                weighted_candidate_mobilization_delta
            )
            row["mean_candidate_mobilization_delta_same_round_per_exposure"] = (
                weighted_candidate_mobilization_delta
                / same_round_turnout_weight
                if same_round_turnout_weight
                else 0.0
            )
            row["weighted_candidate_expected_vote_delta_same_round"] = (
                weighted_candidate_expected_vote_delta
            )
            row[
                "mean_candidate_expected_vote_delta_same_round_per_exposure"
            ] = (
                weighted_candidate_expected_vote_delta
                / same_round_turnout_weight
                if same_round_turnout_weight
                else 0.0
            )
            row["same_round_turnout_effects"] = list(
                same_round_turnout.get("rounds", [])
            )
            rows.append(row)
            for field, target in (
                ("strategy_package", by_package),
                ("media_id", by_media),
                ("creative_id", by_creative),
                ("event_id", by_event),
            ):
                key = row.get(field)
                if not key:
                    continue
                aggregate_row = target[str(key)]
                if aggregate_row["candidate"] is None:
                    aggregate_row["candidate"] = candidate
                elif aggregate_row["candidate"] != candidate:
                    aggregate_row["candidate"] = "mixed"
                for metric in (
                    "exposed_weight",
                    "weighted_opinion_delta",
                    "weighted_candidate_aligned_opinion_delta",
                    "weighted_turnout_delta_among_exposed",
                    "same_round_turnout_exposed_weight",
                    "weighted_turnout_delta_same_round_among_exposed",
                    "weighted_candidate_mobilization_delta_same_round",
                    "weighted_candidate_expected_vote_delta_same_round",
                    "engagement_weight",
                    "exposures",
                ):
                    aggregate_row[metric] += float(row.get(metric, 0.0))

        def aggregate(values: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
            result = []
            for key, value in values.items():
                weight = float(value["exposed_weight"])
                result.append(
                    {
                        "id": key,
                        **value,
                        "mean_opinion_delta_per_exposure": (
                            float(value["weighted_opinion_delta"]) / weight
                            if weight
                            else 0.0
                        ),
                        "mean_candidate_aligned_opinion_delta_per_exposure": (
                            float(value["weighted_candidate_aligned_opinion_delta"])
                            / weight
                            if weight
                            else 0.0
                        ),
                        "mean_turnout_delta_among_exposed": (
                            float(value["weighted_turnout_delta_among_exposed"])
                            / weight
                            if weight
                            else 0.0
                        ),
                        "mean_turnout_delta_same_round_among_exposed": (
                            float(
                                value[
                                    "weighted_turnout_delta_same_round_among_exposed"
                                ]
                            )
                            / float(value["same_round_turnout_exposed_weight"])
                            if float(value["same_round_turnout_exposed_weight"])
                            else 0.0
                        ),
                        "mean_candidate_mobilization_delta_same_round_per_exposure": (
                            float(
                                value[
                                    "weighted_candidate_mobilization_delta_same_round"
                                ]
                            )
                            / float(value["same_round_turnout_exposed_weight"])
                            if float(value["same_round_turnout_exposed_weight"])
                            else 0.0
                        ),
                        "mean_candidate_expected_vote_delta_same_round_per_exposure": (
                            float(
                                value[
                                    "weighted_candidate_expected_vote_delta_same_round"
                                ]
                            )
                            / float(value["same_round_turnout_exposed_weight"])
                            if float(value["same_round_turnout_exposed_weight"])
                            else 0.0
                        ),
                        "engagement_rate": (
                            float(value["engagement_weight"]) / weight
                            if weight
                            else 0.0
                        ),
                    }
                )
            return sorted(
                result,
                key=lambda row: abs(
                    row["weighted_candidate_aligned_opinion_delta"]
                ),
                reverse=True,
            )

        rows.sort(
            key=lambda row: abs(row["weighted_opinion_delta"]), reverse=True
        )
        return {
            "method": "immediate bounded opinion updates, same-round turnout movement among exposed synthetic agents, and a separate final-minus-initial exposed-cohort turnout association",
            "messages": rows[:100],
            "strategy_packages": aggregate(by_package),
            "creatives": aggregate(by_creative),
            "civic_events": aggregate(by_event),
            "generated_media": aggregate(by_media),
            "warning": "Opinion movement is recorded at exposure. Same-round turnout can still include concurrent stimuli; cumulative turnout association can include all later stimuli. All attribution is descriptive and overlapping; use paired same-seed control and treatment runs for causal evaluation.",
        }

    def _candidate_message_impact_report(self) -> dict[str, Any]:
        """Rank posts, media cascades, and replies for either race candidate.

        Direct poll movement is computed at each exposure from the exact before/after
        resident state. The final score carries each movement through subsequent
        states and applies the configured ballot half-life to those states. Terminal
        ballot figures describe the exposed cohort; they are deliberately labeled as
        associations because later and concurrent stimuli can affect the same residents.
        """

        messages_by_id = {message.id: message for message in self.messages}
        agents_by_id = {agent.id: agent for agent in self.agents}
        metrics_by_round = {int(metric.round): metric for metric in self.metrics}
        effects_by_id = {
            str(message_id): dict(effect)
            for message_id, effect in self.message_effects.items()
            if message_id in messages_by_id
        }
        exposure_rounds_by_message: defaultdict[str, dict[int, set[str]]]
        exposure_rounds_by_message = defaultdict(dict)
        for (message_id, round_number), agent_ids in (
            self.message_exposure_round_agents.items()
        ):
            exposure_rounds_by_message[message_id][int(round_number)] = set(
                agent_ids
            )
        voting = self.scenario.get("voting", {})
        voting = voting if isinstance(voting, Mapping) else {}
        timeline = self.scenario.get("timeline", {})
        rounds_per_day = (
            max(1, int(timeline.get("rounds_per_day", 6)))
            if isinstance(timeline, Mapping)
            else 6
        )
        half_life_rounds = max(
            1.0,
            float(voting.get("opinion_half_life_days", 1.25))
            * rounds_per_day,
        )
        terminal_round = int(self.metrics[-1].round) if self.metrics else 0
        completed_vote = self.vote_result if self.completed else None
        final_votes_cast = float(
            (completed_vote or {}).get("represented_votes_cast", 0.0)
        )
        ballot_round_weights = [
            math.exp(
                -math.log(2)
                * max(0, terminal_round - round_number)
                / half_life_rounds
            )
            for round_number in range(terminal_round + 1)
        ]
        ballot_weight_total = sum(ballot_round_weights)

        def persistent_ballot_weight(round_number: int) -> float:
            """Weight a step change by every later state used by the ballot."""

            if not ballot_weight_total:
                return 0.0
            start = max(0, min(terminal_round, round_number))
            return sum(ballot_round_weights[start:]) / ballot_weight_total
        likely_weight_by_round: dict[int, float] = {}

        def likely_weight(round_number: int) -> float:
            if round_number not in likely_weight_by_round:
                total = 0.0
                for agent in self.agents:
                    history = self.turnout_history.get(agent.id, [])
                    turnout = (
                        history[min(round_number, len(history) - 1)]
                        if history
                        else agent.turnout_probability
                    )
                    total += agent.weight * turnout
                likely_weight_by_round[round_number] = total
            return likely_weight_by_round[round_number]

        media_luna_observations: defaultdict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "views": 0,
                "agent_ids": set(),
                "round_agent_ids": defaultdict(set),
                "direct_by_candidate_round": {
                    candidate_id: defaultdict(float)
                    for candidate_id in self.candidate_ids
                },
            }
        )
        for event in self.events:
            if event.get("event") != "llm_action" or not event.get(
                "stimulus_media_id"
            ):
                continue
            agent = agents_by_id.get(str(event.get("agent_id", "")))
            opinion_before = event.get("opinion_before")
            opinion_after = event.get("opinion_after")
            if agent is None or opinion_before is None or opinion_after is None:
                continue
            media_id = str(event["stimulus_media_id"])
            round_number = int(event.get("round", 0))
            observation = media_luna_observations[media_id]
            observation["views"] += 1
            observation["agent_ids"].add(agent.id)
            observation["round_agent_ids"][round_number].add(agent.id)
            history = self.turnout_history.get(agent.id, [])
            turnout = (
                history[min(round_number, len(history) - 1)]
                if history
                else agent.turnout_probability
            )
            denominator = likely_weight(round_number)
            for candidate_id in self.candidate_ids:
                support_before = self._candidate_support_probability(
                    float(opinion_before), agent.confidence, candidate_id
                )
                support_after = self._candidate_support_probability(
                    float(opinion_after), agent.confidence, candidate_id
                )
                direct_delta = (
                    agent.weight
                    * turnout
                    * (support_after - support_before)
                    / denominator
                    if denominator
                    else 0.0
                )
                observation["direct_by_candidate_round"][candidate_id][
                    round_number
                ] += direct_delta

        def message_label(message: Message) -> str:
            text = " ".join(message.text.split())
            return text[:180] + ("…" if len(text) > 180 else "")

        def build_item(
            item_id: str,
            message_ids: list[str],
            category: str,
            candidate_id: str,
        ) -> dict[str, Any]:
            messages = [
                messages_by_id[message_id]
                for message_id in message_ids
                if message_id in messages_by_id
            ]
            messages.sort(key=lambda message: (message.round, message.generation, message.id))
            source = (
                next(
                    (
                        message
                        for message in messages
                        if message.source_type == "intervention"
                    ),
                    messages[0],
                )
                if messages
                else None
            )
            direct_by_round: defaultdict[int, float] = defaultdict(float)
            weighted_support_delta = 0.0
            exposure_count = 0
            engagement_weight = 0.0
            for message_id in message_ids:
                effect = effects_by_id.get(message_id, {})
                exposure_count += int(effect.get("exposures", 0))
                engagement_weight += float(
                    getattr(messages_by_id.get(message_id), "engagement", 0.0)
                )
                weighted_support_delta += float(
                    effect.get("weighted_candidate_support_delta", {}).get(
                        candidate_id, 0.0
                    )
                )
                for raw_round, value in effect.get(
                    "candidate_poll_share_delta_direct_by_round", {}
                ).get(candidate_id, {}).items():
                    direct_by_round[int(raw_round)] += float(value)
            luna_observation = (
                media_luna_observations.get(item_id, {})
                if category == "media"
                else {}
            )
            for raw_round, value in luna_observation.get(
                "direct_by_candidate_round", {}
            ).get(candidate_id, {}).items():
                direct_by_round[int(raw_round)] += float(value)
            immediate_poll_push = sum(direct_by_round.values())
            final_temporal_push = (
                sum(
                    value * persistent_ballot_weight(round_number)
                    for round_number, value in direct_by_round.items()
                )
                if self.completed
                else None
            )

            exposed_agent_ids: set[str] = set()
            exposure_round_agents: defaultdict[int, set[str]] = defaultdict(set)
            for message_id in message_ids:
                exposed_agent_ids.update(
                    self.message_exposure_agents.get(message_id, set())
                )
                for round_number, agent_ids in exposure_rounds_by_message.get(
                    message_id, {}
                ).items():
                    exposure_round_agents[int(round_number)].update(agent_ids)
            for agent_id in luna_observation.get("agent_ids", set()):
                exposed_agent_ids.add(str(agent_id))
            for round_number, agent_ids in luna_observation.get(
                "round_agent_ids", {}
            ).items():
                exposure_round_agents[int(round_number)].update(agent_ids)
            exposed_agents = [
                agents_by_id[agent_id]
                for agent_id in exposed_agent_ids
                if agent_id in agents_by_id
            ]
            represented_exposure_weight = sum(agent.weight for agent in exposed_agents)

            temporal_rows: list[dict[str, Any]] = []
            temporal_weight = 0.0
            weighted_temporal_delta = 0.0
            for round_number, agent_ids in sorted(exposure_round_agents.items()):
                before = metrics_by_round.get(round_number - 1)
                after = metrics_by_round.get(round_number)
                if before is None or after is None:
                    continue
                round_weight = sum(
                    agents_by_id[agent_id].weight
                    for agent_id in agent_ids
                    if agent_id in agents_by_id
                )
                poll_delta = float(
                    after.candidate_poll_shares.get(candidate_id, 0.0)
                ) - float(before.candidate_poll_shares.get(candidate_id, 0.0))
                temporal_weight += round_weight
                weighted_temporal_delta += round_weight * poll_delta
                temporal_rows.append(
                    {
                        "round": round_number,
                        "represented_exposure_weight": round_weight,
                        "candidate_poll_share_change": poll_delta,
                        "direct_candidate_poll_push": direct_by_round.get(
                            round_number, 0.0
                        ),
                    }
                )
            temporal_poll_association = (
                weighted_temporal_delta / temporal_weight if temporal_weight else 0.0
            )

            initial_expected_vote_weight = 0.0
            final_expected_vote_weight = 0.0
            realized_candidate_vote_weight = 0.0
            realized_cast_vote_weight = 0.0
            if completed_vote:
                for agent in exposed_agents:
                    initial_expected_vote_weight += (
                        agent.weight
                        * agent.initial_turnout_probability
                        * self._candidate_support_probability(
                            agent.initial_opinion, agent.confidence, candidate_id
                        )
                    )
                    final_expected_vote_weight += (
                        agent.weight
                        * agent.turnout_probability
                        * self._candidate_support_probability(
                            agent.opinion, agent.confidence, candidate_id
                        )
                    )
                    ballot = self.ballots.get(agent.id)
                    if ballot in self.candidate_ids:
                        realized_cast_vote_weight += agent.weight
                    if ballot == candidate_id:
                        realized_candidate_vote_weight += agent.weight
            final_expected_vote_delta = (
                final_expected_vote_weight - initial_expected_vote_weight
                if completed_vote
                else None
            )
            final_ballot_delta_vs_initial_expectation = (
                realized_candidate_vote_weight - initial_expected_vote_weight
                if completed_vote
                else None
            )
            return {
                "id": item_id,
                "category": category,
                "candidate": candidate_id,
                "round": (
                    min(message.round for message in messages)
                    if messages
                    else min(
                        luna_observation.get("direct_by_candidate_round", {})
                        .get(candidate_id, {0: 0.0})
                        .keys(),
                        default=0,
                    )
                ),
                "last_exposure_round": max(exposure_round_agents, default=None),
                "author": source.author if source else "media-stimulus",
                "source_type": source.source_type if source else "media",
                "text": message_label(source) if source else item_id,
                "content_kind": source.content_kind if source else "media_stimulus",
                "creative_type": source.creative_type if source else None,
                "strategy_package": source.strategy_package if source else None,
                "media_id": (
                    source.media_id
                    if source and category != "media"
                    else item_id if category == "media" else None
                ),
                "media_url": source.media_url if source else None,
                "parent_id": source.parent_id if source else None,
                "generation": source.generation if source else 0,
                "message_count": len(messages),
                "reply_count": sum(message.parent_id is not None for message in messages),
                "message_ids": [message.id for message in messages],
                "exposures": exposure_count,
                "luna_media_views": int(luna_observation.get("views", 0)),
                "represented_unique_exposure_weight": represented_exposure_weight,
                "engagement_weight": engagement_weight,
                "weighted_candidate_support_delta_direct": weighted_support_delta,
                "immediate_candidate_poll_push": immediate_poll_push,
                "final_temporally_weighted_poll_push_estimate": final_temporal_push,
                "temporal_candidate_poll_change_after_exposure": temporal_poll_association,
                "temporal_rounds": temporal_rows,
                "initial_expected_candidate_vote_weight_among_exposed": (
                    initial_expected_vote_weight if completed_vote else None
                ),
                "final_expected_candidate_vote_weight_among_exposed": (
                    final_expected_vote_weight if completed_vote else None
                ),
                "final_expected_candidate_vote_delta_among_exposed": (
                    final_expected_vote_delta
                ),
                "final_expected_candidate_vote_delta_share_of_final_votes": (
                    final_expected_vote_delta / final_votes_cast
                    if final_expected_vote_delta is not None and final_votes_cast
                    else None
                ),
                "realized_candidate_vote_weight_among_exposed": (
                    realized_candidate_vote_weight if completed_vote else None
                ),
                "realized_candidate_vote_share_among_exposed_voters": (
                    realized_candidate_vote_weight / realized_cast_vote_weight
                    if completed_vote and realized_cast_vote_weight
                    else None
                ),
                "final_ballot_delta_vs_initial_expectation": (
                    final_ballot_delta_vs_initial_expectation
                ),
                "final_ballot_delta_share_of_final_votes": (
                    final_ballot_delta_vs_initial_expectation / final_votes_cast
                    if final_ballot_delta_vs_initial_expectation is not None
                    and final_votes_cast
                    else None
                ),
            }

        top_level_groups = {
            message_id: [message_id]
            for message_id in effects_by_id
            if messages_by_id[message_id].parent_id is None
        }
        reply_groups = {
            message_id: [message_id]
            for message_id in effects_by_id
            if messages_by_id[message_id].parent_id is not None
        }
        media_groups: defaultdict[str, list[str]] = defaultdict(list)
        for message in self.messages:
            media_id = message.media_id
            if media_id:
                media_groups[str(media_id)].append(message.id)
        for media_id in media_luna_observations:
            media_groups.setdefault(media_id, [])

        category_groups: dict[str, Mapping[str, list[str]]] = {
            "posts": top_level_groups,
            "media": media_groups,
            "replies": reply_groups,
        }
        by_candidate: dict[str, Any] = {}
        for candidate_id in self.candidate_ids:
            candidate_categories: dict[str, Any] = {}
            for category, groups in category_groups.items():
                items = [
                    build_item(item_id, message_ids, category, candidate_id)
                    for item_id, message_ids in groups.items()
                ]

                def strongest(field: str) -> list[dict[str, Any]]:
                    eligible = [
                        row
                        for row in items
                        if row.get(field) is not None
                        and float(row.get(field, 0.0)) > 0.0
                    ]
                    eligible.sort(key=lambda row: float(row[field]), reverse=True)
                    return eligible[:8]

                candidate_categories[category] = {
                    "evaluated_items": len(items),
                    "strongest_immediate_push": strongest(
                        "immediate_candidate_poll_push"
                    ),
                    "strongest_final_push": strongest(
                        "final_temporally_weighted_poll_push_estimate"
                    ),
                }
            by_candidate[candidate_id] = {
                "candidate": candidate_id,
                "categories": candidate_categories,
            }
        return {
            "schema": "swarmlab-candidate-message-impact-v1",
            "complete": self.completed,
            "current_round": terminal_round,
            "candidate_ids": list(self.candidate_ids),
            "final_vote_half_life_rounds": half_life_rounds,
            "by_candidate": by_candidate,
            "method": "Immediate push is the exact sum of exposure-level changes to the selected candidate's synthetic likely-voter poll numerator divided by the contemporaneous likely-voter weight. Final push treats each direct change as persistent and weights every subsequent resident state with the same exponential half-life used by the terminal ballot. Temporal change is the exposure-weighted observed poll movement over the same rounds. Terminal ballot and expected-vote values describe the exposed cohort.",
            "warning": "Direct and recency-weighted scores are within-model attribution, not empirical causal effects. Temporal poll changes include concurrent activity. Final exposed-cohort ballot associations include selection into exposure, later stimuli, turnout randomness, and overlapping cascades. Media totals intentionally overlap the post and reply rows carrying that media.",
        }

    def _strategy_impact_report(
        self, attribution: Mapping[str, Any]
    ) -> dict[str, Any]:
        manifest = [
            dict(row)
            for row in self.scenario.get("strategy_manifest", [])
            if isinstance(row, Mapping) and row.get("creative_id")
        ]
        known_creatives = {str(row["creative_id"]) for row in manifest}
        for raw in self.dynamic_intervention_history:
            creative_id = str(raw.get("creative_id", raw.get("id", "")))
            if not creative_id or creative_id in known_creatives:
                continue
            manifest.append(
                {
                    "id": raw.get("id", creative_id),
                    "creative_id": creative_id,
                    "candidate": raw.get("candidate"),
                    "round": int(raw.get("round", 1)),
                    "headline": raw.get("headline", raw.get("id", creative_id)),
                    "creative_type": raw.get("creative_type", "dynamic_event"),
                    "channel": "image" if raw.get("media_id") else "text",
                    "text": raw.get("text", ""),
                    "media_id": raw.get("media_id"),
                    "source_refs": list(raw.get("source_refs", [])),
                    "dynamic": True,
                }
            )
            known_creatives.add(creative_id)
        metrics_by_round = {int(metric.round): metric for metric in self.metrics}
        creative_effects = {
            str(row.get("id")): row
            for row in attribution.get("creatives", [])
            if isinstance(row, Mapping) and row.get("id")
        }
        creatives_by_round: defaultdict[int, list[str]] = defaultdict(list)
        for row in manifest:
            creatives_by_round[int(row.get("round", 1))].append(
                str(row["creative_id"])
            )
        event_ids_by_round: defaultdict[int, list[str]] = defaultdict(list)
        for event in self.campaign_events:
            event_ids_by_round[int(event["round"])].append(str(event["id"]))
        reposts_by_creative: defaultdict[str, int] = defaultdict(int)
        for event in self.events:
            creative_id = event.get("creative_id")
            if creative_id and event.get("event") in {"post", "llm_action"}:
                reposts_by_creative[str(creative_id)] += 1

        rows: list[dict[str, Any]] = []
        for creative in manifest:
            creative_id = str(creative["creative_id"])
            round_number = int(creative.get("round", 1))
            candidate = str(creative.get("candidate") or "")
            before = metrics_by_round.get(max(0, round_number - 1))
            after = metrics_by_round.get(round_number)
            effect = dict(creative_effects.get(creative_id, {}))
            observed = after is not None
            candidate_poll_delta = None
            candidate_win_odds_delta = None
            overall_turnout_delta = None
            if before is not None and after is not None:
                candidate_poll_delta = float(
                    after.candidate_poll_shares.get(candidate, 0.0)
                ) - float(before.candidate_poll_shares.get(candidate, 0.0))
                candidate_win_odds_delta = float(
                    after.candidate_win_probabilities.get(candidate, 0.0)
                ) - float(before.candidate_win_probabilities.get(candidate, 0.0))
                overall_turnout_delta = float(
                    after.mean_turnout_probability - before.mean_turnout_probability
                )
            rows.append(
                {
                    "creative_id": creative_id,
                    "candidate": candidate,
                    "round": round_number,
                    "headline": creative.get("headline"),
                    "creative_type": creative.get("creative_type"),
                    "channel": creative.get("channel", "text"),
                    "text": creative.get("text"),
                    "media_id": creative.get("media_id"),
                    "source_refs": list(creative.get("source_refs", [])),
                    "dynamic": bool(creative.get("dynamic", False)),
                    "observed": observed,
                    "exposures": int(effect.get("exposures", 0)),
                    "represented_exposure_weight": float(
                        effect.get("exposed_weight", 0.0)
                    ),
                    "engagement_rate": float(effect.get("engagement_rate", 0.0)),
                    "agent_reposts": reposts_by_creative[creative_id],
                    "candidate_aligned_direct_opinion_delta_per_exposure": float(
                        effect.get(
                            "mean_candidate_aligned_opinion_delta_per_exposure",
                            0.0,
                        )
                    ),
                    "turnout_delta_same_round_among_exposed": float(
                        effect.get(
                            "mean_turnout_delta_same_round_among_exposed", 0.0
                        )
                    ),
                    "candidate_mobilization_delta_same_round_per_exposure": float(
                        effect.get(
                            "mean_candidate_mobilization_delta_same_round_per_exposure",
                            0.0,
                        )
                    ),
                    "candidate_expected_vote_delta_same_round_per_exposure": float(
                        effect.get(
                            "mean_candidate_expected_vote_delta_same_round_per_exposure",
                            0.0,
                        )
                    ),
                    "cumulative_turnout_association_among_exposed": float(
                        effect.get("mean_turnout_delta_among_exposed", 0.0)
                    ),
                    "candidate_poll_share_delta_same_round": candidate_poll_delta,
                    "candidate_win_probability_delta_same_round": candidate_win_odds_delta,
                    "mean_turnout_probability_delta_same_round": overall_turnout_delta,
                    "concurrent_creatives": [
                        value
                        for value in creatives_by_round[round_number]
                        if value != creative_id
                    ],
                    "concurrent_civic_events": event_ids_by_round[round_number],
                }
            )

        def ranked(candidate: str, field: str) -> list[dict[str, Any]]:
            candidates = [
                row
                for row in rows
                if row["candidate"] == candidate
                and row["observed"]
                and row[field] is not None
            ]
            candidates.sort(key=lambda row: float(row[field]), reverse=True)
            return [
                {
                    "creative_id": row["creative_id"],
                    "headline": row["headline"],
                    "channel": row["channel"],
                    "creative_type": row["creative_type"],
                    "value": row[field],
                }
                for row in candidates
            ]

        channel_summary: dict[str, dict[str, dict[str, Any]]] = {}
        for candidate in self.candidate_ids:
            channel_summary[candidate] = {}
            for channel in ("image", "text"):
                selected = [
                    row
                    for row in rows
                    if row["candidate"] == candidate
                    and row["channel"] == channel
                    and row["observed"]
                ]
                exposure_weight = sum(
                    float(row["represented_exposure_weight"]) for row in selected
                )
                channel_summary[candidate][channel] = {
                    "creative_count": len(selected),
                    "represented_exposure_weight": exposure_weight,
                    "mean_candidate_aligned_direct_opinion_delta_per_exposure": (
                        sum(
                            float(row["represented_exposure_weight"])
                            * float(
                                row[
                                    "candidate_aligned_direct_opinion_delta_per_exposure"
                                ]
                            )
                            for row in selected
                        )
                        / exposure_weight
                        if exposure_weight
                        else 0.0
                    ),
                    "mean_turnout_delta_same_round_among_exposed": (
                        sum(
                            float(row["represented_exposure_weight"])
                            * float(
                                row[
                                    "turnout_delta_same_round_among_exposed"
                                ]
                            )
                            for row in selected
                        )
                        / exposure_weight
                        if exposure_weight
                        else 0.0
                    ),
                    "mean_candidate_mobilization_delta_same_round_per_exposure": (
                        sum(
                            float(row["represented_exposure_weight"])
                            * float(
                                row[
                                    "candidate_mobilization_delta_same_round_per_exposure"
                                ]
                            )
                            for row in selected
                        )
                        / exposure_weight
                        if exposure_weight
                        else 0.0
                    ),
                    "mean_candidate_expected_vote_delta_same_round_per_exposure": (
                        sum(
                            float(row["represented_exposure_weight"])
                            * float(
                                row[
                                    "candidate_expected_vote_delta_same_round_per_exposure"
                                ]
                            )
                            for row in selected
                        )
                        / exposure_weight
                        if exposure_weight
                        else 0.0
                    ),
                    "mean_same_round_candidate_poll_share_delta": (
                        sum(
                            float(row["candidate_poll_share_delta_same_round"] or 0.0)
                            for row in selected
                        )
                        / len(selected)
                        if selected
                        else 0.0
                    ),
                    "mean_same_round_candidate_win_probability_delta": (
                        sum(
                            float(
                                row["candidate_win_probability_delta_same_round"]
                                or 0.0
                            )
                            for row in selected
                        )
                        / len(selected)
                        if selected
                        else 0.0
                    ),
                }

        rankings = {
            candidate: {
                "direct_candidate_aligned_opinion": ranked(
                    candidate,
                    "candidate_aligned_direct_opinion_delta_per_exposure",
                ),
                "same_round_turnout_movement_among_exposed": ranked(
                    candidate, "turnout_delta_same_round_among_exposed"
                ),
                "candidate_mobilization_same_round": ranked(
                    candidate,
                    "candidate_mobilization_delta_same_round_per_exposure",
                ),
                "candidate_expected_vote_same_round": ranked(
                    candidate,
                    "candidate_expected_vote_delta_same_round_per_exposure",
                ),
                "cumulative_turnout_association_among_exposed": ranked(
                    candidate, "cumulative_turnout_association_among_exposed"
                ),
                "same_round_poll_share_change": ranked(
                    candidate, "candidate_poll_share_delta_same_round"
                ),
                "same_round_win_odds_change": ranked(
                    candidate, "candidate_win_probability_delta_same_round"
                ),
                "engagement_rate": ranked(candidate, "engagement_rate"),
            }
            for candidate in self.candidate_ids
        }
        return {
            "schema": "swarmlab-strategy-impact-v2",
            "current_round": int(self.metrics[-1].round),
            "complete": self.completed,
            "creatives": rows,
            "candidate_channel_summary": channel_summary,
            "rankings": rankings,
            "method": "Direct opinion movement is captured at exposure. Exposed-cohort turnout movement compares turnout immediately before and after the exposure round. Candidate mobilization weights that turnout change by the exposed resident's modeled support for the creative's candidate; candidate expected-vote change combines that mobilization with same-round preference movement. Cumulative association compares final/current with initial turnout. Poll, win-odds, and overall turnout deltas compare the scheduled round with the preceding round.",
            "warning": "Same-round changes can be shared by concurrent creatives, civic events, ordinary activity, and diffusion. Cumulative turnout association includes later stimuli. These are descriptive diagnostics, not causal lift estimates.",
        }

    def _strategy_spread(self) -> dict[str, Any]:
        manifest = self.scenario.get("strategy_manifest", [])
        package_meta = {
            str(row.get("package")): row
            for row in manifest
            if isinstance(row, Mapping) and row.get("package")
        }
        package_counts: defaultdict[str, int] = defaultdict(int)
        max_generation: defaultdict[str, int] = defaultdict(int)
        idea_counts: defaultdict[str, int] = defaultdict(int)
        for event in self.events:
            if event.get("event") not in {"post", "llm_action"} or not event.get(
                "strategy_package"
            ):
                continue
            package = str(event["strategy_package"])
            package_counts[package] += 1
            max_generation[package] = max(
                max_generation[package], int(event.get("generation", 0))
            )
            for idea_id in event.get("idea_ids", []):
                idea_counts[str(idea_id)] += 1
        packages = []
        for key in sorted(package_meta):
            row = package_meta[key]
            packages.append(
                {
                    "package": key,
                    "candidate": row.get("candidate"),
                    "headline": row.get("headline"),
                    "scheduled_round": row.get("round"),
                    "agent_reposts": package_counts[key],
                    "max_generation": max_generation[key],
                }
            )
        return {
            "packages": packages,
            "idea_reposts": [
                {"idea_id": idea_id, "agent_reposts": count}
                for idea_id, count in sorted(
                    idea_counts.items(), key=lambda item: (-item[1], item[0])
                )
            ],
        }

    def _persona_allocation_summary(self) -> dict[str, Any]:
        profiles = self.persona_catalog.get("profiles", [])
        if not isinstance(profiles, list) or not profiles:
            counts: defaultdict[str, int] = defaultdict(int)
            for persona_id in self.agent_persona_ids.values():
                counts[persona_id] += 1
            rows = [
                {"persona_id": persona_id, "agent_count": count}
                for persona_id, count in sorted(counts.items())
            ]
        else:
            rows = [
                {
                    "persona_id": profile.get("id"),
                    "alias": profile.get("alias"),
                    "agent_count": int(profile.get("agent_count", 0)),
                    "modeled_share": float(profile.get("modeled_share", 0.0)),
                    "represented_population": float(
                        profile.get("represented_population", 0.0)
                    ),
                }
                for profile in profiles
            ]
        return {
            "persona_count": len(rows),
            "simulated_agent_count": len(self.agents),
            "all_agents_initialized": len(self.agent_persona_ids) == len(self.agents),
            "minimum_agents_per_persona": min(
                (int(row["agent_count"]) for row in rows), default=0
            ),
            "maximum_agents_per_persona": max(
                (int(row["agent_count"]) for row in rows), default=0
            ),
            "profiles": rows,
        }

    def _agent_reasoning_snapshot(
        self, agent: Agent, *, choice: str | None = None
    ) -> dict[str, Any]:
        aggregates: dict[tuple[str, str, str, str | None], dict[str, Any]] = {}
        for row in self.agent_reasoning.get(agent.id, []):
            key = (
                str(row.get("factor_type", "unknown")),
                str(row.get("source_id", "unknown")),
                str(row.get("label", "modeled factor")),
                row.get("candidate") if row.get("candidate") in self.candidate_ids else None,
            )
            aggregate = aggregates.setdefault(
                key,
                {
                    "factor_type": key[0],
                    "source_id": key[1],
                    "label": key[2],
                    "candidate": key[3],
                    "net_opinion_contribution": 0.0,
                    "absolute_movement": 0.0,
                    "encounters": 0,
                    "first_round": int(row.get("round", 0)),
                    "last_round": int(row.get("round", 0)),
                },
            )
            delta = float(row.get("delta", 0.0))
            aggregate["net_opinion_contribution"] += delta
            aggregate["absolute_movement"] += abs(delta)
            aggregate["encounters"] += 1
            aggregate["first_round"] = min(
                aggregate["first_round"], int(row.get("round", 0))
            )
            aggregate["last_round"] = max(
                aggregate["last_round"], int(row.get("round", 0))
            )

        preference_sign = (
            1.0
            if choice == self.positive_candidate_id
            else -1.0
            if choice == self.negative_candidate_id
            else 1.0
            if agent.opinion >= 0
            else -1.0
        )
        factors = list(aggregates.values())
        for factor in factors:
            contribution = float(factor["net_opinion_contribution"])
            aligned = preference_sign * contribution
            factor["decision_alignment"] = aligned
            factor["role"] = (
                "supporting"
                if aligned > 1e-12
                else "countervailing"
                if aligned < -1e-12
                else "contextual"
            )
            factor["decision_strength"] = max(0.0, aligned) + 0.12 * abs(
                contribution
            ) + 0.03 * float(factor["absolute_movement"])
        factors.sort(
            key=lambda row: (
                float(row["decision_strength"]),
                int(row["last_round"]),
                str(row["source_id"]),
            ),
            reverse=True,
        )
        primary = deepcopy(factors[0]) if factors else None
        secondary = deepcopy(factors[1]) if len(factors) > 1 else None
        override = self.vote_overrides.get(agent.id)
        if override and override.get("reason"):
            stated = {
                "factor_type": "llm_stated_vote_reason",
                "source_id": str(override.get("source", "llm")),
                "label": str(override["reason"]),
                "candidate": (
                    override.get("choice")
                    if override.get("choice") in self.candidate_ids
                    else None
                ),
                "net_opinion_contribution": 0.0,
                "absolute_movement": 0.0,
                "encounters": 1,
                "first_round": self.current_round,
                "last_round": self.current_round,
                "decision_alignment": 1.0,
                "decision_strength": 1.0,
                "role": "supporting",
            }
            secondary = primary
            primary = stated

        support = {
            candidate_id: self._candidate_support_probability(
                agent.opinion, agent.confidence, candidate_id
            )
            for candidate_id in self.candidate_ids
        }
        undecided_probability = max(0.0, 1.0 - sum(support.values()))
        preferred = (
            choice
            if choice in self.candidate_ids
            else max(support, key=support.get)
            if support
            else None
        )
        base_turnout = self._base_turnout_probability(agent)
        turnout_factors = [
            {
                "factor": "demographic and civic baseline",
                "contribution": base_turnout,
            },
            {
                "factor": "current preference conviction",
                "contribution": agent.turnout_probability - base_turnout,
            },
            {
                "factor": "political information encounters",
                "contribution": 1.0 - math.exp(-agent.political_exposures / 8.0),
            },
        ]
        turnout_factors.sort(key=lambda row: abs(float(row["contribution"])), reverse=True)
        primary_label = str(primary.get("label")) if primary else "baseline uncertainty"
        secondary_label = (
            str(secondary.get("label")) if secondary else "no distinct secondary factor"
        )
        participation = (
            "likely"
            if agent.turnout_probability >= 0.67
            else "uncertain"
            if agent.turnout_probability >= 0.4
            else "unlikely"
        )
        return {
            "agent_id": agent.id,
            "persona_id": self.agent_persona_ids.get(agent.id),
            "represented_weight": agent.weight,
            "current_opinion": agent.opinion,
            "initial_opinion": agent.initial_opinion,
            "opinion_movement": agent.opinion - agent.initial_opinion,
            "confidence": agent.confidence,
            "candidate_support_probabilities": support,
            "undecided_probability": undecided_probability,
            "modeled_preference": preferred,
            "turnout_probability": agent.turnout_probability,
            "primary_factor": primary,
            "secondary_factor": secondary,
            "top_factors": deepcopy(factors[:8]),
            "turnout_factors": turnout_factors,
            "explanation": (
                f"Modeled preference: {preferred or 'undecided'}; primarily {primary_label}; "
                f"secondarily {secondary_label}. Participation is {participation}."
            ),
            "reasoning_event_count": len(self.agent_reasoning.get(agent.id, [])),
        }

    def _all_agent_reasoning(self) -> dict[str, Any]:
        rows = [self._agent_reasoning_snapshot(agent) for agent in self.agents]
        aggregates: defaultdict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"agent_count": 0, "represented_weight": 0.0}
        )
        for agent, row in zip(self.agents, rows):
            primary = row.get("primary_factor") or {}
            key = (
                str(row.get("modeled_preference") or "undecided"),
                str(primary.get("label", "baseline uncertainty")),
            )
            aggregates[key]["agent_count"] += 1
            aggregates[key]["represented_weight"] += agent.weight
        factor_summary = [
            {
                "modeled_preference": key[0],
                "factor": key[1],
                **value,
            }
            for key, value in aggregates.items()
        ]
        factor_summary.sort(
            key=lambda row: float(row["represented_weight"]), reverse=True
        )
        return {
            "schema": "swarmlab-agent-reasoning-v1",
            "round": self.current_round,
            "agent_count": len(rows),
            "agents": rows,
            "primary_factor_summary": factor_summary,
        }

    def _memetic_diffusion_report(self) -> dict[str, Any]:
        lineages: defaultdict[str, list[Message]] = defaultdict(list)
        for message in self.messages:
            lineages[message.root_id or message.id].append(message)
        rows: list[dict[str, Any]] = []
        for root_id, messages in lineages.items():
            messages.sort(key=lambda row: (row.round, row.id))
            root = next((row for row in messages if row.id == root_id), messages[0])
            exposed_agents = self.root_exposure_agents.get(root_id, set())
            represented_exposure = sum(
                self.agents_by_id[agent_id].weight
                for agent_id in exposed_agents
                if agent_id in self.agents_by_id
            )
            descendants = [row for row in messages if row.id != root_id]
            local_exposures = set()
            for message in descendants:
                local_exposures.update(self.message_seen_agents.get(message.id, set()))
            rows.append(
                {
                    "root_id": root_id,
                    "root_text": root.text,
                    "root_source_type": root.source_type,
                    "candidate": root.candidate,
                    "political": root.political,
                    "creative_type": root.creative_type,
                    "event_id": root.event_id,
                    "first_round": root.round,
                    "last_round": max(row.round for row in messages),
                    "message_count": len(messages),
                    "reply_count": sum(
                        row.diffusion_kind == "reply" for row in descendants
                    ),
                    "reshare_count": sum(
                        row.diffusion_kind == "reshare" for row in descendants
                    ),
                    "max_generation": max(row.generation for row in messages),
                    "unique_exposed_agents": len(exposed_agents),
                    "represented_exposure": represented_exposure,
                    "network_propagated_agents": len(local_exposures),
                    "cascade_rate": (
                        len(descendants) / len(exposed_agents)
                        if exposed_agents
                        else 0.0
                    ),
                }
            )
        rows.sort(
            key=lambda row: (
                int(row["unique_exposed_agents"]),
                int(row["message_count"]),
                str(row["root_id"]),
            ),
            reverse=True,
        )
        report_limit = max(
            20, int(self.social_diffusion.get("diffusion_report_limit", 300))
        )
        reported = [
            row
            for index, row in enumerate(rows)
            if index < report_limit or row["root_source_type"] == "intervention"
        ]
        return {
            "schema": "swarmlab-memetic-diffusion-v1",
            "graph": deepcopy(self.graph_stats),
            "total_lineages": len(rows),
            "reported_lineages": len(reported),
            "lineages": reported,
        }

    def _social_network_snapshot(self) -> dict[str, Any]:
        """Return structural ties plus live, replayable activity and event overlays."""

        message_counts: defaultdict[str, dict[str, int]] = defaultdict(
            lambda: {"posts": 0, "replies": 0, "reshares": 0}
        )
        for message in self.messages:
            if message.source_type != "agent" or message.author not in self.agents_by_id:
                continue
            message_counts[message.author]["posts"] += 1
            if message.diffusion_kind == "reply":
                message_counts[message.author]["replies"] += 1
            elif message.diffusion_kind == "reshare":
                message_counts[message.author]["reshares"] += 1

        delegate_ids = set(self.llm_delegate_cohorts)
        activity_window = max(
            1,
            int(self.scenario.get("dashboard_graph_activity_window_rounds", 3)),
        )
        activity_floor = max(0, self.current_round - activity_window + 1)
        activity_rows: dict[tuple[str, str], dict[str, Any]] = {}
        recent_active_ids: set[str] = set()
        for message in self.messages:
            if message.round < activity_floor or message.round > self.current_round:
                continue
            if message.source_type != "agent" or message.author not in self.agents_by_id:
                continue
            viewers = self.message_seen_agents.get(message.id, set())
            if viewers:
                recent_active_ids.add(message.author)
            for viewer_id in viewers:
                if viewer_id == message.author or viewer_id not in self.agents_by_id:
                    continue
                recent_active_ids.add(viewer_id)
                key = (message.author, viewer_id)
                row = activity_rows.setdefault(
                    key,
                    {
                        "source": message.author,
                        "target": viewer_id,
                        "messages": 0,
                        "last_round": message.round,
                        "reply_messages": 0,
                        "reshare_messages": 0,
                        "root_ids": set(),
                    },
                )
                row["messages"] += 1
                row["last_round"] = max(int(row["last_round"]), message.round)
                row["reply_messages"] += int(message.diffusion_kind == "reply")
                row["reshare_messages"] += int(message.diffusion_kind == "reshare")
                row["root_ids"].add(message.root_id or message.id)
        activity_edges = [
            {
                **{key: value for key, value in row.items() if key != "root_ids"},
                "root_ids": sorted(row["root_ids"]),
            }
            for row in sorted(
                activity_rows.values(),
                key=lambda value: (
                    -int(value["last_round"]),
                    -int(value["messages"]),
                    str(value["source"]),
                    str(value["target"]),
                ),
            )[:2000]
        ]
        nodes = [
            {
                "id": agent.id,
                "persona_id": self.agent_persona_ids.get(agent.id),
                "opinion": agent.opinion,
                "turnout_probability": agent.turnout_probability,
                "represented_weight": agent.weight,
                "degree": len(agent.neighbors),
                "llm_delegate": agent.id in delegate_ids,
                "activity": self.current_activities.get(agent.id),
                "exposures": agent.exposures,
                "political_exposures": agent.political_exposures,
                "recently_active": agent.id in recent_active_ids,
                **message_counts[agent.id],
            }
            for agent in self.agents
        ]

        edge_strengths: dict[tuple[str, str], float] = {}
        for viewer in self.agents:
            for author_index in viewer.neighbors:
                author = self.agents[author_index]
                if viewer.id == author.id:
                    continue
                pair = tuple(sorted((viewer.id, author.id)))
                strength = float(
                    self.edge_influence.get((viewer.id, author.id), 0.7)
                )
                edge_strengths[pair] = max(edge_strengths.get(pair, 0.0), strength)
        edge_limit = max(
            500,
            min(
                len(edge_strengths),
                int(self.scenario.get("dashboard_graph_edge_limit", 6000)),
            ),
        )
        ranked_edges = sorted(
            edge_strengths.items(),
            key=lambda row: hashlib.sha256(
                f"{self.seed}|{row[0][0]}|{row[0][1]}".encode("utf-8")
            ).digest(),
        )[:edge_limit]
        edges = [
            {"source": pair[0], "target": pair[1], "strength": strength}
            for pair, strength in ranked_edges
        ]

        event_rows: list[dict[str, Any]] = []
        for raw in self.dynamic_intervention_history:
            event_id = str(raw.get("event_id") or raw.get("id") or "")
            if not event_id:
                continue
            roots = [
                message
                for message in self.messages
                if message.source_type == "intervention"
                and (message.event_id == event_id or message.creative_id == event_id)
            ]
            if not roots:
                continue
            root_ids = {message.root_id or message.id for message in roots}
            root_message_ids = {message.id for message in roots}
            descendants = [
                message
                for message in self.messages
                if (message.root_id or message.id) in root_ids
                and message.id not in root_message_ids
            ]
            direct_viewers: set[str] = set()
            lineage_viewers: set[str] = set()
            for root in roots:
                direct_viewers.update(self.message_seen_agents.get(root.id, set()))
                lineage_viewers.update(
                    self.root_exposure_agents.get(root.root_id or root.id, set())
                )
            public_actors = {
                message.author
                for message in descendants
                if message.source_type == "agent"
                and message.author in self.agents_by_id
            }
            reply_actors = {
                message.author
                for message in descendants
                if message.diffusion_kind == "reply"
                and message.author in self.agents_by_id
            }
            reshare_actors = {
                message.author
                for message in descendants
                if message.diffusion_kind == "reshare"
                and message.author in self.agents_by_id
            }
            matching_sources = {event_id, *root_ids, *root_message_ids}
            llm_action_events = [
                event
                for event in self.events
                if event.get("event") == "llm_action"
                and str(event.get("salient_source_id") or "") in matching_sources
            ]
            transmission_pairs: set[tuple[str, str]] = set()
            for message in descendants:
                if message.author not in self.agents_by_id:
                    continue
                for viewer_id in self.message_seen_agents.get(message.id, set()):
                    if viewer_id != message.author and viewer_id in self.agents_by_id:
                        transmission_pairs.add((message.author, viewer_id))
            event_rows.append(
                {
                    "event_id": event_id,
                    "round": min(message.round for message in roots),
                    "text": str(raw.get("text") or raw.get("headline") or event_id),
                    "direct_viewer_ids": sorted(direct_viewers),
                    "lineage_viewer_ids": sorted(lineage_viewers),
                    "public_actor_ids": sorted(public_actors),
                    "reply_actor_ids": sorted(reply_actors),
                    "reshare_actor_ids": sorted(reshare_actors),
                    "llm_reactor_ids": sorted(
                        {
                            str(event.get("agent_id"))
                            for event in llm_action_events
                            if event.get("agent_id")
                        }
                    ),
                    "llm_public_actor_ids": sorted(
                        {
                            str(event.get("agent_id"))
                            for event in llm_action_events
                            if event.get("agent_id") and event.get("message_id")
                        }
                    ),
                    "transmission_edges": [
                        {"source": source, "target": target}
                        for source, target in sorted(transmission_pairs)
                    ],
                }
            )
        revision_payload = {
            "round": self.current_round,
            "nodes": [
                (
                    node["id"],
                    round(float(node["opinion"]), 6),
                    round(float(node["turnout_probability"]), 6),
                    int(node["posts"]),
                    int(node["replies"]),
                    int(node["reshares"]),
                    int(node["exposures"]),
                    str(node.get("activity") or ""),
                )
                for node in nodes
            ],
            "activity_edges": activity_edges,
            "custom_events": [
                (
                    row["event_id"],
                    len(row["direct_viewer_ids"]),
                    len(row["lineage_viewer_ids"]),
                    len(row["public_actor_ids"]),
                    len(row["reply_actor_ids"]),
                    len(row["reshare_actor_ids"]),
                    len(row["llm_reactor_ids"]),
                    len(row["transmission_edges"]),
                )
                for row in event_rows
            ],
        }
        revision = hashlib.sha256(
            repr(revision_payload).encode("utf-8")
        ).hexdigest()[:20]
        return {
            "schema": "swarmlab-social-network-v1",
            "round": self.current_round,
            "revision": revision,
            "layout_hint": "opinion_axis_with_stable_persona_jitter",
            "nodes": nodes,
            "edges": edges,
            "edge_count_total": len(edge_strengths),
            "edge_count_rendered": len(edges),
            "activity_window_rounds": activity_window,
            "activity_edges": activity_edges,
            "activity_edge_count": len(activity_rows),
            "recent_active_node_ids": sorted(recent_active_ids),
            "custom_events": event_rows,
        }

    def _custom_event_reaction_report(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        metric_by_round = {metric.round: metric for metric in self.metrics}
        for raw in self.dynamic_intervention_history:
            event_id = str(raw.get("event_id") or raw.get("id") or "")
            if not event_id:
                continue
            roots = [
                message
                for message in self.messages
                if message.source_type == "intervention"
                and (
                    message.event_id == event_id
                    or message.creative_id == event_id
                )
            ]
            if not roots:
                continue
            root_ids = {message.root_id or message.id for message in roots}
            direct_agents: set[str] = set()
            lineage_agents: set[str] = set()
            for message in roots:
                direct_agents.update(self.message_seen_agents.get(message.id, set()))
                lineage_agents.update(
                    self.root_exposure_agents.get(message.root_id or message.id, set())
                )
            descendants = [
                message
                for message in self.messages
                if (message.root_id or message.id) in root_ids
                and message.id not in {root.id for root in roots}
            ]
            llm_action_events = [
                event
                for event in self.events
                if event.get("event") == "llm_action"
                and str(event.get("salient_source_id") or "")
                in {event_id, *root_ids}
            ]
            llm_reactions = [
                event
                for event in llm_action_events
                if not event.get("auxiliary_public_action")
            ]
            llm_cohort_updates = [
                event
                for event in self.events
                if event.get("event") == "llm_delegate_cohort_update"
                and str(event.get("salient_source_id") or "")
                in {event_id, *root_ids}
            ]
            llm_delivery_events = [
                event
                for event in self.events
                if event.get("event") == "llm_priority_event_delivery"
                and str(event.get("priority_event_id") or "") == event_id
            ]
            rule_updates = [
                reason
                for reasons in self.agent_reasoning.values()
                for reason in reasons
                if str(reason.get("metadata", {}).get("root_id") or "") in root_ids
            ]
            event_round = min(message.round for message in roots)
            before_metric = metric_by_round.get(max(0, event_round - 1))
            immediate_metric = metric_by_round.get(event_round)
            window_metric = metric_by_round.get(min(self.current_round, event_round + 3))

            def poll_delta(metric: RoundMetric | None) -> dict[str, float]:
                if metric is None or before_metric is None:
                    return {}
                return {
                    candidate_id: float(
                        metric.candidate_poll_shares.get(candidate_id, 0.0)
                    )
                    - float(
                        before_metric.candidate_poll_shares.get(candidate_id, 0.0)
                    )
                    for candidate_id in self.candidate_ids
                }

            rows.append(
                {
                    "event_id": event_id,
                    "round": event_round,
                    "text": str(raw.get("text", "")),
                    "candidate": roots[0].candidate,
                    "political": roots[0].political,
                    "political_relevance": roots[0].political_relevance,
                    "candidate_mentions": list(roots[0].candidate_mentions),
                    "stance": roots[0].stance,
                    "reach": roots[0].reach,
                    "direct_viewers": len(direct_agents),
                    "lineage_viewers": len(lineage_agents),
                    "represented_direct_viewers": sum(
                        self.agents_by_id[agent_id].weight
                        for agent_id in direct_agents
                    ),
                    "descendant_posts": len(descendants),
                    "rule_reshares": sum(
                        message.diffusion_kind == "reshare"
                        and not message.content_kind.startswith("llm_")
                        for message in descendants
                    ),
                    "authored_discussion_posts": sum(
                        message.diffusion_kind in {"reply", "original"}
                        for message in descendants
                    ),
                    "maximum_generation": max(
                        (message.generation for message in descendants), default=0
                    ),
                    "rule_sentiment_updates": len(rule_updates),
                    "llm_reactions": len(llm_reactions),
                    "llm_scheduled_inputs": sum(
                        int(event.get("scheduled_delegates", 0))
                        for event in llm_delivery_events
                    ),
                    "llm_successful_inputs": sum(
                        int(event.get("successful_inputs", 0))
                        for event in llm_delivery_events
                    ),
                    "llm_explicit_event_reactions": sum(
                        int(event.get("explicit_reactions", 0))
                        for event in llm_delivery_events
                    ),
                    "llm_ignored_after_ingest": sum(
                        int(event.get("ignored_after_ingest", 0))
                        for event in llm_delivery_events
                    ),
                    "llm_failed_inputs": sum(
                        int(event.get("failed_inputs", 0))
                        for event in llm_delivery_events
                    ),
                    "llm_cohort_updates": len(llm_cohort_updates),
                    "llm_private_verification_actions": sum(
                        event.get("event") == "llm_action"
                        and event.get("action") == "seek_information"
                        for event in llm_reactions
                    ),
                    "llm_public_posts": sum(
                        event.get("event") == "llm_action"
                        and bool(event.get("message_id"))
                        for event in llm_action_events
                    ),
                    "weighted_rule_opinion_delta": sum(
                        self.agents_by_id[agent_id].weight
                        * float(reason.get("delta", 0.0))
                        for agent_id, reasons in self.agent_reasoning.items()
                        for reason in reasons
                        if str(reason.get("metadata", {}).get("root_id") or "")
                        in root_ids
                    ),
                    "weighted_llm_cohort_opinion_delta": sum(
                        float(event.get("weighted_opinion_delta", 0.0))
                        for event in llm_cohort_updates
                    ),
                    "immediate_poll_delta": poll_delta(immediate_metric),
                    "three_round_poll_delta": poll_delta(window_metric),
                    "interpretation_mode": (
                        "raw_candidate_relevant"
                        if roots[0].political_relevance and not roots[0].political
                        else "raw_candidate_neutral"
                        if not roots[0].political
                        else "candidate_relevant"
                    ),
                    "discussion_diagnostic": (
                        "seen_and_reacted_but_no_authored_public_discussion"
                        if not any(
                            message.diffusion_kind in {"reply", "original"}
                            for message in descendants
                        )
                        else "authored_public_discussion_present"
                    ),
                }
            )
        return {
            "schema": "swarmlab-custom-event-reactions-v1",
            "events": rows,
        }

    def _social_feed_snapshot(self) -> dict[str, Any]:
        configured_limit = int(self.scenario.get("dashboard_feed_limit", 260))
        limit = max(40, min(1000, configured_limit))
        messages_by_id = {message.id: message for message in self.messages}
        selected = list(self.messages[-limit:])
        selected_ids = {message.id for message in selected}
        # Preserve the parent chain for recent replies so the dashboard can render
        # a real thread instead of an orphaned activity row.
        pending = [message.parent_id for message in selected if message.parent_id]
        while pending and len(selected_ids) < limit + 120:
            parent_id = pending.pop()
            if not parent_id or parent_id in selected_ids:
                continue
            parent = messages_by_id.get(parent_id)
            if parent is None:
                continue
            selected.append(parent)
            selected_ids.add(parent.id)
            if parent.parent_id:
                pending.append(parent.parent_id)
        reply_counts: defaultdict[str, int] = defaultdict(int)
        for message in self.messages:
            if message.parent_id:
                reply_counts[message.parent_id] += 1
        profile_aliases = {
            str(profile.get("id")): str(profile.get("alias", profile.get("id", "")))
            for profile in self.persona_catalog.get("profiles", [])
            if isinstance(profile, Mapping) and profile.get("id")
        }
        rows = []
        for message in sorted(selected, key=lambda row: (row.round, row.id)):
            persona_id = message.author_persona_id or self.agent_persona_ids.get(
                message.author
            )
            rows.append(
                {
                    "message_id": message.id,
                    "round": message.round,
                    "author": message.author,
                    "persona_id": persona_id,
                    "target_persona_id": message.target_persona_id,
                    "target_persona_label": profile_aliases.get(
                        str(message.target_persona_id), ""
                    ),
                    "persona_voice_id": message.persona_voice_id,
                    "author_label": (
                        profile_aliases.get(str(persona_id), message.author)
                        if persona_id
                        else message.author
                    ),
                    "source_type": message.source_type,
                    "text": message.text,
                    "parent_id": message.parent_id,
                    "root_id": message.root_id or message.id,
                    "diffusion_kind": message.diffusion_kind,
                    "reply_count": reply_counts[message.id],
                    "generation": message.generation,
                    "engagement_weight": message.engagement,
                    "candidate": message.candidate,
                    "political": message.political,
                    "political_relevance": message.political_relevance,
                    "candidate_mentions": list(message.candidate_mentions),
                    "content_kind": message.content_kind,
                    "strategy_package": message.strategy_package,
                    "creative_type": message.creative_type,
                    "event_id": message.event_id,
                    "media_id": message.media_id,
                    "media_url": message.media_url,
                    "turnout_attention": message.turnout_attention,
                    "llm_generated": message.content_kind.startswith("llm_"),
                }
            )
        return {
            "total_messages": len(self.messages),
            "visible_messages": len(rows),
            "messages": rows,
        }

    def summary(self) -> dict[str, Any]:
        baseline = self.metrics[0]
        final = self.metrics[-1]
        # Terminal ballots must exist before message impact is assembled so the
        # completed report can connect exposure cohorts to actual final choices.
        vote_result = self._final_vote() if self.completed else None
        influence_attribution = self._influence_attribution()
        strategy_impact = self._strategy_impact_report(influence_attribution)
        candidate_message_impact = self._candidate_message_impact_report()
        return {
            "model": "swarmlab-hybrid-agentic-diffusion-v2",
            "scenario": str(self.scenario.get("name", "unnamed")),
            "platform": str(self.scenario.get("platform", "generic_social_feed")),
            "race": deepcopy(self.race),
            "locale": deepcopy(self.locale),
            "candidate_briefs": deepcopy(
                self.scenario.get("candidate_briefs", {})
                if isinstance(self.scenario.get("candidate_briefs", {}), Mapping)
                else {}
            ),
            "timeline": self.scenario.get("timeline"),
            "seed": self.seed,
            "simulated_agents": len(self.agents),
            "represented_population": sum(agent.weight for agent in self.agents),
            "baseline_mean": baseline.mean_opinion,
            "final_mean": final.mean_opinion,
            "lift": final.mean_opinion - baseline.mean_opinion,
            "rounds": [asdict(metric) for metric in self.metrics],
            "cohorts": self._cohorts(),
            "persona_allocation": self._persona_allocation_summary(),
            "social_graph": deepcopy(self.graph_stats),
            "social_network": self._social_network_snapshot(),
            "memetic_diffusion": self._memetic_diffusion_report(),
            "custom_event_reactions": self._custom_event_reaction_report(),
            "evaluation": (
                {
                    "status": "ready",
                    "reaction_diversity": reaction_diversity_report(self.events),
                    "resident_judge_packet": resident_judge_packet(
                        personas=self.agent_personas,
                        memories=self.agent_memories,
                        reasoning=self.agent_reasoning,
                        limit=int(
                            self.scenario.get("evaluation", {}).get(
                                "judge_sample_size", 16
                            )
                            if isinstance(
                                self.scenario.get("evaluation", {}), Mapping
                            )
                            else 16
                        ),
                    ),
                }
                if self.completed
                else {"status": "pending_until_terminal_round"}
            ),
            "agent_reasoning": self._all_agent_reasoning(),
            "initial_persona_survey": deepcopy(
                self.initial_persona_survey_report
            ),
            "initial_poll": deepcopy(self.initial_poll_report),
            "incumbency_model": self._incumbency_summary(),
            "campaign_events": deepcopy(list(self.event_outcomes.values())),
            "strategy_spread": self._strategy_spread(),
            "influence_attribution": influence_attribution,
            "strategy_impact": strategy_impact,
            "candidate_message_impact": candidate_message_impact,
            "social_feed": self._social_feed_snapshot(),
            "operation_barriers": [
                dict(event)
                for event in self.events
                if event.get("event")
                in {
                    "stimulus_barrier_complete",
                    "llm_checkpoint_complete",
                    "round_barrier_complete",
                }
            ],
            "vote_result": vote_result,
            "event_counts": {
                "injections": sum(event["event"] == "injection" for event in self.events),
                "exposures_logged": sum(event["event"] == "exposure" for event in self.events),
                "agent_posts": sum(
                    event["event"] in {"post", "routine_post"}
                    or (event["event"] == "llm_action" and bool(event.get("message_id")))
                    for event in self.events
                ),
                "political_posts": sum(
                    (event["event"] == "post" and event.get("political", True))
                    or (
                        event["event"] == "llm_action"
                        and bool(event.get("message_id"))
                        and event.get("political", False)
                    )
                    for event in self.events
                ),
                "routine_posts": sum(
                    event["event"] == "routine_post"
                    or (event["event"] == "post" and not event.get("political", True))
                    or (
                        event["event"] == "llm_action"
                        and bool(event.get("message_id"))
                        and not event.get("political", False)
                    )
                    for event in self.events
                ),
                "strategy_reposts": sum(
                    event["event"] in {"post", "llm_action"}
                    and bool(event.get("strategy_package"))
                    for event in self.events
                ),
                "llm_tool_actions": sum(
                    event["event"] in {"llm_action", "llm_vote"}
                    for event in self.events
                ),
                "llm_delegate_cohort_updates": sum(
                    event["event"] == "llm_delegate_cohort_update"
                    for event in self.events
                ),
                "daily_activities": sum(
                    event["event"] == "daily_activity" for event in self.events
                ),
                "neighbor_conversations": sum(
                    event["event"] in {"post", "llm_action"}
                    and bool(event.get("reply_to_agent"))
                    for event in self.events
                ),
                "civic_events": sum(
                    event["event"] == "civic_event" for event in self.events
                ),
                "civic_event_attendees": sum(
                    int(event.get("attendance_count", 0))
                    for event in self.events
                    if event["event"] == "civic_event"
                ),
            },
            "warnings": [
                "Synthetic-population output is conditional on supplied priors and rules; it is not a poll or forecast.",
                "ACS demographics do not contain political opinions or message-response effects.",
                "Cohort results describe synthetic aggregates, never a named person's behavior.",
                "Candidate strategy claims are user-supplied campaign inputs and are not independently verified model facts.",
                "Routine-life posts are nonpolitical and cannot directly update modeled race sentiment.",
                "LLM representative-cohort updates are a logged approximation for non-delegate agents, not literal model calls for every resident.",
            ],
        }
