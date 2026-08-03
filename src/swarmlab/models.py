from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PopulationRecord:
    """One weighted source record, normally an ACS PUMS person row."""

    weight: float
    traits: dict[str, str]
    interest_text: str = ""
    source_id: str = ""


@dataclass
class Agent:
    """A synthetic agent. It is not intended to represent a named person."""

    id: str
    weight: float
    traits: dict[str, str]
    opinion: float
    initial_opinion: float
    confidence: float
    susceptibility: float
    activity: float
    interests: tuple[float, ...]
    interest_text: str = ""
    neighbors: list[int] = field(default_factory=list)
    exposures: int = 0
    political_exposures: int = 0
    initial_turnout_probability: float = 0.0
    turnout_probability: float = 0.0
    vote_choice: str | None = None
    incumbency_affinity: float = 0.0
    incumbent_familiarity: float = 0.0
    incumbent_performance_evaluation: float = 0.0
    incumbency_opinion_shift: float = 0.0
    incumbency_orientation: str = "neutral"
    persona_survey_turnout_probability: float | None = None


@dataclass
class Message:
    id: str
    round: int
    author: str
    source_type: str
    text: str
    stance: float
    sentiment: float
    intensity: float
    credibility: float
    reach: float
    embedding: tuple[float, ...]
    source_credibility: float | None = None
    candidate: str | None = None
    political: bool = True
    political_relevance: bool = False
    candidate_mentions: tuple[str, ...] = ()
    content_kind: str = "generic"
    strategy_package: str | None = None
    creative_id: str | None = None
    creative_type: str | None = None
    event_id: str | None = None
    source_refs: tuple[str, ...] = ()
    grounding: tuple[dict[str, Any], ...] = ()
    media_id: str | None = None
    media_url: str | None = None
    ingest_model: str | None = None
    idea_ids: tuple[str, ...] = ()
    ideas: tuple[str, ...] = ()
    generation: int = 0
    parent_id: str | None = None
    root_id: str | None = None
    diffusion_kind: str = "original"
    engagement: float = 0.0
    turnout_attention: float = 1.0
    author_persona_id: str | None = None
    target_persona_id: str | None = None
    persona_voice_id: str | None = None


@dataclass
class RoundMetric:
    round: int
    mean_opinion: float
    favorable_share: float
    unfavorable_share: float
    undecided_share: float
    polarization: float
    exposures: int
    agent_posts: int
    political_posts: int = 0
    routine_posts: int = 0
    mean_turnout_probability: float = 0.0
    active_agents: int = 0
    daily_activities: int = 0
    neighbor_conversations: int = 0
    injections: int = 0
    candidate_poll_shares: dict[str, float] = field(default_factory=dict)
    poll_undecided_share: float = 0.0
    candidate_win_probabilities: dict[str, float] = field(default_factory=dict)


def clamp(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def jsonable_agent(agent: Agent) -> dict[str, Any]:
    return {
        "id": agent.id,
        "weight": agent.weight,
        "traits": agent.traits,
        "initial_opinion": agent.initial_opinion,
        "opinion": agent.opinion,
        "exposures": agent.exposures,
        "incumbency_opinion_shift": agent.incumbency_opinion_shift,
        "incumbency_orientation": agent.incumbency_orientation,
        "persona_survey_turnout_probability": agent.persona_survey_turnout_probability,
    }
