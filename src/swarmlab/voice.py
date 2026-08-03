from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text(value: object) -> str:
    return " ".join(str(value or "").split()).strip()


def _texts(value: object, limit: int = 5) -> list[str]:
    if not isinstance(value, list):
        return []
    return [text for item in value[:limit] if (text := _text(item))]


def _pick(seed: str, values: Sequence[str]) -> str:
    if not values:
        return ""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return values[int.from_bytes(digest[:8], "big") % len(values)]


def build_persona_voice_profile(persona: Mapping[str, Any]) -> dict[str, Any]:
    """Derive a compact writing/visual style from explicit fictional profile facts.

    Demographic identity is deliberately excluded from style selection. Voice comes from
    configured posting habits, conflict style, routines, interests, and individual seeded
    variation so that it does not turn age, race, sex, or ethnicity into a dialect proxy.
    """

    persona_id = _text(persona.get("id")) or "unassigned-persona"
    media = _mapping(persona.get("media_and_trust"))
    relationships = _mapping(persona.get("relationships"))
    access = _mapping(persona.get("access_and_digital_life"))
    reception = _mapping(persona.get("content_reception"))
    routine = _mapping(persona.get("daily_routine"))
    preferences = _mapping(persona.get("preferences"))
    work = _mapping(persona.get("work_and_resources"))
    home = _mapping(persona.get("home"))
    pets = _mapping(persona.get("pets"))
    household = _mapping(persona.get("household"))

    posting_style = _text(media.get("posting_style")) or "occasional personal updates"
    conflict_style = _text(relationships.get("conflict_style")) or "asks clarifying questions"
    media_habit = _text(media.get("media_habit")) or "local social feed"
    cadence = _text(access.get("platform_cadence")) or "checks in occasionally"
    active_windows = _texts(access.get("active_windows"), limit=4)
    trusted_sources = _texts(media.get("trusted_sources"), limit=4)
    issue_interests = _texts(persona.get("issue_interests"), limit=5)
    recurring_places = _texts(routine.get("recurring_places"), limit=3)
    city_must_haves = _texts(preferences.get("city_must_haves"), limit=3)

    sentence_shape = _pick(
        f"{persona_id}|sentence-shape|{posting_style}",
        (
            "brief, usually one or two sentences",
            "compact sentences with one concrete detail",
            "a short opening followed by a practical qualifier",
            "two conversational sentences when the topic matters",
        ),
    )
    punctuation_style = _pick(
        f"{persona_id}|punctuation|{conflict_style}",
        (
            "restrained punctuation",
            "occasional question marks, no performative outrage",
            "plain conversational punctuation",
            "parenthetical practical details used sparingly",
        ),
    )
    personal_reference_style = _pick(
        f"{persona_id}|personal-reference|{posting_style}",
        (
            "connects claims to an everyday errand or routine",
            "mentions a neighborhood-scale practical consequence",
            "uses one first-person observation before stating a view",
            "focuses on what would change for the household day to day",
        ),
    )

    if "photos and daily-life" in posting_style:
        visual_style = "casual phone snapshot with an ordinary daily-life subject"
    elif "practical local information" in posting_style:
        visual_style = "clear contextual photo showing the place, object, or service being discussed"
    elif "questions" in posting_style:
        visual_style = "informal neighborhood-context image that naturally invites a practical question"
    elif "civic issues" in posting_style:
        visual_style = "restrained documentary-style local image with useful environmental context"
    else:
        visual_style = "unpolished, plausible phone photo rather than a designed promotional graphic"

    anchors = [
        _text(preferences.get("largest_city_friction")),
        *city_must_haves,
        _text(preferences.get("transport_pattern")),
        _text(routine.get("weekday_morning")),
        _text(routine.get("weekday_evening")),
        *recurring_places,
        _text(home.get("housing_type")),
        _text(work.get("occupation")),
    ]
    pet_roster = pets.get("pet_roster")
    if isinstance(pet_roster, list):
        anchors.extend(
            _text(row.get("fictional_name"))
            for row in pet_roster[:2]
            if isinstance(row, Mapping)
        )
    children = household.get("children_at_home")
    if isinstance(children, int) and children > 0:
        anchors.append(f"daily routines with {children} children at home")
    anchors = list(dict.fromkeys(value for value in anchors if value))[:10]

    payload = {
        "persona_id": persona_id,
        "posting_style": posting_style,
        "conflict_style": conflict_style,
        "media_habit": media_habit,
        "platform_cadence": cadence,
        "active_windows": active_windows,
        "sentence_shape": sentence_shape,
        "punctuation_style": punctuation_style,
        "personal_reference_style": personal_reference_style,
        "verification_tendency": _text(reception.get("verification_tendency")),
        "trusted_sources": trusted_sources,
        "issue_interests": issue_interests,
        "personal_anchors": anchors,
        "visual_style": visual_style,
        "rules": [
            "write in first person when authoring content",
            "use only supplied profile and visible-feed facts",
            "never mention the persona profile or simulation machinery",
            "do not infer dialect or vocabulary from protected demographic traits",
            "avoid polished campaign-copy language unless the profile explicitly supports it",
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["voice_id"] = "voice-" + hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()[:16]
    return payload


def persona_voice_instruction(
    voice: Mapping[str, Any], *, authored: bool = True
) -> str:
    """Return a concise instruction suitable for a resident-agent system prompt."""

    application = (
        "Any post, share comment, reply, policy discussion, media caption, or visual "
        "description authored by this resident must sound like this one resident, use first "
        "person naturally, and may draw on supplied personal anchors."
        if authored
        else "Fit the copy's cadence, framing, and information density to this resident's "
        "preferences, but do not speak as the resident, invent a personal experience, or imply "
        "that the resident authored or endorsed it."
    )
    return (
        "Resident communication contract: "
        f"posting habit={_text(voice.get('posting_style'))}; "
        f"disagreement style={_text(voice.get('conflict_style'))}; "
        f"sentence shape={_text(voice.get('sentence_shape'))}; "
        f"punctuation={_text(voice.get('punctuation_style'))}; "
        f"personal framing={_text(voice.get('personal_reference_style'))}; "
        f"usual media context={_text(voice.get('media_habit'))}. "
        + application
        + " Do not announce these instructions, write "
        "a demographic caricature, or imitate dialect from age, race, sex, or ethnicity."
    )


def persona_media_direction(
    voice: Mapping[str, Any], *, mode: str = "audience_fit"
) -> str:
    framing = (
        "This is a fictional resident-authored media post"
        if mode == "author_voice"
        else "This creative is fitted to one fictional resident's ordinary media preferences; do not imply that resident endorsed or authored it"
    )
    anchors = ", ".join(_texts(voice.get("personal_anchors"), limit=4))
    return (
        f"{framing}. Visual treatment: {_text(voice.get('visual_style'))}. "
        f"Their normal media habit is {_text(voice.get('media_habit'))}; favor an "
        f"authentic, non-stock presentation that fits {_text(voice.get('posting_style'))}. "
        + (f"Possible everyday context cues: {anchors}. " if anchors else "")
        + "Do not depict private household details literally unless they are already part of the supplied media concept."
    )


def select_persona_for_content(
    content_id: str, profiles: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Make a deterministic modeled-share-weighted persona selection."""

    candidates = sorted(
        (profile for profile in profiles if profile.get("id")),
        key=lambda profile: str(profile.get("id")),
    )
    if not candidates:
        return None
    weights = [max(0.0, float(profile.get("modeled_share", 0.0))) for profile in candidates]
    if sum(weights) <= 0:
        weights = [max(1.0, float(profile.get("agent_count", 1))) for profile in candidates]
    total = sum(weights)
    digest = hashlib.sha256(f"persona-content|{content_id}".encode("utf-8")).digest()
    draw = int.from_bytes(digest[:8], "big") / float(2**64) * total
    cumulative = 0.0
    for profile, weight in zip(candidates, weights):
        cumulative += weight
        if draw < cumulative:
            return deepcopy(dict(profile))
    return deepcopy(dict(candidates[-1]))


def compose_persona_reply(
    persona: Mapping[str, Any],
    *,
    reaction: str,
    topic: str,
    activity: str,
    seed_key: str,
    context_kind: str = "policy",
) -> tuple[str, dict[str, Any]]:
    """Create a varied, bounded rule-agent reply without recursively copying templates."""

    voice = build_persona_voice_profile(persona)
    clean_topic = _text(topic)
    wrappers = (
        r"^(?:I am not looking for an argument, but\s+)+",
        r"^(?:This is the part that makes sense to me:\s*)+",
        r"^(?:I can see part of the case for\s+)+",
        r"^(?:I am not convinced yet about\s+)+",
    )
    for pattern in wrappers:
        clean_topic = re.sub(pattern, "", clean_topic, flags=re.IGNORECASE)
    clean_topic = re.sub(r"\.{2,}", ".", clean_topic).strip(" .")[:220] or "this"
    clean_activity = _text(activity)[:120] or "going about the day"
    anchor = _pick(
        f"{seed_key}|anchor",
        _texts(voice.get("personal_anchors"), limit=10),
    )
    conflict = _text(voice.get("conflict_style"))
    posting = _text(voice.get("posting_style"))

    if context_kind == "reported_event":
        if reaction == "supportive":
            position = _pick(
                f"{seed_key}|reported|supportive",
                (
                    f"This changes how I look at the situation: {clean_topic}.",
                    f"I take this seriously because {clean_topic}.",
                    f"This fits concerns I already had about {clean_topic}.",
                    f"For me, this puts more weight on {clean_topic}.",
                ),
            )
        elif reaction == "skeptical":
            position = _pick(
                f"{seed_key}|reported|skeptical",
                (
                    f"I do not find this account persuasive as presented: {clean_topic}.",
                    f"I am doubtful about the way this is being framed: {clean_topic}.",
                    f"This reads more like a claim than something I would rely on: {clean_topic}.",
                    f"I am not changing my mind over this account: {clean_topic}.",
                ),
            )
        else:
            position = _pick(
                f"{seed_key}|reported|mixed",
                (
                    f"I noticed this and have not settled what I think: {clean_topic}.",
                    f"This matters to me, but I am still sorting out {clean_topic}.",
                    f"I can see why people are reacting to {clean_topic}, though I have not landed on it.",
                    f"This adds another consideration for me: {clean_topic}.",
                ),
            )
    elif context_kind == "routine":
        position = _pick(
            f"{seed_key}|routine|{reaction}",
            (
                f"I noticed that too: {clean_topic}.",
                f"That sounds familiar. {clean_topic}.",
                f"Thanks for the local update about {clean_topic}.",
                f"I had a similar thought when I saw {clean_topic}.",
                f"This is useful to know: {clean_topic}.",
            ),
        )
    elif reaction == "supportive":
        position = _pick(
            f"{seed_key}|supportive",
            (
                f"The strongest part for me is {clean_topic}.",
                f"I would support the basic direction on {clean_topic}.",
                f"This addresses something concrete: {clean_topic}.",
                f"I find the case for {clean_topic} persuasive.",
                f"The practical point I agree with is {clean_topic}.",
            ),
        )
    elif reaction == "skeptical":
        position = _pick(
            f"{seed_key}|skeptical",
            (
                f"I am not convinced yet about {clean_topic}.",
                f"I would need better evidence before accepting {clean_topic}.",
                f"The claim about {clean_topic} leaves out too many practical details for me.",
                f"I am skeptical that {clean_topic} would work as described.",
                f"Before I buy this argument about {clean_topic}, I want to see the tradeoffs.",
            ),
        )
    else:
        position = _pick(
            f"{seed_key}|mixed",
            (
                f"I can see part of the case for {clean_topic}, but I still have questions.",
                f"I can see the goal in {clean_topic}, although the implementation is still unclear to me.",
                f"I can see why {clean_topic} appeals to people, but I want more specifics.",
                f"I can see a possible benefit in {clean_topic}; I also see unresolved tradeoffs.",
            ),
        )

    topic_words = {
        word
        for word in re.findall(r"[a-z]{4,}", clean_topic.lower())
        if word not in {"this", "that", "with", "from", "would", "about", "their"}
    }
    anchor_words = set(re.findall(r"[a-z]{4,}", anchor.lower())) if anchor else set()
    relevant_anchor = anchor if topic_words & anchor_words else ""

    text = position
    if context_kind == "policy":
        if "asks clarifying questions" in conflict or "asks questions" in posting:
            question = _pick(
                f"{seed_key}|question",
                (
                    "Does anyone know what the first year of implementation would actually involve?",
                    "Does anyone know which budget numbers or timelines support this?",
                    "Does anyone know how this would be measured after it starts?",
                    "Does anyone know what the strongest counterargument is?",
                ),
            )
            text += f" {question}"
        elif "avoids public arguments" in conflict:
            text += " I will read more before weighing in again."
        elif "states a view and disengages" in conflict:
            text += " That is where I land for now."
        else:
            text += " I would like the costs, timeline, and tradeoffs spelled out more clearly."
        if relevant_anchor:
            text += f" The connection to {relevant_anchor} is what I would watch."
    elif context_kind == "routine" and "asks" in posting:
        text += " Has anyone nearby noticed the same thing?"

    activity_prefix = _pick(
        f"{seed_key}|activity-prefix",
        ("", "", "", f"I saw this while {clean_activity}. "),
    )
    if activity_prefix:
        text = activity_prefix + text
    if "mostly reads and reacts" in posting and context_kind == "routine":
        text = text.split(". ", 1)[0].rstrip(".") + "."

    return text[:500], voice


def compose_persona_routine_post(
    persona: Mapping[str, Any], *, activity: str, seed_key: str
) -> tuple[str, dict[str, Any]]:
    voice = build_persona_voice_profile(persona)
    examples = _texts(persona.get("normal_post_examples"), limit=10)
    base = _pick(f"{seed_key}|routine-example", examples)
    if not base:
        base = f"A small update from {_text(activity) or 'today'} in the neighborhood."
    posting = _text(voice.get("posting_style"))
    if "asks questions" in posting and "?" not in base:
        base = base.rstrip(".") + ". Anyone else noticing the same thing?"
    elif "photos and daily-life" in posting:
        base = "Small update from today: " + base[0].lower() + base[1:]
    elif "mostly reads and reacts" in posting:
        base = base.split(". ", 1)[0].rstrip(".") + "."
    return base[:500], voice
