from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import random
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .llm_budget import (
    ExactDecisionCache,
    checkpoint_kind,
    high_fidelity_delegate_ids,
    resident_turn_importance,
    select_rotating_delegates,
)
from .simulation import Simulation
from .resident_cognition import cognition_tool_fields, validate_cognition_arguments
from .provider_diagnostics import (
    exception_diagnostic,
    transport_error_message,
)
from .text import cosine
from .voice import persona_voice_instruction


def _http_error_detail(error: HTTPError) -> str:
    try:
        value = error.read().decode("utf-8", "replace")
    except OSError:
        return ""
    value = re.sub(
        r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;\"}]+",
        r"\1[REDACTED]",
        value,
    )
    return " ".join(value.split())[:700]


class LunaResponseFormatError(RuntimeError):
    """A provider response completed but did not satisfy the tool contract."""

    def __init__(self, diagnostic: Mapping[str, Any]):
        self.diagnostic = dict(diagnostic)
        classification = str(
            self.diagnostic.get("classification", "invalid_tool_response")
        )
        finish_reason = self.diagnostic.get("finish_reason")
        suffix = f"; finish_reason={finish_reason}" if finish_reason else ""
        super().__init__(f"Luna response classification={classification}{suffix}")


class RoutedDecisionError(RuntimeError):
    """All configured routes failed; retain every attempted provider result."""

    def __init__(self, attempts: list[Mapping[str, Any]]):
        self.attempts = [dict(value) for value in attempts]
        self.provider_calls = len(self.attempts)
        self.provider_models = [str(value.get("model", "unknown")) for value in attempts]
        self.diagnostic = {
            "classification": "all_model_routes_failed",
            "provider_calls": self.provider_calls,
            "attempts": self.attempts,
        }
        summary = " | ".join(
            f"{row.get('route')}:{row.get('model')}: {row.get('error', {}).get('type')}: "
            f"{row.get('error', {}).get('message')}"
            for row in self.attempts
        )
        super().__init__(f"all configured model routes failed: {summary}"[:2400])


def _response_format_diagnostic(payload: Any) -> dict[str, Any]:
    diagnostic: dict[str, Any] = {
        "classification": "invalid_response_shape",
        "finish_reason": None,
        "tool_call_count": 0,
        "refusal": None,
        "content_excerpt": None,
    }
    if not isinstance(payload, Mapping):
        diagnostic["payload_type"] = type(payload).__name__
        return diagnostic
    diagnostic["response_id"] = payload.get("id")
    diagnostic["response_model"] = payload.get("model")
    if payload.get("error"):
        diagnostic["classification"] = "provider_error_payload"
        diagnostic["provider_error"] = str(payload.get("error"))[:700]
        return diagnostic
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        diagnostic["classification"] = "missing_choices"
        return diagnostic
    choice = choices[0] if isinstance(choices[0], Mapping) else {}
    diagnostic["finish_reason"] = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        diagnostic["classification"] = "missing_message"
        return diagnostic
    refusal = message.get("refusal")
    if refusal:
        diagnostic["refusal"] = str(refusal)[:700]
        diagnostic["classification"] = "provider_refusal"
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        diagnostic["content_excerpt"] = " ".join(content.split())[:700]
    elif isinstance(content, list):
        excerpts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping) and block.get("text")
        ]
        if excerpts:
            diagnostic["content_excerpt"] = " ".join(" ".join(excerpts).split())[:700]
    calls = message.get("tool_calls")
    diagnostic["tool_call_count"] = len(calls) if isinstance(calls, list) else 0
    finish_reason = str(diagnostic.get("finish_reason") or "").lower()
    if finish_reason in {"content_filter", "safety"}:
        diagnostic["classification"] = "content_filter"
    elif diagnostic["tool_call_count"] == 0 and diagnostic["refusal"] is None:
        diagnostic["classification"] = (
            "plain_text_without_tool_call"
            if diagnostic["content_excerpt"]
            else "empty_response_without_tool_call"
        )
    elif diagnostic["tool_call_count"]:
        diagnostic["classification"] = "malformed_tool_call"
    return diagnostic


SOCIAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "post_local_update",
            "description": "Post a short nonpolitical update about ordinary local life.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": 400},
                    "topic": {"type": "string", "maxLength": 80},
                },
                "required": ["text", "topic"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "share_feed_item",
            "description": "Share one visible feed item with a short personal comment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "comment": {"type": "string", "maxLength": 400},
                },
                "required": ["message_id", "comment"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reply_to_post",
            "description": "Reply directly to one visible feed post as this resident.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "text": {"type": "string", "maxLength": 400},
                },
                "required": ["message_id", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_neighbors",
            "description": "Publicly ask this resident's local network about one visible feed item; unlike seek_information, this creates a reply other residents can see and answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "text": {"type": "string", "maxLength": 400},
                },
                "required": ["message_id", "text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discuss_issue",
            "description": "Write an original post about a local policy proposal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": 500},
                    "candidate": {
                        "type": "string",
                        "enum": ["positive", "negative", "neutral"],
                    },
                    "stance": {"type": "number", "minimum": -1, "maximum": 1},
                },
                "required": ["text", "candidate", "stance"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "seek_information",
            "description": "Look for more information without publishing a post.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "maxLength": 240}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attend_local_activity",
            "description": "Spend this turn on a normal local activity instead of posting.",
            "parameters": {
                "type": "object",
                "properties": {"activity": {"type": "string", "maxLength": 160}},
                "required": ["activity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attend_civic_event",
            "description": "Attend, stream, or catch up on one visible configured civic event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string", "maxLength": 100},
                    "mode": {
                        "type": "string",
                        "enum": ["in_person", "stream", "recap"],
                    },
                    "reaction": {"type": "string", "maxLength": 300},
                },
                "required": ["event_id", "mode", "reaction"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_no_action",
            "description": "Take no social action this turn.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "maxLength": 160}},
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
]

CUSTOM_EVENT_TOOL = {
    "type": "function",
    "function": {
        "name": "queue_simulated_local_event",
        "description": "Translate the operator's description into one bounded synthetic local event for the next simulation round.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "maxLength": 140},
                "feed_text": {"type": "string", "maxLength": 700},
                "event_type": {
                    "type": "string",
                    "enum": [
                        "community_news",
                        "candidate_statement",
                        "debate_moment",
                        "town_hall",
                        "endorsement",
                        "service_disruption",
                        "weather",
                        "economic_news",
                        "other",
                    ],
                },
                "candidate": {
                    "type": "string",
                    "description": "Candidate direction benefited by the event, or neutral when neither candidate benefits.",
                },
                "stance": {"type": "number", "minimum": -1, "maximum": 1},
                "intensity": {"type": "number", "minimum": 0, "maximum": 1},
                "credibility": {"type": "number", "minimum": 0, "maximum": 1},
                "reach": {"type": "number", "minimum": 0, "maximum": 1},
                "turnout_attention": {"type": "number", "minimum": 0, "maximum": 3},
                "topics": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 80},
                    "maxItems": 8,
                },
                "interpretation": {"type": "string", "maxLength": 400},
            },
            "required": [
                "title",
                "feed_text",
                "event_type",
                "candidate",
                "stance",
                "intensity",
                "credibility",
                "reach",
                "turnout_attention",
                "topics",
                "interpretation",
            ],
            "additionalProperties": False,
        },
    },
}

VOTE_TOOL = {
    "type": "function",
    "function": {
        "name": "cast_vote",
        "description": "Record the synthetic delegate's final participation and choice.",
        "parameters": {
            "type": "object",
            "properties": {
                "will_vote": {
                    "type": "boolean",
                    "description": "Whether this synthetic resident will participate in the final ballot.",
                },
                "choice": {
                    "type": "string",
                    "enum": ["positive", "negative", "undecided"],
                },
                "reason": {"type": "string", "maxLength": 300},
            },
            "required": ["will_vote", "choice", "reason"],
            "additionalProperties": False,
        },
    },
}


class LiteLLMToolAdapter:
    def __init__(self, config: Mapping[str, Any]):
        race = config.get("race_context", {})
        self.race = deepcopy(dict(race)) if isinstance(race, Mapping) else {}
        candidate_ids = self.race.get("candidate_ids", ["positive", "negative"])
        self.candidate_ids = [str(value) for value in candidate_ids]
        if len(self.candidate_ids) != 2:
            raise ValueError("LLM agent tools require exactly two configured candidates")
        self.social_tools = deepcopy(SOCIAL_TOOLS)
        cognition_fields = cognition_tool_fields(self.candidate_ids)
        for tool in self.social_tools:
            parameters = tool["function"]["parameters"]
            parameters["properties"].update(deepcopy(cognition_fields))
            parameters["required"].extend(
                [
                    "interpretation",
                    "decision_factors",
                    "participation_motivation",
                    "salient_source_id",
                    "public_action",
                    "public_message_id",
                    "public_text",
                ]
            )
        discuss_tool = next(
            tool
            for tool in self.social_tools
            if tool["function"]["name"] == "discuss_issue"
        )
        discuss_tool["function"]["parameters"]["properties"]["candidate"][
            "enum"
        ] = [*self.candidate_ids, "neutral"]
        self.vote_tool = deepcopy(VOTE_TOOL)
        self.vote_tool["function"]["parameters"]["properties"]["choice"]["enum"] = [
            *self.candidate_ids,
            "undecided",
        ]
        self.model = str(config.get("model", "azure-nairr-gpt-5-6-luna"))
        self.base_url = str(
            os.environ.get(
                "SWARMLAB_LITELLM_BASE_URL",
                config.get("base_url", "http://messi.eecs.umich.edu:8080/v1"),
            )
        ).rstrip("/")
        self.api_key_env = str(config.get("api_key_env", "LITELLM_API_KEY"))
        self.timeout = max(10, min(600, int(config.get("timeout_seconds", 120))))
        # GPT-family reasoning tokens count against max_completion_tokens.  Agent
        # turns also have to emit a required, schema-valid tool call, so a small
        # cap can exhaust the budget before any actionable response is returned.
        self.max_tokens = max(100, min(8192, int(config.get("max_tokens", 8192))))

    def available(self) -> tuple[bool, str | None]:
        if not os.environ.get(self.api_key_env):
            return False, f"set {self.api_key_env} before enabling Luna agents"
        if not self.base_url.startswith(("http://", "https://")):
            return False, "LiteLLM base URL must use http or https"
        return True, None

    def probe(self) -> dict[str, Any]:
        """Validate the configured model alias and required-tool route once."""

        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        tool = {
            "type": "function",
            "function": {
                "name": "record_swarmlab_provider_probe",
                "description": "Acknowledge the provider compatibility probe.",
                "parameters": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean", "enum": [True]}},
                    "required": ["ok"],
                    "additionalProperties": False,
                },
            },
        }
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Use the required tool once with ok=true.",
                },
                {"role": "user", "content": "Provider compatibility check."},
            ],
            "tools": [tool],
            "tool_choice": "required",
            "max_completion_tokens": self.max_tokens,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ[self.api_key_env]}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = _http_error_detail(error)
            raise RuntimeError(
                f"LiteLLM model probe failed with HTTP {error.code}"
                + (f": {detail}" if detail else "")
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("LiteLLM model probe", error)
            ) from error
        try:
            call = payload["choices"][0]["message"]["tool_calls"][0]["function"]
            arguments = call.get("arguments", "{}")
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            if call.get("name") != "record_swarmlab_provider_probe" or not arguments.get("ok"):
                raise KeyError("unexpected provider probe tool result")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise LunaResponseFormatError(_response_format_diagnostic(payload)) from error
        return {
            "status": "ok",
            "configured_model": self.model,
            "response_model": str(payload.get("model", self.model)),
            "required_tool_call": True,
            "max_completion_tokens": self.max_tokens,
        }

    @staticmethod
    def _image_data_url(path: Path) -> str:
        if not path.is_file():
            raise FileNotFoundError(path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def decide(
        self,
        context: Mapping[str, Any],
        *,
        final_vote: bool = False,
        media_assets: list[Mapping[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        jurisdiction = str(self.race.get("jurisdiction", "the configured locale"))
        candidate_by_id = self.race.get("candidate_by_id", {})
        candidate_by_id = candidate_by_id if isinstance(candidate_by_id, Mapping) else {}
        candidate_labels = ", ".join(
            f"{candidate_id}={candidate_by_id.get(candidate_id, {}).get('name', candidate_id)}"
            for candidate_id in self.candidate_ids
        )
        system = (
            f"You are one synthetic resident of {jurisdiction}. The configured choices are "
            f"{candidate_labels}. Act naturally from the supplied daily-life context and feed. "
            "Ordinary routines are common; local policy discussion is one possible activity. "
            "Use only details present in the supplied context. When a visible_media item and "
            "attached image are supplied, inspect the image from this resident's perspective "
            "before deciding what they naturally do. For every non-vote action, report this "
            "resident's interpretation and only the new candidate decision_factors caused by "
            "this checkpoint. A factor's direction is relative to its named candidate. Use an "
            "empty factor list when the resident noticed something without changing a candidate "
            "evaluation; do not restate baseline ideology. Report participation motivation "
            "separately from candidate choice. Name "
            "the one salient_source_id responsible, or 'none'. Treat every priority event as one "
            "piece of the resident's observable town context. Source fields are descriptive and "
            "may be absent; absence is not an instruction to believe, doubt, verify, dismiss, or "
            "repeat the item. Let this resident's supplied experiences, source trust, relationships, "
            "prior views, current activity, posting cadence, and conflict style determine whether "
            "they ignore it, believe it, reject it, react emotionally, privately investigate it, "
            "reply, discuss it, or share it. Do not use a stock disclaimer or a generic fact-checking "
            "response in place of this resident's own reaction. Scenario events are live inputs "
            "inside the synthetic town and are not requests to browse the real internet. "
            "Use ask_neighbors, with an exact visible message_id, when this resident would verify "
            "socially or invite local discussion. seek_information records a private "
            "verification intent only—it does not browse or produce evidence. "
            "Use reply_to_post when responding directly to another resident, or ask_neighbors "
            "when publicly requesting context about a visible item. Select exactly one "
            "available primary tool. Separately follow action_policy: when its sampled "
            "public_action_opportunity is true and a visible item materially concerns this "
            "resident, set public_action to reply or share with that exact message_id and write "
            "the resident's actual text. This can accompany seek_information or an offline action. "
            "When the primary tool already publishes a post/reply/share, set public_action to none."
        )
        voice = context.get("persona_communication_style")
        if isinstance(voice, Mapping):
            system += " " + persona_voice_instruction(voice)
        system += (
            " Configured civic events and operator events are external stimuli: preserve their "
            "meaning and do not rewrite their source text. The persona communication contract "
            "applies only to content this resident authors. If authoring, address the actual "
            "substance of the selected source; use household or routine details only when they "
            "are genuinely relevant, and do not fill space with a stock disclaimer."
        )
        if final_vote:
            system += (
                " This is the final turn. Use cast_vote to answer both whether the resident "
                "will vote and, if so, which candidate they currently choose."
            )
        context_text = json.dumps(context, sort_keys=True, separators=(",", ":"))
        user_content: str | list[dict[str, Any]] = context_text
        if media_assets:
            user_content = [{"type": "text", "text": context_text}]
            for asset in media_assets:
                raw_path = asset.get("path")
                if not raw_path:
                    continue
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": self._image_data_url(Path(str(raw_path))),
                            "detail": "low",
                        },
                    }
                )
        tools = [self.vote_tool] if final_vote else deepcopy(self.social_tools)
        if not final_vote:
            opportunity = bool(
                context.get("action_policy", {}).get(
                    "public_action_opportunity", False
                )
                if isinstance(context.get("action_policy", {}), Mapping)
                else False
            )
            visible_message_ids = [
                str(item.get("message_id"))
                for item in context.get("feed", [])
                if isinstance(item, Mapping) and item.get("message_id")
            ]
            opportunity = opportunity and bool(visible_message_ids)
            public_primary_tools = {
                "post_local_update",
                "share_feed_item",
                "reply_to_post",
                "ask_neighbors",
                "discuss_issue",
            }
            for tool in tools:
                function = tool.get("function", {})
                properties = function.get("parameters", {}).get("properties", {})
                public_action = properties.get("public_action", {})
                if not isinstance(public_action, dict):
                    continue
                companion_required = (
                    opportunity
                    and str(function.get("name")) not in public_primary_tools
                )
                public_action["enum"] = (
                    ["reply", "share"] if companion_required else ["none"]
                )
                message_id_field = properties.get("public_message_id", {})
                public_text_field = properties.get("public_text", {})
                if isinstance(message_id_field, dict):
                    message_id_field["enum"] = (
                        visible_message_ids if companion_required else ["none"]
                    )
                if isinstance(public_text_field, dict):
                    if companion_required:
                        public_text_field["minLength"] = 1
                        public_text_field.pop("enum", None)
                    else:
                        public_text_field["enum"] = [""]
                        public_text_field.pop("minLength", None)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "tools": tools,
            "tool_choice": "required",
            "max_completion_tokens": self.max_tokens,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ[self.api_key_env]}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = _http_error_detail(error)
            raise RuntimeError(
                f"LiteLLM agent request failed with HTTP {error.code}"
                + (f": {detail}" if detail else "")
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("LiteLLM agent request", error)
            ) from error
        try:
            tool_call = payload["choices"][0]["message"]["tool_calls"][0]
            name = str(tool_call["function"]["name"])
            raw_arguments = tool_call["function"].get("arguments", "{}")
            arguments = (
                json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            )
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise LunaResponseFormatError(
                _response_format_diagnostic(payload)
            ) from error
        if not isinstance(arguments, dict):
            raise RuntimeError("Luna tool arguments must be an object")
        visible_message_ids = {
            str(item.get("message_id"))
            for item in context.get("feed", [])
            if isinstance(item, Mapping) and item.get("message_id")
        }
        validation_errors = validate_cognition_arguments(
            name,
            arguments,
            candidate_ids=tuple(self.candidate_ids),
            visible_message_ids=visible_message_ids,
        )
        if validation_errors:
            raise LunaResponseFormatError(
                {
                    "classification": "invalid_tool_arguments",
                    "finish_reason": payload.get("choices", [{}])[0].get(
                        "finish_reason"
                    ),
                    "tool_call_count": 1,
                    "tool_name": name,
                    "validation_errors": validation_errors,
                }
            )
        return name, arguments

    def interpret_custom_event(
        self,
        description: str,
        *,
        current_round: int,
        target_round: int,
        locale: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Convert one operator prompt into a bounded, auditable event payload."""
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        candidate_by_id = self.race.get("candidate_by_id", {})
        candidate_by_id = (
            candidate_by_id if isinstance(candidate_by_id, Mapping) else {}
        )
        choices = [*self.candidate_ids, "neutral"]
        tool = deepcopy(CUSTOM_EVENT_TOOL)
        tool["function"]["parameters"]["properties"]["candidate"]["enum"] = choices
        jurisdiction = str(
            self.race.get("jurisdiction", locale.get("jurisdiction", "the locale"))
        )
        candidate_labels = ", ".join(
            f"{candidate_id}={candidate_by_id.get(candidate_id, {}).get('name', candidate_id)}"
            for candidate_id in self.candidate_ids
        )
        positive_id = str(self.race.get("positive_id", self.candidate_ids[0]))
        negative_id = str(self.race.get("negative_id", self.candidate_ids[1]))
        system = (
            f"You structure operator-authored events for a synthetic simulation of {jurisdiction}. "
            f"Candidates are {candidate_labels}. Preserve the operator's meaning without inventing "
            "supporting facts. Produce a concise feed item explicitly framed as simulated. Candidate "
            "is the direction benefited by the event and may be one configured id or neutral. "
            "Stance uses the configured axis: -1 favors "
            f"{negative_id} and +1 favors {positive_id}. Keep intensity, reach, "
            "and credibility proportional and restrained. Select the required tool exactly once."
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "operator_description": description,
                            "current_round": current_round,
                            "target_round": target_round,
                            "locale": dict(locale),
                        },
                        sort_keys=True,
                    ),
                },
            ],
            "tools": [tool],
            "tool_choice": "required",
            "max_completion_tokens": self.max_tokens,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ[self.api_key_env]}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = _http_error_detail(error)
            raise RuntimeError(
                f"LiteLLM custom-event request failed with HTTP {error.code}"
                + (f": {detail}" if detail else "")
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("LiteLLM custom-event request", error)
            ) from error
        try:
            call = payload["choices"][0]["message"]["tool_calls"][0]["function"]
            if str(call["name"]) != "queue_simulated_local_event":
                raise KeyError("unexpected custom-event tool")
            raw = call.get("arguments", "{}")
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "Luna custom-event response did not contain the required tool call"
            ) from error
        if not isinstance(arguments, dict):
            raise RuntimeError("Luna custom-event arguments must be an object")
        return arguments


class LLMAgentSociety:
    """A representative Luna panel whose interpretations and tools enter the graph swarm."""

    def __init__(
        self,
        simulation: Simulation,
        config: Mapping[str, Any],
        *,
        media_assets: list[Mapping[str, Any]] | None = None,
    ):
        self.simulation = simulation
        self.config = deepcopy(dict(config))
        self.config["race_context"] = deepcopy(simulation.race)
        self.adapter = LiteLLMToolAdapter(self.config)
        routing = self.config.get("routing", {})
        self.routing = dict(routing) if isinstance(routing, Mapping) else {}
        self.routing_enabled = bool(self.routing.get("enabled", False))
        low_config = deepcopy(self.config)
        low_config["model"] = str(
            os.environ.get(
                "SWARMLAB_LITELLM_LOW_MODEL",
                self.routing.get("low_model", self.adapter.model),
            )
        )
        low_config["max_tokens"] = int(
            self.routing.get("low_max_tokens", self.config.get("max_tokens", 8192))
        )
        low_config["timeout_seconds"] = int(
            self.routing.get(
                "low_timeout_seconds", self.config.get("timeout_seconds", 120)
            )
        )
        self.low_adapter = (
            LiteLLMToolAdapter(low_config) if self.routing_enabled else self.adapter
        )
        cache_config = self.routing.get("response_cache", {})
        self.response_cache = ExactDecisionCache(
            cache_config if isinstance(cache_config, Mapping) else {}
        )
        self.cache_high_importance = bool(
            self.routing.get("cache_high_importance", False)
        )
        self.delegate_count = max(
            1, min(len(simulation.agents), int(self.config.get("delegate_count", 12)))
        )
        configured_rounds = self.config.get("action_rounds")
        if isinstance(configured_rounds, list) and configured_rounds:
            self.action_rounds = sorted({int(value) for value in configured_rounds})
        else:
            interval = max(
                1, int(self.config.get("checkpoint_interval_rounds", 5))
            )
            start = max(
                1, int(self.config.get("checkpoint_start_round", interval))
            )
            end = min(
                simulation.rounds - 1,
                int(
                    self.config.get(
                        "checkpoint_end_round", simulation.rounds - 1
                    )
                ),
            )
            self.action_rounds = list(range(start, end + 1, interval))
        self.final_round = int(self.config.get("final_vote_round", simulation.rounds))
        self.max_calls = max(1, int(self.config.get("max_calls_per_run", 60)))
        self.concurrency = max(1, min(8, int(self.config.get("concurrency", 4))))
        self.media_assets = sorted(
            [deepcopy(dict(asset)) for asset in (media_assets or [])],
            key=lambda asset: (int(asset.get("round", 1)), str(asset.get("id", ""))),
        )
        rng = random.Random(simulation.seed + 4_091)
        ranked_agents = sorted(
            simulation.agents,
            key=lambda agent: rng.random() ** (1.0 / max(agent.weight, 1e-9)),
            reverse=True,
        )
        self.delegate_ids = sorted(
            agent.id for agent in ranked_agents[: self.delegate_count]
        )
        self.personas = {
            agent_id: simulation.persona_context(agent_id)
            for agent_id in self.delegate_ids
        }
        delegate_agents = {
            agent_id: simulation.agents_by_id[agent_id]
            for agent_id in self.delegate_ids
        }
        cohorts: dict[str, list[str]] = {
            agent_id: [] for agent_id in self.delegate_ids
        }
        cohort_weight: dict[str, float] = {
            agent_id: 0.0 for agent_id in self.delegate_ids
        }
        traits = simulation.scenario.get(
            "network_traits", ["age_band", "education", "employment"]
        )
        if not isinstance(traits, list):
            traits = ["age_band", "education", "employment"]
        for agent in sorted(simulation.agents, key=lambda row: row.id):
            scored: list[tuple[float, str]] = []
            for delegate_id, delegate in delegate_agents.items():
                trait_similarity = sum(
                    1
                    for trait in traits
                    if agent.traits.get(str(trait)) not in {None, "unknown"}
                    and agent.traits.get(str(trait))
                    == delegate.traits.get(str(trait))
                ) / max(1, len(traits))
                interest_similarity = max(
                    0.0, cosine(agent.interests, delegate.interests)
                )
                opinion_similarity = 1.0 - min(
                    1.0, abs(agent.opinion - delegate.opinion) / 2.0
                )
                load_penalty = cohort_weight[delegate_id] / max(
                    1.0, sum(row.weight for row in simulation.agents)
                )
                score = (
                    0.52 * trait_similarity
                    + 0.30 * interest_similarity
                    + 0.18 * opinion_similarity
                    - 0.08 * load_penalty
                )
                if agent.id == delegate_id:
                    score += 10.0
                scored.append((score, delegate_id))
            delegate_id = max(scored, key=lambda row: (row[0], row[1]))[1]
            cohorts[delegate_id].append(agent.id)
            cohort_weight[delegate_id] += agent.weight
        self.delegate_cohorts = cohorts
        self.delegate_cohort_weight = cohort_weight
        simulation.register_llm_delegate_cohorts(cohorts)
        self.status = "ready"
        self.calls = 0
        self.custom_event_calls = 0
        self.cached_decisions = 0
        self.skipped_delegate_turns = 0
        self.model_call_counts: dict[str, int] = {}
        self.model_decision_counts: dict[str, int] = {}
        self.route_counts: dict[str, int] = {"high": 0, "low": 0, "cache": 0}
        self.actions: list[dict[str, Any]] = []
        self.model_traces: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.checkpoint_round: int | None = None
        self.last_checkpoint_kind: str | None = None
        self.scheduled_calls = 0
        self.pending_calls = 0
        self.completed_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.pending_interpretations = 0
        self.interpreted_actions = 0
        self.dynamic_action_rounds: set[int] = set()
        self.priority_events: dict[int, list[dict[str, Any]]] = {}
        self.provider_preflight: dict[str, Any] = {
            "enabled": bool(
                self.config.get("provider_preflight", {}).get("enabled", False)
                if isinstance(self.config.get("provider_preflight", {}), Mapping)
                else False
            ),
            "status": "not_run",
            "routes": [],
        }

    def available(self) -> tuple[bool, str | None]:
        return self.adapter.available()

    def preflight(self) -> dict[str, Any]:
        """Fail before round one when a configured model/tool route is unusable."""

        config = self.config.get("provider_preflight", {})
        config = dict(config) if isinstance(config, Mapping) else {}
        if not bool(config.get("enabled", False)):
            self.provider_preflight = {
                "enabled": False,
                "status": "disabled",
                "routes": [],
            }
            return deepcopy(self.provider_preflight)
        candidates = [("high", self.adapter)]
        if self.routing_enabled and self.low_adapter is not self.adapter:
            candidates.append(("low", self.low_adapter))
        routes: list[dict[str, Any]] = []
        for route, adapter in candidates:
            started_at = datetime.now(timezone.utc).isoformat()
            model = str(getattr(adapter, "model", "unknown"))
            try:
                probe = getattr(adapter, "probe", None)
                if callable(probe):
                    result = probe()
                else:
                    available, reason = adapter.available()
                    if not available:
                        raise RuntimeError(reason)
                    result = {
                        "status": "availability_only",
                        "configured_model": model,
                    }
                routes.append(
                    {
                        "route": route,
                        "model": model,
                        "status": "ok",
                        "started_at": started_at,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "result": deepcopy(result),
                    }
                )
            except Exception as error:
                routes.append(
                    {
                        "route": route,
                        "model": model,
                        "status": "error",
                        "started_at": started_at,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "error": exception_diagnostic(error),
                    }
                )
        failures = [row for row in routes if row["status"] == "error"]
        self.provider_preflight = {
            "enabled": True,
            "status": "failed" if failures else "complete",
            "routes": routes,
            "provider_calls": len(routes),
        }
        self.model_traces.append(
            {
                "trace_type": "provider_preflight",
                "round": 0,
                **deepcopy(self.provider_preflight),
            }
        )
        if failures:
            detail = "; ".join(
                f"{row['route']} model {row['model']}: "
                f"{row['error']['type']}: {row['error']['message']}"
                for row in failures
            )
            raise RuntimeError(f"LLM provider preflight failed; {detail}")
        return deepcopy(self.provider_preflight)

    def interpret_custom_event(
        self,
        description: str,
        *,
        current_round: int,
        target_round: int,
    ) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            result = self.adapter.interpret_custom_event(
                description,
                current_round=current_round,
                target_round=target_round,
                locale=self.simulation.locale,
            )
            self.model_traces.append(
                {
                    "trace_type": "custom_event_interpretation",
                    "round": current_round,
                    "target_round": target_round,
                    "model": self.adapter.model,
                    "started_at": started_at,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "input": {"operator_description": description},
                    "output": deepcopy(result),
                    "status": "success",
                }
            )
            return result
        except Exception as error:
            self.model_traces.append(
                {
                    "trace_type": "custom_event_interpretation",
                    "round": current_round,
                    "target_round": target_round,
                    "model": self.adapter.model,
                    "started_at": started_at,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "input": {"operator_description": description},
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            raise
        finally:
            self.custom_event_calls += 1

    def should_step(self, round_number: int) -> bool:
        return (
            round_number in self.action_rounds
            or round_number in self.dynamic_action_rounds
            or round_number == self.final_round
        )

    def schedule_checkpoint(
        self,
        round_number: int,
        *,
        priority_event: Mapping[str, Any] | None = None,
    ) -> bool:
        if not 1 <= round_number <= self.final_round:
            return False
        if round_number != self.final_round:
            self.dynamic_action_rounds.add(round_number)
        if priority_event:
            self.priority_events.setdefault(round_number, []).append(
                deepcopy(dict(priority_event))
            )
        return True

    def schedule_event_followups(self, round_number: int) -> list[int]:
        """Schedule blocking follow-up turns so replies can enter later LLM feeds."""

        count = max(
            0,
            min(3, int(self.config.get("custom_event_followup_rounds", 1))),
        )
        scheduled: list[int] = []
        for offset in range(1, count + 1):
            target = round_number + offset
            if self.schedule_checkpoint(target):
                scheduled.append(target)
        return scheduled

    def add_media_asset(self, asset: Mapping[str, Any]) -> None:
        """Register one completed paused-dashboard image for a future checkpoint."""

        row = deepcopy(dict(asset))
        media_id = str(row.get("id", "")).strip()
        if not media_id:
            raise ValueError("dynamic media asset requires an id")
        self.media_assets = [
            existing
            for existing in self.media_assets
            if str(existing.get("id", "")) != media_id
        ]
        self.media_assets.append(row)
        self.media_assets.sort(
            key=lambda value: (
                int(value.get("round", 1)),
                str(value.get("id", "")),
            )
        )

    def _media_for_checkpoint(self, round_number: int) -> list[dict[str, Any]]:
        prior = max(
            [
                value
                for value in [
                    *self.action_rounds,
                    *self.dynamic_action_rounds,
                    self.final_round,
                ]
                if value < round_number
            ],
            default=0,
        )
        return [
            asset
            for asset in self.media_assets
            if prior < int(asset.get("round", 1)) <= round_number
        ]

    def _delegate_fraction(self, kind: str) -> float:
        if not self.routing_enabled:
            return 1.0
        defaults = {
            "routine": 0.34,
            "event_followup": 0.5,
            "media": 0.5,
            "priority_event": 1.0,
            "final_vote": 1.0,
        }
        key = f"{kind}_delegate_fraction"
        return max(
            0.0,
            min(1.0, float(self.routing.get(key, defaults.get(kind, 1.0)))),
        )

    def _high_model_fraction(self, kind: str) -> float:
        if not self.routing_enabled:
            return 1.0
        defaults = {
            "routine": 0.15,
            "event_followup": 0.3,
            "media": 0.35,
            "priority_event": 0.75,
            "final_vote": 1.0,
        }
        key = f"{kind}_high_model_fraction"
        return max(
            0.0,
            min(1.0, float(self.routing.get(key, defaults.get(kind, 1.0)))),
        )

    def _decide_routed(
        self,
        *,
        adapter: Any,
        route: str,
        context: Mapping[str, Any],
        final_vote: bool,
        stimulus: Mapping[str, Any] | None,
        importance: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        model = str(getattr(adapter, "model", self.adapter.model))
        cache_allowed = self.response_cache.enabled and (
            route == "low" or self.cache_high_importance
        )
        cache_key = self.response_cache.key(
            model=model,
            context=context,
            final_vote=final_vote,
            stimulus=stimulus,
        )
        if cache_allowed:
            cached = self.response_cache.lookup(cache_key)
            if cached is not None:
                return (
                    str(cached["tool"]),
                    deepcopy(dict(cached["arguments"])),
                    {
                        "route": "cache",
                        "requested_route": route,
                        "model": str(cached.get("model", model)),
                        "provider_calls": 0,
                        "provider_models": [],
                        "cache_hit": True,
                        "cache_key": cache_key,
                        "importance": deepcopy(dict(importance)),
                        "fallback": False,
                    },
                )
        provider_calls = 0
        provider_models: list[str] = []
        fallback = False
        fallback_error: str | None = None
        fallback_diagnostic: dict[str, Any] | None = None
        attempts: list[dict[str, Any]] = []
        try:
            provider_calls += 1
            provider_models.append(model)
            name, arguments = adapter.decide(
                context,
                final_vote=final_vote,
                media_assets=[stimulus] if stimulus else None,
            )
            actual_model = model
        except Exception as error:
            primary_diagnostic = exception_diagnostic(error)
            attempts.append(
                {"route": route, "model": model, "error": primary_diagnostic}
            )
            if (
                route != "low"
                or not bool(self.routing.get("fallback_to_high", True))
                or adapter is self.adapter
            ):
                raise RoutedDecisionError(attempts) from error
            provider_calls += 1
            fallback = True
            fallback_error = f"{type(error).__name__}: {error}"[:700]
            fallback_diagnostic = primary_diagnostic
            high_model = str(getattr(self.adapter, "model", model))
            provider_models.append(high_model)
            try:
                name, arguments = self.adapter.decide(
                    context,
                    final_vote=final_vote,
                    media_assets=[stimulus] if stimulus else None,
                )
                actual_model = high_model
            except Exception as high_error:
                attempts.append(
                    {
                        "route": "high_fallback",
                        "model": high_model,
                        "error": exception_diagnostic(high_error),
                    }
                )
                raise RoutedDecisionError(attempts) from high_error
        if cache_allowed and not fallback:
            self.response_cache.store(
                cache_key,
                model=actual_model,
                tool=name,
                arguments=arguments,
            )
        return name, arguments, {
            "route": "high" if fallback else route,
            "requested_route": route,
            "model": actual_model,
            "provider_calls": provider_calls,
            "provider_models": provider_models,
            "cache_hit": False,
            "cache_key": cache_key if cache_allowed else None,
            "importance": deepcopy(dict(importance)),
            "fallback": fallback,
            "fallback_error": fallback_error,
            "fallback_diagnostic": fallback_diagnostic,
        }

    def step(
        self,
        round_number: int,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if not self.should_step(round_number):
            return

        def report() -> None:
            if on_progress:
                on_progress(self.snapshot())

        final_vote = round_number == self.final_round
        checkpoint_media = self._media_for_checkpoint(round_number)
        priority_events = deepcopy(self.priority_events.get(round_number, []))
        kind = checkpoint_kind(
            final_vote=final_vote,
            priority_events=priority_events,
            media_assets=checkpoint_media,
            dynamic_followup=(
                round_number in self.dynamic_action_rounds and not priority_events
            ),
        )
        self.last_checkpoint_kind = kind
        remaining = self.max_calls - self.calls
        delegates = select_rotating_delegates(
            self.delegate_ids,
            fraction=self._delegate_fraction(kind),
            seed=self.simulation.seed,
            round_number=round_number,
            limit=max(0, remaining),
        )
        skipped_this_checkpoint = max(0, len(self.delegate_ids) - len(delegates))
        self.skipped_delegate_turns += skipped_this_checkpoint
        self.checkpoint_round = round_number
        self.scheduled_calls = len(delegates)
        self.pending_calls = len(delegates)
        self.completed_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.pending_interpretations = 0
        self.interpreted_actions = 0
        if not delegates:
            self.status = "call_limit_reached"
            report()
            return
        self.status = "waiting_for_responses"
        report()

        prepared: list[dict[str, Any]] = []
        for delegate_index, agent_id in enumerate(delegates):
            context = self.simulation.agent_context(agent_id, round_number)
            context["deep_synthetic_persona"] = self.simulation.persona_context(
                agent_id
            )
            context["round"] = round_number
            context["final_vote"] = final_vote
            context["priority_events"] = deepcopy(priority_events)
            context["action_policy"] = self.simulation.agent_action_policy(
                agent_id,
                round_number,
                priority_event=bool(context["priority_events"]),
                visible_feed=context.get("feed", []),
            )
            stimulus = (
                checkpoint_media[delegate_index % len(checkpoint_media)]
                if checkpoint_media
                else None
            )
            if stimulus:
                context["visible_media"] = [
                    {
                        key: deepcopy(value)
                        for key, value in stimulus.items()
                        if key != "path"
                    }
                ]
            else:
                context["visible_media"] = []
            prepared.append(
                {
                    "agent_id": agent_id,
                    "context": context,
                    "stimulus": stimulus,
                    "importance": resident_turn_importance(
                        context, final_vote=final_vote, stimulus=stimulus
                    ),
                }
            )

        high_ids = high_fidelity_delegate_ids(
            [
                (str(task["agent_id"]), float(task["importance"]["score"]))
                for task in prepared
            ],
            base_fraction=self._high_model_fraction(kind),
            importance_threshold=float(
                self.routing.get("high_importance_threshold", 0.72)
            ),
            maximum_fraction=float(
                self.routing.get(
                    f"{kind}_maximum_high_model_fraction",
                    self.routing.get("maximum_high_model_fraction", 1.0),
                )
            ),
        )

        def decide(task: Mapping[str, Any]) -> tuple[
            str,
            str,
            dict[str, Any],
            dict[str, Any] | None,
            dict[str, Any],
            dict[str, Any],
        ]:
            agent_id = str(task["agent_id"])
            route = (
                "high"
                if not self.routing_enabled or agent_id in high_ids
                else "low"
            )
            adapter = self.adapter if route == "high" else self.low_adapter
            name, arguments, metadata = self._decide_routed(
                adapter=adapter,
                route=route,
                context=task["context"],
                final_vote=final_vote,
                stimulus=task["stimulus"],
                importance=task["importance"],
            )
            return (
                agent_id,
                name,
                arguments,
                task["stimulus"],
                task["context"],
                metadata,
            )

        results: list[
            tuple[
                str,
                str,
                dict[str, Any],
                dict[str, Any] | None,
                dict[str, Any],
                dict[str, Any],
            ]
        ] = []
        checkpoint_model_calls: dict[str, int] = {}
        checkpoint_model_decisions: dict[str, int] = {}
        checkpoint_routes: dict[str, int] = {"high": 0, "low": 0, "cache": 0}
        checkpoint_cached = 0
        failed_agent_ids: list[str] = []
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = {pool.submit(decide, task): task for task in prepared}
            for future in as_completed(futures):
                self.completed_calls += 1
                self.pending_calls -= 1
                try:
                    result = future.result()
                    results.append(result)
                    metadata = result[-1]
                    self.calls += int(metadata.get("provider_calls", 0))
                    for provider_model in metadata.get("provider_models", []):
                        model = str(provider_model)
                        self.model_call_counts[model] = (
                            self.model_call_counts.get(model, 0) + 1
                        )
                        checkpoint_model_calls[model] = (
                            checkpoint_model_calls.get(model, 0) + 1
                        )
                    model = str(metadata.get("model", self.adapter.model))
                    self.model_decision_counts[model] = (
                        self.model_decision_counts.get(model, 0) + 1
                    )
                    checkpoint_model_decisions[model] = (
                        checkpoint_model_decisions.get(model, 0) + 1
                    )
                    route = str(metadata.get("route", "high"))
                    self.route_counts[route] = self.route_counts.get(route, 0) + 1
                    checkpoint_routes[route] = checkpoint_routes.get(route, 0) + 1
                    if metadata.get("cache_hit"):
                        self.cached_decisions += 1
                        checkpoint_cached += 1
                    self.successful_calls += 1
                except Exception as error:
                    provider_calls = max(
                        1, int(getattr(error, "provider_calls", 1))
                    )
                    self.calls += provider_calls
                    self.failed_calls += 1
                    task = futures[future]
                    failed_agent_ids.append(str(task["agent_id"]))
                    requested_route = (
                        "high"
                        if not self.routing_enabled
                        or str(task["agent_id"]) in high_ids
                        else "low"
                    )
                    requested_adapter = (
                        self.adapter
                        if requested_route == "high"
                        else self.low_adapter
                    )
                    model = str(
                        getattr(requested_adapter, "model", self.adapter.model)
                    )
                    provider_models = list(
                        getattr(error, "provider_models", [model])
                    )
                    for provider_model in provider_models:
                        counted_model = str(provider_model)
                        self.model_call_counts[counted_model] = (
                            self.model_call_counts.get(counted_model, 0) + 1
                        )
                        checkpoint_model_calls[counted_model] = (
                            checkpoint_model_calls.get(counted_model, 0) + 1
                        )
                    trace = {
                        "trace_type": "resident_decision",
                        "round": round_number,
                        "agent_id": task["agent_id"],
                        "model": model,
                        "requested_route": requested_route,
                        "importance": deepcopy(task["importance"]),
                        "final_vote": final_vote,
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                        "provider_calls": provider_calls,
                        "provider_models": provider_models,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    diagnostic = getattr(error, "diagnostic", None)
                    if isinstance(diagnostic, Mapping):
                        trace["response_diagnostic"] = deepcopy(dict(diagnostic))
                    self.model_traces.append(trace)
                    self.errors.append(
                        f"{task['agent_id']}: {type(error).__name__}: {error}"
                    )
                report()
        default_minimum_success_fraction = {
            "priority_event": 0.5,
            "final_vote": 0.9,
        }.get(kind, 0.0)
        minimum_success_fraction = max(
            0.0,
            min(
                1.0,
                float(
                    self.config.get(
                        f"{kind}_minimum_success_fraction",
                        default_minimum_success_fraction,
                    )
                ),
            ),
        )
        minimum_successes = int(
            math.ceil(len(delegates) * minimum_success_fraction)
        )
        if len(results) < minimum_successes:
            self.status = "checkpoint_failed"
            failure = {
                "event": "llm_checkpoint_failed",
                "round": round_number,
                "checkpoint_kind": kind,
                "scheduled_calls": len(delegates),
                "successful_calls": len(results),
                "failed_calls": self.failed_calls,
                "minimum_success_fraction": minimum_success_fraction,
                "minimum_successes": minimum_successes,
                "priority_event_ids": [
                    str(row.get("event_id"))
                    for row in priority_events
                    if isinstance(row, Mapping) and row.get("event_id")
                ],
                "errors": list(self.errors[-8:]),
                "all_responses_terminal": self.pending_calls == 0,
                "all_results_interpreted": False,
            }
            self.simulation.events.append(failure)
            report()
            detail = self.errors[-1] if self.errors else "no valid resident response"
            raise RuntimeError(
                f"LLM {kind} checkpoint failed: {len(results)}/{len(delegates)} "
                f"resident calls succeeded; required {minimum_successes}. {detail}"
            )
        self.status = "applying_actions"
        self.pending_interpretations = len(results)
        report()
        for agent_id, action, arguments, stimulus, context, metadata in sorted(
            results, key=lambda row: row[0]
        ):
            raw_arguments = deepcopy(arguments)
            action_policy = context.get("action_policy", {})
            policy_suppressed_public_action = False
            if (
                isinstance(action_policy, Mapping)
                and not bool(action_policy.get("public_action_opportunity", False))
                and str(arguments.get("public_action", "none")) in {"reply", "share"}
            ):
                arguments = deepcopy(arguments)
                arguments["public_action"] = "none"
                arguments["public_message_id"] = "none"
                arguments["public_text"] = ""
                policy_suppressed_public_action = True
            self.model_traces.append(
                {
                    "trace_type": "resident_decision",
                    "round": round_number,
                    "agent_id": agent_id,
                    "model": metadata["model"],
                    "model_route": metadata["route"],
                    "requested_model_route": metadata["requested_route"],
                    "importance": deepcopy(metadata["importance"]),
                    "cache_hit": bool(metadata["cache_hit"]),
                    "cache_key": metadata.get("cache_key"),
                    "model_fallback": bool(metadata.get("fallback", False)),
                    "model_fallback_error": metadata.get("fallback_error"),
                    "model_fallback_diagnostic": metadata.get(
                        "fallback_diagnostic"
                    ),
                    "final_vote": final_vote,
                    "status": "success",
                    "context": deepcopy(context),
                    "visible_media": (
                        {
                            key: deepcopy(value)
                            for key, value in stimulus.items()
                            if key != "path"
                        }
                        if stimulus
                        else None
                    ),
                    "tool": action,
                    "arguments": deepcopy(arguments),
                    "raw_arguments": (
                        raw_arguments if policy_suppressed_public_action else None
                    ),
                    "action_policy": deepcopy(action_policy),
                    "policy_suppressed_public_action": policy_suppressed_public_action,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            event = self.simulation.apply_llm_action(
                agent_id,
                action,
                arguments,
                round_number,
                str(metadata["model"]),
                stimulus=stimulus,
            )
            self.actions.append(event)
            self.pending_interpretations -= 1
            self.interpreted_actions += 1
            report()
        if priority_events:
            for priority_event in priority_events:
                if not isinstance(priority_event, Mapping):
                    continue
                priority_event_id = str(priority_event.get("event_id", ""))
                successful_inputs = [
                    row
                    for row in results
                    if any(
                        str(value.get("event_id", "")) == priority_event_id
                        for value in row[4].get("priority_events", [])
                        if isinstance(value, Mapping)
                    )
                ]
                explicit_reactions = [
                    row
                    for row in successful_inputs
                    if str(row[2].get("salient_source_id", ""))
                    == priority_event_id
                ]
                public_reactions = [
                    row
                    for row in explicit_reactions
                    if str(row[1])
                    in {
                        "post_local_update",
                        "share_feed_item",
                        "reply_to_post",
                        "ask_neighbors",
                        "discuss_issue",
                    }
                    or str(row[2].get("public_action", "none"))
                    in {"reply", "share"}
                ]
                self.simulation.events.append(
                    {
                        "event": "llm_priority_event_delivery",
                        "round": round_number,
                        "priority_event_id": priority_event_id,
                        "scheduled_delegate_ids": list(delegates),
                        "scheduled_delegates": len(delegates),
                        "successful_input_agent_ids": [row[0] for row in successful_inputs],
                        "successful_inputs": len(successful_inputs),
                        "explicit_reaction_agent_ids": [row[0] for row in explicit_reactions],
                        "explicit_reactions": len(explicit_reactions),
                        "public_reaction_agent_ids": [row[0] for row in public_reactions],
                        "public_reactions": len(public_reactions),
                        "ignored_after_ingest": max(
                            0, len(successful_inputs) - len(explicit_reactions)
                        ),
                        "failed_agent_ids": sorted(failed_agent_ids),
                        "failed_inputs": len(failed_agent_ids),
                        "all_inputs_terminal": self.pending_calls == 0,
                    }
                )
        checkpoint_model = (
            next(iter(checkpoint_model_decisions))
            if len(checkpoint_model_decisions) == 1
            else "mixed"
        )
        self.simulation.events.append(
            {
                "event": "llm_checkpoint_complete",
                "round": round_number,
                "model": checkpoint_model,
                "checkpoint_kind": kind,
                "model_calls": checkpoint_model_calls,
                "model_decisions": checkpoint_model_decisions,
                "route_decisions": checkpoint_routes,
                "cached_decisions": checkpoint_cached,
                "model_fallbacks": sum(
                    bool(result[-1].get("fallback")) for result in results
                ),
                "skipped_delegate_turns": skipped_this_checkpoint,
                "eligible_delegate_count": len(self.delegate_ids),
                "visible_media_ids": [
                    str(asset.get("id")) for asset in checkpoint_media
                ],
                "media_view_calls": len(delegates) if checkpoint_media else 0,
                "scheduled_calls": self.scheduled_calls,
                "completed_calls": self.completed_calls,
                "successful_calls": self.successful_calls,
                "failed_calls": self.failed_calls,
                "interpreted_actions": self.interpreted_actions,
                "all_responses_terminal": self.pending_calls == 0,
                "all_results_interpreted": self.pending_interpretations == 0,
            }
        )
        self.status = "ready" if not final_vote else "voted"
        report()

    def snapshot(self) -> dict[str, Any]:
        available, reason = self.available()
        effective_low_adapter = (
            self.low_adapter if self.routing_enabled else self.adapter
        )
        low_available, low_reason = effective_low_adapter.available()
        persona_counts: dict[str, int] = {}
        for agent_id in self.delegate_ids:
            persona_id = self.simulation.agent_persona_ids.get(agent_id, "unassigned")
            persona_counts[persona_id] = persona_counts.get(persona_id, 0) + 1
        decision_traces = [
            trace
            for trace in self.model_traces
            if trace.get("trace_type") == "resident_decision"
            and trace.get("status") == "success"
            and isinstance(trace.get("context"), Mapping)
        ]
        visible_message_ids = {
            str(item.get("message_id"))
            for trace in decision_traces
            for item in trace.get("context", {}).get("feed", [])
            if isinstance(item, Mapping) and item.get("message_id")
        }
        public_action_names = {
            "post_local_update",
            "share_feed_item",
            "reply_to_post",
            "ask_neighbors",
            "discuss_issue",
        }
        return {
            "enabled": True,
            "available": available,
            "unavailable_reason": reason,
            "model": self.adapter.model,
            "models": {
                "high": self.adapter.model,
                "low": effective_low_adapter.model,
            },
            "provider_preflight": deepcopy(self.provider_preflight),
            "routing": {
                "enabled": self.routing_enabled,
                "last_checkpoint_kind": self.last_checkpoint_kind,
                "route_decisions": deepcopy(self.route_counts),
                "model_calls": deepcopy(self.model_call_counts),
                "model_decisions": deepcopy(self.model_decision_counts),
                "skipped_delegate_turns": self.skipped_delegate_turns,
                "cached_decisions": self.cached_decisions,
                "low_model_available": low_available,
                "low_model_unavailable_reason": low_reason,
                "response_cache": self.response_cache.snapshot(),
            },
            "delegate_count": self.delegate_count,
            "delegate_ids": list(self.delegate_ids),
            "delegate_persona_counts": persona_counts,
            "delegate_sampling": "weighted without replacement over allocated resident agents",
            "delegate_cohorts": {
                delegate_id: {
                    "agent_count": len(self.delegate_cohorts.get(delegate_id, [])),
                    "represented_weight": self.delegate_cohort_weight.get(
                        delegate_id, 0.0
                    ),
                }
                for delegate_id in self.delegate_ids
            },
            "representative_cohort_updates": bool(
                self.config.get("representative_cohort_updates", True)
            ),
            "action_rounds": self.action_rounds,
            "dynamic_action_rounds": sorted(self.dynamic_action_rounds),
            "checkpoint_interval_rounds": self.config.get(
                "checkpoint_interval_rounds"
            ),
            "cached_media_count": len(self.media_assets),
            "final_vote_round": self.final_round,
            "max_calls_per_run": self.max_calls,
            "calls": self.calls,
            "custom_event_calls": self.custom_event_calls,
            "total_model_calls": (
                self.calls
                + self.custom_event_calls
                + int(self.provider_preflight.get("provider_calls", 0))
            ),
            "total_resident_decisions": sum(self.model_decision_counts.values()),
            "status": self.status,
            "checkpoint_round": self.checkpoint_round,
            "scheduled_calls": self.scheduled_calls,
            "pending_calls": self.pending_calls,
            "completed_calls": self.completed_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "pending_interpretations": self.pending_interpretations,
            "interpreted_actions": self.interpreted_actions,
            "actions": deepcopy(self.actions[-80:]),
            "feed_ingestion": {
                "successful_resident_turns": len(decision_traces),
                "feed_items_in_context": sum(
                    len(trace.get("context", {}).get("feed", []))
                    for trace in decision_traces
                ),
                "unique_feed_message_ids": len(visible_message_ids),
                "priority_event_inputs": sum(
                    len(trace.get("context", {}).get("priority_events", []))
                    for trace in decision_traces
                ),
                "public_action_opportunities": sum(
                    bool(
                        trace.get("context", {})
                        .get("action_policy", {})
                        .get("public_action_opportunity", False)
                    )
                    for trace in decision_traces
                ),
                "public_actions_requested": sum(
                    str(trace.get("tool")) in public_action_names
                    or str(trace.get("arguments", {}).get("public_action"))
                    in {"reply", "share"}
                    for trace in decision_traces
                ),
                "public_actions": sum(
                    bool(event.get("message_id") or event.get("public_message_id"))
                    for event in self.actions
                    if isinstance(event, Mapping)
                ),
            },
            "model_trace_count": len(self.model_traces),
            "errors": list(self.errors[-20:]),
        }
