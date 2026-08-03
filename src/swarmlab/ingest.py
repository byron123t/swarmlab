from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .provider_diagnostics import transport_error_message
from .voice import persona_voice_instruction

from .models import clamp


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
    value = re.sub(
        r"(?i)(api[-_ ]?key|bearer)(\s*[:=]?\s*)[^\s,;\"}]+",
        r"\1\2[REDACTED]",
        value,
    )
    return " ".join(value.split())[:700]


@dataclass(frozen=True)
class VisionIngest:
    summary: str
    visible_text: str
    topics: list[str]
    sentiment: float
    race_stance: float
    intensity: float
    candidate_reference: str
    synthetic_label_visible: bool
    warnings: list[str]
    model: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def semantic_text(self) -> str:
        parts = [self.summary, self.visible_text, " ".join(self.topics)]
        return " ".join(part.strip() for part in parts if part and part.strip())


@dataclass(frozen=True)
class TextIngest:
    text: str
    topics: list[str]
    model: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class LiteLLMVisionAdapter:
    """One cached multimodal call per media artifact via an OpenAI-compatible proxy."""

    def __init__(self, config: Mapping[str, Any] | None = None):
        config = dict(config or {})
        race = config.get("race_context", {})
        self.race = dict(race) if isinstance(race, Mapping) else {}
        candidate_ids = self.race.get("candidate_ids", ["positive", "negative"])
        self.candidate_ids = [str(value) for value in candidate_ids]
        if len(self.candidate_ids) != 2:
            raise ValueError("media ingest requires exactly two configured candidates")
        self.enabled = bool(config.get("enabled", False))
        self.model = str(config.get("model", "azure-nairr-gpt-5-6-luna"))
        self.base_url = str(
            os.environ.get(
                "SWARMLAB_LITELLM_BASE_URL",
                config.get("base_url", "http://messi.eecs.umich.edu:8080/v1"),
            )
        ).rstrip("/")
        self.api_key_env = str(config.get("api_key_env", "LITELLM_API_KEY"))
        self.timeout = max(10, min(600, int(config.get("timeout_seconds", 180))))
        self.max_tokens = max(100, min(8192, int(config.get("max_tokens", 8192))))
        self.reasoning_effort = str(config.get("reasoning_effort", "low")).lower()

    def available(self) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, "LiteLLM vision ingest is disabled in the scenario"
        if not self.base_url.startswith(("http://", "https://")):
            return False, "LiteLLM base URL must use http or https"
        if not os.environ.get(self.api_key_env):
            return False, f"set {self.api_key_env} before starting the dashboard"
        return True, None

    @staticmethod
    def _data_url(path: Path) -> str:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        value = text.strip()
        if value.startswith("```"):
            lines = value.splitlines()
            value = "\n".join(lines[1:-1]).strip()
            if value.lower().startswith("json"):
                value = value[4:].lstrip()
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            start = value.find("{")
            end = value.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("LiteLLM vision response did not contain a JSON object")
            parsed = json.loads(value[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("LiteLLM vision response must be a JSON object")
        return parsed

    @staticmethod
    def _content_text(content: Any) -> str:
        """Normalize OpenAI-compatible string and typed content-block responses."""

        if isinstance(content, str):
            return content
        if isinstance(content, Mapping):
            text = content.get("text", content.get("content", ""))
            if isinstance(text, Mapping):
                text = text.get("value", "")
            return str(text) if text is not None else ""
        if isinstance(content, list):
            parts = [LiteLLMVisionAdapter._content_text(block) for block in content]
            return "\n".join(part for part in parts if part.strip())
        return "" if content is None else str(content)

    @classmethod
    def _assistant_json(cls, payload: Mapping[str, Any], stage: str) -> dict[str, Any]:
        """Extract structured output from a tool call or assistant content."""

        try:
            choice = payload["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                f"LiteLLM {stage} response did not contain an assistant message"
            ) from error
        if not isinstance(message, Mapping):
            raise RuntimeError(
                f"LiteLLM {stage} response did not contain an assistant message"
            )

        tool_calls = message.get("tool_calls", [])
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if not isinstance(tool_call, Mapping):
                    continue
                function = tool_call.get("function", {})
                if not isinstance(function, Mapping):
                    continue
                arguments = function.get("arguments", {})
                if isinstance(arguments, Mapping):
                    return dict(arguments)
                if isinstance(arguments, str) and arguments.strip():
                    return cls._extract_json(arguments)

        content = cls._content_text(message.get("content"))
        if content.strip():
            try:
                return cls._extract_json(content)
            except (json.JSONDecodeError, ValueError) as error:
                excerpt = " ".join(content.split())[:240]
                raise ValueError(
                    f"LiteLLM {stage} response was not valid JSON; "
                    f"content excerpt: {excerpt!r}"
                ) from error

        finish_reason = str(choice.get("finish_reason", "unknown"))
        refusal = cls._content_text(message.get("refusal"))
        reasoning = cls._content_text(
            message.get("reasoning_content", message.get("reasoning", ""))
        )
        detail = f"finish_reason={finish_reason}"
        if refusal:
            detail += f"; refusal={refusal[:240]!r}"
        if reasoning:
            detail += f"; reasoning_chars={len(reasoning)}"
        raise ValueError(
            f"LiteLLM {stage} response did not contain a JSON object ({detail})"
        )

    def _reasoning_body(self) -> dict[str, str]:
        if self.reasoning_effort in {"minimal", "low", "medium", "high"}:
            return {"reasoning_effort": self.reasoning_effort}
        return {}

    def analyze(self, image_path: Path, media: Mapping[str, Any]) -> VisionIngest:
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        api_key = os.environ[self.api_key_env]
        positive_id = str(self.race.get("positive_id", self.candidate_ids[0]))
        negative_id = str(self.race.get("negative_id", self.candidate_ids[1]))
        candidate_by_id = self.race.get("candidate_by_id", {})
        candidate_by_id = candidate_by_id if isinstance(candidate_by_id, Mapping) else {}
        positive_name = str(
            candidate_by_id.get(positive_id, {}).get("name", positive_id)
        )
        negative_name = str(
            candidate_by_id.get(negative_id, {}).get("name", negative_id)
        )
        system = (
            "Analyze the supplied local-policy graphic. Return only a JSON object with keys "
            "summary, visible_text, topics, sentiment, policy_stance, intensity, "
            "candidate_reference, synthetic_label_visible, warnings. sentiment and "
            "policy_stance are numbers from -1 to 1. A policy_stance of -1 corresponds to "
            f"{negative_name} ({negative_id}) and +1 corresponds to "
            f"{positive_name} ({positive_id}). intensity is 0 to 1. topics and warnings "
            "are short string arrays. Report the visible content and policy themes directly."
        )
        context = (
            f"Configured media id: {media.get('id', '')}. "
            f"Configured candidate: {media.get('candidate', 'neutral')}. "
            f"Configured caption (context only): {media.get('caption', '')}."
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": context},
                        {
                            "type": "image_url",
                            "image_url": {"url": self._data_url(image_path), "detail": "low"},
                        },
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "record_policy_graphic_analysis",
                        "description": "Record the visible content and policy themes in the supplied graphic.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "summary": {"type": "string"},
                                "visible_text": {"type": "string"},
                                "topics": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "sentiment": {"type": "number"},
                                "policy_stance": {"type": "number"},
                                "intensity": {"type": "number"},
                                "candidate_reference": {"type": "string"},
                                "synthetic_label_visible": {"type": "boolean"},
                                "warnings": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": [
                                "summary",
                                "visible_text",
                                "topics",
                                "sentiment",
                                "policy_stance",
                                "intensity",
                                "candidate_reference",
                                "synthetic_label_visible",
                                "warnings",
                            ],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "record_policy_graphic_analysis"},
            },
            "max_completion_tokens": self.max_tokens,
            **self._reasoning_body(),
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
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
                f"LiteLLM vision request failed with HTTP {error.code}"
                + (f": {detail}" if detail else "")
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("LiteLLM vision request", error)
            ) from error
        parsed = self._assistant_json(payload, "vision")
        topics = [str(value)[:80] for value in parsed.get("topics", []) if str(value).strip()][
            :8
        ]
        warnings = [
            str(value)[:160] for value in parsed.get("warnings", []) if str(value).strip()
        ][:8]
        candidate = str(parsed.get("candidate_reference", "none"))
        if candidate not in {*self.candidate_ids, "both", "none", "unclear"}:
            candidate = "unclear"
        return VisionIngest(
            summary=str(parsed.get("summary", ""))[:500],
            visible_text=str(parsed.get("visible_text", ""))[:500],
            topics=topics,
            sentiment=clamp(float(parsed.get("sentiment", 0.0))),
            race_stance=clamp(
                float(parsed.get("policy_stance", parsed.get("race_stance", 0.0)))
            ),
            intensity=max(0.0, min(1.0, float(parsed.get("intensity", 0.1)))),
            candidate_reference=candidate,
            synthetic_label_visible=bool(parsed.get("synthetic_label_visible", False)),
            warnings=warnings,
            model=self.model,
        )


class LiteLLMTextAdapter(LiteLLMVisionAdapter):
    """Generate one attributed synthetic feed variant from an existing idea package."""

    def generate(self, media: Mapping[str, Any]) -> TextIngest:
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        api_key = os.environ[self.api_key_env]
        system = (
            "Write one concise, affirmative local-policy promotion post using the supplied "
            "headline and policy points. Use only the provided details. Return only JSON with "
            "keys text and topics. The text must begin with 'SIMULATED —' and be at most "
            "420 characters."
        )
        persona_voice = media.get("persona_voice")
        if isinstance(persona_voice, Mapping):
            authored = media.get("persona_tailoring_mode") == "author_voice"
            system += (
                " Tailor cadence, personal framing, sentence shape, and level of formality to "
                "the supplied fictional persona communication style. "
                + (
                    "Write as the fictional resident author. "
                    if authored
                    else "Do not claim the persona authored or endorsed the campaign material. "
                )
                + persona_voice_instruction(
                    persona_voice,
                    authored=authored,
                )
            )
        context = {
            "candidate": media.get("candidate"),
            "strategy_package": media.get("strategy_package"),
            "headline": media.get("caption"),
            "ideas": media.get("ideas", []),
            "persona_tailoring_mode": media.get("persona_tailoring_mode"),
            "target_persona_id": media.get("target_persona_id"),
            "persona_voice": persona_voice if isinstance(persona_voice, Mapping) else None,
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, sort_keys=True)},
            ],
            "max_completion_tokens": self.max_tokens,
            **self._reasoning_body(),
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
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
                f"LiteLLM text request failed with HTTP {error.code}"
                + (f": {detail}" if detail else "")
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("LiteLLM text request", error)
            ) from error
        parsed = self._assistant_json(payload, "text")
        text = str(parsed.get("text", "")).strip()[:420]
        if not text:
            raise ValueError("LiteLLM text response was empty")
        if not text.upper().startswith("SIMULATED"):
            text = f"SIMULATED — {text}"[:420]
        topics = [str(value)[:80] for value in parsed.get("topics", []) if str(value).strip()][
            :8
        ]
        return TextIngest(text=text, topics=topics, model=self.model)
