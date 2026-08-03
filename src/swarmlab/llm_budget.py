from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any


def checkpoint_kind(
    *,
    final_vote: bool,
    priority_events: Sequence[Mapping[str, Any]],
    media_assets: Sequence[Mapping[str, Any]],
    dynamic_followup: bool,
) -> str:
    if final_vote:
        return "final_vote"
    if priority_events:
        return "priority_event"
    if media_assets:
        return "media"
    if dynamic_followup:
        return "event_followup"
    return "routine"


def resident_turn_importance(
    context: Mapping[str, Any],
    *,
    final_vote: bool,
    stimulus: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Score consequence/novelty without deciding what the resident should believe."""

    score = 0.04
    reasons: list[str] = []
    if final_vote:
        score += 0.62
        reasons.append("terminal_vote")
    priority_events = context.get("priority_events", [])
    if isinstance(priority_events, list) and priority_events:
        score += 0.38
        score += min(
            0.12,
            max(
                (
                    0.07 * float(row.get("reach", 0.0) or 0.0)
                    + 0.05 * float(row.get("intensity", 0.0) or 0.0)
                    for row in priority_events
                    if isinstance(row, Mapping)
                ),
                default=0.0,
            ),
        )
        reasons.append("priority_event")
    if stimulus:
        score += 0.27
        reasons.append("new_media")
    feed = context.get("feed", [])
    feed_rows = feed if isinstance(feed, list) else []
    feed_score = 0.0
    for row in feed_rows:
        if not isinstance(row, Mapping):
            continue
        value = 0.0
        if row.get("political_relevance") or row.get("political"):
            value += 0.15
        if row.get("source_type") == "intervention":
            value += 0.08
        if row.get("media_id"):
            value += 0.06
        if row.get("diffusion_kind") == "reply":
            value += 0.04
        if row.get("candidate_mentions"):
            value += 0.04
        feed_score = max(feed_score, value)
    if feed_score:
        score += min(0.27, feed_score)
        reasons.append("salient_feed_item")
    action_policy = context.get("action_policy", {})
    if isinstance(action_policy, Mapping) and action_policy.get(
        "public_action_opportunity", False
    ):
        score += 0.07
        reasons.append("public_action_opportunity")
    opinion = abs(float(context.get("modeled_opinion", 0.0) or 0.0))
    if opinion < 0.22:
        score += 0.06
        reasons.append("persuadable_resident")
    persona = context.get("deep_synthetic_persona", {})
    behavioral = (
        persona.get("behavioral_parameters", {})
        if isinstance(persona, Mapping)
        else {}
    )
    if isinstance(behavioral, Mapping) and float(
        behavioral.get("confidence", 1.0) or 0.0
    ) < 0.5:
        score += 0.05
        reasons.append("low_confidence")
    return {
        "score": max(0.0, min(1.0, score)),
        "reasons": reasons or ["routine_context"],
    }


def select_rotating_delegates(
    delegate_ids: Sequence[str],
    *,
    fraction: float,
    seed: int,
    round_number: int,
    limit: int | None = None,
) -> list[str]:
    if not delegate_ids:
        return []
    fraction = max(0.0, min(1.0, float(fraction)))
    count = max(1, int(math.ceil(len(delegate_ids) * fraction)))
    if limit is not None:
        count = min(count, max(0, int(limit)))
    ranked = sorted(
        (str(value) for value in delegate_ids),
        key=lambda agent_id: hashlib.sha256(
            f"{seed}|{round_number}|delegate-budget|{agent_id}".encode("utf-8")
        ).hexdigest(),
    )
    return ranked[:count]


def high_fidelity_delegate_ids(
    scored: Sequence[tuple[str, float]],
    *,
    base_fraction: float,
    importance_threshold: float,
    maximum_fraction: float,
) -> set[str]:
    if not scored:
        return set()
    ranked = sorted(scored, key=lambda row: (-float(row[1]), str(row[0])))
    base_count = max(1, int(math.ceil(len(ranked) * max(0.0, base_fraction))))
    threshold_count = sum(
        float(score) >= float(importance_threshold) for _agent_id, score in ranked
    )
    maximum_count = max(
        base_count,
        int(math.ceil(len(ranked) * max(0.0, min(1.0, maximum_fraction)))),
    )
    count = min(len(ranked), maximum_count, max(base_count, threshold_count))
    return {agent_id for agent_id, _score in ranked[:count]}


class ExactDecisionCache:
    """Persistent cache for context-identical synthetic resident tool decisions."""

    schema = "swarmlab-exact-llm-decision-cache-v1"

    def __init__(self, config: Mapping[str, Any] | None = None):
        value = dict(config or {})
        self.enabled = bool(value.get("enabled", False))
        self.read_enabled = bool(value.get("read", True))
        self.write_enabled = bool(value.get("write", True))
        self.namespace = str(value.get("namespace", "resident-cognition-v2"))
        self.directory = Path(
            str(value.get("directory", "runs/llm-response-cache"))
        ).expanduser()
        self.max_entries = max(1, int(value.get("max_entries", 5000)))
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.errors = 0
        self._lock = threading.Lock()
        try:
            self._entry_count = (
                sum(1 for _path in self.directory.glob("*/*.json"))
                if self.enabled and self.directory.is_dir()
                else 0
            )
        except OSError:
            self._entry_count = 0

    @staticmethod
    def _stimulus_signature(stimulus: Mapping[str, Any] | None) -> Any:
        if not stimulus:
            return None
        row = {key: deepcopy(value) for key, value in stimulus.items() if key != "path"}
        raw_path = stimulus.get("path")
        if raw_path:
            try:
                stat = Path(str(raw_path)).stat()
                row["file_signature"] = {
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            except OSError:
                row["file_signature"] = "unavailable"
        return row

    def key(
        self,
        *,
        model: str,
        context: Mapping[str, Any],
        final_vote: bool,
        stimulus: Mapping[str, Any] | None,
    ) -> str:
        payload = {
            "schema": self.schema,
            "namespace": self.namespace,
            "model": model,
            "final_vote": bool(final_vote),
            "context": context,
            "stimulus": self._stimulus_signature(stimulus),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def lookup(self, key: str) -> dict[str, Any] | None:
        if not self.enabled or not self.read_enabled:
            return None
        path = self.directory / key[:2] / f"{key}.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(value, Mapping)
                and value.get("schema") == self.schema
                and value.get("key") == key
                and isinstance(value.get("arguments"), Mapping)
                and value.get("tool")
            ):
                with self._lock:
                    self.hits += 1
                return deepcopy(dict(value))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            with self._lock:
                self.errors += 1
        with self._lock:
            self.misses += 1
        return None

    def store(
        self,
        key: str,
        *,
        model: str,
        tool: str,
        arguments: Mapping[str, Any],
    ) -> None:
        if not self.enabled or not self.write_enabled:
            return
        path = self.directory / key[:2] / f"{key}.json"
        value = {
            "schema": self.schema,
            "key": key,
            "model": model,
            "tool": str(tool),
            "arguments": deepcopy(dict(arguments)),
        }
        reserved = False
        try:
            is_new = not path.exists()
            with self._lock:
                if is_new and self._entry_count >= self.max_entries:
                    return
                if is_new:
                    self._entry_count += 1
                    reserved = True
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            temporary.write_text(
                json.dumps(value, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
            with self._lock:
                self.writes += 1
        except OSError:
            with self._lock:
                self.errors += 1
                if reserved:
                    self._entry_count = max(0, self._entry_count - 1)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": "exact_context_only",
            "directory": str(self.directory),
            "namespace": self.namespace,
            "max_entries": self.max_entries,
            "entry_count": self._entry_count,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "errors": self.errors,
        }
