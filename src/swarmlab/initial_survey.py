from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .provider_diagnostics import transport_error_message

from .race import locale_context, race_context


SURVEY_SCHEMA = "swarmlab-initial-persona-survey-v1"
PROMPT_VERSION = "balanced-persona-candidate-evaluation-v2"


def _json_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _clean_persona(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Remove model outputs and expansion weights from a survey respondent."""

    value = deepcopy(dict(profile))
    for key in (
        "assigned_agent_ids",
        "linked_agent_id",
        "agent_count",
        "modeled_share",
        "represented_population",
        "portrait_url",
    ):
        value.pop(key, None)
    behavioral = value.get("behavioral_parameters")
    if isinstance(behavioral, dict):
        for key in (
            "initial_opinion",
            "current_opinion",
            "confidence",
            "initialization_source",
        ):
            behavioral.pop(key, None)
    return value


def _survey_tool(candidate_ids: list[str]) -> dict[str, Any]:
    assessment = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "candidate": {"type": "string", "enum": candidate_ids},
            "fit_score": {"type": "number", "minimum": -1, "maximum": 1},
            "positive": {"type": "string", "maxLength": 240},
            "concern": {"type": "string", "maxLength": 240},
            "salient_package_ids": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 6,
            },
        },
        "required": [
            "candidate",
            "fit_score",
            "positive",
            "concern",
            "salient_package_ids",
        ],
    }
    return {
        "type": "function",
        "function": {
            "name": "record_initial_persona_survey",
            "description": (
                "Record this fictional resident's independent pre-simulation "
                "candidate evaluation and participation likelihood."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "preferred_candidate": {
                        "type": "string",
                        "enum": [*candidate_ids, "undecided"],
                    },
                    "preference_strength": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": "Strength toward the selected candidate; zero if undecided.",
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "turnout_likelihood": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                    "primary_reason": {"type": "string", "maxLength": 320},
                    "secondary_reason": {"type": "string", "maxLength": 320},
                    "participation_reason": {"type": "string", "maxLength": 240},
                    "candidate_assessments": {
                        "type": "array",
                        "items": assessment,
                        "minItems": len(candidate_ids),
                        "maxItems": len(candidate_ids),
                    },
                },
                "required": [
                    "preferred_candidate",
                    "preference_strength",
                    "confidence",
                    "turnout_likelihood",
                    "primary_reason",
                    "secondary_reason",
                    "participation_reason",
                    "candidate_assessments",
                ],
            },
        },
    }


def _validate_response(
    raw: Mapping[str, Any], candidate_ids: list[str]
) -> dict[str, Any]:
    preferred = str(raw.get("preferred_candidate", ""))
    if preferred not in {*candidate_ids, "undecided"}:
        raise ValueError("initial survey returned an invalid preferred_candidate")

    def probability(key: str) -> float:
        value = float(raw.get(key, 0.0))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"initial survey {key} must be between 0 and 1")
        return value

    strength = probability("preference_strength")
    confidence = probability("confidence")
    turnout = probability("turnout_likelihood")
    if preferred == "undecided":
        strength = 0.0

    assessments = raw.get("candidate_assessments", [])
    if not isinstance(assessments, list):
        raise ValueError("initial survey candidate_assessments must be a list")
    normalized_assessments: list[dict[str, Any]] = []
    seen: set[str] = set()
    for assessment in assessments:
        if not isinstance(assessment, Mapping):
            continue
        candidate = str(assessment.get("candidate", ""))
        if candidate not in candidate_ids or candidate in seen:
            continue
        score = float(assessment.get("fit_score", 0.0))
        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
            raise ValueError("initial survey fit_score must be between -1 and 1")
        seen.add(candidate)
        normalized_assessments.append(
            {
                "candidate": candidate,
                "fit_score": score,
                "positive": str(assessment.get("positive", ""))[:240],
                "concern": str(assessment.get("concern", ""))[:240],
                "salient_package_ids": [
                    str(value)[:120]
                    for value in assessment.get("salient_package_ids", [])
                ][:6],
            }
        )
    if seen != set(candidate_ids):
        raise ValueError("initial survey must assess every configured candidate once")
    primary = str(raw.get("primary_reason", "")).strip()[:320]
    if not primary:
        raise ValueError("initial survey primary_reason cannot be empty")
    return {
        "preferred_candidate": preferred,
        "preference_strength": strength,
        "confidence": confidence,
        "turnout_likelihood": turnout,
        "primary_reason": primary,
        "secondary_reason": str(raw.get("secondary_reason", "")).strip()[:320],
        "participation_reason": str(raw.get("participation_reason", "")).strip()[:240],
        "candidate_assessments": normalized_assessments,
    }


class InitialPersonaSurvey:
    """Blocking, exact-context-cached survey of every representative persona."""

    def __init__(
        self,
        scenario: Mapping[str, Any],
        *,
        project_root: Path,
    ):
        self.scenario = deepcopy(dict(scenario))
        raw = scenario.get("initial_persona_survey", {})
        self.config = dict(raw) if isinstance(raw, Mapping) else {}
        self.enabled = bool(self.config.get("enabled", False))
        society = scenario.get("llm_society", {})
        society = dict(society) if isinstance(society, Mapping) else {}
        self.model = str(self.config.get("model", "gpt-5-nano"))
        self.fallback_model = str(
            self.config.get("fallback_model", society.get("model", ""))
        ).strip()
        self.base_url = str(
            os.environ.get(
                "SWARMLAB_LITELLM_BASE_URL",
                self.config.get(
                    "base_url",
                    society.get("base_url", "http://messi.eecs.umich.edu:8080/v1"),
                ),
            )
        ).rstrip("/")
        self.api_key_env = str(
            self.config.get("api_key_env", society.get("api_key_env", "LITELLM_API_KEY"))
        )
        self.timeout = max(10, min(600, int(self.config.get("timeout_seconds", 120))))
        self.max_tokens = max(250, min(8192, int(self.config.get("max_tokens", 8192))))
        self.max_attempts = max(1, min(4, int(self.config.get("max_attempts", 2))))
        self.concurrency = max(1, min(16, int(self.config.get("concurrency", 8))))
        raw_cache = Path(
            str(self.config.get("cache_directory", "runs/initial-persona-survey-cache"))
        ).expanduser()
        self.cache_directory = (
            raw_cache if raw_cache.is_absolute() else project_root / raw_cache
        )
        self.namespace = str(self.config.get("cache_namespace", "persona-survey-v1"))
        self.race = race_context(scenario)
        self.candidate_ids = [str(value) for value in self.race["candidate_ids"]]
        briefs = scenario.get("candidate_briefs", {})
        self.candidate_briefs = dict(briefs) if isinstance(briefs, Mapping) else {}
        self._write_lock = threading.Lock()

    def _input(self, persona_id: str, profile: Mapping[str, Any]) -> dict[str, Any]:
        ordered_ids = list(self.candidate_ids)
        order_hash = hashlib.sha256(
            f"{self.namespace}|{persona_id}|candidate-order".encode("utf-8")
        ).digest()
        if order_hash[0] % 2:
            ordered_ids.reverse()
        evidence = [
            deepcopy(self.candidate_briefs[candidate_id])
            for candidate_id in ordered_ids
            if candidate_id in self.candidate_briefs
        ]
        incumbency = self.scenario.get("incumbency", {})
        incumbency = incumbency if isinstance(incumbency, Mapping) else {}
        return {
            "survey_universe": "one fictional weighted resident archetype",
            "jurisdiction": self.race.get("jurisdiction"),
            "election_date": self.race.get("election_date"),
            "locale_context": locale_context(self.scenario),
            "persona": _clean_persona(profile),
            "candidate_evidence": evidence,
            "incumbency_facts": {
                "incumbent_candidate": incumbency.get("incumbent_candidate"),
                "years_in_office": incumbency.get("years_in_office"),
            },
        }

    def _cache_key(self, persona_id: str, survey_input: Mapping[str, Any]) -> str:
        return _json_hash(
            {
                "schema": SURVEY_SCHEMA,
                "prompt_version": PROMPT_VERSION,
                "namespace": self.namespace,
                "model": self.model,
                "fallback_model": self.fallback_model,
                "persona_id": persona_id,
                "input": survey_input,
            }
        )

    def _cache_path(self, key: str) -> Path:
        return self.cache_directory / key[:2] / f"{key}.json"

    def _load_cache(
        self,
        key: str,
        *,
        persona_id: str,
        survey_input: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        try:
            value = json.loads(self._cache_path(key).read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        if (
            isinstance(value, Mapping)
            and value.get("schema") == SURVEY_SCHEMA
            and value.get("key") == key
            and value.get("persona_id") == persona_id
            and value.get("prompt_version") == PROMPT_VERSION
            and value.get("input_hash") == _json_hash(survey_input)
            and str(value.get("model", ""))
            in {self.model, self.fallback_model}
            and isinstance(value.get("response"), Mapping)
        ):
            try:
                _validate_response(value["response"], self.candidate_ids)
            except (TypeError, ValueError):
                return None
            return deepcopy(dict(value))
        return None

    def audit_cache(
        self, profiles: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Report exact-context reuse separately from unrelated cache entries."""

        expected: dict[str, tuple[str, dict[str, Any]]] = {}
        for persona_id, profile in profiles.items():
            survey_input = self._input(str(persona_id), profile)
            expected[str(persona_id)] = (
                self._cache_key(str(persona_id), survey_input),
                survey_input,
            )
        exact_personas: list[str] = []
        structurally_exact_personas: list[str] = []
        ineligible_model_personas: list[str] = []
        require_primary = bool(self.config.get("require_primary_model", False))
        for persona_id, (key, survey_input) in expected.items():
            cached = self._load_cache(
                key,
                persona_id=persona_id,
                survey_input=survey_input,
            )
            if cached is not None:
                structurally_exact_personas.append(persona_id)
            if cached is not None and (
                not require_primary or str(cached.get("model")) == self.model
            ):
                exact_personas.append(persona_id)
            elif cached is not None:
                ineligible_model_personas.append(persona_id)

        total_entries = 0
        invalid_entries = 0
        if self.cache_directory.is_dir():
            for path in self.cache_directory.glob("*/*.json"):
                total_entries += 1
                try:
                    value = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    invalid_entries += 1
                    continue
                if not isinstance(value, Mapping) or value.get("schema") != SURVEY_SCHEMA:
                    invalid_entries += 1
        exact_set = set(exact_personas)
        return {
            "schema": "swarmlab-initial-survey-cache-audit-v1",
            "cache_directory": str(self.cache_directory),
            "prompt_version": PROMPT_VERSION,
            "namespace": self.namespace,
            "expected_contexts": len(expected),
            "exact_context_hits": len(exact_personas),
            "structurally_exact_contexts": len(structurally_exact_personas),
            "require_primary_model": require_primary,
            "ineligible_model_hits": len(ineligible_model_personas),
            "ineligible_model_persona_ids": sorted(ineligible_model_personas),
            "missing_contexts": len(expected) - len(exact_personas),
            "exact_persona_ids": sorted(exact_set),
            "missing_persona_ids": sorted(set(expected) - exact_set),
            "total_entries": total_entries,
            "invalid_entries": invalid_entries,
            "other_or_obsolete_entries": max(
                0, total_entries - invalid_entries - len(exact_personas)
            ),
            "reuse_rule": (
                "exact prompt version + namespace + model route + locale + persona "
                "+ both candidate briefs + incumbency facts"
            ),
        }

    def _store_cache(self, key: str, value: Mapping[str, Any]) -> None:
        path = self._cache_path(key)
        payload = {"schema": SURVEY_SCHEMA, "key": key, **deepcopy(dict(value))}
        with self._write_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)

    def _request(self, model: str, survey_input: Mapping[str, Any]) -> dict[str, Any]:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"set {self.api_key_env} or pre-populate the initial persona survey cache"
            )
        candidate_labels = ", ".join(
            f"{candidate_id}={self.race['candidate_by_id'][candidate_id].get('name', candidate_id)}"
            for candidate_id in self.candidate_ids
        )
        system = (
            "Conduct an independent pre-simulation survey for one fictional resident. "
            f"The configured candidates are {candidate_labels}. Evaluate both candidates "
            "from the supplied resident's complete life context and the same structured "
            "candidate evidence. Do not target, reproduce, or guess an aggregate poll result. "
            "Do not infer politics from race, ethnicity, sex, language, or age stereotypes. "
            "Use demographics only where the supplied life circumstances make them concretely "
            "relevant. Incumbency can matter to this resident as experience, accountability, "
            "continuity, or desire for change, but it is not automatically positive or negative. "
            "Do not impose a shared confidence, skepticism, civility, emotional tone, or degree "
            "of uncertainty across residents. Let this specific persona be decisive, conflicted, "
            "indifferent, enthusiastic, or undecided as their own context warrants. Assess every "
            "candidate before selecting the required tool exactly once."
        )
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(
                        survey_input,
                        sort_keys=False,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                },
            ],
            "tools": [_survey_tool(self.candidate_ids)],
            "tool_choice": "required",
            "max_completion_tokens": self.max_tokens,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(
                f"initial persona survey request failed with HTTP {error.code}: {detail}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                transport_error_message("initial persona survey request", error)
            ) from error
        try:
            call = payload["choices"][0]["message"]["tool_calls"][0]["function"]
            if str(call["name"]) != "record_initial_persona_survey":
                raise KeyError("unexpected tool")
            raw_arguments = call.get("arguments", "{}")
            arguments = (
                json.loads(raw_arguments)
                if isinstance(raw_arguments, str)
                else raw_arguments
            )
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "initial persona survey response lacked the required structured tool call"
            ) from error
        if not isinstance(arguments, Mapping):
            raise RuntimeError("initial persona survey tool arguments must be an object")
        return _validate_response(arguments, self.candidate_ids)

    def _survey_one(
        self,
        persona_id: str,
        profile: Mapping[str, Any],
        *,
        require_model: str | None = None,
    ) -> dict[str, Any]:
        survey_input = self._input(persona_id, profile)
        key = self._cache_key(persona_id, survey_input)
        cached = self._load_cache(
            key,
            persona_id=persona_id,
            survey_input=survey_input,
        )
        if cached is not None and (
            require_model is None or str(cached.get("model")) == require_model
        ):
            return {
                "persona_id": persona_id,
                "response": _validate_response(cached["response"], self.candidate_ids),
                "model": str(cached.get("model", self.model)),
                "cache_key": key,
                "cache_hit": True,
                "attempts": 0,
                "provider_errors": list(cached.get("provider_errors", [])),
            }
        models = [self.model]
        if (
            require_model is None
            and self.fallback_model
            and self.fallback_model not in models
        ):
            models.append(self.fallback_model)
        errors: list[str] = []
        attempts = 0
        for model in models:
            for attempt in range(1, self.max_attempts + 1):
                attempts += 1
                try:
                    response = self._request(model, survey_input)
                    self._store_cache(
                        key,
                        {
                            "persona_id": persona_id,
                            "model": model,
                            "prompt_version": PROMPT_VERSION,
                            "namespace": self.namespace,
                            "input_hash": _json_hash(survey_input),
                            "response": response,
                            "provider_errors": list(errors),
                        },
                    )
                    return {
                        "persona_id": persona_id,
                        "response": response,
                        "model": model,
                        "cache_key": key,
                        "cache_hit": False,
                        "attempts": attempts,
                        "provider_errors": list(errors),
                    }
                except Exception as error:  # bounded provider/format retry
                    errors.append(f"{model} attempt {attempt}: {type(error).__name__}: {error}")
                    if attempt < self.max_attempts:
                        time.sleep(min(2.0, 0.2 * (2 ** (attempt - 1))))
        raise RuntimeError("; ".join(errors)[-2400:])

    def run(
        self,
        simulation: Any,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "status": "disabled"}
        if set(self.candidate_briefs) != set(self.candidate_ids):
            raise ValueError(
                "initial persona survey requires a complete candidate_briefs entry "
                "for every race candidate"
            )
        profiles: dict[str, Mapping[str, Any]] = {}
        for agent_id, persona_id in simulation.agent_persona_ids.items():
            profile = simulation.agent_personas.get(agent_id, {})
            if isinstance(profile, Mapping):
                profiles.setdefault(str(persona_id), profile)
        expected = len(profiles)
        if not expected:
            raise ValueError("initial persona survey found no assigned personas")
        cache_audit_before = self.audit_cache(profiles)
        completed = 0
        hits = 0
        results: dict[str, dict[str, Any]] = {}
        failures: dict[str, str] = {}

        def report(status: str) -> None:
            if on_progress:
                on_progress(
                    {
                        "enabled": True,
                        "status": status,
                        "model": self.model,
                        "fallback_model": self.fallback_model or None,
                        "required_personas": expected,
                        "completed_personas": completed,
                        "pending_personas": expected - completed,
                        "cache_hits": hits,
                        "cache_audit_before": deepcopy(cache_audit_before),
                        "failures": len(failures),
                    }
                )

        report("surveying")
        ordered_profile_ids = sorted(profiles)
        require_primary = bool(self.config.get("require_primary_model", False))
        required_model = self.model if require_primary else None
        preflight_id = ordered_profile_ids[0]
        try:
            preflight_result = self._survey_one(
                preflight_id,
                profiles[preflight_id],
                require_model=required_model,
            )
            if require_primary and str(preflight_result.get("model")) != self.model:
                errors = "; ".join(preflight_result.get("provider_errors", []))
                raise RuntimeError(
                    f"primary model {self.model} did not produce the initial survey "
                    f"canary; fallback {preflight_result.get('model')} answered instead"
                    + (f"; primary errors: {errors}" if errors else "")
                )
            results[preflight_id] = preflight_result
            completed = 1
            hits = int(bool(preflight_result.get("cache_hit")))
            report("surveying")
        except Exception as error:
            failures[preflight_id] = f"{type(error).__name__}: {error}"
            completed = 1
            report("failed")
            raise RuntimeError(
                "initial persona survey provider canary failed before fan-out; "
                f"{preflight_id}: {failures[preflight_id]}"
            ) from error

        remaining_profile_ids = ordered_profile_ids[1:]
        with ThreadPoolExecutor(
            max_workers=min(self.concurrency, max(1, len(remaining_profile_ids)))
        ) as executor:
            futures = {
                executor.submit(
                    self._survey_one,
                    persona_id,
                    profiles[persona_id],
                    require_model=required_model,
                ): persona_id
                for persona_id in remaining_profile_ids
            }
            for future in as_completed(futures):
                persona_id = futures[future]
                try:
                    result = future.result()
                    results[persona_id] = result
                    hits += int(bool(result.get("cache_hit")))
                except Exception as error:
                    failures[persona_id] = f"{type(error).__name__}: {error}"
                completed += 1
                report("surveying")
        if failures:
            first_id = sorted(failures)[0]
            report("failed")
            raise RuntimeError(
                f"initial persona survey failed for {len(failures)}/{expected} personas; "
                f"{first_id}: {failures[first_id]}"
            )
        report("applying")
        ordered_results = [results[key] for key in sorted(results)]
        model_counts: dict[str, int] = {}
        preference_counts = {candidate_id: 0 for candidate_id in self.candidate_ids}
        preference_counts["undecided"] = 0
        reason_fingerprints: dict[str, int] = {}
        for row in ordered_results:
            model = str(row.get("model", "unknown"))
            model_counts[model] = model_counts.get(model, 0) + 1
            response = row["response"]
            preferred = str(response.get("preferred_candidate", "undecided"))
            preference_counts[preferred] = preference_counts.get(preferred, 0) + 1
            reason_key = _json_hash(
                {
                    "primary": response.get("primary_reason", ""),
                    "secondary": response.get("secondary_reason", ""),
                    "participation": response.get("participation_reason", ""),
                }
            )
            reason_fingerprints[reason_key] = reason_fingerprints.get(reason_key, 0) + 1
        fallback_responses = sum(
            str(row.get("model", "")) != self.model for row in ordered_results
        )
        mean_turnout = sum(
            float(row["response"].get("turnout_likelihood", 0.0))
            for row in ordered_results
        ) / expected
        mean_confidence = sum(
            float(row["response"].get("confidence", 0.0))
            for row in ordered_results
        ) / expected
        duplicate_response_sets = sum(
            count - 1 for count in reason_fingerprints.values() if count > 1
        )
        evidence_stats = {
            candidate_id: {
                "packages": len(
                    self.candidate_briefs.get(candidate_id, {}).get("packages", [])
                ),
                "ideas": sum(
                    len(package.get("ideas", []))
                    for package in self.candidate_briefs.get(
                        candidate_id, {}
                    ).get("packages", [])
                    if isinstance(package, Mapping)
                ),
                "serialized_characters": len(
                    json.dumps(
                        self.candidate_briefs.get(candidate_id, {}),
                        ensure_ascii=False,
                    )
                ),
            }
            for candidate_id in self.candidate_ids
        }
        quality_warnings: list[str] = []
        if fallback_responses:
            quality_warnings.append(
                f"{fallback_responses}/{expected} persona responses used the fallback model; "
                "the primary model route did not produce a valid response."
            )
        if preference_counts.get("undecided", 0) == 0:
            quality_warnings.append(
                "No representative persona selected undecided; inspect confidence and "
                "preference strength before treating selections as firm support."
            )
        if mean_turnout > 0.7:
            quality_warnings.append(
                "Mean self-reported turnout likelihood exceeds 70%; the simulation blends "
                "this with its calibrated local-election turnout model rather than using it directly."
            )
        character_counts = [
            int(row["serialized_characters"]) for row in evidence_stats.values()
        ]
        if character_counts and min(character_counts) > 0:
            evidence_ratio = max(character_counts) / min(character_counts)
            if evidence_ratio > 1.2:
                quality_warnings.append(
                    "Candidate briefing lengths differ by more than 20%; each response still "
                    "assesses every candidate, but content-volume balance should be reviewed."
                )

        metadata = {
            "enabled": True,
            "status": "complete",
            "schema": SURVEY_SCHEMA,
            "prompt_version": PROMPT_VERSION,
            "model": self.model,
            "fallback_model": self.fallback_model or None,
            "required_personas": expected,
            "completed_personas": completed,
            "cache_hits": hits,
            "provider_calls": sum(int(row.get("attempts", 0)) for row in results.values()),
            "cache_directory": str(self.cache_directory),
            "candidate_brief_hash": _json_hash(self.candidate_briefs),
            "candidate_evidence_stats": evidence_stats,
            "cache_audit_before": cache_audit_before,
            "cache_audit_after": self.audit_cache(profiles),
            "quality_audit": {
                "model_counts": model_counts,
                "fallback_responses": fallback_responses,
                "fallback_rate": fallback_responses / expected,
                "unweighted_preference_counts": preference_counts,
                "mean_confidence": mean_confidence,
                "mean_stated_turnout_likelihood": mean_turnout,
                "duplicate_reason_sets": duplicate_response_sets,
                "warnings": quality_warnings,
            },
            "results": ordered_results,
        }
        simulation.apply_initial_persona_survey(metadata)
        report("complete")
        return metadata


def run_initial_persona_survey(
    simulation: Any,
    scenario: Mapping[str, Any],
    *,
    project_root: Path,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    return InitialPersonaSurvey(scenario, project_root=project_root).run(
        simulation, on_progress=on_progress
    )
