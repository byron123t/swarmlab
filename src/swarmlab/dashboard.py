from __future__ import annotations

import gzip
import hashlib
import json
import mimetypes
import shutil
import threading
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .demographics import build_demographic_audit
from .ingest import LiteLLMTextAdapter, LiteLLMVisionAdapter, TextIngest, VisionIngest
from .event_semantics import resolve_event_semantics
from .initial_survey import run_initial_persona_survey
from .media import GPTImage2Adapter, media_error_details
from .persona_images import (
    attach_cached_persona_portraits,
    load_cached_persona_portraits,
    portrait_configuration,
)
from .personas import persona_live_state, resolve_persona_catalog
from .population import build_population, load_population
from .race import locale_context, race_context
from .simulation import Simulation
from .strategies import expand_strategy_scenario
from .voice import (
    build_persona_voice_profile,
    persona_media_direction,
    select_persona_for_content,
)


class SimulationCancelled(Exception):
    pass


class LiveSimulation:
    def __init__(
        self,
        population_path: Path,
        scenario_path: Path,
        tick_seconds: float,
        project_root: Path,
        llm_api_path: Path | None = None,
        auto_generate_media: bool = False,
        enable_llm_agents: bool = False,
        media_generation_enabled: bool = True,
        enable_persona_images: bool = False,
    ):
        self.population_path = population_path
        self.scenario_path = scenario_path
        # This is only a post-commit presentation hold. Readiness is governed by
        # the operation barrier, never by elapsed wall-clock time.
        self.tick_seconds = max(0.0, tick_seconds)
        self.project_root = project_root
        self.dashboard_root = project_root / "dashboard"
        self.llm_api_path = llm_api_path
        self.auto_generate_media = auto_generate_media
        self.enable_llm_agents = enable_llm_agents
        self.media_generation_enabled = media_generation_enabled
        self.persona_images_requested = enable_persona_images
        self.condition = threading.Condition()
        self.status = "idle"
        self.paused = False
        self.step_budget = 0
        self.cancelled = False
        self.run_id = 0
        self.summary: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.error: str | None = None
        self.logging_error: str | None = None
        self.updated_at: str | None = None
        self.run_started_at: str | None = None
        self.run_log_dir: Path | None = None
        self.scenario = self._load_scenario()
        self.content_persona_profiles = self._load_content_persona_profiles()
        media_config = self.scenario.get("media", {})
        generator_config = (
            media_config.get("generator", {})
            if isinstance(media_config, dict)
            else {}
        )
        self.media_adapter = GPTImage2Adapter(
            project_root, llm_api_path, generator_config
        )
        ingest_config = dict(
            media_config.get("ingest", {}) if isinstance(media_config, dict) else {}
        )
        ingest_config["race_context"] = race_context(self.scenario)
        self.ingest_adapter = LiteLLMVisionAdapter(ingest_config)
        self.text_adapter = LiteLLMTextAdapter(ingest_config)
        self.population_metadata: dict[str, Any] = {}
        self.profile_catalog: dict[str, Any] = {}
        self.profile_state: dict[str, dict[str, Any]] = {}
        self.persona_portraits: dict[str, dict[str, Any]] = {}
        self.persona_portrait_state: dict[str, Any] = {
            "enabled": False,
            "loaded": 0,
            "error": None,
        }
        self._persona_portrait_digest_cache: dict[str, str] = {}
        self.media_items: list[dict[str, Any]] = []
        self.media_artifacts: dict[str, dict[str, Any]] = {}
        self.media_ingests: dict[str, VisionIngest] = {}
        self.media_texts: dict[str, TextIngest] = {}
        self.media_failures: dict[str, dict[str, Any]] = {}
        self.media_cache_path: Path | None = None
        self.media_cache_audit: dict[str, Any] = {}
        preflight_concurrency = (
            int(media_config.get("preflight_concurrency", 3))
            if isinstance(media_config, dict)
            else 3
        )
        self.media_job_semaphore = threading.Semaphore(
            max(1, min(8, preflight_concurrency))
        )
        self.active_simulation: Simulation | None = None
        self.llm_society: Any | None = None
        self.llm_state: dict[str, Any] = {"enabled": False}
        self.round_barrier: dict[str, Any] = {
            "round": 0,
            "status": "idle",
            "phase": "idle",
            "required": {},
            "pending": {},
            "completed": {},
            "failed": {},
        }
        self.evaluation: dict[str, Any] = {"status": "idle"}
        self.custom_event_state: dict[str, Any] = {
            "status": "idle",
            "history": [],
            "error": None,
        }
        self.live_media_state: dict[str, Any] = {
            "status": "idle",
            "history": [],
            "error": None,
        }
        self.replay_snapshot: dict[str, Any] | None = None
        self.replay_profiles: dict[str, Any] | None = None
        self.replay_state: dict[str, Any] = {
            "active": False,
            "run": None,
            "round": None,
            "available_rounds": [],
            "index": None,
        }
        self._load_media_cache()
        self._load_persona_portraits()
        self._reset_media_items()

    def _load_content_persona_profiles(self) -> list[dict[str, Any]]:
        configured = self.scenario.get("persona_catalog")
        value: dict[str, Any] = {}
        try:
            if isinstance(configured, dict):
                value = configured
            elif configured:
                path = Path(str(configured))
                if not path.is_absolute():
                    path = self.scenario_path.parent / path
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    value = loaded
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return []
        return [
            deepcopy(dict(profile))
            for profile in value.get("profiles", [])
            if isinstance(profile, dict) and profile.get("id")
        ]

    def _load_persona_portraits(self) -> None:
        config = portrait_configuration(self.scenario)
        enabled = self.persona_images_requested or bool(
            config.get("load_in_dashboard", False)
        )
        if not enabled:
            self.persona_portraits = {}
            self.persona_portrait_state = {
                "enabled": False,
                "loaded": 0,
                "error": None,
            }
            return
        try:
            portraits = load_cached_persona_portraits(
                scenario_path=self.scenario_path,
                project_root=self.project_root,
            )
            self.persona_portraits = portraits
            self.persona_portrait_state = {
                "enabled": True,
                "loaded": len(portraits),
                "error": (
                    None
                    if portraits
                    else "No matching cached persona portraits; run pregen-persona-images."
                ),
            }
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            self.persona_portraits = {}
            self.persona_portrait_state = {
                "enabled": True,
                "loaded": 0,
                "error": f"{type(error).__name__}: {error}",
            }

    def _load_scenario(self) -> dict[str, Any]:
        with self.scenario_path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError("dashboard scenario must be a JSON object")
        return expand_strategy_scenario(value, self.scenario_path.parent)

    @staticmethod
    def _write_json_atomic(path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _write_json_gzip_atomic(
        path: Path, value: object, *, compresslevel: int = 6
    ) -> None:
        """Write a lossless, directly replayable JSON snapshot without a raw copy."""

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with gzip.open(
            temporary,
            "wt",
            encoding="utf-8",
            compresslevel=max(1, min(9, int(compresslevel))),
        ) as handle:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
        temporary.replace(path)

    @staticmethod
    def _read_json(path: Path) -> Any:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _round_from_trace_path(path: Path) -> int | None:
        name = path.name
        for suffix in (".json.gz", ".json"):
            if name.endswith(suffix):
                value = name.removeprefix("round-")[: -len(suffix)]
                return int(value) if value.isdigit() else None
        return None

    @classmethod
    def _trace_path(cls, run_dir: Path, round_number: int) -> Path:
        compressed = run_dir / "trace" / f"round-{round_number:04d}.json.gz"
        if compressed.is_file():
            return compressed
        return run_dir / "trace" / f"round-{round_number:04d}.json"

    @staticmethod
    def _write_events_atomic(path: Path, events: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        temporary.replace(path)

    @staticmethod
    def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        temporary.replace(path)

    @classmethod
    def _replace_jsonl_round(
        cls, path: Path, round_number: int, rows: list[dict[str, Any]]
    ) -> None:
        existing: list[dict[str, Any]] = []
        if path.is_file():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if int(row.get("trace_round", -1)) != round_number:
                        existing.append(row)
            except (OSError, ValueError, TypeError):
                existing = []
        combined = [*existing, *rows]
        combined.sort(
            key=lambda row: (
                int(row.get("trace_round", 0)),
                str(row.get("id", row.get("trace_file", ""))),
            )
        )
        cls._write_jsonl_atomic(path, combined)

    @staticmethod
    def _file_digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _simulation_trace(self, simulation: Simulation) -> dict[str, Any]:
        """Return a lossless JSON trace of the mutable simulation state."""

        society = self.llm_society
        return {
            "schema": "swarmlab-exhaustive-simulation-trace-v2",
            "round": int(simulation.current_round),
            "completed": bool(simulation.completed),
            "seed": int(simulation.seed),
            "agents": [asdict(agent) for agent in simulation.agents],
            "messages": [asdict(message) for message in simulation.messages],
            "metrics": [asdict(metric) for metric in simulation.metrics],
            "events": deepcopy(simulation.events),
            "current_activities": deepcopy(simulation.current_activities),
            "agent_persona_ids": deepcopy(simulation.agent_persona_ids),
            "resident_instances": deepcopy(simulation.resident_instances),
            "social_graph": deepcopy(simulation.graph_stats),
            "edge_influence": [
                {
                    "viewer_agent_id": key[0],
                    "author_agent_id": key[1],
                    "strength": value,
                }
                for key, value in sorted(simulation.edge_influence.items())
            ],
            "llm_delegate_cohorts": deepcopy(simulation.llm_delegate_cohorts),
            "agent_reasoning_ledger": {
                str(key): deepcopy(list(value))
                for key, value in simulation.agent_reasoning.items()
            },
            "agent_memories": {
                str(key): deepcopy(list(value))
                for key, value in simulation.agent_memories.items()
            },
            "opinion_history": {
                str(key): list(value)
                for key, value in simulation.opinion_history.items()
            },
            "turnout_history": {
                str(key): list(value)
                for key, value in simulation.turnout_history.items()
            },
            "seen": [list(value) for value in sorted(simulation.seen)],
            "dynamic_interventions": deepcopy(
                simulation.dynamic_intervention_history
            ),
            "message_effects": deepcopy(simulation.message_effects),
            "message_exposure_agents": {
                str(key): sorted(value)
                for key, value in simulation.message_exposure_agents.items()
            },
            "message_seen_agents": {
                str(key): sorted(value)
                for key, value in simulation.message_seen_agents.items()
            },
            "root_exposure_agents": {
                str(key): sorted(value)
                for key, value in simulation.root_exposure_agents.items()
            },
            "root_exposure_round_agents": [
                {
                    "root_id": str(key[0]),
                    "round": int(key[1]),
                    "agent_ids": sorted(value),
                }
                for key, value in sorted(
                    simulation.root_exposure_round_agents.items(),
                    key=lambda row: (str(row[0][0]), int(row[0][1])),
                )
            ],
            "agent_root_exposure_count": [
                {
                    "agent_id": key[0],
                    "root_id": key[1],
                    "count": value,
                }
                for key, value in sorted(simulation.agent_root_exposure_count.items())
            ],
            "message_exposure_round_agents": [
                {
                    "message_id": str(key[0]),
                    "round": int(key[1]),
                    "agent_ids": sorted(value),
                }
                for key, value in sorted(
                    simulation.message_exposure_round_agents.items(),
                    key=lambda row: (str(row[0][0]), int(row[0][1])),
                )
            ],
            "message_round_turnout_effects": deepcopy(
                simulation.message_round_turnout_effects
            ),
            "vote_overrides": deepcopy(simulation.vote_overrides),
            "vote_intents": deepcopy(simulation.vote_intents),
            "ballots": deepcopy(simulation.ballots),
            "vote_result": deepcopy(simulation.vote_result),
            "campaign_event_outcomes": deepcopy(simulation.event_outcomes),
            "llm": {
                "snapshot": society.snapshot() if society is not None else None,
                "model_traces": deepcopy(
                    getattr(society, "model_traces", [])
                    if society is not None
                    else []
                ),
            },
        }

    def _persist_exhaustive_trace(
        self,
        *,
        log_dir: Path,
        current_round: int,
        status: str,
    ) -> dict[str, Any] | None:
        simulation = self.active_simulation
        if simulation is None or current_round < 1:
            return None
        dashboard_state = self.snapshot()
        trace = self._simulation_trace(simulation)
        replay_profiles = deepcopy(self.profile_catalog)
        persona_media_rows: list[dict[str, Any]] = []
        portrait_root = (
            self.project_root / "runs/persona-portraits"
        ).resolve()
        replay_media_dir = log_dir / "media"
        for profile in replay_profiles.get("profiles", []):
            if not isinstance(profile, dict):
                continue
            portrait_url = str(profile.get("portrait_url", ""))
            if not portrait_url.startswith("/persona-images/"):
                continue
            source = (
                portrait_root / portrait_url.removeprefix("/persona-images/")
            ).resolve()
            try:
                source.relative_to(portrait_root)
            except ValueError:
                continue
            if not source.is_file() or not source.stat().st_size:
                continue
            replay_media_dir.mkdir(parents=True, exist_ok=True)
            profile_id = str(profile.get("id", "persona"))
            stable_id = hashlib.sha256(profile_id.encode("utf-8")).hexdigest()[:12]
            destination = replay_media_dir / (
                f"persona-{stable_id}{source.suffix.lower()}"
            )
            if (
                source.resolve() != destination.resolve()
                and (
                    not destination.is_file()
                    or destination.stat().st_size != source.stat().st_size
                )
            ):
                shutil.copy2(source, destination)
            digest_key = str(source)
            if digest_key not in self._persona_portrait_digest_cache:
                self._persona_portrait_digest_cache[digest_key] = self._file_digest(
                    source
                )
            profile["portrait_url"] = (
                f"/replay-media/{log_dir.name}/media/{destination.name}"
            )
            persona_media_rows.append(
                {
                    "kind": "persona_portrait",
                    "persona_id": profile_id,
                    "file": str(destination.relative_to(log_dir)),
                    "sha256": self._persona_portrait_digest_cache[digest_key],
                    "bytes": destination.stat().st_size,
                    "synthetic": True,
                }
            )
        recorded_at = datetime.now(timezone.utc).isoformat()
        bundle = {
            "schema": "swarmlab-dashboard-round-trace-v1",
            "recorded_at": recorded_at,
            "status": status,
            "round": current_round,
            "dashboard_state": dashboard_state,
            "profile_catalog": replay_profiles,
            "simulation": trace,
        }
        trace_dir = log_dir / "trace"
        logging_config = self.scenario.get("logging", {})
        logging_config = logging_config if isinstance(logging_config, Mapping) else {}
        trace_compression = str(
            logging_config.get("trace_compression", "gzip")
        ).lower()
        if trace_compression not in {"gzip", "none"}:
            raise ValueError("logging.trace_compression must be gzip or none")
        if trace_compression == "gzip":
            trace_path = trace_dir / f"round-{current_round:04d}.json.gz"
            self._write_json_gzip_atomic(
                trace_path,
                bundle,
                compresslevel=int(logging_config.get("gzip_level", 6)),
            )
            legacy_path = trace_dir / f"round-{current_round:04d}.json"
            if legacy_path.is_file():
                legacy_path.unlink()
        else:
            trace_path = trace_dir / f"round-{current_round:04d}.json"
            self._write_json_atomic(trace_path, bundle)

        self._write_jsonl_atomic(
            log_dir / "agents.jsonl",
            [
                {"trace_round": current_round, **row}
                for row in trace["agents"]
            ],
        )
        self._replace_jsonl_round(
            log_dir / "agent-states.jsonl",
            current_round,
            [
                {"trace_round": current_round, **row}
                for row in trace["agents"]
            ],
        )
        self._write_jsonl_atomic(
            log_dir / "messages.jsonl",
            [
                {"trace_round": current_round, **row}
                for row in trace["messages"]
            ],
        )
        self._write_jsonl_atomic(
            log_dir / "metrics.jsonl",
            [dict(row) for row in trace["metrics"]],
        )
        self._write_jsonl_atomic(
            log_dir / "llm-traces.jsonl",
            [dict(row) for row in trace["llm"]["model_traces"]],
        )
        operator_events = [
            event
            for event in trace["events"]
            if event.get("event")
            in {
                "custom_event_queued",
                "live_media_queued",
                "live_media_failed",
            }
        ]
        self._write_jsonl_atomic(
            log_dir / "operator-events.jsonl", operator_events
        )
        self._write_json_atomic(log_dir / "profiles.json", replay_profiles)
        self._write_json_atomic(
            log_dir / "demographic-audit.json",
            replay_profiles.get("demographic_audit", {}),
        )
        self._write_json_atomic(log_dir / "expanded-scenario.json", self.scenario)
        input_dir = log_dir / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        population_copy = input_dir / ("population" + self.population_path.suffix)
        if self.population_path.is_file():
            shutil.copy2(self.population_path, population_copy)

        media_rows: list[dict[str, Any]] = list(persona_media_rows)
        media_dir = log_dir / "media"
        for media_id, artifact in sorted(self.media_artifacts.items()):
            source = Path(str(artifact.get("path", "")))
            if not source.is_file() or not source.stat().st_size:
                continue
            media_dir.mkdir(parents=True, exist_ok=True)
            destination = media_dir / f"{media_id}{source.suffix.lower()}"
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            media_rows.append(
                {
                    "kind": "generated_media",
                    "media_id": media_id,
                    "file": str(destination.relative_to(log_dir)),
                    "sha256": self._file_digest(destination),
                    "bytes": destination.stat().st_size,
                }
            )
        for candidate in race_context(self.scenario).get("candidates", []):
            raw_image = str(candidate.get("image", "")).strip()
            if not raw_image:
                continue
            if raw_image.startswith("/assets/"):
                source = self.project_root / raw_image.removeprefix("/assets/")
            else:
                source = self.project_root / raw_image.lstrip("/")
            if not source.is_file() or not source.stat().st_size:
                continue
            media_dir.mkdir(parents=True, exist_ok=True)
            candidate_id = str(candidate.get("id", "candidate"))
            destination = media_dir / (
                f"candidate-{candidate_id}{source.suffix.lower()}"
            )
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            media_rows.append(
                {
                    "kind": "candidate_image",
                    "candidate_id": candidate_id,
                    "file": str(destination.relative_to(log_dir)),
                    "sha256": self._file_digest(destination),
                    "bytes": destination.stat().st_size,
                }
            )
        self._write_json_atomic(
            log_dir / "media-manifest.json",
            {
                "schema": "swarmlab-replay-media-manifest-v1",
                "items": media_rows,
            },
        )
        self._replace_jsonl_round(
            log_dir / "round-index.jsonl",
            current_round,
            [
                {
                    "trace_round": current_round,
                    "trace_file": str(trace_path.relative_to(log_dir)),
                    "sha256": self._file_digest(trace_path),
                    "bytes": trace_path.stat().st_size,
                    "agents": len(trace["agents"]),
                    "messages": len(trace["messages"]),
                    "events": len(trace["events"]),
                    "llm_model_traces": len(trace["llm"]["model_traces"]),
                    "recorded_at": recorded_at,
                }
            ],
        )
        available_rounds = sorted(
            {
                round_number
                for path in [
                    *trace_dir.glob("round-*.json"),
                    *trace_dir.glob("round-*.json.gz"),
                ]
                if (round_number := self._round_from_trace_path(path)) is not None
            }
        )
        expected_rounds = list(range(1, current_round + 1))
        missing_rounds = sorted(set(expected_rounds) - set(available_rounds))
        configured_rounds = int(self.scenario.get("rounds", current_round))
        terminal_expected = status == "complete"
        manifest = {
            "schema": "swarmlab-trace-manifest-v1",
            "storage": {
                "trace_compression": trace_compression,
                "gzip_level": (
                    int(logging_config.get("gzip_level", 6))
                    if trace_compression == "gzip"
                    else None
                ),
                "lossless": True,
                "one_complete_snapshot_per_round": True,
            },
            "recorded_at": recorded_at,
            "status": status,
            "current_round": current_round,
            "configured_rounds": configured_rounds,
            "available_rounds": available_rounds,
            "missing_rounds": missing_rounds,
            "complete": (
                not missing_rounds
                and (not terminal_expected or current_round == configured_rounds)
            ),
            "counts": {
                "agents": len(trace["agents"]),
                "messages": len(trace["messages"]),
                "events": len(trace["events"]),
                "metrics": len(trace["metrics"]),
                "llm_model_traces": len(trace["llm"]["model_traces"]),
            },
            "files": {
                "latest_trace": str(trace_path.relative_to(log_dir)),
                "latest_trace_sha256": self._file_digest(trace_path),
                "agents": "agents.jsonl",
                "agent_states": "agent-states.jsonl",
                "messages": "messages.jsonl",
                "metrics": "metrics.jsonl",
                "llm_traces": "llm-traces.jsonl",
                "round_index": "round-index.jsonl",
            },
        }
        self._write_json_atomic(log_dir / "trace-manifest.json", manifest)
        return {
            "trace_file": str(trace_path.relative_to(log_dir)),
            "trace_rounds": len(available_rounds),
            "agents_file": "agents.jsonl",
            "agent_states_file": "agent-states.jsonl",
            "messages_file": "messages.jsonl",
            "metrics_file": "metrics.jsonl",
            "llm_traces_file": "llm-traces.jsonl",
            "operator_events_file": "operator-events.jsonl",
            "profiles_file": "profiles.json",
            "demographic_audit_file": "demographic-audit.json",
            "expanded_scenario_file": "expanded-scenario.json",
            "population_input_file": (
                str(population_copy.relative_to(log_dir))
                if population_copy.is_file()
                else None
            ),
            "media_manifest_file": "media-manifest.json",
            "round_index_file": "round-index.jsonl",
            "trace_manifest_file": "trace-manifest.json",
            "complete": manifest["complete"],
            "missing_rounds": missing_rounds,
            "recorded_at": recorded_at,
        }

    def _persist_run_artifacts(
        self,
        *,
        summary: dict[str, Any] | None,
        events: list[dict[str, Any]],
        status: str,
        error: str | None = None,
    ) -> None:
        if self.run_log_dir is None:
            return
        try:
            log_dir = self.run_log_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            current_round = (
                int(summary["rounds"][-1]["round"])
                if summary and summary.get("rounds")
                else 0
            )
            if summary is not None:
                self._write_json_atomic(log_dir / "summary.json", summary)
                self._write_json_atomic(
                    log_dir / "strategy-impact.json",
                    summary.get("strategy_impact", {}),
                )
                self._write_json_atomic(
                    log_dir / "candidate-message-impact.json",
                    summary.get("candidate_message_impact", {}),
                )
                self._write_json_atomic(
                    log_dir / "memetic-diffusion.json",
                    summary.get("memetic_diffusion", {}),
                )
                self._write_json_atomic(
                    log_dir / "custom-event-reactions.json",
                    summary.get("custom_event_reactions", {}),
                )
                self._write_json_atomic(
                    log_dir / "initial-persona-survey.json",
                    summary.get("initial_persona_survey", {}),
                )
                self._write_json_atomic(
                    log_dir / "evaluation.json",
                    summary.get("evaluation", {}),
                )
                self._write_json_atomic(
                    log_dir / "resident-judge-packet.json",
                    summary.get("evaluation", {}).get(
                        "resident_judge_packet", {}
                    ),
                )
                self._write_jsonl_atomic(
                    log_dir / "agent-reasoning.jsonl",
                    summary.get("agent_reasoning", {}).get("agents", []),
                )
            self._write_events_atomic(log_dir / "events.jsonl", events)
            trace_manifest = self._persist_exhaustive_trace(
                log_dir=log_dir,
                current_round=current_round,
                status=status,
            )
            llm_config = self.scenario.get("llm_society", {})
            llm_config = llm_config if isinstance(llm_config, dict) else {}
            initial_survey_config = self.scenario.get(
                "initial_persona_survey", {}
            )
            initial_survey_config = (
                initial_survey_config
                if isinstance(initial_survey_config, dict)
                else {}
            )
            media_config = self.scenario.get("media", {})
            media_config = media_config if isinstance(media_config, dict) else {}
            generator_config = media_config.get("generator", {})
            generator_config = (
                generator_config if isinstance(generator_config, dict) else {}
            )
            ready_media_ids = [
                str(item.get("id"))
                for item in self.media_items
                if item.get("status") == "ready" and item.get("id")
            ]
            run_record = {
                "schema": "swarmlab-dashboard-run-v2",
                "run_id": self.run_id,
                "status": status,
                "started_at": self.run_started_at,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "current_round": current_round,
                "configured_rounds": int(self.scenario.get("rounds", 0)),
                "scenario": self.scenario.get("name"),
                "scenario_file": str(self.scenario_path),
                "scenario_sha256": self._file_digest(self.scenario_path),
                "base_seed": int(
                    self.scenario.get("base_seed", self.scenario.get("seed", 1))
                ),
                "effective_seed": int(self.scenario.get("seed", 1)),
                "population_seed": int(
                    self.scenario.get("population_seed", self.scenario.get("seed", 1))
                ),
                "effective_run_id": self.scenario.get("effective_run_id"),
                "population_file": str(self.population_path),
                "population_sha256": self._file_digest(self.population_path),
                "llm_agents_enabled": self.enable_llm_agents,
                "llm_model": llm_config.get("model"),
                "initial_persona_survey_enabled": bool(
                    initial_survey_config.get("enabled", False)
                ),
                "initial_persona_survey_model": initial_survey_config.get("model"),
                "image_model": generator_config.get("model"),
                "evaluation_mode": (
                    "luna_multimodal"
                    if self.enable_llm_agents
                    else "rule_layer_only"
                ),
                "media_cache_file": (
                    str(self.media_cache_path) if self.media_cache_path else None
                ),
                "media_assets_configured": len(self.media_items),
                "media_assets_ready": len(ready_media_ids),
                "media_asset_ids_ready": ready_media_ids,
                "persona_portraits_enabled": bool(
                    self.persona_portrait_state.get("enabled")
                ),
                "persona_portraits_loaded": int(
                    self.persona_portrait_state.get("loaded", 0)
                ),
                "custom_events_queued": len(
                    self.custom_event_state.get("history", [])
                ),
                "live_media_queued": len(
                    self.live_media_state.get("history", [])
                ),
                "summary_file": "summary.json" if summary is not None else None,
                "events_file": "events.jsonl",
                "strategy_impact_file": (
                    "strategy-impact.json" if summary is not None else None
                ),
                "candidate_message_impact_file": (
                    "candidate-message-impact.json"
                    if summary is not None
                    else None
                ),
                "memetic_diffusion_file": (
                    "memetic-diffusion.json" if summary is not None else None
                ),
                "custom_event_reactions_file": (
                    "custom-event-reactions.json" if summary is not None else None
                ),
                "initial_persona_survey_file": (
                    "initial-persona-survey.json" if summary is not None else None
                ),
                "evaluation_file": "evaluation.json" if summary is not None else None,
                "resident_judge_packet_file": (
                    "resident-judge-packet.json" if summary is not None else None
                ),
                "agent_reasoning_file": (
                    "agent-reasoning.jsonl" if summary is not None else None
                ),
                "demographic_audit_file": "demographic-audit.json",
                "trace": trace_manifest,
                "error": error,
            }
            self._write_json_atomic(log_dir / "run.json", run_record)
            latest = {
                "schema": "swarmlab-dashboard-run-pointer-v2",
                "run_directory": str(log_dir),
                **run_record,
            }
            self._write_json_atomic(log_dir.parent / "latest.json", latest)
            self.logging_error = None
        except (OSError, TypeError, ValueError) as persistence_error:
            self.logging_error = (
                f"{type(persistence_error).__name__}: {persistence_error}"
            )

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            if self.replay_snapshot is not None:
                value = deepcopy(self.replay_snapshot)
                value["replay"] = deepcopy(self.replay_state)
                return value
            if self.round_barrier.get("phase") == "prebuilding_all_media":
                media_wait_round = int(self.scenario.get("rounds", 1))
            elif self.active_simulation is not None:
                media_wait_round = self.active_simulation.current_round
            elif (self.summary or {}).get("rounds"):
                media_wait_round = int(self.summary["rounds"][-1].get("round", 0))
            else:
                media_wait_round = 0
            return {
                "status": self.status,
                "paused": self.paused,
                "step_budget": self.step_budget,
                "run_id": self.run_id,
                "updated_at": self.updated_at,
                "tick_seconds": self.tick_seconds,
                "round_barrier": deepcopy(self.round_barrier),
                "scenario": {
                    "name": self.scenario.get("name"),
                    "rounds": self.scenario.get("rounds"),
                    "platform": self.scenario.get("platform"),
                    "race": race_context(self.scenario),
                    "locale": locale_context(self.scenario),
                    "timeline": self.scenario.get("timeline", {}),
                    "strategy_manifest": self.scenario.get("strategy_manifest", []),
                    "campaign_events": self.scenario.get("campaign_events", {}),
                    "grounding": {
                        "schema": self.scenario.get("grounding", {}).get("schema"),
                        "as_of": self.scenario.get("grounding", {}).get("as_of"),
                        "sources": self.scenario.get("grounding", {}).get("sources", {}),
                    },
                },
                "summary": deepcopy(self.summary),
                "events": deepcopy(self.events[-80:]),
                "population_model": deepcopy(self.population_metadata),
                "profile_summary": {
                    "count": self.profile_catalog.get("profile_count", 0),
                    "live": deepcopy(self.profile_state),
                    "portraits": deepcopy(self.persona_portrait_state),
                    "demographic_audit": deepcopy(
                        self.profile_catalog.get("demographic_audit", {})
                    ),
                },
                "media": {
                    "auto_generate": self.auto_generate_media,
                    "generation_enabled": self.media_generation_enabled,
                    "adapter_available": self.media_adapter.available()[0],
                    "adapter_unavailable_reason": self.media_adapter.available()[1],
                    "image_backend": self.media_adapter.backend,
                    "image_model": self.media_adapter.model,
                    "image_base_url": (
                        self.media_adapter.base_url
                        if self.media_adapter.backend == "litellm"
                        else None
                    ),
                    "ingest_available": self.ingest_adapter.available()[0],
                    "ingest_model": self.ingest_adapter.model,
                    "ingest_base_url": self.ingest_adapter.base_url,
                    "pipeline_waiting": self._media_pipeline_pending(media_wait_round),
                    "cache_audit": deepcopy(self.media_cache_audit),
                    "cache_complete": bool(self.media_items)
                    and all(
                        item.get("status") == "ready"
                        for item in self.media_items
                    ),
                    "items": deepcopy(self.media_items),
                },
                "llm_society": deepcopy(self.llm_state),
                "evaluation": deepcopy(self.evaluation),
                "custom_event": deepcopy(self.custom_event_state),
                "live_media": deepcopy(self.live_media_state),
                "run_log": {
                    "directory": str(self.run_log_dir) if self.run_log_dir else None,
                    "logging_error": self.logging_error,
                },
                "replay": deepcopy(self.replay_state),
                "error": self.error,
            }

    def profiles_snapshot(self) -> dict[str, Any]:
        with self.condition:
            if self.replay_profiles is not None:
                value = deepcopy(self.replay_profiles)
                value["live"] = deepcopy(
                    (self.replay_snapshot or {})
                    .get("profile_summary", {})
                    .get("live", {})
                )
                return value
            value = deepcopy(self.profile_catalog)
            value["live"] = deepcopy(self.profile_state)
            return value

    @property
    def recorded_runs_root(self) -> Path:
        return self.project_root / "runs" / "dashboard-runs"

    @staticmethod
    def _trace_rounds(run_dir: Path) -> list[int]:
        rounds: list[int] = []
        trace_dir = run_dir / "trace"
        for path in [*trace_dir.glob("round-*.json"), *trace_dir.glob("round-*.json.gz")]:
            value = LiveSimulation._round_from_trace_path(path)
            if value is not None:
                rounds.append(value)
        return sorted(set(rounds))

    def recorded_runs(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        root = self.recorded_runs_root
        if root.is_dir():
            for run_dir in sorted(
                (path for path in root.iterdir() if path.is_dir()),
                key=lambda path: path.name,
                reverse=True,
            ):
                record_path = run_dir / "run.json"
                if not record_path.is_file():
                    continue
                try:
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError):
                    continue
                rounds = self._trace_rounds(run_dir)
                rows.append(
                    {
                        "id": run_dir.name,
                        "status": record.get("status"),
                        "scenario": record.get("scenario"),
                        "started_at": record.get("started_at"),
                        "updated_at": record.get("updated_at"),
                        "current_round": record.get("current_round", 0),
                        "configured_rounds": record.get("configured_rounds", 0),
                        "llm_agents_enabled": record.get(
                            "llm_agents_enabled", False
                        ),
                        "replayable": bool(rounds),
                        "trace_rounds": rounds,
                        "trace_count": len(rounds),
                    }
                )
        return {
            "schema": "swarmlab-recorded-run-index-v1",
            "runs": rows,
            "active_replay": deepcopy(self.replay_state),
        }

    def _resolve_recorded_run(self, run_id: str) -> Path:
        run_id = str(run_id).strip()
        if not run_id or Path(run_id).name != run_id:
            raise ValueError("Invalid recorded run id.")
        root = self.recorded_runs_root.resolve()
        run_dir = (root / run_id).resolve()
        try:
            run_dir.relative_to(root)
        except ValueError as error:
            raise ValueError("Recorded run must be inside dashboard-runs.") from error
        if not (run_dir / "run.json").is_file():
            raise ValueError("Recorded run does not exist.")
        return run_dir

    @staticmethod
    def _rewrite_replay_media_urls(
        state: dict[str, Any], run_id: str, run_dir: Path
    ) -> None:
        manifest_path = run_dir / "media-manifest.json"
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        urls = {
            str(row.get("media_id")): (
                f"/replay-media/{run_id}/{str(row.get('file', ''))}"
            )
            for row in manifest.get("items", [])
            if isinstance(row, dict) and row.get("media_id") and row.get("file")
        }
        candidate_urls = {
            str(row.get("candidate_id")): (
                f"/replay-media/{run_id}/{str(row.get('file', ''))}"
            )
            for row in manifest.get("items", [])
            if isinstance(row, dict)
            and row.get("kind") == "candidate_image"
            and row.get("candidate_id")
            and row.get("file")
        }
        for candidate in state.get("scenario", {}).get("race", {}).get(
            "candidates", []
        ):
            candidate_id = str(candidate.get("id", ""))
            if candidate_id in candidate_urls:
                candidate["image"] = candidate_urls[candidate_id]
        for item in state.get("media", {}).get("items", []):
            media_id = str(item.get("id", ""))
            if media_id in urls:
                item["url"] = urls[media_id]
        for row in (
            state.get("summary", {}).get("social_feed", {}).get("messages", [])
        ):
            media_id = str(row.get("media_id", ""))
            if media_id.startswith("image:"):
                media_id = media_id.removeprefix("image:")
            if media_id in urls:
                row["media_url"] = urls[media_id]
        history = state.get("live_media", {}).get("history", [])
        for row in history:
            media_id = str(row.get("media_id", ""))
            if media_id in urls:
                row["url"] = urls[media_id]

    def load_recorded_run(
        self, run_id: str, round_number: int | None = None
    ) -> tuple[bool, str]:
        with self.condition:
            if self.active_simulation is not None:
                return False, "Finish the active simulation before loading a replay."
        try:
            run_dir = self._resolve_recorded_run(run_id)
            rounds = self._trace_rounds(run_dir)
            if not rounds:
                return False, "This run predates round-trace logging and is not replayable."
            target = rounds[0] if round_number is None else int(round_number)
            if target not in rounds:
                return False, f"Recorded round {target} is not available."
            trace_path = self._trace_path(run_dir, target)
            bundle = self._read_json(trace_path)
            state = deepcopy(bundle["dashboard_state"])
            profiles = deepcopy(bundle.get("profile_catalog", {}))
            self._rewrite_replay_media_urls(state, run_id, run_dir)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            return False, f"Could not load recorded run: {type(error).__name__}: {error}"
        index = rounds.index(target)
        replay = {
            "active": True,
            "run": run_id,
            "round": target,
            "available_rounds": rounds,
            "index": index,
            "count": len(rounds),
            "has_previous": index > 0,
            "has_next": index < len(rounds) - 1,
            "trace_file": str(trace_path.relative_to(run_dir)),
            "bundle_directory": str(run_dir),
            "read_only": True,
        }
        state["status"] = "replay"
        state["paused"] = True
        state["step_budget"] = 0
        state["round_barrier"] = {
            "round": target,
            "status": "recorded",
            "phase": "recorded_trace",
            "required": {},
            "pending": {},
            "completed": {},
            "failed": {},
        }
        state["replay"] = deepcopy(replay)
        with self.condition:
            self.replay_snapshot = state
            self.replay_profiles = profiles
            self.replay_state = replay
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()
        return True, f"Loaded {run_id} at recorded round {target}."

    def step_recorded_run(self, delta: int) -> tuple[bool, str]:
        with self.condition:
            if not self.replay_state.get("active"):
                return False, "Load a recorded run first."
            rounds = list(self.replay_state.get("available_rounds", []))
            index = int(self.replay_state.get("index", 0))
            target_index = max(0, min(len(rounds) - 1, index + int(delta)))
            if target_index == index:
                return False, "The replay is already at that boundary."
            run_id = str(self.replay_state.get("run", ""))
            target = int(rounds[target_index])
        return self.load_recorded_run(run_id, target)

    def exit_recorded_run(self) -> bool:
        with self.condition:
            if self.replay_snapshot is None:
                return False
            self.replay_snapshot = None
            self.replay_profiles = None
            self.replay_state = {
                "active": False,
                "run": None,
                "round": None,
                "available_rounds": [],
                "index": None,
            }
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()
            return True

    def _media_cache_fingerprint(self) -> str:
        tailoring = self._persona_tailoring_config()
        voice_rows = []
        if tailoring.get("enabled"):
            voice_rows = [
                {
                    "persona_id": profile.get("id"),
                    "modeled_share": profile.get("modeled_share"),
                    "voice": build_persona_voice_profile(profile),
                }
                for profile in self.content_persona_profiles
            ]
        payload = {
            "media": self.scenario.get("media", {}),
            "strategy_manifest": self.scenario.get("strategy_manifest", []),
            "race": race_context(self.scenario),
            "locale": locale_context(self.scenario),
            "persona_content_voices": voice_rows,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _persona_tailoring_config(self) -> dict[str, Any]:
        media = self.scenario.get("media", {})
        raw = media.get("persona_tailoring", {}) if isinstance(media, dict) else {}
        if raw is True:
            raw = {"enabled": True}
        if not isinstance(raw, dict):
            return {
                "enabled": False,
                "mode": "audience_fit",
                "exempt_creative_types": set(),
                "exempt_content_kinds": set(),
            }
        exempt_types = raw.get("exempt_creative_types", [])
        exempt_kinds = raw.get("exempt_content_kinds", [])
        exempt_types = exempt_types if isinstance(exempt_types, list) else []
        exempt_kinds = exempt_kinds if isinstance(exempt_kinds, list) else []
        return {
            "enabled": bool(raw.get("enabled", False)),
            "mode": str(raw.get("mode", "audience_fit")),
            "exempt_creative_types": {
                str(value) for value in exempt_types
            },
            "exempt_content_kinds": {
                str(value) for value in exempt_kinds
            },
        }

    def _resolve_media_spec(
        self,
        raw: dict[str, Any],
        position: int,
        defaults: dict[str, Any],
    ) -> dict[str, Any]:
        media_id = str(raw.get("id", f"media-{position}"))
        item = {
            **defaults,
            **raw,
            "id": media_id,
            "round": int(raw.get("round", 1)),
            "candidate": raw.get("candidate"),
            "caption": str(raw.get("caption", "")),
            "prompt": str(raw.get("prompt", "")),
        }
        config = self._persona_tailoring_config()
        creative_type = str(item.get("creative_type", ""))
        content_kind = str(item.get("content_kind", ""))
        exempt = (
            bool(item.get("event_id"))
            or creative_type in config["exempt_creative_types"]
            or content_kind in config["exempt_content_kinds"]
        )
        explicit_author = str(item.get("author_persona_id", "")).strip()
        explicit_target = str(item.get("target_persona_id", "")).strip()
        selected: dict[str, Any] | None = None
        if explicit_author or explicit_target:
            requested = explicit_author or explicit_target
            selected = next(
                (
                    deepcopy(profile)
                    for profile in self.content_persona_profiles
                    if str(profile.get("id")) == requested
                ),
                None,
            )
            if selected is None:
                raise ValueError(
                    f"media item {media_id!r} references unknown persona {requested!r}"
                )
        elif config["enabled"] and not exempt:
            if not self.content_persona_profiles:
                raise ValueError(
                    "media.persona_tailoring requires a readable persona_catalog"
                )
            selected = select_persona_for_content(
                media_id, self.content_persona_profiles
            )
        if selected:
            mode = "author_voice" if explicit_author else config["mode"]
            voice = build_persona_voice_profile(selected)
            item.update(
                {
                    "author_persona_id": explicit_author or None,
                    "target_persona_id": (
                        explicit_target
                        or (str(selected.get("id")) if not explicit_author else None)
                    ),
                    "persona_voice_id": voice["voice_id"],
                    "persona_voice": voice,
                    "persona_tailoring_mode": mode,
                    "persona_media_direction": persona_media_direction(
                        voice, mode=mode
                    ),
                }
            )
        else:
            item.update(
                {
                    "author_persona_id": None,
                    "target_persona_id": None,
                    "persona_voice_id": None,
                    "persona_voice": None,
                    "persona_tailoring_mode": "event_exempt" if exempt else None,
                    "persona_media_direction": "",
                }
            )
        return item

    @staticmethod
    def _media_spec_fingerprint(spec: dict[str, Any]) -> str:
        relevant = {
            key: spec.get(key)
            for key in (
                "id",
                "candidate",
                "caption",
                "prompt",
                "creative_type",
                "strategy_package",
                "ideas",
                "grounding",
                "size",
                "quality",
                "output_format",
                "author_persona_id",
                "target_persona_id",
                "persona_voice_id",
                "persona_media_direction",
            )
        }
        return hashlib.sha256(
            json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

    def _load_media_cache(self) -> None:
        fingerprint = self._media_cache_fingerprint()
        cache_root = self.media_adapter.output_root / "cache" / fingerprint[:16]
        self.media_cache_path = cache_root / "manifest.json"
        self.media_cache_audit = {
            "current_fingerprint": fingerprint,
            "target_manifest": str(self.media_cache_path),
            "target_manifest_exists": self.media_cache_path.is_file(),
            "scanned_manifests": [],
            "accepted": [],
            "rejected": [],
            "corrupt_manifests": [],
        }
        media_config = self.scenario.get("media", {})
        raw_items = media_config.get("items", []) if isinstance(media_config, dict) else []
        defaults = media_config.get("defaults", {}) if isinstance(media_config, dict) else {}
        defaults = defaults if isinstance(defaults, dict) else {}
        current_specs = {
            str(spec["id"]): spec
            for position, item in enumerate(raw_items)
            if isinstance(item, dict)
            for spec in [self._resolve_media_spec(item, position, defaults)]
        }
        current_ids = set(current_specs)
        manifests: list[Path] = []
        if self.media_cache_path.is_file():
            manifests.append(self.media_cache_path)
        cache_parent = self.media_adapter.output_root / "cache"
        if cache_parent.is_dir():
            older = sorted(
                (
                    path
                    for path in cache_parent.glob("*/manifest.json")
                    if path != self.media_cache_path
                ),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            manifests.extend(older)
        for manifest_path in manifests:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.media_cache_audit["scanned_manifests"].append(
                    {
                        "path": str(manifest_path),
                        "fingerprint": manifest.get("fingerprint"),
                        "current_target": manifest_path == self.media_cache_path,
                    }
                )
                if (
                    manifest_path == self.media_cache_path
                    and manifest.get("fingerprint") != fingerprint
                ):
                    self.media_cache_audit["rejected"].append(
                        {
                            "manifest": str(manifest_path),
                            "media_id": None,
                            "reason": "manifest_fingerprint_mismatch",
                            "expected": fingerprint,
                            "actual": manifest.get("fingerprint"),
                        }
                    )
                    continue
                for media_id, row in manifest.get("items", {}).items():
                    media_id = str(media_id)
                    if media_id not in current_ids or not isinstance(row, dict):
                        continue
                    expected_spec_fingerprint = self._media_spec_fingerprint(
                        current_specs[media_id]
                    )
                    cached_spec_fingerprint = str(
                        row.get("spec_fingerprint", "")
                    )
                    persona_specific = bool(
                        current_specs[media_id].get("persona_voice_id")
                    )
                    if (
                        cached_spec_fingerprint
                        and cached_spec_fingerprint != expected_spec_fingerprint
                    ) or (persona_specific and not cached_spec_fingerprint):
                        self.media_cache_audit["rejected"].append(
                            {
                                "manifest": str(manifest_path),
                                "media_id": media_id,
                                "reason": (
                                    "missing_persona_spec_fingerprint"
                                    if persona_specific and not cached_spec_fingerprint
                                    else "spec_fingerprint_mismatch"
                                ),
                                "expected": expected_spec_fingerprint,
                                "actual": cached_spec_fingerprint or None,
                            }
                        )
                        continue
                    last_failure = row.get("last_failure")
                    if (
                        isinstance(last_failure, dict)
                        and media_id not in self.media_failures
                    ):
                        self.media_failures[media_id] = deepcopy(last_failure)
                    raw_path = row.get("artifact_path")
                    if raw_path and media_id not in self.media_artifacts:
                        artifact_path = Path(str(raw_path))
                        if not artifact_path.is_absolute():
                            artifact_path = self.project_root / artifact_path
                        if artifact_path.is_file() and artifact_path.stat().st_size:
                            relative = artifact_path.relative_to(
                                self.media_adapter.output_root
                            )
                            self.media_artifacts[media_id] = {
                                "path": artifact_path,
                                "url": "/generated-media/" + relative.as_posix(),
                                "reused_from_manifest": str(manifest_path),
                            }
                            self.media_cache_audit["accepted"].append(
                                {
                                    "manifest": str(manifest_path),
                                    "media_id": media_id,
                                    "artifact_path": str(artifact_path),
                                }
                            )
                        else:
                            self.media_cache_audit["rejected"].append(
                                {
                                    "manifest": str(manifest_path),
                                    "media_id": media_id,
                                    "reason": "artifact_missing_or_empty",
                                    "artifact_path": str(artifact_path),
                                }
                            )
                    ingest = row.get("ingest")
                    if isinstance(ingest, dict) and media_id not in self.media_ingests:
                        self.media_ingests[media_id] = VisionIngest(**ingest)
                    generated_text = row.get("generated_text")
                    if (
                        isinstance(generated_text, dict)
                        and media_id not in self.media_texts
                    ):
                        self.media_texts[media_id] = TextIngest(**generated_text)
            except (OSError, ValueError, TypeError, KeyError) as error:
                # One corrupt cache cannot prevent reuse of another exact media ID.
                self.media_cache_audit["corrupt_manifests"].append(
                    {
                        "path": str(manifest_path),
                        "error": f"{type(error).__name__}: {error}"[:700],
                    }
                )
                continue
        self.media_cache_audit["accepted_media_ids"] = sorted(
            self.media_artifacts
        )
        self.media_cache_audit["missing_current_ids"] = sorted(
            current_ids - set(self.media_artifacts)
        )
        self.media_cache_audit["rejection_count"] = len(
            self.media_cache_audit["rejected"]
        )

    def _save_media_cache(self) -> None:
        if self.media_cache_path is None:
            return
        self.media_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.condition:
            item_ids = {
                str(item["id"])
                for item in self.media_items
                if item.get("id") is not None
            }
            rows: dict[str, Any] = {}
            for media_id in sorted(item_ids):
                artifact = self.media_artifacts.get(media_id)
                ingest = self.media_ingests.get(media_id)
                generated_text = self.media_texts.get(media_id)
                last_failure = self.media_failures.get(media_id)
                row: dict[str, Any] = {}
                if artifact:
                    path = Path(artifact["path"])
                    cached_path = self.media_cache_path.parent / (
                        media_id + path.suffix.lower()
                    )
                    if path.resolve() != cached_path.resolve():
                        shutil.copy2(path, cached_path)
                    path = cached_path
                    relative_url = path.relative_to(self.media_adapter.output_root)
                    artifact["path"] = path
                    artifact["url"] = "/generated-media/" + relative_url.as_posix()
                    try:
                        row["artifact_path"] = str(path.relative_to(self.project_root))
                    except ValueError:
                        row["artifact_path"] = str(path)
                if ingest:
                    row["ingest"] = ingest.as_dict()
                if generated_text:
                    row["generated_text"] = generated_text.as_dict()
                if last_failure:
                    row["last_failure"] = deepcopy(last_failure)
                if row:
                    current = next(
                        (
                            item
                            for item in self.media_items
                            if item.get("id") == media_id
                        ),
                        None,
                    )
                    if current:
                        row["spec_fingerprint"] = self._media_spec_fingerprint(
                            current
                        )
                    rows[media_id] = row
            manifest = {
                "fingerprint": self._media_cache_fingerprint(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "cache_complete": bool(self.media_items)
                and all(item.get("status") == "ready" for item in self.media_items),
                "failed_media_ids": sorted(self.media_failures),
                "image_route": {
                    "backend": self.media_adapter.backend,
                    "model": self.media_adapter.model,
                    "base_url": (
                        self.media_adapter.base_url
                        if self.media_adapter.backend == "litellm"
                        else None
                    ),
                    "max_attempts": self.media_adapter.max_attempts,
                },
                "items": rows,
            }
        temporary = self.media_cache_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(self.media_cache_path)

    def _run_bounded_media_job(self, job: Any, *args: Any) -> None:
        with self.media_job_semaphore:
            job(*args)

    def _reset_media_items(self) -> None:
        media = self.scenario.get("media", {})
        if not isinstance(media, dict):
            raise ValueError("media must be an object")
        raw_items = media.get("items", [])
        if not isinstance(raw_items, list):
            raise ValueError("media.items must be a list")
        available, reason = self.media_adapter.available()
        ingest_available, ingest_reason = self.ingest_adapter.available()
        defaults = media.get("defaults", {})
        if not isinstance(defaults, dict):
            raise ValueError("media.defaults must be an object")
        items: list[dict[str, Any]] = []
        for position, raw in enumerate(raw_items):
            if not isinstance(raw, dict):
                raise ValueError(f"media item {position} must be an object")
            resolved = self._resolve_media_spec(raw, position, defaults)
            media_id = str(resolved["id"])
            artifact = self.media_artifacts.get(media_id)
            ingest = self.media_ingests.get(media_id)
            text_variant = self.media_texts.get(media_id)
            previous_failure = self.media_failures.get(media_id)
            unavailable_details = (
                {
                    "type": "MediaConfigurationError",
                    "message": str(reason),
                    "category": "configuration",
                    "attempts": 0,
                    "max_attempts": self.media_adapter.max_attempts,
                    "retryable": False,
                    "retry_exhausted": False,
                    "status_code": None,
                    "endpoint": None,
                    "backend": self.media_adapter.backend,
                    "model": self.media_adapter.model,
                }
                if not artifact and not available
                else None
            )
            item = {
                **resolved,
                "model": "gpt-image-2",
                "synthetic": True,
                "semantic_ingest": (
                    "configured caption at the scheduled round; cached VLM interpretation "
                    "on replay or the next available round"
                ),
                "status": "ready" if artifact else ("pending" if available else "unavailable"),
                "error": None if artifact else reason,
                "error_details": unavailable_details,
                "attempts": 0,
                "last_failure": deepcopy(previous_failure),
                "url": artifact.get("url") if artifact else None,
                "ingest_status": (
                    "ready"
                    if ingest
                    else ("pending" if artifact and ingest_available else "waiting_for_image")
                ),
                "ingest_error": None if ingest or not artifact else ingest_reason,
                "ingest": ingest.as_dict() if ingest else None,
                "ingested_round": "next replay" if ingest else None,
                "text_status": (
                    "ready" if text_variant else ("pending" if ingest_available else "unavailable")
                ),
                "text_error": None if text_variant else ingest_reason,
                "generated_text": text_variant.as_dict() if text_variant else None,
                "text_injected_round": "next replay" if text_variant else None,
            }
            items.append(item)
        self.media_items = items

    def queue_media(self, media_id: str) -> tuple[bool, str]:
        if not self.media_generation_enabled:
            return False, "media generation is offline; run swarmlab pregen-media"
        with self.condition:
            item = next((row for row in self.media_items if row["id"] == media_id), None)
            if item is None:
                return False, "unknown media id"
            if item["status"] == "ready":
                return False, "media is already ready"
            if item["status"] == "generating":
                return False, "media is already generating"
            available, reason = self.media_adapter.available()
            if not available:
                item["status"] = "unavailable"
                item["error"] = reason
                item["error_details"] = {
                    "type": "MediaConfigurationError",
                    "message": str(reason),
                    "category": "configuration",
                    "attempts": 0,
                    "max_attempts": self.media_adapter.max_attempts,
                    "retryable": False,
                    "retry_exhausted": False,
                    "status_code": None,
                    "endpoint": None,
                    "backend": self.media_adapter.backend,
                    "model": self.media_adapter.model,
                }
                return False, str(reason)
            item["status"] = "generating"
            item["error"] = None
            item["error_details"] = None
            item["attempts"] = 0
            run_id = self.run_id
            spec = deepcopy(item)
        thread = threading.Thread(
            target=self._run_bounded_media_job,
            args=(self._generate_media, spec, run_id),
            daemon=True,
            name=f"swarmlab-media-{media_id}",
        )
        thread.start()
        return True, "generation queued"

    def _generate_media(self, spec: dict[str, Any], run_id: int) -> None:
        try:
            generated = self.media_adapter.generate(spec, run_id)
            with self.condition:
                if run_id != self.run_id:
                    return
                self.media_artifacts[str(spec["id"])] = {
                    "path": generated.path,
                    "url": generated.public_url,
                }
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    self.media_failures.pop(str(spec["id"]), None)
                    item["status"] = "ready"
                    item["url"] = generated.public_url
                    item["error"] = None
                    item["error_details"] = None
                    item["attempts"] = generated.attempts
                    item["last_failure"] = None
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
        except Exception as error:
            details = media_error_details(
                error,
                backend=self.media_adapter.backend,
                model=self.media_adapter.model,
                max_attempts=self.media_adapter.max_attempts,
            )
            details.update(
                {
                    "media_id": str(spec.get("id", "")),
                    "creative_type": str(spec.get("creative_type", "")),
                    "target_persona_id": spec.get("target_persona_id"),
                    "prompt_characters": len(
                        self.media_adapter._prompt(spec)
                    ),
                    "occurred_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            with self.condition:
                if run_id != self.run_id:
                    return
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    self.media_failures[str(spec["id"])] = deepcopy(details)
                    item["status"] = "error"
                    item["error"] = str(details["message"])
                    item["error_details"] = deepcopy(details)
                    item["attempts"] = int(details.get("attempts", 1))
                    item["last_failure"] = deepcopy(details)
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()

    def queue_ingest(self, media_id: str) -> tuple[bool, str]:
        if not self.media_generation_enabled:
            return False, "media generation is offline; run swarmlab pregen-media"
        with self.condition:
            item = next((row for row in self.media_items if row["id"] == media_id), None)
            if item is None:
                return False, "unknown media id"
            artifact = self.media_artifacts.get(media_id)
            if artifact is None:
                return False, "generate the image before running vision ingest"
            if item["ingest_status"] == "generating":
                return False, "media ingest is already running"
            available, reason = self.ingest_adapter.available()
            if not available:
                item["ingest_status"] = "unavailable"
                item["ingest_error"] = reason
                return False, str(reason)
            item["ingest_status"] = "generating"
            item["ingest_error"] = None
            spec = deepcopy(item)
            image_path = Path(artifact["path"])
            run_id = self.run_id
        thread = threading.Thread(
            target=self._run_bounded_media_job,
            args=(self._ingest_media, spec, image_path, run_id),
            daemon=True,
            name=f"swarmlab-ingest-{media_id}",
        )
        thread.start()
        return True, "LiteLLM vision ingest queued"

    def _ingest_media(
        self, spec: dict[str, Any], image_path: Path, run_id: int
    ) -> None:
        try:
            ingest = self.ingest_adapter.analyze(image_path, spec)
            semantic_text = ingest.semantic_text() or str(spec.get("caption", ""))
            with self.condition:
                if run_id != self.run_id:
                    return
                self.media_ingests[str(spec["id"])] = ingest
                simulation = self.active_simulation
            target_round = None
            if simulation is not None:
                target_round = simulation.queue_intervention(
                    {
                        "id": f"{spec['id']}-vlm-ingest",
                        "round": int(spec.get("round", 1)),
                        "source": f"litellm:{ingest.model}",
                        "candidate": (
                            ingest.candidate_reference
                            if ingest.candidate_reference
                            in set(self.ingest_adapter.candidate_ids)
                            else spec.get("candidate")
                        ),
                        "text": semantic_text,
                        "stance": ingest.race_stance,
                        "intensity": min(0.22, max(0.04, ingest.intensity * 0.22)),
                        "credibility": 0.52,
                        "reach": 0.24,
                        "media_id": f"image:{spec['id']}",
                        "ingest_model": ingest.model,
                        "strategy_package": spec.get("strategy_package"),
                        "creative_id": spec.get("creative_id"),
                        "creative_type": spec.get("creative_type"),
                        "source_refs": list(spec.get("source_refs", [])),
                        "grounding": deepcopy(spec.get("grounding", [])),
                        "idea_ids": spec.get("idea_ids", []),
                        "ideas": spec.get("ideas", []),
                        "content_kind": "vlm_strategy_ingest",
                        "author_persona_id": spec.get("author_persona_id"),
                        "target_persona_id": spec.get("target_persona_id"),
                        "persona_voice_id": spec.get("persona_voice_id"),
                    }
                )
            with self.condition:
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    item["ingest_status"] = "ready"
                    item["ingest"] = ingest.as_dict()
                    item["ingest_error"] = None
                    item["ingested_round"] = target_round or "next replay"
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                if run_id != self.run_id:
                    return
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    item["ingest_status"] = "error"
                    item["ingest_error"] = f"{type(error).__name__}: {error}"
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()

    def queue_text(self, media_id: str) -> tuple[bool, str]:
        if not self.media_generation_enabled:
            return False, "media generation is offline; run swarmlab pregen-media"
        with self.condition:
            item = next((row for row in self.media_items if row["id"] == media_id), None)
            if item is None:
                return False, "unknown media id"
            if item["text_status"] == "generating":
                return False, "text generation is already running"
            if item["text_status"] == "ready":
                return False, "text variant is already ready"
            available, reason = self.text_adapter.available()
            if not available:
                item["text_status"] = "unavailable"
                item["text_error"] = reason
                return False, str(reason)
            item["text_status"] = "generating"
            item["text_error"] = None
            spec = deepcopy(item)
            run_id = self.run_id
        thread = threading.Thread(
            target=self._run_bounded_media_job,
            args=(self._generate_text, spec, run_id),
            daemon=True,
            name=f"swarmlab-text-{media_id}",
        )
        thread.start()
        return True, "LiteLLM text generation queued"

    def _generate_text(self, spec: dict[str, Any], run_id: int) -> None:
        try:
            generated = self.text_adapter.generate(spec)
            with self.condition:
                if run_id != self.run_id:
                    return
                self.media_texts[str(spec["id"])] = generated
                simulation = self.active_simulation
            target_round = None
            if simulation is not None:
                target_round = simulation.queue_intervention(
                    {
                        "id": f"{spec['id']}-llm-text",
                        "round": int(spec.get("round", 1)),
                        "source": f"litellm-text:{generated.model}",
                        "candidate": spec.get("candidate"),
                        "text": generated.text,
                        "stance": float(spec.get("stance", 0.0)),
                        "intensity": min(0.18, float(spec.get("intensity", 0.14))),
                        "credibility": 0.52,
                        "reach": 0.24,
                        "media_id": f"text:{spec['id']}",
                        "ingest_model": generated.model,
                        "strategy_package": spec.get("strategy_package"),
                        "creative_id": spec.get("creative_id"),
                        "creative_type": spec.get("creative_type"),
                        "source_refs": list(spec.get("source_refs", [])),
                        "grounding": deepcopy(spec.get("grounding", [])),
                        "idea_ids": spec.get("idea_ids", []),
                        "ideas": spec.get("ideas", []),
                        "content_kind": "llm_generated_strategy_text",
                        "author_persona_id": spec.get("author_persona_id"),
                        "target_persona_id": spec.get("target_persona_id"),
                        "persona_voice_id": spec.get("persona_voice_id"),
                    }
                )
            with self.condition:
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    item["text_status"] = "ready"
                    item["generated_text"] = generated.as_dict()
                    item["text_error"] = None
                    item["text_injected_round"] = target_round or "next replay"
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                if run_id != self.run_id:
                    return
                item = next(
                    (row for row in self.media_items if row["id"] == spec["id"]), None
                )
                if item is not None:
                    item["text_status"] = "error"
                    item["text_error"] = f"{type(error).__name__}: {error}"
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()

    def _apply_cached_ingests(
        self,
        scenario: dict[str, Any],
        *,
        include_image: bool = True,
        include_text: bool = True,
        text_as_addition: bool = True,
    ) -> dict[str, Any]:
        value = deepcopy(scenario)
        interventions = value.get("interventions", [])
        if not isinstance(interventions, list):
            return value
        for intervention in interventions:
            if not include_image:
                continue
            intervention_id = str(intervention.get("id", ""))
            media_id = intervention_id
            matched_item: dict[str, Any] | None = None
            for item in self.media_items:
                if str(item.get("intervention_id", "")) == intervention_id:
                    media_id = str(item["id"])
                    matched_item = item
                    break
            ingest = self.media_ingests.get(media_id)
            if ingest is None:
                continue
            semantic_text = ingest.semantic_text()
            if semantic_text:
                intervention["text"] = semantic_text
            intervention["stance"] = ingest.race_stance
            intervention["intensity"] = min(
                0.22, max(0.04, ingest.intensity * 0.22)
            )
            intervention["source"] = f"litellm-cached:{ingest.model}"
            intervention["ingest_model"] = ingest.model
            intervention["media_id"] = f"image:{media_id}"
            intervention["content_kind"] = "vlm_strategy_ingest"
            if matched_item:
                intervention["author_persona_id"] = matched_item.get(
                    "author_persona_id"
                )
                intervention["target_persona_id"] = matched_item.get(
                    "target_persona_id"
                )
                intervention["persona_voice_id"] = matched_item.get(
                    "persona_voice_id"
                )
        for item in self.media_items:
            if not include_text:
                continue
            media_id = str(item["id"])
            generated = self.media_texts.get(media_id)
            if generated is None:
                continue
            payload = {
                "id": f"{media_id}-llm-text",
                "round": int(item.get("round", 1)),
                "source": f"litellm-text-cached:{generated.model}",
                "candidate": item.get("candidate"),
                "text": generated.text,
                "stance": float(item.get("stance", 0.0)),
                "intensity": min(0.18, float(item.get("intensity", 0.14))),
                "credibility": 0.52,
                "reach": 0.24,
                "media_id": f"text:{media_id}",
                "ingest_model": generated.model,
                "strategy_package": item.get("strategy_package"),
                "creative_id": item.get("creative_id"),
                "creative_type": item.get("creative_type"),
                "source_refs": list(item.get("source_refs", [])),
                "grounding": deepcopy(item.get("grounding", [])),
                "idea_ids": item.get("idea_ids", []),
                "ideas": item.get("ideas", []),
                "content_kind": "llm_generated_strategy_text",
                "author_persona_id": item.get("author_persona_id"),
                "target_persona_id": item.get("target_persona_id"),
                "persona_voice_id": item.get("persona_voice_id"),
            }
            if text_as_addition:
                interventions.append(payload)
            else:
                intervention_id = str(item.get("intervention_id", ""))
                target = next(
                    (
                        intervention
                        for intervention in interventions
                        if str(intervention.get("id", "")) == intervention_id
                    ),
                    None,
                )
                if target is not None:
                    original_id = target["id"]
                    original_round = target["round"]
                    target.update(payload)
                    target["id"] = original_id
                    target["round"] = original_round
        return value

    def _attach_cached_media(self, scenario: dict[str, Any]) -> dict[str, Any]:
        """Link pre-generated images to their configured feed interventions."""

        value = deepcopy(scenario)
        interventions = value.get("interventions", [])
        if not isinstance(interventions, list):
            return value
        by_id = {
            str(intervention.get("id")): intervention
            for intervention in interventions
            if isinstance(intervention, dict) and intervention.get("id")
        }
        for item in self.media_items:
            media_id = str(item.get("id", ""))
            artifact = self.media_artifacts.get(media_id)
            if artifact is None:
                continue
            intervention = by_id.get(str(item.get("intervention_id", "")))
            if intervention is not None:
                intervention["media_id"] = f"image:{media_id}"
                intervention["media_url"] = str(artifact.get("url", ""))
                intervention["content_kind"] = "generated_policy_media"
                intervention["author_persona_id"] = item.get(
                    "author_persona_id"
                )
                intervention["target_persona_id"] = item.get(
                    "target_persona_id"
                )
                intervention["persona_voice_id"] = item.get("persona_voice_id")
        return value

    def _llm_media_assets(self) -> list[dict[str, Any]]:
        assets: list[dict[str, Any]] = []
        for item in self.media_items:
            media_id = str(item.get("id", ""))
            artifact = self.media_artifacts.get(media_id)
            if artifact is None:
                continue
            assets.append(
                {
                    "id": media_id,
                    "round": int(item.get("round", 1)),
                    "candidate": item.get("candidate"),
                    "caption": item.get("caption"),
                    "strategy_package": item.get("strategy_package"),
                    "creative_id": item.get("creative_id"),
                    "creative_type": item.get("creative_type"),
                    "source_refs": list(item.get("source_refs", [])),
                    "grounding": deepcopy(item.get("grounding", [])),
                    "idea_ids": list(item.get("idea_ids", [])),
                    "ideas": list(item.get("ideas", [])),
                    "author_persona_id": item.get("author_persona_id"),
                    "target_persona_id": item.get("target_persona_id"),
                    "persona_voice_id": item.get("persona_voice_id"),
                    "persona_tailoring_mode": item.get(
                        "persona_tailoring_mode"
                    ),
                    "path": str(artifact["path"]),
                    "url": artifact.get("url"),
                }
            )
        return assets

    def start_evaluation(self) -> tuple[bool, str]:
        with self.condition:
            if self.status in {"running", "paused"}:
                return False, "finish the live run before treatment evaluation"
            if self.evaluation.get("status") == "running":
                return False, "treatment evaluation is already running"
            if not self.media_ingests and not self.media_texts:
                return False, "pre-generate and cache media before treatment evaluation"
            self.evaluation = {
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
        thread = threading.Thread(
            target=self._run_evaluation,
            daemon=True,
            name="swarmlab-treatment-evaluation",
        )
        thread.start()
        return True, "same-seed treatment evaluation queued"

    def _run_evaluation(self) -> None:
        try:
            base = self._load_scenario()
            records, _metadata = load_population(self.population_path)
            conditions: list[tuple[str, dict[str, Any]]] = [("control_text", base)]
            if self.media_ingests:
                conditions.append(
                    (
                        "generated_image",
                        self._apply_cached_ingests(
                            base, include_image=True, include_text=False
                        ),
                    )
                )
            if self.media_texts:
                conditions.append(
                    (
                        "generated_text",
                        self._apply_cached_ingests(
                            base,
                            include_image=False,
                            include_text=True,
                            text_as_addition=False,
                        ),
                    )
                )
            results: dict[str, Any] = {}
            for name, scenario in conditions:
                baseline = scenario.get("baseline", {})
                agents = build_population(
                    records,
                    int(scenario.get("agents", 600)),
                    seed=int(scenario.get("seed", 1)),
                    baseline_mean=float(baseline.get("mean", 0.0)),
                    baseline_sd=float(baseline.get("sd", 0.22)),
                    segment_effects=scenario.get("segment_effects", []),
                    interest_rules=scenario.get("interest_rules", []),
                    weight_adjustments=scenario.get("population_adjustments", []),
                )
                evaluation_catalog = resolve_persona_catalog(
                    agents,
                    scenario,
                    self.scenario_path.parent,
                    locale=locale_context(scenario),
                )
                evaluation_simulation = Simulation(
                    agents, scenario, persona_catalog=evaluation_catalog
                )
                run_initial_persona_survey(
                    evaluation_simulation,
                    scenario,
                    project_root=self.project_root,
                )
                summary = evaluation_simulation.run()
                vote = summary.get("vote_result") or {}
                results[name] = {
                    "final_mean": summary["final_mean"],
                    "lift": summary["lift"],
                    "candidate_vote_share": vote.get("candidate_vote_share", {}),
                    "abstain_share": vote.get("abstain_share"),
                    "event_counts": summary["event_counts"],
                    "influence_attribution": summary["influence_attribution"],
                }
            control = results["control_text"]
            candidate_ids = race_context(base)["candidate_ids"]
            for name, row in results.items():
                row["delta_vs_control"] = {
                    "final_mean": row["final_mean"] - control["final_mean"],
                    "candidate_vote_share": {
                        candidate_id: row["candidate_vote_share"].get(
                            candidate_id, 0.0
                        )
                        - control["candidate_vote_share"].get(candidate_id, 0.0)
                        for candidate_id in candidate_ids
                    },
                }
            with self.condition:
                self.evaluation = {
                    "status": "complete",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "method": "paired same-seed local rule-swarm replay; Luna delegate calls are excluded",
                    "conditions": results,
                    "warning": "A single paired seed is diagnostic, not a causal estimate. Repeat across seeds and report the distribution.",
                }
        except Exception as error:
            with self.condition:
                self.evaluation = {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }

    def _queue_media_for_prebuild(
        self, through_round: int, only_ids: set[str] | None = None
    ) -> None:
        """Queue uncached GPT Image 2 work for standalone pre-generation."""

        if not self.auto_generate_media:
            return
        with self.condition:
            ids = [
                str(item["id"])
                for item in self.media_items
                if item["status"] == "pending"
                and int(item["round"]) <= through_round
                and (only_ids is None or str(item["id"]) in only_ids)
            ]
        for media_id in ids:
            self.queue_media(media_id)

    def _media_pipeline_pending(
        self, round_number: int, only_ids: set[str] | None = None
    ) -> list[str]:
        if not self.auto_generate_media:
            return []
        pending: list[str] = []
        for item in self.media_items:
            if only_ids is not None and str(item.get("id")) not in only_ids:
                continue
            if int(item.get("round", 1)) > round_number:
                continue
            image_status = str(item.get("status", "pending"))
            image_done = image_status in {"ready", "error", "unavailable"}
            if not image_done:
                pending.append(str(item["id"]))
        return pending

    @staticmethod
    def _media_item_terminal(item: dict[str, Any]) -> bool:
        image_status = str(item.get("status", "pending"))
        return image_status in {"ready", "error", "unavailable"}

    @staticmethod
    def _media_failure_summary(item: dict[str, Any]) -> str:
        if str(item.get("status")) not in {"error", "unavailable"}:
            return ""
        details = item.get("error_details")
        if isinstance(details, dict):
            suffix = []
            if details.get("status_code") is not None:
                suffix.append(f"HTTP {details['status_code']}")
            if details.get("category"):
                suffix.append(str(details["category"]))
            if details.get("attempts") is not None:
                suffix.append(f"{details['attempts']} attempts")
            return "image: " + str(
                details.get("message") or item.get("error") or item.get("status")
            ) + (" [" + ", ".join(suffix) + "]" if suffix else "")
        return "image: " + str(item.get("error") or item.get("status"))

    def _media_pipeline_outcomes(
        self, round_number: int, only_ids: set[str] | None = None
    ) -> list[dict[str, Any]]:
        return [
            {
                "id": str(item["id"]),
                "image": str(item.get("status", "pending")),
                "error": item.get("error"),
                "error_details": deepcopy(item.get("error_details")),
                "attempts": int(item.get("attempts", 0)),
            }
            for item in self.media_items
            if int(item.get("round", 1)) <= round_number
            and (only_ids is None or str(item.get("id")) in only_ids)
        ]

    def _preflight_all_media(
        self,
        *,
        require_success_override: bool | None = None,
        only_ids: set[str] | None = None,
    ) -> None:
        """Build every configured GPT Image 2 asset without calling Luna."""

        if not self.auto_generate_media:
            return
        media_config = self.scenario.get("media", {})
        require_success = (
            bool(media_config.get("require_preflight_success", True))
            if isinstance(media_config, dict)
            else True
        )
        if require_success_override is not None:
            require_success = require_success_override
        use_canary = (
            bool(media_config.get("preflight_canary", True))
            if isinstance(media_config, dict)
            else True
        )
        selected_items = [
            item
            for item in self.media_items
            if only_ids is None or str(item.get("id")) in only_ids
        ]
        needs_image = any(item.get("status") != "ready" for item in selected_items)
        requirements = []
        if needs_image:
            requirements.append(("GPT Image 2 helper", self.media_adapter.available()))
        unavailable = [
            f"{name}: {reason}"
            for name, (available, reason) in requirements
            if not available
        ]
        if unavailable:
            raise RuntimeError("media preflight unavailable; " + "; ".join(unavailable))
        final_round = int(self.scenario.get("rounds", 1))
        with self.condition:
            self.round_barrier = {
                "round": 0,
                "status": "waiting",
                "phase": "prebuilding_all_media",
                "required": {"media_items": len(selected_items)},
                "pending": {
                    "media_items": [str(item["id"]) for item in selected_items]
                },
                "completed": {"media_items": 0},
                "failed": {},
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()

        # Exercise one image before fan-out. This catches credentials and request
        # schema errors without launching every paid image job.
        canary = next(
            (
                item
                for item in selected_items
                if not self._media_item_terminal(item)
            ),
            None,
        )
        if use_canary and canary is not None:
            canary_id = str(canary["id"])
            if canary.get("status") != "ready":
                self.queue_media(canary_id)
            with self.condition:
                while not self._media_item_terminal(canary):
                    if self.cancelled:
                        raise SimulationCancelled()
                    self.round_barrier["pending"]["media_items"] = [canary_id]
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
                    self.condition.wait(timeout=0.5)
                canary_failure = self._media_failure_summary(canary)
            if canary_failure and require_success:
                with self.condition:
                    self.round_barrier["pending"]["media_items"] = []
                    self.round_barrier["completed"]["media_items"] = 1
                    self.round_barrier["failed"]["media_items"] = [canary_id]
                    self.round_barrier["failed"]["media_errors"] = {
                        canary_id: deepcopy(canary.get("error_details"))
                    }
                    self.round_barrier["status"] = "error"
                    self.round_barrier["phase"] = "media_preflight_canary_failed"
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
                self._save_media_cache()
                raise RuntimeError(
                    f"media preflight canary failed for {canary_id}; "
                    + canary_failure
                )

        # Queue every remaining asset. The bounded worker pool prevents a
        # provider stampede; this function is never called by a simulation run.
        self._queue_media_for_prebuild(final_round, only_ids)
        with self.condition:
            pending = self._media_pipeline_pending(final_round, only_ids)
            while pending:
                if self.cancelled:
                    raise SimulationCancelled()
                self.round_barrier["pending"]["media_items"] = list(pending)
                self.round_barrier["completed"]["media_items"] = len(
                    selected_items
                ) - len(pending)
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
                self.condition.wait(timeout=0.5)
                pending = self._media_pipeline_pending(final_round, only_ids)

            outcomes = self._media_pipeline_outcomes(final_round, only_ids)
            failed = [
                row["id"]
                for row in outcomes
                if row["image"] in {"error", "unavailable"}
            ]
            self.round_barrier["pending"]["media_items"] = []
            self.round_barrier["completed"]["media_items"] = len(selected_items)
            self.round_barrier["failed"]["media_items"] = failed
            self.round_barrier["failed"]["media_errors"] = {
                str(item["id"]): deepcopy(item.get("error_details"))
                for item in selected_items
                if str(item.get("id")) in failed
            }
            self.round_barrier["status"] = "complete"
            self.round_barrier["phase"] = "media_preflight_complete"
            self.round_barrier["completed_at"] = datetime.now(
                timezone.utc
            ).isoformat()
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()

        self._save_media_cache()
        if failed and require_success:
            first = next(
                item for item in self.media_items if str(item["id"]) in failed
            )
            raise RuntimeError(
                "media preflight failed for: "
                + ", ".join(sorted(failed))
                + "; first failure: "
                + self._media_failure_summary(first)
            )

    def _prepare_round(self, simulation: Simulation, round_number: int) -> None:
        """Record cache state without scheduling or waiting for provider work."""

        with self.condition:
            outcomes = self._media_pipeline_outcomes(round_number)
            due_count = len(outcomes)
            incomplete_media = [
                row["id"]
                for row in outcomes
                if row["image"] != "ready"
            ]
            self.round_barrier = {
                "round": round_number,
                "status": "running",
                "phase": "simulating_agents",
                "required": {
                    "media_items": 0,
                    "cached_media_items": due_count,
                    "rule_agents": len(simulation.agents),
                    "llm_calls": 0,
                },
                "pending": {
                    "media_items": [],
                    "rule_agents": len(simulation.agents),
                    "llm_calls": 0,
                    "interpretations": 0,
                },
                "completed": {
                    "media_items": 0,
                    "cached_media_items": due_count - len(incomplete_media),
                },
                "failed": {"cache_incomplete_media": incomplete_media},
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()

        simulation.events.append(
            {
                "event": "cached_stimulus_check",
                "round": round_number,
                "media": outcomes,
                "provider_calls": 0,
                "cache_only": True,
                "all_media_terminal": True,
                "cache_incomplete_media": incomplete_media,
            }
        )

    def pregenerate_media(
        self,
        *,
        allow_missing: bool = False,
        only_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Synchronously build the complete persistent media cache without a simulation."""

        configured_ids = {str(item["id"]) for item in self.media_items}
        if only_ids is not None:
            unknown = sorted(set(only_ids) - configured_ids)
            if unknown:
                raise ValueError("unknown media ids: " + ", ".join(unknown))
            if not only_ids:
                raise ValueError("--only requires at least one media id")
        with self.condition:
            if not self.media_generation_enabled:
                raise RuntimeError("media generation is disabled for this process")
            if self.status in {"running", "paused", "prebuilding_media"}:
                raise RuntimeError("media generation is already active")
            self.run_id += 1
            self.status = "prebuilding_media"
            self.cancelled = False
            self.error = None
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()
        try:
            self._preflight_all_media(
                require_success_override=False if allow_missing else None,
                only_ids=only_ids,
            )
            with self.condition:
                complete = all(
                    item.get("status") == "ready" for item in self.media_items
                )
                self.status = "media_ready" if complete else "media_partial"
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
            state = self.snapshot()
            state["media"]["selected_ids"] = (
                sorted(only_ids) if only_ids is not None else None
            )
            return state
        except Exception as error:
            with self.condition:
                self.status = "error"
                self.error = f"{type(error).__name__}: {error}"
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
            raise

    def start(self) -> bool:
        with self.condition:
            if self.status in {"running", "paused"}:
                return False
            self.replay_snapshot = None
            self.replay_profiles = None
            self.replay_state = {
                "active": False,
                "run": None,
                "round": None,
                "available_rounds": [],
                "index": None,
            }
            self.run_id += 1
            self.scenario = self._load_scenario()
            self.content_persona_profiles = self._load_content_persona_profiles()
            self._load_persona_portraits()
            media_config = self.scenario.get("media", {})
            generator_config = (
                media_config.get("generator", {})
                if isinstance(media_config, dict)
                else {}
            )
            self.media_adapter = GPTImage2Adapter(
                self.project_root, self.llm_api_path, generator_config
            )
            ingest_config = dict(
                media_config.get("ingest", {}) if isinstance(media_config, dict) else {}
            )
            ingest_config["race_context"] = race_context(self.scenario)
            self.ingest_adapter = LiteLLMVisionAdapter(ingest_config)
            self.text_adapter = LiteLLMTextAdapter(ingest_config)
            preflight_concurrency = (
                int(media_config.get("preflight_concurrency", 3))
                if isinstance(media_config, dict)
                else 3
            )
            self.media_job_semaphore = threading.Semaphore(
                max(1, min(8, preflight_concurrency))
            )
            self.status = "running"
            self.paused = False
            self.step_budget = 0
            self.cancelled = False
            self.summary = None
            self.events = []
            self.error = None
            self.logging_error = None
            self.run_started_at = datetime.now(timezone.utc).isoformat()
            run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            self.run_log_dir = (
                self.project_root
                / "runs"
                / "dashboard-runs"
                / f"{run_stamp}-run-{self.run_id:04d}"
            )
            self.profile_catalog = {}
            self.profile_state = {}
            self.active_simulation = None
            self.llm_society = None
            self.llm_state = {"enabled": self.enable_llm_agents, "status": "starting"}
            self.custom_event_state = {
                "status": "idle",
                "history": [],
                "error": None,
            }
            self.live_media_state = {
                "status": "idle",
                "history": [],
                "error": None,
            }
            self.media_artifacts = {}
            self.media_ingests = {}
            self.media_texts = {}
            self.media_failures = {}
            self._load_media_cache()
            self.round_barrier = {
                "round": 0,
                "status": "starting",
                "phase": "initializing_population",
                "required": {},
                "pending": {},
                "completed": {},
                "failed": {},
            }
            self._reset_media_items()
            self.updated_at = datetime.now(timezone.utc).isoformat()
        thread = threading.Thread(target=self._run, daemon=True, name="swarmlab-live-run")
        thread.start()
        return True

    def toggle_pause(self) -> bool:
        with self.condition:
            if self.status not in {"running", "paused"}:
                return False
            if self.custom_event_state.get("status") == "interpreting" or (
                self.live_media_state.get("status")
                in {"interpreting", "generating"}
            ):
                return False
            self.paused = not self.paused
            if not self.paused:
                self.step_budget = 0
            self.status = "paused" if self.paused else "running"
            self.condition.notify_all()
            return True

    def step_once(self) -> bool:
        with self.condition:
            if self.status not in {"running", "paused"}:
                return False
            if self.custom_event_state.get("status") == "interpreting" or (
                self.live_media_state.get("status")
                in {"interpreting", "generating"}
            ):
                return False
            self.paused = True
            self.status = "paused"
            self.step_budget += 1
            self.condition.notify_all()
            return True

    def queue_raw_custom_event(
        self, description: str
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Queue operator text literally, without provider interpretation."""

        description = str(description).strip()
        if len(description) < 1:
            return False, "Enter the simulated event text before submitting it.", None
        description = description[:2000]
        with self.condition:
            if self.status != "paused" or not self.paused:
                return False, "Pause the simulation before queuing a custom event.", None
            if self.round_barrier.get("phase") != "paused_after_round":
                return (
                    False,
                    "Waiting for the current round barrier to finish pausing.",
                    None,
                )
            simulation = self.active_simulation
            if simulation is None:
                return False, "Start a simulation before queuing an event.", None
            current_round = int(simulation.current_round)
            target_round = current_round + 1
            if target_round > simulation.rounds:
                return False, "The simulation has no remaining round for this event.", None
            if self.custom_event_state.get("status") == "interpreting":
                return False, "A Luna event interpretation is already running.", None
            if self.live_media_state.get("status") in {
                "interpreting",
                "generating",
            }:
                return False, "A live media image is already being generated.", None
            history = self.custom_event_state.setdefault("history", [])
            event_id = f"custom-event-{self.run_id}-{len(history) + 1}"
            operator_config = self.scenario.get("operator_events", {})
            raw_defaults = (
                operator_config.get("raw_defaults", {})
                if isinstance(operator_config, dict)
                else {}
            )
            raw_defaults = raw_defaults if isinstance(raw_defaults, dict) else {}
            semantics = resolve_event_semantics(
                description,
                race_context(self.scenario),
                operator_config=(
                    operator_config if isinstance(operator_config, Mapping) else {}
                ),
                legacy_political=False,
            )

            def bounded_default(
                key: str, default: float, lower: float, upper: float
            ) -> float:
                try:
                    value = float(raw_defaults.get(key, default))
                except (TypeError, ValueError):
                    value = default
                return max(lower, min(upper, value))

            raw_source_credibility = (
                bounded_default("credibility", 0.5, 0.0, 1.0)
                if "credibility" in raw_defaults
                else None
            )

            payload = {
                "id": event_id,
                "round": target_round,
                "source": "operator-raw-event",
                "headline": description.splitlines()[0][:140],
                "text": description,
                "candidate": None,
                "stance": 0.0,
                "intensity": bounded_default("intensity", 0.08, 0.0, 0.4),
                "credibility": bounded_default(
                    "credibility", 0.5, 0.0, 1.0
                ),
                "source_credibility": raw_source_credibility,
                "reach": bounded_default(
                    "reach",
                    float(
                        self.scenario.get("social_diffusion", {}).get(
                            "custom_event_default_reach", 0.32
                        )
                        if isinstance(
                            self.scenario.get("social_diffusion", {}), Mapping
                        )
                        else 0.32
                    ),
                    0.0,
                    1.0,
                ),
                "turnout_attention": bounded_default(
                    "turnout_attention", 0.0, 0.0, 3.0
                ),
                "political": False,
                "political_relevance": bool(semantics["political_relevance"]),
                "candidate_mentions": list(semantics["candidate_mentions"]),
                "content_kind": "custom_raw_event",
                "creative_id": event_id,
                "creative_type": "raw_text",
                "event_id": event_id,
                "idea_ids": [],
                "ideas": [],
                "source_refs": [],
                "grounding": [],
            }
            queued_round = simulation.queue_intervention(payload)
            if queued_round is None:
                return False, "The target round is no longer available.", None
            society = self.llm_society
            followup_rounds: list[int] = []
            if society is not None:
                society.schedule_checkpoint(
                    queued_round,
                    priority_event={
                        "event_id": event_id,
                        "title": payload["headline"],
                        "text": description,
                        "candidate": None,
                        "candidate_mentions": list(semantics["candidate_mentions"]),
                        "political_relevance": bool(
                            semantics["political_relevance"]
                        ),
                        "stance": 0.0,
                        "credibility": payload["source_credibility"],
                        "topics": [],
                        "operator_description": description,
                        "interpretation_mode": "raw",
                        "scenario_status": "operator_supplied_simulated_event",
                    },
                )
                followup_rounds = getattr(
                    society, "schedule_event_followups", lambda _round: []
                )(queued_round)
            record = {
                "event": "custom_event_queued",
                "round": current_round,
                "target_round": queued_round,
                "custom_event_id": event_id,
                "operator_description": description,
                "interpretation_mode": "raw",
                "model": None,
                "interpretation": None,
                "payload": deepcopy(payload),
                "llm_followup_rounds": followup_rounds,
            }
            simulation.events.append(record)
            history.append(deepcopy(record))
            self.custom_event_state.update(
                {
                    "status": "queued",
                    "error": None,
                    "pending_description": None,
                    "target_round": queued_round,
                    "last_mode": "raw",
                }
            )
            self.llm_state = (
                society.snapshot() if society is not None else {"enabled": False}
            )
            self.events = deepcopy(simulation.events)
            self.updated_at = datetime.now(timezone.utc).isoformat()
            persisted_summary = deepcopy(self.summary)
            persisted_events = deepcopy(self.events)
            self.condition.notify_all()
        self._persist_run_artifacts(
            summary=persisted_summary,
            events=persisted_events,
            status="paused",
        )
        return True, f"Raw text queued for round {queued_round}.", record

    def queue_custom_event(
        self, description: str
    ) -> tuple[bool, str, dict[str, Any] | None]:
        description = " ".join(str(description).split()).strip()
        if len(description) < 3:
            return False, "Describe the simulated event before submitting it.", None
        description = description[:2000]
        with self.condition:
            if self.status != "paused" or not self.paused:
                return False, "Pause the simulation before queuing a custom event.", None
            if self.round_barrier.get("phase") != "paused_after_round":
                return (
                    False,
                    "Waiting for the current round barrier to finish pausing.",
                    None,
                )
            simulation = self.active_simulation
            society = self.llm_society
            if simulation is None or society is None or not self.enable_llm_agents:
                return False, "Start the dashboard with --llm-agents first.", None
            current_round = int(simulation.current_round)
            target_round = current_round + 1
            if target_round > simulation.rounds:
                return False, "The simulation has no remaining round for this event.", None
            if self.custom_event_state.get("status") == "interpreting":
                return False, "Another custom event is already being interpreted.", None
            if self.live_media_state.get("status") in {
                "interpreting",
                "generating",
            }:
                return False, "A live media image is already being generated.", None
            self.custom_event_state.update(
                {
                    "status": "interpreting",
                    "error": None,
                    "pending_description": description,
                    "target_round": target_round,
                    "model": society.adapter.model,
                }
            )
            self.round_barrier["phase"] = "interpreting_custom_event"
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()
        try:
            interpreted = society.interpret_custom_event(
                description,
                current_round=current_round,
                target_round=target_round,
            )
        except Exception as error:
            diagnostic = f"{type(error).__name__}: {error}"
            with self.condition:
                self.custom_event_state.update(
                    {
                        "status": "error",
                        "error": diagnostic,
                        "pending_description": None,
                    }
                )
                self.round_barrier["phase"] = "paused_after_round"
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
            return False, diagnostic, None

        with self.condition:
            if (
                self.status != "paused"
                or not self.paused
                or self.active_simulation is not simulation
                or int(simulation.current_round) != current_round
            ):
                self.custom_event_state.update(
                    {
                        "status": "cancelled",
                        "error": "Simulation resumed before the event was queued.",
                        "pending_description": None,
                    }
                )
                return False, "Simulation resumed before the event was queued.", None
            history = self.custom_event_state.setdefault("history", [])
            event_id = f"custom-event-{self.run_id}-{len(history) + 1}"
            candidate_raw = str(interpreted.get("candidate", "neutral"))
            candidate = (
                candidate_raw if candidate_raw in simulation.candidate_ids else None
            )
            def bounded_number(
                key: str, default: float, lower: float, upper: float
            ) -> float:
                try:
                    value = float(interpreted.get(key, default))
                except (TypeError, ValueError):
                    value = default
                return max(lower, min(upper, value))

            stance = bounded_number("stance", 0.0, -1.0, 1.0)
            if candidate is None and abs(stance) > 0.05:
                candidate = (
                    simulation.positive_candidate_id
                    if stance > 0
                    else simulation.negative_candidate_id
                )
            raw_topics = interpreted.get("topics", [])
            raw_topics = raw_topics if isinstance(raw_topics, list) else []
            topics = [
                str(value)[:80]
                for value in raw_topics[:8]
                if str(value).strip()
            ]
            feed_text = str(interpreted.get("feed_text", description)).strip()[:700]
            if not feed_text.lower().startswith("simulated"):
                feed_text = f"SIMULATED EVENT — {feed_text}"
            allowed_event_types = {
                "community_news",
                "candidate_statement",
                "debate_moment",
                "town_hall",
                "endorsement",
                "service_disruption",
                "weather",
                "economic_news",
                "other",
            }
            event_type = str(interpreted.get("event_type", "other"))
            if event_type not in allowed_event_types:
                event_type = "other"
            payload = {
                "id": event_id,
                "round": target_round,
                "source": "operator-described-luna-interpreted-event",
                "headline": str(interpreted.get("title", "Custom simulated event"))[:140],
                "text": feed_text,
                "candidate": candidate,
                "stance": stance,
                "intensity": bounded_number("intensity", 0.15, 0.02, 0.4),
                "credibility": bounded_number("credibility", 0.55, 0.15, 0.95),
                "reach": bounded_number(
                    "reach",
                    0.32,
                    0.02,
                    float(
                        self.scenario.get("social_diffusion", {}).get(
                            "custom_event_max_reach", 0.8
                        )
                        if isinstance(
                            self.scenario.get("social_diffusion", {}), Mapping
                        )
                        else 0.8
                    ),
                ),
                "turnout_attention": bounded_number(
                    "turnout_attention", 1.0, 0.0, 3.0
                ),
                "political": candidate is not None or abs(stance) > 0.05,
                "content_kind": "custom_luna_event",
                "creative_id": event_id,
                "creative_type": event_type,
                "event_id": event_id,
                "idea_ids": [f"{event_id}:{index + 1}" for index in range(len(topics))],
                "ideas": topics,
                "source_refs": [],
                "grounding": [],
                "ingest_model": society.adapter.model,
            }
            queued_round = simulation.queue_intervention(payload)
            if queued_round is None:
                self.custom_event_state.update(
                    {
                        "status": "cancelled",
                        "error": "The target round is no longer available.",
                        "pending_description": None,
                    }
                )
                return False, "The target round is no longer available.", None
            priority_event = {
                "event_id": event_id,
                "title": payload["headline"],
                "text": payload["text"],
                "candidate": candidate,
                "stance": stance,
                "credibility": payload["credibility"],
                "topics": topics,
                "operator_description": description,
                "interpretation_mode": "luna",
                "scenario_status": "operator_supplied_simulated_event",
            }
            society.schedule_checkpoint(
                queued_round, priority_event=priority_event
            )
            followup_rounds = getattr(
                society, "schedule_event_followups", lambda _round: []
            )(queued_round)
            record = {
                "event": "custom_event_queued",
                "round": current_round,
                "target_round": queued_round,
                "custom_event_id": event_id,
                "operator_description": description,
                "interpretation_mode": "luna",
                "model": society.adapter.model,
                "interpretation": str(interpreted.get("interpretation", ""))[:400],
                "payload": deepcopy(payload),
                "llm_followup_rounds": followup_rounds,
            }
            simulation.events.append(record)
            history.append(deepcopy(record))
            self.custom_event_state.update(
                {
                    "status": "queued",
                    "error": None,
                    "pending_description": None,
                    "target_round": queued_round,
                    "last_mode": "luna",
                }
            )
            self.llm_state = society.snapshot()
            self.events = deepcopy(simulation.events)
            self.round_barrier["phase"] = "paused_after_round"
            self.updated_at = datetime.now(timezone.utc).isoformat()
            persisted_summary = deepcopy(self.summary)
            persisted_events = deepcopy(self.events)
            self.condition.notify_all()
        self._persist_run_artifacts(
            summary=persisted_summary,
            events=persisted_events,
            status="paused",
        )
        return True, f"Queued for round {queued_round}.", record

    def queue_custom_media(
        self, description: str
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Generate one paused-dashboard image and inject it next round.

        This is deliberately operator-triggered and synchronous. GPT Image 2 gets
        the operator prompt without Luna preprocessing. Resident Luna agents inspect
        the completed image at the next-round checkpoint.
        """

        description = str(description).strip()
        if len(description) < 3:
            return False, "Describe the simulated media before submitting it.", None
        description = description[:2000]
        with self.condition:
            if not self.media_generation_enabled:
                return (
                    False,
                    "Live image generation is disabled; restart with --live-media.",
                    None,
                )
            if self.status != "paused" or not self.paused:
                return False, "Pause the simulation before generating media.", None
            if self.round_barrier.get("phase") != "paused_after_round":
                return (
                    False,
                    "Waiting for the current round barrier to finish pausing.",
                    None,
                )
            simulation = self.active_simulation
            society = self.llm_society
            if simulation is None or society is None or not self.enable_llm_agents:
                return False, "Start the dashboard with --llm-agents first.", None
            current_round = int(simulation.current_round)
            target_round = current_round + 1
            if target_round > simulation.rounds:
                return False, "The simulation has no remaining round for this media.", None
            if self.custom_event_state.get("status") == "interpreting":
                return False, "A custom text event is already being interpreted.", None
            if self.live_media_state.get("status") in {
                "interpreting",
                "generating",
            }:
                return False, "Another live media image is already in progress.", None
            available, reason = self.media_adapter.available()
            if not available:
                return False, str(reason), None
            history = self.live_media_state.setdefault("history", [])
            stamp = datetime.now(timezone.utc).strftime("%H%M%S%f")
            media_id = f"live-media-{self.run_id}-{len(history) + 1}-{stamp}"
            self.live_media_state.update(
                {
                    "status": "generating",
                    "error": None,
                    "pending_description": description,
                    "target_round": target_round,
                    "media_id": media_id,
                    "image_model": self.media_adapter.model,
                }
            )
            title = description.splitlines()[0][:140]
            locale = locale_context(self.scenario)
            image_prompt = (
                f"Create a local civic promotion or policy illustration for "
                f"{locale.get('name', 'the configured locale')}. Subject: "
                f"{description}. Use a calm, polished editorial style with "
                "recognizable community settings. Avoid logos, quotations, invented "
                "numbers, and large blocks of text."
            )[:2600]
            media_config = self.scenario.get("media", {})
            defaults = (
                media_config.get("defaults", {})
                if isinstance(media_config, dict)
                else {}
            )
            operator_config = self.scenario.get("operator_events", {})
            raw_defaults = (
                operator_config.get("raw_defaults", {})
                if isinstance(operator_config, dict)
                else {}
            )
            raw_defaults = raw_defaults if isinstance(raw_defaults, dict) else {}

            def bounded_default(
                key: str, default: float, lower: float, upper: float
            ) -> float:
                try:
                    value = float(raw_defaults.get(key, default))
                except (TypeError, ValueError):
                    value = default
                return max(lower, min(upper, value))

            spec = {
                **(defaults if isinstance(defaults, dict) else {}),
                "id": media_id,
                "round": target_round,
                "candidate": None,
                "caption": title,
                "feed_text": description,
                "prompt": image_prompt,
                "creative_type": "operator_media_raw_prompt",
                "strategy_package": "operator_live_media",
                "creative_id": media_id,
                "stance": 0.0,
                "intensity": bounded_default("intensity", 0.08, 0.0, 0.4),
                "credibility": bounded_default(
                    "credibility", 0.5, 0.0, 1.0
                ),
                "reach": bounded_default("reach", 0.25, 0.0, 1.0),
                "turnout_attention": bounded_default(
                    "turnout_attention", 0.0, 0.0, 3.0
                ),
                "idea_ids": [],
                "ideas": [],
                "source_refs": [],
                "grounding": [],
            }
            self.live_media_state.update(
                {
                    "caption": title,
                    "image_prompt": image_prompt,
                }
            )
            self.round_barrier["phase"] = "generating_live_media"
            self.round_barrier.setdefault("pending", {})["media_items"] = [
                media_id
            ]
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self.condition.notify_all()

        try:
            generated = self.media_adapter.generate(spec, self.run_id)
        except Exception as error:
            diagnostic = f"{type(error).__name__}: {error}"
            with self.condition:
                self.live_media_state.update(
                    {
                        "status": "error",
                        "error": diagnostic,
                        "pending_description": None,
                    }
                )
                self.round_barrier["phase"] = "paused_after_round"
                self.round_barrier.setdefault("pending", {})["media_items"] = []
                if self.active_simulation is simulation:
                    failure = {
                        "event": "live_media_failed",
                        "round": current_round,
                        "target_round": target_round,
                        "media_id": media_id,
                        "operator_description": description,
                        "image_model": self.media_adapter.model,
                        "error": diagnostic,
                    }
                    simulation.events.append(failure)
                    self.events = deepcopy(simulation.events)
                self.llm_state = society.snapshot()
                self.updated_at = datetime.now(timezone.utc).isoformat()
                persisted_summary = deepcopy(self.summary)
                persisted_events = deepcopy(self.events)
                self.condition.notify_all()
            self._persist_run_artifacts(
                summary=persisted_summary,
                events=persisted_events,
                status="paused",
            )
            return False, diagnostic, None

        with self.condition:
            if (
                self.status != "paused"
                or not self.paused
                or self.active_simulation is not simulation
                or int(simulation.current_round) != current_round
            ):
                self.live_media_state.update(
                    {
                        "status": "cancelled",
                        "error": "Simulation changed before generated media was queued.",
                        "pending_description": None,
                    }
                )
                self.round_barrier["phase"] = "paused_after_round"
                self.round_barrier.setdefault("pending", {})["media_items"] = []
                return (
                    False,
                    "Simulation changed before generated media was queued.",
                    None,
                )
            self.media_artifacts[media_id] = {
                "path": generated.path,
                "url": generated.public_url,
            }
            item = {
                **spec,
                "model": generated.model,
                "synthetic": True,
                "status": "ready",
                "error": None,
                "url": generated.public_url,
                "ingest_status": "scheduled_for_luna_checkpoint",
                "ingest_error": None,
                "ingest": None,
                "ingested_round": target_round,
                "text_status": "not_requested",
                "text_error": None,
                "generated_text": None,
                "text_injected_round": None,
                "dynamic": True,
            }
            self.media_items.append(item)
            payload = {
                "id": media_id,
                "round": target_round,
                "source": "operator-gpt-image-2-media",
                "headline": spec["caption"],
                "text": spec["feed_text"],
                "candidate": spec["candidate"],
                "stance": spec["stance"],
                "intensity": spec["intensity"],
                "credibility": spec["credibility"],
                "reach": spec["reach"],
                "turnout_attention": spec["turnout_attention"],
                "political": False,
                "content_kind": "live_generated_raw_media",
                "strategy_package": spec["strategy_package"],
                "creative_id": media_id,
                "creative_type": spec["creative_type"],
                "event_id": media_id,
                "media_id": f"image:{media_id}",
                "media_url": generated.public_url,
                "idea_ids": list(spec["idea_ids"]),
                "ideas": list(spec["ideas"]),
                "source_refs": [],
                "grounding": [],
            }
            queued_round = simulation.queue_intervention(payload)
            if queued_round is None:
                self.live_media_state.update(
                    {
                        "status": "cancelled",
                        "error": "The target round is no longer available.",
                        "pending_description": None,
                    }
                )
                self.round_barrier["phase"] = "paused_after_round"
                self.round_barrier.setdefault("pending", {})["media_items"] = []
                return False, "The target round is no longer available.", None
            asset = {
                "id": media_id,
                "round": queued_round,
                "candidate": spec["candidate"],
                "caption": spec["caption"],
                "strategy_package": spec["strategy_package"],
                "creative_id": media_id,
                "creative_type": spec["creative_type"],
                "source_refs": [],
                "grounding": [],
                "idea_ids": list(spec["idea_ids"]),
                "ideas": list(spec["ideas"]),
                "path": str(generated.path),
                "url": generated.public_url,
                "dynamic": True,
            }
            society.add_media_asset(asset)
            society.schedule_checkpoint(
                queued_round,
                priority_event={
                    "event_id": media_id,
                    "title": spec["caption"],
                    "text": spec["feed_text"],
                    "candidate": spec["candidate"],
                    "stance": spec["stance"],
                    "credibility": payload["credibility"],
                    "topics": list(spec["ideas"]),
                    "media_id": f"image:{media_id}",
                    "operator_description": description,
                    "interpretation_mode": "raw_image_prompt",
                    "scenario_status": "operator_supplied_simulated_event",
                },
            )
            followup_rounds = getattr(
                society, "schedule_event_followups", lambda _round: []
            )(queued_round)
            record = {
                "event": "live_media_queued",
                "round": current_round,
                "target_round": queued_round,
                "media_id": media_id,
                "operator_description": description,
                "interpretation_mode": "raw_image_prompt",
                "interpretation_model": None,
                "image_model": generated.model,
                "interpretation": None,
                "image_prompt": spec["prompt"],
                "url": generated.public_url,
                "payload": deepcopy(payload),
                "llm_followup_rounds": followup_rounds,
            }
            simulation.events.append(record)
            self.live_media_state.setdefault("history", []).append(
                deepcopy(record)
            )
            self.live_media_state.update(
                {
                    "status": "queued",
                    "error": None,
                    "pending_description": None,
                    "target_round": queued_round,
                    "url": generated.public_url,
                    "caption": spec["caption"],
                }
            )
            self.llm_state = society.snapshot()
            self.events = deepcopy(simulation.events)
            self.round_barrier["phase"] = "paused_after_round"
            self.round_barrier.setdefault("pending", {})["media_items"] = []
            self.updated_at = datetime.now(timezone.utc).isoformat()
            persisted_summary = deepcopy(self.summary)
            persisted_events = deepcopy(self.events)
            self.condition.notify_all()
        self._persist_run_artifacts(
            summary=persisted_summary,
            events=persisted_events,
            status="paused",
        )
        return True, f"Generated and queued for round {queued_round}.", record

    def _wait_for_round_gate(self, round_number: int) -> None:
        """Gate the next round after its operation barrier has committed.

        tick_seconds is only an optional visualization hold. It cannot release a
        round whose media, model responses, or interpretations are incomplete.
        """

        deadline = time.monotonic() + self.tick_seconds
        with self.condition:
            while True:
                if self.cancelled:
                    raise SimulationCancelled()
                if self.step_budget > 0:
                    self.step_budget -= 1
                    return
                if self.paused:
                    self.round_barrier["phase"] = "paused_after_round"
                    self.condition.wait(timeout=0.5)
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self.round_barrier["phase"] = "presentation_hold"
                self.condition.wait(timeout=remaining)

    # Kept as a compatibility shim for local callers. It no longer owns readiness.
    def _wait_for_tick(self, round_number: int) -> None:
        self._wait_for_round_gate(round_number)

    def _run(self) -> None:
        try:
            base_scenario = self._load_scenario()
            # Ordinary rounds consume cached artifacts only. Explicit paused live-media
            # requests finish before their future simulation round is allowed to start.
            scenario = self._attach_cached_media(base_scenario)
            variation = scenario.get("run_variation", {})
            if isinstance(variation, Mapping) and variation.get("enabled", False):
                base_seed = int(scenario.get("seed", 1))
                stride = max(1, int(variation.get("seed_stride", 7919)))
                scenario["base_seed"] = base_seed
                scenario["population_seed"] = base_seed
                scenario["seed"] = base_seed + max(0, self.run_id - 1) * stride
                scenario["effective_run_id"] = self.run_id
                with self.condition:
                    self.scenario = deepcopy(scenario)
            records, metadata = load_population(self.population_path)
            baseline = scenario.get("baseline", {})
            agents = build_population(
                records,
                int(scenario.get("agents", 600)),
                seed=int(scenario.get("population_seed", scenario.get("seed", 1))),
                baseline_mean=float(baseline.get("mean", 0.0)),
                baseline_sd=float(baseline.get("sd", 0.22)),
                segment_effects=scenario.get("segment_effects", []),
                interest_rules=scenario.get("interest_rules", []),
                weight_adjustments=scenario.get("population_adjustments", []),
            )
            catalog = resolve_persona_catalog(
                agents,
                scenario,
                self.scenario_path.parent,
                locale=locale_context(scenario),
            )
            demographic_audit = build_demographic_audit(
                records,
                agents,
                catalog,
                scenario.get("population_adjustments", []),
                config=scenario.get("demographic_audit", {}),
            )
            catalog["demographic_audit"] = demographic_audit
            simulation = Simulation(agents, scenario, persona_catalog=catalog)
            def update_initial_survey_progress(state: dict[str, Any]) -> None:
                with self.condition:
                    self.round_barrier = {
                        "round": 0,
                        "status": "waiting",
                        "phase": "initial_persona_survey",
                        "required": {
                            "persona_surveys": int(state.get("required_personas", 0))
                        },
                        "pending": {
                            "persona_surveys": int(state.get("pending_personas", 0))
                        },
                        "completed": {
                            "persona_surveys": int(state.get("completed_personas", 0)),
                            "cache_hits": int(state.get("cache_hits", 0)),
                        },
                        "failed": {
                            "persona_surveys": int(state.get("failures", 0))
                        },
                    }
                    self.llm_state = {
                        "enabled": True,
                        "status": "initial_persona_survey",
                        "initial_survey": deepcopy(state),
                    }
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()

            run_initial_persona_survey(
                simulation,
                scenario,
                project_root=self.project_root,
                on_progress=update_initial_survey_progress,
            )
            # Publish the exact compact voice contract used by the simulation so
            # message voice IDs remain resolvable in logs and replay profiles.
            for profile in catalog.get("profiles", []):
                if isinstance(profile, dict):
                    profile["communication_style"] = build_persona_voice_profile(
                        profile
                    )
            # Portraits are presentation-only. Attach them after Simulation has
            # copied its behavioral persona catalog so they never enter rule or
            # Luna resident inputs.
            if self.persona_portraits:
                catalog = attach_cached_persona_portraits(
                    catalog, self.persona_portraits
                )
            society = None
            if self.enable_llm_agents:
                from .llm_society import LLMAgentSociety

                society = LLMAgentSociety(
                    simulation,
                    scenario.get("llm_society", {}),
                    media_assets=self._llm_media_assets(),
                )
                available, reason = society.available()
                if not available:
                    raise ValueError(str(reason))
                expected_routes = 2 if society.routing_enabled else 1
                with self.condition:
                    self.active_simulation = simulation
                    self.llm_society = society
                    self.round_barrier = {
                        "round": 0,
                        "status": "waiting",
                        "phase": "llm_provider_preflight",
                        "required": {"provider_routes": expected_routes},
                        "pending": {"provider_routes": expected_routes},
                        "completed": {"provider_routes": 0},
                        "failed": {"provider_routes": 0},
                    }
                    self.llm_state = society.snapshot()
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
                try:
                    preflight = society.preflight()
                except Exception:
                    with self.condition:
                        failed_preflight = society.provider_preflight
                        routes = failed_preflight.get("routes", [])
                        failed_routes = sum(
                            row.get("status") == "error"
                            for row in routes
                            if isinstance(row, Mapping)
                        )
                        self.round_barrier["pending"]["provider_routes"] = 0
                        self.round_barrier["completed"]["provider_routes"] = max(
                            0, len(routes) - failed_routes
                        )
                        self.round_barrier["failed"]["provider_routes"] = failed_routes
                        self.llm_state = society.snapshot()
                        self.updated_at = datetime.now(timezone.utc).isoformat()
                        self.condition.notify_all()
                    raise
                with self.condition:
                    route_count = len(preflight.get("routes", []))
                    failed_routes = sum(
                        row.get("status") == "error"
                        for row in preflight.get("routes", [])
                        if isinstance(row, Mapping)
                    )
                    self.round_barrier["pending"]["provider_routes"] = 0
                    self.round_barrier["completed"]["provider_routes"] = (
                        route_count - failed_routes
                    )
                    self.round_barrier["failed"]["provider_routes"] = failed_routes
                    self.llm_state = society.snapshot()
            with self.condition:
                self.active_simulation = simulation
                self.llm_society = society
                self.llm_state = (
                    society.snapshot() if society else {"enabled": False}
                )

            def publish(current: Simulation, metric: object) -> None:
                round_number = int(getattr(metric, "round", 0))

                def update_society_progress(state: dict[str, Any]) -> None:
                    with self.condition:
                        self.llm_state = state
                        self.round_barrier["status"] = "waiting"
                        self.round_barrier["phase"] = (
                            "applying_llm_actions"
                            if state.get("status") == "applying_actions"
                            else "waiting_for_llm"
                        )
                        self.round_barrier["required"]["llm_calls"] = int(
                            state.get("scheduled_calls", 0)
                        )
                        self.round_barrier["pending"]["llm_calls"] = int(
                            state.get("pending_calls", 0)
                        )
                        self.round_barrier["pending"]["interpretations"] = int(
                            state.get("pending_interpretations", 0)
                        )
                        self.round_barrier["completed"]["llm_calls"] = int(
                            state.get("completed_calls", 0)
                        )
                        self.round_barrier["completed"]["interpretations"] = int(
                            state.get("interpreted_actions", 0)
                        )
                        self.round_barrier["failed"]["llm_calls"] = int(
                            state.get("failed_calls", 0)
                        )
                        self.updated_at = datetime.now(timezone.utc).isoformat()
                        self.condition.notify_all()

                if society and society.should_step(round_number):
                    with self.condition:
                        self.round_barrier["status"] = "waiting"
                        self.round_barrier["phase"] = "waiting_for_llm"
                        self.updated_at = datetime.now(timezone.utc).isoformat()
                        self.condition.notify_all()
                    society.step(round_number, on_progress=update_society_progress)
                    if society.pending_calls or society.pending_interpretations:
                        raise RuntimeError(
                            f"round {round_number} Luna barrier released before completion"
                        )
                    # Luna observations/actions are part of this blocking round.
                    # Recompute polling and turnout before anything is published.
                    metric = current.refresh_current_round_metric()

                with self.condition:
                    self.round_barrier["status"] = "running"
                    self.round_barrier["phase"] = (
                        "finalizing_ballots"
                        if round_number == current.rounds
                        else "committing_round"
                    )
                    self.round_barrier["pending"]["rule_agents"] = 0
                    self.round_barrier["completed"]["rule_agents"] = len(current.agents)
                    if round_number == current.rounds:
                        self.round_barrier["required"]["final_ballots"] = len(
                            current.agents
                        )
                        self.round_barrier["pending"]["final_ballots"] = len(
                            current.agents
                        )
                    self.condition.notify_all()

                # summary() performs the terminal will-vote and candidate-choice
                # resolution synchronously before this round can be committed.
                committed_summary = current.summary()
                previous_metric = (
                    current.metrics[-2] if len(current.metrics) > 1 else metric
                )
                barrier_event = {
                    "event": "round_barrier_complete",
                    "round": round_number,
                    "all_operations_terminal": True,
                    "all_llm_results_interpreted": not society
                    or (
                        society.pending_calls == 0
                        and society.pending_interpretations == 0
                    ),
                    "mean_opinion_change": float(
                        getattr(metric, "mean_opinion", 0.0)
                    )
                    - float(getattr(previous_metric, "mean_opinion", 0.0)),
                    "candidate_poll_change": {
                        candidate_id: float(
                            getattr(metric, "candidate_poll_shares", {}).get(
                                candidate_id, 0.0
                            )
                        )
                        - float(
                            getattr(
                                previous_metric, "candidate_poll_shares", {}
                            ).get(candidate_id, 0.0)
                        )
                        for candidate_id in current.candidate_ids
                    },
                    "media": self._media_pipeline_outcomes(round_number),
                }
                current.events.append(barrier_event)
                committed_summary = current.summary()
                committed_summary["demographic_audit"] = deepcopy(
                    demographic_audit
                )

                with self.condition:
                    if round_number == current.rounds:
                        self.round_barrier["pending"]["final_ballots"] = 0
                        self.round_barrier["completed"]["final_ballots"] = len(
                            current.agents
                        )
                    self.round_barrier["status"] = "complete"
                    self.round_barrier["phase"] = "round_complete"
                    self.round_barrier["completed_at"] = datetime.now(
                        timezone.utc
                    ).isoformat()
                    self.summary = committed_summary
                    self.events = deepcopy(current.events)
                    self.population_metadata = deepcopy(metadata)
                    self.profile_catalog = deepcopy(catalog)
                    self.profile_state = persona_live_state(
                        current.agents, catalog, current.current_activities
                    )
                    self.llm_state = (
                        society.snapshot() if society else {"enabled": False}
                    )
                    self.updated_at = datetime.now(timezone.utc).isoformat()
                    self.condition.notify_all()
                self._persist_run_artifacts(
                    summary=committed_summary,
                    events=deepcopy(current.events),
                    status=(
                        "complete"
                        if round_number == current.rounds
                        else "running"
                    ),
                )
                self._wait_for_round_gate(round_number)

            final_summary = simulation.run(
                on_round=publish,
                before_round=self._prepare_round,
            )
            final_summary["demographic_audit"] = deepcopy(demographic_audit)
            with self.condition:
                self.summary = final_summary
                self.events = deepcopy(simulation.events)
                self.profile_state = persona_live_state(
                    simulation.agents, catalog, simulation.current_activities
                )
                self.status = "complete"
                self.round_barrier["status"] = "complete"
                self.round_barrier["phase"] = "run_complete"
                if society:
                    self.llm_state = society.snapshot()
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
            self._persist_run_artifacts(
                summary=final_summary,
                events=deepcopy(simulation.events),
                status="complete",
            )
            with self.condition:
                # Keep the live object available until the terminal exhaustive
                # trace has been serialized. Clearing it earlier produced a
                # complete run.json beside trace files from an older round.
                self.active_simulation = None
                self.condition.notify_all()
        except SimulationCancelled:
            with self.condition:
                self.status = "cancelled"
                self.active_simulation = None
                self.condition.notify_all()
            self._persist_run_artifacts(
                summary=deepcopy(self.summary),
                events=deepcopy(self.events),
                status="cancelled",
            )
        except Exception as error:  # The API must expose background-thread failures.
            diagnostic = f"{type(error).__name__}: {error}"
            with self.condition:
                self.status = "error"
                self.active_simulation = None
                self.error = diagnostic
                self.updated_at = datetime.now(timezone.utc).isoformat()
                self.condition.notify_all()
            self._persist_run_artifacts(
                summary=deepcopy(self.summary),
                events=deepcopy(self.events),
                status="error",
                error=diagnostic,
            )


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True).encode("utf-8")


def make_handler(live: LiveSimulation) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "SwarmLabDashboard/0.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, value: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = _json_bytes(value)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as error:
                raise ValueError("Invalid Content-Length header.") from error
            if length < 1 or length > 16_384:
                raise ValueError("JSON request body must be between 1 byte and 16 KB.")
            try:
                value = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("Request body must be valid UTF-8 JSON.") from error
            if not isinstance(value, dict):
                raise ValueError("Request body must be a JSON object.")
            return value

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/state":
                self._send_json(live.snapshot())
                return
            if path == "/api/profiles":
                self._send_json(live.profiles_snapshot())
                return
            if path == "/api/runs":
                self._send_json(live.recorded_runs())
                return
            static_files = {
                "/": live.dashboard_root / "index.html",
                "/index.html": live.dashboard_root / "index.html",
                "/styles.css": live.dashboard_root / "styles.css",
                "/app.js": live.dashboard_root / "app.js",
            }
            if path in static_files:
                self._send_file(static_files[path])
                return
            if path.startswith("/assets/"):
                candidate = (live.project_root / path.removeprefix("/assets/")).resolve()
                try:
                    candidate.relative_to(live.project_root.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate)
                return
            if path.startswith("/generated-media/"):
                relative = path.removeprefix("/generated-media/")
                candidate = (live.media_adapter.output_root / relative).resolve()
                try:
                    candidate.relative_to(live.media_adapter.output_root.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate)
                return
            if path.startswith("/persona-images/"):
                relative = path.removeprefix("/persona-images/")
                portrait_root = (
                    live.project_root / "runs/persona-portraits"
                ).resolve()
                candidate = (portrait_root / relative).resolve()
                try:
                    candidate.relative_to(portrait_root)
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate)
                return
            if path.startswith("/replay-media/"):
                relative = path.removeprefix("/replay-media/")
                pieces = relative.split("/", 1)
                if len(pieces) != 2:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    run_dir = live._resolve_recorded_run(pieces[0])
                    media_root = (run_dir / "media").resolve()
                    candidate = (run_dir / pieces[1]).resolve()
                    candidate.relative_to(media_root)
                except (ValueError, OSError):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(candidate)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/api/replay-load":
                try:
                    body = self._read_json()
                    raw_round = body.get("round")
                    replay_round = (
                        int(raw_round) if raw_round is not None else None
                    )
                except (ValueError, TypeError) as error:
                    self._send_json(
                        {"loaded": False, "message": str(error)},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                loaded, message = live.load_recorded_run(
                    str(body.get("run", "")),
                    replay_round,
                )
                self._send_json(
                    {"loaded": loaded, "message": message, "state": live.snapshot()},
                    HTTPStatus.OK if loaded else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/replay-step":
                try:
                    body = self._read_json()
                    delta = int(body.get("delta", 1))
                except (ValueError, TypeError) as error:
                    self._send_json(
                        {"stepped": False, "message": str(error)},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                stepped, message = live.step_recorded_run(delta)
                self._send_json(
                    {"stepped": stepped, "message": message, "state": live.snapshot()},
                    HTTPStatus.OK if stepped else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/replay-exit":
                changed = live.exit_recorded_run()
                self._send_json(
                    {
                        "changed": changed,
                        "message": "Exited recorded replay." if changed else "No replay is loaded.",
                        "state": live.snapshot(),
                    },
                    HTTPStatus.OK if changed else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/replay":
                started = live.start()
                self._send_json(
                    {"started": started, "state": live.snapshot()},
                    HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/toggle-pause":
                changed = live.toggle_pause()
                self._send_json(
                    {"changed": changed, "state": live.snapshot()},
                    HTTPStatus.OK if changed else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/step":
                changed = live.step_once()
                self._send_json(
                    {"changed": changed, "state": live.snapshot()},
                    HTTPStatus.OK if changed else HTTPStatus.CONFLICT,
                )
                return
            if path == "/api/custom-event":
                try:
                    body = self._read_json()
                except ValueError as error:
                    self._send_json(
                        {"queued": False, "message": str(error)},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                queued, message, event = live.queue_raw_custom_event(
                    str(body.get("description", ""))
                )
                state = live.snapshot()
                status = HTTPStatus.ACCEPTED if queued else HTTPStatus.CONFLICT
                self._send_json(
                    {
                        "queued": queued,
                        "message": message,
                        "event": event,
                        "state": state,
                    },
                    status,
                )
                return
            if path == "/api/custom-event-luna":
                try:
                    body = self._read_json()
                except ValueError as error:
                    self._send_json(
                        {"queued": False, "message": str(error)},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                queued, message, event = live.queue_custom_event(
                    str(body.get("description", ""))
                )
                state = live.snapshot()
                if queued:
                    status = HTTPStatus.ACCEPTED
                elif state.get("custom_event", {}).get("status") == "error":
                    status = HTTPStatus.BAD_GATEWAY
                else:
                    status = HTTPStatus.CONFLICT
                self._send_json(
                    {
                        "queued": queued,
                        "message": message,
                        "event": event,
                        "state": state,
                    },
                    status,
                )
                return
            if path == "/api/custom-media":
                try:
                    body = self._read_json()
                except ValueError as error:
                    self._send_json(
                        {"queued": False, "message": str(error)},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                queued, message, event = live.queue_custom_media(
                    str(body.get("description", ""))
                )
                state = live.snapshot()
                if queued:
                    status = HTTPStatus.ACCEPTED
                elif state.get("live_media", {}).get("status") == "error":
                    status = HTTPStatus.BAD_GATEWAY
                else:
                    status = HTTPStatus.CONFLICT
                self._send_json(
                    {
                        "queued": queued,
                        "message": message,
                        "event": event,
                        "state": state,
                    },
                    status,
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return DashboardHandler


def serve_dashboard(
    *,
    population_path: Path,
    scenario_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    tick_seconds: float = 4.0,
    llm_api_path: Path | None = None,
    enable_llm_agents: bool = False,
    enable_live_media: bool = False,
    enable_persona_images: bool = False,
    auto_start: bool = True,
) -> None:
    project_root = Path(__file__).resolve().parents[2]
    live = LiveSimulation(
        population_path=population_path.resolve(),
        scenario_path=scenario_path.resolve(),
        tick_seconds=tick_seconds,
        project_root=project_root,
        llm_api_path=llm_api_path,
        auto_generate_media=False,
        enable_llm_agents=enable_llm_agents,
        media_generation_enabled=enable_live_media,
        enable_persona_images=enable_persona_images,
    )
    server = ThreadingHTTPServer((host, port), make_handler(live))
    if auto_start:
        live.start()
    print(f"SwarmLab dashboard: http://{host}:{server.server_port}")
    if not auto_start:
        print("Replay-only startup; load a recorded trace or click New live run.")
    print("Synthetic simulation only; press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def pregenerate_media_cache(
    *,
    scenario_path: Path,
    llm_api_path: Path | None = None,
    project_root: Path | None = None,
    max_attempts: int = 3,
    allow_missing: bool = False,
    only: list[str] | None = None,
) -> dict[str, Any]:
    """Build GPT Image 2 artifacts without starting Luna or the simulation server."""

    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    live = LiveSimulation(
        population_path=scenario_path.resolve(),  # Not read by media-only pre-generation.
        scenario_path=scenario_path.resolve(),
        tick_seconds=0,
        project_root=root,
        llm_api_path=llm_api_path,
        auto_generate_media=True,
        enable_llm_agents=False,
        media_generation_enabled=True,
    )
    live.media_adapter.max_attempts = max(1, min(5, int(max_attempts)))
    state = live.pregenerate_media(
        allow_missing=allow_missing,
        only_ids=set(str(value) for value in only) if only is not None else None,
    )
    state["media"]["cache_manifest"] = (
        str(live.media_cache_path) if live.media_cache_path else None
    )
    return state


def load_cached_media_assets(
    *,
    scenario_path: Path,
    project_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Read pre-generated image assets without starting providers or simulation."""

    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    live = LiveSimulation(
        population_path=scenario_path.resolve(),
        scenario_path=scenario_path.resolve(),
        tick_seconds=0,
        project_root=root,
        llm_api_path=root.parent / "llm-api",
        auto_generate_media=False,
        enable_llm_agents=False,
        media_generation_enabled=False,
    )
    return live._llm_media_assets()
