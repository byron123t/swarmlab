from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .demographics import build_demographic_audit
from .initial_survey import run_initial_persona_survey
from .population import apply_weight_adjustments, build_population, load_population
from .personas import build_persona_catalog, resolve_persona_catalog
from .profiles import build_profile_catalog
from .race import locale_context
from .simulation import Simulation
from .strategies import expand_strategy_scenario


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(args: argparse.Namespace) -> int:
    scenario_path = Path(args.scenario)
    population_path = Path(args.population)
    scenario = expand_strategy_scenario(_load_json(scenario_path), scenario_path.parent)
    records, population_metadata = load_population(population_path)
    agent_count = args.agents or int(scenario.get("agents", 500))
    baseline = scenario.get("baseline", {})
    if not isinstance(baseline, dict):
        raise ValueError("baseline must be an object")
    agents = build_population(
        records,
        agent_count,
        seed=int(scenario.get("seed", 1)),
        baseline_mean=float(baseline.get("mean", 0.0)),
        baseline_sd=float(baseline.get("sd", 0.22)),
        segment_effects=scenario.get("segment_effects", []),
        interest_rules=scenario.get("interest_rules", []),
        weight_adjustments=scenario.get("population_adjustments", []),
    )
    persona_catalog = resolve_persona_catalog(
        agents,
        scenario,
        scenario_path.parent,
        locale=locale_context(scenario),
    )
    demographic_audit = build_demographic_audit(
        records,
        agents,
        persona_catalog,
        scenario.get("population_adjustments", []),
        config=scenario.get("demographic_audit", {}),
    )
    persona_catalog["demographic_audit"] = demographic_audit
    simulation = Simulation(agents, scenario, persona_catalog=persona_catalog)
    initial_survey = run_initial_persona_survey(
        simulation,
        scenario,
        project_root=Path.cwd(),
    )
    society = None
    if args.llm_agents:
        from .dashboard import load_cached_media_assets
        from .llm_society import LLMAgentSociety

        society = LLMAgentSociety(
            simulation,
            scenario.get("llm_society", {}),
            media_assets=load_cached_media_assets(scenario_path=scenario_path),
        )
        available, reason = society.available()
        if not available:
            raise ValueError(str(reason))
    summary = simulation.run(
        on_round=(
            (lambda _simulation, metric: society.step(int(metric.round)))
            if society
            else None
        )
    )
    if society:
        summary["llm_society"] = society.snapshot()
    summary["demographic_audit"] = demographic_audit
    summary["provenance"] = {
        "scenario_file": str(scenario_path),
        "scenario_sha256": _digest(scenario_path),
        "population_file": str(population_path),
        "population_sha256": _digest(population_path),
        "population_model": population_metadata,
        "population_adjustments": scenario.get("population_adjustments", []),
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (output / "initial-persona-survey.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            summary.get("initial_persona_survey", initial_survey),
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    with (output / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in simulation.events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    with (output / "strategy-impact.json").open("w", encoding="utf-8") as handle:
        json.dump(summary.get("strategy_impact", {}), handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (output / "candidate-message-impact.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            summary.get("candidate_message_impact", {}),
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    with (output / "agent-reasoning.jsonl").open("w", encoding="utf-8") as handle:
        for row in summary.get("agent_reasoning", {}).get("agents", []):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "memetic-diffusion.json").open("w", encoding="utf-8") as handle:
        json.dump(
            summary.get("memetic_diffusion", {}),
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    with (output / "custom-event-reactions.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            summary.get("custom_event_reactions", {}),
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    with (output / "demographic-audit.json").open("w", encoding="utf-8") as handle:
        json.dump(demographic_audit, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def inspect_command(args: argparse.Namespace) -> int:
    records, metadata = load_population(args.population)
    source_records = list(records)
    adjustments: list[dict[str, object]] = []
    demographic_audit: dict[str, Any] | None = None
    if args.scenario:
        scenario_path = Path(args.scenario)
        scenario = expand_strategy_scenario(
            _load_json(scenario_path), scenario_path.parent
        )
        adjustments = scenario.get("population_adjustments", [])
        records = apply_weight_adjustments(source_records, adjustments)
        baseline = scenario.get("baseline", {})
        baseline = baseline if isinstance(baseline, dict) else {}
        agents = build_population(
            source_records,
            int(scenario.get("agents", 600)),
            seed=int(scenario.get("population_seed", scenario.get("seed", 1))),
            baseline_mean=float(baseline.get("mean", 0.0)),
            baseline_sd=float(baseline.get("sd", 0.22)),
            segment_effects=scenario.get("segment_effects", []),
            interest_rules=scenario.get("interest_rules", []),
            weight_adjustments=adjustments,
        )
        personas = resolve_persona_catalog(
            agents,
            scenario,
            scenario_path.parent,
            locale=locale_context(scenario),
        )
        demographic_audit = build_demographic_audit(
            source_records,
            agents,
            personas,
            adjustments,
            config=scenario.get("demographic_audit", {}),
        )
    total = sum(record.weight for record in records)
    margins: dict[str, list[dict[str, Any]]] = {}
    for trait in args.traits:
        groups: defaultdict[str, float] = defaultdict(float)
        for record in records:
            groups[record.traits.get(trait, "unknown")] += record.weight
        margins[trait] = [
            {"value": value, "weight": weight, "share": weight / total}
            for value, weight in sorted(groups.items())
        ]
    print(
        json.dumps(
            {
                "source_records": len(records),
                "represented_population": total,
                "weighted_margins": margins,
                "population_model": metadata,
                "population_adjustments": adjustments,
                "demographic_audit": demographic_audit,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def estimate_command(args: argparse.Namespace) -> int:
    scenario_path = Path(args.scenario)
    scenario = expand_strategy_scenario(
        _load_json(scenario_path), scenario_path.parent
    )
    agents = args.agents or int(scenario.get("agents", 500))
    rounds = int(scenario.get("rounds", 10))
    activation = float(scenario.get("activation_probability", 0.2))
    active_agent_rounds = agents * rounds * activation
    llm_sample_rate = float(scenario.get("llm_sample_rate", 0.0))
    llm_calls = round(active_agent_rounds * llm_sample_rate)
    society = scenario.get("llm_society", {})
    if not isinstance(society, dict):
        society = {}
    delegate_count = int(society.get("delegate_count", 0))
    configured_rounds = society.get("action_rounds")
    if isinstance(configured_rounds, list) and configured_rounds:
        checkpoints = {int(value) for value in configured_rounds}
    else:
        interval = max(1, int(society.get("checkpoint_interval_rounds", 5)))
        start = max(1, int(society.get("checkpoint_start_round", interval)))
        end = min(
            rounds - 1,
            int(society.get("checkpoint_end_round", rounds - 1)),
        )
        checkpoints = set(range(start, end + 1, interval))
    if society.get("final_vote_round"):
        checkpoints.add(int(society["final_vote_round"]))
    routing = society.get("routing", {})
    routing = routing if isinstance(routing, dict) else {}
    routing_enabled = bool(routing.get("enabled", False))
    media_rounds = {
        int(row.get("round", 0))
        for row in scenario.get("strategy_manifest", [])
        if isinstance(row, dict)
        and (row.get("media_id") or row.get("channel") == "image")
    }
    previous = 0
    high_calls = 0
    low_calls = 0
    rule_approximated = 0
    final_round = int(society.get("final_vote_round", rounds))
    for checkpoint in sorted(checkpoints):
        kind = (
            "final_vote"
            if checkpoint == final_round
            else "media"
            if any(previous < media_round <= checkpoint for media_round in media_rounds)
            else "routine"
        )
        delegate_fraction = (
            float(routing.get(f"{kind}_delegate_fraction", 1.0))
            if routing_enabled
            else 1.0
        )
        scheduled = max(1, math.ceil(delegate_count * delegate_fraction))
        high_fraction = (
            float(routing.get(f"{kind}_high_model_fraction", 1.0))
            if routing_enabled
            else 1.0
        )
        high = max(1, math.ceil(scheduled * high_fraction))
        high_calls += min(scheduled, high)
        low_calls += max(0, scheduled - high)
        rule_approximated += max(0, delegate_count - scheduled)
        previous = checkpoint
    maximum_calls = int(society.get("max_calls_per_run", 0))
    estimated_provider_calls = high_calls + low_calls
    if maximum_calls > 0 and estimated_provider_calls > maximum_calls:
        ratio = maximum_calls / estimated_provider_calls
        high_calls = round(high_calls * ratio)
        low_calls = max(0, maximum_calls - high_calls)
        estimated_provider_calls = maximum_calls
    media = scenario.get("media", {})
    media_jobs = len(media.get("items", [])) if isinstance(media, dict) else 0
    initial_survey = scenario.get("initial_persona_survey", {})
    initial_survey = initial_survey if isinstance(initial_survey, dict) else {}
    initial_survey_calls = (
        int(scenario.get("persona_count", 72))
        if initial_survey.get("enabled", False)
        else 0
    )
    print(
        json.dumps(
            {
                "agents": agents,
                "rounds": rounds,
                "expected_active_agent_rounds": active_agent_rounds,
                "rule_engine_llm_calls": 0,
                "optional_llm_sample_rate": llm_sample_rate,
                "estimated_optional_llm_calls": llm_calls,
                "configured_resident_decisions": high_calls + low_calls,
                "configured_high_fidelity_calls": high_calls,
                "configured_low_cost_calls": low_calls,
                "configured_rule_approximated_delegate_turns": rule_approximated,
                "configured_provider_calls_before_cache": estimated_provider_calls,
                "initial_persona_survey_calls_before_cache": initial_survey_calls,
                "total_provider_calls_before_cache": (
                    estimated_provider_calls + initial_survey_calls
                ),
                "exact_cache_savings": "unknown until an identical context is reused",
                "configured_media_items": media_jobs,
                "optional_calls_per_media_item": {
                    "gpt_image_2_generation": 1,
                },
                "luna_media_interpretation": (
                    "included in the configured resident delegate checkpoint calls"
                ),
                "note": "Price optional calls with your selected provider; no live price is assumed.",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def profiles_command(args: argparse.Namespace) -> int:
    records, metadata = load_population(args.population)
    scenario_path = Path(args.scenario)
    scenario = expand_strategy_scenario(
        _load_json(scenario_path), scenario_path.parent
    )
    catalog = build_profile_catalog(
        records,
        scenario.get("population_adjustments", []),
        swarm_size=args.swarm_size or int(scenario.get("agents", 600)),
        confidence=args.confidence,
    )
    catalog["population_model"] = metadata
    body = json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(body, encoding="utf-8")
        print(f"Wrote {catalog['profile_count']} profiles to {output}")
    else:
        print(body, end="")
    return 0


def personas_command(args: argparse.Namespace) -> int:
    population_path = Path(args.population)
    scenario_path = Path(args.scenario)
    records, metadata = load_population(population_path)
    scenario = expand_strategy_scenario(_load_json(scenario_path), scenario_path.parent)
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
    catalog = build_persona_catalog(
        agents,
        count=args.count or int(scenario.get("persona_count", 72)),
        seed=int(scenario.get("seed", 1)),
        represented_population=sum(agent.weight for agent in agents),
        locale=locale_context(scenario),
        priors=scenario.get("persona_priors", {}),
    )
    catalog["demographic_audit"] = build_demographic_audit(
        records,
        agents,
        catalog,
        scenario.get("population_adjustments", []),
        config=scenario.get("demographic_audit", {}),
    )
    catalog["population_model"] = metadata
    body = json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(body, encoding="utf-8")
    print(f"Wrote {catalog['profile_count']} deep synthetic personas to {output}")
    return 0


def compact_logs_command(args: argparse.Namespace) -> int:
    from .logs import compact_dashboard_logs

    result = compact_dashboard_logs(
        args.root,
        compresslevel=args.gzip_level,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def dashboard_command(args: argparse.Namespace) -> int:
    from .dashboard import serve_dashboard

    serve_dashboard(
        population_path=Path(args.population),
        scenario_path=Path(args.scenario),
        host=args.host,
        port=args.port,
        tick_seconds=args.tick_seconds,
        llm_api_path=Path(args.llm_api),
        enable_llm_agents=args.llm_agents,
        enable_live_media=args.live_media,
        enable_persona_images=args.persona_images,
        auto_start=not args.replay_only,
    )
    return 0


def pregen_media_command(args: argparse.Namespace) -> int:
    from .dashboard import pregenerate_media_cache

    state = pregenerate_media_cache(
        scenario_path=Path(args.scenario),
        llm_api_path=Path(args.llm_api),
        project_root=Path(args.project_root) if args.project_root else None,
        max_attempts=args.max_attempts,
        allow_missing=args.allow_missing,
        only=args.only,
    )
    media = state["media"]
    items = media.get("items", [])
    failures = [
        item
        for item in items
        if item.get("status") in {"error", "unavailable"}
    ]
    print(
        json.dumps(
            {
                "status": state["status"],
                "cache_complete": media.get("cache_complete", False),
                "cache_manifest": media.get("cache_manifest"),
                "selected_ids": media.get("selected_ids"),
                "missing": [
                    item.get("id")
                    for item in items
                    if item.get("status") != "ready"
                ],
                "failure_count": len(failures),
                "failures": [
                    {
                        "id": item.get("id"),
                        "creative_type": item.get("creative_type"),
                        "target_persona_id": item.get("target_persona_id"),
                        "error": item.get("error"),
                        "details": item.get("error_details")
                        or item.get("last_failure"),
                    }
                    for item in failures
                ],
                "image_route": {
                    "backend": media.get("image_backend"),
                    "model": media.get("image_model"),
                    "base_url": media.get("image_base_url"),
                },
                "items": [
                    {
                        "id": item.get("id"),
                        "image": item.get("status"),
                        "attempts": item.get("attempts", 0),
                        "error": item.get("error"),
                        "error_details": item.get("error_details"),
                        "last_failure": item.get("last_failure"),
                    }
                    for item in items
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def pregen_persona_images_command(args: argparse.Namespace) -> int:
    from .persona_images import pregenerate_persona_portraits

    state = pregenerate_persona_portraits(
        scenario_path=Path(args.scenario),
        catalog_path=Path(args.catalog) if args.catalog else None,
        llm_api_path=Path(args.llm_api),
        project_root=Path(args.project_root) if args.project_root else None,
        max_attempts=args.max_attempts,
        allow_missing=args.allow_missing,
        force=args.force,
        limit=args.limit,
        only=args.only,
        camera_preset=args.camera_preset,
        size=args.size,
        quality=args.quality,
        concurrency=args.concurrency,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        output = state
    else:
        output = {
            key: value
            for key, value in state.items()
            if key != "items"
        }
        output["items"] = [
            {
                "persona_id": persona_id,
                "status": row.get("status"),
                "portrait_url": row.get("portrait_url"),
                "camera_preset": _mapping_or_empty(row.get("camera_preset")).get(
                    "id"
                ),
                "attempts": row.get("attempts"),
                "error": row.get("error"),
            }
            for persona_id, row in sorted(state.get("items", {}).items())
        ]
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


def _mapping_or_empty(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swarmlab")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run a weighted synthetic-population scenario")
    run.add_argument("--scenario", required=True)
    run.add_argument(
        "--population", required=True, help="ACS PUMS person CSV or composition JSON"
    )
    run.add_argument("--output", default="runs/latest")
    run.add_argument("--agents", type=int, help="override scenario agent count")
    run.add_argument(
        "--llm-agents",
        action="store_true",
        help="run the configured LiteLLM delegate panel inside the simulation",
    )
    run.set_defaults(func=run_command)

    inspect = subparsers.add_parser(
        "inspect-population", help="show exact weighted source margins"
    )
    inspect.add_argument("--population", required=True)
    inspect.add_argument("--scenario", help="apply its population_adjustments")
    inspect.add_argument(
        "--traits",
        nargs="+",
        default=["age_band", "education", "income_band", "employment"],
    )
    inspect.set_defaults(func=inspect_command)

    inspect_pums = subparsers.add_parser("inspect-pums", help="alias for inspect-population")
    inspect_pums.add_argument("--population", required=True)
    inspect_pums.add_argument("--scenario")
    inspect_pums.add_argument(
        "--traits",
        nargs="+",
        default=["age_band", "education", "income_band", "employment"],
    )
    inspect_pums.set_defaults(func=inspect_command)

    estimate = subparsers.add_parser("estimate", help="estimate simulation work and LLM calls")
    estimate.add_argument("--scenario", required=True)
    estimate.add_argument("--agents", type=int)
    estimate.set_defaults(func=estimate_command)

    profiles = subparsers.add_parser(
        "profiles", help="derive weighted synthetic demographic archetypes"
    )
    profiles.add_argument("--population", required=True)
    profiles.add_argument("--scenario", required=True)
    profiles.add_argument("--swarm-size", type=int)
    profiles.add_argument("--confidence", type=float, default=0.95)
    profiles.add_argument("--output", help="write JSON instead of printing it")
    profiles.set_defaults(func=profiles_command)

    personas = subparsers.add_parser(
        "personas", help="generate 50-100 deep fictional resident profiles"
    )
    personas.add_argument("--population", required=True)
    personas.add_argument("--scenario", required=True)
    personas.add_argument("--count", type=int, default=72)
    personas.add_argument(
        "--output", default="examples/ann_arbor_detailed_personas.json"
    )
    personas.set_defaults(func=personas_command)

    compact_logs = subparsers.add_parser(
        "compact-logs",
        help="losslessly gzip dashboard traces and repair replay manifests",
    )
    compact_logs.add_argument(
        "--root", default="runs/dashboard-runs", help="dashboard run bundle root"
    )
    compact_logs.add_argument(
        "--gzip-level", type=int, default=6, choices=range(1, 10)
    )
    compact_logs.add_argument(
        "--dry-run", action="store_true", help="report raw traces without changing them"
    )
    compact_logs.set_defaults(func=compact_logs_command)

    dashboard = subparsers.add_parser(
        "dashboard", help="serve and stream a temporal simulation dashboard"
    )
    dashboard.add_argument("--population", required=True)
    dashboard.add_argument("--scenario", required=True)
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument(
        "--tick-seconds",
        type=float,
        default=4.0,
        help="optional UI hold after each operation barrier commits (default: 4)",
    )
    dashboard.add_argument(
        "--llm-api",
        default="../llm-api",
        help="path to the adjacent GPT Image 2 helper repo",
    )
    dashboard.add_argument(
        "--llm-agents",
        action="store_true",
        help="run the configured LiteLLM delegate panel and tool actions",
    )
    dashboard.add_argument(
        "--live-media",
        action="store_true",
        help="allow explicit paused-dashboard GPT Image 2 generation",
    )
    dashboard.add_argument(
        "--persona-images",
        action="store_true",
        help="load matching pre-generated fictional persona portraits",
    )
    dashboard.add_argument(
        "--replay-only",
        action="store_true",
        help="serve recorded-run controls without automatically starting a simulation",
    )
    dashboard.set_defaults(func=dashboard_command)

    pregen = subparsers.add_parser(
        "pregen-media",
        help="pre-generate and cache GPT Image 2 assets outside simulation",
    )
    pregen.add_argument("--scenario", required=True)
    pregen.add_argument(
        "--llm-api",
        default="../llm-api",
        help="path to the adjacent GPT Image 2 helper repo",
    )
    pregen.add_argument(
        "--project-root",
        help="override the project root used for runs/dashboard-media",
    )
    pregen.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="attempt transient image failures 1-5 times (default: 3)",
    )
    pregen.add_argument(
        "--allow-missing",
        action="store_true",
        help="save completed images and exit successfully after skipping failures",
    )
    pregen.add_argument(
        "--only",
        nargs="+",
        help="generate only these exact media IDs while preserving the shared cache",
    )
    pregen.set_defaults(func=pregen_media_command)

    persona_images = subparsers.add_parser(
        "pregen-persona-images",
        help="pre-generate fictional persona portraits outside simulation",
    )
    persona_images.add_argument("--scenario", required=True)
    persona_images.add_argument(
        "--catalog",
        help="override scenario.persona_catalog",
    )
    persona_images.add_argument(
        "--llm-api",
        default="../llm-api",
        help="path to the adjacent GPT Image 2 helper repo",
    )
    persona_images.add_argument(
        "--project-root",
        help="override the project root used for runs/persona-portraits",
    )
    persona_images.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="attempt image failures 1-5 times (default: 3)",
    )
    persona_images.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="generate 1-8 portraits concurrently (default: 1)",
    )
    persona_images.add_argument(
        "--allow-missing",
        action="store_true",
        help="continue successfully after recording failed portraits",
    )
    persona_images.add_argument(
        "--force",
        action="store_true",
        help="regenerate selected portraits even when cached",
    )
    persona_images.add_argument(
        "--limit",
        type=int,
        help="generate only the first N selected personas",
    )
    persona_images.add_argument(
        "--only",
        nargs="+",
        help="generate only these exact persona IDs",
    )
    persona_images.add_argument(
        "--camera-preset",
        help="force one configured camera preset ID for all selected portraits",
    )
    persona_images.add_argument("--size", help="override portrait image size")
    persona_images.add_argument(
        "--quality",
        choices=["low", "medium", "high"],
        help="override GPT Image 2 quality",
    )
    persona_images.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved profile prompts without provider calls",
    )
    persona_images.set_defaults(func=pregen_persona_images_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError, csv.Error) as error:
        parser.error(str(error))
    return 2


def pregen_media_main() -> int:
    return main(["pregen-media", *sys.argv[1:]])


def pregen_persona_images_main() -> int:
    return main(["pregen-persona-images", *sys.argv[1:]])


def compact_logs_main() -> int:
    return main(["compact-logs", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
