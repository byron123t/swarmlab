from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .media import GPTImage2Adapter, GeneratedMedia


PERSONA_PORTRAIT_SCHEMA = "swarmlab-persona-portraits-v1"
_SAFE_PART = re.compile(r"[^a-zA-Z0-9_-]+")

DEFAULT_CAMERA_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "sigma-85-shallow",
        "prompt": "Sigma 85mm f/1.4 portrait photography; shallow natural depth of field",
        "weight": 4.0,
    },
    {
        "id": "sigma-85-context",
        "prompt": "Sigma 85mm f/8 portrait photography; the environmental background remains legible",
        "weight": 3.0,
    },
    {
        "id": "sigma-24-wide",
        "prompt": "Sigma 24mm f/8 environmental portrait; natural wider-angle context without facial distortion",
        "weight": 2.0,
    },
    {
        "id": "sigma-24-motion",
        "prompt": "Sigma 24mm f/8, 1/10s shutter speed; slight authentic background motion blur while the face remains recognizable",
        "weight": 1.0,
    },
    {
        "id": "sigma-24-sharp",
        "prompt": "Sigma 24 mm f/8, 1/1000 sec shutter speed; crisp natural motion and environmental detail",
        "weight": 2.0,
    },
    {
        "id": "canon-telephoto",
        "prompt": "Canon EOS Digital Rebel XTi, 100-300 mm Canon f/5.6, exposure time: 1/160, ISO 400; candid telephoto portrait",
        "weight": 2.0,
    },
    {
        "id": "phone-candid",
        "prompt": "2.0 mm, LG-H872, Aperture ƒ/.24, Exposure Time 1/24 Sec; ordinary candid phone photograph",
        "weight": 2.0,
    },
    {
        "id": "sepia-photo",
        "prompt": "Sepia photograph with authentic tonal variation and fine photographic grain",
        "weight": 0.6,
    },
    {
        "id": "autochrome-photo",
        "prompt": "Autochrome photograph with restrained natural color, fine grain, and realistic skin texture",
        "weight": 0.6,
    },
)


def _read_object(path: Path, label: str) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _clean(value: object) -> str:
    return str(value or "").replace("_", " ").strip()


def _list_text(value: object, limit: int = 5) -> str:
    if not isinstance(value, list):
        return ""
    return ", ".join(_clean(item) for item in value[:limit] if _clean(item))


def _race_label(value: object) -> str:
    normalized = str(value or "").lower()
    labels = {
        "black_alone": "Black",
        "asian_alone": "Asian",
        "white_alone": "White",
        "american_indian_alaska_native_alone": "American Indian or Alaska Native",
        "native_hawaiian_pacific_islander_alone": "Native Hawaiian or Pacific Islander",
        "two_or_more_races": "multiracial",
        "some_other_race_alone": "another configured racial background",
    }
    return labels.get(normalized, _clean(value))


def load_portrait_inputs(
    scenario_path: Path,
    *,
    catalog_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    scenario_path = scenario_path.resolve()
    scenario = _read_object(scenario_path, "scenario")
    configured = catalog_path or (
        Path(str(scenario["persona_catalog"]))
        if scenario.get("persona_catalog")
        else None
    )
    if configured is None:
        raise ValueError(
            "persona portrait generation requires scenario.persona_catalog or --catalog"
        )
    if not configured.is_absolute():
        configured = scenario_path.parent / configured
    configured = configured.resolve()
    catalog = _read_object(configured, "persona catalog")
    profiles = [
        profile
        for profile in catalog.get("profiles", [])
        if isinstance(profile, Mapping) and profile.get("id")
    ]
    if not profiles:
        raise ValueError("persona catalog must contain at least one profile")
    return scenario, catalog, configured


def portrait_configuration(scenario: Mapping[str, Any]) -> dict[str, Any]:
    media = _mapping(scenario.get("media"))
    portraits = _mapping(scenario.get("persona_portraits"))
    generator = {
        **dict(_mapping(media.get("generator"))),
        **dict(_mapping(portraits.get("generator"))),
    }
    generator["output_root"] = "runs/persona-portraits"
    defaults = {
        "size": "1024x1024",
        "quality": "medium",
        "output_format": "jpeg",
        **dict(_mapping(portraits.get("defaults"))),
    }
    raw_presets = portraits.get("camera_presets")
    if isinstance(raw_presets, list) and raw_presets:
        presets = []
        for index, raw in enumerate(raw_presets):
            if isinstance(raw, str):
                presets.append({"id": f"configured-{index + 1}", "prompt": raw})
            elif isinstance(raw, Mapping) and raw.get("prompt"):
                presets.append(
                    {
                        "id": str(raw.get("id", f"configured-{index + 1}")),
                        "prompt": str(raw["prompt"]),
                        "weight": max(0.0, float(raw.get("weight", 1.0))),
                    }
                )
    else:
        presets = [dict(value) for value in DEFAULT_CAMERA_PRESETS]
    return {
        "load_in_dashboard": bool(portraits.get("load_in_dashboard", False)),
        "generator": generator,
        "defaults": defaults,
        "camera_presets": presets,
    }


def select_camera_preset(
    profile_id: str,
    presets: Sequence[Mapping[str, Any]],
    *,
    requested: str | None = None,
) -> dict[str, Any]:
    if not presets:
        raise ValueError("persona portrait camera_presets cannot be empty")
    if requested:
        selected = next(
            (preset for preset in presets if str(preset.get("id")) == requested),
            None,
        )
        if selected is None:
            available = ", ".join(str(preset.get("id")) for preset in presets)
            raise ValueError(
                f"unknown camera preset {requested!r}; choose one of: {available}"
            )
        return dict(selected)
    weights = [max(0.0, float(preset.get("weight", 1.0))) for preset in presets]
    total = sum(weights)
    if total <= 0:
        raise ValueError("persona portrait camera preset weights must include a positive value")
    digest = hashlib.sha256(profile_id.encode("utf-8")).digest()
    draw = int.from_bytes(digest[:8], "big") / float(2**64) * total
    cumulative = 0.0
    for preset, weight in zip(presets, weights):
        cumulative += weight
        if draw < cumulative:
            return dict(preset)
    return dict(presets[-1])


def build_persona_portrait_prompt(
    profile: Mapping[str, Any],
    *,
    locale: Mapping[str, Any] | None = None,
    camera_preset: Mapping[str, Any],
) -> str:
    demographics = _mapping(profile.get("demographics"))
    identity = _mapping(profile.get("identity_and_life_stage"))
    work = _mapping(profile.get("work_and_resources"))
    household = _mapping(profile.get("household"))
    pets = _mapping(profile.get("pets"))
    home = _mapping(profile.get("home"))
    preferences = _mapping(profile.get("preferences"))
    routine = _mapping(profile.get("daily_routine"))
    relationships = _mapping(profile.get("relationships"))
    locale = _mapping(locale)
    exact_age = identity.get("synthetic_exact_age")
    age = f"approximately age {exact_age}" if exact_age else _clean(
        demographics.get("age_band", "adult")
    )
    demographic_details = ", ".join(
        value
        for value in (
            age,
            _clean(demographics.get("sex")),
            _race_label(demographics.get("race")),
            (
                "Hispanic or Latino"
                if demographics.get("hispanic") == "yes"
                else ""
            ),
        )
        if value
    )
    household_details = (
        f"household of {household.get('household_size', 'an unspecified number')}; "
        f"{household.get('children_at_home', 0)} children at home; "
        f"{pets.get('dogs', 0)} dogs and {pets.get('cats', 0)} cats"
    )
    home_details = ", ".join(
        value
        for value in (
            _clean(home.get("tenure")),
            _clean(home.get("housing_type")),
            _clean(home.get("approximate_era")),
            _clean(home.get("neighborhood_area")),
        )
        if value
    )
    routine_details = "; ".join(
        value
        for value in (
            _clean(routine.get("weekday_morning")),
            _clean(routine.get("weekday_afternoon")),
            _clean(routine.get("weekday_evening")),
        )
        if value
    )
    story = " ".join(str(profile.get("life_story", "")).split())[:700]
    profile_id = str(profile.get("id", "synthetic-persona"))
    return "\n".join(
        [
            "Use case: photorealistic-natural",
            "Asset type: square synthetic resident profile picture for a simulation dashboard",
            "Primary request: create a believable photograph of one ordinary fictional adult who could plausibly match the supplied synthetic resident profile; this person must not resemble or reproduce any known real person",
            f"Scene/backdrop: understated everyday setting in {_clean(locale.get('jurisdiction') or locale.get('name') or 'the configured locale')}; use the home, neighborhood, work, and routine details only as subtle environmental cues",
            f"Subject: one fictional adult; {demographic_details}; life stage {_clean(identity.get('life_stage'))}; occupation {_clean(work.get('occupation'))}",
            f"Profile grounding — household: {household_details}",
            f"Profile grounding — home: {home_details}",
            f"Profile grounding — interests: {_list_text(profile.get('issue_interests'))}",
            f"Profile grounding — preferred city aesthetic: {_clean(preferences.get('city_aesthetic'))}",
            f"Profile grounding — shopping and transport: {_clean(preferences.get('shopping_pattern'))}; {_clean(preferences.get('transport_pattern'))}",
            f"Profile grounding — routine: {routine_details}",
            f"Profile grounding — social context: {_clean(relationships.get('social_circle'))}",
            f"Profile grounding — fictional life summary: {story}",
            "Style/medium: genuinely photorealistic, unretouched everyday photography; visible pores, age-appropriate lines, natural asymmetry, flyaway hair, ordinary fabric texture, and plausible imperfect lighting",
            "Composition/framing: square head-and-shoulders or environmental half-length portrait, eye-level, relaxed expression, natural gaze, subject clearly readable at small dashboard size",
            f"Camera treatment: {camera_preset.get('prompt', '')}",
            "Lighting/mood: available window light or believable outdoor ambient light; approachable, individual, and unstaged rather than glossy stock photography",
            "Constraints: one adult only; use profile facts as grounding without caricature or demographic stereotypes; ordinary non-branded clothing appropriate to the work and routine; no beautification, no political signs, no candidate material, no campaign imagery, no flags, no logos, no text, no watermark",
            "Avoid: celebrity resemblance, public-figure resemblance, glamour retouching, plastic skin, uncanny symmetry, exaggerated expressions, costume-like clothing, extra people, visible names, badges, captions, or UI elements",
            f"Internal profile reference only, never render this as text: {profile_id}",
        ]
    )


def _visual_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "id",
        "demographics",
        "identity_and_life_stage",
        "work_and_resources",
        "household",
        "pets",
        "home",
        "preferences",
        "daily_routine",
        "relationships",
        "issue_interests",
        "life_story",
    )
    return {field: deepcopy(profile.get(field)) for field in fields}


def portrait_fingerprint(
    catalog: Mapping[str, Any],
    scenario: Mapping[str, Any],
    config: Mapping[str, Any],
) -> str:
    profiles = sorted(
        (
            _visual_profile(profile)
            for profile in catalog.get("profiles", [])
            if isinstance(profile, Mapping) and profile.get("id")
        ),
        key=lambda profile: str(profile.get("id")),
    )
    payload = {
        "schema": PERSONA_PORTRAIT_SCHEMA,
        "profiles": profiles,
        "locale": scenario.get("locale", {}),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def portrait_cache_paths(
    project_root: Path,
    fingerprint: str,
) -> tuple[Path, int]:
    run_id = int(fingerprint[:8], 16)
    root = project_root.resolve() / "runs/persona-portraits" / f"run-{run_id}"
    return root / "manifest.json", run_id


def _safe_portrait_id(profile_id: str) -> str:
    cleaned = _SAFE_PART.sub("-", profile_id).strip("-")[:36] or "persona"
    digest = hashlib.sha256(profile_id.encode("utf-8")).hexdigest()[:10]
    return f"portrait-{cleaned}-{digest}"


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_matching_manifest(path: Path, fingerprint: str) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        manifest = _read_object(path, "persona portrait manifest")
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if manifest.get("fingerprint") != fingerprint:
        return {}
    return manifest


def pregenerate_persona_portraits(
    *,
    scenario_path: Path,
    llm_api_path: Path | None = None,
    project_root: Path | None = None,
    catalog_path: Path | None = None,
    max_attempts: int = 3,
    allow_missing: bool = False,
    force: bool = False,
    limit: int | None = None,
    only: Sequence[str] | None = None,
    camera_preset: str | None = None,
    size: str | None = None,
    quality: str | None = None,
    concurrency: int = 1,
    dry_run: bool = False,
    adapter: GPTImage2Adapter | None = None,
) -> dict[str, Any]:
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    scenario, catalog, resolved_catalog_path = load_portrait_inputs(
        scenario_path, catalog_path=catalog_path
    )
    config = portrait_configuration(scenario)
    if size:
        config["defaults"]["size"] = size
    if quality:
        config["defaults"]["quality"] = quality
    fingerprint = portrait_fingerprint(catalog, scenario, config)
    manifest_path, run_id = portrait_cache_paths(root, fingerprint)
    manifest = _load_matching_manifest(manifest_path, fingerprint) or {
        "schema": PERSONA_PORTRAIT_SCHEMA,
        "fingerprint": fingerprint,
        "scenario_file": str(Path(scenario_path).resolve()),
        "persona_catalog_file": str(resolved_catalog_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": {},
    }
    items = manifest.setdefault("items", {})
    profiles = [
        dict(profile)
        for profile in catalog.get("profiles", [])
        if isinstance(profile, Mapping) and profile.get("id")
    ]
    requested_ids = set(str(value) for value in (only or []))
    if requested_ids:
        known_ids = {str(profile["id"]) for profile in profiles}
        unknown = sorted(requested_ids - known_ids)
        if unknown:
            raise ValueError("unknown persona IDs: " + ", ".join(unknown))
        profiles = [
            profile for profile in profiles if str(profile["id"]) in requested_ids
        ]
    profiles.sort(key=lambda profile: str(profile["id"]))
    if limit is not None:
        profiles = profiles[: max(0, int(limit))]
    prompts: list[dict[str, Any]] = []
    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for profile in profiles:
        profile_id = str(profile["id"])
        preset = select_camera_preset(
            profile_id,
            config["camera_presets"],
            requested=camera_preset,
        )
        prompt = build_persona_portrait_prompt(
            profile,
            locale=_mapping(scenario.get("locale")),
            camera_preset=preset,
        )
        spec = {
            "id": _safe_portrait_id(profile_id),
            "prompt": prompt,
            "prompt_mode": "persona_portrait",
            "size": str(config["defaults"].get("size", "1024x1024")),
            "quality": str(config["defaults"].get("quality", "medium")),
            "output_format": str(
                config["defaults"].get("output_format", "jpeg")
            ),
        }
        prompts.append(
            {
                "persona_id": profile_id,
                "alias": profile.get("alias"),
                "camera_preset": preset,
                "prompt": prompt,
            }
        )
        cached = items.get(profile_id, {})
        cached_path = Path(str(cached.get("artifact_path", "")))
        if cached_path and not cached_path.is_absolute():
            cached_path = root / cached_path
        if (
            not force
            and cached.get("status") == "ready"
            and cached_path.is_file()
            and cached_path.stat().st_size
        ):
            continue
        jobs.append((profile, {**spec, "camera_preset": preset}))
    if dry_run:
        return {
            "schema": PERSONA_PORTRAIT_SCHEMA,
            "status": "dry_run",
            "fingerprint": fingerprint,
            "manifest": str(manifest_path),
            "configured_profiles": len(catalog.get("profiles", [])),
            "selected_profiles": len(profiles),
            "pending_generation": len(jobs),
            "prompts": prompts,
        }

    image_adapter = adapter or GPTImage2Adapter(
        root,
        llm_api_path,
        config["generator"],
    )
    image_adapter.max_attempts = max(1, min(5, int(max_attempts)))
    available, reason = image_adapter.available()
    if not available:
        raise RuntimeError(str(reason))

    def generate_one(
        profile: Mapping[str, Any], spec: Mapping[str, Any]
    ) -> tuple[str, GeneratedMedia | None, str | None, int]:
        profile_id = str(profile["id"])
        outer_attempts = (
            1
            if image_adapter.backend == "litellm"
            else max(1, min(5, int(max_attempts)))
        )
        last_error: Exception | None = None
        for attempt in range(1, outer_attempts + 1):
            try:
                return profile_id, image_adapter.generate(spec, run_id), None, attempt
            except Exception as error:  # provider errors are recorded per persona
                last_error = error
                if attempt < outer_attempts:
                    time.sleep(min(10.0, 1.5 * (2 ** (attempt - 1))))
        return (
            profile_id,
            None,
            f"{type(last_error).__name__}: {last_error}",
            outer_attempts,
        )

    generated = 0
    failed: list[str] = []
    worker_count = max(1, min(8, int(concurrency)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_jobs = {
            pool.submit(generate_one, profile, spec): (profile, spec)
            for profile, spec in jobs
        }
        for future in as_completed(future_jobs):
            profile, spec = future_jobs[future]
            profile_id, result, error, attempts = future.result()
            preset = dict(_mapping(spec.get("camera_preset")))
            row: dict[str, Any] = {
                "persona_id": profile_id,
                "alias": profile.get("alias"),
                "camera_preset": preset,
                "prompt": spec["prompt"],
                "prompt_sha256": hashlib.sha256(
                    str(spec["prompt"]).encode("utf-8")
                ).hexdigest(),
                "attempts": attempts,
                "model": image_adapter.model,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if result is None:
                row.update(status="error", error=error)
                failed.append(profile_id)
            else:
                relative_path = result.path.resolve().relative_to(root)
                public_relative = result.path.resolve().relative_to(
                    root / "runs/persona-portraits"
                )
                row.update(
                    status="ready",
                    error=None,
                    artifact_path=str(relative_path),
                    portrait_url="/persona-images/" + public_relative.as_posix(),
                    bytes=result.path.stat().st_size,
                )
                generated += 1
            items[profile_id] = row
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            _write_manifest(manifest_path, manifest)
    ready = sum(
        isinstance(row, Mapping) and row.get("status") == "ready"
        for row in items.values()
    )
    result = {
        "schema": PERSONA_PORTRAIT_SCHEMA,
        "status": "complete" if not failed else "complete_with_missing",
        "fingerprint": fingerprint,
        "manifest": str(manifest_path),
        "configured_profiles": len(catalog.get("profiles", [])),
        "selected_profiles": len(profiles),
        "generated": generated,
        "reused": max(0, len(profiles) - len(jobs)),
        "ready": ready,
        "failed": failed,
        "items": items,
    }
    if failed and not allow_missing:
        raise RuntimeError(
            f"persona portrait generation failed for {len(failed)} profile(s): "
            + ", ".join(failed[:5])
            + ("; rerun to resume or use --allow-missing" if len(failed) <= 5 else "…; rerun to resume or use --allow-missing")
        )
    return result


def load_cached_persona_portraits(
    *,
    scenario_path: Path,
    project_root: Path | None = None,
    catalog_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    scenario, catalog, _resolved_catalog = load_portrait_inputs(
        scenario_path, catalog_path=catalog_path
    )
    config = portrait_configuration(scenario)
    fingerprint = portrait_fingerprint(catalog, scenario, config)
    manifest_path, _run_id = portrait_cache_paths(root, fingerprint)
    manifest = _load_matching_manifest(manifest_path, fingerprint)
    result: dict[str, dict[str, Any]] = {}
    portrait_root = (root / "runs/persona-portraits").resolve()
    for profile_id, raw in _mapping(manifest.get("items")).items():
        if not isinstance(raw, Mapping) or raw.get("status") != "ready":
            continue
        path = Path(str(raw.get("artifact_path", "")))
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        try:
            path.relative_to(portrait_root)
        except ValueError:
            continue
        if not path.is_file() or not path.stat().st_size:
            continue
        result[str(profile_id)] = {
            "portrait_url": str(raw.get("portrait_url")),
            "portrait_model": raw.get("model"),
            "portrait_camera_preset": deepcopy(raw.get("camera_preset")),
            "portrait_synthetic": True,
        }
    return result


def attach_cached_persona_portraits(
    catalog: Mapping[str, Any],
    portraits: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    result = deepcopy(dict(catalog))
    attached = 0
    for profile in result.get("profiles", []):
        if not isinstance(profile, dict):
            continue
        portrait = portraits.get(str(profile.get("id", "")))
        if not portrait:
            continue
        profile.update(deepcopy(dict(portrait)))
        attached += 1
    result["persona_portraits"] = {
        "enabled": bool(portraits),
        "attached": attached,
        "synthetic": True,
    }
    return result
