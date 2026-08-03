import gzip
import json
import unittest
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from swarmlab.dashboard import LiveSimulation
from swarmlab.media import MediaGenerationError
from swarmlab.models import PopulationRecord
from swarmlab.population import build_population
from swarmlab.simulation import Simulation


ROOT = Path(__file__).resolve().parents[1]


class DashboardTest(unittest.TestCase):
    def make_live(self, *, auto_media=False):
        return LiveSimulation(
            ROOT / "examples" / "ann_arbor_population.json",
            ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
            4.0,
            ROOT,
            ROOT / "../llm-api",
            auto_generate_media=auto_media,
        )

    def test_manual_step_budget_advances_one_paused_round(self):
        live = self.make_live()
        live.status = "paused"
        live.paused = True
        self.assertTrue(live.step_once())
        self.assertEqual(live.step_budget, 1)
        self.assertTrue(live.paused)

    def test_dashboard_exposes_balanced_creatives_events_and_grounding(self):
        live = self.make_live()
        state = live.snapshot()
        self.assertEqual(len(state["scenario"]["strategy_manifest"]), 28)
        self.assertEqual(len(state["media"]["items"]), 16)
        self.assertEqual(
            len(state["scenario"]["campaign_events"]["events"]), 5
        )
        self.assertEqual(state["scenario"]["grounding"]["as_of"], "2026-08-01")

    def test_profile_refresh_preserves_open_card_state(self):
        source = (ROOT / "dashboard" / "app.js").read_text()
        markup = (ROOT / "dashboard" / "index.html").read_text()
        self.assertIn("openProfileIds: new Set()", source)
        self.assertIn('data-persona-id=', source)
        self.assertIn('details.persona-card[open]', source)
        self.assertIn('addEventListener("toggle"', source)
        self.assertIn("persona-portrait", source)
        self.assertIn("profile.portrait_url", source)
        self.assertIn("function renderDemographicAudit", source)
        self.assertIn("function renderPersonaAggregates", source)
        self.assertIn('id="demographic-headlines"', markup)
        self.assertIn('id="persona-aggregate-list"', markup)

    def test_temporal_chart_and_ballot_expose_live_precise_updates(self):
        source = (ROOT / "dashboard" / "app.js").read_text()
        markup = (ROOT / "dashboard" / "index.html").read_text()
        self.assertIn("function adaptiveDomain", source)
        self.assertIn("Live decision preview", source)
        self.assertIn("pct(positiveShare, 2)", source)
        self.assertIn('id="undecided-share"', markup)
        self.assertIn('id="chart-note"', markup)

    def test_dashboard_renders_threaded_feed_and_custom_event_composer(self):
        source = (ROOT / "dashboard" / "app.js").read_text()
        markup = (ROOT / "dashboard" / "index.html").read_text()
        self.assertIn("function renderSocialFeed", source)
        self.assertIn("function renderCustomEvent", source)
        self.assertIn('post("/api/custom-event"', source)
        self.assertIn('post("/api/custom-event-luna"', source)
        self.assertIn('post("/api/custom-media"', source)
        self.assertIn('id="social-feed"', markup)
        self.assertIn('id="custom-event-description"', markup)
        self.assertIn('id="custom-media-button"', markup)
        self.assertIn('id="custom-luna-event-button"', markup)
        self.assertIn("function renderSocialNetwork", source)
        self.assertIn("network.revision", source)
        self.assertIn("network.activity_edges", source)
        self.assertLess(
            source.index("const positions = new Map()"),
            source.index("if (activityEdges.length)"),
        )
        self.assertIn('id="society-error"', markup)
        self.assertIn('id="society-cache-hits"', markup)
        self.assertIn('id="society-skipped"', markup)
        self.assertIn('id="social-network-canvas"', markup)
        self.assertIn('id="network-event-select"', markup)
        self.assertIn('id="initial-poll-note"', markup)
        self.assertIn('href="#live-intervention"', markup)
        self.assertIn('id="recorded-run-select"', markup)
        self.assertIn('post("/api/replay-load"', source)
        self.assertIn('post("/api/replay-step"', source)

    def test_dashboard_renders_candidate_selectable_terminal_message_impact(self):
        source = (ROOT / "dashboard" / "app.js").read_text()
        markup = (ROOT / "dashboard" / "index.html").read_text()
        self.assertIn("function renderCandidateImpact", source)
        self.assertIn("strongest_immediate_push", source)
        self.assertIn("strongest_final_push", source)
        self.assertIn('id="impact-candidate-select"', markup)
        self.assertIn('id="impact-mode-select"', markup)
        self.assertIn('id="candidate-impact-posts"', markup)
        self.assertIn('id="candidate-impact-media"', markup)
        self.assertIn('id="candidate-impact-replies"', markup)

    def test_paused_raw_event_preserves_text_without_luna_interpretation(self):
        live = self.make_live()

        class SimulationFixture:
            current_round = 4
            rounds = 100

            def __init__(self):
                self.events = []
                self.payload = None

            def queue_intervention(self, payload):
                self.payload = payload
                return int(payload["round"])

        class SocietyFixture:
            def __init__(self):
                self.scheduled = []

            def interpret_custom_event(self, *_args, **_kwargs):
                raise AssertionError("raw event called Luna")

            def schedule_checkpoint(self, round_number, *, priority_event=None):
                self.scheduled.append((round_number, priority_event))
                return True

            def snapshot(self):
                return {"enabled": True}

        simulation = SimulationFixture()
        society = SocietyFixture()
        live.active_simulation = simulation
        live.llm_society = society
        live.status = "paused"
        live.paused = True
        live.round_barrier["phase"] = "paused_after_round"
        raw = "Rabhi appears in the first line exactly.\nSecond line remains here."
        queued, message, event = live.queue_raw_custom_event(raw)
        self.assertTrue(queued, message)
        self.assertEqual(simulation.payload["text"], raw)
        self.assertEqual(simulation.payload["stance"], 0.0)
        self.assertFalse(simulation.payload["political"])
        self.assertTrue(simulation.payload["political_relevance"])
        self.assertEqual(simulation.payload["candidate_mentions"], ["rabhi"])
        self.assertIsNone(simulation.payload["source_credibility"])
        self.assertEqual(event["interpretation_mode"], "raw")
        self.assertEqual(society.scheduled[0][1]["text"], raw)
        self.assertEqual(
            society.scheduled[0][1]["candidate_mentions"], ["rabhi"]
        )
        self.assertIsNone(society.scheduled[0][1]["credibility"])

    def test_paused_custom_event_is_interpreted_queued_and_schedules_checkpoint(self):
        live = self.make_live()

        class SimulationFixture:
            current_round = 7
            rounds = 100
            candidate_ids = ("taylor", "rabhi")
            locale = {"jurisdiction": "Fixture City"}

            def __init__(self):
                self.events = []
                self.payload = None

            def queue_intervention(self, payload):
                self.payload = payload
                return int(payload["round"])

        class AdapterFixture:
            model = "fixture-luna"

            def interpret_custom_event(self, *_args, **_kwargs):
                return {
                    "title": "Fixture services forum",
                    "feed_text": "Residents discuss road and water project delivery.",
                    "event_type": "town_hall",
                    "candidate": "taylor",
                    "stance": 0.4,
                    "intensity": 0.2,
                    "credibility": 0.7,
                    "reach": 0.3,
                    "turnout_attention": 1.5,
                    "topics": ["roads", "water"],
                    "interpretation": "A bounded local services event.",
                }

        class SocietyFixture:
            def __init__(self):
                self.adapter = AdapterFixture()
                self.scheduled = []

            def interpret_custom_event(self, *args, **kwargs):
                return self.adapter.interpret_custom_event(*args, **kwargs)

            def schedule_checkpoint(self, round_number, *, priority_event=None):
                self.scheduled.append((round_number, priority_event))
                return True

            def snapshot(self):
                return {"enabled": True, "model": self.adapter.model}

        simulation = SimulationFixture()
        society = SocietyFixture()
        live.enable_llm_agents = True
        live.active_simulation = simulation
        live.llm_society = society
        live.status = "paused"
        live.paused = True
        live.round_barrier["phase"] = "paused_after_round"
        queued, message, event = live.queue_custom_event(
            "A services forum discusses roads and water delivery."
        )
        self.assertTrue(queued, message)
        self.assertEqual(event["target_round"], 8)
        self.assertEqual(simulation.payload["round"], 8)
        self.assertTrue(simulation.payload["text"].startswith("SIMULATED EVENT"))
        self.assertEqual(simulation.payload["candidate"], "taylor")
        self.assertEqual(society.scheduled[0][0], 8)
        self.assertEqual(live.custom_event_state["status"], "queued")
        self.assertEqual(event["interpretation_mode"], "luna")

    def test_paused_live_media_generates_then_queues_image_for_luna_checkpoint(self):
        live = self.make_live()

        class SimulationFixture:
            current_round = 12
            rounds = 100
            candidate_ids = ("taylor", "rabhi")
            positive_candidate_id = "taylor"
            negative_candidate_id = "rabhi"

            def __init__(self):
                self.events = []
                self.payload = None

            def queue_intervention(self, payload):
                self.payload = payload
                return int(payload["round"])

        class AdapterFixture:
            model = "fixture-luna"

        class SocietyFixture:
            def __init__(self):
                self.adapter = AdapterFixture()
                self.assets = []
                self.scheduled = []

            def interpret_custom_event(self, *_args, **_kwargs):
                raise AssertionError("live image prompt called Luna preprocessing")

            def add_media_asset(self, asset):
                self.assets.append(asset)

            def schedule_checkpoint(self, round_number, *, priority_event=None):
                self.scheduled.append((round_number, priority_event))
                return True

            def snapshot(self):
                return {"enabled": True, "model": self.adapter.model}

        simulation = SimulationFixture()
        society = SocietyFixture()
        live.enable_llm_agents = True
        live.media_generation_enabled = True
        live.active_simulation = simulation
        live.llm_society = society
        live.status = "paused"
        live.paused = True
        live.run_id = 4
        live.round_barrier["phase"] = "paused_after_round"
        live.media_adapter.available = lambda: (True, None)
        live.media_adapter.generate = lambda spec, run_id: SimpleNamespace(
            path=ROOT / "runs" / "fixture-live-media.png",
            public_url="/generated-media/run-4/fixture-live-media.png",
            model="fixture-gpt-image-2",
        )

        queued, message, event = live.queue_custom_media(
            "A civic graphic promotes reliable water service and infrastructure upkeep."
        )

        self.assertTrue(queued, message)
        self.assertEqual(event["target_round"], 13)
        self.assertEqual(simulation.payload["round"], 13)
        self.assertTrue(simulation.payload["media_id"].startswith("image:live-media-"))
        self.assertEqual(
            simulation.payload["media_url"],
            "/generated-media/run-4/fixture-live-media.png",
        )
        self.assertEqual(society.assets[0]["round"], 13)
        self.assertEqual(society.scheduled[0][0], 13)
        self.assertEqual(live.live_media_state["status"], "queued")
        self.assertEqual(live.media_items[-1]["status"], "ready")
        self.assertEqual(event["interpretation_mode"], "raw_image_prompt")
        self.assertIsNone(event["interpretation_model"])
        self.assertNotIn("misinformation", event["image_prompt"].lower())
        self.assertNotIn("election", event["image_prompt"].lower())

    def test_live_media_requires_explicit_dashboard_opt_in(self):
        live = self.make_live()
        live.media_generation_enabled = False
        live.status = "paused"
        live.paused = True
        live.round_barrier["phase"] = "paused_after_round"
        queued, message, event = live.queue_custom_media("A local policy image.")
        self.assertFalse(queued)
        self.assertIsNone(event)
        self.assertIn("--live-media", message)

    def test_dashboard_run_artifacts_are_atomic_and_point_to_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                root,
                ROOT / "../llm-api",
                media_generation_enabled=False,
            )
            live.run_id = 3
            live.run_started_at = "2026-08-01T12:00:00+00:00"
            live.run_log_dir = root / "runs" / "dashboard-runs" / "fixture-run"
            summary = {
                "rounds": [{"round": 2}],
                "strategy_impact": {"schema": "fixture-impact"},
                "candidate_message_impact": {
                    "schema": "fixture-candidate-impact"
                },
                "custom_event_reactions": {
                    "schema": "fixture-event-reactions"
                },
            }
            live._persist_run_artifacts(
                summary=summary,
                events=[{"event": "round_barrier_complete", "round": 2}],
                status="running",
            )
            self.assertIsNone(live.logging_error)
            self.assertEqual(
                json.loads((live.run_log_dir / "summary.json").read_text()),
                summary,
            )
            self.assertEqual(
                json.loads(
                    (live.run_log_dir / "strategy-impact.json").read_text()
                )["schema"],
                "fixture-impact",
            )
            self.assertEqual(
                json.loads(
                    (
                        live.run_log_dir / "candidate-message-impact.json"
                    ).read_text()
                )["schema"],
                "fixture-candidate-impact",
            )
            latest = json.loads(
                (root / "runs" / "dashboard-runs" / "latest.json").read_text()
            )
            self.assertEqual(latest["current_round"], 2)
            self.assertEqual(latest["run_directory"], str(live.run_log_dir))
            self.assertEqual(latest["evaluation_mode"], "rule_layer_only")
            self.assertIn("media_assets_ready", latest)
            self.assertEqual(
                latest["candidate_message_impact_file"],
                "candidate-message-impact.json",
            )
            self.assertEqual(
                latest["custom_event_reactions_file"],
                "custom-event-reactions.json",
            )
            self.assertEqual(
                json.loads(
                    (live.run_log_dir / "custom-event-reactions.json").read_text()
                )["schema"],
                "fixture-event-reactions",
            )

    def test_exhaustive_round_traces_are_loadable_and_step_replayable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                root,
                root / "llm-api",
                media_generation_enabled=False,
            )
            records = [
                PopulationRecord(
                    weight=100,
                    traits={"age_band": "65_plus", "student": "not_enrolled"},
                    interest_text="services parks housing",
                )
            ]
            simulation = Simulation(
                build_population(records, 4, seed=9, baseline_sd=0),
                {
                    "seed": 9,
                    "rounds": 2,
                    "activation_probability": 1,
                    "routine_life": {"post_probability": 0},
                },
            )
            live.run_id = 1
            live.run_started_at = "2026-08-01T12:00:00+00:00"
            live.run_log_dir = root / "runs" / "dashboard-runs" / "fixture-run"
            live.active_simulation = simulation
            live.status = "running"
            portrait = (
                root
                / "runs"
                / "persona-portraits"
                / "run-1"
                / "fixture.jpeg"
            )
            portrait.parent.mkdir(parents=True)
            portrait.write_bytes(b"fixture-portrait")
            live.profile_catalog = {
                "profile_count": 1,
                "profiles": [
                    {
                        "id": "persona-fixture",
                        "portrait_url": "/persona-images/run-1/fixture.jpeg",
                    }
                ],
            }

            def persist_round(current, _metric):
                live.summary = current.summary()
                live.events = list(current.events)
                live._persist_run_artifacts(
                    summary=live.summary,
                    events=live.events,
                    status="running",
                )

            simulation.run(on_round=persist_round)
            live.active_simulation = None
            live.status = "complete"

            run_dir = live.run_log_dir
            self.assertTrue((run_dir / "trace" / "round-0001.json.gz").is_file())
            self.assertTrue((run_dir / "trace" / "round-0002.json.gz").is_file())
            for filename in (
                "agents.jsonl",
                "agent-states.jsonl",
                "messages.jsonl",
                "metrics.jsonl",
                "llm-traces.jsonl",
                "operator-events.jsonl",
                "profiles.json",
                "demographic-audit.json",
                "expanded-scenario.json",
                "media-manifest.json",
                "round-index.jsonl",
                "trace-manifest.json",
            ):
                self.assertTrue((run_dir / filename).is_file(), filename)
            with gzip.open(
                run_dir / "trace" / "round-0002.json.gz", "rt", encoding="utf-8"
            ) as handle:
                trace = json.load(handle)
            self.assertEqual(trace["round"], 2)
            self.assertEqual(len(trace["simulation"]["agents"]), 4)
            self.assertIn("message_exposure_round_agents", trace["simulation"])
            self.assertIn("opinion_history", trace["simulation"])
            replay_portrait_url = trace["profile_catalog"]["profiles"][0][
                "portrait_url"
            ]
            self.assertTrue(replay_portrait_url.startswith("/replay-media/"))
            media_manifest = json.loads(
                (run_dir / "media-manifest.json").read_text()
            )
            self.assertTrue(
                any(
                    row.get("kind") == "persona_portrait"
                    for row in media_manifest["items"]
                )
            )
            self.assertEqual(
                len((run_dir / "agent-states.jsonl").read_text().splitlines()),
                8,
            )
            trace_manifest = json.loads(
                (run_dir / "trace-manifest.json").read_text()
            )
            self.assertTrue(trace_manifest["complete"])
            self.assertEqual(
                trace_manifest["storage"]["trace_compression"], "gzip"
            )
            self.assertEqual(trace_manifest["available_rounds"], [1, 2])
            self.assertEqual(trace_manifest["missing_rounds"], [])

            index = live.recorded_runs()
            fixture = next(row for row in index["runs"] if row["id"] == "fixture-run")
            self.assertEqual(fixture["trace_rounds"], [1, 2])
            loaded, message = live.load_recorded_run("fixture-run")
            self.assertTrue(loaded, message)
            self.assertEqual(live.snapshot()["replay"]["round"], 1)
            stepped, message = live.step_recorded_run(1)
            self.assertTrue(stepped, message)
            state = live.snapshot()
            self.assertEqual(state["replay"]["round"], 2)
            self.assertEqual(state["status"], "replay")
            self.assertTrue(live.exit_recorded_run())

    def test_dashboard_cache_consumer_cannot_start_provider_jobs(self):
        live = LiveSimulation(
            ROOT / "examples" / "ann_arbor_population.json",
            ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
            0,
            ROOT,
            ROOT / "../llm-api",
            auto_generate_media=False,
            media_generation_enabled=False,
        )
        queued, message = live.queue_media(str(live.media_items[0]["id"]))
        self.assertFalse(queued)
        self.assertIn("pregen-media", message)
        self.assertEqual(live._media_pipeline_pending(30), [])

    def test_media_only_entrypoint_completes_without_simulation(self):
        live = self.make_live(auto_media=True)

        def complete_fixture_preflight(**_kwargs):
            for item in live.media_items:
                item.update(
                    status="ready", ingest_status="ready", text_status="ready"
                )

        live._preflight_all_media = complete_fixture_preflight
        state = live.pregenerate_media()
        self.assertEqual(state["status"], "media_ready")
        self.assertTrue(state["media"]["cache_complete"])
        self.assertIsNone(state["summary"])

    def test_media_only_entrypoint_can_skip_failed_images(self):
        live = self.make_live(auto_media=True)

        def partial_fixture_preflight(
            *, require_success_override=None, only_ids=None
        ):
            self.assertFalse(require_success_override)
            self.assertIsNone(only_ids)
            for item in live.media_items:
                item["status"] = "ready"
            live.media_items[-1].update(
                status="error", error="fixture transient failure"
            )

        live._preflight_all_media = partial_fixture_preflight
        state = live.pregenerate_media(allow_missing=True)
        self.assertEqual(state["status"], "media_partial")
        self.assertFalse(state["media"]["cache_complete"])

    def test_media_failure_details_are_returned_and_persisted_for_retry(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"LITELLM_API_KEY": "fixture"}
        ):
            project_root = Path(directory)
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                auto_generate_media=True,
            )
            media_id = str(live.media_items[0]["id"])

            def fail(_spec, _run_id):
                raise MediaGenerationError(
                    "LiteLLM image request failed with HTTP 504 after 3 attempts: gateway timeout",
                    category="provider_http",
                    attempts=3,
                    max_attempts=3,
                    retryable=True,
                    status_code=504,
                    endpoint="images/generations",
                    backend="litellm",
                    model="fixture-image",
                )

            live.media_adapter.generate = fail
            live.run_id = 1
            live._generate_media(deepcopy(live.media_items[0]), 1)
            item = live.media_items[0]
            self.assertEqual(item["status"], "error")
            self.assertEqual(item["attempts"], 3)
            self.assertEqual(item["error_details"]["status_code"], 504)
            self.assertTrue(item["error_details"]["retry_exhausted"])
            live._save_media_cache()
            manifest = json.loads(live.media_cache_path.read_text())
            self.assertEqual(
                manifest["items"][media_id]["last_failure"]["status_code"],
                504,
            )

            restored = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                auto_generate_media=True,
            )
            restored_item = next(
                row for row in restored.media_items if row["id"] == media_id
            )
            self.assertEqual(restored_item["status"], "pending")
            self.assertEqual(restored_item["last_failure"]["status_code"], 504)

    def test_media_only_selection_limits_provider_work(self):
        live = self.make_live(auto_media=True)
        selected = str(live.media_items[1]["id"])

        def selected_preflight(
            *, require_success_override=None, only_ids=None
        ):
            self.assertEqual(only_ids, {selected})
            next(
                item for item in live.media_items if item["id"] == selected
            )["status"] = "ready"

        live._preflight_all_media = selected_preflight
        state = live.pregenerate_media(
            allow_missing=True, only_ids={selected}
        )
        self.assertEqual(state["media"]["selected_ids"], [selected])
        self.assertEqual(
            next(
                item
                for item in state["media"]["items"]
                if item["id"] == selected
            )["status"],
            "ready",
        )

    def test_simulation_round_never_queues_or_waits_for_provider_work(self):
        live = self.make_live(auto_media=True)
        live.media_items = [
            {
                "id": "fixture",
                "round": 1,
                "status": "generating",
                "ingest_status": "waiting_for_image",
                "text_status": "generating",
            }
        ]
        live.queue_media = lambda media_id: self.fail("simulation queued an image")
        live.queue_ingest = lambda media_id: self.fail("simulation queued vision")
        live.queue_text = lambda media_id: self.fail("simulation queued text")
        simulation = SimpleNamespace(agents=[object(), object()], events=[])
        live._prepare_round(simulation, 1)
        self.assertEqual(live.round_barrier["phase"], "simulating_agents")
        self.assertEqual(live.round_barrier["pending"]["media_items"], [])
        self.assertEqual(simulation.events[0]["provider_calls"], 0)
        self.assertEqual(
            simulation.events[0]["cache_incomplete_media"], ["fixture"]
        )

    def test_media_preflight_queues_every_future_asset_before_round_zero(self):
        live = self.make_live(auto_media=True)
        live.media_items = [
            {
                "id": "early",
                "round": 2,
                "status": "pending",
                "ingest_status": "waiting_for_image",
                "text_status": "pending",
            },
            {
                "id": "late",
                "round": 29,
                "status": "pending",
                "ingest_status": "waiting_for_image",
                "text_status": "pending",
            },
        ]
        queued_images = []

        def finish_image(media_id):
            queued_images.append(media_id)
            item = next(row for row in live.media_items if row["id"] == media_id)
            item.update(status="ready", ingest_status="ready")
            return True, "ok"

        live.queue_media = finish_image
        live.media_adapter.available = lambda: (True, None)
        live._save_media_cache = lambda: None
        live._preflight_all_media()
        self.assertEqual(queued_images, ["early", "late"])
        self.assertEqual(live.round_barrier["phase"], "media_preflight_complete")
        self.assertEqual(live.round_barrier["pending"]["media_items"], [])

    def test_media_preflight_does_not_validate_or_call_luna(self):
        live = self.make_live(auto_media=True)
        live.media_items = [
            {
                "id": "fixture",
                "round": 1,
                "status": "pending",
                "ingest_status": "unavailable",
                "text_status": "unavailable",
            }
        ]
        queued = []
        live.media_adapter.available = lambda: (True, None)
        live.ingest_adapter.available = lambda: self.fail("Luna vision was validated")
        live.text_adapter.available = lambda: self.fail("Luna text was validated")

        def finish_image(media_id):
            queued.append(media_id)
            live.media_items[0]["status"] = "ready"
            return True, "ok"

        live.queue_media = finish_image
        live.queue_ingest = lambda media_id: self.fail("Luna vision was queued")
        live.queue_text = lambda media_id: self.fail("Luna text was queued")
        live._save_media_cache = lambda: None
        live._preflight_all_media()
        self.assertEqual(queued, ["fixture"])

    def test_media_preflight_canary_stops_before_fanning_out_failures(self):
        live = self.make_live(auto_media=True)
        live.media_items = [
            {
                "id": "canary",
                "round": 1,
                "status": "pending",
                "ingest_status": "waiting_for_image",
                "text_status": "pending",
            },
            {
                "id": "should-not-start",
                "round": 2,
                "status": "pending",
                "ingest_status": "waiting_for_image",
                "text_status": "pending",
            },
        ]
        queued = []

        def fail_image(media_id):
            queued.append(media_id)
            item = next(row for row in live.media_items if row["id"] == media_id)
            item.update(status="error", error="fixture credential failure")
            return True, "failed"

        live.media_adapter.available = lambda: (True, None)
        live.queue_media = fail_image
        live._save_media_cache = lambda: None
        with self.assertRaisesRegex(RuntimeError, "canary.*image.*credential"):
            live._preflight_all_media()
        self.assertEqual(queued, ["canary"])
        self.assertEqual(
            live.round_barrier["phase"], "media_preflight_canary_failed"
        )

    def test_preflight_image_artifact_persists_by_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            project_root = Path(directory)
            llm_api = project_root / "llm-api"
            llm_api.mkdir()
            (llm_api / "image_gen_gpt_image_2.py").write_text("# fixture\n")
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                llm_api,
                auto_generate_media=True,
            )
            media_id = str(live.media_items[0]["id"])
            artifact = live.media_adapter.output_root / "run-1" / f"{media_id}.png"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"fixture-image")
            live.media_artifacts[media_id] = {
                "path": artifact,
                "url": f"/generated-media/run-1/{media_id}.png",
            }
            live._save_media_cache()

            restored = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                llm_api,
                auto_generate_media=True,
            )
            item = next(row for row in restored.media_items if row["id"] == media_id)
            self.assertEqual(item["status"], "ready")

    def test_stable_media_id_reuses_artifact_after_timeline_fingerprint_change(self):
        with tempfile.TemporaryDirectory() as directory:
            project_root = Path(directory)
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                media_generation_enabled=False,
            )
            media_id = str(live.media_items[0]["id"])
            legacy_root = live.media_adapter.output_root / "cache" / "legacy"
            legacy_root.mkdir(parents=True)
            artifact = legacy_root / f"{media_id}.png"
            artifact.write_bytes(b"fixture-image")
            (legacy_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "fingerprint": "older-timeline",
                        "items": {
                            media_id: {
                                "artifact_path": str(artifact),
                                "spec_fingerprint": live._media_spec_fingerprint(
                                    live.media_items[0]
                                ),
                            }
                        },
                    }
                )
            )
            restored = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                media_generation_enabled=False,
            )
            item = next(row for row in restored.media_items if row["id"] == media_id)
            self.assertEqual(item["status"], "ready")

    def test_media_cache_audit_explains_rejected_prompt_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            project_root = Path(directory)
            live = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                media_generation_enabled=False,
            )
            media_id = str(live.media_items[0]["id"])
            legacy_root = live.media_adapter.output_root / "cache" / "stale"
            legacy_root.mkdir(parents=True)
            artifact = legacy_root / f"{media_id}.png"
            artifact.write_bytes(b"stale-image")
            (legacy_root / "manifest.json").write_text(
                json.dumps(
                    {
                        "fingerprint": "stale-timeline",
                        "items": {
                            media_id: {
                                "artifact_path": str(artifact),
                                "spec_fingerprint": "not-the-current-prompt",
                            }
                        },
                    }
                )
            )
            restored = LiveSimulation(
                ROOT / "examples" / "ann_arbor_population.json",
                ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
                0,
                project_root,
                project_root / "llm-api",
                media_generation_enabled=False,
            )
            rejected = restored.snapshot()["media"]["cache_audit"]["rejected"]
            self.assertTrue(
                any(
                    row.get("media_id") == media_id
                    and row.get("reason") == "spec_fingerprint_mismatch"
                    for row in rejected
                )
            )


if __name__ == "__main__":
    unittest.main()
