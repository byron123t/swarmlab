import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swarmlab.llm_society import (
    LLMAgentSociety,
    LiteLLMToolAdapter,
    LunaResponseFormatError,
    RoutedDecisionError,
)
from swarmlab.models import PopulationRecord
from swarmlab.personas import build_persona_catalog
from swarmlab.population import build_population, load_population
from swarmlab.simulation import Simulation


ROOT = Path(__file__).resolve().parents[1]


class FakeToolAdapter:
    model = "fixture-luna"

    def available(self):
        return True, None

    def decide(self, context, *, final_vote=False, media_assets=None):
        if final_vote:
            return "cast_vote", {
                "will_vote": True,
                "choice": context["race"]["positive_id"],
                "reason": "fixture",
            }
        return "post_local_update", {
            "text": "A routine fixture post",
            "topic": "parks",
            "observation": "The local feed is mostly routine today.",
            "candidate_sentiment": 0.1,
            "confidence": 0.4,
        }


class CountingToolAdapter(FakeToolAdapter):
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def decide(self, context, *, final_vote=False, media_assets=None):
        self.calls += 1
        return super().decide(
            context, final_vote=final_vote, media_assets=media_assets
        )


class FailingToolAdapter(FakeToolAdapter):
    def decide(self, context, *, final_vote=False, media_assets=None):
        raise RuntimeError("fixture provider unavailable")


class MediaAwareFakeToolAdapter(FakeToolAdapter):
    def __init__(self):
        self.contexts = []
        self.media_batches = []

    def decide(self, context, *, final_vote=False, media_assets=None):
        self.contexts.append(context)
        self.media_batches.append(media_assets or [])
        if final_vote:
            return super().decide(
                context, final_vote=True, media_assets=media_assets
            )
        return "discuss_issue", {
            "text": "This housing graphic gives me something local to discuss.",
            "candidate": context["race"]["positive_id"],
            "stance": 0.7,
            "observation": "The housing proposal looks relevant to my neighborhood.",
            "candidate_sentiment": 0.65,
            "confidence": 0.7,
        }


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class LLMSocietyTest(unittest.TestCase):
    def test_budget_router_subsamples_routine_turns_and_preserves_final_fidelity(self):
        records = [
            PopulationRecord(
                weight=100,
                traits={"age_band": "45_54", "student": "not_enrolled"},
                interest_text="services parks housing",
            )
        ]
        simulation = Simulation(
            build_population(records, 12, seed=31, baseline_sd=0),
            {"seed": 31, "rounds": 2, "activation_probability": 0},
        )
        society = LLMAgentSociety(
            simulation,
            {
                "delegate_count": 12,
                "action_rounds": [1],
                "final_vote_round": 2,
                "max_calls_per_run": 30,
                "routing": {
                    "enabled": True,
                    "low_model": "fixture-low",
                    "routine_delegate_fraction": 0.5,
                    "routine_high_model_fraction": 0.25,
                    "routine_maximum_high_model_fraction": 0.25,
                    "final_vote_delegate_fraction": 1.0,
                    "final_vote_high_model_fraction": 1.0,
                    "high_importance_threshold": 0.99,
                },
            },
        )
        high = CountingToolAdapter("fixture-high")
        low = CountingToolAdapter("fixture-low")
        society.adapter = high
        society.low_adapter = low

        simulation.run(on_round=lambda _simulation, metric: society.step(metric.round))

        checkpoints = [
            event
            for event in simulation.events
            if event.get("event") == "llm_checkpoint_complete"
        ]
        self.assertEqual(checkpoints[0]["checkpoint_kind"], "routine")
        self.assertEqual(checkpoints[0]["scheduled_calls"], 6)
        self.assertEqual(checkpoints[0]["skipped_delegate_turns"], 6)
        self.assertEqual(checkpoints[0]["route_decisions"]["high"], 2)
        self.assertEqual(checkpoints[0]["route_decisions"]["low"], 4)
        self.assertEqual(checkpoints[1]["checkpoint_kind"], "final_vote")
        self.assertEqual(checkpoints[1]["scheduled_calls"], 12)
        self.assertEqual(high.calls, 14)
        self.assertEqual(low.calls, 4)
        snapshot = society.snapshot()
        self.assertEqual(snapshot["routing"]["skipped_delegate_turns"], 6)
        self.assertEqual(snapshot["routing"]["model_calls"]["fixture-low"], 4)

    def test_exact_cache_reuses_only_context_identical_low_cost_decisions(self):
        records = [
            PopulationRecord(
                weight=100,
                traits={"age_band": "35_44"},
                interest_text="transit services",
            )
        ]
        simulation = Simulation(
            build_population(records, 2, seed=37, baseline_sd=0),
            {"seed": 37, "rounds": 1},
        )
        with tempfile.TemporaryDirectory() as directory:
            society = LLMAgentSociety(
                simulation,
                {
                    "delegate_count": 2,
                    "routing": {
                        "enabled": True,
                        "low_model": "fixture-low",
                        "response_cache": {
                            "enabled": True,
                            "directory": directory,
                            "namespace": "fixture-v1",
                        },
                    },
                },
            )
            low = CountingToolAdapter("fixture-low")
            society.low_adapter = low
            context = {
                "agent_id": "synthetic-000000",
                "race": simulation.race,
                "feed": [],
                "action_policy": {"public_action_opportunity": False},
            }
            importance = {"score": 0.1, "reasons": ["routine_context"]}

            first = society._decide_routed(
                adapter=low,
                route="low",
                context=context,
                final_vote=False,
                stimulus=None,
                importance=importance,
            )
            second = society._decide_routed(
                adapter=low,
                route="low",
                context=context,
                final_vote=False,
                stimulus=None,
                importance=importance,
            )
            changed = society._decide_routed(
                adapter=low,
                route="low",
                context={**context, "round": 2},
                final_vote=False,
                stimulus=None,
                importance=importance,
            )

            self.assertFalse(first[2]["cache_hit"])
            self.assertTrue(second[2]["cache_hit"])
            self.assertFalse(changed[2]["cache_hit"])
            self.assertEqual(low.calls, 2)
            self.assertEqual(society.response_cache.snapshot()["hits"], 1)

    def test_failed_low_and_fallback_routes_preserve_both_provider_errors(self):
        simulation = Simulation(
            build_population(
                [PopulationRecord(weight=100, traits={"age_band": "45_54"})],
                2,
                seed=41,
                baseline_sd=0,
            ),
            {"seed": 41, "rounds": 1},
        )
        society = LLMAgentSociety(
            simulation,
            {
                "routing": {
                    "enabled": True,
                    "fallback_to_high": True,
                    "response_cache": {"enabled": False},
                }
            },
        )
        low = FailingToolAdapter()
        low.model = "fixture-nano"
        high = FailingToolAdapter()
        high.model = "fixture-luna"
        society.low_adapter = low
        society.adapter = high
        with self.assertRaises(RoutedDecisionError) as raised:
            society._decide_routed(
                adapter=low,
                route="low",
                context={"feed": [], "action_policy": {}},
                final_vote=False,
                stimulus=None,
                importance={"score": 0.8, "reasons": ["priority_event"]},
            )
        self.assertEqual(raised.exception.provider_calls, 2)
        self.assertEqual(
            raised.exception.provider_models,
            ["fixture-nano", "fixture-luna"],
        )
        self.assertEqual(
            [row["route"] for row in raised.exception.diagnostic["attempts"]],
            ["low", "high_fallback"],
        )

    def test_provider_probe_validates_model_required_tool_and_8k_budget(self):
        adapter = LiteLLMToolAdapter(
            {
                "model": "fixture-nano",
                "api_key_env": "TEST_LUNA_KEY",
                "base_url": "http://fixture.invalid/v1",
                "max_tokens": 8192,
            }
        )
        response = FakeHTTPResponse(
            {
                "model": "resolved-fixture-nano",
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "record_swarmlab_provider_probe",
                                        "arguments": json.dumps({"ok": True}),
                                    }
                                }
                            ]
                        }
                    }
                ],
            }
        )
        with patch.dict(os.environ, {"TEST_LUNA_KEY": "fixture"}), patch(
            "swarmlab.llm_society.urlopen", return_value=response
        ) as mocked:
            result = adapter.probe()
        request_body = json.loads(mocked.call_args.args[0].data)
        self.assertEqual(request_body["model"], "fixture-nano")
        self.assertEqual(request_body["max_completion_tokens"], 8192)
        self.assertEqual(request_body["tool_choice"], "required")
        self.assertEqual(result["response_model"], "resolved-fixture-nano")

    def test_missing_tool_call_preserves_safe_refusal_diagnostic(self):
        adapter = LiteLLMToolAdapter(
            {
                "api_key_env": "TEST_LUNA_KEY",
                "base_url": "http://fixture.invalid/v1",
            }
        )
        response = FakeHTTPResponse(
            {
                "id": "fixture-response",
                "model": "fixture-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "A plain response without the required tool.",
                            "refusal": "Fixture refusal marker.",
                        },
                    }
                ],
            }
        )
        with patch.dict(os.environ, {"TEST_LUNA_KEY": "fixture"}), patch(
            "swarmlab.llm_society.urlopen", return_value=response
        ):
            with self.assertRaises(LunaResponseFormatError) as raised:
                adapter.decide({"feed": [], "action_policy": {}})
        diagnostic = raised.exception.diagnostic
        self.assertEqual(diagnostic["classification"], "provider_refusal")
        self.assertEqual(diagnostic["finish_reason"], "stop")
        self.assertEqual(diagnostic["tool_call_count"], 0)
        self.assertIn("Fixture refusal", diagnostic["refusal"])

    def test_custom_event_request_uses_required_bounded_tool(self):
        adapter = LiteLLMToolAdapter(
            {
                "api_key_env": "TEST_LUNA_KEY",
                "base_url": "http://fixture.invalid/v1",
                "race_context": {
                    "candidate_ids": ["alpha", "beta"],
                    "positive_id": "alpha",
                    "negative_id": "beta",
                    "candidate_by_id": {
                        "alpha": {"name": "Alpha"},
                        "beta": {"name": "Beta"},
                    },
                },
            }
        )
        arguments = {
            "title": "Fixture forum",
            "feed_text": "A simulated forum occurs.",
            "event_type": "town_hall",
            "candidate": "neutral",
            "stance": 0,
            "intensity": 0.2,
            "credibility": 0.6,
            "reach": 0.3,
            "turnout_attention": 1,
            "topics": ["services"],
            "interpretation": "Neutral local event.",
        }
        response = FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "queue_simulated_local_event",
                                        "arguments": json.dumps(arguments),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"TEST_LUNA_KEY": "fixture"}), patch(
            "swarmlab.llm_society.urlopen", return_value=response
        ) as mocked:
            result = adapter.interpret_custom_event(
                "A forum happens.",
                current_round=4,
                target_round=5,
                locale={"name": "Fixture City"},
            )
        self.assertEqual(result["event_type"], "town_hall")
        request_body = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(request_body["tool_choice"], "required")
        candidate_schema = request_body["tools"][0]["function"]["parameters"][
            "properties"
        ]["candidate"]
        self.assertEqual(candidate_schema["enum"], ["alpha", "beta", "neutral"])

    def test_luna_agent_request_contains_cached_image_and_required_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "fixture.png"
            image_path.write_bytes(b"fixture-image")
            adapter = LiteLLMToolAdapter(
                {
                    "api_key_env": "TEST_LUNA_KEY",
                    "base_url": "http://fixture.invalid/v1",
                }
            )
            response = FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "take_no_action",
                                            "arguments": json.dumps(
                                                {
                                                    "reason": "fixture",
                                                    "interpretation": "The item does not alter this resident's day.",
                                                    "decision_factors": [],
                                                    "participation_motivation": "unchanged",
                                                    "salient_source_id": "none",
                                                    "public_action": "none",
                                                    "public_message_id": "none",
                                                    "public_text": "",
                                                }
                                            ),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
            with patch.dict(os.environ, {"TEST_LUNA_KEY": "fixture"}), patch(
                "swarmlab.llm_society.urlopen", return_value=response
            ) as mocked:
                name, _arguments = adapter.decide(
                    {
                        "visible_media": [{"id": "fixture"}],
                        "action_policy": {"public_action_opportunity": True},
                        "feed": [{"message_id": "visible-message-1"}],
                    },
                    media_assets=[{"id": "fixture", "path": str(image_path)}],
                )
            self.assertEqual(name, "take_no_action")
            request_body = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
            content = request_body["messages"][1]["content"]
            self.assertEqual(content[1]["type"], "image_url")
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(request_body["tool_choice"], "required")
            self.assertIn(
                "attend_civic_event",
                {
                    tool["function"]["name"]
                    for tool in request_body["tools"]
                },
            )
            self.assertIn(
                "reply_to_post",
                {
                    tool["function"]["name"]
                    for tool in request_body["tools"]
                },
            )
            self.assertIn(
                "ask_neighbors",
                {
                    tool["function"]["name"]
                    for tool in request_body["tools"]
                },
            )
            post_tool = next(
                tool
                for tool in request_body["tools"]
                if tool["function"]["name"] == "post_local_update"
            )
            self.assertIn(
                "decision_factors",
                post_tool["function"]["parameters"]["required"],
            )
            self.assertNotIn(
                "candidate_sentiment",
                post_tool["function"]["parameters"]["required"],
            )
            seek_tool = next(
                tool
                for tool in request_body["tools"]
                if tool["function"]["name"] == "seek_information"
            )
            self.assertEqual(
                seek_tool["function"]["parameters"]["properties"]["public_action"]["enum"],
                ["reply", "share"],
            )
            self.assertEqual(
                seek_tool["function"]["parameters"]["properties"]["public_message_id"]["enum"],
                ["visible-message-1"],
            )
            self.assertEqual(
                post_tool["function"]["parameters"]["properties"]["public_action"]["enum"],
                ["none"],
            )

    def test_production_delegates_use_weighted_resident_assignments(self):
        scenario = json.loads(
            (ROOT / "examples" / "ann_arbor_mayoral_dashboard.json").read_text()
        )
        records, _ = load_population(ROOT / "examples" / "ann_arbor_population.json")
        agents = build_population(
            records,
            600,
            seed=scenario["seed"],
            weight_adjustments=scenario["population_adjustments"],
        )
        catalog = build_persona_catalog(agents, count=72, seed=scenario["seed"])
        simulation = Simulation(agents, scenario, persona_catalog=catalog)
        society = LLMAgentSociety(simulation, scenario["llm_society"])
        snapshot = society.snapshot()
        self.assertEqual(snapshot["models"]["low"], "gpt-5-nano")
        self.assertEqual(
            sum(snapshot["delegate_persona_counts"].values()),
            scenario["llm_society"]["delegate_count"],
        )
        self.assertEqual(snapshot["action_rounds"], list(range(5, 46, 5)))
        for agent_id in society.delegate_ids:
            context = society.personas[agent_id]
            self.assertEqual(
                context["resident_instance"]["persona_id"],
                catalog["agent_assignments"][agent_id],
            )
            self.assertGreater(
                context["resident_instance"]["archetype_agent_count"], 0
            )

    def test_delegate_tool_actions_enter_swarm_and_final_vote(self):
        records = [
            PopulationRecord(
                weight=100,
                traits={"age_band": "65_plus", "student": "not_enrolled"},
                interest_text="parks services healthcare",
            )
        ]
        simulation = Simulation(
            build_population(records, 8, seed=3, baseline_sd=0),
            {"seed": 2, "rounds": 2, "routine_life": {"post_probability": 0}},
        )
        society = LLMAgentSociety(
            simulation,
            {
                "delegate_count": 2,
                "action_rounds": [1],
                "final_vote_round": 2,
                "max_calls_per_run": 4,
            },
        )
        society.adapter = FakeToolAdapter()
        progress = []
        for agent_id in society.delegate_ids:
            self.assertEqual(
                society.personas[agent_id]["resident_instance"]["persona_id"],
                simulation.agent_persona_ids[agent_id],
            )
        simulation.run(
            on_round=lambda _sim, metric: society.step(
                metric.round, on_progress=lambda state: progress.append(state)
            )
        )
        self.assertEqual(society.calls, 4)
        self.assertEqual(len(simulation.vote_overrides), 0)
        self.assertEqual(len(simulation.vote_intents), 2)
        self.assertEqual(simulation.summary()["vote_result"]["llm_delegate_intents"], 2)
        self.assertTrue(
            any(event["event"] == "llm_action" for event in simulation.events)
        )
        self.assertTrue(
            all(
                event["will_vote"]
                for event in simulation.events
                if event["event"] == "llm_vote"
            )
        )
        self.assertTrue(society.snapshot()["delegate_persona_counts"])
        self.assertEqual(society.pending_calls, 0)
        self.assertEqual(society.pending_interpretations, 0)
        self.assertTrue(
            any(state["pending_calls"] > 0 for state in progress)
        )
        checkpoints = [
            event
            for event in simulation.events
            if event["event"] == "llm_checkpoint_complete"
        ]
        self.assertEqual(len(checkpoints), 2)
        self.assertTrue(
            all(event["all_results_interpreted"] for event in checkpoints)
        )

    def test_cached_image_is_seen_by_resident_agents_and_attributed_to_posts(self):
        records = [
            PopulationRecord(
                weight=100,
                traits={"age_band": "65_plus", "student": "not_enrolled"},
                interest_text="housing services neighborhoods",
            )
        ]
        simulation = Simulation(
            build_population(records, 4, seed=7, baseline_sd=0),
            {"seed": 7, "rounds": 2, "routine_life": {"post_probability": 0}},
        )
        society = LLMAgentSociety(
            simulation,
            {
                "delegate_count": 2,
                "action_rounds": [1],
                "final_vote_round": 2,
                "max_calls_per_run": 4,
            },
            media_assets=[
                {
                    "id": "fixture-housing",
                    "round": 1,
                    "candidate": "positive",
                    "caption": "Housing delivery",
                    "strategy_package": "positive.housing",
                    "idea_ids": ["positive.housing:one"],
                    "ideas": ["Build stable housing"],
                    "path": "/fixture/not-read-by-fake.png",
                }
            ],
        )
        adapter = MediaAwareFakeToolAdapter()
        society.adapter = adapter
        society.schedule_checkpoint(
            1,
            priority_event={
                "event_id": "custom-fixture",
                "text": "A custom local event enters this round.",
            },
        )
        simulation.run(
            on_round=lambda _sim, metric: society.step(int(metric.round))
        )
        self.assertTrue(adapter.contexts[0]["visible_media"])
        self.assertEqual(
            adapter.contexts[0]["priority_events"][0]["event_id"],
            "custom-fixture",
        )
        self.assertEqual(adapter.media_batches[0][0]["id"], "fixture-housing")
        media_actions = [
            event
            for event in simulation.events
            if event.get("event") == "llm_action"
            and event.get("stimulus_media_id") == "image:fixture-housing"
        ]
        self.assertTrue(media_actions)
        self.assertTrue(
            any(message.media_id == "image:fixture-housing" for message in simulation.messages)
        )
        self.assertTrue(any(event["opinion_after"] > event["opinion_before"] for event in media_actions))
        self.assertTrue(any(event["observation"] for event in media_actions))
        media_impact = simulation.summary()["candidate_message_impact"][
            "by_candidate"
        ]["positive"]["categories"]["media"]["strongest_immediate_push"][0]
        self.assertEqual(media_impact["id"], "image:fixture-housing")
        self.assertEqual(media_impact["luna_media_views"], 2)
        self.assertGreater(media_impact["immediate_candidate_poll_push"], 0)
        delivery = next(
            event
            for event in simulation.events
            if event.get("event") == "llm_priority_event_delivery"
        )
        self.assertEqual(delivery["priority_event_id"], "custom-fixture")
        self.assertEqual(delivery["scheduled_delegates"], 2)
        self.assertEqual(delivery["successful_inputs"], 2)

    def test_priority_event_fails_loudly_when_resident_calls_do_not_complete(self):
        records = [
            PopulationRecord(
                weight=100,
                traits={"age_band": "45_54"},
                interest_text="services housing",
            )
        ]
        simulation = Simulation(
            build_population(records, 4, seed=101, baseline_sd=0),
            {"seed": 101, "rounds": 2, "activation_probability": 0},
        )
        society = LLMAgentSociety(
            simulation,
            {
                "delegate_count": 4,
                "final_vote_round": 2,
                "priority_event_minimum_success_fraction": 0.5,
            },
        )
        society.adapter = FailingToolAdapter()
        society.schedule_checkpoint(
            1,
            priority_event={"event_id": "fixture-event", "text": "A local event."},
        )
        with self.assertRaisesRegex(RuntimeError, "priority_event checkpoint failed"):
            society.step(1)
        failure = next(
            event
            for event in simulation.events
            if event.get("event") == "llm_checkpoint_failed"
        )
        self.assertEqual(failure["priority_event_ids"], ["fixture-event"])
        self.assertEqual(failure["successful_calls"], 0)
        self.assertEqual(society.snapshot()["status"], "checkpoint_failed")


if __name__ == "__main__":
    unittest.main()
