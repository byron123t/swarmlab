import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from swarmlab.initial_survey import InitialPersonaSurvey
from swarmlab.models import PopulationRecord
from swarmlab.population import build_population
from swarmlab.simulation import Simulation


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def tool_payload(preferred="a", strength=0.6):
    arguments = {
        "preferred_candidate": preferred,
        "preference_strength": strength,
        "confidence": 0.7,
        "turnout_likelihood": 0.35,
        "primary_reason": "Candidate A's services approach best fits this household.",
        "secondary_reason": "Candidate B's housing approach is still appealing.",
        "participation_reason": "Usually follows consequential local races.",
        "candidate_assessments": [
            {
                "candidate": "a",
                "fit_score": 0.7,
                "positive": "Reliable services",
                "concern": "Implementation details",
                "salient_package_ids": ["services"],
            },
            {
                "candidate": "b",
                "fit_score": 0.2,
                "positive": "Housing attention",
                "concern": "Financing details",
                "salient_package_ids": ["housing"],
            },
        ],
    }
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "record_initial_persona_survey",
                                "arguments": json.dumps(arguments),
                            }
                        }
                    ]
                }
            }
        ]
    }


class InitialPersonaSurveyTest(unittest.TestCase):
    def scenario(self, cache_directory):
        return {
            "seed": 4,
            "rounds": 1,
            "activation_probability": 0,
            "race": {
                "axis": {"positive": "a", "negative": "b"},
                "candidates": [
                    {"id": "a", "name": "Candidate A"},
                    {"id": "b", "name": "Candidate B"},
                ],
            },
            "candidate_briefs": {
                "a": {
                    "id": "a",
                    "name": "Candidate A",
                    "packages": [{"id": "services", "ideas": []}],
                },
                "b": {
                    "id": "b",
                    "name": "Candidate B",
                    "packages": [{"id": "housing", "ideas": []}],
                },
            },
            "initial_persona_survey": {
                "enabled": True,
                "model": "fixture-nano",
                "fallback_model": "",
                "base_url": "http://fixture.invalid/v1",
                "api_key_env": "FIXTURE_SURVEY_KEY",
                "cache_directory": str(cache_directory),
                "max_attempts": 1,
                "concurrency": 2,
                "turnout_blend": 0.25,
            },
            # Deliberately favors B. It must remain comparison-only.
            "initial_poll": {
                "enabled": True,
                "mode": "benchmark_only",
                "candidate_shares": {"a": 0.2, "b": 0.7},
                "undecided_share": 0.1,
            },
            "voting": {"base_turnout_probability": 0.15},
        }

    @staticmethod
    def simulation(scenario):
        agents = build_population(
            [
                PopulationRecord(
                    weight=100,
                    traits={"age_band": "45_54", "student": "not_enrolled"},
                    interest_text="services housing",
                )
            ],
            4,
            seed=4,
            baseline_mean=-0.8,
            baseline_sd=0,
        )
        catalog = {
            "profiles": [
                {
                    "id": "persona-one",
                    "alias": "Resident One",
                    "issue_interests": ["services", "housing"],
                    "life_story": "A fictional resident focused on daily city services.",
                },
                {
                    "id": "persona-two",
                    "alias": "Resident Two",
                    "issue_interests": ["housing", "parks"],
                    "life_story": "A fictional resident balancing housing and parks.",
                },
            ],
            "agent_assignments": {
                "synthetic-000000": "persona-one",
                "synthetic-000001": "persona-one",
                "synthetic-000002": "persona-two",
                "synthetic-000003": "persona-two",
            },
        }
        return Simulation(agents, scenario, persona_catalog=catalog)

    def test_blocking_survey_replaces_random_prior_and_cache_replays_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario = self.scenario(Path(directory) / "cache")
            first = self.simulation(scenario)
            with patch.dict(os.environ, {"FIXTURE_SURVEY_KEY": "fixture"}), patch(
                "swarmlab.initial_survey.urlopen",
                side_effect=[FakeResponse(tool_payload()), FakeResponse(tool_payload())],
            ) as mocked:
                report = InitialPersonaSurvey(
                    scenario, project_root=Path(directory)
                ).run(first)
            self.assertEqual(mocked.call_count, 2)
            request_body = json.loads(mocked.call_args_list[0].args[0].data)
            serialized_prompt = json.dumps(request_body["messages"])
            self.assertNotIn("initial_poll", serialized_prompt)
            self.assertNotIn('"candidate_shares"', serialized_prompt)
            user_input = json.loads(request_body["messages"][1]["content"])
            self.assertIn("locale_context", user_input)
            self.assertEqual(
                {row["id"] for row in user_input["candidate_evidence"]},
                {"a", "b"},
            )
            self.assertEqual(report["completed_personas"], 2)
            self.assertEqual(report["cache_audit_before"]["exact_context_hits"], 0)
            self.assertEqual(report["cache_audit_after"]["exact_context_hits"], 2)
            self.assertEqual(report["quality_audit"]["model_counts"], {"fixture-nano": 2})
            self.assertTrue(all(agent.opinion == 0.6 for agent in first.agents))
            self.assertTrue(
                all(
                    agent.persona_survey_turnout_probability == 0.35
                    for agent in first.agents
                )
            )
            self.assertFalse(
                first.initial_persona_survey_report["random_candidate_prior_applied"]
            )
            derivation = first.initial_persona_survey_report["derivation_audit"]
            self.assertTrue(derivation["all_agents_assigned_once"])
            self.assertAlmostEqual(derivation["preference_share_total"], 1.0)
            self.assertFalse(derivation["aggregate_target_used"])
            self.assertEqual(
                first.initial_persona_survey_report["weighted_persona_poll"][
                    "preference_shares"
                ],
                {"a": 1.0, "b": 0.0, "undecided": 0.0},
            )
            self.assertFalse(first.initial_poll_report["applied_to_agents"])
            self.assertGreater(
                first.initial_poll_report["modeled"]["candidate_shares"]["a"],
                first.initial_poll_report["target"]["candidate_shares"]["a"],
            )
            summary = first.run()
            self.assertTrue(summary["initial_persona_survey"]["applied_to_agents"])
            self.assertEqual(
                summary["agent_reasoning"]["agents"][0]["secondary_factor"][
                    "label"
                ],
                "Candidate B's housing approach is still appealing.",
            )

            second = self.simulation(scenario)
            with patch.dict(os.environ, {}, clear=True), patch(
                "swarmlab.initial_survey.urlopen",
                side_effect=AssertionError("cache replay made a provider request"),
            ):
                cached = InitialPersonaSurvey(
                    scenario, project_root=Path(directory)
                ).run(second)
            self.assertEqual(cached["cache_hits"], 2)
            self.assertEqual(cached["provider_calls"], 0)
            self.assertEqual(
                [agent.opinion for agent in first.agents],
                [agent.opinion for agent in second.agents],
            )

            changed_scenario = deepcopy(scenario)
            changed_scenario["locale"] = {"name": "Different Fixture Town"}
            changed = self.simulation(changed_scenario)
            with patch.dict(os.environ, {"FIXTURE_SURVEY_KEY": "fixture"}), patch(
                "swarmlab.initial_survey.urlopen",
                side_effect=[FakeResponse(tool_payload()), FakeResponse(tool_payload())],
            ) as changed_mock:
                changed_report = InitialPersonaSurvey(
                    changed_scenario, project_root=Path(directory)
                ).run(changed)
            self.assertEqual(changed_mock.call_count, 2)
            self.assertEqual(changed_report["cache_hits"], 0)

    def test_required_primary_model_canary_stops_before_persona_fanout(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario = self.scenario(Path(directory) / "cache")
            scenario["initial_persona_survey"].update(
                {
                    "fallback_model": "fixture-luna",
                    "require_primary_model": True,
                    "max_attempts": 1,
                }
            )
            simulation = self.simulation(scenario)
            survey = InitialPersonaSurvey(scenario, project_root=Path(directory))
            with patch.object(
                survey,
                "_request",
                side_effect=[RuntimeError("unknown primary model group")],
            ) as mocked:
                with self.assertRaisesRegex(
                    RuntimeError, "provider canary failed before fan-out"
                ):
                    survey.run(simulation)
            self.assertEqual(mocked.call_count, 1)

    def test_simulation_refuses_random_fallback_when_survey_is_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            simulation = self.simulation(self.scenario(Path(directory) / "cache"))
            with self.assertRaisesRegex(RuntimeError, "no random fallback"):
                simulation.run()


if __name__ == "__main__":
    unittest.main()
