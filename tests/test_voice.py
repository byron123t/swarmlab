import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swarmlab.dashboard import LiveSimulation
from swarmlab.ingest import LiteLLMTextAdapter
from swarmlab.llm_society import LiteLLMToolAdapter
from swarmlab.media import GPTImage2Adapter
from swarmlab.models import PopulationRecord
from swarmlab.population import build_population
from swarmlab.simulation import Simulation
from swarmlab.voice import (
    build_persona_voice_profile,
    compose_persona_reply,
)


ROOT = Path(__file__).resolve().parents[1]


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def persona(persona_id="persona-a", posting_style="asks questions in neighborhood groups"):
    return {
        "id": persona_id,
        "demographics": {
            "age_band": "65_plus",
            "race": "black_alone",
            "sex": "female",
        },
        "work_and_resources": {"occupation": "retired library worker"},
        "household": {"children_at_home": 0},
        "pets": {
            "pet_roster": [{"species": "dog", "fictional_name": "Maple"}]
        },
        "home": {"housing_type": "small older house"},
        "preferences": {
            "largest_city_friction": "utility reliability",
            "city_must_haves": ["safe crossings", "mature trees"],
            "transport_pattern": "walks nearby and drives for larger errands",
        },
        "relationships": {"conflict_style": "asks clarifying questions"},
        "media_and_trust": {
            "posting_style": posting_style,
            "media_habit": "Facebook daily; local news links",
            "trusted_sources": ["local newspaper", "neighbors"],
        },
        "content_reception": {"verification_tendency": "checks local sources"},
        "access_and_digital_life": {
            "platform_cadence": "morning and early evening",
            "active_windows": ["morning", "early evening"],
        },
        "daily_routine": {
            "weekday_morning": "coffee and a dog walk",
            "weekday_evening": "reading at home",
            "recurring_places": ["the public library"],
        },
        "issue_interests": ["parks", "utilities", "housing"],
        "normal_post_examples": [
            "Maple found every shady tree on the morning walk."
        ],
    }


class PersonaVoiceTest(unittest.TestCase):
    def test_voice_uses_explicit_behavior_without_demographic_dialect(self):
        first = build_persona_voice_profile(persona())
        second = build_persona_voice_profile(
            persona("persona-b", "shares practical local information")
        )
        self.assertNotEqual(first["voice_id"], second["voice_id"])
        serialized = json.dumps(first, sort_keys=True).lower()
        self.assertNotIn("black_alone", serialized)
        self.assertNotIn("female", serialized)
        self.assertNotIn("65_plus", serialized)
        self.assertIn("asks questions", first["posting_style"])
        self.assertIn("utility reliability", first["personal_anchors"])

    def test_rule_reply_is_first_person_persona_shaped_and_traceable(self):
        text, voice = compose_persona_reply(
            persona(),
            reaction="mixed",
            topic="a proposed change to utility service",
            activity="walking Maple near home",
            seed_key="fixture",
        )
        self.assertIn("I can see", text)
        self.assertIn("Does anyone know", text)
        self.assertNotIn("I am not looking for an argument", text)
        self.assertNotIn("A mixed neighbor response", text)
        self.assertTrue(voice["voice_id"].startswith("voice-"))

        agents = build_population(
            [
                PopulationRecord(
                    weight=10,
                    traits={"age_band": "65_plus", "student": "not_enrolled"},
                    interest_text="utilities parks housing",
                )
            ],
            2,
            seed=4,
            baseline_sd=0,
        )
        catalog = {
            "profiles": [persona()],
            "agent_assignments": {agent.id: "persona-a" for agent in agents},
        }
        simulation = Simulation(
            agents,
            {
                "seed": 7,
                "rounds": 2,
                "interventions": [
                    {
                        "id": "fixture",
                        "round": 1,
                        "text": "A utility service proposal is posted.",
                        "stance": 0.1,
                    }
                ],
            },
            persona_catalog=catalog,
        )
        parent = simulation._inject(1)[0]
        reply = simulation._create_post(agents[0], parent, 1)
        self.assertEqual(reply.author_persona_id, "persona-a")
        self.assertEqual(reply.persona_voice_id, voice["voice_id"])
        self.assertFalse(reply.text.startswith("A supportive neighbor"))

    def test_non_event_media_is_persona_fit_while_event_media_is_exempt(self):
        live = LiveSimulation(
            ROOT / "examples" / "ann_arbor_population.json",
            ROOT / "examples" / "ann_arbor_mayoral_dashboard.json",
            0,
            ROOT,
            media_generation_enabled=False,
        )
        fitted = next(
            item
            for item in live.media_items
            if item.get("creative_type") != "event_recap"
        )
        event = next(
            item
            for item in live.media_items
            if item.get("creative_type") == "event_recap"
        )
        self.assertTrue(fitted["target_persona_id"])
        self.assertTrue(fitted["persona_voice_id"])
        self.assertIn("Persona-fit direction:", GPTImage2Adapter._prompt(fitted))
        self.assertIsNone(event["target_persona_id"])
        self.assertEqual(event["persona_tailoring_mode"], "event_exempt")
        self.assertNotIn("Persona-fit direction:", GPTImage2Adapter._prompt(event))

    def test_luna_and_generated_text_receive_the_same_voice_contract(self):
        voice = build_persona_voice_profile(persona())
        agent_adapter = LiteLLMToolAdapter(
            {
                "api_key_env": "TEST_LUNA_KEY",
                "base_url": "http://fixture.invalid/v1",
            }
        )
        tool_response = FakeHTTPResponse(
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
                                                "interpretation": "Nothing visible changes this resident's plans.",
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
            "swarmlab.llm_society.urlopen", return_value=tool_response
        ) as mocked:
            agent_adapter.decide({"persona_communication_style": voice})
        agent_body = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertIn(
            "Resident communication contract", agent_body["messages"][0]["content"]
        )
        self.assertIn(
            "external stimuli", agent_body["messages"][0]["content"]
        )

        text_adapter = LiteLLMTextAdapter(
            {
                "enabled": True,
                "api_key_env": "TEST_TEXT_KEY",
                "base_url": "http://fixture.invalid/v1",
                "race_context": {
                    "candidate_ids": ["alpha", "beta"],
                    "positive_id": "alpha",
                    "negative_id": "beta",
                },
            }
        )
        text_response = FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"text":"SIMULATED — A practical local update.","topics":["services"]}'
                        }
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"TEST_TEXT_KEY": "fixture"}), patch(
            "swarmlab.ingest.urlopen", return_value=text_response
        ) as mocked:
            generated = text_adapter.generate(
                {
                    "candidate": "alpha",
                    "caption": "Service update",
                    "ideas": ["service reliability"],
                    "target_persona_id": "persona-a",
                    "persona_tailoring_mode": "audience_fit",
                    "persona_voice": voice,
                }
            )
        text_body = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
        self.assertIn(
            "Resident communication contract", text_body["messages"][0]["content"]
        )
        self.assertEqual(generated.topics, ["services"])


if __name__ == "__main__":
    unittest.main()
