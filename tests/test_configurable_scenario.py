import json
import tempfile
import unittest
from pathlib import Path

from swarmlab.models import PopulationRecord
from swarmlab.ingest import LiteLLMVisionAdapter
from swarmlab.llm_society import LiteLLMToolAdapter
from swarmlab.personas import resolve_persona_catalog
from swarmlab.population import build_population
from swarmlab.race import locale_context, race_context
from swarmlab.simulation import Simulation
from swarmlab.strategies import expand_strategy_scenario


ROOT = Path(__file__).resolve().parents[1]


class ConfigurableScenarioTest(unittest.TestCase):
    def test_external_race_locale_and_personas_drive_a_different_place(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "race.json").write_text(
                json.dumps(
                    {
                        "title": "Lakeview council election",
                        "jurisdiction": "Lakeview",
                        "axis": {"positive": "cedar", "negative": "maple"},
                        "candidates": [
                            {"id": "cedar", "name": "Casey Cedar", "color": "#663399"},
                            {"id": "maple", "name": "Morgan Maple", "color": "#116644"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (root / "locale.json").write_text(
                json.dumps(
                    {
                        "name": "Lakeview",
                        "region": "North County",
                        "nearby_area": "Lake County",
                        "neighborhoods": ["Harbor", "Orchard"],
                    }
                ),
                encoding="utf-8",
            )
            (root / "personas.json").write_text(
                json.dumps(
                    {
                        "profiles": [
                            {
                                "id": "older-owner",
                                "alias": "Older owner",
                                "demographics": {"age_band": "65_plus"},
                                "normal_post_examples": [],
                            },
                            {
                                "id": "midlife-renter",
                                "alias": "Midlife renter",
                                "demographics": {"age_band": "45_54"},
                                "normal_post_examples": [],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            raw = {
                "name": "lakeview-portability-test",
                "seed": 8,
                "agents": 60,
                "rounds": 2,
                "race_file": "race.json",
                "locale_file": "locale.json",
                "persona_catalog": "personas.json",
                "activation_probability": 10,
                "routine_life": {"post_probability": 1, "reply_probability": 0},
            }
            scenario = expand_strategy_scenario(raw, root)
            records = [
                PopulationRecord(
                    weight=700,
                    traits={"age_band": "65_plus", "student": "not_enrolled"},
                    interest_text="parks services",
                ),
                PopulationRecord(
                    weight=300,
                    traits={"age_band": "45_54", "student": "not_enrolled"},
                    interest_text="housing roads",
                ),
            ]
            agents = build_population(records, 60, seed=8, baseline_sd=0)
            catalog = resolve_persona_catalog(
                agents, scenario, root, locale=locale_context(scenario)
            )
            simulation = Simulation(agents, scenario, persona_catalog=catalog)
            summary = simulation.run()

            self.assertEqual(summary["race"]["jurisdiction"], "Lakeview")
            self.assertEqual(
                set(summary["vote_result"]["candidate_vote_share"]),
                {"cedar", "maple"},
            )
            self.assertEqual(
                set(summary["rounds"][-1]["candidate_poll_shares"]),
                {"cedar", "maple"},
            )
            self.assertEqual(catalog["profile_count"], 2)
            self.assertEqual(sum(row["agent_count"] for row in catalog["profiles"]), 60)
            routine_posts = [
                event["text"]
                for event in simulation.events
                if event.get("event") == "routine_post"
            ]
            self.assertTrue(routine_posts)
            self.assertTrue(all("Lakeview" in text for text in routine_posts))

    def test_runtime_and_dashboard_have_no_example_place_or_candidate_literals(self):
        paths = [ROOT / "src" / "swarmlab", ROOT / "dashboard"]
        source = "\n".join(
            path.read_text(encoding="utf-8").lower()
            for base in paths
            for path in base.rglob("*")
            if path.suffix in {".py", ".js", ".html", ".css"}
        )
        for forbidden in ("ann arbor", "taylor", "rabhi", "washtenaw"):
            self.assertNotIn(forbidden, source)

    def test_luna_and_vision_tool_schemas_use_configured_candidate_ids(self):
        race = race_context(
            {
                "race": {
                    "axis": {"positive": "cedar", "negative": "maple"},
                    "candidates": [
                        {"id": "cedar", "name": "Casey Cedar"},
                        {"id": "maple", "name": "Morgan Maple"},
                    ],
                }
            }
        )
        tool_adapter = LiteLLMToolAdapter({"race_context": race})
        discussion_tool = next(
            tool
            for tool in tool_adapter.social_tools
            if tool["function"]["name"] == "discuss_issue"
        )
        discussion_enum = discussion_tool["function"]["parameters"]["properties"][
            "candidate"
        ]["enum"]
        vote_enum = tool_adapter.vote_tool["function"]["parameters"]["properties"][
            "choice"
        ]["enum"]
        vision_adapter = LiteLLMVisionAdapter({"race_context": race})
        self.assertEqual(discussion_enum, ["cedar", "maple", "neutral"])
        self.assertEqual(vote_enum, ["cedar", "maple", "undecided"])
        self.assertEqual(vision_adapter.candidate_ids, ["cedar", "maple"])


if __name__ == "__main__":
    unittest.main()
