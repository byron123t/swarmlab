import json
import unittest
from pathlib import Path

from swarmlab.personas import build_persona_catalog
from swarmlab.population import build_population, load_population
from swarmlab.simulation import Simulation
from swarmlab.strategies import expand_strategy_scenario


ROOT = Path(__file__).resolve().parents[1]


class CampaignEventTest(unittest.TestCase):
    def _simulation(self):
        scenario_path = ROOT / "examples" / "ann_arbor_mayoral_dashboard.json"
        scenario = expand_strategy_scenario(
            json.loads(scenario_path.read_text()), scenario_path.parent
        )
        # This unit isolates deterministic civic-event behavior; the blocking
        # persona survey has its own adapter/application tests.
        scenario["initial_persona_survey"] = {"enabled": False}
        records, _ = load_population(ROOT / "examples" / "ann_arbor_population.json")
        agents = build_population(
            records,
            120,
            seed=scenario["seed"],
            weight_adjustments=scenario["population_adjustments"],
        )
        catalog = build_persona_catalog(
            agents,
            count=50,
            seed=scenario["seed"],
            priors=scenario["persona_priors"],
        )
        return Simulation(agents, scenario, persona_catalog=catalog)

    def test_configured_events_are_seeded_bounded_and_enter_the_feed(self):
        first = self._simulation()
        first_summary = first.run()
        second = self._simulation()
        second_summary = second.run()

        self.assertEqual(len(first_summary["campaign_events"]), 5)
        self.assertEqual(
            [row["performance_scores"] for row in first_summary["campaign_events"]],
            [row["performance_scores"] for row in second_summary["campaign_events"]],
        )
        self.assertGreater(first_summary["event_counts"]["civic_event_attendees"], 0)
        for row in first_summary["campaign_events"]:
            self.assertLessEqual(abs(row.get("mean_opinion_delta", 0)), 0.05)
            self.assertTrue(
                all(0 <= score <= 1 for score in row["performance_scores"].values())
            )
        self.assertTrue(
            any(event["event"] == "civic_event" for event in first.events)
        )
        self.assertTrue(
            any(message.event_id for message in first.messages)
        )


if __name__ == "__main__":
    unittest.main()
