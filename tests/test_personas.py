import json
import unittest
from pathlib import Path

from swarmlab.personas import build_persona_catalog
from swarmlab.population import build_population, load_population


ROOT = Path(__file__).resolve().parents[1]


class PersonaTest(unittest.TestCase):
    def test_deep_persona_panel_has_households_pets_homes_and_social_lives(self):
        records, _ = load_population(ROOT / "examples" / "ann_arbor_population.json")
        scenario = json.loads(
            (ROOT / "examples" / "ann_arbor_mayoral_dashboard.json").read_text()
        )
        agents = build_population(
            records,
            600,
            seed=scenario["seed"],
            weight_adjustments=scenario["population_adjustments"],
        )
        catalog = build_persona_catalog(agents, count=72, seed=scenario["seed"])
        self.assertEqual(catalog["schema"], "swarmlab-deep-synthetic-personas-v4")
        self.assertEqual(catalog["profile_count"], 72)
        self.assertAlmostEqual(
            sum(profile["modeled_share"] for profile in catalog["profiles"]), 1.0
        )
        self.assertEqual(
            sum(profile["agent_count"] for profile in catalog["profiles"]), 600
        )
        self.assertEqual(len(catalog["agent_assignments"]), 600)
        self.assertTrue(catalog["allocation"]["all_agents_assigned_once"])
        self.assertGreater(catalog["allocation"]["maximum_agents_per_persona"], 1)
        self.assertGreaterEqual(catalog["allocation"]["minimum_agents_per_persona"], 1)
        first = catalog["profiles"][0]
        for field in (
            "household",
            "pets",
            "home",
            "relationships",
            "daily_routine",
            "media_and_trust",
            "housing_finances",
            "access_and_digital_life",
            "content_reception",
            "civic_behavior",
            "identity_and_life_stage",
        ):
            self.assertIn(field, first)
        self.assertEqual(len(first["normal_post_examples"]), 5)
        self.assertIn("resident_roster", first["household"])
        self.assertIn("pet_roster", first["pets"])
        self.assertIn("bedrooms", first["home"])
        self.assertEqual(
            len(first["preferences"]["shopping_destinations"]), 3
        )
        self.assertGreaterEqual(
            len(first["relationships"]["fictional_connection_roster"]), 1
        )
        self.assertGreater(
            len({profile["home"]["housing_type"] for profile in catalog["profiles"]}),
            4,
        )
        self.assertIn("dogs", catalog["distributions"])
        self.assertIn("household_size", catalog["distributions"])
        self.assertEqual(len(first["daily_routine"]["five_day_schedule"]), 5)
        self.assertEqual(
            set(first["content_reception"]["format_affinities"]),
            {
                "policy_promotion",
                "community_fluff",
                "endorsement",
                "testimonial",
                "meme",
                "policy_contrast",
                "record_critique",
                "attack",
                "attack_poster",
                "rebuttal",
                "event_notice",
                "event_recap",
            },
        )

    def test_configured_priors_change_behavioral_fields(self):
        records, _ = load_population(ROOT / "examples" / "ann_arbor_population.json")
        agents = build_population(records, 60, seed=19)
        priors = {
            "schema": "fixture-priors",
            "distributions": {
                "work_sector": [{"value": "fixture sector", "weight": 1}],
                "voting_regularity": [{"value": "fixture voter", "weight": 1}],
            },
            "behavior_ranges": {"share_threshold": [0.77, 0.77]},
        }
        catalog = build_persona_catalog(agents, count=50, seed=19, priors=priors)
        for profile in catalog["profiles"]:
            if (
                "retired" not in profile["work_and_resources"]["occupation"]
                and "unpaid caregiver"
                not in profile["work_and_resources"]["occupation"]
                and profile["demographics"]["student"] != "college"
            ):
                self.assertEqual(profile["work_and_resources"]["sector"], "fixture sector")
            self.assertEqual(profile["civic_behavior"]["voting_regularity"], "fixture voter")
            self.assertEqual(profile["content_reception"]["share_threshold"], 0.77)


if __name__ == "__main__":
    unittest.main()
