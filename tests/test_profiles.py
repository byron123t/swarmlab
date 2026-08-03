import json
import unittest
from pathlib import Path

from swarmlab.population import load_population
from swarmlab.profiles import build_profile_catalog


ROOT = Path(__file__).resolve().parents[1]


class ProfileCatalogTest(unittest.TestCase):
    def test_ann_arbor_catalog_has_40_weighted_archetypes(self):
        records, _ = load_population(ROOT / "examples" / "ann_arbor_population.json")
        scenario = json.loads(
            (ROOT / "examples" / "ann_arbor_mayoral_dashboard.json").read_text()
        )
        catalog = build_profile_catalog(
            records, scenario["population_adjustments"], swarm_size=600
        )
        self.assertEqual(catalog["profile_count"], 40)
        self.assertAlmostEqual(
            sum(profile["modeled_share"] for profile in catalog["profiles"]), 1.0
        )
        self.assertAlmostEqual(catalog["represented_population"], 50_530.5294, places=2)
        for profile in catalog["profiles"]:
            interval = profile["finite_swarm_interval"]
            self.assertLessEqual(interval["low"], profile["modeled_share"])
            self.assertGreaterEqual(interval["high"], profile["modeled_share"])


if __name__ == "__main__":
    unittest.main()
