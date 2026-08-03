import unittest
from pathlib import Path

from swarmlab.models import PopulationRecord
from swarmlab.population import (
    apply_weight_adjustments,
    build_population,
    load_population,
    load_pums_csv,
)


ROOT = Path(__file__).resolve().parents[1]


class PopulationTest(unittest.TestCase):
    def test_demo_pums_loads_adults_with_person_weights(self):
        records = load_pums_csv(ROOT / "examples" / "demo_pums.csv")
        self.assertEqual(len(records), 30)
        self.assertGreater(sum(record.weight for record in records), 1_000)
        self.assertIn("age_band", records[0].traits)

    def test_weighted_sampling_preserves_expansion_total(self):
        records = [
            PopulationRecord(weight=80, traits={"group": "large"}),
            PopulationRecord(weight=20, traits={"group": "small"}),
        ]
        agents = build_population(records, 10, seed=4, baseline_sd=0)
        self.assertEqual(len(agents), 10)
        self.assertAlmostEqual(sum(agent.weight for agent in agents), 100)
        large = sum(agent.traits["group"] == "large" for agent in agents)
        self.assertIn(large, (8, 9))

    def test_ann_arbor_summer_assumptions_create_an_explicit_older_skew(self):
        records, metadata = load_population(ROOT / "examples" / "ann_arbor_population.json")
        self.assertEqual(metadata["target_population"], 122_925)
        adjustments = [
            {"when": {"age_band": "under_18"}, "factor": 0},
            {"when": {"student": "college"}, "factor": 0.1},
            {"when": {"age_band": "18_24", "student": "not_enrolled"}, "factor": 0.2},
        ]
        adjusted = apply_weight_adjustments(records, adjustments)
        total = sum(record.weight for record in adjusted)
        older = sum(
            record.weight for record in adjusted if record.traits["age_band"] == "65_plus"
        )
        self.assertGreater(older / total, 0.2)
        self.assertFalse(any(record.traits["age_band"] == "under_18" for record in adjusted))


if __name__ == "__main__":
    unittest.main()
