import json
import tempfile
import unittest
from pathlib import Path

from swarmlab.strategies import expand_strategy_scenario


ROOT = Path(__file__).resolve().parents[1]


class StrategyTest(unittest.TestCase):
    def test_mayoral_strategy_library_expands_into_traceable_feed_and_media(self):
        path = ROOT / "examples" / "ann_arbor_mayoral_dashboard.json"
        scenario = expand_strategy_scenario(json.loads(path.read_text()), path.parent)
        self.assertEqual(scenario["rounds"], 50)
        self.assertEqual(scenario["timeline"]["rounds_per_day"], 10)
        self.assertEqual(len(scenario["strategy_manifest"]), 28)
        self.assertEqual(set(scenario["candidate_briefs"]), {"rabhi", "taylor"})
        self.assertTrue(scenario["candidate_briefs"]["rabhi"]["packages"])
        self.assertTrue(scenario["candidate_briefs"]["taylor"]["packages"])
        self.assertEqual(len(scenario["media"]["items"]), 16)
        candidates = [row["candidate"] for row in scenario["strategy_manifest"]]
        self.assertEqual(candidates.count("rabhi"), 14)
        self.assertEqual(candidates.count("taylor"), 14)
        channels = [row["channel"] for row in scenario["strategy_manifest"]]
        self.assertEqual(channels.count("image"), 16)
        self.assertEqual(channels.count("text"), 12)
        negative = {
            "policy_contrast",
            "record_critique",
            "attack",
            "attack_poster",
            "rebuttal",
        }
        for row in scenario["strategy_manifest"]:
            if row["creative_type"] in negative:
                self.assertTrue(row["source_refs"])
                self.assertTrue(row["grounding"])
        referenced_images = 0
        for item in scenario["media"]["items"]:
            self.assertTrue(item["prompt"])
            self.assertTrue(item["ideas"])
            self.assertTrue(item["intervention_id"])
            referenced_images += bool(item.get("reference_image"))
        self.assertEqual(referenced_images, 6)
        attack_posters = [
            row
            for row in scenario["strategy_manifest"]
            if row["creative_type"] == "attack_poster"
        ]
        self.assertEqual(len(attack_posters), 4)
        self.assertTrue(all(row["channel"] == "image" for row in attack_posters))

    def test_unsourced_negative_creative_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "strategies.json").write_text(
                json.dumps(
                    {
                        "candidates": {
                            "a": {
                                "name": "A",
                                "packages": [
                                    {
                                        "id": "issue",
                                        "ideas": [{"id": "x", "text": "Issue"}],
                                        "feed_variants": ["Issue"],
                                    }
                                ],
                                "creatives": [
                                    {
                                        "id": "attack",
                                        "package": "issue",
                                        "creative_type": "attack",
                                        "channel": "text",
                                        "feed_variants": ["Unsourced attack"],
                                    }
                                ],
                            }
                        }
                    }
                )
            )
            scenario = {
                "strategy_library": "strategies.json",
                "strategy_schedule": [{"round": 1, "creative": "a.attack"}],
            }
            with self.assertRaisesRegex(ValueError, "needs a fact, claim, or quote"):
                expand_strategy_scenario(scenario, root)


if __name__ == "__main__":
    unittest.main()
