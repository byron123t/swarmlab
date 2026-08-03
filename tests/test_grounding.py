import json
import unittest
from pathlib import Path

from swarmlab.grounding import resolve_grounding_refs, validate_grounding


ROOT = Path(__file__).resolve().parents[1]


class GroundingTest(unittest.TestCase):
    def test_example_snapshot_resolves_claim_status_and_source_url(self):
        snapshot = validate_grounding(
            json.loads((ROOT / "examples" / "ann_arbor_grounding.json").read_text())
        )
        rows = resolve_grounding_refs(
            snapshot,
            ["rabhi-dark-mailer-implication", "taylor-dark-mailer-denial"],
        )
        self.assertEqual([row["status"] for row in rows], ["disputed", "denied"])
        self.assertTrue(
            all(row["sources"][0]["url"].startswith("https://") for row in rows)
        )

    def test_unknown_source_and_claim_status_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown sources"):
            validate_grounding(
                {
                    "sources": {},
                    "facts": [{"id": "fact", "source_ids": ["missing"]}],
                }
            )
        with self.assertRaisesRegex(ValueError, "unsupported status"):
            validate_grounding(
                {
                    "sources": {
                        "source": {"url": "https://fixture.invalid/source"}
                    },
                    "claims": [
                        {
                            "id": "claim",
                            "status": "definitely-true",
                            "source_ids": ["source"],
                        }
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()
