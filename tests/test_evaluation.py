import json
import unittest

from swarmlab.evaluation import (
    judge_rubric,
    reaction_diversity_report,
    resident_judge_packet,
)


class EvaluationTest(unittest.TestCase):
    def test_diversity_report_flags_repeated_reaction_templates(self):
        events = [
            {
                "event": "llm_action",
                "action": "create_post",
                "observation": "I am not looking for an argument, but this matters.",
            }
            for _ in range(8)
        ]
        events.append(
            {
                "event": "llm_action",
                "action": "take_no_action",
                "observation": "I noticed it and went back to work.",
            }
        )

        report = reaction_diversity_report(events)

        self.assertEqual(report["reaction_count"], 9)
        self.assertIn(
            "distinctive_opening_phrase_dominates_reactions", report["warnings"]
        )
        self.assertIn(
            "semantic_template_cluster_dominates_reactions", report["warnings"]
        )

    def test_judge_packet_is_anonymized_and_contains_nondirective_rubric(self):
        packet = resident_judge_packet(
            personas={
                "raw-agent-7": {
                    "household": {"friends": ["raw-agent-8"]},
                    "communication_style": {"conflict": "direct"},
                },
                "raw-agent-8": {"household": {"children": 2}},
            },
            memories={
                "raw-agent-7": [
                    {
                        "agent_id": "raw-agent-7",
                        "source_id": "post:raw-agent-8:4",
                        "observation": "A neighbor discussed a local service.",
                    }
                ]
            },
            reasoning={"raw-agent-7": [{"reason": "It affects my commute."}]},
            limit=1,
        )

        encoded = json.dumps(packet)
        self.assertNotIn("raw-agent-7", encoded)
        self.assertNotIn("raw-agent-8", encoded)
        self.assertEqual(len(packet["traces"]), 1)
        self.assertIn("persona_fidelity", packet["rubric"]["dimensions"])
        self.assertIn("Do not grade agreement", packet["instruction"])

    def test_rubric_accepts_qualitative_llm_or_codex_review(self):
        rubric = judge_rubric()

        self.assertEqual(rubric["default_acceptance"]["mean_score_at_least"], 4.0)
        self.assertEqual(
            rubric["default_acceptance"]["each_dimension_at_least"], 3.5
        )
        self.assertIn("evidence", rubric["required_output"])


if __name__ == "__main__":
    unittest.main()
