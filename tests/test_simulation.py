import unittest
from unittest.mock import patch

from swarmlab.models import PopulationRecord
from swarmlab.personas import build_persona_catalog
from swarmlab.population import build_population
from swarmlab.simulation import Simulation


RECORDS = [
    PopulationRecord(
        weight=1000,
        traits={
            "age_band": "35_44",
            "education": "bachelors",
            "income_band": "50000_99999",
            "employment": "civilian_at_work",
            "state": "36",
        },
        interest_text="transit buses trains jobs service",
    )
]


def make_agents():
    return build_population(RECORDS, 80, seed=10, baseline_mean=0, baseline_sd=0)


class SimulationTest(unittest.TestCase):
    def test_no_messages_means_no_opinion_change(self):
        scenario = {"seed": 5, "rounds": 4, "activation_probability": 1}
        summary = Simulation(make_agents(), scenario).run()
        self.assertEqual(summary["baseline_mean"], summary["final_mean"])

    def test_external_llm_changes_can_refresh_the_same_committed_round(self):
        simulation = Simulation(
            make_agents(),
            {"seed": 4, "rounds": 1, "activation_probability": 0},
        )
        simulation.run()
        before = simulation.metrics[-1].mean_opinion
        simulation.agents[0].opinion = min(
            1.0, simulation.agents[0].opinion + 0.5
        )
        refreshed = simulation.refresh_current_round_metric()
        self.assertGreater(refreshed.mean_opinion, before)
        self.assertAlmostEqual(
            simulation.opinion_history[simulation.agents[0].id][-1],
            simulation.agents[0].opinion,
        )

    def test_relevant_positive_injection_moves_aggregate(self):
        scenario = {
            "seed": 5,
            "rounds": 5,
            "activation_probability": 1,
            "post_probability": 0.2,
            "interventions": [
                {
                    "id": "test",
                    "round": 1,
                    "text": "Reliable transit buses help jobs and service",
                    "stance": 0.8,
                    "intensity": 0.5,
                    "credibility": 0.8,
                    "reach": 1,
                }
            ],
        }
        first = Simulation(make_agents(), scenario).run()
        second = Simulation(make_agents(), scenario).run()
        self.assertGreater(first["final_mean"], 0)
        self.assertEqual(first, second)
        self.assertGreater(first["event_counts"]["agent_posts"], 0)

    def test_external_media_ingest_can_be_queued_before_run(self):
        simulation = Simulation(
            make_agents(), {"seed": 4, "rounds": 3, "activation_probability": 1}
        )
        target = simulation.queue_intervention(
            {
                "id": "vision-ingest",
                "round": 2,
                "text": "A visible housing and services issue card",
                "stance": -0.3,
                "intensity": 0.1,
                "reach": 0.5,
                "media_id": "fixture-image",
                "media_url": "/generated-media/fixture-image.png",
                "ingest_model": "fixture-vlm",
            }
        )
        summary = simulation.run()
        event = next(event for event in simulation.events if event["event"] == "injection")
        self.assertEqual(target, 2)
        self.assertEqual(event["media_id"], "fixture-image")
        self.assertEqual(event["media_url"], "/generated-media/fixture-image.png")
        self.assertEqual(event["ingest_model"], "fixture-vlm")
        feed_message = next(
            row
            for row in summary["social_feed"]["messages"]
            if row["media_id"] == "fixture-image"
        )
        self.assertEqual(
            feed_message["media_url"], "/generated-media/fixture-image.png"
        )
        dynamic = next(
            row
            for row in summary["strategy_impact"]["creatives"]
            if row["creative_id"] == "vision-ingest"
        )
        self.assertTrue(dynamic["dynamic"])
        self.assertTrue(dynamic["observed"])

    def test_pre_round_barrier_can_queue_stimulus_for_the_same_round(self):
        simulation = Simulation(
            make_agents(), {"seed": 4, "rounds": 3, "activation_probability": 1}
        )
        targets = []

        def prepare(current, round_number):
            if round_number == 2:
                targets.append(
                    current.queue_intervention(
                        {
                            "id": "completed-media",
                            "round": 2,
                            "text": "Reliable transit buses and services",
                            "stance": 0.4,
                            "intensity": 0.2,
                            "reach": 1,
                            "media_id": "image:completed-media",
                        }
                    )
                )

        simulation.run(before_round=prepare)
        injection = next(
            event
            for event in simulation.events
            if event.get("event") == "injection"
            and event.get("media_id") == "image:completed-media"
        )
        self.assertEqual(targets, [2])
        self.assertEqual(injection["round"], 2)

    def test_routine_life_posts_do_not_move_race_sentiment(self):
        simulation = Simulation(
            make_agents(),
            {
                "seed": 9,
                "rounds": 3,
                "activation_probability": 1,
                "routine_life": {"post_probability": 1, "reply_probability": 1},
            },
        )
        summary = simulation.run()
        self.assertEqual(summary["baseline_mean"], summary["final_mean"])
        self.assertGreater(summary["event_counts"]["routine_posts"], 0)

    def test_incumbency_prior_is_small_heterogeneous_and_auditable(self):
        agents = make_agents()
        catalog = build_persona_catalog(agents, count=50, seed=21)
        simulation = Simulation(
            agents,
            {
                "seed": 21,
                "rounds": 1,
                "race": {
                    "axis": {"positive": "incumbent", "negative": "challenger"}
                },
                "incumbency": {
                    "enabled": True,
                    "incumbent_candidate": "incumbent",
                    "years_in_office": 11.75,
                    "max_opinion_shift": 0.11,
                    "status_quo_affinity_mean": 0.12,
                    "heterogeneity_sd": 0.65,
                    "performance_prior_sd": 0.42,
                    "owner_affinity_delta": 0.06,
                },
            },
            persona_catalog=catalog,
        )
        audit = simulation._incumbency_summary()
        self.assertTrue(audit["enabled"])
        self.assertGreater(audit["weighted_mean_opinion_shift"], 0)
        self.assertLess(audit["weighted_mean_opinion_shift"], 0.05)
        self.assertGreater(audit["orientation_shares"]["change_preferring"], 0)
        self.assertGreater(audit["orientation_shares"]["incumbent_preferring"], 0)
        self.assertTrue(
            all(abs(agent.incumbency_opinion_shift) <= 0.11 for agent in agents)
        )

    def test_initial_poll_is_read_only_benchmark_for_every_resident(self):
        agents = build_population(
            RECORDS, 80, seed=12, baseline_mean=0.0, baseline_sd=0.27
        )
        initial_states = {
            agent.id: (agent.opinion, agent.confidence) for agent in agents
        }
        simulation = Simulation(
            agents,
            {
                "seed": 12,
                "rounds": 1,
                "activation_probability": 0,
                "initial_poll": {
                    "enabled": True,
                    "id": "fixture-population-poll",
                    "weighting": "likely_voters",
                    "candidate_shares": {
                        "positive": 0.32,
                        "negative": 0.52,
                    },
                    "undecided_share": 0.16,
                    "sample_size": 400,
                    "margin_of_error": 0.05,
                },
            },
        )

        summary = simulation.run()
        report = summary["initial_poll"]
        self.assertEqual(report["simulated_residents_polled"], 80)
        self.assertTrue(report["enabled"])
        self.assertFalse(report["applied_to_agents"])
        self.assertEqual(report["role"], "external_validation_benchmark")
        self.assertEqual(report["opinion_offset"], 0.0)
        self.assertEqual(report["confidence_shift"], 0.0)
        self.assertGreater(report["maximum_absolute_difference"], 0.01)
        self.assertEqual(
            {(agent.id, agent.initial_opinion, agent.confidence) for agent in agents},
            {
                (agent_id, opinion, confidence)
                for agent_id, (opinion, confidence) in initial_states.items()
            },
        )
        self.assertTrue(
            all(
                simulation.agent_persona_ids.get(agent.id)
                for agent in simulation.agents
            )
        )
        self.assertEqual(
            sum(row["agent_count"] for row in report["persona_results"]), 80
        )

    def test_initial_poll_rejects_any_state_mutating_mode(self):
        with self.assertRaisesRegex(ValueError, "benchmark_only"):
            Simulation(
                make_agents(),
                {
                    "rounds": 1,
                    "initial_poll": {
                        "enabled": True,
                        "mode": "calibrate",
                        "candidate_shares": {
                            "positive": 0.4,
                            "negative": 0.4,
                        },
                        "undecided_share": 0.2,
                    },
                },
            )

    def test_media_effects_are_attributed_and_terminal_vote_is_recorded(self):
        scenario = {
            "seed": 5,
            "rounds": 3,
            "activation_probability": 1,
            "routine_life": {"post_probability": 0},
            "strategy_manifest": [
                {
                    "creative_id": "positive.fixture-image",
                    "package": "candidate.fixture",
                    "candidate": "positive",
                    "round": 1,
                    "headline": "Fixture image",
                    "creative_type": "policy_promotion",
                    "channel": "image",
                    "text": "Reliable transit and services",
                    "media_id": "fixture",
                }
            ],
            "interventions": [
                {
                    "id": "image-treatment",
                    "round": 1,
                    "text": "Reliable transit and services",
                    "stance": 0.6,
                    "intensity": 0.4,
                    "reach": 1,
                    "media_id": "image:fixture",
                    "candidate": "positive",
                    "strategy_package": "candidate.fixture",
                    "creative_id": "positive.fixture-image",
                    "creative_type": "policy_promotion",
                    "idea_ids": ["candidate.fixture:services"],
                    "ideas": ["Deliver reliable city services."],
                }
            ],
        }
        summary = Simulation(make_agents(), scenario).run()
        media = summary["influence_attribution"]["generated_media"]
        self.assertEqual(media[0]["id"], "image:fixture")
        self.assertGreater(media[0]["weighted_opinion_delta"], 0)
        impact = summary["strategy_impact"]
        self.assertEqual(impact["schema"], "swarmlab-strategy-impact-v2")
        self.assertEqual(len(impact["creatives"]), 1)
        self.assertGreater(
            impact["creatives"][0][
                "candidate_aligned_direct_opinion_delta_per_exposure"
            ],
            0,
        )
        self.assertIn(
            "turnout_delta_same_round_among_exposed",
            impact["creatives"][0],
        )
        self.assertIn(
            "candidate_mobilization_delta_same_round_per_exposure",
            impact["creatives"][0],
        )
        self.assertIn("candidate_channel_summary", impact)
        message_impact = summary["candidate_message_impact"]
        self.assertEqual(
            message_impact["schema"], "swarmlab-candidate-message-impact-v1"
        )
        self.assertTrue(message_impact["complete"])
        positive_categories = message_impact["by_candidate"]["positive"][
            "categories"
        ]
        self.assertEqual(
            positive_categories["media"]["strongest_immediate_push"][0][
                "id"
            ],
            "image:fixture",
        )
        self.assertGreater(
            positive_categories["media"]["strongest_immediate_push"][0][
                "immediate_candidate_poll_push"
            ],
            0,
        )
        self.assertIsNotNone(
            positive_categories["media"]["strongest_final_push"][0][
                "realized_candidate_vote_share_among_exposed_voters"
            ]
        )
        vote = summary["vote_result"]
        self.assertAlmostEqual(
            vote["candidate_vote_share"]["positive"]
            + vote["candidate_vote_share"]["negative"],
            1.0,
        )

    def test_weighted_personas_drive_activity_conversation_and_dynamic_turnout(self):
        agents = make_agents()
        catalog = build_persona_catalog(agents, count=50, seed=14)
        scenario = {
            "seed": 14,
            "rounds": 3,
            "activation_probability": 10,
            "routine_life": {
                "post_probability": 0.7,
                "reply_probability": 1,
                "activity_event_probability": 1,
            },
            "interventions": [
                {
                    "id": "sentiment-and-turnout",
                    "round": 1,
                    "text": "Reliable transit buses and local services",
                    "stance": 0.8,
                    "intensity": 0.6,
                    "credibility": 0.8,
                    "reach": 1,
                }
            ],
        }
        simulation = Simulation(agents, scenario, persona_catalog=catalog)
        summary = simulation.run()
        allocation = summary["persona_allocation"]
        self.assertTrue(allocation["all_agents_initialized"])
        self.assertEqual(
            sum(row["agent_count"] for row in allocation["profiles"]), 80
        )
        self.assertEqual(summary["event_counts"]["daily_activities"], 240)
        self.assertGreater(summary["event_counts"]["neighbor_conversations"], 0)
        feed = summary["social_feed"]
        self.assertGreater(feed["total_messages"], 0)
        self.assertTrue(any(row["text"] for row in feed["messages"]))
        self.assertTrue(
            any(row["parent_id"] for row in feed["messages"]),
            "expected at least one visible reply in the threaded feed",
        )
        self.assertGreater(
            summary["rounds"][-1]["mean_turnout_probability"],
            summary["rounds"][0]["mean_turnout_probability"],
        )
        final_round = summary["rounds"][-1]
        self.assertAlmostEqual(
            sum(final_round["candidate_poll_shares"].values())
            + final_round["poll_undecided_share"],
            1.0,
        )
        self.assertAlmostEqual(
            sum(final_round["candidate_win_probabilities"].values()),
            1.0,
        )
        self.assertEqual(final_round["active_agents"], 80)
        self.assertEqual(final_round["daily_activities"], 80)
        vote = summary["vote_result"]
        self.assertEqual(len(vote["persona_turnout"]), 50)
        self.assertEqual(len(vote["agent_ballots"]), 80)
        self.assertEqual(vote["agent_responses"]["asked"], 80)
        self.assertEqual(
            vote["agent_responses"]["will_vote_yes"]
            + vote["agent_responses"]["will_vote_no"],
            80,
        )
        self.assertGreater(vote["abstain_share"], 0)

    def test_candidate_impact_separates_source_posts_media_and_replies(self):
        scenario = {
            "seed": 31,
            "rounds": 3,
            "activation_probability": 1,
            "post_probability": 1,
            "routine_life": {"post_probability": 0},
            "interventions": [
                {
                    "id": "cascade-source",
                    "round": 1,
                    "text": "Reliable transit buses and public services",
                    "candidate": "positive",
                    "stance": 0.75,
                    "intensity": 0.5,
                    "credibility": 0.85,
                    "reach": 1,
                    "media_id": "image:cascade",
                    "creative_id": "cascade",
                    "creative_type": "policy_promotion",
                }
            ],
        }
        summary = Simulation(make_agents(), scenario).run()
        categories = summary["candidate_message_impact"]["by_candidate"][
            "positive"
        ]["categories"]
        self.assertTrue(categories["posts"]["strongest_immediate_push"])
        self.assertTrue(categories["media"]["strongest_immediate_push"])
        self.assertTrue(categories["replies"]["strongest_immediate_push"])
        self.assertTrue(categories["posts"]["strongest_final_push"])
        self.assertTrue(categories["media"]["strongest_final_push"])
        self.assertTrue(categories["replies"]["strongest_final_push"])
        media = categories["media"]["strongest_final_push"][0]
        self.assertGreater(media["message_count"], 1)
        self.assertGreater(media["reply_count"], 0)
        self.assertIsNotNone(media["final_ballot_delta_share_of_final_votes"])

    def test_memetic_graph_cascade_and_agent_reasoning_are_auditable(self):
        scenario = {
            "seed": 45,
            "rounds": 5,
            "activation_probability": 1,
            "post_probability": 1,
            "network_degree": 8,
            "routine_life": {"post_probability": 0},
            "social_diffusion": {
                "intervention_feed_slots": 2,
                "broadcast_reach_multiplier": 1.2,
                "political_response_multiplier": 2.5,
                "reciprocal_share": 0.8,
                "max_generations": 6,
            },
            "interventions": [
                {
                    "id": "network-cascade",
                    "round": 1,
                    "text": "Reliable transit buses, jobs, and public services",
                    "candidate": "positive",
                    "stance": 0.8,
                    "intensity": 0.55,
                    "credibility": 0.8,
                    "reach": 1,
                    "idea_ids": ["services"],
                    "ideas": ["Improve reliable public services"],
                }
            ],
        }
        summary = Simulation(make_agents(), scenario).run()
        graph = summary["social_graph"]
        self.assertEqual(graph["nodes"], 80)
        self.assertGreater(graph["mean_degree"], 8)
        self.assertEqual(graph["connected_components"], 1)
        lineage = next(
            row
            for row in summary["memetic_diffusion"]["lineages"]
            if row["root_text"].startswith("Reliable transit")
        )
        self.assertGreater(lineage["message_count"], 1)
        self.assertGreater(lineage["network_propagated_agents"], 0)
        self.assertGreaterEqual(lineage["max_generation"], 1)
        reasoning = summary["agent_reasoning"]
        self.assertEqual(reasoning["agent_count"], 80)
        self.assertTrue(all(row["primary_factor"] for row in reasoning["agents"]))
        ballot = summary["vote_result"]["agent_ballots"][0]
        self.assertIn("primary_reason", ballot)
        self.assertIn("secondary_reason", ballot)
        self.assertTrue(ballot["explanation"])

    def test_luna_delegate_interpretation_updates_registered_rule_cohort(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 52,
                "rounds": 2,
                "activation_probability": 0,
                "llm_society": {
                    "sentiment_update_weight": 0.12,
                    "representative_cohort_updates": True,
                    "representative_update_multiplier": 0.6,
                    "representative_max_shift": 0.06,
                },
            },
        )
        delegate = agents[0]
        simulation.register_llm_delegate_cohorts(
            {delegate.id: [agent.id for agent in agents]}
        )
        before = {agent.id: agent.opinion for agent in agents}
        simulation.apply_llm_action(
            delegate.id,
            "take_no_action",
            {
                "observation": "A salient local policy claim changed how I view the race.",
                "candidate_sentiment": 0.9,
                "confidence": 0.85,
            },
            1,
            "fixture-luna",
        )
        changed = [
            agent
            for agent in agents
            if abs(agent.opinion - before[agent.id]) > 1e-9
        ]
        self.assertEqual(len(changed), len(agents))
        cohort_event = next(
            event
            for event in simulation.events
            if event["event"] == "llm_delegate_cohort_update"
        )
        self.assertEqual(cohort_event["cohort_agent_count"], len(agents) - 1)
        self.assertTrue(
            any(
                row["factor_type"] == "llm_representative_inference"
                for row in simulation.agent_reasoning[agents[-1].id]
            )
        )

    def test_luna_cohort_propagates_new_reaction_not_delegate_ideology(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 63,
                "rounds": 2,
                "activation_probability": 0,
                "llm_society": {
                    "sentiment_change_weight": 0.5,
                    "representative_cohort_updates": True,
                    "representative_update_multiplier": 0.8,
                },
            },
        )
        delegate = agents[0]
        delegate.opinion = 0.6
        for member in agents[1:]:
            member.opinion = -0.4
        simulation.register_llm_delegate_cohorts(
            {delegate.id: [agent.id for agent in agents]}
        )
        before = {agent.id: agent.opinion for agent in agents}
        simulation.apply_llm_action(
            delegate.id,
            "take_no_action",
            {
                "observation": "I noticed the item but it did not change my view.",
                "candidate_sentiment": 0.6,
                "sentiment_change": 0.0,
                "salient_source_id": "fixture-event",
                "confidence": 0.8,
                "reason": "No public action.",
            },
            1,
            "fixture-luna",
        )
        self.assertEqual(
            before,
            {agent.id: agent.opinion for agent in agents},
            "an unchanged delegate must not pull its cohort toward its baseline ideology",
        )

    def test_luna_private_action_can_also_publish_dynamic_companion_reply(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {"seed": 66, "rounds": 2, "activation_probability": 0},
        )
        simulation.queue_intervention(
            {
                "id": "live-event",
                "event_id": "live-event",
                "round": 1,
                "text": "A live event enters the town feed.",
                "content_kind": "custom_raw_event",
            }
        )
        parent = simulation._inject(1)[0]
        result = simulation.apply_llm_action(
            agents[0].id,
            "seek_information",
            {
                "query": "Check what neighbors have heard.",
                "observation": "This matters locally and I want more context.",
                "candidate_sentiment": 0.1,
                "sentiment_change": 0.0,
                "confidence": 0.5,
                "salient_source_id": parent.id,
                "public_action": "reply",
                "public_message_id": parent.id,
                "public_text": "Has anyone nearby heard more about this?",
            },
            1,
            "fixture-luna",
        )
        self.assertEqual(result["action"], "seek_information")
        self.assertEqual(result["public_action"], "reply_to_post")
        companion = simulation.messages[-1]
        self.assertEqual(companion.parent_id, parent.id)
        self.assertEqual(companion.diffusion_kind, "reply")
        self.assertEqual(companion.text, "Has anyone nearby heard more about this?")
        self.assertTrue(companion.content_kind.startswith("llm_"))
        viewer = agents[1]
        author_index = simulation.agents.index(agents[0])
        if author_index not in viewer.neighbors:
            viewer.neighbors.append(author_index)
        feed_ids = {
            row["message_id"]
            for row in simulation.agent_context(viewer.id, 1)["feed"]
        }
        self.assertIn(parent.id, feed_ids)
        self.assertIn(companion.id, feed_ids)

    def test_raw_report_replies_use_varied_persona_reactions_without_forced_verification(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 71,
                "rounds": 2,
                "activation_probability": 0,
                "interventions": [
                    {
                        "id": "raw-claim",
                        "round": 1,
                        "text": "A serious allegation is attributed to an unnamed report.",
                        "political": False,
                        "content_kind": "custom_raw_event",
                        "creative_type": "raw_text",
                    }
                ],
            },
        )
        parent = simulation._inject(1)[0]
        replies = [simulation._create_post(agent, parent, 1) for agent in agents[:12]]
        self.assertTrue(
            all(reply.content_kind == "reported_event_response" for reply in replies)
        )
        self.assertGreater(len({reply.text for reply in replies}), 3)
        self.assertFalse(
            all(
                any(
                    phrase in reply.text.lower()
                    for phrase in {"source", "reporting", "article", "verify"}
                )
                for reply in replies
            )
        )

    def test_candidate_relevant_raw_event_gets_individually_stanced_reply(self):
        agents = make_agents()
        agents[0].opinion = 0.42
        simulation = Simulation(
            agents,
            {
                "seed": 79,
                "rounds": 2,
                "activation_probability": 0,
                "race": {
                    "axis": {"positive": "alpha", "negative": "beta"},
                    "candidates": [
                        {"id": "alpha", "name": "Alex Alpha", "aliases": ["Alpha"]},
                        {"id": "beta", "name": "Blair Beta", "aliases": ["Beta"]},
                    ],
                },
            },
        )
        simulation.queue_intervention(
            {
                "id": "raw-alpha-event",
                "round": 1,
                "text": "Alpha is named in a new town report.",
                "political": False,
                "content_kind": "custom_raw_event",
            }
        )
        parent = simulation._inject(1)[0]
        self.assertFalse(parent.political)
        self.assertTrue(parent.political_relevance)
        self.assertEqual(parent.candidate_mentions, ("alpha",))
        self.assertIsNone(parent.source_credibility)
        reply = simulation._create_post(agents[0], parent, 1)
        self.assertTrue(reply.political)
        self.assertTrue(reply.political_relevance)
        self.assertEqual(reply.candidate_mentions, ("alpha",))
        self.assertAlmostEqual(reply.stance, agents[0].opinion)
        viewer = agents[1]
        viewer.opinion = -0.35
        author_index = simulation.agents.index(agents[0])
        if author_index not in viewer.neighbors:
            viewer.neighbors.append(author_index)
        before = viewer.opinion
        with patch.object(simulation.rng, "random", return_value=0.0):
            simulation._expose(viewer, reply, 2)
        self.assertGreater(viewer.opinion, before)
        self.assertTrue(
            any(
                row["source_id"] == reply.id
                for row in simulation.agent_reasoning[viewer.id]
            )
        )

    def test_custom_event_creates_authored_network_discussion_and_live_edges(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 97,
                "rounds": 3,
                "activation_probability": 1.0,
                "post_probability": 0.8,
                "routine_life": {"post_probability": 0, "reply_probability": 0.1},
                "social_diffusion": {
                    "custom_event_response_probability": 1.0,
                    "custom_event_authored_reply_probability": 1.0,
                    "rule_authored_reply_probability": 1.0,
                    "broadcast_reach_multiplier": 1.5,
                    "network_reach_multiplier": 1.3,
                    "max_generations": 5,
                },
                "race": {
                    "axis": {"positive": "alpha", "negative": "beta"},
                    "candidates": [
                        {"id": "alpha", "name": "Alex Alpha", "aliases": ["Alpha"]},
                        {"id": "beta", "name": "Blair Beta", "aliases": ["Beta"]},
                    ],
                },
            },
        )
        simulation.queue_intervention(
            {
                "id": "live-alpha-event",
                "event_id": "live-alpha-event",
                "round": 1,
                "text": "Alpha is named in a new local report residents are discussing.",
                "reach": 1.0,
                "political": False,
                "content_kind": "custom_raw_event",
            }
        )
        summary = simulation.run()
        event = summary["custom_event_reactions"]["events"][0]
        self.assertGreater(event["direct_viewers"], 0)
        self.assertGreater(event["authored_discussion_posts"], 0)
        self.assertGreater(event["maximum_generation"], 1)
        self.assertGreater(len(summary["social_network"]["activity_edges"]), 0)
        self.assertTrue(
            any(
                message.diffusion_kind == "reply" and message.generation > 1
                for message in simulation.messages
            )
        )

    def test_llm_vote_intent_is_evidence_not_a_turnout_override(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 89,
                "rounds": 1,
                "activation_probability": 0,
                "voting": {
                    "llm_intent_mode": "evidence",
                    "llm_turnout_intent_weight": 0.22,
                },
            },
        )
        for agent in agents:
            agent.turnout_probability = 0.0
            simulation.register_vote_intent(
                agent.id,
                "positive",
                will_vote=True,
                source="fixture-luna",
                reason="I intend to participate.",
            )
        result = simulation._final_vote()
        self.assertEqual(result["llm_delegate_intents"], len(agents))
        self.assertEqual(result["llm_delegate_votes"], 0)
        self.assertLess(
            result["agent_responses"]["will_vote_yes"], len(agents)
        )

    def test_decision_factors_update_candidate_axis_without_sentiment_prompt_fields(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {"seed": 83, "rounds": 2, "activation_probability": 0},
        )
        before = agents[0].opinion
        simulation.apply_llm_action(
            agents[0].id,
            "take_no_action",
            {
                "interpretation": "This changes which option fits my household.",
                "decision_factors": [
                    {
                        "candidate": "positive",
                        "direction": "more_likely",
                        "importance": 0.8,
                        "confidence": 0.7,
                        "persistence": "temporary",
                        "reason": "The new information connects to a practical priority.",
                    }
                ],
                "participation_motivation": "slightly_increased",
                "salient_source_id": "fixture-event",
                "reason": "No public action.",
            },
            1,
            "fixture-luna",
        )
        self.assertGreater(agents[0].opinion, before)
        self.assertGreater(agents[0].turnout_probability, agents[0].initial_turnout_probability)
        latest = simulation.agent_memories[agents[0].id][-1]
        self.assertEqual(latest["decision_factors"][0]["candidate"], "positive")

    def test_rule_layer_can_propagate_without_fabricating_authored_prose(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 75,
                "rounds": 2,
                "activation_probability": 0,
                "social_diffusion": {"rule_authored_text": False},
                "interventions": [
                    {
                        "id": "source-item",
                        "round": 1,
                        "text": "A source item about reliable transit and services.",
                        "stance": 0.4,
                    }
                ],
            },
        )
        parent = simulation._inject(1)[0]
        reshare = simulation._create_post(agents[0], parent, 1)
        self.assertEqual(reshare.diffusion_kind, "reshare")
        self.assertEqual(reshare.content_kind, "rule_reshare")
        self.assertEqual(reshare.text, parent.text)
        event = simulation.events[-1]
        self.assertEqual(event["action"], "reshare_without_comment")
        self.assertIsNone(event["reply_to_agent"])

    def test_social_network_snapshot_traces_custom_event_viewers_and_transmission(self):
        agents = make_agents()
        simulation = Simulation(
            agents,
            {
                "seed": 77,
                "rounds": 2,
                "activation_probability": 0,
                "social_diffusion": {"rule_authored_text": False},
            },
        )
        simulation.queue_intervention(
            {
                "id": "live-town-event",
                "event_id": "live-town-event",
                "creative_id": "live-town-event",
                "round": 1,
                "text": "A live town event enters the resident feed.",
                "content_kind": "custom_raw_event",
                "reach": 1.0,
            }
        )
        before = simulation._social_network_snapshot()
        simulation.current_round = 1
        parent = simulation._inject(1)[0]
        simulation.message_seen_agents[parent.id].add(agents[1].id)
        simulation.root_exposure_agents[parent.id].add(agents[1].id)
        reshare = simulation._create_post(agents[0], parent, 1)
        simulation.message_seen_agents[reshare.id].add(agents[2].id)
        simulation.root_exposure_agents[parent.id].add(agents[2].id)
        graph = simulation._social_network_snapshot()
        self.assertEqual(len(graph["nodes"]), len(agents))
        self.assertGreater(len(graph["edges"]), 0)
        overlay = graph["custom_events"][0]
        self.assertIn(agents[1].id, overlay["direct_viewer_ids"])
        self.assertIn(agents[0].id, overlay["public_actor_ids"])
        self.assertIn(
            {"source": agents[0].id, "target": agents[2].id},
            overlay["transmission_edges"],
        )
        self.assertNotEqual(before["revision"], graph["revision"])
        self.assertIn(
            agents[0].id,
            graph["recent_active_node_ids"],
        )
        self.assertIn(
            agents[2].id,
            graph["recent_active_node_ids"],
        )
        self.assertTrue(
            any(
                edge["source"] == agents[0].id
                and edge["target"] == agents[2].id
                for edge in graph["activity_edges"]
            )
        )


if __name__ == "__main__":
    unittest.main()
