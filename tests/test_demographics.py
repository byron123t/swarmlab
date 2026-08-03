import json
import unittest
from pathlib import Path

from swarmlab.demographics import build_demographic_audit
from swarmlab.personas import resolve_persona_catalog
from swarmlab.population import build_population, load_population
from swarmlab.race import locale_context
from swarmlab.simulation import Simulation
from swarmlab.strategies import expand_strategy_scenario


ROOT = Path(__file__).resolve().parents[1]


class DemographicAuditTest(unittest.TestCase):
    def setUp(self):
        scenario_path = ROOT / "examples" / "ann_arbor_mayoral_dashboard.json"
        self.scenario = expand_strategy_scenario(
            json.loads(scenario_path.read_text()), scenario_path.parent
        )
        self.records, _ = load_population(
            ROOT / "examples" / "ann_arbor_population.json"
        )
        self.agents = build_population(
            self.records,
            600,
            seed=self.scenario.get("population_seed", self.scenario["seed"]),
            weight_adjustments=self.scenario["population_adjustments"],
        )
        self.catalog = resolve_persona_catalog(
            self.agents,
            self.scenario,
            scenario_path.parent,
            locale=locale_context(self.scenario),
        )
        self.audit = build_demographic_audit(
            self.records,
            self.agents,
            self.catalog,
            self.scenario["population_adjustments"],
            config=self.scenario["demographic_audit"],
        )

    def cohort(self, cohort_id):
        return next(
            row
            for row in self.audit["headline_cohorts"]
            if row["id"] == cohort_id
        )

    def test_summer_panel_is_older_white_and_has_very_few_undergraduates(self):
        self.assertLess(
            self.cohort("undergraduates-present")["summer_target_share"], 0.01
        )
        self.assertLess(
            self.cohort("college-students-present")["summer_target_share"], 0.04
        )
        self.assertGreater(self.cohort("age-65-plus")["summer_target_share"], 0.31)
        self.assertGreater(self.cohort("age-55-plus")["summer_target_share"], 0.50)
        self.assertGreater(self.cohort("white-residents")["summer_target_share"], 0.68)
        self.assertGreater(
            self.cohort("white-age-55-plus")["summer_target_share"], 0.34
        )

    def test_agents_and_persona_weights_track_configured_margins(self):
        representation = self.audit["representativeness"]
        self.assertTrue(
            representation["all_margin_cells_within_finite_swarm_diagnostic"]
        )
        self.assertLess(
            representation["maximum_agent_error_percentage_points"], 1.5
        )
        for trait in ("age_band", "student", "race"):
            self.assertGreaterEqual(
                self.audit["persona_assignment_fidelity"][trait]["match_rate"],
                0.99,
            )

    def test_luna_context_uses_each_residents_sampled_demographics(self):
        self.catalog["demographic_audit"] = self.audit
        simulation = Simulation(
            self.agents, self.scenario, persona_catalog=self.catalog
        )
        for agent in self.agents[:25]:
            context = simulation.persona_context(agent.id)
            self.assertEqual(context["demographics"], agent.traits)
            self.assertEqual(
                context["resident_instance"]["demographic_traits"], agent.traits
            )


if __name__ == "__main__":
    unittest.main()
