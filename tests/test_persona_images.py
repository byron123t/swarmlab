import json
import tempfile
import unittest
from pathlib import Path

from swarmlab.dashboard import LiveSimulation
from swarmlab.media import GPTImage2Adapter, GeneratedMedia
from swarmlab.persona_images import (
    attach_cached_persona_portraits,
    build_persona_portrait_prompt,
    load_cached_persona_portraits,
    pregenerate_persona_portraits,
)


class FakeImageAdapter:
    backend = "adjacent_script"
    model = "fixture-gpt-image-2"

    def __init__(self, root: Path):
        self.root = root
        self.calls = []
        self.max_attempts = 1

    def available(self):
        return True, None

    def generate(self, spec, run_id):
        self.calls.append(dict(spec))
        output = (
            self.root
            / "runs"
            / "persona-portraits"
            / f"run-{run_id}"
            / f"{spec['id']}.{spec['output_format']}"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fixture-persona-image")
        return GeneratedMedia(
            path=output,
            public_url="/unused-by-persona-cache",
            model=self.model,
        )


def fixture_profile(profile_id="persona-one"):
    return {
        "id": profile_id,
        "alias": "Resident-TEST",
        "demographics": {
            "age_band": "65_plus",
            "sex": "female",
            "race": "black_alone",
            "hispanic": "no",
        },
        "identity_and_life_stage": {
            "synthetic_exact_age": 72,
            "life_stage": "retired longtime resident",
        },
        "work_and_resources": {"occupation": "retired library worker"},
        "household": {"household_size": 2, "children_at_home": 0},
        "pets": {"dogs": 1, "cats": 0},
        "home": {
            "tenure": "owner",
            "housing_type": "small detached house",
            "approximate_era": "built in the 1950s",
            "neighborhood_area": "West Side",
        },
        "preferences": {
            "city_aesthetic": "tree-lined, historic, and walkable",
            "shopping_pattern": "small weekly grocery trips",
            "transport_pattern": "mostly drives and walks nearby",
        },
        "daily_routine": {
            "weekday_morning": "coffee and a dog walk",
            "weekday_afternoon": "appointments or volunteering",
            "weekday_evening": "reading at home",
        },
        "relationships": {"social_circle": "neighbors and former coworkers"},
        "issue_interests": ["parks", "housing", "city services"],
        "life_story": "A fictional retired resident with a dog and a small older home.",
    }


class PersonaImageTest(unittest.TestCase):
    def test_persona_prompt_mode_uses_the_structured_portrait_prompt_verbatim(self):
        prompt = "Fictional resident portrait with a Sigma 85mm f/1.4 lens."
        self.assertEqual(
            GPTImage2Adapter._prompt(
                {"prompt_mode": "persona_portrait", "prompt": prompt}
            ),
            prompt,
        )

    def test_prompt_uses_deep_profile_data_and_requested_camera_language(self):
        prompt = build_persona_portrait_prompt(
            fixture_profile(),
            locale={"jurisdiction": "Fixture City, Michigan"},
            camera_preset={
                "id": "canon-telephoto",
                "prompt": "Canon EOS Digital Rebel XTi, 100-300 mm Canon f/5.6, exposure time: 1/160, ISO 400",
            },
        )
        self.assertIn("approximately age 72", prompt)
        self.assertIn("retired library worker", prompt)
        self.assertIn("household of 2", prompt)
        self.assertIn("1 dogs", prompt)
        self.assertIn("small detached house", prompt)
        self.assertIn("tree-lined, historic, and walkable", prompt)
        self.assertIn("coffee and a dog walk", prompt)
        self.assertIn("Canon EOS Digital Rebel XTi", prompt)
        self.assertIn("one ordinary fictional adult", prompt)
        self.assertIn("no political signs", prompt)
        self.assertIn("no text", prompt)

    def test_generation_is_resumable_and_cached_for_optional_dashboard_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "personas.json"
            scenario_path = root / "scenario.json"
            catalog = {"schema": "fixture", "profiles": [fixture_profile()]}
            catalog_path.write_text(json.dumps(catalog))
            scenario_path.write_text(
                json.dumps(
                    {
                        "persona_catalog": "personas.json",
                        "locale": {"jurisdiction": "Fixture City, Michigan"},
                        "persona_portraits": {
                            "defaults": {
                                "size": "1024x1024",
                                "quality": "medium",
                                "output_format": "jpeg",
                            }
                        },
                    }
                )
            )
            adapter = FakeImageAdapter(root)
            first = pregenerate_persona_portraits(
                scenario_path=scenario_path,
                project_root=root,
                adapter=adapter,
            )
            self.assertEqual(first["status"], "complete")
            self.assertEqual(first["generated"], 1)
            self.assertEqual(len(adapter.calls), 1)
            self.assertEqual(adapter.calls[0]["prompt_mode"], "persona_portrait")
            self.assertTrue(Path(first["manifest"]).is_file())

            second = pregenerate_persona_portraits(
                scenario_path=scenario_path,
                project_root=root,
                adapter=adapter,
            )
            self.assertEqual(second["generated"], 0)
            self.assertEqual(second["reused"], 1)
            self.assertEqual(len(adapter.calls), 1)

            portraits = load_cached_persona_portraits(
                scenario_path=scenario_path,
                project_root=root,
            )
            self.assertIn("persona-one", portraits)
            self.assertTrue(
                portraits["persona-one"]["portrait_url"].startswith(
                    "/persona-images/"
                )
            )
            attached = attach_cached_persona_portraits(catalog, portraits)
            self.assertEqual(attached["persona_portraits"]["attached"], 1)
            self.assertTrue(attached["profiles"][0]["portrait_synthetic"])

            disabled = LiveSimulation(
                scenario_path,
                scenario_path,
                0,
                root,
                root / "llm-api",
                media_generation_enabled=False,
            )
            self.assertFalse(disabled.persona_portrait_state["enabled"])
            enabled = LiveSimulation(
                scenario_path,
                scenario_path,
                0,
                root,
                root / "llm-api",
                media_generation_enabled=False,
                enable_persona_images=True,
            )
            self.assertTrue(enabled.persona_portrait_state["enabled"])
            self.assertEqual(enabled.persona_portrait_state["loaded"], 1)

    def test_dry_run_resolves_prompts_without_checking_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "personas.json").write_text(
                json.dumps({"profiles": [fixture_profile()]})
            )
            scenario = root / "scenario.json"
            scenario.write_text(
                json.dumps(
                    {
                        "persona_catalog": "personas.json",
                        "locale": {"name": "Fixture City"},
                    }
                )
            )
            state = pregenerate_persona_portraits(
                scenario_path=scenario,
                project_root=root,
                dry_run=True,
            )
            self.assertEqual(state["status"], "dry_run")
            self.assertEqual(state["pending_generation"], 1)
            self.assertIn("Profile grounding", state["prompts"][0]["prompt"])


if __name__ == "__main__":
    unittest.main()
