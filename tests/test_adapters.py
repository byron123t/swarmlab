import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from swarmlab.ingest import LiteLLMVisionAdapter
from swarmlab.media import (
    GPTImage2Adapter,
    MediaGenerationError,
    _safe_provider_error,
)


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class AdapterTest(unittest.TestCase):
    def test_litellm_image_retries_transient_gateway_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = GPTImage2Adapter(
                root,
                config={
                    "backend": "litellm",
                    "api_key_env": "TEST_IMAGE_KEY",
                    "max_attempts": 3,
                    "retry_backoff_seconds": 0,
                },
            )
            gateway_error = HTTPError(
                "http://fixture.invalid",
                504,
                "Gateway Timeout",
                {},
                io.BytesIO(b"gateway timeout"),
            )
            success = FakeHTTPResponse(
                {
                    "data": [
                        {
                            "b64_json": base64.b64encode(b"fixture-image").decode(
                                "ascii"
                            )
                        }
                    ]
                }
            )
            with patch.dict(os.environ, {"TEST_IMAGE_KEY": "fixture"}), patch(
                "swarmlab.media.urlopen", side_effect=[gateway_error, success]
            ) as mocked:
                generated = adapter.generate(
                    {"id": "retry-fixture", "prompt": "A policy graphic"}, 1
                )
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(generated.path.read_bytes(), b"fixture-image")
            self.assertEqual(generated.attempts, 2)

    def test_litellm_image_does_not_retry_permanent_client_error(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = GPTImage2Adapter(
                Path(directory),
                config={
                    "backend": "litellm",
                    "api_key_env": "TEST_IMAGE_KEY",
                    "max_attempts": 3,
                    "retry_backoff_seconds": 0,
                },
            )
            client_error = HTTPError(
                "http://fixture.invalid",
                400,
                "Bad Request",
                {},
                io.BytesIO(b"bad request"),
            )
            with patch.dict(os.environ, {"TEST_IMAGE_KEY": "fixture"}), patch(
                "swarmlab.media.urlopen", side_effect=client_error
            ) as mocked, self.assertRaisesRegex(
                MediaGenerationError, "after 1 attempt"
            ) as caught:
                adapter.generate(
                    {"id": "bad-fixture", "prompt": "A policy graphic"}, 1
                )
            self.assertEqual(mocked.call_count, 1)
            details = caught.exception.as_dict()
            self.assertEqual(details["status_code"], 400)
            self.assertEqual(details["attempts"], 1)
            self.assertFalse(details["retryable"])
            self.assertEqual(details["endpoint"], "images/generations")

    def test_media_command_enforces_synthetic_label_and_safe_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm_api = root / "llm-api"
            llm_api.mkdir()
            (llm_api / "image_gen_gpt_image_2.py").write_text("# fixture\n")
            adapter = GPTImage2Adapter(root, llm_api)
            command, output = adapter.command(
                {"id": "issue-card", "prompt": "A civic issue card"}, run_id=3
            )
            self.assertIn("SIMULATED", command[2])
            self.assertTrue(output.is_relative_to(adapter.project_root))
            self.assertEqual(output.name, "issue-card.png")

    def test_media_command_accepts_project_local_reference_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm_api = root / "llm-api"
            llm_api.mkdir()
            (llm_api / "image_gen_gpt_image_2.py").write_text("# fixture\n")
            reference = root / "candidate.jpg"
            reference.write_bytes(b"fixture")
            adapter = GPTImage2Adapter(root, llm_api)
            command, _output = adapter.command(
                {
                    "id": "reference-card",
                    "prompt": "A community portrait",
                    "creative_type": "community_fluff",
                    "reference_image": "candidate.jpg",
                },
                run_id=1,
            )
            self.assertEqual(command[-2:], ["--image", str(reference.resolve())])
            self.assertIn("community promotion", command[2])

    def test_litellm_requires_environment_key_and_parses_json_fences(self):
        adapter = LiteLLMVisionAdapter({"enabled": True, "api_key_env": "TEST_LLM_KEY"})
        with patch.dict(os.environ, {}, clear=True):
            available, reason = adapter.available()
        self.assertFalse(available)
        self.assertIn("TEST_LLM_KEY", reason)
        parsed = adapter._extract_json('```json\n{"summary":"ok"}\n```')
        self.assertEqual(parsed["summary"], "ok")

    def test_image_provider_diagnostic_redacts_credentials(self):
        diagnostic = _safe_provider_error(
            "HTTP 401 Authorization: Bearer secret-token API_KEY=also-secret"
        )
        self.assertIn("HTTP 401", diagnostic)
        self.assertNotIn("secret-token", diagnostic)
        self.assertNotIn("also-secret", diagnostic)

    def test_litellm_extracts_json_from_required_tool_call(self):
        payload = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "record_policy_graphic_analysis",
                                    "arguments": '{"summary":"tool result","topics":["housing"]}',
                                }
                            }
                        ],
                    },
                }
            ]
        }
        parsed = LiteLLMVisionAdapter._assistant_json(payload, "vision")
        self.assertEqual(parsed["summary"], "tool result")

    def test_litellm_extracts_json_from_typed_content_blocks(self):
        payload = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [
                            {"type": "text", "text": '{"summary":"block result"}'}
                        ]
                    },
                }
            ]
        }
        parsed = LiteLLMVisionAdapter._assistant_json(payload, "vision")
        self.assertEqual(parsed["summary"], "block result")

    def test_litellm_empty_response_reports_finish_reason(self):
        payload = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": None, "reasoning_content": "thinking"},
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "finish_reason=length"):
            LiteLLMVisionAdapter._assistant_json(payload, "vision")


if __name__ == "__main__":
    unittest.main()
