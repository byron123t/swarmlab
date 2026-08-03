import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from swarmlab.logs import compact_dashboard_logs


class LogCompactionTest(unittest.TestCase):
    def test_compaction_is_lossless_idempotent_and_repairs_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "fixture-run"
            trace = run / "trace"
            trace.mkdir(parents=True)
            payloads = []
            for round_number in (1, 2):
                payload = {
                    "round": round_number,
                    "dashboard_state": {"summary": {"round": round_number}},
                    "simulation": {"agents": [{"id": "resident-1"}]},
                }
                payloads.append(payload)
                (trace / f"round-{round_number:04d}.json").write_text(
                    json.dumps(payload, indent=2)
                )
            (run / "run.json").write_text(
                json.dumps({"trace": {"trace_file": "trace/round-0002.json"}})
            )
            (run / "trace-manifest.json").write_text(
                json.dumps(
                    {
                        "current_round": 2,
                        "files": {"latest_trace": "trace/round-0002.json"},
                    }
                )
            )
            (run / "round-index.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "trace_round": round_number,
                            "trace_file": f"trace/round-{round_number:04d}.json",
                        }
                    )
                    + "\n"
                    for round_number in (1, 2)
                )
            )

            result = compact_dashboard_logs(root)

            self.assertEqual(result["compressed_files"], 2)
            self.assertGreater(result["bytes_reclaimed"], 0)
            for round_number, expected in zip((1, 2), payloads):
                path = trace / f"round-{round_number:04d}.json.gz"
                self.assertTrue(path.is_file())
                self.assertFalse(
                    (trace / f"round-{round_number:04d}.json").exists()
                )
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle), expected)
            manifest = json.loads((run / "trace-manifest.json").read_text())
            latest = trace / "round-0002.json.gz"
            self.assertEqual(
                manifest["files"]["latest_trace"], "trace/round-0002.json.gz"
            )
            self.assertEqual(
                manifest["files"]["latest_trace_sha256"],
                hashlib.sha256(latest.read_bytes()).hexdigest(),
            )
            second = compact_dashboard_logs(root)
            self.assertEqual(second["compressed_files"], 0)


if __name__ == "__main__":
    unittest.main()
