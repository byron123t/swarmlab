from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _round_number(path: Path) -> int | None:
    name = path.name
    for suffix in (".json.gz", ".json"):
        if name.endswith(suffix):
            value = name.removeprefix("round-")[: -len(suffix)]
            return int(value) if value.isdigit() else None
    return None


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _compress_json(path: Path, *, compresslevel: int) -> tuple[Path, int, int]:
    destination = path.with_suffix(path.suffix + ".gz")
    temporary = destination.with_name(destination.name + ".tmp")
    source_bytes = path.stat().st_size
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    with gzip.open(
        temporary,
        "wt",
        encoding="utf-8",
        compresslevel=max(1, min(9, int(compresslevel))),
    ) as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    with gzip.open(temporary, "rt", encoding="utf-8") as handle:
        json.load(handle)
    temporary.replace(destination)
    compressed_bytes = destination.stat().st_size
    path.unlink()
    return destination, source_bytes, compressed_bytes


def compact_dashboard_logs(
    root: str | Path, *, compresslevel: int = 6, dry_run: bool = False
) -> dict[str, Any]:
    """Losslessly gzip trace snapshots and repair replay integrity metadata."""

    root = Path(root)
    compressed_files = 0
    source_bytes = 0
    stored_bytes = 0
    total_trace_bytes = 0
    runs_updated = 0
    run_rows: list[dict[str, Any]] = []
    if not root.is_dir():
        raise ValueError(f"dashboard run root does not exist: {root}")

    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        trace_dir = run_dir / "trace"
        raw_paths = sorted(trace_dir.glob("round-*.json"))
        if dry_run:
            source_bytes += sum(path.stat().st_size for path in raw_paths)
            compressed_files += len(raw_paths)
            continue
        for path in raw_paths:
            _destination, before, after = _compress_json(
                path, compresslevel=compresslevel
            )
            compressed_files += 1
            source_bytes += before
            stored_bytes += after

        trace_paths = [
            path
            for path in trace_dir.glob("round-*.json.gz")
            if _round_number(path) is not None
        ]
        by_round = {_round_number(path): path for path in trace_paths}
        rounds = sorted(value for value in by_round if value is not None)
        if not rounds:
            continue
        total_trace_bytes += sum(path.stat().st_size for path in trace_paths)
        latest_path = by_round[rounds[-1]]

        index_path = run_dir / "round-index.jsonl"
        if index_path.is_file():
            index_rows: list[dict[str, Any]] = []
            for line in index_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                round_number = int(row.get("trace_round", 0))
                trace_path = by_round.get(round_number)
                if trace_path is not None:
                    row.update(
                        {
                            "trace_file": str(trace_path.relative_to(run_dir)),
                            "sha256": _digest(trace_path),
                            "bytes": trace_path.stat().st_size,
                            "storage_encoding": "gzip",
                        }
                    )
                index_rows.append(row)
            _write_jsonl(index_path, index_rows)

        manifest_path = run_dir / "trace-manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["available_rounds"] = rounds
            manifest["missing_rounds"] = sorted(
                set(range(1, int(manifest.get("current_round", rounds[-1])) + 1))
                - set(rounds)
            )
            manifest["storage"] = {
                "trace_compression": "gzip",
                "gzip_level": int(compresslevel),
                "lossless": True,
                "one_complete_snapshot_per_round": True,
                "compacted": True,
            }
            files = manifest.setdefault("files", {})
            files["latest_trace"] = str(latest_path.relative_to(run_dir))
            files["latest_trace_sha256"] = _digest(latest_path)
            _write_json(manifest_path, manifest)

        run_path = run_dir / "run.json"
        if run_path.is_file():
            run_record = json.loads(run_path.read_text(encoding="utf-8"))
            trace_record = run_record.get("trace")
            if isinstance(trace_record, dict):
                trace_record["trace_file"] = str(latest_path.relative_to(run_dir))
                trace_record["trace_rounds"] = len(rounds)
            run_record["log_storage"] = {
                "trace_compression": "gzip",
                "lossless": True,
            }
            _write_json(run_path, run_record)
            runs_updated += 1
            run_rows.append(
                {"id": run_dir.name, "record": run_record, "rounds": len(rounds)}
            )

    latest_path = root / "latest.json"
    if not dry_run and latest_path.is_file():
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        latest_run = Path(str(latest.get("run_directory", ""))).name
        matching = next(
            (row for row in run_rows if row["id"] == latest_run), None
        )
        if matching:
            run_directory = latest.get("run_directory")
            latest.update(matching["record"])
            latest["run_directory"] = run_directory
            _write_json(latest_path, latest)

    return {
        "schema": "swarmlab-log-compaction-v1",
        "root": str(root),
        "dry_run": dry_run,
        "compressed_files": compressed_files,
        "runs_updated": runs_updated,
        "source_bytes": source_bytes,
        "stored_bytes": stored_bytes,
        "total_trace_bytes": total_trace_bytes,
        "bytes_reclaimed": max(0, source_bytes - stored_bytes),
        "trace_compression": "gzip",
        "lossless": True,
    }
