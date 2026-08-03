from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .provider_diagnostics import safe_transport_diagnostic

_SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_SAFE_SIZE = re.compile(r"^[0-9]{3,4}x[0-9]{3,4}$")


def _safe_provider_error(value: str) -> str:
    """Return a short diagnostic without echoing bearer tokens or API keys."""

    redacted = re.sub(
        r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+",
        r"\1[REDACTED]",
        value,
    )
    redacted = re.sub(
        r"(?i)(api[-_ ]?key|bearer)(\s*[:=]?\s*)[^\s,;]+",
        r"\1\2[REDACTED]",
        redacted,
    )
    lines = [line.strip() for line in redacted.splitlines() if line.strip()]
    return " | ".join(lines[-4:])[-700:]


@dataclass(frozen=True)
class GeneratedMedia:
    path: Path
    public_url: str
    model: str = "gpt-image-2"
    attempts: int = 1


class MediaGenerationError(RuntimeError):
    """A sanitized, machine-readable terminal media provider failure."""

    def __init__(
        self,
        message: str,
        *,
        category: str,
        attempts: int = 1,
        max_attempts: int = 1,
        retryable: bool = False,
        status_code: int | None = None,
        endpoint: str | None = None,
        backend: str | None = None,
        model: str | None = None,
    ):
        safe_message = _safe_provider_error(message) or "media generation failed"
        super().__init__(safe_message)
        self.category = category
        self.attempts = max(1, int(attempts))
        self.max_attempts = max(1, int(max_attempts))
        self.retryable = bool(retryable)
        self.status_code = status_code
        self.endpoint = endpoint
        self.backend = backend
        self.model = model

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "message": str(self),
            "category": self.category,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "retryable": self.retryable,
            "retry_exhausted": self.retryable
            and self.attempts >= self.max_attempts,
            "status_code": self.status_code,
            "endpoint": self.endpoint,
            "backend": self.backend,
            "model": self.model,
        }


def media_error_details(
    error: Exception,
    *,
    backend: str | None = None,
    model: str | None = None,
    max_attempts: int = 1,
) -> dict[str, Any]:
    if isinstance(error, MediaGenerationError):
        return error.as_dict()
    return {
        "type": type(error).__name__,
        "message": _safe_provider_error(str(error)) or "media generation failed",
        "category": "unexpected_error",
        "attempts": 1,
        "max_attempts": max(1, int(max_attempts)),
        "retryable": False,
        "retry_exhausted": False,
        "status_code": None,
        "endpoint": None,
        "backend": backend,
        "model": model,
    }


class GPTImage2Adapter:
    """Call the existing adjacent llm-api image script without importing its secrets."""

    def __init__(
        self,
        project_root: Path,
        llm_api_path: Path | None = None,
        config: Mapping[str, Any] | None = None,
    ):
        self.project_root = project_root.resolve()
        self.config = dict(config or {})
        self.backend = str(self.config.get("backend", "adjacent_script"))
        base = llm_api_path or (self.project_root / "../llm-api")
        if not base.is_absolute():
            base = self.project_root / base
        self.llm_api_path = base.resolve()
        self.script_path = self.llm_api_path / "image_gen_gpt_image_2.py"
        venv_python = self.llm_api_path / ".venv/bin/python"
        self.python = venv_python if venv_python.is_file() else Path(sys.executable)
        configured_output = self.config.get("output_root", "runs/dashboard-media")
        output_root = Path(str(configured_output))
        if not output_root.is_absolute():
            output_root = self.project_root / output_root
        self.output_root = output_root.resolve()
        try:
            self.output_root.relative_to(self.project_root)
        except ValueError as error:
            raise ValueError("image output_root must be inside the project root") from error
        self.model = str(self.config.get("model", "azure-nairr-gpt-image-2"))
        self.base_url = str(
            os.environ.get(
                "SWARMLAB_LITELLM_BASE_URL",
                self.config.get("base_url", "http://messi.eecs.umich.edu:8080/v1"),
            )
        ).rstrip("/")
        self.api_key_env = str(self.config.get("api_key_env", "LITELLM_API_KEY"))
        self.timeout = max(30, min(900, int(self.config.get("timeout_seconds", 600))))
        self.max_attempts = max(1, min(5, int(self.config.get("max_attempts", 3))))
        self.retry_backoff = max(
            0.0, min(30.0, float(self.config.get("retry_backoff_seconds", 2.0)))
        )

    def available(self) -> tuple[bool, str | None]:
        if self.backend == "litellm":
            if not self.base_url.startswith(("http://", "https://")):
                return False, "LiteLLM image base URL must use http or https"
            if not os.environ.get(self.api_key_env):
                return False, f"set {self.api_key_env} before generating images"
            return True, None
        if self.backend != "adjacent_script":
            return False, f"unsupported image backend: {self.backend}"
        if not self.llm_api_path.is_dir():
            return False, f"llm-api directory not found: {self.llm_api_path}"
        if not self.script_path.is_file():
            return False, f"GPT Image 2 script not found: {self.script_path}"
        if not self.python.is_file():
            return False, f"Python executable not found: {self.python}"
        return True, None

    @staticmethod
    def _prompt(spec: Mapping[str, Any]) -> str:
        if str(spec.get("prompt_mode", "")) == "persona_portrait":
            return str(spec.get("prompt", "")).strip()
        creative_type = str(spec.get("creative_type", "policy_promotion"))
        lead = {
            "community_fluff": "Create a warm community promotion image with candid local-life energy. ",
            "endorsement": "Create a polished public-service endorsement graphic with an editorial layout. ",
            "meme": "Create a light, good-natured local-policy meme image that remains respectful. ",
            "policy_contrast": "Create a clear editorial policy-comparison graphic focused on substantive choices. ",
            "record_critique": "Create a restrained editorial accountability graphic about a documented public record. ",
            "attack": "Create a forceful but factual policy-accountability graphic without personal insults. ",
            "attack_poster": "Create a high-contrast issue-accountability poster centered on one documented policy question, without personal insults. ",
            "event_recap": "Create a civic-event recap graphic showing neighbors listening and asking questions. ",
        }.get(
            creative_type,
            "Create a polished local-policy promotion graphic focused on practical results. ",
        )
        grounding_bits: list[str] = []
        for row in spec.get("grounding", []):
            if not isinstance(row, Mapping):
                continue
            text = str(row.get("text") or row.get("label") or "").strip()
            if text:
                status = str(row.get("status", "")).strip()
                grounding_bits.append(f"{text}" + (f" [{status}]" if status else ""))
        grounding = (
            " Ground the visual only in these supplied details: "
            + " | ".join(grounding_bits[:6])
            + "."
            if grounding_bits
            else ""
        )
        persona_direction = str(spec.get("persona_media_direction", "")).strip()
        persona_grounding = (
            " Persona-fit direction: " + persona_direction
            if persona_direction
            else ""
        )
        return (
            lead
            + "Use a clean, readable composition and constructive civic visual language. "
            "Do not invent numbers, quotations, logos, endorsements, or allegations. "
            "Include a small, clearly readable 'SIMULATED' footer label. "
            + str(spec.get("prompt", "")).strip()
            + grounding
            + persona_grounding
        )

    def command(self, spec: Mapping[str, Any], run_id: int) -> tuple[list[str], Path]:
        media_id = str(spec.get("id", ""))
        if not _SAFE_ID.fullmatch(media_id):
            raise ValueError(f"invalid media id: {media_id!r}")
        prompt = str(spec.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"media item {media_id!r} has no prompt")

        size = str(spec.get("size", "1024x1024"))
        if not _SAFE_SIZE.fullmatch(size):
            raise ValueError(f"invalid image size: {size!r}")
        quality = str(spec.get("quality", "medium"))
        if quality not in {"low", "medium", "high"}:
            raise ValueError(f"invalid image quality: {quality!r}")
        output_format = str(spec.get("output_format", "png"))
        if output_format not in {"png", "jpeg", "webp"}:
            raise ValueError(f"invalid image output format: {output_format!r}")

        output_dir = self.output_root / f"run-{run_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{media_id}.{output_format}"

        safe_prompt = self._prompt(spec)
        command = [
            str(self.python),
            str(self.script_path),
            safe_prompt,
            "--output",
            str(output_path),
            "--size",
            size,
            "--quality",
            quality,
            "--output-format",
            output_format,
        ]
        reference = self._reference_image(spec)
        if reference is not None:
            command.extend(["--image", str(reference)])
        return command, output_path

    def _reference_image(self, spec: Mapping[str, Any]) -> Path | None:
        raw = str(spec.get("reference_image", "")).strip()
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = self.project_root / path
        path = path.resolve()
        try:
            path.relative_to(self.project_root)
        except ValueError as error:
            raise ValueError("reference_image must be inside the project root") from error
        if not path.is_file():
            raise FileNotFoundError(f"reference image not found: {path}")
        return path

    @staticmethod
    def _multipart_body(
        fields: Mapping[str, str], image_path: Path
    ) -> tuple[bytes, str]:
        boundary = "----swarmlab-gpt-image-2-boundary"
        chunks: list[bytes] = []
        for name, value in fields.items():
            chunks.extend(
                [
                    f"--{boundary}\r\n".encode(),
                    (
                        f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    ).encode(),
                    str(value).encode(),
                    b"\r\n",
                ]
            )
        mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    'Content-Disposition: form-data; name="image"; '
                    f'filename="{image_path.name}"\r\n'
                ).encode(),
                f"Content-Type: {mime}\r\n\r\n".encode(),
                image_path.read_bytes(),
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        return b"".join(chunks), f"multipart/form-data; boundary={boundary}"

    def generate(self, spec: Mapping[str, Any], run_id: int) -> GeneratedMedia:
        available, reason = self.available()
        if not available:
            raise MediaGenerationError(
                str(reason),
                category="configuration",
                attempts=1,
                max_attempts=self.max_attempts,
                backend=self.backend,
                model=self.model,
            )
        if self.backend == "litellm":
            return self._generate_litellm(spec, run_id)
        command, output_path = self.command(spec, run_id)
        try:
            result = subprocess.run(
                command,
                cwd=self.llm_api_path,
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise MediaGenerationError(
                "GPT Image 2 generation timed out after 15 minutes",
                category="timeout",
                attempts=1,
                max_attempts=1,
                retryable=True,
                endpoint=str(self.script_path),
                backend=self.backend,
                model=self.model,
            ) from error
        if result.returncode:
            diagnostic = _safe_provider_error(result.stderr or result.stdout)
            raise MediaGenerationError(
                f"adjacent GPT Image 2 generator exited with code {result.returncode}; "
                + (diagnostic or "no provider diagnostic was returned"),
                category="adjacent_process",
                attempts=1,
                max_attempts=1,
                endpoint=str(self.script_path),
                backend=self.backend,
                model=self.model,
            )
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise MediaGenerationError(
                "GPT Image 2 generator returned without an image file",
                category="invalid_response",
                attempts=1,
                max_attempts=1,
                endpoint=str(self.script_path),
                backend=self.backend,
                model=self.model,
            )
        relative = output_path.relative_to(self.output_root)
        return GeneratedMedia(
            path=output_path,
            public_url="/generated-media/" + relative.as_posix(),
        )

    def _generate_litellm(
        self, spec: Mapping[str, Any], run_id: int
    ) -> GeneratedMedia:
        _command, output_path = self.command(spec, run_id)
        prompt = self._prompt(spec)
        body = {
            "model": self.model,
            "prompt": prompt,
            "n": 1,
            "size": str(spec.get("size", "1024x1024")),
            "quality": str(spec.get("quality", "medium")),
        }
        payload: dict[str, Any] | None = None
        completed_attempts = 0
        transient_codes = {408, 429, 500, 502, 503, 504}
        reference = self._reference_image(spec)
        for attempt in range(1, self.max_attempts + 1):
            if reference is None:
                data = json.dumps(body).encode("utf-8")
                content_type = "application/json"
                endpoint = "images/generations"
            else:
                data, content_type = self._multipart_body(
                    {
                        "model": self.model,
                        "prompt": str(body["prompt"]),
                        "n": "1",
                        "size": str(body["size"]),
                        "quality": str(body["quality"]),
                    },
                    reference,
                )
                endpoint = "images/edits"
            request = Request(
                f"{self.base_url}/{endpoint}",
                data=data,
                headers={
                    "Authorization": f"Bearer {os.environ[self.api_key_env]}",
                    "Content-Type": content_type,
                },
                method="POST",
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    raw_response = response.read().decode("utf-8", "replace")
                try:
                    payload = json.loads(raw_response)
                except json.JSONDecodeError as error:
                    raise MediaGenerationError(
                        "LiteLLM image response was not JSON: "
                        + _safe_provider_error(raw_response),
                        category="invalid_response",
                        attempts=attempt,
                        max_attempts=self.max_attempts,
                        endpoint=endpoint,
                        backend=self.backend,
                        model=self.model,
                    ) from error
                completed_attempts = attempt
                break
            except HTTPError as error:
                detail = _safe_provider_error(
                    error.read().decode("utf-8", "replace")
                )
                if error.code in transient_codes and attempt < self.max_attempts:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise MediaGenerationError(
                    f"LiteLLM image request failed with HTTP {error.code} "
                    f"after {attempt} attempt{'s' if attempt != 1 else ''}"
                    + (f": {detail}" if detail else ""),
                    category="provider_http",
                    attempts=attempt,
                    max_attempts=self.max_attempts,
                    retryable=error.code in transient_codes,
                    status_code=error.code,
                    endpoint=endpoint,
                    backend=self.backend,
                    model=self.model,
                ) from error
            except (URLError, TimeoutError) as error:
                if attempt < self.max_attempts:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                transport = safe_transport_diagnostic(error)
                raise MediaGenerationError(
                    "LiteLLM image request failed after "
                    f"{attempt} attempts: {transport['classification']}: "
                    f"{transport['message']}",
                    category=str(transport["classification"]),
                    attempts=attempt,
                    max_attempts=self.max_attempts,
                    retryable=True,
                    endpoint=endpoint,
                    backend=self.backend,
                    model=self.model,
                ) from error
        if payload is None:
            raise MediaGenerationError(
                "LiteLLM image request returned no response",
                category="empty_response",
                attempts=max(1, completed_attempts),
                max_attempts=self.max_attempts,
                endpoint="images/generations",
                backend=self.backend,
                model=self.model,
            )
        try:
            item = payload["data"][0]
            if item.get("b64_json"):
                content = base64.b64decode(item["b64_json"])
            elif item.get("url"):
                with urlopen(str(item["url"]), timeout=120) as response:
                    content = response.read()
            else:
                raise KeyError("image payload")
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise MediaGenerationError(
                "LiteLLM image response contained neither image bytes nor a URL",
                category="invalid_response",
                attempts=max(1, completed_attempts),
                max_attempts=self.max_attempts,
                endpoint=endpoint,
                backend=self.backend,
                model=self.model,
            ) from error
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(content)
        relative = output_path.relative_to(self.output_root)
        return GeneratedMedia(
            path=output_path,
            public_url="/generated-media/" + relative.as_posix(),
            model=self.model,
            attempts=max(1, completed_attempts),
        )
