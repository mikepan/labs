"""
eval.common - Shared helpers, logging formatters, and utility functions.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

from eval.config import DEFAULT_NUDGE_REPEAT_THRESHOLD

class ColorFormatter(logging.Formatter):
    """Zero-dependency ANSI terminal color formatter for structured logging with harness tagging."""
    RESET = "\033[0m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    
    LEVEL_COLORS = {
        logging.DEBUG: "\033[36m",     # Cyan
        logging.INFO: "\033[32m",      # Green
        logging.WARNING: "\033[33m",   # Yellow
        logging.ERROR: "\033[31m",     # Red
        logging.CRITICAL: "\033[35m",  # Magenta
    }

    HARNESS_COLORS = {
        "OPENCODE": "\033[1;36m",      # Bold Cyan
        "PI": "\033[1;35m",            # Bold Magenta
        "TOOL-EVAL": "\033[1;33m",     # Bold Yellow
    }

    def format(self, record):
        color = self.LEVEL_COLORS.get(record.levelno, "")
        time_str = f"{self.DIM}{self.formatTime(record, '%H:%M:%S')}{self.RESET}"
        level_str = f"{color}{self.BOLD}[{record.levelname}]{self.RESET}"

        # Extract harness name from record attribute or logger name (e.g. 'harness.opencode')
        harness_val = getattr(record, "harness", None)
        if not harness_val and record.name.startswith("harness."):
            harness_val = record.name.split(".", 1)[1]

        harness_tag = ""
        if harness_val:
            h_str = str(harness_val).upper().replace("_", "-")
            h_color = self.HARNESS_COLORS.get(h_str, "\033[1;34m")
            harness_tag = f" {h_color}[{h_str}]{self.RESET}"
        
        msg = record.getMessage()
        # Highlight checkmarks and crossmarks
        if "✓" in msg:
            msg = msg.replace("✓", "\033[32m✓\033[0m")
        if "✗" in msg:
            msg = msg.replace("✗", "\033[31m✗\033[0m")
            
        return f"{time_str} {level_str}{harness_tag} {msg}"


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger with ANSI color output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(ColorFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_harness_logger(harness_name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a logger pre-configured with a colored harness tag."""
    name = f"harness.{harness_name.lower().strip()}"
    return setup_logger(name, level=level)


def load_json_config(path: str | os.PathLike, label: str = "config") -> dict:
    """Load a JSON config file, exiting with an error if not found."""
    p = Path(path)
    if not p.is_file():
        print(f"[ERROR] {label} file not found: {path}", file=sys.stderr)
        sys.exit(1)
    return json.loads(p.read_text(encoding="utf-8"))


def run_cmd(*cmd: str, input: str | None = None, check: bool = False, timeout: int | None = None, cwd: str | None = None) -> subprocess.CompletedProcess:
    """Execute a command via subprocess, capturing output as text."""
    return subprocess.run(cmd, input=input, capture_output=True, text=True, check=check, timeout=timeout, cwd=cwd)


def http_json(url: str, method: str = "GET", data: dict | None = None, timeout: int = 5) -> dict | None:
    """Perform an HTTP request and parse JSON response, returning None on failure."""
    try:
        payload = json.dumps(data).encode("utf-8") if data else None
        headers = {"Content-Type": "application/json"} if payload else {}
        req = urllib.request.Request(url, data=payload, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


GRANULAR_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")


def normalize_reasoning_effort(reasoning_effort: str | None) -> str | None:
    """Map config sentinels to a vLLM ``reasoning_effort`` value, or None to omit it.

    ``"on"`` means the model's default thinking mode, so it is omitted.
    ``"off"`` maps to the valid vLLM value ``"none"``, which turns thinking off.
    """
    if not reasoning_effort:
        return None
    effort = reasoning_effort.strip().lower()
    if effort == "on":
        return None
    return "none" if effort == "off" else effort


def _nudge_preview(value: Any, limit: int = 180) -> str:
    """Collapse and truncate a value for the one-line nudge message."""
    text = " ".join(str(value).split()) if value is not None else ""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _is_degenerate_output(text: str) -> bool:
    """Detect tight generation loops without flagging normal indentation or separators."""
    tail = text[-600:]
    tail300 = tail[-300:]
    if (
        len(tail300) >= 300
        and any(c not in " \t\r\n" for c in tail300)
        and len(set(tail300)) <= 3
    ):
        return True
    for period in range(2, 65):
        if len(tail) < period * 20:
            continue
        unit = tail[-period:]
        if not unit.strip():
            continue
        if tail[-period * 20:] == unit * 20:
            return True
    return False


# Injected into the sandbox-side bridges so they can abort mid-stream.
REPETITION_GUARD_SOURCE = inspect.getsource(_is_degenerate_output)


def build_stuck_nudge(tool: str, arguments: Any, result: Any) -> str:
    """Build the user-style nudge sent when an agent repeats one tool call with the same result."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            pass
    if isinstance(arguments, dict) and "command" in arguments:
        signature = f"`{_nudge_preview(arguments['command'])}`"
    elif isinstance(arguments, dict) and arguments:
        signature = f"the `{tool}` tool with `{_nudge_preview(json.dumps(arguments, sort_keys=True))}`"
    else:
        signature = f"the `{tool}` tool"
    outcome = _nudge_preview(result) or "no output"
    return (
        f"I'm stepping in: you've now run {signature} {DEFAULT_NUDGE_REPEAT_THRESHOLD} times "
        f"and the result hasn't changed ({outcome}). Stop repeating it. Take a different concrete action, "
        "or if you're done, reply with your summary."
    )


def reasoning_request_params(reasoning_effort: str | None) -> dict[str, Any]:
    """Build per-request payload fields for a configured reasoning effort.

    Models with a boolean thinking toggle use ``reasoning_effort`` (``none``
    turns thinking off). Models with a reasoning-strength template (Muse
    Glimmer) additionally need it in ``chat_template_kwargs``.
    """
    effort = normalize_reasoning_effort(reasoning_effort)
    if not effort:
        return {}
    params: dict[str, Any] = {"reasoning_effort": effort}
    if effort in GRANULAR_REASONING_EFFORTS:
        params["chat_template_kwargs"] = {"reasoning_strength": effort}
    return params


def send_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    reasoning_effort: str | None = None,
    max_tokens: int = 1024,
    temperature: float | None = None,
    top_p: float | None = None,
    timeout: int = 30,
) -> tuple[str, str, dict[str, int]]:
    """Send a streaming chat completion request to an OpenAI-compatible endpoint.

    Returns:
        (content, reasoning_content, token_usage_dict)
    """
    target_url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload.update(reasoning_request_params(reasoning_effort))
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p

    req = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        reasoning_parts.append(reasoning)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {target_url}: {detail[:1000]}") from e
    except Exception as e:
        raise RuntimeError(f"Request to {target_url} failed: {e}") from e

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if not content and reasoning:
        content = reasoning

    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_toks = comp_details.get("reasoning_tokens") if isinstance(comp_details, dict) else 0
    token_usage = {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "reasoning_tokens": reasoning_toks or 0,
    }
    return content, reasoning, token_usage


def get_available_tests() -> list[str]:
    """Discover all valid test suites containing run.py under TESTS_DIR."""
    from eval.config import TESTS_DIR
    if not TESTS_DIR.exists():
        return []
    return [
        d.name for d in sorted(TESTS_DIR.iterdir())
        if (d / "run.py").is_file()
    ]


def load_harnesses_config() -> dict:
    """Load harnesses configuration dictionary from HARNESSES_CONFIG_FILE."""
    from eval.config import HARNESSES_CONFIG_FILE
    return load_json_config(HARNESSES_CONFIG_FILE, label="harnesses config")


def load_models(path: str | os.PathLike | None = None) -> dict[str, dict]:
    """Load a models.json file, expanding each reasoning-effort list into aliases.

    A model with one effort keeps its base name. With several, each effort gets a
    ``-<effort>`` suffix except ``on``, which is the default and keeps the base name.
    """
    from eval.config import MODELS_CONFIG_FILE
    models: dict[str, dict] = {}
    for name, cfg in load_json_config(path or MODELS_CONFIG_FILE, label="models config").items():
        efforts = cfg["reasoning_effort"]
        for effort in efforts:
            suffix = "" if len(efforts) == 1 or effort == "on" else f"-{effort}"
            models[f"{name}{suffix}"] = {**cfg, "reasoning_effort": effort}
    return models


def model_launch_key(model_config: dict[str, Any]) -> tuple:
    """Identify aliases that share one launch/endpoint config."""
    return tuple(sorted(
        (key, json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value)
        for key, value in model_config.items()
        if key != "reasoning_effort"
    ))


def resolve_target_models(models: dict[str, Any], model_arg: str | None = "all") -> list[str]:
    """Resolve target model names by case-insensitive exact match, substring match, comma-list, or 'all'."""
    if not model_arg or model_arg == "all":
        return [m for m, cfg in models.items() if not cfg.get("disabled", False)]

    result: list[str] = []
    for item in (x.strip() for x in model_arg.split(",") if x.strip()):
        needle = item.lower()
        exact = [m for m in models if m.lower() == needle]
        matches = exact or [m for m in models if needle in m.lower()]
        result.extend(m for m in matches if m not in result)
    return result


def prevent_system_sleep() -> subprocess.Popen | None:
    """Prevent macOS from going to sleep or dimming display during evaluation."""
    import shutil
    if sys.platform == "darwin":
        caff = shutil.which("caffeinate")
        if caff:
            return subprocess.Popen(
                [caff, "-dimsu", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    return None


class NetworkConnectivityError(RuntimeError):
    """Raised when in-sandbox network connectivity to the LLM backend fails."""
    pass


NETWORK_ERROR_PATTERNS = (
    "no route to host",
    "connection refused",
    "network is unreachable",
    "dial tcp",
    "ehostunreach",
    "econnrefused",
    "enetunreach",
    "name or service not known",
    "nodename nor servname provided",
    "temporary failure in name resolution",
    "couldn't connect to server",
    "failed to connect to",
    "network_error:",
)


def is_network_error(err: object) -> bool:
    """Check if an exception or error string indicates a network/backend connectivity failure."""
    if isinstance(err, NetworkConnectivityError):
        return True
    msg = str(err).lower()
    return any(pat in msg for pat in NETWORK_ERROR_PATTERNS)


