"""Direct Blender MCP benchmark: build the prompt-#1 blockout scene through tools."""

from __future__ import annotations

import json
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.common import get_harness_logger, reasoning_request_params, run_cmd
from eval.config import BLENDER_TEMPLATE_TAG
from eval.results import resolve_model_info
from eval.sandbox import SandboxClient, ensure_sandbox_policy_isolated

logger = get_harness_logger("blender")

BLENDER_TEST_KEY = "blender"
BLENDER_WORK_DIR = "/home/agent/blender_work"
BLENDER_SANDBOX_NAME = "blender-eval"
BLENDER_MCP_PORT = 9876
BLENDER_TIMEOUT_SECONDS = 1800

RUNNER_SCRIPT = REPO_ROOT / "eval" / "blender" / "runner.py"
VERIFIER_SCRIPT = REPO_ROOT / "eval" / "blender" / "verify_scene.py"
PROMPT_FILE = REPO_ROOT / "eval" / "blender" / "prompt.md"


def _sandbox_exec(sandbox: SandboxClient, command: str, timeout: int = BLENDER_TIMEOUT_SECONDS) -> tuple[int, str, str]:
    result = run_cmd("sbx", "exec", sandbox.name, "bash", "-c", command, timeout=timeout)
    return result.returncode, result.stdout, result.stderr


def _start_bridge(sandbox: SandboxClient) -> None:
    sandbox.exec(f"mkdir -p {BLENDER_WORK_DIR}")
    result = sandbox.exec(
        "nohup blender-mcp-bridge > /tmp/blender_mcp_bridge.log 2>&1 & "
        "echo $! > /tmp/blender_mcp_bridge.pid"
    )
    if result[0] != 0:
        raise RuntimeError(f"Could not start Blender MCP bridge: {result[2]}")
    for _ in range(120):
        check = sandbox.exec(f"(exec 3<>/dev/tcp/127.0.0.1/{BLENDER_MCP_PORT}) 2>/dev/null")
        if check[0] == 0:
            return
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for the Blender MCP bridge")


def _run_model(sandbox: SandboxClient, model: str, model_id: str, base_url: str,
               reasoning_effort: str | None) -> tuple[dict[str, Any], str, str]:
    runner = RUNNER_SCRIPT.read_text(encoding="utf-8")
    if not sandbox.write_file("/tmp/blender_runner.py", runner):
        raise RuntimeError("Could not write the Blender model runner into the sandbox")

    extra_body = reasoning_request_params(reasoning_effort)
    model_base_url = base_url.rstrip("/")
    if not model_base_url.endswith("/v1"):
        model_base_url += "/v1"
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    command = " ".join([
        f"BLENDER_WORK={shlex.quote(BLENDER_WORK_DIR)}",
        f"BLENDER_PROMPT={shlex.quote(prompt)}",
        f"MODEL_BASE_URL={shlex.quote(model_base_url)}",
        f"MODEL_ID={shlex.quote(model_id)}",
        f"MODEL_LABEL={shlex.quote(model)}",
        f"MODEL_EXTRA_BODY={shlex.quote(json.dumps(extra_body))}",
        "/home/agent/mcp-venv/bin/python /tmp/blender_runner.py",
    ])
    result = _sandbox_exec(sandbox, command)
    logger.info("Blender model runner exited with code %d", result[0])
    if result[1].strip():
        logger.info("Blender model runner stdout: %s", result[1][-3000:])
    if result[2].strip():
        logger.warning("Blender model runner stderr: %s", result[2][-3000:])
    report_text = sandbox.read_file(f"{BLENDER_WORK_DIR}/model_report.json")
    report = json.loads(report_text) if report_text.strip() else {}
    return report, result[1], result[2]


def _stop_bridge(sandbox: SandboxClient) -> None:
    sandbox.exec("kill $(cat /tmp/blender_mcp_bridge.pid) 2>/dev/null || true")


def _run_verifier(sandbox: SandboxClient) -> dict[str, Any]:
    verifier = VERIFIER_SCRIPT.read_text(encoding="utf-8")
    sandbox.write_file("/tmp/blender_verify_scene.py", verifier)
    command = (
        f"LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe "
        f"BLENDER_WORK={shlex.quote(BLENDER_WORK_DIR)} "
        f"blender --background -noaudio --disable-autoexec --gpu-backend opengl "
        f"{BLENDER_WORK_DIR}/scene.blend --python /tmp/blender_verify_scene.py"
    )
    result = _sandbox_exec(sandbox, command)
    if result[0] != 0:
        logger.warning("Blender verifier exited with code %d: %s", result[0], result[2][-2000:])
    verify_text = sandbox.read_file(f"{BLENDER_WORK_DIR}/verify.json")
    return json.loads(verify_text) if verify_text.strip() else {}


def _tool_events(transcript: list[dict]) -> list[dict]:
    events = []
    for entry in transcript:
        if entry.get("role") == "assistant" and entry.get("tool_calls"):
            for call in entry["tool_calls"]:
                events.append({
                    "type": "tool",
                    "tool": call["function"]["name"],
                    "input": call["function"].get("arguments", ""),
                    "output": "",
                })
        elif entry.get("role") == "tool":
            events.append({"type": "tool_result", "tool": entry.get("name", ""), "output": entry.get("content", "")})
        elif entry.get("role") == "assistant" and entry.get("content"):
            events.append({"type": "response", "content": entry["content"]})
    return events


def run_blender_benchmark(
    model: str,
    host_base_url: str,
    sandbox_base_url: str | None = None,
    reasoning_effort: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the Blender MCP blockout benchmark against one model.

    The model loop runs inside a dedicated Blender sandbox. The verifier is only
    copied into the sandbox after the model loop has finished, so it is never
    visible while the model is controlling Blender.
    """
    if verbose:
        logger.setLevel("DEBUG")

    sandbox_base_url = sandbox_base_url or host_base_url
    model_id, _ = resolve_model_info(host_base_url, fallback_name=model)
    parsed = urlparse(sandbox_base_url)
    ensure_sandbox_policy_isolated([parsed.hostname] if parsed.hostname else None)

    sandbox = SandboxClient(name=BLENDER_SANDBOX_NAME)
    t0 = time.perf_counter()
    start_iso = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {}
    runner_error = ""
    verify: dict[str, Any] = {}

    logger.info("Running Blender MCP benchmark: model=%s server_id=%s url=%s", model, model_id, sandbox_base_url)
    try:
        sandbox.ensure(template=BLENDER_TEMPLATE_TAG)
        _start_bridge(sandbox)
        report, runner_stdout, runner_stderr = _run_model(
            sandbox, model, model_id, sandbox_base_url, reasoning_effort
        )
        if runner_stderr:
            logger.debug("Blender runner stderr: %s", runner_stderr[-2000:])
        if runner_stdout:
            logger.debug("Blender runner stdout: %s", runner_stdout[-2000:])
        _stop_bridge(sandbox)
        verify = _run_verifier(sandbox)
    except Exception as error:  # noqa: BLE001
        runner_error = str(error)
        logger.warning("Blender benchmark failed before verification: %s", error)
    finally:
        sandbox.remove()

    duration = round(time.perf_counter() - t0, 2)
    end_iso = datetime.now(timezone.utc).isoformat()
    checks = verify.get("checks") or [{
        "name": "Blender verification",
        "passed": False,
        "detail": runner_error or "verifier did not produce a report",
    }]
    passed_count = sum(1 for check in checks if check.get("passed"))
    total_count = len(checks)
    all_passed = bool(total_count) and passed_count == total_count

    tokens_in = int(report.get("tokens_in") or 0)
    tokens_out = int(report.get("tokens_out") or 0)
    transcript = report.get("transcript") or []
    tool_calls = int(report.get("tool_calls") or 0)
    completion_rate = round((passed_count / total_count) * 100.0, 1) if total_count else 0.0

    check_results = [{
        "passed": bool(check.get("passed")),
        "message": f"{check.get('name')}: {check.get('detail')}",
        "details": check.get("detail"),
    } for check in checks]

    summary = {
        "name": BLENDER_TEST_KEY,
        "earned_score": passed_count,
        "max_score": total_count,
        "run_time_sec": duration,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "peak_context_tokens": 0,
        "context_used_pct": 0.0,
    }

    trace = {
        "name": BLENDER_TEST_KEY,
        "completion_rate": completion_rate,
        "earned_score": passed_count,
        "max_score": total_count,
        "passed_steps": 1 if all_passed else 0,
        "total_steps": 1,
        "duration_seconds": duration,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "peak_context_tokens": 0,
        "context_used_pct": 0.0,
        "steps": [{
            "step_index": 0,
            "step_name": "Blender blockout scene",
            "prompt": PROMPT_FILE.read_text(encoding="utf-8").strip(),
            "point": total_count,
            "earned_score": passed_count,
            "max_score": total_count,
            "start_time": start_iso,
            "end_time": end_iso,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "peak_context_tokens": 0,
            "context_used_pct": 0.0,
            "used_hint": False,
            "events": _tool_events(transcript),
            "evaluation": {
                "passed": all_passed,
                "score": passed_count,
                "check_results": check_results,
            },
            "duration_seconds": duration,
        }],
    }

    logger.info("Blender MCP result: %d/%d checks passed (%.1f%%), %d tool calls",
                passed_count, total_count, completion_rate, tool_calls)
    return {"summary": summary, "trace": trace}
