#!/usr/bin/env python3
"""
run_harness.py - Drive agent harnesses inside an isolated Docker Sandbox to execute evaluation tasks.

Features:
  - Dynamically loads tests from tests/*/run.py
  - Provisions an isolated sandbox from eval-base-harness:latest
  - Delegates to pluggable HarnessDriver (OpenCode, pi.dev, etc.)
  - Generates self-contained execution trace in site/results/{eval_id}/
  - Derives site/results/benchmark-data.json from that trace
  - Adds new tests (--append) or overwrites existing test results (--replace)

Usage:
    python3 eval/run_harness.py <model_name> [--test test0] [--harness opencode] [--append|--replace]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import importlib.util
import logging
import os
import queue
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.common import (
    _is_degenerate_output,
    get_harness_logger,
    setup_logger,
    load_harnesses_config,
    load_models,
    get_available_tests,
    NetworkConnectivityError,
    is_network_error,
    run_cmd,
)
from eval.config import (
    API_BASE_URL,
    DEFAULT_HINT_SCORE_FACTOR,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_STEP_TIMEOUT_MINUTES,
    DEFAULT_AGENT_BENCHMARK_PARALLEL,
    DEFAULT_DIRECT_BENCHMARK_PARALLEL,
    TESTS_DIR,
)
from eval.artifacts import dedupe_artifacts
from eval.drivers import HarnessDriver, get_driver
from eval.openrouter import OpenRouterProxy
from eval.results import (
    existing_test_names,
    find_evaluation,
    get_vllm_model_info,
    load_reusable_direct_results,
    merge_evaluation_results,
    save_evaluation_results,
)
from eval.sandbox import SandboxClient, ensure_sandbox_policy_isolated
from eval.simplebench_eval import run_simplebench_benchmark, SIMPLEBENCH_TEST_KEY
from eval.blender_eval import run_blender_benchmark, BLENDER_TEST_KEY
from eval.tool_eval import run_tool_eval_benchmark, TOOL_EVAL_TEST_KEY
from eval.trivia_eval import run_trivia_benchmark, TRIVIA_TEST_KEY
from eval.trace import StepTrace, TurnData


logger = setup_logger("run_harness")

# Benchmarks that run outside the agent harness. Most call the endpoint directly; Blender provisions its own sandbox.
DIRECT_BENCHMARKS = (TRIVIA_TEST_KEY, TOOL_EVAL_TEST_KEY, SIMPLEBENCH_TEST_KEY, BLENDER_TEST_KEY)


# =====================================================================
# Test Loading & Framework In-Memory Bundling
# =====================================================================

def _get_runner_bundle() -> str:
    """Build unified in-memory test framework module bundle."""
    fw_dir = TESTS_DIR / "framework"
    spec_code = (fw_dir / "spec.py").read_text(encoding="utf-8")
    assertions_code = (fw_dir / "assertions.py").read_text(encoding="utf-8")
    runner_code = (fw_dir / "runner.py").read_text(encoding="utf-8")
    return f"""import json, os, re, subprocess, sys, time, types
eval_mod = types.ModuleType('eval')
eval_cfg = types.ModuleType('eval.config')
eval_cfg.DEFAULT_STEP_POINT = 1
eval_mod.config = eval_cfg
sys.modules['eval'] = eval_mod
sys.modules['eval.config'] = eval_cfg

tf = types.ModuleType('eval.tests.framework')
tf.__path__ = []
t = types.ModuleType('tests')
t.__path__ = []
sys.modules['tests'] = t
sys.modules['tests'].framework = tf
sys.modules['tests.framework'] = tf
sys.modules['tests.framework.spec'] = tf
sys.modules['tests.framework.assertions'] = tf
sys.modules['tests.framework.runner'] = tf
sys.modules['tests.assertions'] = tf
et = types.ModuleType('eval.tests')
et.__path__ = []
sys.modules['eval.tests'] = et
sys.modules['eval.tests'].framework = tf
sys.modules['eval.tests.framework'] = tf
sys.modules['eval.tests.framework.spec'] = tf
sys.modules['eval.tests.framework.assertions'] = tf
sys.modules['eval.tests.framework.runner'] = tf
sys.modules['eval.tests.assertions'] = tf
exec({spec_code!r}, tf.__dict__)
exec({assertions_code!r}, tf.__dict__)
exec({runner_code!r}, tf.__dict__)
"""


def load_test_spec(test_name_or_path: str):
    """Load a TestSpec from a test directory or run.py file."""
    if os.path.isdir(test_name_or_path):
        target_file = os.path.join(test_name_or_path, "run.py")
    elif os.path.isfile(test_name_or_path):
        target_file = test_name_or_path
    else:
        candidate = str(TESTS_DIR / test_name_or_path / "run.py")
        if os.path.isfile(candidate):
            target_file = candidate
        else:
            raise FileNotFoundError(f"Cannot find test file for '{test_name_or_path}'")

    spec = importlib.util.spec_from_file_location("test_module", target_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec from {target_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "TEST"):
        return module.TEST
    raise AttributeError(f"Module {target_file} has no 'TEST' object defined.")


# =====================================================================
# Step Evaluation (runs test assertions inside sandbox in-memory)
# =====================================================================

def evaluate_step_in_sandbox(
    sandbox: SandboxClient,
    test_run_file: str,
    step_idx: int,
    workspace_dir: str,
    response: str | None = None,
    verification_assets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute step assertions in sandbox RAM via stdin with zero disk footprint."""
    for remote_path, local_path in (verification_assets or {}).items():
        if not sandbox.write_file(remote_path, Path(local_path).read_bytes()):
            return {
                "step_name": f"Step {step_idx}",
                "passed": False,
                "point": 0,
                "score": 0,
                "duration_seconds": 0.0,
                "check_results": [{"passed": False, "message": f"Could not upload verification asset {local_path}"}],
            }
    runner_bundle = _get_runner_bundle()
    test_code = Path(test_run_file).read_text(encoding="utf-8")

    eval_script = f"""{runner_bundle}
test_mod = types.ModuleType('test_module')
test_mod.__file__ = {str(Path(workspace_dir) / 'run.py')!r}
exec({test_code!r}, test_mod.__dict__)
step = test_mod.TEST.steps[{step_idx}]
res = sys.modules['eval.tests.framework'].evaluate_step(step, {workspace_dir!r}, response={response!r})
print("__JSON_START__" + json.dumps(res.to_dict()) + "__JSON_END__")
"""
    try:
        return sandbox.exec_python_stdin_json(eval_script, label=f"evaluate step {step_idx}")
    except RuntimeError as e:
        return {
            "step_name": f"Step {step_idx}",
            "passed": False,
            "point": 0,
            "score": 0,
            "duration_seconds": 0.0,
            "check_results": [{"passed": False, "message": str(e)}],
        }


def _abort_and_settle(driver: HarnessDriver, sandbox: SandboxClient, session_id: str, timeout: float = 20.0) -> None:
    """Abort an in-flight turn and wait until the session stops producing messages."""
    try:
        driver.abort(sandbox, session_id)
    except Exception as exc:
        logger.warning("Could not abort session %s: %s", session_id, exc)
        return

    deadline = time.time() + timeout
    last_count: int | None = None
    while time.time() < deadline:
        try:
            count = len(driver.get_all_messages(sandbox, session_id) or [])
        except Exception:
            time.sleep(1.0)
            continue
        if count == last_count:
            return
        last_count = count
        time.sleep(1.0)
    logger.warning("Session %s did not settle within %.0fs after abort", session_id, timeout)


# =====================================================================
# Test Suite Orchestrator
# =====================================================================

def _log_turn(turn: TurnData, log_target: Any = None) -> None:
    """Log reasoning, tool calls, and response from a turn."""
    l = log_target or logger
    if turn.reasoning:
        l.debug("[Reasoning]: %s...", turn.reasoning[-1].strip()[:140])
    for tc in turn.tool_calls:
        l.info("  [Tool Call]: %s", tc.tool)
    if turn.text:
        l.debug("[Response]: %s...", turn.text[-1].strip()[:140])


def run_test_suite_on_agent(
    model_name: str,
    test_specs: Iterable[tuple[str, Any]],
    driver: HarnessDriver,
    sandbox: SandboxClient,
    reasoning_effort: str | None = None,
    harness_name: str | None = None,
    llm_base_url: str = API_BASE_URL,
    provider: str = "vllm",
) -> dict[str, Any]:
    """Execute the given test specs sequentially in one sandbox."""
    h_logger = get_harness_logger(harness_name) if harness_name else logger
    stage_dir = tempfile.mkdtemp(prefix="eval_artifacts_")
    eval_id = str(uuid.uuid4())
    suite_trace: dict[str, Any] = {
        "eval_id": eval_id,
        "model": model_name,
        "start_time": datetime.now(timezone.utc).isoformat(),
        "tests": {},
    }
    # Preflight in-sandbox network connectivity check to LLM backend before running test suite
    if type(driver).__name__ != "MockDriver":
        # 1. Verify that sandbox has NO general internet access
        is_isolated, leak_err = sandbox.verify_network_isolation()
        if not is_isolated:
            h_logger.warning("Sandbox network isolation check failed: %s. Re-applying isolation...", leak_err)
            sandbox.isolate_network()
            is_isolated, leak_err = sandbox.verify_network_isolation()
            if not is_isolated:
                h_logger.error("FATAL: Sandbox '%s' is not properly isolated from general internet: %s", sandbox.name, leak_err)
                raise RuntimeError(f"Sandbox '{sandbox.name}' network isolation failed: {leak_err}")

        # 2. Check reachability of LLM backend
        is_ok, net_err = sandbox.check_backend_connectivity(llm_base_url)
        if not is_ok:
            if is_network_error(net_err):
                h_logger.warning("Sandbox preflight network check failed (%s). Attempting sbx daemon restart...", net_err)
                run_cmd("sbx", "daemon", "restart")
                time.sleep(2)
                is_ok, net_err = sandbox.check_backend_connectivity(llm_base_url)
            if not is_ok:
                h_logger.error("FATAL: Sandbox '%s' cannot reach LLM backend at '%s': %s", sandbox.name, llm_base_url, net_err)
                raise NetworkConnectivityError(
                    f"Sandbox '{sandbox.name}' failed preflight connectivity to LLM backend at '{llm_base_url}': {net_err}"
                )

    for test_path, test_obj in test_specs:
        test_id = test_obj.name
        h_logger.info("RUNNING TEST: %s (%d steps)", test_id, len(test_obj.steps))

        test_ws = "/home/agent/workspace"
        test_dir = Path(test_path).parent
        isolate_steps = test_obj.isolate_steps
        asset_commit = (
            f"cd {test_ws} && git add -A && git commit --allow-empty "
            f"-m 'feat: import project assets and resources'"
        )

        # Non-isolated tests stage the whole asset tree once. Isolated steps get
        # a clean workspace and only their own assets immediately before running.
        sandbox.setup_test_workspace(test_ws, test_obj.setup)
        if test_obj.assets_path:
            if not sandbox.upload_tree(test_obj.assets_path, test_ws):
                raise RuntimeError(f"Could not upload test assets from {test_obj.assets_path}")
        if not isolate_steps:
            sandbox.upload_tree(
                test_dir,
                test_ws,
                exclude={"run.py"},
            )
            sandbox.exec(asset_commit)

        active_model = driver.start(
            sandbox, test_ws, model_name, llm_base_url,
            reasoning_effort=reasoning_effort, provider=provider,
            mcp_servers=test_obj.mcp_servers,
        )
        session_id = None if isolate_steps else driver.create_session(sandbox)

        test_start = time.time()
        step_traces: list[dict] = []
        session_ids: list[str] = []
        passed_steps = 0
        max_score = sum(s.point for s in test_obj.steps)
        earned_score = 0
        total_tokens_in = 0
        total_tokens_out = 0

        vllm_info = get_vllm_model_info(base_url=llm_base_url)
        meta_dict = vllm_info.get("meta") or {} if vllm_info else {}
        max_ctx = int(vllm_info.get("max_model_len") or meta_dict.get("n_ctx") or 0) if vllm_info else 0

        for idx, step in enumerate(test_obj.steps):
            step_name = step.name or f"Step {idx + 1}"
            step_point = step.point
            step_timeout_seconds = int(step.timeout_seconds or DEFAULT_MAX_STEP_TIMEOUT_MINUTES * 60)
            step_idle_seconds = DEFAULT_IDLE_TIMEOUT_SECONDS

            h_logger.info("--- [Step %d/%d] %s (point=%s, timeout=%ss, idle_timeout=%ss) ---",
                          idx + 1, len(test_obj.steps), step_name, step_point, step_timeout_seconds, step_idle_seconds)
            h_logger.debug("Prompt: %s...", step.prompt.strip()[:100])

            if isolate_steps:
                sandbox.reset_test_workspace(test_ws, test_obj.setup)
                if step.assets_dir:
                    assets_path = test_dir / step.assets_dir
                    if not assets_path.is_dir():
                        raise FileNotFoundError(f"Step assets directory not found: {assets_path}")
                    sandbox.upload_tree(assets_path, test_ws)
                if test_obj.assets_path:
                    sandbox.upload_tree(test_obj.assets_path, test_ws)
                sandbox.exec(asset_commit)
                session_id = driver.create_session(sandbox)
                h_logger.info("  (fresh workspace + new session)")

            if session_id and session_id not in session_ids:
                session_ids.append(session_id)

            step_t0 = time.time()
            step_start_iso = datetime.fromtimestamp(step_t0, timezone.utc).isoformat()

            # Track message count before sending so we can recover partial traces on failure
            prev_msgs = driver.get_all_messages(sandbox, session_id)
            prev_msg_count = len(prev_msgs) if prev_msgs else 0

            # Send prompt through the driver — returns normalized TurnData
            try:
                turn = driver.send_prompt(
                    sandbox,
                    session_id,
                    step.prompt,
                    active_model,
                    timeout=step_timeout_seconds,
                    idle_timeout=step_idle_seconds,
                    reasoning_effort=reasoning_effort,
                )
                if _is_degenerate_output("".join(turn.text)):
                    raise RuntimeError("Degenerate repetitive output detected in completed turn")
            except Exception as e:
                if is_network_error(e):
                    is_ok, net_err = sandbox.check_backend_connectivity(llm_base_url)
                    if not is_ok:
                        h_logger.warning("Backend connectivity check failed (%s). Attempting sbx daemon restart...", net_err)
                        run_cmd("sbx", "daemon", "restart")
                        time.sleep(2)
                        is_ok, net_err = sandbox.check_backend_connectivity(llm_base_url)
                    if not is_ok:
                        h_logger.error("  ✗ FATAL: Network connectivity failure during step %d: %s", idx + 1, e)
                        raise NetworkConnectivityError(
                            f"Aborting test '{test_id}' at step {idx + 1} due to network connectivity failure: {e}"
                        ) from e

                    h_logger.warning("  ℹ Transient backend connectivity glitch during step %d (%s). Backend is reachable, retrying...", idx + 1, e)
                    time.sleep(2)
                    try:
                        turn = driver.send_prompt(
                            sandbox,
                            session_id,
                            step.prompt,
                            active_model,
                            timeout=step_timeout_seconds,
                            idle_timeout=step_idle_seconds,
                            reasoning_effort=reasoning_effort,
                        )
                    except Exception as retry_e:
                        if is_network_error(retry_e):
                            h_logger.error("  ✗ FATAL: Network connectivity failure during step %d: %s", idx + 1, retry_e)
                            raise NetworkConnectivityError(
                                f"Aborting test '{test_id}' at step {idx + 1} due to network connectivity failure: {retry_e}"
                            ) from retry_e
                        e = retry_e
                    else:
                        e = None

                if e is not None:
                    step_elapsed = round(time.time() - step_t0, 2)
                    step_end_iso = datetime.now(timezone.utc).isoformat()
                    raw_err = str(e)
                    is_degenerate = "degenerate repetitive output detected" in raw_err.lower()
                    is_timeout = not is_degenerate and (
                        isinstance(e, TimeoutError) or "timeout" in raw_err.lower() or "timed out" in raw_err.lower()
                    )
                    fail_reason = "DEGENERATE" if is_degenerate else ("TIMEOUT" if is_timeout else "ERROR")
                    if is_degenerate:
                        friendly_msg = (
                            "Model output degenerated into a repetitive loop; "
                            "the turn was aborted and this step failed."
                        )
                    elif is_timeout:
                        if step_elapsed >= step_timeout_seconds - 1:
                            friendly_msg = f"Step execution exceeded max ceiling of {step_timeout_seconds}s ({step_elapsed}s elapsed)"
                        else:
                            friendly_msg = raw_err
                    else:
                        if "Traceback (most recent call last):" in raw_err:
                            raw_err = raw_err.strip().splitlines()[-1]
                        friendly_msg = f"Driver error: {raw_err}"

                    h_logger.warning("  ✗ Step %d %s (%.2fs): %s",
                                     idx + 1, fail_reason, step_elapsed, friendly_msg)

                    if is_timeout or is_degenerate:
                        _abort_and_settle(driver, sandbox, session_id)

                    # Recover partial messages from the session to capture what the agent did
                    partial_messages: list[dict] = []
                    partial_tool_calls: list[dict] = []
                    partial_events: list[dict] = []
                    partial_tokens_in: int = 0
                    partial_tokens_out: int = 0
                    partial_peak_ctx: int = 0
                    partial_turn = None
                    try:
                        all_msgs = driver.get_all_messages(sandbox, session_id)
                        if all_msgs and len(all_msgs) > prev_msg_count:
                            partial_messages = all_msgs[prev_msg_count:]
                            # Parse partial messages using driver's _parse_turn if available
                            if hasattr(driver, '_parse_turn'):
                                partial_turn = driver._parse_turn(partial_messages, step_start_iso)
                                partial_tool_calls = [tc.to_dict() for tc in partial_turn.tool_calls]
                                partial_events = partial_turn.events
                                partial_tokens_in = partial_turn.tokens_in
                                partial_tokens_out = partial_turn.tokens_out
                                partial_peak_ctx = partial_turn.peak_context_tokens
                                total_tokens_in += partial_turn.tokens_in
                                total_tokens_out += partial_turn.tokens_out
                            n_tool_calls = len(partial_tool_calls)
                            h_logger.warning("    Recovered %d messages (%d tool calls) from session before %s",
                                             len(partial_messages), n_tool_calls, fail_reason.lower())
                            # Log the tool calls so the user can see the loop
                            for tc in partial_tool_calls:
                                h_logger.warning("    - [Tool Call]: %s", tc.get("tool", "unknown"))
                    except Exception as recover_err:
                        h_logger.debug("    Could not recover partial messages: %s", recover_err)

                    # Step context usage
                    step_context_used_pct = round((partial_peak_ctx / max_ctx) * 100.0, 2) if max_ctx > 0 else 0.0

                    # The step never settled, but its work may already be on disk: score the
                    # step's assertions against the workspace instead of discarding it.
                    partial_response = "\n".join(partial_turn.text).strip() if partial_turn and partial_turn.text else ""
                    eval_res = evaluate_step_in_sandbox(sandbox, test_path, idx, test_ws, response=partial_response,
                                                      verification_assets=getattr(step, "verification_assets", None))
                    eval_res["aborted"] = f"{fail_reason}: {friendly_msg}"
                    if is_degenerate:
                        # A degenerate generation is an infrastructure-level failure, even if
                        # the partial workspace happens to satisfy the step assertions.
                        eval_res["passed"] = False
                        eval_res["score"] = 0
                        eval_res["check_results"] = [{
                            "passed": False,
                            "message": friendly_msg,
                            "details": raw_err,
                        }] + eval_res.get("check_results", [])
                        step_score = 0
                        h_logger.warning("  ✗ Step %d FAILED (0/%d pts) (%.2fs)", idx + 1, step_point, step_elapsed)
                        for cr in eval_res["check_results"]:
                            if not cr.get("passed"):
                                h_logger.warning("    - Failure: %s", cr.get("message"))
                    elif eval_res.get("passed"):
                        step_score = eval_res.get("score", step_point)
                        passed_steps += 1
                        h_logger.warning("  ⚠ Step %d %s, but workspace checks passed (+%s/%d pts)",
                                         idx + 1, fail_reason, step_score, step_point)
                    else:
                        step_score = 0
                        h_logger.warning("  ✗ Step %d FAILED (0/%d pts) (%.2fs)", idx + 1, step_point, step_elapsed)
                        for cr in eval_res.get("check_results", []):
                            if not cr.get("passed"):
                                h_logger.warning("    - Failure: %s", cr.get("message"))
                    earned_score += step_score

                    step_traces.append(StepTrace(
                        step_index=idx,
                        step_name=step_name,
                        prompt=step.prompt,
                        point=step_point,
                        earned_score=step_score,
                        max_score=step_point,
                        start_time=step_start_iso,
                        end_time=step_end_iso,
                        tokens_in=partial_tokens_in,
                        tokens_out=partial_tokens_out,
                        peak_context_tokens=partial_peak_ctx,
                        context_used_pct=step_context_used_pct,
                        used_hint=False,
                        session_id=session_id,
                        fresh_session=isolate_steps,
                        events=partial_events,
                        compactions=partial_turn.compactions if partial_turn else [],
                        evaluation=eval_res,
                        duration_seconds=step_elapsed,
                    ).to_dict())
                    continue

            _log_turn(turn, log_target=h_logger)

            # If turn completed with zero tokens and zero tool calls, verify network didn't fail silently
            if type(driver).__name__ != "MockDriver":
                if turn.tokens_in == 0 and turn.tokens_out == 0 and not turn.tool_calls and not turn.text:
                    is_ok, net_err = sandbox.check_backend_connectivity(llm_base_url)
                    if not is_ok:
                        h_logger.error("  ✗ FATAL: Agent returned zero activity and LLM backend is unreachable: %s", net_err)
                        raise NetworkConnectivityError(
                            f"Aborting test '{test_id}' at step {idx + 1}: LLM backend became unreachable ({net_err})"
                        )

            total_tokens_in += turn.tokens_in
            total_tokens_out += turn.tokens_out

            turn_response = "\n".join(turn.text).strip() if turn.text else ""
            eval_res = evaluate_step_in_sandbox(sandbox, test_path, idx, test_ws, response=turn_response,
                                                  verification_assets=getattr(step, "verification_assets", None))

            passed = eval_res.get("passed", False)
            used_hint = False

            # If check fails and step defines a hint, supply hint and grant retry in the same session
            if not passed and step.hint:
                h_logger.info("  ℹ Step %d failed initial check. Supplying hint and granting retry...", idx + 1)
                h_logger.debug("Hint: %s...", step.hint.strip()[:100])
                try:
                    hint_turn = driver.send_prompt(
                        sandbox,
                        session_id,
                        step.hint,
                        active_model,
                        timeout=step_timeout_seconds,
                        idle_timeout=step_idle_seconds,
                        reasoning_effort=reasoning_effort,
                    )
                    used_hint = True
                    total_tokens_in += hint_turn.tokens_in
                    total_tokens_out += hint_turn.tokens_out
                    turn.tokens_in += hint_turn.tokens_in
                    turn.tokens_out += hint_turn.tokens_out
                    turn.peak_context_tokens = max(turn.peak_context_tokens, hint_turn.peak_context_tokens)

                    # Inject hint as a regular user prompt into the chronological events stream
                    hint_ts = datetime.now(timezone.utc).isoformat()
                    turn.events.append({
                        "type": "user",
                        "timestamp": hint_ts,
                        "content": step.hint,
                    })
                    turn.events.extend(hint_turn.events)
                    turn.reasoning.extend(hint_turn.reasoning)
                    turn.text.extend(hint_turn.text)
                    turn.tool_calls.extend(hint_turn.tool_calls)
                    turn.raw_messages.append({
                        "role": "user",
                        "content": [{"type": "text", "text": step.hint}],
                    })
                    turn.raw_messages.extend(hint_turn.raw_messages)

                    _log_turn(hint_turn, log_target=h_logger)

                    # Re-evaluate step assertions after hint
                    hint_response = "\n".join(hint_turn.text).strip() if hint_turn.text else ""
                    eval_res = evaluate_step_in_sandbox(sandbox, test_path, idx, test_ws, response=hint_response,
                                                          verification_assets=getattr(step, "verification_assets", None))
                    passed = eval_res.get("passed", False)
                except Exception as e_hint:
                    h_logger.warning("  ✗ Hint attempt encountered driver error: %s", e_hint)

            step_elapsed = round(time.time() - step_t0, 2)
            step_end_iso = datetime.now(timezone.utc).isoformat()

            if passed:
                passed_steps += 1
                if used_hint:
                    step_score = round(step_point * DEFAULT_HINT_SCORE_FACTOR, 2)
                    h_logger.info("  ✓ Step %d PASSED WITH HINT (+%s/%d pts) (%.2fs)", idx + 1, step_score, step_point, step_elapsed)
                else:
                    step_score = eval_res.get("score", step_point)
                    h_logger.info("  ✓ Step %d PASSED (+%s/%d pts) (%.2fs)", idx + 1, step_score, step_point, step_elapsed)
            else:
                step_score = 0
                h_logger.warning("  ✗ Step %d FAILED (0/%d pts) (%.2fs)", idx + 1, step_point, step_elapsed)
                for cr in eval_res.get("check_results", []):
                    if not cr.get("passed"):
                        h_logger.warning("    - Failure: %s", cr.get("message"))

            earned_score += step_score

            # Step context usage
            step_peak_ctx = turn.peak_context_tokens
            step_context_used_pct = round((step_peak_ctx / max_ctx) * 100.0, 2) if max_ctx > 0 else 0.0

            step_traces.append(StepTrace(
                step_index=idx,
                step_name=step_name,
                prompt=step.prompt,
                point=step_point,
                earned_score=step_score,
                max_score=step_point,
                start_time=step_start_iso,
                end_time=step_end_iso,
                tokens_in=turn.tokens_in,
                tokens_out=turn.tokens_out,
                peak_context_tokens=step_peak_ctx,
                context_used_pct=step_context_used_pct,
                used_hint=used_hint,
                session_id=session_id,
                fresh_session=isolate_steps,
                events=turn.events,
                compactions=turn.compactions,
                evaluation=eval_res,
                duration_seconds=step_elapsed,
            ).to_dict())

        test_duration = round(time.time() - test_start, 2)

        # Context usage (peak single turn across all steps)
        test_peak_ctx = max([st.get("peak_context_tokens", 0) for st in step_traces], default=0)
        test_context_used_pct = round((test_peak_ctx / max_ctx) * 100.0, 2) if max_ctx > 0 else 0.0

        # Extract artifacts, replacing fixture-identical files with hash manifest entries
        local_artifacts = os.path.join(stage_dir, test_id, "sample-1")
        sandbox.extract_artifacts(test_ws, local_artifacts)
        summary = dedupe_artifacts(local_artifacts, test_obj.assets_path or test_dir)
        if summary["linked_bytes"]:
            h_logger.info(
                "  Artifacts: linked %.1f MB to fixtures, kept %.1f MB",
                summary["linked_bytes"] / 1e6, summary["kept_bytes"] / 1e6,
            )

        # Extract harness server log
        log_filename = driver.server_log_filename
        log_content = driver.get_server_log(sandbox)
        if log_content:
            with open(os.path.join(stage_dir, f"{test_id}-{log_filename}"), "w", encoding="utf-8") as f:
                f.write(log_content)

        session_info = driver.get_session_info(sandbox, session_id)

        completion_rate = round((earned_score / max_score) * 100.0, 1) if max_score > 0 else 100.0
        sample_trace = {
            "name": test_obj.name or test_id,
            "sample_index": 0,
            "completion_rate": completion_rate,
            "earned_score": earned_score,
            "max_score": max_score,
            "passed_steps": passed_steps,
            "total_steps": len(test_obj.steps),
            "duration_seconds": test_duration,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "peak_context_tokens": test_peak_ctx,
            "context_used_pct": test_context_used_pct,
            "isolate_steps": isolate_steps,
            "session_id": session_id,
            "session_ids": session_ids,
            "session_info": session_info,
            "steps": step_traces,
        }
        entry = suite_trace["tests"].setdefault(
            test_id, {"name": test_obj.name or test_id, "samples": []}
        )
        entry["samples"].append(sample_trace)

        h_logger.info("✓ Test '%s' complete: score %d/%d (%.1f%%) in %.2fs",
                      test_id, earned_score, max_score, completion_rate, test_duration)

    suite_trace["end_time"] = datetime.now(timezone.utc).isoformat()
    return {
        "eval_id": eval_id,
        "suite_trace": suite_trace,
        "stage_dir": stage_dir,
    }


def _sandbox_name(harness_name: str) -> str:
    """Use a unique sandbox per test worker so concurrent runs cannot collide."""
    return f"workspace-runner-{harness_name}-{uuid.uuid4().hex}"


def _merge_suite_outputs(
    partials: list[dict[str, Any]],
    model_name: str,
    test_order: list[str],
) -> dict[str, Any]:
    """Merge per-worker suite outputs into one evaluation for the harness."""
    eval_id = str(uuid.uuid4())
    stage_dir = tempfile.mkdtemp(prefix="eval_artifacts_")
    tests: dict[str, Any] = {}
    start_times: list[str] = []
    end_times: list[str] = []

    for partial in partials:
        trace = partial["suite_trace"]
        tests.update(trace["tests"])
        start_times.append(trace["start_time"])
        end_times.append(trace["end_time"])
        worker_stage = partial.get("stage_dir")
        if worker_stage and os.path.isdir(worker_stage):
            shutil.copytree(
                worker_stage, stage_dir, symlinks=True, dirs_exist_ok=True, copy_function=shutil.copy
            )
            shutil.rmtree(worker_stage, ignore_errors=True)

    return {
        "eval_id": eval_id,
        "suite_trace": {
            "eval_id": eval_id,
            "model": model_name,
            "start_time": min(start_times),
            "end_time": max(end_times),
            "tests": {name: tests[name] for name in test_order if name in tests},
        },
        "stage_dir": stage_dir,
    }


def _log_openrouter_cost(proxy: OpenRouterProxy | None) -> None:
    """Log the accumulated OpenRouter spend for this run."""
    if proxy is None:
        return
    summary = proxy.summary()
    logger.info(
        "OpenRouter run cost: $%.6f (%d requests, %d prompt / %d completion tokens, providers: %s)",
        summary["cost_usd"], summary["requests"], summary["prompt_tokens"], summary["completion_tokens"],
        ", ".join(summary["providers"]) or "unknown",
    )


def requested_test_names(test_arg: str, exclude: set[str] | None = None) -> set[str]:
    """Test names that this invocation would execute."""
    if test_arg in DIRECT_BENCHMARKS:
        names = {test_arg}
    elif test_arg == "all":
        names = set(DIRECT_BENCHMARKS)
        names.update(
            load_test_spec(str(TESTS_DIR / name / "run.py")).name
            for name in get_available_tests()
        )
    else:
        run_file = str(TESTS_DIR / test_arg / "run.py") if not os.path.isfile(test_arg) else test_arg
        names = {load_test_spec(run_file).name}
    return names - (exclude or set())


def main():
    parser = argparse.ArgumentParser(description="Drive evaluation harness inside isolated Docker sandbox")
    parser.add_argument("--model", required=True, help="Model name (e.g. qwen/Qwen3.6-27B-FP8)")
    parser.add_argument("--test", default="all", help="Specific test to run (e.g. 'test0', 'tool-eval-bench', or 'all', default: all)")
    parser.add_argument("--harness", default="all", help="Harness name (e.g. 'pi', 'opencode', 'freehand', or 'all', default: all)")
    parser.add_argument("--sequential", action="store_true", help="Run harnesses and tests one at a time, and direct benchmarks one question at a time")
    parser.add_argument("--exclude-test", action="append", default=[], metavar="TEST", help="Test name to skip (repeatable)")
    parser.add_argument("--reuse-direct-results", action="store_true", help="Reuse direct benchmark results from the newest previous evaluation instead of running them")
    parser.add_argument("--reasoning", default=None, help="Reasoning effort override (e.g. 'low', 'medium', 'xhigh', 'off')")
    parser.add_argument("--base-url", default=None, help=f"LLM base URL override (default: {API_BASE_URL})")
    parser.add_argument("--memory-gb", type=float, default=None, help="Measured runtime GPU memory in GB")
    update_group = parser.add_mutually_exclusive_group()
    update_group.add_argument("--append", action="store_true", help="Merge new test results into the newest matching evaluation instead of creating one")
    update_group.add_argument("--replace", action="store_true", help="Rerun existing tests and overwrite their results in the target evaluation")
    parser.add_argument("--eval-id", default=None, help="Existing evaluation id to target (requires --append or --replace)")
    parser.add_argument("--v", dest="verbose", action="store_true", help="Verbose debug logging")
    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    excluded_tests = set(args.exclude_test)
    if args.test in excluded_tests:
        parser.error(f"--test {args.test} is excluded by --exclude-test")

    harnesses_cfg = load_harnesses_config()
    target_harnesses = list(harnesses_cfg.keys()) if args.harness == "all" else [args.harness]

    update_mode = "replace" if args.replace else "append" if args.append else None
    if args.eval_id and update_mode is None:
        parser.error("--eval-id requires --append or --replace")

    update_targets: dict[str, str] = {}
    if update_mode:
        try:
            if args.eval_id:
                record = find_evaluation(eval_id=args.eval_id)
                if record["name"] != args.model:
                    raise LookupError(
                        f"Evaluation '{args.eval_id}' belongs to '{record['name']}', not '{args.model}'"
                    )
                target_harnesses = [record["harness"]]
                update_targets[record["harness"]] = record["eval_id"]
            else:
                for harness_name in target_harnesses:
                    record = find_evaluation(model_name=args.model, harness_name=harness_name)
                    update_targets[harness_name] = record["eval_id"]
        except LookupError as e:
            logger.error("%s. Run without --append/--replace to create a new evaluation.", e)
            sys.exit(1)

        requested = requested_test_names(args.test, excluded_tests)
        for harness_name, target_id in update_targets.items():
            existing = existing_test_names(target_id)
            if update_mode == "append":
                overlap = sorted(existing & requested)
                if overlap:
                    logger.error(
                        "Evaluation %s already contains %s; use --replace to overwrite them.",
                        target_id, ", ".join(overlap),
                    )
                    sys.exit(1)
            else:
                missing = sorted(requested - existing)
                if missing:
                    logger.error(
                        "Evaluation %s does not contain %s; use --append for new tests.",
                        target_id, ", ".join(missing),
                    )
                    sys.exit(1)
        logger.info("%s evaluation(s): %s", "Replacing tests in" if args.replace else "Appending to", update_targets)

    models_cfg = load_models()
    model_cfg = models_cfg.get(args.model, {})
    reasoning_effort = args.reasoning if args.reasoning is not None else model_cfg.get("reasoning_effort")
    is_openrouter = model_cfg.get("provider") == "openrouter"

    proxy: OpenRouterProxy | None = None
    if is_openrouter:
        proxy = OpenRouterProxy(
            model_id=model_cfg["model-id"],
            context_window=int(model_cfg["context-window"]),
            provider_routing=model_cfg.get("provider-routing"),
        ).start()
        host_base_url = proxy.local_url
        sandbox_base_url = proxy.sandbox_url
    else:
        host_base_url = args.base_url if args.base_url else API_BASE_URL
        sandbox_base_url = host_base_url

    try:
        # 1. Run direct-API benchmarks before any sandbox harness execution
        direct_runners = {
            TRIVIA_TEST_KEY: lambda: run_trivia_benchmark(
                base_url=host_base_url,
                model=args.model,
                reasoning_effort=reasoning_effort,
                parallel=1 if args.sequential else DEFAULT_DIRECT_BENCHMARK_PARALLEL,
                verbose=args.verbose,
            ),
            TOOL_EVAL_TEST_KEY: lambda: run_tool_eval_benchmark(
                base_url=host_base_url,
                model=args.model,
                parallel=1 if args.sequential else DEFAULT_DIRECT_BENCHMARK_PARALLEL,
                reasoning_effort=reasoning_effort,
                verbose=args.verbose,
            ),
            SIMPLEBENCH_TEST_KEY: lambda: run_simplebench_benchmark(
                base_url=host_base_url,
                model=args.model,
                reasoning_effort=reasoning_effort,
                parallel=1 if args.sequential else DEFAULT_DIRECT_BENCHMARK_PARALLEL,
                verbose=args.verbose,
            ),
            BLENDER_TEST_KEY: lambda: run_blender_benchmark(
                model=args.model,
                host_base_url=host_base_url,
                sandbox_base_url=sandbox_base_url,
                reasoning_effort=reasoning_effort,
                verbose=args.verbose,
            ),
        }
        # One direct test at a time: each test fans out across its own questions.
        selected_direct = [
            (key, runner) for key, runner in direct_runners.items()
            if args.test in ("all", key) and key not in excluded_tests
        ]
        direct_samples: dict[str, dict[str, Any]] = {}
        direct_wall_sec = 0.0
        direct_artifacts: str | None = None
        if args.reuse_direct_results:
            if selected_direct:
                direct_samples, direct_wall_sec = load_reusable_direct_results(
                    args.model, [key for key, _ in selected_direct]
                )
        else:
            direct_t0 = time.perf_counter()
            for key, runner in selected_direct:
                output = runner()
                direct_samples[key] = {"name": key, "samples": [{**output["trace"], "sample_index": 0}]}
                if output.get("stage_dir"):
                    if direct_artifacts is None:
                        direct_artifacts = tempfile.mkdtemp(prefix="eval_artifacts_")
                    shutil.copytree(
                        output["stage_dir"], direct_artifacts,
                        symlinks=True, dirs_exist_ok=True, copy_function=shutil.copy,
                    )
                    shutil.rmtree(output["stage_dir"], ignore_errors=True)
            direct_wall_sec = round(time.perf_counter() - direct_t0, 2)

        # If only running a direct benchmark, save results standalone without a sandbox harness
        if args.test in DIRECT_BENCHMARKS:
            run_cost = proxy.summary()["cost_usd"] if proxy else None

            try:
                for harness_name in target_harnesses:
                    harness_version = harnesses_cfg.get(harness_name, {}).get("version", "unknown")
                    eval_id = str(uuid.uuid4())
                    now_str = datetime.now(timezone.utc).isoformat()
                    suite_trace = {
                        "eval_id": eval_id,
                        "model": args.model,
                        "start_time": now_str,
                        "tests": copy.deepcopy(direct_samples),
                        "end_time": now_str,
                    }
                    save_stage = None
                    if direct_artifacts:
                        save_stage = tempfile.mkdtemp(prefix="eval_artifacts_")
                        shutil.copytree(
                            direct_artifacts, save_stage,
                            symlinks=True, dirs_exist_ok=True, copy_function=shutil.copy,
                        )
                    evaluation_output = {
                        "eval_id": eval_id,
                        "suite_trace": suite_trace,
                        "stage_dir": save_stage,
                    }
                    if harness_name in update_targets:
                        merge_evaluation_results(
                            eval_id=update_targets[harness_name],
                            evaluation_output=evaluation_output,
                            wall_time_sec=direct_wall_sec,
                            total_cost_usd=run_cost,
                            harness_version=harness_version,
                            replace=args.replace,
                        )
                    else:
                        save_evaluation_results(
                            model_name=args.model,
                            harness_name=harness_name,
                            harness_version=harness_version,
                            evaluation_output=evaluation_output,
                            wall_time_sec=direct_wall_sec,
                            base_url=host_base_url,
                            memory_gb=args.memory_gb,
                            reasoning_effort=reasoning_effort,
                            total_cost_usd=run_cost,
                            model_config=model_cfg,
                        )
            finally:
                if direct_artifacts:
                    shutil.rmtree(direct_artifacts, ignore_errors=True)
            _log_openrouter_cost(proxy)
            return

        # 2. Run agent harness test suites inside isolated sandbox
        target_tests = [
            name for name in (get_available_tests() if args.test == "all" else [args.test])
            if name not in excluded_tests
        ]
        test_specs = []
        for t_name in target_tests:
            if t_name in DIRECT_BENCHMARKS:
                continue
            run_file = str(TESTS_DIR / t_name / "run.py") if not os.path.isfile(t_name) else t_name
            test_specs.append((run_file, load_test_spec(run_file)))

        # Ensure host Docker Sandbox policy denies general internet
        ensure_sandbox_policy_isolated([proxy.lan_ip] if proxy else None)

        def run_single_harness(harness_name: str) -> tuple[str, str, dict[str, Any]]:
            harness_t0 = time.perf_counter()
            h_logger = get_harness_logger(harness_name)
            harness_version = harnesses_cfg.get(harness_name, {}).get("version", "unknown")
            test_workers = 1 if args.sequential else DEFAULT_AGENT_BENCHMARK_PARALLEL
            worker_count = min(test_workers, len(test_specs))
            suite_template = next((spec.template for _, spec in test_specs if spec.template), None)
            work: queue.Queue[tuple[str, Any, int]] = queue.Queue()
            for spec in test_specs:
                work.put(spec)

            h_logger.info("==================================================")
            h_logger.info("STARTING %s HARNESS FOR MODEL: %s (Reasoning Effort: %s, Tests: %s, Workers: %d)",
                          harness_name.upper(), args.model, reasoning_effort,
                          list(dict.fromkeys(t[1].name for t in test_specs)), worker_count)
            h_logger.info("==================================================")

            sandboxes: list[SandboxClient] = []

            def run_worker() -> dict[str, Any]:
                driver = get_driver(harness_name)
                sandbox = SandboxClient(name=_sandbox_name(harness_name))
                sandboxes.append(sandbox)
                sandbox.ensure(template=suite_template) if suite_template else sandbox.ensure()

                def next_test() -> Iterable[tuple[str, Any]]:
                    while True:
                        try:
                            yield work.get_nowait()
                        except queue.Empty:
                            return

                return run_test_suite_on_agent(
                    model_name=args.model,
                    test_specs=next_test(),
                    driver=driver,
                    sandbox=sandbox,
                    reasoning_effort=reasoning_effort,
                    harness_name=harness_name,
                    llm_base_url=sandbox_base_url,
                    provider="openrouter" if is_openrouter else "vllm",
                )

            try:
                if worker_count <= 1:
                    partials = [run_worker()]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                        futures = [executor.submit(run_worker) for _ in range(worker_count)]
                        partials = [f.result() for f in futures]

                evaluation_output = _merge_suite_outputs(
                    partials, args.model, list(dict.fromkeys(spec.name for _, spec in test_specs))
                )

                # Attach pre-computed direct-API benchmark samples (deep copy for thread safety)
                for key, entry in direct_samples.items():
                    evaluation_output["suite_trace"]["tests"][key] = copy.deepcopy(entry)

                evaluation_output["wall_time_sec"] = round(
                    direct_wall_sec + time.perf_counter() - harness_t0, 2
                )

                return harness_name, harness_version, evaluation_output
            finally:
                for sandbox in sandboxes:
                    sandbox.remove()

        results: list[tuple[str, str, dict[str, Any]]] = []
        if len(target_harnesses) == 1 or args.sequential:
            for harness_name in target_harnesses:
                results.append(run_single_harness(harness_name))
        else:
            logger.info("Executing %d harnesses concurrently in parallel: %s", len(target_harnesses), target_harnesses)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_harnesses)) as executor:
                futures = [executor.submit(run_single_harness, h) for h in target_harnesses]
                for f in concurrent.futures.as_completed(futures):
                    results.append(f.result())

        run_cost = proxy.summary()["cost_usd"] if proxy else None
        for harness_name, harness_version, evaluation_output in results:
            if harness_name in update_targets:
                merge_evaluation_results(
                    eval_id=update_targets[harness_name],
                    evaluation_output=evaluation_output,
                    wall_time_sec=evaluation_output["wall_time_sec"],
                    total_cost_usd=run_cost,
                    harness_version=harness_version,
                    replace=args.replace,
                )
            else:
                save_evaluation_results(
                    model_name=args.model,
                    harness_name=harness_name,
                    harness_version=harness_version,
                    evaluation_output=evaluation_output,
                    wall_time_sec=evaluation_output["wall_time_sec"],
                    base_url=host_base_url,
                    memory_gb=args.memory_gb,
                    reasoning_effort=reasoning_effort,
                    total_cost_usd=run_cost,
                    model_config=model_cfg,
                )
        _log_openrouter_cost(proxy)
    except NetworkConnectivityError as e:
        logger.error("==================================================")
        logger.error("TEST EXECUTION ABORTED DUE TO NETWORK FAILURE: %s", e)
        logger.error("==================================================")
        sys.exit(2)
    finally:
        if proxy:
            proxy.stop()


if __name__ == "__main__":
    main()

