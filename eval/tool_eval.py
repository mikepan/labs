"""
eval.tool_eval - Runner and parser for tool-eval-bench quality benchmark.

Runs tool-eval-bench as an extra non-harness test once per model, normalizes
raw earned points (e.g. 156/176) to 40pts, records wall-clock run time, and
formats results for benchmark-data.json and trace visualization.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.common import get_harness_logger, normalize_reasoning_effort, reasoning_request_params
from eval.config import (
    API_BASE_URL,
    DEFAULT_DIRECT_BENCHMARK_PARALLEL,
    DEFAULT_TOOL_EVAL_MAX_POINTS,
    DEFAULT_TOOL_EVAL_TIMEOUT_SECONDS,
)

logger = get_harness_logger("tool-eval")

TOOL_EVAL_TEST_KEY = "tool-eval-bench"


def parse_tool_eval_output(
    data: dict[str, Any],
    wall_time_sec: float,
    max_normalized_points: float = DEFAULT_TOOL_EVAL_MAX_POINTS,
) -> dict[str, Any]:
    """Parse tool-eval-bench JSON result and normalize scores to max_normalized_points (default 40pts).

    Args:
        data: Parsed JSON dict from tool-eval-bench.
        wall_time_sec: Total wall-clock execution time in seconds.
        max_normalized_points: Normalized maximum score (default: 40.0).

    Returns:
        Dictionary containing:
          - 'summary': dict matching benchmark-data schema for test_results['tool-eval-bench']
          - 'trace': dict matching suite_trace['tests']['tool-eval-bench']
          - 'earned_points': raw points earned (e.g. 156)
          - 'max_benchmark_points': raw benchmark total points (e.g. 176)
          - 'normalized_earned_score': score scaled to max_normalized_points
    """
    scores = data.get("scores", {})
    scenario_results = scores.get("scenario_results", [])
    # The runner drops endpoint-incompatible scenarios (e.g. tool_choice=required
    # not enforced) from both numerator and denominator. Mirror that here.
    excluded_scenarios = set(scores.get("excluded_scenarios") or [])
    gradable_results = [r for r in scenario_results if r.get("scenario_id") not in excluded_scenarios]
    max_benchmark_points = int(scores.get("max_points") or len(gradable_results) * 2 or 176)

    earned_points = int(scores["total_points"]) if "total_points" in scores else sum(r.get("points", 0) for r in gradable_results)
    normalized_earned_score = int(round((earned_points / max_benchmark_points) * max_normalized_points)) if max_benchmark_points else 0
    normalized_max_score = int(round(max_normalized_points))

    tokens_in = sum(r.get("prompt_tokens", 0) for r in scenario_results) or scores.get("total_tokens", 0)
    tokens_out = sum(r.get("completion_tokens", 0) for r in scenario_results)
    passed_steps = sum(1 for r in gradable_results if str(r.get("status", "")).lower() == "pass" or r.get("points", 0) == 2)
    total_steps = len(gradable_results) or 88

    # Build scenario step traces for interactive timeline visualization in trace.html
    step_traces = []
    for idx, r in enumerate(scenario_results):
        sc_id = r.get("scenario_id", f"TC-{idx + 1:02d}")
        sc_points = r.get("points", 0)
        sc_status = str(r.get("status", "")).lower()
        excluded = sc_id in excluded_scenarios
        is_passed = not excluded and ((sc_status == "pass") or (sc_points > 0))
        sc_dur = r.get("duration_seconds", 0.0)
        sc_prompt = r.get("expected_behavior") or r.get("summary") or f"Scenario {sc_id}"
        sc_events = []

        # Populate synthetic tool events if present
        for tc in r.get("tool_calls_made", []):
            sc_events.append({
                "type": "tool",
                "tool": tc,
                "input": "",
                "output": "",
            })

        step_traces.append({
            "step_index": idx,
            "step_name": f"{sc_id}: {r.get('summary', '') or sc_prompt}",
            "prompt": sc_prompt,
            "point": 0 if excluded else 2,
            "earned_score": sc_points,
            "max_score": 0 if excluded else 2,
            "start_time": "",
            "end_time": "",
            "tokens_in": r.get("prompt_tokens", 0),
            "tokens_out": r.get("completion_tokens", 0),
            "peak_context_tokens": 0,
            "context_used_pct": 0.0,
            "used_hint": False,
            "events": sc_events,
            "evaluation": {
                "passed": True if excluded else is_passed,
                "score": sc_points,
                "check_results": [{
                    "passed": True if excluded else is_passed,
                    "message": f"Excluded from scoring: {r.get('summary') or sc_id}" if excluded else (
                        r.get("summary") or r.get("note") or f"Status: {sc_status} ({sc_points}/2 pts)"
                    ),
                    "details": r.get("note") or "",
                }],
            },
            "duration_seconds": sc_dur,
        })

    completion_rate = (
        round((earned_points / max_benchmark_points) * 100.0, 1)
        if max_benchmark_points > 0
        else 0.0
    )

    summary_record = {
        "name": TOOL_EVAL_TEST_KEY,
        "earned_score": normalized_earned_score,
        "max_score": normalized_max_score,
        "run_time_sec": wall_time_sec,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "peak_context_tokens": 0,
        "context_used_pct": 0.0,
    }

    trace_record = {
        "name": "tool-eval-bench",
        "completion_rate": completion_rate,
        "earned_score": normalized_earned_score,
        "max_score": normalized_max_score,
        "passed_steps": passed_steps,
        "total_steps": total_steps,
        "duration_seconds": wall_time_sec,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "peak_context_tokens": 0,
        "context_used_pct": 0.0,
        "steps": step_traces,
    }

    return {
        "summary": summary_record,
        "trace": trace_record,
        "earned_points": earned_points,
        "max_benchmark_points": max_benchmark_points,
        "normalized_earned_score": normalized_earned_score,
        "wall_time_sec": wall_time_sec,
    }


def run_tool_eval_benchmark(
    base_url: str = API_BASE_URL,
    model: str = "",
    timeout: int = DEFAULT_TOOL_EVAL_TIMEOUT_SECONDS,
    parallel: int = DEFAULT_DIRECT_BENCHMARK_PARALLEL,
    hardmode: bool = True,
    reasoning_effort: str | None = None,
    verbose: bool = False,
) -> dict[str, Any] | None:
    """Execute tool-eval-bench via its Python API (installed as a venv dependency)."""
    import asyncio
    import tool_eval_bench.api as tool_eval_api
    import tool_eval_bench.adapters.openai_compat as oac
    from tool_eval_bench.evals.scenarios import ALL_SCENARIOS, ALL_SCENARIOS_WITH_HARDMODE

    # Monkeypatch adapters to never send temperature (vLLM rejects it for reasoning models)
    if not getattr(oac.OpenAICompatibleAdapter, "_temperature_patched", False):
        orig_non_stream = oac.OpenAICompatibleAdapter._non_stream_request
        orig_stream = oac.OpenAICompatibleAdapter._stream_request

        async def _patched_non_stream(self, client, url, payload, headers, timeout):
            if isinstance(payload, dict):
                payload.pop("temperature", None)
            return await orig_non_stream(self, client, url, payload, headers, timeout)

        async def _patched_stream(self, client, url, payload, headers, timeout):
            if isinstance(payload, dict):
                payload.pop("temperature", None)
            return await orig_stream(self, client, url, payload, headers, timeout)

        oac.OpenAICompatibleAdapter._non_stream_request = _patched_non_stream
        oac.OpenAICompatibleAdapter._stream_request = _patched_stream
        oac.OpenAICompatibleAdapter._temperature_patched = True

    # Python 3.14 compat: tool_eval_bench calls .decode() on subprocess output that is
    # already str in Python 3.14+. Patch _git_sha to skip the broken subprocess call.
    import tool_eval_bench.utils.metadata as _teb_meta
    if not getattr(_teb_meta, "_git_sha_patched", False):
        _teb_meta._git_sha = lambda: "unknown"
        _teb_meta._git_sha_patched = True

    normalized_effort = normalize_reasoning_effort(reasoning_effort) or ""
    scenarios = list(ALL_SCENARIOS_WITH_HARDMODE) if hardmode else list(ALL_SCENARIOS)
    extra_params = reasoning_request_params(reasoning_effort)

    logger.info("=" * 70)
    logger.info("RUNNING tool-eval-bench via Python API (scenarios=%d, timeout=%ds, parallel=%d, reasoning_effort=%s) against %s",
                len(scenarios), timeout, parallel, normalized_effort or "default", base_url)
    logger.info("=" * 70)

    from eval.results import resolve_model_info
    target_model, _ = resolve_model_info(base_url, fallback_name=model or "")
    logger.info("tool-eval-bench API model ID: %s", target_model)

    t0 = time.perf_counter()
    raw_result = asyncio.run(
        tool_eval_api.run_benchmark(
            model=target_model,
            base_url=base_url,
            backend="vllm",
            scenarios=scenarios,
            timeout_seconds=timeout,
            concurrency=parallel,
            extra_params=extra_params if extra_params else None,
            persist=False,
        )
    )
    wall_time_sec = round(time.perf_counter() - t0, 2)
    parsed = parse_tool_eval_output(raw_result, wall_time_sec=wall_time_sec)
    logger.info(
        "✓ tool-eval-bench finished in %.1fs: Points=%d/%d -> Normalized Score=%.2f/40",
        wall_time_sec,
        parsed["earned_points"],
        parsed["max_benchmark_points"],
        parsed["normalized_earned_score"],
    )
    return parsed

