"""
eval.results - Evaluation results saving, model metadata, and benchmark dataset management.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from eval.common import setup_logger, run_cmd, http_json, load_models
from eval.config import (
    API_BASE_URL,
    BENCHMARK_DATA_FILE,
    DEFAULT_CONTEXT_WINDOW,
    REMOTE_HOST,
    RESULTS_DIR,
)

__all__ = [
    "get_vllm_model_info",
    "resolve_model_info",
    "calculate_model_memory_gb",
    "get_model_metadata",
    "find_evaluation",
    "existing_test_names",
    "save_evaluation_results",
    "merge_evaluation_results",
    "load_reusable_direct_results",
]

logger = setup_logger("results")


def get_vllm_model_info(base_url: str) -> dict[str, Any] | None:
    url = f"{base_url.rstrip('/')}/v1/models"
    data = http_json(url, timeout=5)
    if data and "data" in data and len(data["data"]) > 0:
        return data["data"][0]
    return None


def resolve_model_info(base_url: str, fallback_name: str = "") -> tuple[str, int]:
    """Query /v1/models on LLM server and resolve active model ID and max context length."""
    model_info = get_vllm_model_info(base_url)
    active_model = (model_info.get("id") if model_info else None) or fallback_name
    max_context = int(model_info.get("max_model_len", DEFAULT_CONTEXT_WINDOW)) if model_info else DEFAULT_CONTEXT_WINDOW
    return active_model, max_context


def calculate_model_memory_gb(host: str = REMOTE_HOST) -> float:
    """Query total model memory footprint (GPU dedicated memory + Host Unified managed memory)."""
    gpu_mem = 0.0
    sys_mem = 0.0
    try:
        cmd = ["ssh", host, "nvidia-smi --query-compute-apps=used_gpu_memory --format=csv,noheader,nounits"] if host else [
            "nvidia-smi", "--query-compute-apps=used_gpu_memory", "--format=csv,noheader,nounits"
        ]
        res = run_cmd(*cmd, timeout=5)
        if res.stdout:
            mems = [float(x) for x in res.stdout.split() if x.replace('.', '', 1).isdigit()]
            if mems:
                gpu_mem = max(mems) / 1024.0
    except Exception as e:
        logger.warning("Could not query GPU memory via nvidia-smi: %s", e)

    try:
        # Check system / unified memory RSS for vLLM EngineCore
        rss_script = 'pgrep -f "VLLM::EngineCore" | head -n1 | xargs -I{} grep -E "VmHWM|VmRSS" /proc/{}/status 2>/dev/null'
        cmd = ["ssh", host, rss_script] if host else ["bash", "-c", rss_script]
        res = run_cmd(*cmd, timeout=5)
        if res.stdout:
            for line in res.stdout.splitlines():
                if "VmHWM:" in line or "VmRSS:" in line:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        sys_mem = max(sys_mem, float(parts[1]) / (1024.0 * 1024.0))
    except Exception as e:
        logger.debug("Could not query process system memory: %s", e)

    total_mem = round(gpu_mem + sys_mem, 1) if sys_mem > 5.0 else round(gpu_mem, 1)
    logger.info("Measured model memory: %.1f GB (GPU: %.1f GB, Host Unified: %.1f GB)", total_mem, gpu_mem, sys_mem)
    return total_mem


def get_model_metadata(
    model_name: str,
    base_url: str,
    memory_gb: float | None = None,
    reasoning_effort: str | None = None,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build model metadata from the run's model config and live server endpoints."""
    launch_cfg = "vllm serve"
    spec_type = "off"
    kv_type = "FP16"
    effort = reasoning_effort or "off"
    company = "Community"
    base_model = model_name
    llm_server = "vLLM"
    cfg = dict(model_config) if model_config is not None else load_models().get(model_name, {})

    if cfg:
        spec_arg = cfg.get("model-arg-speculative", "")
        kv_arg = cfg.get("model-arg-kv-quant", "")
        launch_cfg = cfg.get("model-arg", "")
        if not reasoning_effort:
            effort = cfg.get("reasoning_effort", "off")

        company = cfg.get("company", company)
        base_model = cfg.get("base-model", base_model)
        kv_type = cfg.get("kv-quant", kv_type)
        llm_server = cfg.get("llm-server", llm_server)
        launch_cfg = cfg.get("launch-config", launch_cfg)

        m_serve = re.search(r"vllm\s+serve\s+([^\s]+)", launch_cfg)
        if m_serve:
            full_path = m_serve.group(1)
            company, _, base_model = full_path.rpartition("/") if "/" in full_path else ("Community", "", full_path)

        if spec_arg:
            m = re.search(r'"method":\s*"([^"]+)"', spec_arg)
            spec_type = m.group(1) if m else "on"

        if kv_arg:
            m = re.search(r"--kv-cache-dtype\s+(\S+)", kv_arg)
            kv_type = m.group(1).upper() if m else kv_arg

    # Single API call for both model ID and context length
    vllm_info = get_vllm_model_info(base_url=base_url)
    context_length = 0
    if vllm_info:
        meta_dict = vllm_info.get("meta") or {}
        context_length = int(vllm_info.get("max_model_len") or meta_dict.get("n_ctx") or 0)
        if vllm_info.get("owned_by") == "llamacpp" or "ftype" in meta_dict:
            llm_server = "llama.cpp"
            kv_type = meta_dict.get("ftype", kv_type)
            launch_cfg = f"llama-server --model {model_name}"

    if memory_gb is None:
        memory_gb = float(cfg["memory-gb"]) if "memory-gb" in cfg else calculate_model_memory_gb()

    return {
        "display_name": model_name,
        "company": company,
        "base_model": base_model,
        "kv_quant": kv_type,
        "context_length": context_length,
        "memory_gb": memory_gb,
        "speculative_decoding": spec_type,
        "reasoning": effort,
        "launch_config": launch_cfg,
        "llm_server": llm_server,
    }


def _build_benchmark_fields(
    eval_id: str,
    meta: dict[str, Any],
    benchmark_date: str,
    harness_name: str,
    harness_version: str,
    avg_completion: float,
    task_speed: float,
    intel_density: float,
    wall_time_sec: float,
    cost_usd: float | None = None,
) -> dict[str, Any]:
    """Build the common field set shared by suite_trace and benchmark record."""
    fields = {
        "eval_id": eval_id,
        "name": meta["display_name"],
        "company": meta["company"],
        "base_model": meta["base_model"],
        "kv_quant": meta["kv_quant"],
        "context_length": meta["context_length"],
        "memory_gb": meta["memory_gb"],
        "benchmark_date": benchmark_date,
        "llm_server": meta.get("llm_server", "vLLM"),
        "speculative_decoding": meta["speculative_decoding"],
        "harness": harness_name,
        "harness_version": harness_version,
        "reasoning": meta["reasoning"],
        "launch_config": meta["launch_config"],
        "intelligence": avg_completion,
        "task_speed": task_speed,
        "intelligence_density": intel_density,
        "wall_time_sec": round(wall_time_sec, 2),
    }
    if cost_usd is not None:
        fields["cost_usd"] = round(cost_usd, 6)
    return fields


def _trace_samples(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Full-trace samples recorded for a test entry."""
    return entry["samples"]


def _summary_samples(entry: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Per-sample score summaries for a test entry, normalized and re-indexed."""
    samples = []
    for index, sample in enumerate(_trace_samples(entry)):
        samples.append({
            "name": name,
            "sample_index": index,
            "earned_score": sample.get("earned_score", 0.0),
            "max_score": sample.get("max_score", 0.0),
            "run_time_sec": sample.get("run_time_sec", sample.get("duration_seconds", 0.0)),
            "tokens_in": sample.get("tokens_in", 0),
            "tokens_out": sample.get("tokens_out", 0),
            "peak_context_tokens": sample.get("peak_context_tokens", 0),
            "context_used_pct": sample.get("context_used_pct", 0.0),
        })
    return samples


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate_test_result(name: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse per-sample score summaries into one benchmark test result."""
    return {
        "name": name,
        "earned_score": round(_mean([float(s["earned_score"]) for s in samples]), 2),
        "max_score": round(max(float(s["max_score"]) for s in samples), 2),
        "run_time_sec": round(_mean([float(s["run_time_sec"]) for s in samples]), 2),
        "tokens_in": int(sum(int(s["tokens_in"]) for s in samples)),
        "tokens_out": int(sum(int(s["tokens_out"]) for s in samples)),
        "peak_context_tokens": int(max(int(s["peak_context_tokens"]) for s in samples)),
        "context_used_pct": round(_mean([float(s["context_used_pct"]) for s in samples]), 2),
        "sample_count": len(samples),
        "samples": samples,
    }


def _aggregate_test_trace(name: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse per-sample full traces into one test entry that keeps every sample."""
    indexed = [{**sample, "sample_index": index} for index, sample in enumerate(samples)]
    return {
        "name": name,
        "completion_rate": round(_mean([float(s.get("completion_rate", 0.0)) for s in indexed]), 1),
        "earned_score": round(_mean([float(s.get("earned_score", 0.0)) for s in indexed]), 2),
        "max_score": round(max(float(s.get("max_score", 0.0)) for s in indexed), 2),
        "passed_steps": round(_mean([float(s.get("passed_steps", 0)) for s in indexed]), 1),
        "total_steps": int(max(int(s.get("total_steps", 0)) for s in indexed)),
        "duration_seconds": round(_mean([float(s.get("duration_seconds", 0.0)) for s in indexed]), 2),
        "tokens_in": int(sum(int(s.get("tokens_in", 0)) for s in indexed)),
        "tokens_out": int(sum(int(s.get("tokens_out", 0)) for s in indexed)),
        "peak_context_tokens": int(max(int(s.get("peak_context_tokens", 0)) for s in indexed)),
        "context_used_pct": round(_mean([float(s.get("context_used_pct", 0.0)) for s in indexed]), 2),
        "isolate_steps": bool(indexed[0].get("isolate_steps", False)),
        "sample_count": len(indexed),
        "samples": indexed,
    }


def _compute_scores(
    test_results: dict[str, Any],
    wall_time_sec: float,
    memory_gb: float,
) -> tuple[float, float, float]:
    """Derive intelligence, task speed, and intelligence density from per-test samples."""
    test_percentages: list[float] = []
    solved_equivalents = 0.0
    for entry in test_results.values():
        percentages = []
        for sample in _summary_samples(entry, entry.get("name", "")):
            max_score = float(sample["max_score"])
            percentage = (float(sample["earned_score"]) / max_score * 100.0) if max_score > 0 else 100.0
            percentages.append(percentage)
            solved_equivalents += percentage / 100.0
        test_percentages.append(_mean(percentages))

    avg_completion = round(_mean(test_percentages), 1)
    task_speed = round(solved_equivalents / (wall_time_sec / 3600.0), 1) if wall_time_sec > 0 else 0.0
    intel_density = round(avg_completion / memory_gb, 3) if memory_gb > 0 else 0.0
    return avg_completion, task_speed, intel_density


def _record_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Model metadata carried by an existing evaluation record."""
    return {
        "display_name": record["name"],
        "company": record["company"],
        "base_model": record["base_model"],
        "kv_quant": record["kv_quant"],
        "context_length": record["context_length"],
        "memory_gb": record["memory_gb"],
        "llm_server": record["llm_server"],
        "speculative_decoding": record["speculative_decoding"],
        "reasoning": record["reasoning"],
        "launch_config": record["launch_config"],
    }


def _unique_path(path: str) -> str:
    """Return a non-existing path next to an existing file."""
    if not os.path.exists(path):
        return path
    stem, suffix = os.path.splitext(path)
    counter = 2
    while os.path.exists(f"{stem}-{counter}{suffix}"):
        counter += 1
    return f"{stem}-{counter}{suffix}"


def _stage_artifacts(
    stage_root: str | None,
    eval_dir: str,
    remove_tests: set[str] | None = None,
) -> None:
    """Move staged artifacts and harness logs into the evaluation directory.

    ``remove_tests`` clears a test's previous artifact directory before the new
    one is copied in, which is how a --replace run overwrites old output.
    """
    if not stage_root or not os.path.exists(stage_root):
        return
    artifacts_dir = os.path.join(eval_dir, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    for item in os.listdir(stage_root):
        src = os.path.join(stage_root, item)
        if item.endswith(".log"):
            shutil.copy2(src, _unique_path(os.path.join(eval_dir, item)))
        elif os.path.isdir(src):
            if remove_tests and item in remove_tests:
                shutil.rmtree(os.path.join(artifacts_dir, item), ignore_errors=True)
            shutil.copytree(
                src, os.path.join(artifacts_dir, item),
                symlinks=True, dirs_exist_ok=True, copy_function=shutil.copy,
            )
        else:
            shutil.copy2(src, os.path.join(artifacts_dir, item))
    shutil.rmtree(stage_root, ignore_errors=True)


def _load_benchmark_data(benchmark_data_file: str) -> dict[str, Any]:
    if os.path.exists(benchmark_data_file):
        with open(benchmark_data_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"$schema": "../../eval/benchmark-data.schema.json", "evaluations": []}


def _write_json_atomic(path: str, data: dict[str, Any], compact: bool = False) -> None:
    temp_file = f"{path}.tmp.{os.getpid()}_{uuid.uuid4().hex[:8]}"
    with open(temp_file, "w", encoding="utf-8") as f:
        if compact:
            json.dump(data, f, separators=(",", ":"))
        else:
            json.dump(data, f, indent=2)
            f.write("\n")
    os.replace(temp_file, path)


@contextmanager
def _benchmark_lock(benchmark_data_file: str) -> Iterator[None]:
    """Serialize benchmark-data.json writers across concurrent evaluations."""
    parent_dir = os.path.dirname(benchmark_data_file)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(f"{benchmark_data_file}.lock", "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _harness_matches(recorded: str, requested: str) -> bool:
    """Match harness aliases the same way the driver registry does ('opencode' -> 'opencode cli')."""
    recorded, requested = recorded.lower().strip(), requested.lower().strip()
    return recorded == requested or recorded.startswith(requested) or requested.startswith(recorded)


def find_evaluation(
    eval_id: str | None = None,
    model_name: str | None = None,
    harness_name: str | None = None,
    benchmark_data_file: str = BENCHMARK_DATA_FILE,
) -> dict[str, Any]:
    """Locate an existing evaluation by id, or the newest record for a model + harness."""
    for record in _load_benchmark_data(benchmark_data_file).get("evaluations", []):
        if eval_id is not None and record.get("eval_id") == eval_id:
            return record
        if (
            eval_id is None
            and record.get("name") == model_name
            and _harness_matches(record.get("harness", ""), harness_name or "")
        ):
            return record
    target = eval_id or f"'{model_name}' on harness '{harness_name}'"
    raise LookupError(f"No existing evaluation found for {target}")


def existing_test_names(eval_id: str, results_dir: str = RESULTS_DIR) -> set[str]:
    """Test names already stored in an evaluation's trace."""
    trace_path = os.path.join(results_dir, eval_id, "full_trace.json")
    if not os.path.exists(trace_path):
        raise FileNotFoundError(f"Evaluation trace not found: {trace_path}")
    with open(trace_path, "r", encoding="utf-8") as f:
        return set(json.load(f)["tests"])


def load_reusable_direct_results(
    model_name: str,
    test_names: list[str],
    results_dir: str = RESULTS_DIR,
    benchmark_data_file: str = BENCHMARK_DATA_FILE,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Load direct-test traces from the newest saved evaluation of *model_name*."""
    if not test_names:
        return {}, 0.0

    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for record in _load_benchmark_data(benchmark_data_file).get("evaluations", []):
        if record.get("name") != model_name:
            continue
        trace_path = os.path.join(results_dir, record.get("eval_id", ""), "full_trace.json")
        if not os.path.isfile(trace_path):
            continue
        with open(trace_path, "r", encoding="utf-8") as f:
            trace = json.load(f)
        if not all(name in trace.get("tests", {}) for name in test_names):
            continue
        started = trace.get("start_time") or record.get("benchmark_date") or ""
        candidates.append((started, record.get("eval_id", ""), trace))

    if not candidates:
        raise LookupError(
            f"No saved evaluation for '{model_name}' contains direct results for: {', '.join(test_names)}"
        )

    _, source_eval_id, trace = max(candidates, key=lambda item: (item[0], item[1]))
    samples = {name: trace["tests"][name] for name in test_names}
    direct_wall_sec = sum(
        float(sample.get("duration_seconds") or 0.0)
        for name in test_names
        for sample in samples[name].get("samples", [])
    )
    logger.info(
        "Reusing direct benchmark results for %s from evaluation %s: %s",
        model_name, source_eval_id, ", ".join(test_names),
    )
    return samples, round(direct_wall_sec, 2)


def save_evaluation_results(
    model_name: str,
    harness_name: str,
    harness_version: str,
    evaluation_output: dict[str, Any],
    wall_time_sec: float,
    base_url: str = API_BASE_URL,
    memory_gb: float | None = None,
    results_dir: str = RESULTS_DIR,
    benchmark_data_file: str | None = BENCHMARK_DATA_FILE,
    reasoning_effort: str | None = None,
    total_cost_usd: float | None = None,
    model_config: dict[str, Any] | None = None,
) -> str:
    """Save a new evaluation: trace, derived benchmark record, and artifacts."""
    eval_id = evaluation_output["eval_id"]
    eval_dir = os.path.join(results_dir, eval_id)
    os.makedirs(eval_dir, exist_ok=True)
    suite_trace = evaluation_output["suite_trace"]

    _stage_artifacts(evaluation_output.get("stage_dir"), eval_dir)

    suite_trace["tests"] = {
        name: _aggregate_test_trace(name, _trace_samples(entry))
        for name, entry in suite_trace["tests"].items()
    }
    test_results = {
        name: _aggregate_test_result(name, _summary_samples(entry, name))
        for name, entry in suite_trace["tests"].items()
    }

    meta = get_model_metadata(
        model_name, base_url=base_url, memory_gb=memory_gb,
        reasoning_effort=reasoning_effort, model_config=model_config,
    )
    avg_completion, task_speed, intel_density = _compute_scores(
        test_results, wall_time_sec, meta["memory_gb"]
    )

    suite_trace["runs"] = [{
        "start_time": suite_trace["start_time"],
        "end_time": suite_trace.get("end_time"),
        "wall_time_sec": round(wall_time_sec, 2),
        "cost_usd": round(total_cost_usd, 6) if total_cost_usd is not None else None,
    }]

    benchmark_date = suite_trace["start_time"].split("T")[0]
    common = _build_benchmark_fields(
        eval_id, meta, benchmark_date, harness_name, harness_version,
        avg_completion, task_speed, intel_density, wall_time_sec, cost_usd=total_cost_usd,
    )
    suite_trace.update(common)

    _write_json_atomic(os.path.join(eval_dir, "full_trace.json"), suite_trace, compact=True)

    if benchmark_data_file:
        results_record = {**common, "test_results": test_results}
        try:
            with _benchmark_lock(benchmark_data_file):
                bench_data = _load_benchmark_data(benchmark_data_file)
                bench_data.setdefault("evaluations", []).insert(0, results_record)
                _write_json_atomic(benchmark_data_file, bench_data)
            logger.info("✓ Updated benchmark dataset: %s", benchmark_data_file)
        except Exception as e:
            logger.warning("Could not update %s: %s", benchmark_data_file, e)

    logger.info("EVALUATION RESULTS SAVED to: %s", eval_dir)
    return eval_dir


def merge_evaluation_results(
    eval_id: str,
    evaluation_output: dict[str, Any],
    wall_time_sec: float,
    results_dir: str = RESULTS_DIR,
    benchmark_data_file: str = BENCHMARK_DATA_FILE,
    total_cost_usd: float | None = None,
    harness_version: str | None = None,
    replace: bool = False,
) -> str:
    """Merge new test results into an existing evaluation and rebuild every aggregate.

    ``replace=False`` adds tests that are not present yet. ``replace=True``
    overwrites existing tests, dropping their old trace and artifacts.
    """
    eval_dir = os.path.join(results_dir, eval_id)
    trace_path = os.path.join(eval_dir, "full_trace.json")
    if not os.path.exists(trace_path):
        raise FileNotFoundError(f"Evaluation trace not found: {trace_path}")

    new_trace = evaluation_output["suite_trace"]
    run_start = new_trace["start_time"]
    run_end = new_trace["end_time"]
    new_names = set(new_trace["tests"])

    with _benchmark_lock(benchmark_data_file):
        bench_data = _load_benchmark_data(benchmark_data_file)
        index = next(
            (i for i, record in enumerate(bench_data.get("evaluations", []))
             if record.get("eval_id") == eval_id),
            None,
        )
        if index is None:
            raise LookupError(f"Evaluation '{eval_id}' is missing from {benchmark_data_file}")
        record = bench_data["evaluations"][index]

        with open(trace_path, "r", encoding="utf-8") as f:
            suite_trace = json.load(f)

        existing = set(suite_trace["tests"])
        if replace:
            missing = new_names - existing
            if missing:
                raise ValueError(
                    f"Evaluation '{eval_id}' does not contain {', '.join(sorted(missing))}; "
                    "use --append for new tests."
                )
        else:
            overlap = new_names & existing
            if overlap:
                raise ValueError(
                    f"Evaluation '{eval_id}' already contains {', '.join(sorted(overlap))}; "
                    "use --replace to overwrite them or run without --append for a new evaluation."
                )

        _stage_artifacts(evaluation_output.get("stage_dir"), eval_dir, new_names if replace else None)

        for name, entry in new_trace["tests"].items():
            suite_trace["tests"][name] = _aggregate_test_trace(name, _trace_samples(entry))

        test_results = {
            name: _aggregate_test_result(name, _summary_samples(entry, name))
            for name, entry in suite_trace["tests"].items()
        }

        runs = suite_trace["runs"]
        run_entry = {
            "start_time": run_start,
            "end_time": run_end,
            "wall_time_sec": round(wall_time_sec, 2),
            "cost_usd": round(total_cost_usd, 6) if total_cost_usd is not None else None,
        }
        if replace:
            run_entry["replaced_tests"] = sorted(new_names)
        runs.append(run_entry)
        suite_trace["runs"] = runs
        total_wall_sec = round(sum(float(run["wall_time_sec"]) for run in runs), 2)
        costs = [float(run["cost_usd"]) for run in runs if run.get("cost_usd") is not None]
        total_cost = round(sum(costs), 6) if costs else None

        suite_trace["start_time"] = min(filter(None, [suite_trace.get("start_time"), run_start]))
        suite_trace["end_time"] = max(filter(None, [suite_trace.get("end_time"), run_end]))

        meta = _record_metadata(record)
        if harness_version and harness_version != record["harness_version"]:
            logger.warning(
                "Merging results produced by harness version %s into a record from %s",
                harness_version, record["harness_version"],
            )
        avg_completion, task_speed, intel_density = _compute_scores(
            test_results, total_wall_sec, meta["memory_gb"]
        )
        common = _build_benchmark_fields(
            eval_id, meta, record["benchmark_date"], record["harness"], record["harness_version"],
            avg_completion, task_speed, intel_density, total_wall_sec, cost_usd=total_cost,
        )
        suite_trace.update(common)

        _write_json_atomic(trace_path, suite_trace, compact=True)
        bench_data["evaluations"][index] = {**common, "test_results": test_results}
        _write_json_atomic(benchmark_data_file, bench_data)

    action = "Replaced" if replace else "Appended"
    logger.info(
        "✓ %s %d test suite(s) in evaluation %s (wall %.1fs, tests: %s)",
        action, len(new_names), eval_id, total_wall_sec,
        ", ".join(f"{name}×{entry['sample_count']}" for name, entry in test_results.items()),
    )
    logger.info("EVALUATION RESULTS UPDATED at: %s", eval_dir)
    return eval_dir
