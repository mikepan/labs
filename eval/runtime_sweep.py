#!/usr/bin/env python3
"""
runtime_sweep.py - Time the full direct-benchmark workload at multiple concurrency levels.

Launches each enabled vLLM model once, runs the non-harness benchmarks
(trivia, simplebench, tool-eval-bench) sequentially as one workload at
c16, c8, c4, c2 and c1, and records wall-clock time so evaluation cost can be
tuned per model.

Usage:
    python3 eval/runtime_sweep.py [--model name] [--resume] [--keep-alive]
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from tool_eval_bench.evals.scenarios import ALL_SCENARIOS_WITH_HARDMODE

from eval.common import load_json_config, prevent_system_sleep, setup_logger
from eval.concurrency_sweep import MODEL_COLORS, MODEL_LABELS
from eval.config import API_BASE_URL, MODELS_CONFIG_FILE, REPO_ROOT
from eval.launch_model import ensure_model_running, stop_model
from eval.results import resolve_model_info
from eval.simplebench_eval import (
    SIMPLEBENCH_TEST_KEY,
    load_questions,
    run_simplebench_benchmark,
)
from eval.tool_eval import TOOL_EVAL_TEST_KEY, run_tool_eval_benchmark
from eval.trivia_eval import (
    TRIVIA_TEST_KEY,
    load_quiz_questions,
    run_trivia_benchmark,
)

logger = setup_logger("runtime_sweep")

DEFAULT_CONCURRENCY = (16, 8, 4, 2, 1)
SUMMARY_FILE = REPO_ROOT / "site" / "results" / "runtime-sweep.json"
REPORT_FILE = REPO_ROOT / "site" / "results" / "runtime-sweep.md"
CHART_FILE = REPO_ROOT / "site" / "results" / "runtime-sweep.png"
RAW_DIR = REPO_ROOT / "eval" / "runs" / "runtime-sweep"

TEST_ORDER = (TRIVIA_TEST_KEY, SIMPLEBENCH_TEST_KEY, TOOL_EVAL_TEST_KEY)
TEST_LABELS = {
    TRIVIA_TEST_KEY: "Trivia",
    SIMPLEBENCH_TEST_KEY: "SimpleBench",
    TOOL_EVAL_TEST_KEY: "Tool-Eval",
}


def vllm_models() -> list[tuple[str, dict[str, Any]]]:
    """Return enabled model configs whose launch command serves with vLLM."""
    models = load_json_config(MODELS_CONFIG_FILE, label="models config")
    return [
        (name, cfg)
        for name, cfg in models.items()
        if not cfg.get("disabled", False) and "vllm serve" in str(cfg.get("model-arg", ""))
    ]


def bench_alias(name: str, cfg: dict[str, Any], effort: str) -> str:
    """Match the alias load_models() generates for this model and effort."""
    efforts = cfg["reasoning_effort"]
    return name if len(efforts) == 1 or effort == "on" else f"{name}-{effort}"


def run_test(test: str, model: str, parallel: int, effort: str) -> dict[str, Any]:
    """Run one direct benchmark at the requested concurrency."""
    if test == TRIVIA_TEST_KEY:
        return run_trivia_benchmark(
            base_url=API_BASE_URL, model=model, reasoning_effort=effort, parallel=parallel
        )
    if test == SIMPLEBENCH_TEST_KEY:
        return run_simplebench_benchmark(
            base_url=API_BASE_URL, model=model, reasoning_effort=effort, parallel=parallel
        )
    return run_tool_eval_benchmark(
        base_url=API_BASE_URL, model=model, reasoning_effort=effort, parallel=parallel
    )


def run_level(
    model: str,
    parallel: int,
    effort: str,
    raw_dir: Path,
) -> dict[str, Any]:
    """Run the whole direct-benchmark workload once and return its timing record."""
    level: dict[str, Any] = {"parallel": parallel, "status": "ok", "elapsed_sec": 0.0, "tests": {}}
    level_start = time.perf_counter()

    for test in TEST_ORDER:
        record: dict[str, Any] = {
            "status": "failed",
            "wall_time_sec": None,
            "elapsed_sec": None,
            "earned_score": None,
            "max_score": None,
            "tokens_in": None,
            "tokens_out": None,
            "error": None,
        }
        started = time.perf_counter()
        logger.info("c%d %s starting", parallel, TEST_LABELS[test])
        try:
            result = run_test(test, model, parallel, effort)
            if not result or "summary" not in result:
                raise RuntimeError("benchmark returned no summary")
            summary = result["summary"]
            record.update(
                status="ok",
                wall_time_sec=summary.get("run_time_sec"),
                earned_score=summary.get("earned_score"),
                max_score=summary.get("max_score"),
                tokens_in=summary.get("tokens_in"),
                tokens_out=summary.get("tokens_out"),
            )
            raw_path = raw_dir / f"{test}-c{parallel}.json"
            raw_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except Exception as exc:
            record["error"] = str(exc)
            logger.error("c%d %s FAILED: %s", parallel, TEST_LABELS[test], exc)
        record["elapsed_sec"] = round(time.perf_counter() - started, 2)
        level["tests"][test] = record
        logger.info(
            "c%d %s finished in %.1fs (score %s/%s)",
            parallel,
            TEST_LABELS[test],
            record["elapsed_sec"],
            record["earned_score"],
            record["max_score"],
        )

    level["elapsed_sec"] = round(time.perf_counter() - level_start, 2)
    level["output_tokens"] = sum(
        record.get("tokens_out") or 0 for record in level["tests"].values()
    )
    level["output_tps"] = (
        round(level["output_tokens"] / level["elapsed_sec"], 2) if level["elapsed_sec"] else None
    )
    statuses = [test["status"] for test in level["tests"].values()]
    if all(status == "ok" for status in statuses):
        level["status"] = "ok"
    elif any(status == "ok" for status in statuses):
        level["status"] = "partial"
    else:
        level["status"] = "failed"

    split = ", ".join(
        f"{TEST_LABELS[t]} {level['tests'][t]['elapsed_sec']:.0f}s" for t in TEST_ORDER
    )
    logger.info(
        "c%d workload %s: %.1f min (%s)",
        parallel,
        level["status"],
        level["elapsed_sec"] / 60,
        split,
    )
    return level


def _level_time(line: dict[str, Any] | None) -> float | None:
    """Return a level's total workload seconds when it produced a usable measurement."""
    if not line or line.get("elapsed_sec") is None:
        return None
    return float(line["elapsed_sec"])


def _level_tps(line: dict[str, Any] | None) -> float | None:
    """Aggregate output tokens per second for a measured level."""
    if not line or not line.get("elapsed_sec"):
        return None
    if line.get("output_tps") is not None:
        return float(line["output_tps"])
    total = sum((record.get("tokens_out") or 0) for record in line.get("tests", {}).values())
    return total / line["elapsed_sec"] if total else None


def _level_quality(line: dict[str, Any] | None) -> float | None:
    """Mean fraction of available points across the workload's tests."""
    if not line:
        return None
    ratios = [
        record["earned_score"] / record["max_score"]
        for record in line.get("tests", {}).values()
        if record.get("status") == "ok"
        and record.get("earned_score") is not None
        and record.get("max_score")
    ]
    return statistics.mean(ratios) if ratios else None


def _baseline_key(model: dict[str, Any], levels: list[int], value_fn) -> int | None:
    """Pick the c1 reference, falling back to the lowest measured level."""
    for level in sorted(levels):
        if value_fn(model["levels"].get(str(level))) is not None:
            return level
    return None


def plot_sweep(summary: dict[str, Any], output: Path = CHART_FILE) -> Path:
    """Render workload time, speedup, and aggregate output throughput against concurrency."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = sorted(summary["parameters"]["concurrency"])
    models = [model for model in summary["models"] if model.get("levels")]
    if not models:
        return output

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    ax_time, ax_speed, ax_tps = axes

    for model in models:
        name = model["name"]
        lines = [model["levels"].get(str(level)) for level in levels]
        color = MODEL_COLORS.get(name, "#6b7280")
        label = MODEL_LABELS.get(name, name)

        times = [_level_time(line) for line in lines]
        ax_time.plot(
            levels, [value / 60 if value else None for value in times],
            color=color, marker="o", markersize=6, linewidth=2,
            markeredgecolor="white", markeredgewidth=1.1, label=label,
        )

        base_key = _baseline_key(model, levels, _level_time)
        baseline = _level_time(model["levels"].get(str(base_key))) if base_key else None
        if baseline:
            ax_speed.plot(
                levels,
                [baseline / value if value else None for value in times],
                color=color, marker="o", markersize=6, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.1,
            )

        throughput = [_level_tps(line) for line in lines]
        ax_tps.plot(
            levels,
            throughput,
            color=color, marker="o", markersize=6, linewidth=2,
            markeredgecolor="white", markeredgewidth=1.1,
        )

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"c{level}" for level in levels])
        ax.minorticks_off()
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

    measured = [value for model in models for line in model["levels"].values()
                if (value := _level_time(line)) is not None]
    if measured and max(measured) / min(measured) > 5:
        ax_time.set_yscale("log")
    ax_time.set_ylabel("Minutes (log)" if ax_time.get_yscale() == "log" else "Minutes")
    ax_time.set_title("Total workload time", loc="left", fontweight="bold")
    ax_speed.set_ylabel("Speedup vs c1")
    ax_speed.axhline(1.0, color="#9ca3af", linewidth=1, linestyle="--", zorder=0)
    ax_speed.set_title("Speedup vs c1", loc="left", fontweight="bold")
    ax_tps.set_ylabel("Aggregate output tok/s")
    ax_tps.set_ylim(bottom=0)
    ax_tps.set_title("Aggregate output throughput", loc="left", fontweight="bold")

    handles, labels = ax_time.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
        frameon=False, fontsize=10.5, title="Model", title_fontsize=10.5,
    )
    params = summary["parameters"]
    fig.suptitle(
        "Evaluation runtime vs serving concurrency",
        fontsize=16, fontweight="bold", x=0.01, ha="left", y=1.07,
    )
    fig.text(
        0.01, 1.015,
        f"Direct benchmark workload · {' → '.join(TEST_LABELS[t] for t in params['workload'])} · "
        f"one launch per model · effort: {params['effort_policy']}",
        fontsize=10, color="#555",
    )

    plt.tight_layout(rect=(0, 0, 0.93, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output


def _fmt_minutes(seconds: float | None) -> str:
    return "—" if seconds is None else f"{seconds / 60:.1f}"


def _fmt_seconds(seconds: float | None) -> str:
    return "—" if seconds is None else f"{seconds:.0f}"


def _fmt_pct(ratio: float | None) -> str:
    return "—" if ratio is None else f"{ratio * 100:.0f}%"


def markdown_report(summary: dict[str, Any]) -> str:
    params = summary["parameters"]
    levels = sorted(params["concurrency"])
    lines = [
        "# Direct Benchmark Runtime vs Concurrency",
        "",
        f"Measured on {summary['generated_at']} against `{summary['endpoint']}`. Each level runs "
        f"{' → '.join(TEST_LABELS[t] for t in params['workload'])} sequentially as one workload, "
        "with concurrency passed to each test's `parallel` argument (the same knob as "
        "`DEFAULT_DIRECT_BENCHMARK_PARALLEL`).",
        "",
        f"- Workload size per level: "
        + ", ".join(f"{TEST_LABELS[t]} {params['items'][t]}" for t in params["workload"])
        + ".",
        f"- Effort: {params['effort_policy']}.",
        f"- One model launch covers every level (c{levels[-1]} → c{levels[0]}), then the next model is launched.",
        "- Times exclude model startup and are wall clock for one measured run per level.",
        "",
        "![Runtime vs concurrency](runtime-sweep.png)",
        "",
        "## Total workload time (minutes)",
        "",
        "| Model | Effort | " + " | ".join(f"c{level}" for level in levels) + " | vs c1 |",
        "|:--|:--|" + "--:|" * (len(levels) + 1),
    ]

    for model in summary["models"]:
        cells = []
        for level in levels:
            cells.append(_fmt_minutes(_level_time(model["levels"].get(str(level)))))
        base_key = _baseline_key(model, levels, _level_time)
        baseline = _level_time(model["levels"].get(str(base_key))) if base_key else None
        fastest = _level_time(model["levels"].get(str(levels[-1])))
        speedup = f"{baseline / fastest:.2f}x" if baseline and fastest else "—"
        lines.append(
            f"| {model['name']} | {model['effort']} | {' | '.join(cells)} | {speedup} |"
        )

    lines += [
        "",
        "## Per-test time (seconds)",
        "",
        "| Model | " + " | ".join(f"{TEST_LABELS[t]} c1 | {TEST_LABELS[t]} c16" for t in TEST_ORDER) + " |",
        "|:--|" + " --:|" * (2 * len(TEST_ORDER)),
    ]
    for model in summary["models"]:
        cells = []
        for test in TEST_ORDER:
            for level in (1, 16):
                record = model["levels"].get(str(level), {}).get("tests", {}).get(test, {})
                cells.append(_fmt_seconds(record.get("elapsed_sec")))
        lines.append(f"| {model['name']} | {' | '.join(cells)} |")

    lines += [
        "",
        "## Output tokens served",
        "",
        "| Model | Effort | " + " | ".join(f"c{level}" for level in levels) + " |",
        "|:--|:--|" + " --:|" * len(levels),
    ]
    for model in summary["models"]:
        cells = []
        for level in levels:
            line = model["levels"].get(str(level))
            total = sum((record.get("tokens_out") or 0) for record in line["tests"].values()) if line else None
            cells.append("—" if total is None else f"{total / 1000:.0f}k")
        lines.append(f"| {model['name']} | {model['effort']} | {' | '.join(cells)} |")

    lines += [
        "",
        "## Aggregate output throughput (tok/s)",
        "",
        "| Model | Effort | " + " | ".join(f"c{level}" for level in levels) + " |",
        "|:--|:--|" + " --:|" * len(levels),
    ]
    for model in summary["models"]:
        cells = []
        for level in levels:
            line = model["levels"].get(str(level))
            total = sum((record.get("tokens_out") or 0) for record in line["tests"].values()) if line else 0
            seconds = line.get("elapsed_sec") if line else 0
            cells.append(f"{total / seconds:.0f}" if total and seconds else "—")
        lines.append(f"| {model['name']} | {model['effort']} | {' | '.join(cells)} |")

    lines += [
        "",
        "## Mean score (% of available points)",
        "",
        "| Model | " + " | ".join(f"c{level}" for level in levels) + " |",
        "|:--|" + " --:|" * len(levels),
    ]
    for model in summary["models"]:
        cells = [_fmt_pct(_level_quality(model["levels"].get(str(level)))) for level in levels]
        lines.append(f"| {model['name']} | {' | '.join(cells)} |")

    failures = []
    for model in summary["models"]:
        if model["status"] != "ok" and model.get("error"):
            failures.append(f"- **{model['name']}**: {model['error']}")
        for level_key, level in model["levels"].items():
            for test, record in level["tests"].items():
                if record.get("error"):
                    failures.append(
                        f"- **{model['name']} c{level_key} {TEST_LABELS[test]}**: {record['error']}"
                    )
    if failures:
        lines += ["", "## Failures", "", *failures]

    lines += [
        "",
        "## Caveats",
        "",
        "- SimpleBench has only 10 questions, so c8 and c16 run the same number of "
        "concurrent requests there.",
        "- Trivia's `parallel` is the number of concurrent 10-question conversation "
        "batches, with one request in flight per batch.",
        "- Levels run c16 → c1 as requested, so prefix caching and warm connections can "
        "slightly favor later (lower) levels.",
        "- One measured run per level: treat small differences as serving noise, and "
        "read the score table before trusting a speedup caused by failures.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    summary: dict[str, Any],
    summary_file: Path = SUMMARY_FILE,
    report_file: Path = REPORT_FILE,
    chart_file: Path = CHART_FILE,
) -> None:
    """Persist the JSON checkpoint, report, and chart after every level."""
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_file.write_text(markdown_report(summary), encoding="utf-8")
    plot_sweep(summary, chart_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Time the full direct-benchmark workload at c16..c1 for each enabled vLLM model."
    )
    parser.add_argument("--model", default="all", help="Model name substring, comma list, or 'all' (default: all)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=list(DEFAULT_CONCURRENCY),
                        help=f"Concurrency levels, run in order (default: {' '.join(map(str, DEFAULT_CONCURRENCY))})")
    parser.add_argument("--reasoning", default=None, help="Override reasoning effort for every model")
    parser.add_argument("--resume", action="store_true", help="Skip (model, level) pairs already marked ok")
    parser.add_argument("--force", action="store_true", help="Re-measure every level of the selected models")
    parser.add_argument("--spec-json", default=None, help="Override --speculative-config for selected models (JSON object)")
    parser.add_argument("--out-prefix", default="runtime-sweep", help="Result file prefix in site/results (default: runtime-sweep)")
    parser.add_argument("--keep-alive", action="store_true", help="Leave the last model running")
    parser.add_argument("--v", dest="verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    prevent_system_sleep()

    spec = None
    if args.spec_json:
        try:
            spec = json.loads(args.spec_json)
        except json.JSONDecodeError as exc:
            logger.error("Invalid --spec-json: %s", exc)
            sys.exit(1)
        if not isinstance(spec, dict):
            logger.error("--spec-json must be a JSON object")
            sys.exit(1)

    targets = vllm_models()
    if args.model != "all":
        wanted = [part.strip().lower() for part in args.model.split(",") if part.strip()]
        targets = [(n, c) for n, c in targets if any(w in n.lower() for w in wanted)]
    if not targets:
        logger.error("No enabled vLLM models matched.")
        sys.exit(1)

    levels = list(args.concurrency)
    parameters = {
        "concurrency": levels,
        "workload": list(TEST_ORDER),
        "effort_policy": "override: " + args.reasoning if args.reasoning else "first configured effort",
        "items": {
            TRIVIA_TEST_KEY: len(load_quiz_questions()),
            SIMPLEBENCH_TEST_KEY: len(load_questions()),
            TOOL_EVAL_TEST_KEY: len(ALL_SCENARIOS_WITH_HARDMODE),
        },
    }
    if spec:
        parameters["spec_override"] = spec
    summary_file = SUMMARY_FILE.parent / f"{args.out_prefix}.json"
    report_file = SUMMARY_FILE.parent / f"{args.out_prefix}.md"
    chart_file = SUMMARY_FILE.parent / f"{args.out_prefix}.png"
    summary: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "endpoint": API_BASE_URL,
        "parameters": parameters,
        "models": [],
    }
    if args.resume and summary_file.is_file():
        try:
            prior = json.loads(summary_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prior = {}
        if prior.get("parameters") == parameters:
            summary = prior
            logger.info("Resuming from %s (%d model records)", summary_file, len(summary["models"]))
        else:
            logger.info("Ignoring %s: parameters changed", summary_file)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_root = RAW_DIR / stamp
    raw_root.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Sweeping %d model(s) × c%s: %s",
        len(targets), ",".join(map(str, levels)), [name for name, _ in targets],
    )

    launched = False
    try:
        for index, (name, cfg) in enumerate(targets, 1):
            effort = args.reasoning or cfg["reasoning_effort"][0]
            alias = bench_alias(name, cfg, effort)
            record = next((m for m in summary["models"] if m["name"] == name), None)
            if record is None:
                record = {
                    "name": name,
                    "bench_model": alias,
                    "effort": effort,
                    "context_window": None,
                    "status": "failed",
                    "error": None,
                    "levels": {},
                }
                summary["models"].append(record)
            else:
                record["bench_model"] = alias
                record["effort"] = effort

            remaining = levels if args.force else [
                level for level in levels
                if record["levels"].get(str(level), {}).get("status") != "ok"
            ]
            if args.resume and not remaining:
                logger.info("MODEL %d/%d: %s already complete; skipping", index, len(targets), name)
                continue

            logger.info("=" * 70)
            logger.info("MODEL %d/%d: %s (%s, effort: %s)", index, len(targets), name, alias, effort)
            logger.info("=" * 70)
            run_cfg = {**cfg, "reasoning_effort": effort}
            if spec:
                run_cfg["model-arg-speculative"] = f"--speculative-config '{json.dumps(spec)}'"
            ok, weight = ensure_model_running(name, run_cfg, verbose=args.verbose)
            if not ok:
                record["status"] = "failed"
                record["error"] = "model failed to launch or pass readiness checks"
                write_outputs(summary, summary_file, report_file, chart_file)
                continue
            launched = True
            logger.info("Serving as %s", weight)
            record["context_window"] = resolve_model_info(API_BASE_URL)[1]

            model_dir = raw_root / name
            model_dir.mkdir(parents=True, exist_ok=True)
            for level in remaining:
                logger.info("-" * 70)
                logger.info("%s c%d", name, level)
                logger.info("-" * 70)
                record["levels"][str(level)] = run_level(alias, level, effort, model_dir)
                measured = [lvl["status"] == "ok" for lvl in record["levels"].values()]
                if all(measured) and len(record["levels"]) == len(levels):
                    record["status"] = "ok"
                elif any(measured):
                    record["status"] = "partial"
                else:
                    record["status"] = "failed"
                write_outputs(summary, summary_file, report_file, chart_file)

            if record["status"] == "ok":
                record["error"] = None
            else:
                record["error"] = record["error"] or "one or more concurrency levels failed"
            write_outputs(summary, summary_file, report_file, chart_file)
    finally:
        if not args.keep_alive and launched:
            stop_model()

    successes = sum(1 for model in summary["models"] if model["status"] == "ok")
    logger.info(
        "Wrote %s and %s (%d/%d models complete)",
        summary_file, report_file, successes, len(summary["models"]),
    )
    sys.exit(0 if successes == len(summary["models"]) else 1)


if __name__ == "__main__":
    main()
