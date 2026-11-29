#!/usr/bin/env python3
"""
concurrency_sweep.py - llama-benchy concurrency scaling sweep across vLLM models.

Launches each enabled model that is served by vLLM, runs llama-benchy at
concurrency 1, 2, 3 and 4, and records the combined throughput. Single-chunk
diffusion models use effective TTFR throughput with a warm prefix cache because
llama-benchy cannot observe an inter-token decode interval for them.

Usage:
    python3 eval/concurrency_sweep.py [--model model_name] [--runs 3]
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.common import http_json, load_json_config, run_cmd, setup_logger
from eval.config import API_BASE_URL, MODELS_CONFIG_FILE, REMOTE_HOST, REPO_ROOT
from eval.launch_model import ensure_model_running, parse_model_config, stop_model

logger = setup_logger("concurrency_sweep")

BENCHY = "/home/mike/.venvs/llama-benchy/bin/llama-benchy"
BENCHY_SOURCE = "https://github.com/eugr/llama-benchy"
BASE_URL = "http://localhost:8000/v1"
# Gutenberg is unreliable from the lab network; this stable public-domain corpus
# keeps prompt text identical across every model in the sweep.
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SUMMARY_FILE = REPO_ROOT / "site" / "results" / "concurrency-scaling.json"
REPORT_FILE = REPO_ROOT / "site" / "results" / "concurrency-scaling.md"
CHART_FILE = REPO_ROOT / "site" / "results" / "concurrency-scaling.png"
RAW_DIR = REPO_ROOT / "eval" / "runs" / "concurrency-sweep"

DEFAULT_PP = 2048
DEFAULT_TG = 256
DEFAULT_RUNS = 3
DEFAULT_CONCURRENCY = (1, 2, 3, 4)


def context_window(cfg: dict[str, Any]) -> int | None:
    """Read the served context length from config or the vLLM launch flags."""
    if cfg.get("context-window"):
        return int(cfg["context-window"])
    match = re.search(r"--max-model-len\s+(\d+)", str(cfg.get("model-arg", "")))
    return int(match.group(1)) if match else None


def vllm_models() -> list[tuple[str, dict[str, Any]]]:
    """Return enabled model configs whose launch command serves with vLLM."""
    models = load_json_config(MODELS_CONFIG_FILE, label="models config")
    return [
        (name, cfg)
        for name, cfg in models.items()
        if not cfg.get("disabled", False) and "vllm serve" in str(cfg.get("model-arg", ""))
    ]


def benchy_version() -> str:
    """Return the installed llama-benchy version on the remote host."""
    res = run_cmd("ssh", REMOTE_HOST, f"{BENCHY} --version")
    return (res.stdout or res.stderr).strip().replace("llama-benchy ", "") or "unknown"


def run_benchy(
    model_id: str,
    remote_result: str,
    pp: int,
    tg: int,
    runs: int,
    concurrency: tuple[int, ...],
    timeout: int,
    exact_tg: bool = True,
    no_cache: bool = True,
    extra_body: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Run llama-benchy on the remote host and return the JSON report plus its output."""
    cmd = [
        BENCHY,
        "--base-url", BASE_URL,
        "--model", model_id,
        "--served-model-name", model_id,
        "--tokenizer", model_id,
        "--pp", str(pp),
        "--tg", str(tg),
        "--depth", "0",
        "--runs", str(runs),
        "--warmup-runs", "1",
        "--latency-mode", "generation",
        "--concurrency", *(str(c) for c in concurrency),
        "--book-url", CORPUS_URL,
        "--format", "json",
        "--save-result", remote_result,
    ]
    if exact_tg:
        cmd.append("--exact-tg")
    if no_cache:
        cmd.append("--no-cache")
    if extra_body:
        cmd += ["--extra-body", extra_body]
    logger.info("llama-benchy: %s", shlex.join(cmd))
    res = run_cmd("ssh", REMOTE_HOST, shlex.join(cmd), timeout=timeout)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"llama-benchy exited {res.returncode}: {detail[-2000:]}")
    cat = run_cmd("ssh", REMOTE_HOST, f"cat {shlex.quote(remote_result)}")
    if cat.returncode != 0:
        raise RuntimeError(f"Could not read llama-benchy result: {(cat.stderr or '').strip()}")
    return json.loads(cat.stdout), (res.stdout or "") + (res.stderr or "")


def extract_scaling(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collapse a llama-benchy report into combined decode metrics per concurrency."""
    rows: dict[str, dict[str, Any]] = {}
    for bench in report.get("benchmarks", []):
        if bench.get("is_context_prefill_phase"):
            continue
        total = bench.get("tg_throughput") or {}
        if not total:
            continue
        per_req = bench.get("tg_req_throughput") or {}
        peak = bench.get("peak_throughput") or {}
        ttfr = bench.get("ttfr") or {}
        est_ppt = bench.get("est_ppt") or {}
        rows[str(bench["concurrency"])] = {
            "combined_decode_tps": round(total.get("mean", 0.0), 2),
            "combined_decode_tps_std": round(total.get("std", 0.0), 2),
            "per_request_decode_tps": round(per_req.get("mean", 0.0), 2),
            "peak_combined_decode_tps": round(peak.get("mean", 0.0), 2),
            "ttfr_ms": round(ttfr.get("mean", 0.0), 2),
            "est_ppt_ms": round(est_ppt.get("mean", 0.0), 2),
            "runs": [round(v, 2) for v in total.get("values", [])],
        }
    return rows


def add_scaling_factors(rows: dict[str, dict[str, Any]]) -> None:
    baseline = rows.get("1", {}).get("combined_decode_tps")
    for row in rows.values():
        row["scaling_vs_c1"] = round(row["combined_decode_tps"] / baseline, 2) if baseline else 0.0


def extract_effective_scaling(report: dict[str, Any], tg: int) -> dict[str, dict[str, Any]]:
    """Derive single-chunk throughput from TTFR when decode is not observable.

    Each run's aggregate rate is N * tg / slowest TTFR in the batch. This is a
    whole-request effective rate, not an inter-token decode rate.
    """
    rows: dict[str, dict[str, Any]] = {}
    for bench in report.get("benchmarks", []):
        if bench.get("is_context_prefill_phase"):
            continue
        ttfr = bench.get("ttfr") or {}
        values = ttfr.get("values") or []
        if not values:
            continue
        concurrency = bench["concurrency"]
        groups = [values[i:i + concurrency] for i in range(0, len(values), concurrency)]
        combined = [
            concurrency * tg / (max(group) / 1000)
            for group in groups if group
        ]
        est_ppt = bench.get("est_ppt") or {}
        rows[str(concurrency)] = {
            "combined_decode_tps": round(statistics.mean(combined), 2),
            "combined_decode_tps_std": round(statistics.pstdev(combined), 2),
            "per_request_decode_tps": round(tg / (ttfr.get("mean", 0.0) / 1000), 2),
            "peak_combined_decode_tps": None,
            "ttfr_ms": round(ttfr.get("mean", 0.0), 2),
            "est_ppt_ms": round(est_ppt.get("mean", 0.0), 2),
            "runs": [round(value, 2) for value in combined],
            "effective": True,
        }
    return rows


MODEL_LABELS = {
    "Inkling-2-Mini": "Inkling-2-Mini",
    "Qwen3.6-35B-A3B-NVFP4": "Qwen3.6-35B-A3B",
    "Qwen3.6-27B-NVFP4": "Qwen3.6-27B",
    "Qwen3.8-27B-NVFP4": "Qwen3.8-27B",
    "Qwen3.8-Flash-Next-FP4-Local": "Qwen3.8-Flash-Next",
    "Muse-Glimmer-30B-NVFP4-W4A4": "Muse-Glimmer-30B",
    "Nemotron-3.5-Lightning-30B-A3B-NVFP4": "Nemotron-3.5-Lightning-30B",
    "diffusiongemma-26B-A4B-IT-NVFP4": "diffusiongemma-26B-A4B*",
}
MODEL_COLORS = {
    "Inkling-2-Mini": "#ef4444",
    "Qwen3.6-35B-A3B-NVFP4": "#f59e0b",
    "Qwen3.6-27B-NVFP4": "#84cc16",
    "Qwen3.8-27B-NVFP4": "#06b6d4",
    "Qwen3.8-Flash-Next-FP4-Local": "#3b82f6",
    "Muse-Glimmer-30B-NVFP4-W4A4": "#8b5cf6",
    "Nemotron-3.5-Lightning-30B-A3B-NVFP4": "#ec4899",
    "diffusiongemma-26B-A4B-IT-NVFP4": "#475569",
}


def plot_scaling(summary: dict[str, Any], output: Path = CHART_FILE) -> Path:
    """Render combined decode throughput vs concurrency for every measured model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    params = summary["parameters"]
    levels = params["concurrency"]
    models = [m for m in summary["models"] if m["status"] == "ok"]
    if not models:
        return output
    models.sort(key=lambda m: m["concurrency"][str(levels[-1])]["combined_decode_tps"], reverse=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(12.5, 6.8))

    for model in models:
        name = model["name"]
        values = [model["concurrency"][str(level)]["combined_decode_tps"] for level in levels]
        effective = model.get("metric") == "effective_ttfr"
        ax.plot(
            levels, values,
            color=MODEL_COLORS.get(name, "#6b7280"),
            marker="D" if effective else "o",
            linestyle="--" if effective else "-",
            markersize=6.5, linewidth=2.2,
            markeredgecolor="white", markeredgewidth=1.2,
            label=MODEL_LABELS.get(name, name),
        )

    ax.set_xticks(levels)
    ax.set_xticklabels([f"c{level}" for level in levels], fontsize=12)
    ax.set_xlim(levels[0] - 0.2, levels[-1] + 0.2)
    ax.set_ylim(0, max(
        model["concurrency"][str(levels[-1])]["combined_decode_tps"] for model in models
    ) * 1.16)
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Combined throughput (tok/s)")
    ax.set_title(
        "vLLM concurrency scaling — combined throughput",
        fontsize=16, fontweight="bold", loc="left", pad=28,
    )
    ax.text(
        0, 1.015,
        f"All requests combined · pp {params['pp']} · tg {params['tg']} · "
        f"depth {params['depth']} · {params['runs']} runs, 1 warmup · "
        "* effective throughput (TTFR, warm cache)",
        transform=ax.transAxes, fontsize=9.5, color="#555",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(
        loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=False, fontsize=10, title="Model", title_fontsize=10.5,
    )

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output


def markdown_report(summary: dict[str, Any]) -> str:
    params = summary["parameters"]
    lines = [
        "# vLLM Concurrency Scaling",
        "",
        f"Measured with [llama-benchy]({BENCHY_SOURCE}) {summary['tool']['version']} "
        f"on {summary['generated_at']}. Combined throughput (`t/s total`) across all "
        f"concurrent requests, pp={params['pp']}, tg={params['tg']}, "
        f"depth={params['depth']}, {params['runs']} runs after 1 warmup. Standard models "
        f"use llama-benchy's decode metric; `*` marks effective TTFR throughput.",
        "",
        "![Combined throughput by concurrency](concurrency-scaling.png)",
        "",
        "## Combined throughput (tok/s)",
        "",
        "| Model | c1 | c2 | c3 | c4 | c4 / c1 |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for model in summary["models"]:
        if model["status"] != "ok":
            c = ["—"] * 4
            speedup = "—"
        else:
            rows = model["concurrency"]
            c = [f"{rows[str(level)]['combined_decode_tps']:.1f}" for level in params["concurrency"]]
            speedup = f"{rows[str(params['concurrency'][-1])]['scaling_vs_c1']:.2f}x"
        suffix = "*" if model.get("metric") == "effective_ttfr" else ""
        lines.append(f"| {model['name']}{suffix} | {' | '.join(c)} | {speedup} |")

    lines += [
        "",
        "## Per-request throughput (tok/s)",
        "",
        "| Model | c1 | c2 | c3 | c4 |",
        "|:--|--:|--:|--:|--:|",
    ]
    for model in summary["models"]:
        if model["status"] != "ok":
            c = ["—"] * 4
        else:
            c = [
                f"{model['concurrency'][str(level)]['per_request_decode_tps']:.1f}"
                for level in params["concurrency"]
            ]
        suffix = "*" if model.get("metric") == "effective_ttfr" else ""
        lines.append(f"| {model['name']}{suffix} | {' | '.join(c)} |")

    if any(model.get("metric") == "effective_ttfr" for model in summary["models"]):
        lines += [
            "",
            "\\* **diffusiongemma** has no observable decode interval (single-chunk output), so its "
            "value is effective throughput: `concurrency × tg / slowest TTFR` after a warm prefix cache. "
            "It is not directly comparable to inter-token decode speed.",
        ]

    failures = [m for m in summary["models"] if m["status"] != "ok"]
    if failures:
        lines += ["", "## Failures", ""]
        for model in failures:
            lines.append(f"- **{model['name']}**: {model['error']}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run llama-benchy at concurrency 1-4 across enabled vLLM models.")
    parser.add_argument("--model", default="all", help="Model name substring, comma list, or 'all' (default: all)")
    parser.add_argument("--pp", type=int, default=DEFAULT_PP, help=f"Prompt tokens (default: {DEFAULT_PP})")
    parser.add_argument("--tg", type=int, default=DEFAULT_TG, help=f"Generated tokens (default: {DEFAULT_TG})")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help=f"Measured runs per shape (default: {DEFAULT_RUNS})")
    parser.add_argument("--concurrency", type=int, nargs="+", default=list(DEFAULT_CONCURRENCY),
                        help=f"Concurrency levels (default: {' '.join(map(str, DEFAULT_CONCURRENCY))})")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-model benchmark timeout in seconds (default: 3600)")
    args = parser.parse_args()

    targets = vllm_models()
    if args.model != "all":
        wanted = [s.strip().lower() for s in args.model.split(",") if s.strip()]
        targets = [(n, c) for n, c in targets if any(w in n.lower() for w in wanted)]
    if not targets:
        logger.error("No enabled vLLM models matched.")
        sys.exit(1)

    version = benchy_version()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_dir = RAW_DIR / stamp
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Sweeping %d model(s) with llama-benchy %s: %s", len(targets), version, [n for n, _ in targets])
    summary: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tool": {"name": "llama-benchy", "version": version, "source": BENCHY_SOURCE},
        "parameters": {
            "pp": args.pp,
            "tg": args.tg,
            "depth": 0,
            "runs": args.runs,
            "warmup_runs": 1,
            "concurrency": args.concurrency,
            "exact_tg": True,
            "latency_mode": "generation",
        },
        "models": [],
    }

    if SUMMARY_FILE.exists():
        try:
            prior = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
            if prior.get("parameters") == summary["parameters"]:
                summary["models"] = prior.get("models", [])
        except json.JSONDecodeError:
            pass

    for name, cfg in targets:
        model_id, _ = parse_model_config(cfg)
        record: dict[str, Any] = {
            "name": name,
            "model_id": model_id,
            "context_window": context_window(cfg),
            "status": "failed",
            "error": None,
            "concurrency": {},
        }
        logger.info("=" * 70)
        logger.info("MODEL %d/%d: %s", len(summary["models"]) + 1, len(targets), name)
        logger.info("=" * 70)
        try:
            cfg = {**cfg, "reasoning_effort": cfg["reasoning_effort"][0]}
            ok, weight = ensure_model_running(name, cfg, verbose=True)
            record["model_id"] = weight
            if not ok:
                raise RuntimeError("model failed to launch or pass readiness checks")
            models_info = http_json(f"{API_BASE_URL}/v1/models") or {}
            record["context_window"] = next(
                (item.get("max_model_len") for item in models_info.get("data", []) if item.get("id") == weight),
                record["context_window"],
            )

            diffusion = any("--diffusion-config" in str(value) for value in cfg.values())
            remote_result = f"/tmp/benchy-{stamp}-{name}.json"
            report, output = run_benchy(
                weight, remote_result, args.pp, args.tg, args.runs,
                tuple(args.concurrency), timeout=args.timeout,
                exact_tg=not diffusion, no_cache=not diffusion,
                extra_body="ignore_eos=true" if diffusion else None,
            )
            (raw_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (raw_dir / f"{name}.log").write_text(output, encoding="utf-8")
            if diffusion:
                rows = extract_effective_scaling(report, args.tg)
                record["metric"] = "effective_ttfr"
            else:
                rows = extract_scaling(report)
            missing = [c for c in args.concurrency if str(c) not in rows]
            if missing:
                log_path = (raw_dir / f"{name}.log").relative_to(REPO_ROOT)
                detail = (
                    "no TTFR samples for the effective-throughput fallback"
                    if diffusion
                    else "no observable decode throughput; the endpoint may emit tokens in one chunk or reject --exact-tg"
                )
                raise RuntimeError(f"{detail} at concurrency {missing} (see {log_path})")
            add_scaling_factors(rows)
            record["concurrency"] = rows
            record["status"] = "ok"
            record["raw_result"] = str((raw_dir / f"{name}.json").relative_to(REPO_ROOT))
            for level in args.concurrency:
                row = rows[str(level)]
                label = "effective" if diffusion else "combined"
                logger.info("c%d: %s %.2f t/s (%.2f req t/s, %.2fx)",
                            level, label, row["combined_decode_tps"],
                            row["per_request_decode_tps"], row["scaling_vs_c1"])
        except Exception as exc:
            record["error"] = str(exc)
            logger.error("FAILED %s: %s", name, exc)
        finally:
            stop_model()
        existing = next((i for i, m in enumerate(summary["models"]) if m["name"] == name), None)
        if existing is None:
            summary["models"].append(record)
        else:
            summary["models"][existing] = record

        SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        REPORT_FILE.write_text(markdown_report(summary), encoding="utf-8")
        plot_scaling(summary)

    ok_count = sum(1 for m in summary["models"] if m["status"] == "ok")
    logger.info("Wrote %s and %s (%d/%d models succeeded)", SUMMARY_FILE, REPORT_FILE, ok_count, len(summary["models"]))
    sys.exit(0 if ok_count == len(summary["models"]) else 1)


if __name__ == "__main__":
    main()
