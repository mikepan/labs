#!/usr/bin/env python3
"""
compare_runtime_sweep.py - Compare two runtime sweep result files.

Reads a baseline and a current runtime-sweep JSON, then writes a side-by-side
JSON, Markdown report, and chart so config changes (for example speculative
decoding token counts) can be evaluated per concurrency level.

Usage:
    python3 eval/compare_runtime_sweep.py --baseline-label MTP2 --current-label MTP3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.concurrency_sweep import MODEL_COLORS, MODEL_LABELS
from eval.config import REPO_ROOT
from eval.runtime_sweep import TEST_LABELS, TEST_ORDER

RESULTS_DIR = REPO_ROOT / "site" / "results"
DEFAULT_BASELINE = RESULTS_DIR / "runtime-sweep-baseline.json"
DEFAULT_CURRENT = RESULTS_DIR / "runtime-sweep.json"
DEFAULT_PREFIX = "runtime-sweep-comparison"


def load_models(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {model["name"]: model for model in data["models"]}


def level_time(line: dict[str, Any] | None) -> float | None:
    if not line or line.get("elapsed_sec") is None:
        return None
    return float(line["elapsed_sec"])


def level_tps(line: dict[str, Any] | None) -> float | None:
    if not line or not line.get("elapsed_sec"):
        return None
    if line.get("output_tps") is not None:
        return float(line["output_tps"])
    total = sum((record.get("tokens_out") or 0) for record in line.get("tests", {}).values())
    return total / line["elapsed_sec"] if total else None


def level_score(line: dict[str, Any] | None) -> float | None:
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


def pct_delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return (after - before) / before * 100


def build_comparison(
    baseline: dict[str, dict[str, Any]],
    current: dict[str, dict[str, Any]],
    levels: list[int],
) -> list[dict[str, Any]]:
    rows = []
    for name, current_model in current.items():
        baseline_model = baseline.get(name)
        if not baseline_model or not current_model.get("levels"):
            continue
        level_rows = {}
        for level in levels:
            base_line = baseline_model["levels"].get(str(level))
            cur_line = current_model["levels"].get(str(level))
            level_rows[str(level)] = {
                "baseline": {
                    "minutes": round(level_time(base_line) / 60, 1) if level_time(base_line) else None,
                    "tps": level_tps(base_line),
                    "score": level_score(base_line),
                    "tests": {
                        test: (base_line["tests"].get(test, {}).get("elapsed_sec") if base_line else None)
                        for test in TEST_ORDER
                    },
                },
                "current": {
                    "minutes": round(level_time(cur_line) / 60, 1) if level_time(cur_line) else None,
                    "tps": level_tps(cur_line),
                    "score": level_score(cur_line),
                    "tests": {
                        test: (cur_line["tests"].get(test, {}).get("elapsed_sec") if cur_line else None)
                        for test in TEST_ORDER
                    },
                },
            }
            level_rows[str(level)]["delta_pct"] = pct_delta(
                level_time(base_line), level_time(cur_line)
            )
        rows.append({
            "name": name,
            "effort": current_model.get("effort"),
            "levels": level_rows,
        })
    return rows


def plot_comparison(
    comparison: dict[str, Any],
    output: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = sorted(comparison["parameters"]["concurrency"])
    models = comparison["models"]
    if not models:
        return output

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    ax_time, ax_tps = axes

    for model in models:
        name = model["name"]
        color = MODEL_COLORS.get(name, "#6b7280")
        label = MODEL_LABELS.get(name, name)
        times_base = [
            model["levels"][str(level)]["baseline"]["minutes"] for level in levels
        ]
        times_cur = [
            model["levels"][str(level)]["current"]["minutes"] for level in levels
        ]
        tps_base = [
            model["levels"][str(level)]["baseline"]["tps"] for level in levels
        ]
        tps_cur = [
            model["levels"][str(level)]["current"]["tps"] for level in levels
        ]
        ax_time.plot(
            levels, times_base, color=color, linestyle="--", marker="o",
            markersize=6, linewidth=2, alpha=0.55, label=f"{label} — {comparison['baseline']['label']}",
        )
        ax_time.plot(
            levels, times_cur, color=color, linestyle="-", marker="o",
            markersize=6, linewidth=2.2, markeredgecolor="white", markeredgewidth=1.1,
            label=f"{label} — {comparison['current']['label']}",
        )
        ax_tps.plot(
            levels, tps_base, color=color, linestyle="--", marker="o",
            markersize=6, linewidth=2, alpha=0.55,
        )
        ax_tps.plot(
            levels, tps_cur, color=color, linestyle="-", marker="o",
            markersize=6, linewidth=2.2, markeredgecolor="white", markeredgewidth=1.1,
        )

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"c{level}" for level in levels])
        ax.minorticks_off()
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

    measured = [
        model["levels"][str(level)][key]["minutes"]
        for model in models
        for level in levels
        for key in ("baseline", "current")
        if model["levels"][str(level)][key]["minutes"]
    ]
    if measured and max(measured) / min(measured) > 5:
        ax_time.set_yscale("log")
    ax_time.set_ylabel("Minutes (log)" if ax_time.get_yscale() == "log" else "Minutes")
    ax_time.set_title("Total workload time", loc="left", fontweight="bold")
    ax_tps.set_ylabel("Aggregate output tok/s")
    ax_tps.set_ylim(bottom=0)
    ax_tps.set_title("Aggregate output throughput", loc="left", fontweight="bold")

    handles, labels = ax_time.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
        frameon=False, fontsize=10.5, title="Model · config", title_fontsize=10.5,
    )
    fig.suptitle(
        f"Runtime comparison — {comparison['baseline']['label']} vs {comparison['current']['label']}",
        fontsize=16, fontweight="bold", x=0.01, ha="left", y=1.03,
    )
    plt.tight_layout(rect=(0, 0, 0.86, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output


def _fmt(value: float | None, digits: int = 1, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def _fmt_delta(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def markdown_report(comparison: dict[str, Any], image_name: str) -> str:
    base = comparison["baseline"]
    cur = comparison["current"]
    levels = sorted(comparison["parameters"]["concurrency"])
    lines = [
        f"# Runtime Sweep Comparison — {base['label']} vs {cur['label']}",
        "",
        f"Generated {comparison['generated_at']}. Baseline: `{base['file']}`. "
        f"Current: `{cur['file']}`. Negative Δ means the current config is faster.",
        "",
        f"![{base['label']} vs {cur['label']}]({image_name})",
        "",
    ]
    for model in comparison["models"]:
        lines += [
            f"## {model['name']}",
            "",
            "| Level | "
            + f"{base['label']} min | {cur['label']} min | Δ time | "
            + f"{base['label']} tok/s | {cur['label']} tok/s | Δ tok/s | "
            + f"{base['label']} score | {cur['label']} score |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for level in levels:
            row = model["levels"][str(level)]
            b, c = row["baseline"], row["current"]
            tps_delta = pct_delta(b["tps"], c["tps"])
            lines.append(
                f"| c{level} | {_fmt(b['minutes'])} | {_fmt(c['minutes'])} | "
                f"{_fmt_delta(row['delta_pct'])} | {_fmt(b['tps'], 0)} | {_fmt(c['tps'], 0)} | "
                f"{_fmt_delta(tps_delta)} | {_fmt(b['score'] * 100 if b['score'] else None, 0, '%')} | "
                f"{_fmt(c['score'] * 100 if c['score'] else None, 0, '%')} |"
            )
        lines += [
            "",
            "### Per-test time (seconds)",
            "",
            "| Level | " + " | ".join(
                f"{TEST_LABELS[t]} {base['label']} | {TEST_LABELS[t]} {cur['label']}"
                for t in TEST_ORDER
            ) + " |",
            "|:--|" + " --:|" * (2 * len(TEST_ORDER)),
        ]
        for level in levels:
            row = model["levels"][str(level)]
            cells = []
            for test in TEST_ORDER:
                cells.append(_fmt(row["baseline"]["tests"][test], 0))
                cells.append(_fmt(row["current"]["tests"][test], 0))
            lines.append(f"| c{level} | {' | '.join(cells)} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two runtime sweep JSON files.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help=f"Baseline JSON (default: {DEFAULT_BASELINE})")
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT, help=f"Current JSON (default: {DEFAULT_CURRENT})")
    parser.add_argument("--model", default="all", help="Model name substring, comma list, or 'all' (default: all)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=None, help="Levels to compare (default: all baseline levels)")
    parser.add_argument("--baseline-label", default="baseline", help="Baseline config label (default: baseline)")
    parser.add_argument("--current-label", default="current", help="Current config label (default: current)")
    parser.add_argument("--out-prefix", default=DEFAULT_PREFIX, help=f"Output prefix in site/results (default: {DEFAULT_PREFIX})")
    args = parser.parse_args()

    baseline_models = load_models(args.baseline)
    current_models = load_models(args.current)
    baseline_data = json.loads(args.baseline.read_text(encoding="utf-8"))
    levels = sorted(args.concurrency) if args.concurrency else sorted(baseline_data["parameters"]["concurrency"])
    comparison = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline": {"label": args.baseline_label, "file": str(args.baseline)},
        "current": {"label": args.current_label, "file": str(args.current)},
        "parameters": {"concurrency": levels},
        "models": build_comparison(baseline_models, current_models, levels),
    }
    if args.model != "all":
        wanted = [part.strip().lower() for part in args.model.split(",") if part.strip()]
        comparison["models"] = [
            model for model in comparison["models"]
            if any(w in model["name"].lower() for w in wanted)
        ]
    if not comparison["models"]:
        print("No matching models found in both files.", file=sys.stderr)
        sys.exit(1)

    output_json = RESULTS_DIR / f"{args.out_prefix}.json"
    output_md = RESULTS_DIR / f"{args.out_prefix}.md"
    output_png = RESULTS_DIR / f"{args.out_prefix}.png"
    output_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(markdown_report(comparison, output_png.name), encoding="utf-8")
    plot_comparison(comparison, output_png)
    print(f"Wrote {output_json}, {output_md} and {output_png}")


if __name__ == "__main__":
    main()
