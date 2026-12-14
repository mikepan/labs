#!/usr/bin/env python3
"""
eval.test_analyzer - Cross-model evaluation matrix, defect detector, and timing analyzer.

Scans all full_trace.json files, constructs a compact step pass-rate and timing table,
and flags steps that fail universally across all models (defect candidates).

Usage:
    python3 eval/test_analyzer.py
"""

import json
from pathlib import Path

from eval.config import RESULTS_DIR


def main():
    traces = []
    for p in sorted(Path(RESULTS_DIR).glob("*/full_trace.json")):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
                d["_eval_id"] = p.parent.name
                traces.append(d)
        except Exception:
            pass

    if not traces:
        print(f"No evaluation traces found in {RESULTS_DIR}")
        return

    # 1. Numbered Model Legend
    models = []
    for idx, t in enumerate(traces, 1):
        eid = t.get("eval_id") or t["_eval_id"]
        mname = t.get("name") or t.get("model") or "unknown"
        models.append((f"M{idx}", eid, f"{mname} ({eid[:4]})", t))

    print("\nModels:")
    for code, _, lbl, _ in models:
        print(f"  [{code}] {lbl}")

    # 2. Extract step data & test/step durations
    steps_order = []
    seen_steps = set()
    matrix = {}
    test_durations: dict[str, list[float]] = {}
    step_durations: dict[tuple[str, int, str], list[float]] = {}

    for _, eid, _, t in models:
        for tname, tdata in t.get("tests", {}).items():
            tname_str = str(tname)
            samples = tdata.get("samples") or [tdata]
            for sample in samples:
                dur = sample.get("duration_seconds")
                if dur is not None:
                    test_durations.setdefault(tname_str, []).append(float(dur))

                for s in sample.get("steps", []):
                    sidx = s.get("step_index", 0)
                    sname = s.get("step_name") or f"Step {sidx+1}"
                    if tname_str == "tool-eval-bench":
                        # Scenario step names embed the model's run-specific outcome
                        # summary; collapse them to the stable TC id so every model
                        # shares one row.
                        sname = sname.split(":", 1)[0]
                    key = (tname_str, sidx, sname)
                    if key not in seen_steps:
                        seen_steps.add(key)
                        steps_order.append((key, (s.get("prompt") or "")[:50]))

                    sdur = s.get("duration_seconds")
                    if sdur is not None:
                        step_durations.setdefault(key, []).append(float(sdur))

                    earned = s.get("earned_score", 0)
                    max_s = s.get("max_score") or s.get("point") or 1
                    ev = s.get("evaluation") or {}
                    passed = ev.get("passed", earned == max_s and max_s > 0)
                    fails = [c.get("message", "") for c in ev.get("check_results", []) if not c.get("passed")]
                    observations = matrix.setdefault(key, {}).setdefault(eid, [])
                    observations.append((passed, earned, max_s, "; ".join(fails), sdur))

    # Collapse repeated samples: a step counts as passed only when every sample passed.
    for per_model in matrix.values():
        for eid, observations in per_model.items():
            fails = list(dict.fromkeys(f for obs in observations for f in [obs[3]] if f))
            durations = [obs[4] for obs in observations if obs[4] is not None]
            per_model[eid] = (
                all(obs[0] for obs in observations),
                sum(obs[1] for obs in observations) / len(observations),
                max(obs[2] for obs in observations),
                "; ".join(fails),
                sum(durations) / len(durations) if durations else None,
            )

    # 3. Print Compact Matrix Table with Step-by-Step Timing
    col_w, step_w, rate_w, time_w = 3, 30, 6, 7
    red, reset = "\033[31m", "\033[0m"
    hdrs = (
        [f"{'Step':<{step_w}}"]
        + [f"{code:^{col_w}}" for code, _, _, _ in models]
        + [f"{'Pass':^{rate_w}}", f"{'Avg':^{time_w}}", f"{'Max':^{time_w}}"]
    )
    sep = "-" * len(" ".join(hdrs))

    current_tname = None
    universal_fails = []

    for (tname, sidx, sname), prompt_snip in steps_order:
        if tname != current_tname:
            current_tname = tname
            print(f"\n[{tname}]")
            print(" ".join(hdrs))
            print(sep)

        row_res = matrix.get((tname, sidx, sname), {})
        models_with_data = [eid for _, eid, _, _ in models if eid in row_res]
        passed_n = sum(1 for eid in models_with_data if row_res[eid][0])
        total_n = len(models_with_data)
        rate_str = f"{passed_n}/{total_n}" if total_n else "--"

        # Calculate step timing
        durs = step_durations.get((tname, sidx, sname), [])
        if durs:
            step_avg_min = sum(durs) / len(durs) / 60.0
            time_str = f"{step_avg_min:.2f}m"
            step_max_min = max(durs) / 60.0
            max_time_str = f"{step_max_min:.2f}m"
        else:
            time_str = "--"
            max_time_str = "--"

        label = sname if len(sname) <= step_w else sname[: step_w - 1] + "…"
        cols = [f"{label:<{step_w}}"]
        for _, eid, _, _ in models:
            if eid not in row_res:
                cols.append(f"{'--':^{col_w}}")
            else:
                p, _, _, _, _ = row_res[eid]
                cell = "✓" if p else "✗"
                cols.append(f"{cell:^{col_w}}")
        cols.append(f"{rate_str:^{rate_w}}")
        cols.append(f"{time_str:^{time_w}}")
        cols.append(f"{max_time_str:^{time_w}}")

        is_fail = total_n > 0 and passed_n == 0
        tag = f" {red}◄ DEFECT (0%){reset}" if is_fail else ""
        line = " ".join(cols) + tag
        print(line.replace("✗", f"{red}✗{reset}"))

        if is_fail:
            universal_fails.append((tname, sname, prompt_snip, row_res))

    # 4. Universal Defect Diagnostics
    if universal_fails:
        print(f"\n🚨 {len(universal_fails)} UNIVERSALLY FAILING STEP(S):")
        for tname, sname, prompt_snip, row_res in universal_fails:
            print(f"\n  • [{tname}] {sname} (Prompt: \"{prompt_snip}...\")")
            for code, eid, lbl, _ in models:
                err = row_res.get(eid, (False, 0, 0, "", 0))[3]
                if err:
                    print(f"    - [{code}] {lbl}: {err}")

    print()


if __name__ == "__main__":
    main()
