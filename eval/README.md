# FiniBench: Agentic AI Velocity & Efficiency Benchmark

> **"Why does my self-hosted model feel so much dumber than official benchmarks suggest?"**

Official model cards boast about FP16 scores on single-turn quizzes. In practice, self-hosters run quantized models (FP8, NVFP4, INT4, Q2_XSS) inside multi-turn coding loops (**OpenCode**, **Pi**, **FreeHand**).

Single-turn metrics fail to predict agentic success. Under the weight of sequential tool calls, compiler errors, and expanding context, lower-precision weights often derail completely. A 4-bit quant behaves nothing like its 16-bit original.

**FiniBench** benchmarks the real-world triad:

**`Model × Quantization × Agent Harness`**

Instead of vanity tokens-per-second, we measure **verified work delivered**:
- **Task Speed (`tasks/hr`)**: Verified multi-turn problems solved per hour.
- **Intelligence Density (`tasks/GB`)**: Work delivered per gigabyte of VRAM.
- **Pass Rate**: Percentage of multi-step tasks completed end-to-end.

---

## 🏗️ How It Works

```
┌──────────────────────────────────────────────────────────────┐
│                       Local Host (Mac)                       │
│  ┌──────────────────┐           ┌─────────────────────────┐  │
│  │   Orchestrator   │   stdin   │   Docker Sandbox (sbx)  │  │
│  │ (eval / harness) │──────────>│   - Ephemeral workspace │  │
│  │                  │  RAM-only │   - Agent CLI (Pi/OC/FH)│  │
│  └──────────────────┘ assertions└─────────────────────────┘  │
└──────────────────────────────────────────────│───────────────┘
                                               │ HTTP / Port 8000
                                               ▼
                                ┌──────────────────────────────┐
                                │   Remote vLLM Host (spark)   │
                                └──────────────────────────────┘
```

### 1. Zero-Contamination Sandboxing
- **No Host Mounts**: Sandboxes boot with an empty, ephemeral directory. The repo is never mounted.
- **RAM-Only Assertions**: Validators and ground truths are piped into Python RAM via `stdin`—never written to container disk, preventing cheating.
- **Asset Streaming**: Fixtures and starter files stream directly over `stdin` into `/tmp/eval_<test_id>`.
- **Network Isolation**: Blocks general internet access; only permits traffic to the LLM backend.
- **Unprivileged Agent**: The harness runs as `agent` with no sudo, no Docker socket, `CAP_NET_ADMIN`/`CAP_SYS_ADMIN`/`CAP_SYS_PTRACE` dropped, and root-owned read-only harness binaries.

### 2. Evaluation Battery
1. **Multi-Step Workflows (`test0`–`test4`)**: Multilingual writing and HTML presentations, CSV data analytics, Android/Kotlin code changes, normal-map format classification, and chess move generation.
2. **Trivia QA (`trivia`)**: 200 questions from three private quiz sets, measuring breadth of knowledge, instruction-following, and consistency.
3. **SimpleBench (`simplebench`)**: The official 10-question public set, using SimpleBench's own system prompt and strict `Final Answer: X` scoring.
4. **Structured Tool Calling (`tool-eval-bench`)**: Tests tool-calling decisions and schema accuracy across diverse scenarios.
5. **Blender MCP (`blender`)**: Builds a blockout scene through the Blender MCP tools in the shared sandbox; validates geometry, camera, light, EEVEE render, and per-object visibility.
6. **Blender Shader (`blender_shader`)**: Converts the linked classroom scene from legacy Blender 2.79 shaders to Principled BSDF across the main file and all 11 asset libraries, preserving geometry, links, textures, and the original look.
7. **Advent of Code (`AoC`)**: 21 verbatim part-one puzzles from the 2025 and 2026 events. Each day runs in a fresh workspace and fresh agent session with only its own input. Inputs are generated locally (AoC inputs are personal), answers are compared by digest, and the suite is rebuilt with `uv run python eval/tools/build_advent.py`.
8. **AoC-Alt (`test5-alt`)**: 21 original rewordings with altered mechanics for comparison against `test5`. Built with `uv run python eval/tools/build_advent_alt.py`; answers are compared by digest the same way.

---

## 🚀 Setup

Requires [uv](https://docs.astral.sh/uv/) (Python 3.14 managed automatically):

```bash
uv sync
```

### Sandbox harnesses
The base template installs Pi, OpenCode, FreeHand, Blender 5.3, and the Blender
MCP bridge. After changing `eval/harnesses.json` or `eval/blender/install.sh`,
rebuild it once:

```bash
uv run create-harness
```

FreeHand is installed from PyPI into `/opt/freehand/venv` and runs as the same
unprivileged `agent` user. Its sessions use the resolved model context window,
the shared 65,536-token output cap, the same reasoning controls, compaction
and tool timeout as the other harnesses. The benchmark workspace is marked
trusted, so FreeHand loads project `AGENTS.md`/skills the way Pi and OpenCode
do.

#### Cross-harness parity

The three agent drivers normalize benchmark-facing settings so harness defaults
do not change the result:

- **Model limits:** all three use the resolved model context window and a 65,536-token output cap. When the model supports it and the endpoint is not OpenRouter, they inject a 32,768-token thinking budget.
- **Reasoning:** the model config's reasoning effort is passed to all three (`off` becomes `none`; `on` is omitted). Pi's native chat-template fields remain in addition to the shared top-level field.
- **Compaction:** enabled for all three at 50% of the resolved context window, retaining 20,000 recent tokens.
- **Timeouts:** 3,600 s per step, 200 s idle timeout when no model request or tool is active (abort; no idle nudge), and 600 s per tool execution.
- **Tool output:** Pi and OpenCode use their built-in 50 KiB / 2,000-line cap. FreeHand is set to 51,200 characters; it has no line-count cap.
- **Trace output:** all three emit the same normalized event types, the same tool-call keys, and compaction entries with `timestamp`, `reason`, `summary`, and `details`. Token totals are cumulative harness usage, with reasoning included in `tokens_out`.

Overrides of provided defaults:

- **Pi:** `maxTokens` 16,384 -> 65,536; context window -> resolved model window; compaction reserve 16,384 -> 50% of the window (keep 20,000 is the Pi default); `compat.supportsDeveloperRole`, `supportsReasoningEffort`, `thinkingFormat: chat-template`, and `chatTemplateKwargs` are set for vLLM; `compat.supportsStrictMode` is disabled for non-vLLM local backends; `samplingParams` adds the shared top-level reasoning field and thinking budget.
- **FreeHand:** `max_output_tokens` unset -> 65,536; context window -> resolved model window; `bash_timeout_s` 120 -> 600; compaction disabled -> enabled with 50% reserve and 20,000 retained tokens; `tool_output_max_chars` 40,000 -> 51,200; `reasoning_effort` is forced empty and the shared reasoning fields are supplied through `request_extra`.
- **OpenCode:** model limit context/output -> resolved context and 65,536; compaction buffer/keep set explicitly; `share` disabled, permissions allow-all, and agent `build`; the v2 provider config is explicit. `OPENCODE_DISABLE_MODELS_FETCH` and `OPENCODE_DISABLE_AUTOUPDATE` prevent network attempts in the isolated sandbox.

Provider-level HTTP retry and stream timeout defaults are left at each harness's provided defaults.

---

## 💻 Running Benchmarks

### 1. End-to-End (`eval`)
Handles remote model startup, readiness checks, sandbox creation, test execution, and teardown:

```bash
# Run all configured models
uv run eval

# Target a specific model, harness, or test
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness "opencode cli" --test test0
```

### 2. Standalone Model Server (`model`)
Manage remote vLLM containers independently:

```bash
# Launch model and wait for readiness probe
uv run model --model Qwen3.6-35B-A3B-NVFP4

# Stream startup logs / stop container
uv run model --model Qwen3.6-35B-A3B-NVFP4 --v
uv run model --stop
```

### 3. Direct Sandbox Runner (`harness`)
Run tests against an existing, active LLM endpoint:

```bash
uv run harness --model Qwen3.6-35B-A3B-NVFP4 --test test0
uv run harness --model Qwen3.6-35B-A3B-NVFP4 --test all --harness all
```

### Incremental runs, appends, and replaces
Every invocation runs each selected test exactly once and writes its own evaluation record
and `full_trace.json`. There is no `--repeats` flag: to sample model nondeterminism, run the
same command again. Each run is a separate record with its own trace. The dashboard's
**Average** mode averages runs of the same model + harness and its hover card links each
individual trace; the **All** toggle plots each run separately.

```bash
# A complete evaluation
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness pi

# A second independent sample (new record, new trace); the dashboard averages the two
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness pi
```

**Append a newly added test** without rerunning the suite. `--append` targets the newest
record for the same model + harness, or the record named by `--eval-id`:

```bash
# Run only the new test and merge it into the current record
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness pi --test new_test --append

# Append to a specific evaluation
uv run harness --model Qwen3.6-35B-A3B-NVFP4 --harness pi --test new_test \
  --eval-id 0c0a25a9-3c76-4cfa-8ef2-10b6cee79640
```

The merge is complete: `full_trace.json` gains the new test's per-step trace and artifacts,
and intelligence, task speed, wall time, token counts, and intelligence density are
recomputed from the full test set. Every append is recorded under `runs`, so total time and
cost remain auditable. `--append` refuses to add a test the record already contains.

**Replace an existing test** — for example after changing a grader. The test must already
exist in the target record; use `--append` for new tests:

```bash
# Rerun one test and replace its trace + score in the newest matching evaluation
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness pi --test test0 --replace

# Target a specific evaluation
uv run harness --model Qwen3.6-35B-A3B-NVFP4 --harness pi --test test0 \
  --eval-id 0c0a25a9-3c76-4cfa-8ef2-10b6cee79640 --replace

# Re-run and overwrite every test in the record
uv run eval --model Qwen3.6-35B-A3B-NVFP4 --harness pi --test all --replace
```

`--replace` reruns the test end-to-end (agent + grader), not a pure regrade of the old
artifacts, then swaps its per-step trace and artifacts and recomputes every aggregate. The
replacement invocation is appended to `runs` with a `replaced_tests` marker, so the run-level
audit history survives even though the old test trace is overwritten. The replacement's wall
time and cost are added to the record's totals. `--append` and `--replace` are mutually
exclusive, and `--eval-id` requires one of them.

A test result carries one sample (the `samples` array has a single entry); a normal
invocation writes one trace per test.

**Rolling out a new test across existing runs**

1. Add the test with `--append` to each complete run you want to update.
2. Until a run receives the new test, it is partial under the [suite coverage](#suite-coverage)
   rule and is excluded from the ranked dashboard; the coverage banner lists it with its
   missing tests and a trace link.
3. `--append` and `--replace` target only the newest matching record by default. If a model
   + harness has several runs, use `--eval-id` for each one. Runs left untouched keep their
   old test set/results, so update each run whose numbers should change.

### Suite coverage
The dashboard treats the union of test names present in the dataset as the current suite. A
run is only ranked when it contains every test in that suite. Until then it appears in the
coverage banner with its missing tests and a link to its trace, and is excluded from the
charts and leaderboard. That keeps intelligence, task speed, and density comparable while a
new test is rolled out model by model: a run that has only completed the easy tests cannot
outrank one that has completed the full suite. Once every run has the missing test, the
expanded suite is ranked normally.

### Artifact storage
Extracted artifacts are content-hash deduplicated against the test's fixture directory.
Files byte-identical to a fixture — for example the 50 normal-map inputs and their classified
copies in `game_dev` — are replaced with relative symlinks to the fixture file. They still
appear as normal files (`cat`, `file`, image viewers, `cp` all follow them), but consume only
the link inode. Generated or modified files are kept as real files, so the artifact tree
still shows exactly what the agent produced, including the `ogl/`/`d3d/` classification.

Symlinks are relative to the artifact file, so they survive moving the repository, but they
depend on the fixture still existing at that path. Editing an artifact that is a symlink
edits the fixture — treat artifact directories as read-only. `find -type f` does not list
symlinks; use `find -L` (or `rsync -L` / `tar -h`) when materializing a copy outside the
repo.

Existing result directories can be converted with:

```bash
uv run python -m eval.artifacts --results-dir site/results --dry-run
uv run python -m eval.artifacts --results-dir site/results
```

That also migrates and removes any `_manifest.json` written by the earlier manifest-based
version. Future runs link automatically after artifact extraction.

### Blender MCP (`blender`)
Blender 5.3 ARM64 and the Blender Lab MCP add-on are part of the shared
`eval-base-harness:latest` sandbox. Rebuild it with `uv run create-harness` when
the Blender install changes. Per-eval sandboxes are created from that template,
so Blender is never downloaded during an eval. Run the benchmark through the
normal pipeline:

```bash
uv run eval --model Qwen3.8-27B-NVFP4 --test blender --harness opencode
```

The model builds the blockout scene through MCP tools. Verification runs after the model loop and checks geometry, camera, light, EEVEE output, and object visibility with 34 per-check points (partial credit). EEVEE uses software rendering because the `sbx` VM has no GPU passthrough.

### Blender Shader (`blender_shader`)
The classroom project is staged from `eval/data/classroom/` (local, git-ignored). Populate it once from the asset pack:

```bash
rsync -a --exclude='.DS_Store' ~/Downloads/classroom/ eval/data/classroom/
```

This is an **agentic** test: it runs through the same Pi / OpenCode / FreeHand harnesses as the other agent tests, in the shared `eval-base-harness:latest` sandbox. The agent receives the classroom project at `classroom/classroom.blend` inside its workspace. Blender 5.3, the shell tools, and the Blender MCP tools are available; the MCP bridge is started by the test setup and the harness is configured with the `blender` MCP server. The hidden verifier and reference image are uploaded only after the agent turn.

The agent must convert every material in the main file and in all 11 linked assets to Principled BSDF without appending, localizing, or replacing linked data, then save every edited file:

```bash
uv run eval --model Qwen3.8-27B-NVFP4 --test blender_shader --harness pi
```

The same test also runs through OpenCode and FreeHand. It uses the shared
template; rebuild it after changing `eval/harnesses.json` or
`eval/blender/install.sh`:

```bash
uv run create-harness
```

Verification checks the evaluated polygon count (`308,289`), object and collection-instance counts, the 11 library paths, linked datablock counts, texture resolution, and every material in every file (one Principled BSDF, no legacy Diffuse/Glossy/Glass/Emission/Transparent/Translucent/Mix Shader nodes). It then forces a CPU Cycles render at 1280×720 (the original 16:9 aspect ratio), 32 samples, with denoising on and compositing off, and compares the result against `eval/blender/shader_reference.png`. The reference is rendered from the **original** scene, so the comparison is the true visual delta of the conversion.

Scoring is 10 points, split evenly:

- **5 visual points.** The score is the lesser of an RMSE credit (full at ≤ `0.07`, zero at ≥ `0.20`) and an 8×8-block luminance SSIM credit (full at ≥ `0.95`, zero at ≤ `0.80`). The SSIM guard catches localized appearance changes such as lost metal reflections even when global RMSE is low. Visual credit is withheld until the structural conversion checks pass, so an untouched scene cannot collect the visual half.
- **5 structural points.** 3.4 points for material/file conversion (main materials including their local shader node groups, and each of the 11 linked assets) and 1.6 points for link/scene/texture integrity. Redundant aggregate checks and grader-side render sanity are not scored separately.

An untouched scene therefore scores only the integrity points — currently `1.6/10` — not the conversion or visual half.

The final render, the reference render, the verifier report, and every saved `.blend` file are copied to `site/results/<eval_id>/artifacts/blender_shader/sample-1/`, along with the rest of the agent workspace. Fixture-identical classroom assets are symlinked back to `eval/data/classroom` by the artifact deduper.

Rebuild the reference from the unmodified classroom scene with:

```bash
blender --background --factory-startup eval/data/classroom/classroom.blend   --python eval/blender/build_shader_reference.py -- eval/blender/shader_reference.png
```

### 4. Concurrency Scaling (`concurrency-sweep`)
Launches every enabled vLLM model and measures combined decode throughput with
[llama-benchy](https://github.com/eugr/llama-benchy) at concurrency 1–4
(pp=2048, tg=256, 3 runs):

```bash
# Sweep all enabled vLLM models
uv run concurrency-sweep

# Re-measure one model
uv run concurrency-sweep --model Qwen3.6-35B-A3B-NVFP4 --runs 5
```

Results are merged into `site/results/concurrency-scaling.json` with a readable
summary in `site/results/concurrency-scaling.md`. Raw llama-benchy reports and
logs are kept under `eval/runs/concurrency-sweep/`.

`diffusiongemma` emits its whole response in one chunk, so llama-benchy cannot
measure an inter-token decode interval. The sweep instead runs it without
`--exact-tg`, with `ignore_eos=true` and a warm prefix cache, and reports
effective throughput (`concurrency × tg / slowest TTFR`). This needs
llama-benchy's prompt-reuse support.

### 5. Direct-Benchmark Runtime Sweep
Times the full non-harness workload (trivia → simplebench → tool-eval-bench) at
c16, c8, c4, c2 and c1. Each enabled vLLM model is launched once and swept
through every level before the next model starts:

```bash
# Sweep all enabled vLLM models
uv run runtime-sweep

# Re-run or resume one model
uv run runtime-sweep --model Qwen3.8-Flash-Next-FP4-Local --resume
```

Results are checkpointed to `site/results/runtime-sweep.json` after every
level, with a chart in `runtime-sweep.png` and a report in
`runtime-sweep.md`. Raw per-test results are kept under
`eval/runs/runtime-sweep/`.

To compare against an accepted reference, keep its sweep JSON at
`site/results/runtime-sweep-baseline.json` or pass `--baseline`. The command
below reads that default path.

```bash
# Compare the latest run against the reference baseline
uv run runtime-compare --model Qwen3.8-Flash-Next-FP4-Local \
  --baseline-label MTP2 --current-label MTP3
```

This writes `runtime-sweep-comparison.{json,md,png}` with per-level time,
throughput, score, and per-test deltas.

### 6. Standalone Tool & Trivia Benchmarks
```bash
uv run trivia
uv run simplebench --limit 3
uv run benchmark --model Qwen3.8-27B-NVFP4-low --runs 2
```

`benchmark` also has a concurrency sweep over a sixteen-prompt Kotlin matrix:
four sources (the Android camera app plus algorithms, coroutines, and Compose
fixtures) each paired with `describe`, `refactor`, `tests`, and `translate`
instructions. Every level covers the whole matrix, but each concurrent slot
gets a distinct prompt; at `c16` one batch is the entire prompt set instead of
sixteen copies of the same prefix. The reported throughput is the combined
decode rate across every batch at that level.

```bash
uv run benchmark --model Qwen3.8-27B-NVFP4-low --reasoning low --no-speculative \
  --concurrency 1 4 16 --runs 2 --context-pressure 0 \
  --json-output /tmp/code-c16.json
```

Limit the matrix with `--prompt`, for example
`--prompt camera-refactor algorithms-tests`.

### 7. Prose vs Code Workload Scaling
Launches a model without speculative decoding and runs the Kotlin prompt
benchmark at c1, c2, c4, c8, c16 and c32 twice: once for prose `describe` prompts and
once for code `refactor`/`tests`/`translate` prompts. The two direct runs share
one chart:

```bash
python3 blog/scripts/workload_compare.py --model Qwen3.8-27B-NVFP4-low
```

This writes `blog/results/workload-scaling.{json,md,png}`. Render the square
dark-mode summary card from the same JSON with:

```bash
python3 blog/scripts/workload_card.py
```

It writes `blog/workload-scaling-card.{html,png}` (1600×1600).

### 8. MTP Draft-Token Scaling
Runs the mixed 16-prompt Kotlin workload at each concurrency level for MTP
draft-token counts 1, 2 and 3, then renders the shared card against the no-MTP
baseline:

```bash
python3 blog/scripts/mtp_sweep.py --mtp 1 2 3
python3 blog/scripts/workload_card.py --summary blog/results/mtp-scaling.json \
  --html blog/mtp-scaling-card.html \
  --png blog/mtp-scaling-card.png
```

### OpenRouter Models
Remote models use a host-side gateway: the API key stays on the host, while the
sandbox only reaches the gateway over the LAN. OpenRouter models run with the
same concurrency as local ones: `pi`, `opencode cli` and `freehand` run in
parallel, each with four test workers in separate sandboxes (12 test sandboxes
total); direct benchmarks run 16 concurrent questions unless `--sequential` is
passed.

```bash
export OPENROUTER_API_KEY='sk-or-v1-...'

# Direct benchmark smoke test
uv run harness --model DeepSeek-V4.1-Flash-1017 --test simplebench --harness pi


# Full evaluation (all harnesses, all tests)
uv run eval --model DeepSeek-V4.1-Flash-1017
```

Each OpenRouter evaluation records `cost_usd`, the sum of OpenRouter's
`usage.cost` across every request in the run.

### 9. Live Reasoning Matrix
```bash
# Fast suite: normal invocation never runs the live model matrix
uv run test

# Verify thinking effort on the currently served model (2 prompts x 5 samples each)
uv run test full

# Launch every enabled model and verify it across all harnesses
uv run test full --models all --samples 5
```

### 10. Results & Web Dashboard
```bash
# Spot failure patterns across runs
uv run test-analyzer

# View interactive leaderboard at http://localhost:8080
python3 -m http.server 8080 --directory site
```

---

## ⚡ Techniques & Key Features

- **In-Memory RAM Assertions**: Zero-disk footprint prevents agent inspection or solution leakage.
- **Dynamic Asset Streaming**: Injects files on-the-fly without host volume mounts.
- **Strict Network Guards**: Preflight checks enforce firewall isolation from public internet.
- **Degenerate Output Guard**: Sandbox-side stream monitors abort models that fall into tight repetition loops (repeated punctuation, lines, or short patterns).
- **Pluggable Drivers**: `HarnessDriver` unifies CLI, RPC and embedded agents (OpenCode, Pi, FreeHand) into standard `TurnData`.
- **Lifecycle Automation**: Automated vLLM deployment, `/v1/models` probing, and `--keep-alive` support.
- **Sleep Prevention**: Engages `caffeinate` to protect long overnight runs from macOS sleep.
- **Defect Analysis**: `test-analyzer` flags 0% pass bottlenecks and model-specific failure modes.
- **Parallel Execution**: Ephemeral sandboxes allow concurrent runs with zero disk or lock collisions.
- **Instant Dashboard Sync**: Atomic updates to `benchmark-data.json` feed real-time charts and rankings.
