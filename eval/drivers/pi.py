"""
eval.drivers.pi - Pi Coding Agent harness driver.

Implements HarnessDriver for the Pi agent (https://pi.dev/docs/latest/rpc),
handling configuration, session management, prompt execution via RPC,
and normalized trace conversion.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any

from eval.common import (
    REPETITION_GUARD_SOURCE,
    build_stuck_nudge,
    setup_logger,
    load_models,
)
from eval.results import resolve_model_info
from eval.config import (
    DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_STEP_TIMEOUT_MINUTES,
    DEFAULT_NUDGE_REPEAT_THRESHOLD,
    DEFAULT_THINKING_TOKEN_BUDGET,
    DEFAULT_PI_PORT,
    compaction_reserve_tokens,
)
from eval.drivers import HarnessDriver, register_driver
from eval.drivers.proxy import start_reasoning_proxy
from eval.sandbox import SandboxClient, agent_exec
from eval.trace import ToolCallEvent, TurnData

__all__ = ["PiDriver"]

logger = setup_logger("driver.pi")


@register_driver("pi")
class PiDriver(HarnessDriver):
    """Driver for Pi coding agent harness (https://pi.dev/docs/latest/rpc)."""

    def __init__(self, port: int = DEFAULT_PI_PORT, provider_id: str = "vllm-local"):
        self.port = port
        self.provider_id = provider_id
        self._log_path = "/home/agent/.local/state/pi_server.log"
        self._server_script_path = "/home/agent/.local/bin/.pi_bridge.py"

    # ----- HarnessDriver interface -----

    def start(
        self,
        sandbox: SandboxClient,
        workspace: str,
        model_name: str,
        llm_base_url: str,
        reasoning_effort: str | None = None,
        provider: str = "vllm",
        mcp_servers: dict[str, Any] | None = None,
    ) -> str:
        """Configure Pi and start the Pi RPC bridge server inside the sandbox."""
        self.provider_id = "openrouter" if provider == "openrouter" else "vllm-local"
        active_model, max_context = resolve_model_info(llm_base_url, fallback_name=model_name)

        logger.info(
            "Configured Pi with API model ID: '%s' (config alias: '%s', context: %d, reasoning_effort: '%s')",
            active_model, model_name, max_context, reasoning_effort,
        )

        supports_budget = (load_models().get(model_name) or {}).get("supports-thinking-budget", True)
        thinking_budget = DEFAULT_THINKING_TOKEN_BUDGET if supports_budget else None
        if provider == "openrouter":
            target_llm_url = f"{llm_base_url.rstrip('/')}/v1"
        else:
            target_llm_url = start_reasoning_proxy(
                sandbox,
                llm_base_url=llm_base_url,
                reasoning_effort="",
                thinking_token_budget=thinking_budget,
            )

        # Write ~/.pi/agent configs (models.json, settings.json, trust.json)
        self._write_config(
            sandbox,
            active_model,
            model_name,
            target_llm_url,
            max_context=max_context,
            reasoning_effort=reasoning_effort,
            mcp_servers=mcp_servers,
        )

        # Start bridge server
        self._start_server(sandbox, workspace, active_model, reasoning_effort=reasoning_effort)

        return active_model


    def create_session(self, sandbox: SandboxClient) -> str:
        """Create a new Pi session via the bridge server."""
        data = sandbox.api_request(self.port, "/session", method="POST", data={})
        session_id = data.get("id", "")
        if not session_id:
            raise RuntimeError("Failed to create Pi session: missing id in response")
        logger.info("Pi session created: %s", session_id)
        return session_id

    def abort(self, sandbox: SandboxClient, session_id: str) -> None:
        """Abort the session's in-flight turn."""
        sandbox.api_request(self.port, f"/session/{session_id}/abort", method="POST", data={}, timeout=5)

    def send_prompt(
        self,
        sandbox: SandboxClient,
        session_id: str,
        prompt: str,
        model_name: str,
        timeout: int = int(DEFAULT_MAX_STEP_TIMEOUT_MINUTES * 60),
        idle_timeout: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
        reasoning_effort: str | None = None,
        allow_nudge: bool = True,
        tool_timeout: int = DEFAULT_TOOL_TIMEOUT_SECONDS,
        allow_idle_nudge: bool = True,
    ) -> TurnData:
        """Send prompt to Pi, wait for completion, return normalized TurnData."""
        step_start_iso = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps({
            "prompt": prompt,
            "timeout": timeout,
            "idle_timeout": idle_timeout,
            "tool_timeout": tool_timeout,
            "allow_idle_nudge": allow_idle_nudge,
        })
        script = f"""import urllib.request, urllib.error, socket, json, sys
payload = sys.stdin.read().encode('utf-8')
req = urllib.request.Request(
    'http://127.0.0.1:{self.port}/session/{session_id}/message',
    data=payload,
    headers={{'Content-Type': 'application/json'}}
)
try:
    res = urllib.request.urlopen(req, timeout={timeout + 30})
    print("__JSON_START__" + res.read().decode('utf-8') + "__JSON_END__")
except (TimeoutError, socket.timeout):
    print(f"TIMEOUT:Step timed out after {timeout}s", file=sys.stderr)
    sys.exit(1)
except urllib.error.HTTPError as e:
    err_body = e.read().decode('utf-8', errors='replace')
    if e.code == 504:
        print(f"TIMEOUT:{{err_body}}", file=sys.stderr)
    else:
        print(f"HTTP_ERROR:{{e.code}}:{{err_body}}", file=sys.stderr)
    sys.exit(1)
except urllib.error.URLError as e:
    if isinstance(e.reason, (TimeoutError, socket.timeout)) or "timed out" in str(e).lower():
        print(f"TIMEOUT:Step timed out after {timeout}s", file=sys.stderr)
    else:
        print(f"ERROR:{{e}}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"ERROR:{{e}}", file=sys.stderr)
    sys.exit(1)
"""
        response_data = sandbox.exec_python_json(script, stdin=payload_json, label="Pi message")
        turn_dict = response_data.get("turn", response_data)
        turn = self._turn_dict_to_turndata(turn_dict, step_start_iso)

        idle_nudge = turn_dict.get("idle_nudge") if isinstance(turn_dict, dict) else None
        if allow_idle_nudge and idle_nudge:
            nudge = "hello?? continue the previous instruction"
            logger.warning("Model idle for %ss; nudging agent: %s", idle_timeout, nudge)
            turn.events.append({
                "type": "user",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "content": nudge,
            })
            nudge_turn = self.send_prompt(
                sandbox,
                session_id,
                nudge,
                model_name,
                timeout=timeout,
                idle_timeout=idle_timeout,
                reasoning_effort=reasoning_effort,
                allow_nudge=allow_nudge,
                tool_timeout=tool_timeout,
                allow_idle_nudge=False,
            )
            turn.merge(nudge_turn)

        intervention = turn_dict.get("intervention") if isinstance(turn_dict, dict) else None
        if allow_nudge and intervention:
            nudge = build_stuck_nudge(
                intervention.get("tool", "tool"),
                intervention.get("input", ""),
                intervention.get("output", ""),
            )
            logger.warning("Repeated tool result detected; nudging agent: %s", nudge)
            turn.events.append({
                "type": "user",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "content": nudge,
            })
            try:
                nudge_turn = self.send_prompt(
                    sandbox,
                    session_id,
                    nudge,
                    model_name,
                    timeout=timeout,
                    idle_timeout=idle_timeout,
                    reasoning_effort=reasoning_effort,
                    allow_nudge=False,
                )
            except Exception as e:
                logger.warning("Nudge prompt failed: %s", e)
            else:
                turn.merge(nudge_turn)

        return turn

    def get_session_info(self, sandbox: SandboxClient, session_id: str) -> dict[str, Any]:
        """Retrieve session metadata from Pi."""
        try:
            return sandbox.api_request(self.port, f"/session/{session_id}")
        except Exception:
            return {}

    def get_all_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve full message history from the session."""
        try:
            res = sandbox.api_request(self.port, f"/session/{session_id}/messages")
            return res if isinstance(res, list) else []
        except Exception:
            return []

    def get_server_log(self, sandbox: SandboxClient) -> str:
        """Retrieve Pi bridge server and agent logs."""
        return sandbox.read_file(self._log_path)

    @property
    def server_log_filename(self) -> str:
        return "pi_server.log"

    # ----- Internal helpers -----

    def _write_config(
        self,
        sandbox: SandboxClient,
        active_model: str,
        config_alias: str,
        llm_base_url: str,
        max_context: int = DEFAULT_CONTEXT_WINDOW,
        reasoning_effort: str | None = None,
        mcp_servers: dict[str, Any] | None = None,
    ) -> None:
        """Write ~/.pi/agent/models.json, settings.json, and trust.json inside sandbox."""
        effort = (reasoning_effort or "").strip().lower()
        is_boolean_thinking = effort in ("on", "off")

        model_entry: dict[str, Any] = {
            "id": active_model,
            "name": config_alias or active_model,
            "reasoning": True,
            "maxTokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "contextWindow": max_context,
        }
        if not is_boolean_thinking:
            # Pi drops unlisted levels; xhigh must be mapped explicitly.
            model_entry["thinkingLevelMap"] = {"xhigh": "xhigh"}

        launch_cfg = (load_models().get(config_alias) or {}).get("model-arg", "")
        # vLLM supports strict tool schemas; llama.cpp/ninfer backends do not.
        is_non_vllm = bool(launch_cfg) and not launch_cfg.lstrip().startswith("vllm")

        compat: dict[str, Any] = {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            **({"supportsStrictMode": False} if is_non_vllm else {}),
            "thinkingFormat": "chat-template",
        }
        if is_boolean_thinking:
            compat["chatTemplateKwargs"] = {"enable_thinking": {"$var": "thinking.enabled"}}
        else:
            compat["chatTemplateKwargs"] = {
                "reasoning_effort": {"$var": "thinking.effort"},
                "reasoning_strength": {"$var": "thinking.effort"},
            }

        models_list = [model_entry]

        models_data = {
            "providers": {
                self.provider_id: {
                    "baseUrl": llm_base_url,
                    "api": "openai-completions",
                    "apiKey": "dummy",
                    "compat": compat,
                    "models": models_list,
                }
            }
        }

        compaction_reserve = compaction_reserve_tokens(max_context)
        logger.info(
            "Pi compaction: %d tokens reserved, triggers at %d / %d tokens",
            compaction_reserve, max_context - compaction_reserve, max_context,
        )
        settings_data = {
            "defaultProjectTrust": "always",
            "quiet": False,
            "compaction": {
                "enabled": True,
                "reserveTokens": compaction_reserve,
                "keepRecentTokens": DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
            },
        }

        # Pi's trust store maps project paths to true/false decisions.
        trust_data = {
            "/": True
        }

        models_json = json.dumps(models_data, indent=2)
        settings_json = json.dumps(settings_data, indent=2)
        trust_json = json.dumps(trust_data, indent=2)

        setup_cmd = f"""
mkdir -p ~/.pi/agent
cat << 'EOF' > ~/.pi/agent/models.json
{models_json}
EOF
cat << 'EOF' > ~/.pi/agent/settings.json
{settings_json}
EOF
cat << 'EOF' > ~/.pi/agent/trust.json
{trust_json}
EOF
"""
        if mcp_servers:
            mcp_json = json.dumps({"mcpServers": mcp_servers}, indent=2)
            setup_cmd += f"""cat << 'EOF' > ~/.pi/agent/mcp.json
{mcp_json}
EOF
"""
        else:
            setup_cmd += "rm -f ~/.pi/agent/mcp.json\n"
        sandbox.exec(setup_cmd)

    def _get_server_script(self, active_model: str, reasoning_effort: str | None = None) -> str:
        """Generate the standalone Python bridge HTTP server script to run inside sandbox."""
        effort_str = (reasoning_effort or "").strip()
        return f'''#!/usr/bin/env python3
import http.server
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

PORT = {self.port}
PROVIDER = "{self.provider_id}"
DEFAULT_MODEL = "{active_model}"
REASONING_EFFORT = "{effort_str}"

{REPETITION_GUARD_SOURCE}

sessions = {{}}
sessions_lock = threading.Lock()


class PiSession:
    def __init__(self, session_id, cwd):
        self.session_id = session_id
        self.cwd = cwd if os.path.exists(cwd) else os.path.expanduser("~")
        self.lock = threading.Lock()
        self.messages = []
        self.turns = []
        self.proc = None
        self._start_process()

    def _start_process(self):
        if self.proc:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
            self.proc = None

        env = dict(os.environ)
        path = env.get("PATH", "")
        home = os.path.expanduser("~")
        extra_paths = [
            "/usr/local/share/npm-global/bin",
            f"{{home}}/.npm-global/bin",
            f"{{home}}/.pi/agent/bin",
            f"{{home}}/.pi/bin",
            f"{{home}}/.local/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ]
        env["PATH"] = ":".join(extra_paths + [path])

        cmd = [
            "pi",
            "--mode", "rpc",
            "--no-session",
            "--provider", PROVIDER,
            "--model", DEFAULT_MODEL,
        ]
        if REASONING_EFFORT:
            eff = REASONING_EFFORT.strip().lower()
            if eff in ("off", "none", "no"):
                cmd.extend(["--thinking", "off"])
            elif eff in ("minimal", "low", "medium", "high", "xhigh", "max"):
                cmd.extend(["--thinking", eff])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=self.cwd,
            text=True,
            bufsize=1,
            env=env,
        )
        self.events_queue = queue.Queue()
        threading.Thread(target=self._read_stdout, args=(self.proc.stdout, self.events_queue), daemon=True).start()

    def _read_stdout(self, stdout, events_queue):
        """Continuously drain pi stdout into a queue so buffered lines are never missed."""
        try:
            for line in stdout:
                events_queue.put(line)
        except Exception:
            pass

    def abort(self):
        try:
            if self.proc and self.proc.stdin:
                self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                self.proc.stdin.flush()
        except Exception:
            pass

    def _drain_output(self, timeout_sec=0.2):
        """Drain buffered stdout lines to prevent RPC message desynchronization."""
        end = time.time() + timeout_sec
        while True:
            remaining = end - time.time()
            if remaining <= 0:
                break
            try:
                line = self.events_queue.get(timeout=remaining)
            except queue.Empty:
                break
            line_str = line.strip()
            if line_str:
                sys.stderr.write(f"[pi_rpc_drain] {{line_str[:200]}}\\n")

    def send_prompt(self, prompt, timeout=7200, idle_timeout=200, tool_timeout=600, allow_idle_nudge=True):
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                sys.stderr.write(f"[pi_server] Respawning died pi process\\n")
                self._start_process()

            # Pre-prompt: drain any leftover trailing output
            self._drain_output(timeout_sec=0.1)

            req = {{"type": "prompt", "message": prompt}}
            sys.stderr.write(f"[pi_server] Sending prompt (timeout={{timeout}}s, idle_timeout={{idle_timeout}}s): {{prompt[:80]}}...\\n")
            try:
                self.proc.stdin.write(json.dumps(req) + "\\n")
                self.proc.stdin.flush()
            except Exception as e:
                sys.stderr.write(f"[pi_server] Error writing to stdin: {{e}}, respawning pi process...\\n")
                self._start_process()
                self.proc.stdin.write(json.dumps(req) + "\\n")
                self.proc.stdin.flush()

            events = []
            text_chunks = []
            reasoning_chunks = []
            recent_output = ""
            compactions = []
            pending_compaction = None
            tool_calls_map = {{}}
            tokens_in = 0
            tokens_out = 0
            peak_context_tokens = 0
            raw_messages = []
            start_time = time.time()
            last_activity_time = time.time()
            step_start_iso = datetime.now(timezone.utc).isoformat()

            agent_started = False
            last_retry_error = ""
            last_tool_signature = None
            repeated_tool_count = 0
            intervention = None
            nudge_deadline = None
            idle_nudged = False
            idle_nudge_deadline = None
            model_active = False
            try:
                while True:
                    if nudge_deadline is not None and time.time() > nudge_deadline:
                        sys.stderr.write("[pi_server] Nudge abort did not settle; returning partial turn\\n")
                        break
                    elapsed = time.time() - start_time
                    idle_elapsed = time.time() - last_activity_time
                    if elapsed > timeout:
                        sys.stderr.write(f"[pi_server] Max timeout reached ({{elapsed:.1f}}s > {{timeout}}s), resetting process\\n")
                        self._start_process()
                        raise TimeoutError(f"Pi execution exceeded maximum ceiling of {{timeout // 60}} minutes ({{elapsed:.1f}}s elapsed).")

                    if idle_nudge_deadline is not None and time.time() > idle_nudge_deadline:
                        sys.stderr.write("[pi_server] Idle nudge did not settle; returning partial turn\\n")
                        break

                    running_tools = [tc for tc in tool_calls_map.values() if tc.get("status") == "running"]
                    if idle_nudged:
                        pass
                    elif running_tools:
                        oldest_tool = min(tc.get("start_time", start_time) for tc in running_tools)
                        if time.time() - oldest_tool > tool_timeout:
                            sys.stderr.write(f"[pi_server] Tool execution exceeded {{tool_timeout}}s without completing; aborting\\n")
                            try:
                                self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                                self.proc.stdin.flush()
                            except Exception:
                                pass
                            raise TimeoutError(f"Tool execution exceeded {{tool_timeout}}s without completing.")
                    elif model_active:
                        pass
                    elif idle_elapsed > idle_timeout:
                        if allow_idle_nudge:
                            idle_nudged = True
                            idle_nudge_deadline = time.time() + 15
                            sys.stderr.write(f"[pi_server] Model idle for {{idle_elapsed:.1f}}s; nudging agent to continue\\n")
                            try:
                                self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                                self.proc.stdin.flush()
                            except Exception:
                                pass
                        else:
                            sys.stderr.write(f"[pi_server] Idle timeout reached ({{idle_elapsed:.1f}}s > {{idle_timeout}}s with no progress), resetting process\\n")
                            self._start_process()
                            raise TimeoutError(f"Agent stalled: No activity received for {{idle_elapsed:.1f}}s (idle timeout of {{idle_timeout}}s based on max prefill).")

                    # Timed read from the reader thread (avoids select-on-buffered-stdout races)
                    try:
                        line = self.events_queue.get(timeout=1.0)
                    except queue.Empty:
                        if self.proc.poll() is not None:
                            raise RuntimeError(f"Pi process exited prematurely with code {{self.proc.returncode}}")
                        continue
                    if not line:
                        if self.proc.poll() is not None:
                            raise RuntimeError(f"Pi process closed stdout with code {{self.proc.returncode}}")
                        continue

                    line_str = line.strip()
                    if not line_str:
                        continue

                    try:
                        event = json.loads(line_str)
                    except Exception:
                        last_activity_time = time.time()
                        sys.stderr.write(f"[pi_rpc] {{line_str[:200]}}\\n")
                        continue

                    events.append(event)
                    e_type = event.get("type")

                    if e_type == "message_update":
                        # Any assistant stream event is model activity. toolcall_start
                        # and toolcall_end have no delta, so they must refresh the guard too.
                        last_activity_time = time.time()
                        ame = event.get("assistantMessageEvent", {{}})
                        ame_type = ame.get("type")
                        delta = ame.get("delta", "")
                        if ame_type in ("text_delta", "thinking_delta"):
                            recent_output = (recent_output + delta)[-1200:]
                            if _is_degenerate_output(recent_output):
                                sample = recent_output[-1200:]
                                sys.stderr.write(
                                    "[pi_server] Degenerate repetitive output detected; aborting turn: "
                                    + repr(sample[-300:]) + "\\n"
                                )
                                try:
                                    self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                                    self.proc.stdin.flush()
                                except Exception:
                                    pass
                                raise RuntimeError("Degenerate repetitive output detected in model output: " + repr(sample))
                        if ame_type == "text_delta":
                            text_chunks.append(delta)
                        elif ame_type == "thinking_delta":
                            reasoning_chunks.append(delta)
                    else:
                        last_activity_time = time.time()
                        sys.stderr.write(f"[pi_rpc] {{line_str[:200]}}\\n")

                    if e_type == "response":
                        cmd = event.get("command")
                        if cmd == "prompt" and not event.get("success"):
                            err_msg = event.get("error", "Prompt command failed")
                            sys.stderr.write(f"[pi_server] Pi prompt error: {{err_msg}}\\n")
                            if "already processing" in err_msg.lower():
                                sys.stderr.write(f"[pi_server] Pi stuck in active processing state, resetting process...\\n")
                                self._start_process()
                            raise RuntimeError(f"Pi prompt command rejected: {{err_msg}}")

                    elif e_type == "compaction_start":
                        pending_compaction = dict(
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            reason=event.get("reason"),
                        )

                    elif e_type == "compaction_end":
                        result = event.get("result") or dict()
                        compactions.append(dict(
                            timestamp=(pending_compaction or dict()).get("timestamp") or datetime.now(timezone.utc).isoformat(),
                            reason=event.get("reason") or (pending_compaction or dict()).get("reason"),
                            summary=result.get("summary") or "",
                            details=result,
                        ))
                        pending_compaction = None

                    elif e_type == "agent_start":
                        agent_started = True
                        model_active = True

                    elif e_type == "turn_start":
                        model_active = True

                    elif e_type == "message_start":
                        msg = event.get("message", {{}})
                        if msg and msg.get("role") == "assistant":
                            model_active = True

                    elif e_type == "tool_execution_start":
                        call_id = event.get("toolCallId") or str(uuid.uuid4())
                        tool_calls_map[call_id] = {{
                            "tool": event.get("toolName", ""),
                            "call_id": call_id,
                            "status": "running",
                            "input": json.dumps(event.get("args", {{}})),
                            "output": "",
                            "exit_code": None,
                            "start_time": time.time(),
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }}

                    elif e_type == "tool_execution_update":
                        call_id = event.get("toolCallId")
                        if call_id and call_id in tool_calls_map:
                            partial = event.get("partialResult", {{}})
                            text_out = "".join(
                                c.get("text", "")
                                for c in partial.get("content", [])
                                if isinstance(c, dict)
                            )
                            tool_calls_map[call_id]["output"] = text_out

                    elif e_type == "tool_execution_end":
                        call_id = event.get("toolCallId")
                        if call_id and call_id in tool_calls_map:
                            res_obj = event.get("result", {{}})
                            text_out = "".join(
                                c.get("text", "")
                                for c in res_obj.get("content", [])
                                if isinstance(c, dict)
                            )
                            t_start = tool_calls_map[call_id].get("start_time", time.time())
                            dur_ms = int((time.time() - t_start) * 1000)
                            is_err = bool(event.get("isError"))
                            tool_calls_map[call_id]["status"] = "error" if is_err else "completed"
                            tool_calls_map[call_id]["exit_code"] = 1 if is_err else 0
                            tool_calls_map[call_id]["output"] = text_out
                            tool_calls_map[call_id]["duration_ms"] = dur_ms

                            sig = json.dumps(
                                [tool_calls_map[call_id].get("tool"), tool_calls_map[call_id].get("input"), text_out],
                                sort_keys=True,
                            )
                            if intervention is None:
                                if sig == last_tool_signature:
                                    repeated_tool_count += 1
                                else:
                                    last_tool_signature = sig
                                    repeated_tool_count = 1
                                if repeated_tool_count >= {DEFAULT_NUDGE_REPEAT_THRESHOLD}:
                                    intervention = {{
                                        "tool": tool_calls_map[call_id].get("tool", "tool"),
                                        "input": tool_calls_map[call_id].get("input", "{{}}"),
                                        "output": text_out,
                                    }}
                                    sys.stderr.write(
                                        f"[pi_server] Same tool result repeated {{repeated_tool_count}}x; aborting turn and nudging\\n"
                                    )
                                    try:
                                        self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                                        self.proc.stdin.flush()
                                    except Exception:
                                        pass
                                    nudge_deadline = time.time() + 15

                    elif e_type == "message_end":
                        msg = event.get("message", {{}})
                        if msg and msg.get("role") == "toolResult":
                            raw_messages.append(msg)

                    elif e_type == "turn_end":
                        msg = event.get("message", {{}})
                        if msg:
                            raw_messages.append(msg)
                            for c in msg.get("content", []):
                                if isinstance(c, dict):
                                    if c.get("type") == "text" and c.get("text"):
                                        if not text_chunks:
                                            text_chunks.append(c["text"])
                                    elif c.get("type") == "thinking" and c.get("thinking"):
                                        if not reasoning_chunks:
                                            reasoning_chunks.append(c["thinking"])
                            usage = msg.get("usage", {{}})
                            if usage:
                                u_in = usage.get("input", 0)
                                u_out = usage.get("output", 0)
                                tokens_in += u_in
                                tokens_out += u_out
                                peak_context_tokens = max(peak_context_tokens, u_in + u_out)

                            # The completed turn is already in raw_messages. Keep
                            # these buffers for the in-flight turn only, so timeout
                            # recovery cannot merge several turns into one event.
                            text_chunks = []
                            reasoning_chunks = []

                    elif e_type == "auto_retry_start":
                        last_retry_error = event.get("errorMessage", "")
                        sys.stderr.write(f"[pi_server] Auto retry attempt {{event.get('attempt')}}: {{last_retry_error[:150]}}\\n")

                    elif e_type == "auto_retry_end":
                        if not event.get("success"):
                            final_err = event.get("finalError", "") or last_retry_error
                            sys.stderr.write(f"[pi_server] Auto retry exhausted: {{final_err[:150]}}\\n")
                            if any(p in final_err.lower() for p in ["connect: no route to host", "connection refused", "dial tcp", "ehostunreach", "econnrefused", "network is unreachable"]):
                                sys.stderr.write(f"NETWORK_ERROR: Pi agent backend connection failed: {{final_err.strip()}}\\n")
                                self._start_process()
                                raise RuntimeError(f"NETWORK_ERROR: Pi agent backend connection failed: {{final_err.strip()}}")
                        else:
                            last_retry_error = ""

                    elif e_type == "agent_end":
                        gen_msgs = event.get("messages", [])
                        if gen_msgs:
                            raw_messages = gen_msgs
                        if not raw_messages and last_retry_error and any(p in last_retry_error.lower() for p in ["connect: no route to host", "connection refused", "dial tcp", "ehostunreach", "econnrefused", "network is unreachable"]):
                            sys.stderr.write(f"NETWORK_ERROR: Pi agent backend connection failed: {{last_retry_error.strip()}}\\n")
                            self._start_process()
                            raise RuntimeError(f"NETWORK_ERROR: Pi agent backend connection failed: {{last_retry_error.strip()}}")
                        if agent_started and (intervention is not None or not event.get("willRetry")):
                            sys.stderr.write(f"[pi_server] Received agent_end (willRetry=False). Turn complete.\\n")
                            model_active = False
                            break

                    elif e_type == "agent_settled":
                        if agent_started:
                            sys.stderr.write(f"[pi_server] Received agent_settled. Turn complete.\\n")
                            model_active = False
                            break
                        else:
                            sys.stderr.write(f"[pi_server] Ignored trailing agent_settled before agent_start.\\n")

                # Drain trailing events so subsequent turns start clean
                self._drain_output(timeout_sec=0.1)

            except Exception:
                try:
                    self.proc.stdin.write(json.dumps({{"type": "abort"}}) + "\\n")
                    self.proc.stdin.flush()
                except Exception:
                    pass
                self._start_process()

                # Preserve partial messages and tool executions so traces can be recovered
                partial_msgs = list(raw_messages)
                seen_tool_ids = set()
                for m in partial_msgs:
                    for part in m.get("content", []):
                        if isinstance(part, dict) and part.get("type") in ("toolCall", "tool_call") and part.get("id"):
                            seen_tool_ids.add(part["id"])

                uncommitted_tool_calls = {{
                    cid: tc for cid, tc in tool_calls_map.items() if cid not in seen_tool_ids
                }}
                if uncommitted_tool_calls or text_chunks or reasoning_chunks:
                    parts = []
                    if reasoning_chunks:
                        parts.append({{"type": "thinking", "thinking": "".join(reasoning_chunks)}})
                    if text_chunks:
                        parts.append({{"type": "text", "text": "".join(text_chunks)}})
                    for tc_id, tc in uncommitted_tool_calls.items():
                        try:
                            args = json.loads(tc.get("input", "{{}}"))
                        except Exception:
                            args = {{}}
                        parts.append({{"type": "toolCall", "id": tc_id, "name": tc.get("tool", "unknown"), "arguments": args}})
                    if parts:
                        partial_msgs.append({{"role": "assistant", "content": parts, "usage": {{"input": tokens_in, "output": tokens_out}}}})

                if partial_msgs:
                    self.messages.append({{"role": "user", "content": prompt}})
                    self.messages.extend(partial_msgs)

                raise

            # Build chronological events and outputs from raw_messages
            norm_events = []
            text_list = []
            reasoning_list = []

            for msg in raw_messages:
                m_role = msg.get("role")
                m_content = msg.get("content", [])
                m_ts = datetime.now(timezone.utc).isoformat()

                if isinstance(m_content, str):
                    if m_role == "assistant" and m_content.strip():
                        norm_events.append({{"type": "response", "timestamp": m_ts, "content": m_content.strip()}})
                        text_list.append(m_content.strip())
                elif isinstance(m_content, list):
                    for part in m_content:
                        if not isinstance(part, dict):
                            continue
                        p_type = part.get("type")
                        if p_type == "thinking" and part.get("thinking"):
                            th = part["thinking"].strip()
                            if th:
                                norm_events.append({{"type": "reasoning", "timestamp": m_ts, "content": th}})
                                reasoning_list.append(th)
                        elif p_type == "text" and part.get("text"):
                            tx = part["text"].strip()
                            if tx and m_role == "assistant":
                                norm_events.append({{"type": "response", "timestamp": m_ts, "content": tx}})
                                text_list.append(tx)
                        elif p_type == "toolCall":
                            cid = part.get("id")
                            tc_info = tool_calls_map.get(cid, {{
                                "tool": part.get("name", "tool"),
                                "call_id": cid,
                                "status": "completed",
                                "input": json.dumps(part.get("arguments", {{}})),
                                "output": "",
                                "exit_code": 0,
                                "timestamp": m_ts,
                            }})
                            norm_events.append({{"type": "tool", "timestamp": tc_info.get("timestamp", m_ts), "data": tc_info}})

            tool_calls_list = list(tool_calls_map.values())
            if not norm_events:
                full_text = "".join(text_chunks).strip()
                full_reasoning = "".join(reasoning_chunks).strip()
                if full_reasoning:
                    norm_events.append({{"type": "reasoning", "timestamp": step_start_iso, "content": full_reasoning}})
                    reasoning_list.append(full_reasoning)
                for tc in tool_calls_list:
                    norm_events.append({{"type": "tool", "timestamp": tc.get("timestamp", step_start_iso), "data": tc}})
                if full_text:
                    norm_events.append({{"type": "response", "timestamp": step_start_iso, "content": full_text}})
                    text_list.append(full_text)

            turn_data = {{
                "reasoning": reasoning_list,
                "text": text_list,
                "tool_calls": tool_calls_list,
                "events": norm_events,
                "compactions": compactions,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "peak_context_tokens": peak_context_tokens,
                "raw_messages": raw_messages if raw_messages else [{{
                    "role": "assistant",
                    "content": [{{"type": "text", "text": full_text}}] if full_text else [],
                }}],
                "intervention": intervention,
                "idle_nudge": idle_nudged,
            }}

            self.turns.append(turn_data)
            self.messages.append({{"role": "user", "content": prompt}})
            self.messages.extend(raw_messages)

            return turn_data


class RequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write("[pi_http] " + (format % args) + "\\n")

    def do_GET(self):
        if self.path == "/health":
            self._send_json({{"status": "ok", "port": PORT}})
        elif self.path.startswith("/session/"):
            parts = self.path.strip("/").split("/")
            session_id = parts[1]
            with sessions_lock:
                session = sessions.get(session_id)
            if not session:
                self.send_error(404, "Session not found")
                return

            if len(parts) == 2:
                # /session/<id>
                self._send_json({{
                    "id": session_id,
                    "cwd": session.cwd,
                    "turns_count": len(session.turns),
                    "messages_count": len(session.messages),
                }})
            elif len(parts) == 3 and parts[2] in ("message", "messages"):
                # /session/<id>/messages
                self._send_json(session.messages)
            else:
                self.send_error(404, "Unknown endpoint")
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{{}}"
        try:
            data = json.loads(body)
        except Exception:
            data = {{}}

        if self.path == "/session":
            try:
                session_id = str(uuid.uuid4())
                cwd = data.get("workspace") or os.getcwd()
                session = PiSession(session_id, cwd)
                with sessions_lock:
                    sessions[session_id] = session
                self._send_json({{"id": session_id}})
            except Exception as e:
                self.send_error(500, str(e))

        elif self.path.startswith("/session/") and self.path.endswith("/abort"):
            parts = self.path.strip("/").split("/")
            session_id = parts[1]
            with sessions_lock:
                session = sessions.get(session_id)
            if not session:
                self.send_error(404, "Session not found")
                return
            session.abort()
            self._send_json({{"status": "aborted"}})

        elif self.path.startswith("/session/") and self.path.endswith("/message"):
            parts = self.path.strip("/").split("/")
            session_id = parts[1]
            with sessions_lock:
                session = sessions.get(session_id)
            if not session:
                self.send_error(404, "Session not found")
                return

            prompt = data.get("prompt")
            if not prompt and "parts" in data:
                prompt = "\\n".join(p.get("text", "") for p in data.get("parts", []) if p.get("type") == "text")
            timeout = int(data.get("timeout", 7200))
            idle_timeout = int(data.get("idle_timeout", 200))
            tool_timeout = int(data.get("tool_timeout", 600))
            allow_idle_nudge = bool(data.get("allow_idle_nudge", True))

            try:
                turn = session.send_prompt(prompt, timeout=timeout, idle_timeout=idle_timeout, tool_timeout=tool_timeout, allow_idle_nudge=allow_idle_nudge)
                self._send_json({{"status": "ok", "turn": turn}})
            except TimeoutError as te:
                self.send_error(504, str(te))
            except Exception as e:
                self.send_error(500, str(e))
        else:
            self.send_error(404, "Not found")

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), RequestHandler)
    sys.stderr.write(f"[pi_server] Listening on port {{PORT}}...\\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with sessions_lock:
            for s in sessions.values():
                if s.proc:
                    try:
                        s.proc.terminate()
                    except Exception:
                        pass


if __name__ == "__main__":
    main()
'''

    def _start_server(
        self,
        sandbox: SandboxClient,
        workspace: str,
        active_model: str,
        reasoning_effort: str | None = None,
    ) -> None:
        """Deploy server script, start pi_server daemon, and wait for it to become responsive."""
        logger.info("Starting Pi bridge server in %s on port %d...", workspace, self.port)

        script_base = os.path.basename(self._server_script_path)
        sandbox.exec(f"pkill -9 -f '{script_base}' 2>/dev/null || true; pkill -9 -f '[p]i ' 2>/dev/null || true; fuser -k {self.port}/tcp 2>/dev/null || true")

        server_code = self._get_server_script(active_model, reasoning_effort=reasoning_effort)
        sandbox.exec(f"mkdir -p $(dirname '{self._server_script_path}') $(dirname '{self._log_path}')")
        sandbox.write_file(self._server_script_path, server_code, user="root")
        sandbox.exec(f"chown root:root {self._server_script_path} && chmod 755 {self._server_script_path}", user="root")

        daemon_cmd = (
            f"python3 -c \""
            f"import subprocess; "
            f"subprocess.Popen(['python3', '{self._server_script_path}'], "
            f"stdout=open('{self._log_path}', 'w'), stderr=subprocess.STDOUT, "
            f"start_new_session=True, cwd='{workspace}')\""
        )
        sandbox.exec(agent_exec(daemon_cmd), user="root")

        # Poll until responsive
        check_script = f"""import urllib.request, sys
try:
    res = urllib.request.urlopen('http://127.0.0.1:{self.port}/health', timeout=1)
    sys.exit(0)
except Exception:
    sys.exit(1)
"""
        for _ in range(30):
            res = sandbox.exec_python(check_script)
            if res.returncode == 0:
                logger.info("✓ Pi bridge server responsive at http://127.0.0.1:%d", self.port)
                return
            time.sleep(0.5)

        log_content = sandbox.read_file(self._log_path, max_lines=100)
        logger.error("Pi server failed to start. Logs:\n%s", log_content)
        raise RuntimeError("Pi bridge server failed to start inside sandbox.")

    def _turn_dict_to_turndata(self, turn_dict: dict[str, Any], step_start_iso: str) -> TurnData:
        """Convert serialized turn dictionary into TurnData dataclass."""
        tool_calls = []
        for tc_raw in turn_dict.get("tool_calls", []):
            tc = ToolCallEvent(
                tool=tc_raw.get("tool", ""),
                call_id=tc_raw.get("call_id"),
                status=tc_raw.get("status"),
                input=tc_raw.get("input"),
                output=tc_raw.get("output"),
                exit_code=tc_raw.get("exit_code"),
                duration_ms=tc_raw.get("duration_ms"),
                timestamp=tc_raw.get("timestamp", step_start_iso),
            )
            tool_calls.append(tc)

        return TurnData(
            tool_calls=tool_calls,
            reasoning=turn_dict.get("reasoning", []),
            text=turn_dict.get("text", []),
            events=turn_dict.get("events", []),
            compactions=turn_dict.get("compactions", []),
            tokens_in=turn_dict.get("tokens_in", 0),
            tokens_out=turn_dict.get("tokens_out", 0),
            peak_context_tokens=turn_dict.get("peak_context_tokens", 0),
            raw_messages=turn_dict.get("raw_messages", []),
        )

    def _parse_turn(self, step_messages: list[dict[str, Any]], step_start_iso: str) -> TurnData:
        """Parse Pi message history into normalized TurnData."""
        turn = TurnData(raw_messages=step_messages)

        tool_results: dict[str, dict[str, Any]] = {}
        for msg in step_messages:
            m_role = msg.get("role")
            if m_role in ("toolResult", "tool_result", "tool"):
                cid = msg.get("toolCallId") or msg.get("tool_call_id") or msg.get("id") or msg.get("call_id")
                content = msg.get("content", "")
                text_out = ""
                if isinstance(content, str):
                    text_out = content
                elif isinstance(content, list):
                    text_out = "".join(
                        c.get("text", "") if isinstance(c, dict) else str(c)
                        for c in content
                    )
                if not text_out and msg.get("output"):
                    text_out = str(msg.get("output"))
                is_err = bool(msg.get("isError") or msg.get("is_error"))
                if cid:
                    tool_results[cid] = {"output": text_out, "is_error": is_err}

            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("toolResult", "tool_result"):
                        cid = part.get("toolCallId") or part.get("id") or part.get("call_id")
                        p_content = part.get("content", "")
                        text_out = ""
                        if isinstance(p_content, str):
                            text_out = p_content
                        elif isinstance(p_content, list):
                            text_out = "".join(
                                c.get("text", "") if isinstance(c, dict) else str(c)
                                for c in p_content
                            )
                        if not text_out and part.get("text"):
                            text_out = str(part.get("text"))
                        if not text_out and part.get("output"):
                            text_out = str(part.get("output"))
                        is_err = bool(part.get("isError") or part.get("is_error"))
                        if cid:
                            tool_results[cid] = {"output": text_out, "is_error": is_err}

        for msg in step_messages:
            msg_ts = msg.get("timestamp") or step_start_iso
            m_role = msg.get("role")

            usage = msg.get("usage") or {}
            if usage:
                u_in = usage.get("input", 0)
                u_out = usage.get("output", 0)
                turn.tokens_in += u_in
                turn.tokens_out += u_out
                turn.peak_context_tokens = max(turn.peak_context_tokens, u_in + u_out)

            content = msg.get("content", [])
            if isinstance(content, str):
                if m_role == "assistant" and content.strip():
                    text = content.strip()
                    turn.text.append(text)
                    turn.events.append({"type": "response", "timestamp": msg_ts, "content": text})
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    p_type = part.get("type")

                    if p_type in ("thinking", "reasoning"):
                        th = (part.get("thinking") or part.get("text") or "").strip()
                        if th:
                            turn.reasoning.append(th)
                            turn.events.append({"type": "reasoning", "timestamp": msg_ts, "content": th})

                    elif p_type in ("text", "response") and m_role == "assistant":
                        tx = (part.get("text") or part.get("content") or "").strip()
                        if tx:
                            turn.text.append(tx)
                            turn.events.append({"type": "response", "timestamp": msg_ts, "content": tx})

                    elif p_type in ("toolCall", "tool_call"):
                        cid = part.get("id") or part.get("call_id") or part.get("toolCallId")
                        tool_name = part.get("name") or part.get("tool") or "tool"
                        raw_args = part.get("arguments") or part.get("args") or part.get("input") or {}
                        input_str = json.dumps(raw_args) if isinstance(raw_args, (dict, list)) else str(raw_args)

                        res = tool_results.get(cid)
                        if res is not None:
                            is_err = res.get("is_error", False)
                            status = "error" if is_err else "completed"
                            exit_code = 1 if is_err else 0
                            out = res.get("output", "")
                        else:
                            status = "running"
                            exit_code = None
                            out = ""

                        tc = ToolCallEvent(
                            tool=tool_name,
                            call_id=cid,
                            status=status,
                            input=input_str,
                            output=out,
                            exit_code=exit_code,
                            timestamp=msg_ts,
                        )
                        turn.tool_calls.append(tc)
                        turn.events.append({"type": "tool", "timestamp": msg_ts, "data": tc.to_dict()})

        # Promote final reasoning to response if no explicit text was emitted
        if not turn.text and turn.reasoning:
            for i in range(len(turn.events) - 1, -1, -1):
                if turn.events[i]["type"] == "reasoning":
                    turn.events[i]["type"] = "response"
                    turn.text.append(turn.events[i]["content"])
                    break

        return turn
