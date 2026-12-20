"""
eval.drivers.freehand - FreeHand harness driver.

FreeHand (https://github.com/microsoft/FreeHand) keeps one bash tool and a
small runtime prompt. Its Python runtime is embedded in an in-sandbox bridge:
each benchmark session is a real FreeHand session directory, so the model's
context edits, tool calls and usage come from FreeHand itself.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from string import Template
from typing import Any

from eval.common import (
    REPETITION_GUARD_SOURCE,
    reasoning_request_params,
    setup_logger,
    load_models,
)
from eval.results import resolve_model_info
from eval.config import (
    DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_FREEHAND_PORT,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_STEP_TIMEOUT_MINUTES,
    DEFAULT_THINKING_TOKEN_BUDGET,
    DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    compaction_reserve_tokens,
)
from eval.drivers import HarnessDriver, register_driver
from eval.sandbox import SandboxClient, agent_exec
from eval.trace import ToolCallEvent, TurnData

__all__ = ["FreeHandDriver"]

logger = setup_logger("driver.freehand")

FREIHAND_PYTHON = "/opt/freehand/venv/bin/python"
FREIHAND_HOME = "/home/agent/.freehand"
SERVER_LOG_PATH = "/home/agent/.local/state/freehand_server.log"
SERVER_SCRIPT_PATH = "/home/agent/.local/bin/.fh_bridge.py"


_BRIDGE_TEMPLATE = Template(
    r'''#!/usr/bin/env python3
"""HTTP bridge that runs Freehand agent sessions for the local agent service."""

import http.server
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from freehand import session
from freehand.runtime.agent import Agent
from freehand.runtime.compaction import PREFIX as COMPACTION_PREFIX, SUFFIX as COMPACTION_SUFFIX

PORT = $PORT
CONTEXT_WINDOW = $CONTEXT_WINDOW
MAX_OUTPUT_TOKENS = $MAX_OUTPUT_TOKENS
TOOL_TIMEOUT = $TOOL_TIMEOUT

$REPETITION_GUARD_SOURCE

sessions = {}
sessions_lock = threading.Lock()


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def ascii_text(value):
    return str(value).encode("ascii", "replace").decode("ascii")


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
        )
    return ""


def compaction_summary(agent):
    items = getattr(agent, "items", None) or []
    if not items:
        return ""
    content = text_of(items[0].get("content"))
    if content.startswith(COMPACTION_PREFIX) and content.endswith(COMPACTION_SUFFIX):
        return content[len(COMPACTION_PREFIX):-len(COMPACTION_SUFFIX)].strip()
    return ""


def normalized_messages(items):
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role == "user":
            out.append({"role": "user", "content": text_of(item.get("content"))})
        elif role == "assistant":
            calls = []
            for call in item.get("tool_calls") or []:
                fn = call.get("function") or {}
                calls.append({
                    "id": call.get("id"),
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments") or "{}",
                })
            out.append({
                "role": "assistant",
                "content": text_of(item.get("content")),
                "reasoning": item.get("reasoning_content") or item.get("reasoning") or "",
                "tool_calls": calls,
            })
        elif role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": item.get("tool_call_id"),
                "content": text_of(item.get("content")),
            })
    return out


class HandSession:
    def __init__(self, session_id, cwd):
        self.id = session_id
        self.cwd = cwd
        self.lock = threading.Lock()
        self.agent = None
        self.dir = None

    def ensure(self):
        if self.agent is not None:
            return
        d = session.create(Path(self.cwd), interactive=False)
        cfg_path = d / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        # The local service owns the request's effort and thinking budget.
        # Keep Freehand's provider-specific reasoning fields out of the request.
        cfg["reasoning_effort"] = ""
        cfg["workdir"] = self.cwd
        cfg["context_window"] = CONTEXT_WINDOW
        cfg["max_output_tokens"] = MAX_OUTPUT_TOKENS
        cfg["bash_timeout_s"] = TOOL_TIMEOUT
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        self.dir = d
        self.agent = Agent(d)
        self.agent.log_to_stderr = False
        self.agent.start()

    def abort(self):
        if self.agent is not None:
            self.agent.cancel()

    def messages(self):
        self.ensure()
        return normalized_messages(self.agent.items)

    def info(self):
        self.ensure()
        return {
            "id": self.id,
            "cwd": self.cwd,
            "session_dir": str(self.dir),
            "status": self.agent.meta.get("status"),
            "turns": self.agent.meta.get("turn", 0),
            "model_calls": self.agent.meta.get("model_calls", 0),
            "messages_count": len(self.agent.items),
        }

    def send_prompt(self, prompt, timeout, idle_timeout, tool_timeout):
        with self.lock:
            self.ensure()
            first = not any(item.get("role") == "user" for item in self.agent.items)
            text = prompt
            if first:
                trusted = session.trust(Path(self.cwd)) is True
                text = session.context_block(Path(self.cwd), project=trusted) + prompt
            start_index = len(self.agent.items)
            before_in = int(self.agent.meta.get("input_tokens") or 0)
            before_out = int(self.agent.meta.get("output_tokens") or 0)

            events_queue = queue.Queue()
            self.agent.observer = lambda kind, data: events_queue.put((time.time(), kind, data))
            outcome = {}

            def run():
                try:
                    outcome["status"], outcome["summary"] = self.agent.submit(text)
                except BaseException as exc:  # noqa: BLE001
                    outcome["error"] = exc

            worker = threading.Thread(target=run, daemon=True)
            worker.start()

            start = time.time()
            last_activity = start
            model_active = False
            tools = []
            running = []
            timeline = []
            reasoning_chunks = []
            compactions = []
            pending_compaction = None
            recent = ""
            peak = 0
            failure = None
            degenerate = None

            def flush_reasoning():
                nonlocal reasoning_chunks
                content = "".join(reasoning_chunks).strip()
                if content:
                    timeline.append({"type": "reasoning", "timestamp": utcnow(), "content": content})
                reasoning_chunks = []

            while worker.is_alive():
                try:
                    ts, kind, data = events_queue.get(timeout=0.5)
                except queue.Empty:
                    ts = None
                if ts is not None:
                    last_activity = ts
                    if kind == "model_call":
                        model_active = True
                    if kind == "stream":
                        event_name = data.get("event")
                        delta = str((data.get("data") or {}).get("delta") or "")
                        if event_name == "response.output_text.delta":
                            recent = (recent + delta)[-1200:]
                            if _is_degenerate_output(recent):
                                degenerate = recent[-300:]
                                self.agent.cancel()
                                break
                        elif event_name == "response.reasoning_summary_text.delta":
                            reasoning_chunks.append(delta)
                    elif kind == "tool_start":
                        model_active = False
                        flush_reasoning()
                        entry = {
                            "tool": str(data.get("name") or "bash"),
                            "call_id": uuid.uuid4().hex[:12],
                            "status": "running",
                            "input": json.dumps(data.get("args") or {}, ensure_ascii=False),
                            "output": "",
                            "exit_code": None,
                            "timestamp": utcnow(),
                            "started": time.time(),
                        }
                        running.append(entry)
                        timeline.append({"type": "tool", "timestamp": entry["timestamp"], "data": entry})
                    elif kind == "tool_end":
                        model_active = False
                        if running:
                            entry = running.pop()
                            result_text = str(data.get("result") or "")
                            match = re.search(r"\[exit (-?\d+),", result_text)
                            exit_code = int(match.group(1)) if match else (
                                1 if result_text.startswith("bash: ") else 0
                            )
                            entry["status"] = "error" if exit_code else "completed"
                            entry["exit_code"] = exit_code
                            entry["output"] = result_text
                            entry["duration_ms"] = int((time.time() - entry.pop("started")) * 1000)
                            tools.append(entry)
                    elif kind == "compaction_start":
                        pending_compaction = {"timestamp": utcnow(), "reason": data.get("reason")}
                    elif kind == "compaction":
                        pending = pending_compaction or {}
                        compactions.append({
                            "timestamp": pending.get("timestamp") or utcnow(),
                            "reason": data.get("reason") or pending.get("reason"),
                            "summary": compaction_summary(self.agent),
                            "details": data,
                        })
                        pending_compaction = None
                    elif kind == "compaction_failed":
                        pending = pending_compaction or {}
                        compactions.append({
                            "timestamp": pending.get("timestamp") or utcnow(),
                            "reason": data.get("reason") or pending.get("reason"),
                            "summary": "",
                            "details": data,
                        })
                        pending_compaction = None

                now = time.time()
                peak = max(peak, int(self.agent.meta.get("last_context_tokens") or 0))
                if now - start > timeout:
                    failure = (
                        f"Step execution exceeded maximum ceiling of {timeout} seconds "
                        f"({now - start:.1f}s elapsed)"
                    )
                    self.agent.cancel()
                    break
                if running:
                    if now - running[-1]["started"] > tool_timeout:
                        failure = f"Tool execution exceeded {tool_timeout}s without completing"
                        self.agent.cancel()
                        break
                elif not model_active and now - last_activity > idle_timeout:
                    failure = (
                        f"Agent stalled: No activity received for {now - last_activity:.1f}s "
                        f"(idle timeout of {idle_timeout}s based on max prefill)"
                    )
                    self.agent.cancel()
                    break

            worker.join(30)
            if worker.is_alive():
                raise TimeoutError("Freehand turn did not stop after cancellation")
            if degenerate is not None:
                raise RuntimeError("Degenerate repetitive output detected: " + repr(degenerate))
            if failure is not None:
                raise TimeoutError(failure)
            if "error" in outcome:
                raise RuntimeError(f"Freehand turn failed: {outcome['error']}")
            status = outcome.get("status")
            if status not in ("replied", "done"):
                raise RuntimeError(
                    f"Freehand turn ended with status {status}: {outcome.get('summary') or ''}"
                )

            summary = str(outcome.get("summary") or "").strip()
            flush_reasoning()
            peak = max(peak, int(self.agent.meta.get("last_context_tokens") or 0))
            events = list(timeline)
            if summary:
                events.append({"type": "response", "timestamp": utcnow(), "content": summary})
            return {
                "reasoning": [event["content"] for event in events if event["type"] == "reasoning"],
                "text": [summary] if summary else [],
                "tool_calls": tools,
                "events": events,
                "compactions": compactions,
                "tokens_in": max(0, int(self.agent.meta.get("input_tokens") or 0) - before_in),
                "tokens_out": max(0, int(self.agent.meta.get("output_tokens") or 0) - before_out),
                "peak_context_tokens": peak,
                "raw_messages": normalized_messages(self.agent.items[start_index:]),
            }


class RequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write("[freehand_http] " + (format % args) + "\n")

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "port": PORT})
            return
        if self.path.startswith("/session/"):
            parts = self.path.strip("/").split("/")
            session_id = parts[1]
            with sessions_lock:
                current = sessions.get(session_id)
            if current is None:
                self.send_error(404, "Session not found")
                return
            if len(parts) == 2:
                self._send_json(current.info())
            elif len(parts) == 3 and parts[2] == "messages":
                self._send_json(current.messages())
            else:
                self.send_error(404, "Unknown endpoint")
            return
        self.send_error(404, "Not found")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            data = json.loads(body)
        except Exception:
            data = {}

        if self.path == "/session":
            try:
                session_id = uuid.uuid4().hex
                current = HandSession(session_id, data.get("workspace") or os.getcwd())
                current.ensure()
                with sessions_lock:
                    sessions[session_id] = current
                self._send_json({"id": session_id})
            except Exception as exc:  # noqa: BLE001
                self.send_error(500, ascii_text(exc))
            return

        if self.path.startswith("/session/"):
            parts = self.path.strip("/").split("/")
            session_id = parts[1]
            with sessions_lock:
                current = sessions.get(session_id)
            if current is None:
                self.send_error(404, "Session not found")
                return
            if len(parts) == 3 and parts[2] == "abort":
                current.abort()
                self._send_json({"status": "aborted"})
                return
            if len(parts) == 3 and parts[2] == "message":
                prompt = data.get("prompt")
                if not prompt:
                    prompt = "\n".join(
                        part.get("text", "")
                        for part in data.get("parts", [])
                        if part.get("type") == "text"
                    )
                try:
                    turn = current.send_prompt(
                        prompt,
                        timeout=int(data.get("timeout", 7200)),
                        idle_timeout=int(data.get("idle_timeout", 200)),
                        tool_timeout=int(data.get("tool_timeout", 600)),
                    )
                    self._send_json({"status": "ok", "turn": turn})
                except TimeoutError as exc:
                    self.send_error(504, ascii_text(exc))
                except Exception as exc:  # noqa: BLE001
                    self.send_error(500, ascii_text(exc))
                return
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
    sys.stderr.write(f"[freehand_server] Listening on port {PORT}...\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
'''
)


@register_driver("freehand")
class FreeHandDriver(HarnessDriver):
    """Driver for the FreeHand harness (https://github.com/microsoft/FreeHand)."""

    def __init__(self, port: int = DEFAULT_FREEHAND_PORT):
        self.port = port
        self.workspace = "/home/agent/workspace"
        self._log_path = SERVER_LOG_PATH
        self._server_script_path = SERVER_SCRIPT_PATH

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
        """Configure Freehand and start its bridge server in the sandbox workspace."""
        self.workspace = workspace
        active_model, max_context = resolve_model_info(llm_base_url, fallback_name=model_name)
        supports_budget = (load_models().get(model_name) or {}).get("supports-thinking-budget", True)
        thinking_budget = (
            DEFAULT_THINKING_TOKEN_BUDGET
            if supports_budget and provider != "openrouter"
            else None
        )

        logger.info(
            "Configured Freehand with API model ID: '%s' (config alias: '%s', context: %d, reasoning_effort: '%s')",
            active_model, model_name, max_context, reasoning_effort,
        )

        target_llm_url = f"{llm_base_url.rstrip('/')}/v1"
        self._write_config(
            sandbox,
            active_model,
            target_llm_url,
            max_context,
            mcp_servers=mcp_servers,
            reasoning_effort=reasoning_effort,
            thinking_token_budget=thinking_budget,
        )
        self._start_server(sandbox, max_context)
        return active_model

    def create_session(self, sandbox: SandboxClient) -> str:
        """Create a new Freehand session in the workspace."""
        data = sandbox.api_request(
            self.port, "/session", method="POST", data={"workspace": self.workspace}
        )
        session_id = data.get("id", "")
        if not session_id:
            raise RuntimeError("Failed to create Freehand session: missing id in response")
        logger.info("Freehand session created: %s", session_id)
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
    ) -> TurnData:
        """Send one message, wait for the turn to settle, and return normalized TurnData."""
        step_start_iso = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps({
            "prompt": prompt,
            "timeout": timeout,
            "idle_timeout": idle_timeout,
            "tool_timeout": tool_timeout,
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
        response_data = sandbox.exec_python_json(script, stdin=payload_json, label="Freehand message")
        turn_dict = response_data.get("turn", response_data)
        return self._turn_dict_to_turndata(turn_dict, step_start_iso)

    def get_session_info(self, sandbox: SandboxClient, session_id: str) -> dict[str, Any]:
        """Retrieve Freehand session metadata."""
        try:
            return sandbox.api_request(self.port, f"/session/{session_id}")
        except Exception:
            return {}

    def get_all_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve the Freehand transcript in normalized chat-message form."""
        try:
            res = sandbox.api_request(self.port, f"/session/{session_id}/messages")
            return res if isinstance(res, list) else []
        except Exception:
            return []

    def get_server_log(self, sandbox: SandboxClient) -> str:
        """Retrieve the Freehand bridge server log."""
        return sandbox.read_file(self._log_path)

    @property
    def server_log_filename(self) -> str:
        return "freehand_server.log"

    # ----- Internal helpers -----

    def _config(
        self,
        active_model: str,
        llm_base_url: str,
        max_context: int,
        mcp_servers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        thinking_token_budget: int | None = None,
    ) -> dict[str, Any]:
        """The global Freehand settings shared by every session in the sandbox."""
        request_extra = dict(reasoning_request_params(reasoning_effort))
        if thinking_token_budget is not None:
            request_extra["thinking_token_budget"] = thinking_token_budget
        config = {
            "provider": "openai-chat",
            "model": active_model,
            "api_base": llm_base_url,
            "auth": "none",
            "api_key_env": None,
            "context_window": max_context,
            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "bash_timeout_s": DEFAULT_TOOL_TIMEOUT_SECONDS,
            "tool_output_max_chars": DEFAULT_TOOL_OUTPUT_MAX_CHARS,
            "compaction": {
                "enabled": True,
                "reserve_tokens": compaction_reserve_tokens(max_context),
                "keep_recent_tokens": DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
            },
            "request_extra": request_extra or None,
            "stream": True,
            "projects": {self.workspace: "trusted"},
        }
        if mcp_servers:
            config["mcp_servers"] = mcp_servers
        return config

    def _write_config(
        self,
        sandbox: SandboxClient,
        active_model: str,
        llm_base_url: str,
        max_context: int = DEFAULT_CONTEXT_WINDOW,
        mcp_servers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        thinking_token_budget: int | None = None,
    ) -> None:
        """Write ~/.freehand/config.json and make its directory writable for sessions."""
        sandbox.exec(f"install -d -o agent -g agent -m 755 {FREIHAND_HOME}")
        config_path = f"{FREIHAND_HOME}/config.json"
        sandbox.write_file(
            config_path,
            json.dumps(
                self._config(
                    active_model,
                    llm_base_url,
                    max_context,
                    mcp_servers=mcp_servers,
                    reasoning_effort=reasoning_effort,
                    thinking_token_budget=thinking_token_budget,
                ),
                indent=2,
            ),
            user="root",
        )
        sandbox.exec(f"chown root:root {config_path} && chmod 644 {config_path}", user="root")

    def _get_server_script(self, max_context: int) -> str:
        """Generate the standalone Freehand bridge HTTP server script."""
        return _BRIDGE_TEMPLATE.substitute(
            PORT=self.port,
            CONTEXT_WINDOW=max_context,
            MAX_OUTPUT_TOKENS=DEFAULT_MAX_OUTPUT_TOKENS,
            TOOL_TIMEOUT=DEFAULT_TOOL_TIMEOUT_SECONDS,
            REPETITION_GUARD_SOURCE=REPETITION_GUARD_SOURCE,
        )

    def _start_server(self, sandbox: SandboxClient, max_context: int) -> None:
        """Deploy the bridge script, start it as the unprivileged agent, and wait for it."""
        logger.info("Starting Freehand bridge server in %s on port %d...", self.workspace, self.port)

        sandbox.exec(
            "pkill -9 -f '[.]fh_bridge' 2>/dev/null || true; "
            f"fuser -k {self.port}/tcp 2>/dev/null || true"
        )

        server_code = self._get_server_script(max_context)
        sandbox.exec(f"mkdir -p $(dirname '{self._server_script_path}') $(dirname '{self._log_path}')")
        sandbox.write_file(self._server_script_path, server_code, user="root")
        sandbox.exec(
            f"chown root:root {self._server_script_path} && chmod 755 {self._server_script_path}",
            user="root",
        )

        daemon_cmd = (
            f"python3 -c \""
            f"import subprocess; "
            f"subprocess.Popen(['{FREIHAND_PYTHON}', '{self._server_script_path}'], "
            f"stdout=open('{self._log_path}', 'w'), stderr=subprocess.STDOUT, "
            f"start_new_session=True, cwd='{self.workspace}')\""
        )
        sandbox.exec(agent_exec(daemon_cmd), user="root")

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
                logger.info("✓ Freehand bridge server responsive at http://127.0.0.1:%d", self.port)
                return
            time.sleep(0.5)

        log_content = sandbox.read_file(self._log_path, max_lines=100)
        logger.error("Freehand server failed to start. Logs:\n%s", log_content)
        raise RuntimeError("Freehand bridge server failed to start inside sandbox.")

    @staticmethod
    def _turn_dict_to_turndata(turn_dict: dict[str, Any], step_start_iso: str) -> TurnData:
        """Convert the bridge's serialized turn into TurnData."""
        tool_calls = []
        for raw in turn_dict.get("tool_calls", []):
            tool_calls.append(ToolCallEvent(
                tool=raw.get("tool", ""),
                call_id=raw.get("call_id"),
                status=raw.get("status"),
                input=raw.get("input"),
                output=raw.get("output"),
                exit_code=raw.get("exit_code"),
                duration_ms=raw.get("duration_ms"),
                timestamp=raw.get("timestamp", step_start_iso),
            ))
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
        """Parse normalized Freehand messages, used to recover a turn that timed out."""
        turn = TurnData(raw_messages=step_messages)
        results = {
            msg.get("tool_call_id"): msg.get("content", "")
            for msg in step_messages
            if msg.get("role") == "tool"
        }
        for msg in step_messages:
            role = msg.get("role")
            if role == "user":
                content = str(msg.get("content") or "")
                if content:
                    turn.events.append({"type": "user", "timestamp": step_start_iso, "content": content})
            elif role == "assistant":
                reasoning = str(msg.get("reasoning") or "")
                if reasoning:
                    turn.reasoning.append(reasoning)
                    turn.events.append({"type": "reasoning", "timestamp": step_start_iso, "content": reasoning})
                content = str(msg.get("content") or "")
                if content:
                    turn.text.append(content)
                    turn.events.append({"type": "response", "timestamp": step_start_iso, "content": content})
                for call in msg.get("tool_calls") or []:
                    output = str(results.get(call.get("id"), ""))
                    match = re.search(r"\[exit (-?\d+),", output)
                    exit_code = int(match.group(1)) if match else (
                        1 if output.startswith("bash: ") else 0
                    )
                    tool_call = ToolCallEvent(
                        tool=call.get("name") or "bash",
                        call_id=call.get("id"),
                        status="error" if exit_code else "completed",
                        input=call.get("arguments"),
                        output=output,
                        exit_code=exit_code,
                        timestamp=step_start_iso,
                    )
                    turn.tool_calls.append(tool_call)
                    turn.events.append({
                        "type": "tool",
                        "timestamp": step_start_iso,
                        "data": tool_call.to_dict(),
                    })
        return turn
