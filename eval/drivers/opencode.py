"""
eval.drivers.opencode - OpenCode CLI/Server harness driver.

Implements HarnessDriver for the OpenCode agent, handling configuration,
session management, prompt execution, and response parsing.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from eval.common import (
    REPETITION_GUARD_SOURCE,
    build_stuck_nudge,
    load_models,
    normalize_reasoning_effort,
    reasoning_request_params,
    setup_logger,
)
from eval.results import resolve_model_info
from eval.config import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_STEP_TIMEOUT_MINUTES,
    DEFAULT_THINKING_TOKEN_BUDGET,
    DEFAULT_NUDGE_REPEAT_THRESHOLD,
    DEFAULT_OPENCODE_PORT,
    compaction_reserve_tokens,
)
from eval.drivers import HarnessDriver, register_driver
from eval.drivers.proxy import (
    DEFAULT_PROXY_LOG_PATH,
    DEFAULT_PROXY_PORT,
    start_reasoning_proxy,
)

# SSE event families that represent actual model/tool work. Server connection
# and heartbeat events must not reset the idle timer.
IDLE_ACTIVITY_EVENT_PREFIXES = ("message.", "session.", "permission.", "question.", "tool.")
from eval.sandbox import SandboxClient, agent_exec
from eval.trace import ToolCallEvent, TurnData

__all__ = ["OpenCodeDriver"]

logger = setup_logger("driver.opencode")

DEFAULT_QUESTION_ANSWER = (
    "Proceed with your best judgment. Do not ask the user again; "
    "make reasonable assumptions and continue."
)


def _reasoning_parameters(reasoning_effort: str | None) -> dict[str, Any] | None:
    """Build OpenCode reasoning parameters for a configured effort."""
    if not reasoning_effort:
        return None
    request_params = reasoning_request_params(reasoning_effort)
    if not request_params:
        # "on": use the model's default thinking mode.
        return {"forceReasoning": True}
    if request_params["reasoning_effort"] == "none":
        return {"extraBody": request_params}
    return {
        "extraBody": request_params,
        "reasoningEffort": request_params["reasoning_effort"],
        "forceReasoning": True,
    }


def _build_model_entry(name: str, max_context: int = DEFAULT_CONTEXT_WINDOW, reasoning_effort: str | None = None) -> dict[str, Any]:
    """Construct a model configuration entry dict for opencode."""
    entry: dict[str, Any] = {
        "name": name,
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {
            "context": max_context,
            "output": DEFAULT_MAX_OUTPUT_TOKENS,
        },
    }
    parameters = _reasoning_parameters(reasoning_effort)
    if parameters:
        entry["parameters"] = parameters
    return entry


@register_driver("opencode")
class OpenCodeDriver(HarnessDriver):
    """Driver for managing OpenCode agent sessions and lifecycle."""

    def __init__(self, port: int = DEFAULT_OPENCODE_PORT, proxy_port: int = DEFAULT_PROXY_PORT):
        self.port = port
        self.proxy_port = proxy_port
        self.provider_id = "vllm-local"
        self._log_path = "/home/agent/.local/state/opencode_server.log"
        self._proxy_log_path = DEFAULT_PROXY_LOG_PATH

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
        """Configure OpenCode and start its server in the sandbox workspace."""
        self.provider_id = "openrouter" if provider == "openrouter" else "vllm-local"
        active_model, max_context = resolve_model_info(llm_base_url, fallback_name=model_name)

        logger.info(
            "Configured OpenCode with API model ID: '%s' (config alias: '%s', context: %d, reasoning_effort: '%s')",
            active_model, model_name, max_context, reasoning_effort,
        )

        effort = normalize_reasoning_effort(reasoning_effort)
        supports_budget = (load_models().get(model_name) or {}).get("supports-thinking-budget", True)
        thinking_budget = DEFAULT_THINKING_TOKEN_BUDGET if supports_budget else None
        if provider == "openrouter":
            if effort:
                target_llm_url = start_reasoning_proxy(
                    sandbox,
                    llm_base_url=llm_base_url,
                    reasoning_effort=effort,
                    proxy_port=self.proxy_port,
                    log_path=self._proxy_log_path,
                )
            else:
                target_llm_url = f"{llm_base_url.rstrip('/')}/v1"
        else:
            target_llm_url = start_reasoning_proxy(
                sandbox,
                llm_base_url=llm_base_url,
                reasoning_effort=effort or "",
                thinking_token_budget=thinking_budget,
                proxy_port=self.proxy_port,
                log_path=self._proxy_log_path,
            )

        # Build opencode.json config
        self._write_config(sandbox, active_model, model_name, target_llm_url, max_context=max_context,
                           reasoning_effort=reasoning_effort, mcp_servers=mcp_servers)

        # Start server
        self._start_server(sandbox, workspace)

        return active_model

    def create_session(self, sandbox: SandboxClient) -> str:
        """Create a new OpenCode session via API."""
        data = sandbox.api_request(self.port, "/session", method="POST", data={})
        session_id = data.get("id", "")
        if not session_id:
            raise RuntimeError("Failed to create OpenCode session: missing id in response")
        logger.info("OpenCode session created: %s", session_id)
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
        """Send prompt to OpenCode, monitor activity with idle timeout, and return normalized TurnData."""
        # Get message count before sending
        msgs_before = self._get_messages(sandbox, session_id)
        prev_count = len(msgs_before)

        step_start_iso = datetime.now(timezone.utc).isoformat()

        # Send the message
        model_payload: dict[str, Any] = {
            "providerID": self.provider_id,
            "modelID": model_name,
        }
        parameters = _reasoning_parameters(reasoning_effort)
        if parameters:
            model_payload["parameters"] = parameters

        payload_json = json.dumps({
            "parts": [{"type": "text", "text": prompt}],
            "model": model_payload,
        })
        script = f"""import urllib.request, urllib.error, socket, json, sys, os, time, threading
from datetime import datetime, timezone
{REPETITION_GUARD_SOURCE}
payload = sys.stdin.read().encode('utf-8')
req = urllib.request.Request(
    'http://127.0.0.1:{self.port}/session/{session_id}/message',
    data=payload,
    headers={{'Content-Type': 'application/json'}}
)

result = {{}}
err_result = {{}}
done_event = threading.Event()
activity_lock = threading.Lock()
last_activity_time = time.time()

def mark_activity():
    global last_activity_time
    with activity_lock:
        last_activity_time = time.time()

handled_questions = set()
question_lock = threading.Lock()

def abort_session():
    try:
        req_a = urllib.request.Request(
            'http://127.0.0.1:{self.port}/session/{session_id}/abort',
            data=b'{{}}',
            headers={{'Content-Type': 'application/json'}},
            method='POST',
        )
        with urllib.request.urlopen(req_a, timeout=5.0) as resp_a:
            resp_a.read()
    except Exception as e:
        sys.stderr.write(f"[abort] failed: {{e}}\\n")

output_state = {{"tail": "", "sample": None, "aborted": False, "compactions": [], "pending_compaction": None}}
output_lock = threading.Lock()
model_state = {{"active": False}}
model_lock = threading.Lock()

def answer_pending_questions():
    try:
        req_q = urllib.request.Request('http://127.0.0.1:{self.port}/question')
        with urllib.request.urlopen(req_q, timeout=2.0) as resp:
            pending = json.loads(resp.read().decode('utf-8'))
    except Exception:
        return
    if not isinstance(pending, list):
        return
    for question in pending:
        request_id = question.get('id')
        if not request_id:
            continue
        with question_lock:
            if request_id in handled_questions:
                continue
        answers = [[{DEFAULT_QUESTION_ANSWER!r}] for _ in question.get('questions', [])]
        if not answers:
            continue
        body = json.dumps({{'answers': answers}}).encode('utf-8')
        try:
            req_r = urllib.request.Request(
                f'http://127.0.0.1:{self.port}/question/{{request_id}}/reply',
                data=body,
                headers={{'Content-Type': 'application/json'}},
                method='POST',
            )
            with urllib.request.urlopen(req_r, timeout=5.0) as resp:
                resp.read()
        except Exception as e:
            sys.stderr.write(f"[question] reply failed for {{request_id}}: {{e}}\\n")
            continue
        with question_lock:
            handled_questions.add(request_id)
        mark_activity()
        sys.stderr.write(f"[question] replied to {{request_id}} with default answer\\n")

def worker():
    try:
        res = urllib.request.urlopen(req, timeout={timeout})
        result['data'] = res.read().decode('utf-8')
    except urllib.error.HTTPError as e:
        err_body = e.read().decode('utf-8', errors='replace')
        err_result['type'] = 'http'
        err_result['code'] = e.code
        err_result['msg'] = err_body
    except Exception as e:
        err_result['type'] = 'exc'
        err_result['msg'] = str(e)
    finally:
        done_event.set()

def sse_watcher():
    url = 'http://127.0.0.1:{self.port}/event'
    while not done_event.is_set():
        try:
            req_sse = urllib.request.Request(url, headers={{'Accept': 'text/event-stream'}})
            with urllib.request.urlopen(req_sse, timeout=5) as stream:
                while not done_event.is_set():
                    line = stream.readline()
                    if not line:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if not stripped.startswith(b'data:'):
                        continue
                    try:
                        event = json.loads(stripped[5:].decode('utf-8', 'ignore'))
                    except Exception:
                        continue
                    payload = event.get('payload') if isinstance(event.get('payload'), dict) else event
                    event_type = payload.get('type', '')
                    props = payload.get('properties') or {{}}
                    if event_type.startswith({IDLE_ACTIVITY_EVENT_PREFIXES!r}):
                        mark_activity()
                    if event_type == 'session.status':
                        status = props.get('status') or {{}}
                        with model_lock:
                            model_state['active'] = status.get('type') != 'idle'
                    elif event_type == 'session.idle':
                        with model_lock:
                            model_state['active'] = False
                    if 'compact' in event_type.lower():
                        result = props.get('result') or dict()
                        summary = props.get('summary') or props.get('text') or result.get('summary') or ''
                        if not isinstance(summary, str):
                            summary = json.dumps(summary)
                        now_iso = datetime.now(timezone.utc).isoformat()
                        if 'start' in event_type.lower():
                            output_state['pending_compaction'] = dict(
                                timestamp=now_iso, reason=props.get('reason')
                            )
                        elif summary or 'end' in event_type.lower() or 'complete' in event_type.lower():
                            pending = output_state.get('pending_compaction') or dict()
                            output_state['compactions'].append(dict(
                                timestamp=pending.get('timestamp') or now_iso,
                                reason=props.get('reason') or pending.get('reason'),
                                summary=summary,
                                type=event_type,
                                details=props,
                            ))
                            output_state['pending_compaction'] = None
                        continue
                    if event_type == 'message.part.delta':
                        if props.get('field') != 'text':
                            continue
                        delta = props.get('delta') or ''
                    elif event_type == 'message.part.updated':
                        part = props.get('part') or {{}}
                        if part.get('type') != 'text':
                            continue
                        delta = props.get('delta') or ''
                    else:
                        continue
                    if not delta:
                        continue
                    with output_lock:
                        output_state['tail'] = (output_state['tail'] + delta)[-1200:]
                        if output_state['sample'] is None and _is_degenerate_output(output_state['tail']):
                            output_state['sample'] = output_state['tail'][-1200:]
                    if output_state['sample'] is not None and not output_state['aborted']:
                        output_state['aborted'] = True
                        sys.stderr.write("[repetition] Degenerate output detected; aborting session\\n")
                        abort_session()
        except Exception:
            time.sleep(1.0)

seen_tool_ids = set()
running_tools = {{}}
last_tool_signature = None
repeated_tool_count = 0
intervention = None

# Snapshot the tools already in the session so only this turn's repeats count.
try:
    req0 = urllib.request.Request('http://127.0.0.1:{self.port}/session/{session_id}/message')
    with urllib.request.urlopen(req0, timeout=5.0) as resp0:
        for msg0 in json.loads(resp0.read().decode('utf-8')):
            for part0 in msg0.get("parts", []):
                if part0.get("type") == "tool" and part0.get("callID"):
                    seen_tool_ids.add(part0["callID"])
except Exception:
    pass

t_worker = threading.Thread(target=worker, daemon=True)
t_worker.start()

t_sse = threading.Thread(target=sse_watcher, daemon=True)
t_sse.start()

start_time = time.time()
last_msg_fingerprint = ""
last_poll_time = 0
last_question_poll = 0

while not done_event.wait(timeout=1.0):
    now = time.time()

    sample = output_state.get("sample")
    if sample is not None:
        print("ERROR:Degenerate repetitive output detected: " + repr(sample), file=sys.stderr)
        sys.exit(1)

    # Periodic poll of session messages to detect in-flight state / deltas
    if now - last_poll_time >= 2.0:
        last_poll_time = now
        try:
            req_m = urllib.request.Request('http://127.0.0.1:{self.port}/session/{session_id}/message')
            with urllib.request.urlopen(req_m, timeout=2.0) as resp:
                m_data = resp.read()
                m_fp = f"{{len(m_data)}}:{{hash(m_data)}}"
                if m_fp != last_msg_fingerprint:
                    mark_activity()
                    last_msg_fingerprint = m_fp
                try:
                    messages = json.loads(m_data.decode('utf-8'))
                except Exception:
                    messages = []
                if not isinstance(messages, list):
                    messages = []
                for msg in messages:
                    for part in msg.get("parts", []):
                        if part.get("type") != "tool":
                            continue
                        state = part.get("state", {{}})
                        call_id = part.get("callID")
                        if call_id:
                            if state.get("status") == "running":
                                running_tools.setdefault(call_id, now)
                            else:
                                running_tools.pop(call_id, None)
                        if state.get("status") not in ("completed", "error"):
                            continue
                        if not call_id or call_id in seen_tool_ids:
                            continue
                        seen_tool_ids.add(call_id)
                        tool = part.get("tool", "tool")
                        tool_input = state.get("input")
                        tool_output = state.get("output")
                        sig = json.dumps([tool, tool_input, tool_output], sort_keys=True, default=str)
                        if sig == last_tool_signature:
                            repeated_tool_count += 1
                        else:
                            last_tool_signature = sig
                            repeated_tool_count = 1
                        if repeated_tool_count >= {DEFAULT_NUDGE_REPEAT_THRESHOLD}:
                            intervention = {{
                                "tool": tool,
                                "input": tool_input if isinstance(tool_input, str) else json.dumps(tool_input, default=str),
                                "output": tool_output if isinstance(tool_output, str) else json.dumps(tool_output, default=str),
                            }}
                            sys.stderr.write(f"[nudge] Same tool result repeated {{repeated_tool_count}}x; aborting and nudging\\n")
                            abort_session()
                            time.sleep(0.5)
                            print("__JSON_START__" + json.dumps({{"intervention": intervention}}) + "__JSON_END__")
                            sys.exit(0)
        except urllib.error.URLError:
            pass

    # 3. Answer any pending question tool calls so autonomous steps never block
    if now - last_question_poll >= 2.0:
        last_question_poll = now
        answer_pending_questions()

    with activity_lock:
        idle_elapsed = now - last_activity_time
    with model_lock:
        model_active = bool(model_state['active'])
    total_elapsed = now - start_time

    if total_elapsed > {timeout}:
        print(f"TIMEOUT:Step execution exceeded maximum ceiling of {{int({timeout} // 60)}} minutes ({{total_elapsed:.1f}}s elapsed)", file=sys.stderr)
        sys.exit(1)

    if running_tools:
        oldest_tool = min(running_tools.values())
        if now - oldest_tool > {tool_timeout}:
            print(f"TIMEOUT:Tool execution exceeded {tool_timeout}s without completing", file=sys.stderr)
            sys.exit(1)
    elif not model_active and idle_elapsed > {idle_timeout}:
        print(f"TIMEOUT:Agent stalled: No activity received for {{idle_elapsed:.1f}}s (idle timeout of {{int({idle_timeout})}}s based on max prefill)", file=sys.stderr)
        sys.exit(1)

sample = output_state.get("sample")
if sample is not None:
    print("ERROR:Degenerate repetitive output detected: " + repr(sample), file=sys.stderr)
    sys.exit(1)

if 'data' in result:
    try:
        payload = json.loads(result['data'])
    except Exception:
        payload = dict()
    if not isinstance(payload, dict):
        payload = dict(data=payload)
    payload['_compactions'] = output_state.get('compactions', [])
    print("__JSON_START__" + json.dumps(payload) + "__JSON_END__")
    sys.exit(0)
elif 'type' in err_result:
    err_body = str(err_result.get('msg', ''))
    if any(p in err_body.lower() for p in ['connect: no route to host', 'connection refused', 'dial tcp', 'ehostunreach', 'econnrefused', 'network is unreachable']):
        print(f"NETWORK_ERROR:OpenCode backend connection failed: {{err_body.strip()}}", file=sys.stderr)
    elif err_result['type'] == 'http':
        print(f"HTTP_ERROR:{{err_result['code']}}:{{err_result['msg']}}", file=sys.stderr)
    else:
        print(f"ERROR:{{err_result['msg']}}", file=sys.stderr)
    sys.exit(1)
"""
        agent_response = sandbox.exec_python_json(script, stdin=payload_json, label="OpenCode message")
        intervention = agent_response.get("intervention") if isinstance(agent_response, dict) else None

        # Get messages after, compute delta
        if intervention:
            time.sleep(0.5)
        msgs_after = self._get_messages(sandbox, session_id)
        if len(msgs_after) > prev_count:
            step_messages = msgs_after[prev_count:]
        elif intervention:
            step_messages = []
        else:
            step_messages = [agent_response]
        turn = self._parse_turn(step_messages, step_start_iso) if step_messages else TurnData()
        if isinstance(agent_response, dict):
            turn.compactions = agent_response.get("_compactions", [])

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
        """Retrieve session metadata from OpenCode."""
        try:
            return sandbox.api_request(self.port, f"/session/{session_id}")
        except Exception:
            return {}

    def get_all_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve full message history."""
        return self._get_messages(sandbox, session_id)

    def get_server_log(self, sandbox: SandboxClient) -> str:
        """Retrieve OpenCode server log and reasoning proxy log if available."""
        logs = []
        server_log = sandbox.read_file(self._log_path)
        if server_log:
            logs.append(f"=== OpenCode Server Log ===\n{server_log}")
        proxy_log = sandbox.read_file(self._proxy_log_path)
        if proxy_log:
            logs.append(f"=== Reasoning Proxy Log ===\n{proxy_log}")
        return "\n\n".join(logs) if logs else ""

    @property
    def server_log_filename(self) -> str:
        return "opencode_server.log"

    # ----- Internal helpers -----

    def _get_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve all messages from an OpenCode session."""
        try:
            res = sandbox.api_request(self.port, f"/session/{session_id}/message")
            return res if isinstance(res, list) else []
        except Exception:
            return []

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
        """Write opencode.json configuration inside the sandbox."""
        models_config: dict[str, Any] = {
            active_model: _build_model_entry(active_model, max_context, reasoning_effort)
        }
        if active_model != config_alias:
            models_config[config_alias] = _build_model_entry(config_alias, max_context, reasoning_effort)

        compaction_reserve = compaction_reserve_tokens(max_context)
        logger.info(
            "OpenCode compaction: %d tokens reserved, triggers at %d / %d tokens",
            compaction_reserve, max_context - compaction_reserve, max_context,
        )
        config_data = {
            "$schema": "https://opencode.ai/config.json",
            "share": "disabled",
            "permission": {"*": "allow"},
            "compaction": {
                "auto": True,
                "reserved": compaction_reserve,
            },
            "provider": {
                self.provider_id: {
                    "name": self.provider_id,
                    "options": {"baseURL": llm_base_url, "apiKey": "dummy"},
                    "models": models_config,
                },
            },
        }
        if mcp_servers:
            config_data["mcp"] = {
                name: {
                    "type": "local",
                    "command": [spec["command"], *spec.get("args", [])],
                    "environment": spec.get("env", {}),
                    "enabled": True,
                }
                for name, spec in mcp_servers.items()
            }
        config_json = json.dumps(config_data, indent=2)
        setup_cmd = f"mkdir -p ~/.config/opencode && cat << 'EOF' > ~/.config/opencode/opencode.json\n{config_json}\nEOF"
        sandbox.exec(setup_cmd)

    def _start_server(self, sandbox: SandboxClient, workspace: str) -> None:
        """Start OpenCode server and wait for it to become responsive."""
        logger.info("Starting OpenCode server in %s on port %d...", workspace, self.port)
        start_cmd = (
            f"killall opencode 2>/dev/null || true; "
            f"mkdir -p $(dirname '{self._log_path}'); "
            f"export PATH=$HOME/.opencode/bin:$HOME/.local/bin:$PATH; "
            f"export OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX={DEFAULT_MAX_OUTPUT_TOKENS}; "
            f"cd {workspace} && (nohup opencode serve --port {self.port} --hostname 0.0.0.0 "
            f"--print-logs --log-level DEBUG </dev/null >{self._log_path} 2>&1 & disown)"
        )
        sandbox.exec(agent_exec(start_cmd), user="root")

        # Poll until responsive
        check_script = f"""import urllib.request, sys
try:
    res = urllib.request.urlopen('http://127.0.0.1:{self.port}/session', timeout=1)
    sys.exit(0)
except Exception:
    sys.exit(1)
"""
        for _ in range(30):
            res = sandbox.exec_python(check_script)
            if res.returncode == 0:
                logger.info("✓ OpenCode server responsive at http://127.0.0.1:%d", self.port)
                return
            time.sleep(0.5)

        log_content = sandbox.read_file(self._log_path, max_lines=100)
        logger.error("OpenCode server failed to start. Logs:\n%s", log_content)
        raise RuntimeError("OpenCode server failed to start inside sandbox.")

    def _parse_turn(self, step_messages: list[dict], step_start_iso: str) -> TurnData:
        """Parse OpenCode messages into normalized TurnData."""
        turn = TurnData(raw_messages=step_messages)

        for msg in step_messages:
            msg_time = msg.get("info", {}).get("time", {})
            msg_created = msg_time.get("created")
            msg_iso = (
                datetime.fromtimestamp(msg_created / 1000.0, timezone.utc).isoformat()
                if msg_created else step_start_iso
            )

            for p in msg.get("parts", []):
                p_type = p.get("type")

                if p_type == "reasoning" and p.get("text"):
                    text = p["text"]
                    turn.reasoning.append(text)
                    turn.events.append({"type": "reasoning", "timestamp": msg_iso, "content": text})

                elif p_type == "text" and p.get("text") and msg.get("info", {}).get("role") == "assistant":
                    text = p["text"]
                    turn.text.append(text)
                    turn.events.append({"type": "response", "timestamp": msg_iso, "content": text})

                elif p_type == "tool":
                    state = p.get("state", {})
                    t_time = state.get("time", {})
                    dur_ms = (
                        (t_time.get("end", 0) - t_time.get("start", 0))
                        if t_time and t_time.get("end") else None
                    )
                    tool_iso = (
                        datetime.fromtimestamp(t_time["start"] / 1000.0, timezone.utc).isoformat()
                        if t_time and t_time.get("start") else msg_iso
                    )

                    tc = ToolCallEvent(
                        tool=p.get("tool", ""),
                        call_id=p.get("callID"),
                        status=state.get("status"),
                        input=state.get("input"),
                        output=state.get("output"),
                        exit_code=state.get("metadata", {}).get("exit"),
                        duration_ms=dur_ms,
                        timestamp=tool_iso,
                    )
                    turn.tool_calls.append(tc)
                    turn.events.append({"type": "tool", "timestamp": tool_iso, "data": tc.to_dict()})

                elif p_type == "step-finish":
                    toks = p.get("tokens", {})
                    t_in = toks.get("input", 0)
                    t_out = toks.get("output", 0) + toks.get("reasoning", 0)
                    turn.tokens_in += t_in
                    turn.tokens_out += t_out
                    turn.peak_context_tokens = max(turn.peak_context_tokens, t_in + t_out)

            msg_toks = msg.get("info", {}).get("tokens", {})
            if msg_toks:
                m_in = msg_toks.get("input", 0)
                m_out = msg_toks.get("output", 0) + msg_toks.get("reasoning", 0)
                turn.peak_context_tokens = max(turn.peak_context_tokens, m_in + m_out)

        # Promote final reasoning to response if no explicit text was emitted
        if not turn.text and turn.reasoning:
            for i in range(len(turn.events) - 1, -1, -1):
                if turn.events[i]["type"] == "reasoning":
                    turn.events[i]["type"] = "response"
                    turn.text.append(turn.events[i]["content"])
                    break

        return turn
