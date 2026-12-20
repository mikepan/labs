"""
eval.drivers.opencode - OpenCode CLI/Server harness driver.

Implements HarnessDriver for the OpenCode agent, handling configuration,
session management, prompt execution, and response parsing.
"""

from __future__ import annotations

import base64
import json
import secrets
import shlex
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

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
    DEFAULT_COMPACTION_CONTEXT_FRACTION,
    DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    compaction_reserve_tokens,
)
from eval.drivers import HarnessDriver, register_driver
from eval.sandbox import SandboxClient, agent_exec
from eval.trace import ToolCallEvent, TurnData

__all__ = ["OpenCodeDriver"]

logger = setup_logger("driver.opencode")

DEFAULT_QUESTION_ANSWER = (
    "Proceed with your best judgment. Do not ask the user again; "
    "make reasonable assumptions and continue."
)

OPENCODE_SERVER_USERNAME = "opencode"


def _build_model_entry(
    name: str,
    max_context: int = DEFAULT_CONTEXT_WINDOW,
    reasoning_effort: str | None = None,
    thinking_token_budget: int | None = None,
) -> dict[str, Any]:
    """Construct a model configuration entry dict for OpenCode v2."""
    entry: dict[str, Any] = {
        "name": name,
        "capabilities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {
            "context": max_context,
            "output": DEFAULT_MAX_OUTPUT_TOKENS,
        },
    }
    effort = normalize_reasoning_effort(reasoning_effort)
    if effort:
        entry["settings"] = {"reasoningEffort": effort}
    body: dict[str, Any] = {}
    template_kwargs = reasoning_request_params(reasoning_effort).get("chat_template_kwargs")
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    if thinking_token_budget is not None:
        body["thinking_token_budget"] = thinking_token_budget
    if body:
        entry["body"] = body
    return entry


def _content_text(content: Any) -> str:
    """Join the text blocks of an OpenCode tool content array."""
    if not isinstance(content, list):
        return ""
    return "".join(
        block["text"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )


@register_driver("opencode")
class OpenCodeDriver(HarnessDriver):
    """Driver for managing OpenCode agent sessions and lifecycle."""

    def __init__(self, port: int = DEFAULT_OPENCODE_PORT):
        self.port = port
        self.provider_id = "vllm-local"
        self._log_path = "/home/agent/.local/state/opencode_server.log"
        self._server_password = secrets.token_urlsafe(32)
        credentials = base64.b64encode(
            f"{OPENCODE_SERVER_USERNAME}:{self._server_password}".encode()
        ).decode()
        self._auth_headers = {"Authorization": f"Basic {credentials}"}
        self._active_model = ""
        self._server_version = ""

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
        self._active_model = active_model

        logger.info(
            "Configured OpenCode with model ID: '%s' (context: %d, reasoning_effort: '%s')",
            active_model, max_context, reasoning_effort,
        )

        supports_budget = (load_models().get(model_name) or {}).get("supports-thinking-budget", True)
        thinking_budget = (
            DEFAULT_THINKING_TOKEN_BUDGET
            if supports_budget and provider != "openrouter"
            else None
        )
        target_llm_url = f"{llm_base_url.rstrip('/')}/v1"

        self._write_config(
            sandbox,
            active_model,
            target_llm_url,
            max_context=max_context,
            reasoning_effort=reasoning_effort,
            thinking_token_budget=thinking_budget,
            mcp_servers=mcp_servers,
        )
        self._start_server(sandbox, workspace)
        return active_model

    def create_session(self, sandbox: SandboxClient) -> str:
        """Create a new OpenCode session via the v2 API."""
        data = self._api(
            sandbox,
            "/api/session",
            method="POST",
            data={
                "agent": "build",
                "model": {"id": self._active_model, "providerID": self.provider_id},
            },
        )
        session = data.get("data") if isinstance(data, dict) else None
        session_id = session.get("id") if isinstance(session, dict) else ""
        if not session_id:
            raise RuntimeError("Failed to create OpenCode session: missing id in response")
        logger.info("OpenCode session created: %s", session_id)
        return session_id

    def abort(self, sandbox: SandboxClient, session_id: str) -> None:
        """Interrupt the session's in-flight turn."""
        self._api(sandbox, f"/api/session/{session_id}/interrupt", method="POST", data={}, timeout=5)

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
        """Send a prompt, monitor its v2 event stream, and return normalized TurnData."""
        msgs_before = self._get_messages(sandbox, session_id)
        prev_count = len(msgs_before)
        tokens_before = self._session_tokens(sandbox, session_id)
        step_start_iso = datetime.now(timezone.utc).isoformat()

        script_template = r'''import json, sys, time, threading, urllib.request, urllib.error
__OC_REPETITION_GUARD__

BASE_URL = 'http://127.0.0.1:__OC_PORT__'
SESSION_ID = __OC_SESSION_ID__
AUTH_HEADERS = __OC_AUTH__
DEFAULT_ANSWER = __OC_DEFAULT_ANSWER__
NUDGE_THRESHOLD = __OC_NUDGE_THRESHOLD__

def request_json(path, method='GET', data=None, timeout=10.0):
    payload = json.dumps(data).encode('utf-8') if data is not None else None
    headers = dict(AUTH_HEADERS)
    if payload is not None:
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(BASE_URL + path, data=payload, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    return json.loads(body.decode('utf-8')) if body.strip() else None

def abort_session():
    try:
        request_json(f'/api/session/{SESSION_ID}/interrupt', method='POST', data={}, timeout=5.0)
    except Exception as e:
        sys.stderr.write(f"[abort] failed: {e}\n")

def content_text(content):
    if not isinstance(content, list):
        return ''
    return ''.join(
        block.get('text', '')
        for block in content
        if isinstance(block, dict) and block.get('type') == 'text' and isinstance(block.get('text'), str)
    )

done_event = threading.Event()
connected_event = threading.Event()
activity_lock = threading.Lock()
last_activity_time = time.time()
output_lock = threading.Lock()
output_state = {'tail': '', 'sample': None, 'aborted': False}
state_lock = threading.Lock()
tool_names = {}
tool_inputs = {}
running_tools = {}
completed_tools = []
execution_error = None
model_state = {'active': False}

def mark_activity():
    global last_activity_time
    with activity_lock:
        last_activity_time = time.time()

def handle_tool_done(data, success):
    call_id = data.get('id') or ''
    with state_lock:
        name = tool_names.get(call_id) or data.get('name') or 'tool'
        tool_input = tool_inputs.get(call_id)
        running_tools.pop(call_id, None)
        output = content_text(data.get('content'))
        if not success and not output:
            output = json.dumps(data.get('error'), default=str)
        completed_tools.append({'tool': name, 'input': tool_input, 'output': output})

def sse_watcher():
    global execution_error
    url = BASE_URL + '/api/event'
    while not done_event.is_set():
        try:
            req = urllib.request.Request(url, headers={**AUTH_HEADERS, 'Accept': 'text/event-stream'})
            with urllib.request.urlopen(req, timeout=5) as stream:
                connected_event.set()
                while not done_event.is_set():
                    line = stream.readline()
                    if not line:
                        break
                    stripped = line.strip()
                    if not stripped.startswith(b'data:'):
                        continue
                    try:
                        event = json.loads(stripped[5:].decode('utf-8', 'ignore'))
                    except Exception:
                        continue
                    event_type = event.get('type') or ''
                    data = event.get('data') or {}
                    if not isinstance(data, dict):
                        continue
                    event_session = data.get('sessionID')
                    if not event_session and isinstance(data.get('form'), dict):
                        event_session = data['form'].get('sessionID')
                    if event_session != SESSION_ID:
                        continue
                    mark_activity()

                    if event_type == 'session.text.delta':
                        delta = data.get('delta') or ''
                        if not delta:
                            continue
                        with output_lock:
                            output_state['tail'] = (output_state['tail'] + delta)[-1200:]
                            if output_state['sample'] is None and _is_degenerate_output(output_state['tail']):
                                output_state['sample'] = output_state['tail'][-1200:]
                            sample = output_state['sample']
                            should_abort = sample is not None and not output_state['aborted']
                            if should_abort:
                                output_state['aborted'] = True
                        if should_abort:
                            sys.stderr.write("[repetition] Degenerate output detected; aborting session\n")
                            abort_session()
                    elif event_type == 'session.tool.input.started':
                        call_id = data.get('id') or ''
                        with state_lock:
                            tool_names[call_id] = data.get('name') or 'tool'
                    elif event_type == 'session.tool.called':
                        call_id = data.get('id') or ''
                        with state_lock:
                            running_tools[call_id] = time.time()
                            tool_inputs[call_id] = data.get('input')
                    elif event_type == 'session.tool.success':
                        handle_tool_done(data, True)
                    elif event_type == 'session.tool.failed':
                        handle_tool_done(data, False)
                    elif event_type == 'form.created':
                        answer_form(data.get('form') or {})
                    elif event_type == 'session.execution.started':
                        with state_lock:
                            model_state['active'] = True
                    elif event_type in ('session.execution.succeeded', 'session.execution.failed', 'session.execution.interrupted'):
                        with state_lock:
                            model_state['active'] = False
                            if event_type != 'session.execution.succeeded':
                                execution_error = data.get('error') if event_type == 'session.execution.failed' else None
                        done_event.set()
        except Exception:
            if done_event.is_set():
                break
            time.sleep(1.0)

def answer_form(form):
    form_id = form.get('id') if isinstance(form, dict) else None
    if not form_id:
        return
    answer = {}
    for field in form.get('fields') or []:
        if not isinstance(field, dict):
            continue
        key = field.get('key')
        if not key:
            continue
        field_type = field.get('type')
        if 'default' in field:
            answer[key] = field['default']
        elif field_type == 'boolean':
            answer[key] = True
        elif field_type in ('integer', 'number'):
            answer[key] = 1
        elif field_type == 'multiselect':
            options = field.get('options') or []
            answer[key] = [options[0]['value']] if options else []
        elif field_type == 'string':
            options = field.get('options') or []
            answer[key] = options[0]['value'] if options else DEFAULT_ANSWER
        else:
            answer[key] = DEFAULT_ANSWER
    try:
        request_json(
            f'/api/session/{SESSION_ID}/form/{form_id}/reply',
            method='POST',
            data={'answer': answer},
            timeout=5.0,
        )
    except Exception as e:
        sys.stderr.write(f"[form] reply failed for {form_id}: {e}\n")
        return
    mark_activity()
    sys.stderr.write(f"[form] replied to {form_id}\n")

t_sse = threading.Thread(target=sse_watcher, daemon=True)
t_sse.start()
connected_event.wait(timeout=5.0)

payload = json.loads(sys.stdin.read())
try:
    request_json(
        f'/api/session/{SESSION_ID}/prompt',
        method='POST',
        data={'text': payload['text']},
        timeout=30.0,
    )
except urllib.error.HTTPError as e:
    body = e.read().decode('utf-8', 'replace')
    print(f"HTTP_ERROR:{e.code}:{body}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    message = str(e)
    if any(pattern in message.lower() for pattern in ('connect: no route to host', 'connection refused', 'dial tcp', 'ehostunreach', 'econnrefused', 'network is unreachable')):
        print(f"NETWORK_ERROR:{message}", file=sys.stderr)
    else:
        print(f"ERROR:{message}", file=sys.stderr)
    sys.exit(1)

start_time = time.time()
last_tool_signature = None
repeated_tool_count = 0

while not done_event.wait(timeout=1.0):
    now = time.time()

    with output_lock:
        sample = output_state.get('sample')
    if sample is not None:
        print("ERROR:Degenerate repetitive output detected: " + repr(sample), file=sys.stderr)
        sys.exit(1)

    with state_lock:
        new_tools = list(completed_tools)
        completed_tools.clear()
        running_snapshot = dict(running_tools)
        model_active = model_state['active']

    for result in new_tools:
        signature = json.dumps([result['tool'], result['input'], result['output']], sort_keys=True, default=str)
        if signature == last_tool_signature:
            repeated_tool_count += 1
        else:
            last_tool_signature = signature
            repeated_tool_count = 1
        if repeated_tool_count >= NUDGE_THRESHOLD:
            intervention = {
                'tool': result['tool'],
                'input': result['input'] if isinstance(result['input'], str) else json.dumps(result['input'], default=str),
                'output': result['output'] if isinstance(result['output'], str) else json.dumps(result['output'], default=str),
            }
            sys.stderr.write(f"[nudge] Same tool result repeated {repeated_tool_count}x; aborting and nudging\n")
            abort_session()
            time.sleep(0.5)
            print("__JSON_START__" + json.dumps({'intervention': intervention}) + "__JSON_END__")
            sys.exit(0)

    with activity_lock:
        idle_elapsed = now - last_activity_time
    total_elapsed = now - start_time

    if total_elapsed > __OC_TIMEOUT__:
        print(f"TIMEOUT:Step execution exceeded maximum ceiling of {int(__OC_TIMEOUT__ // 60)} minutes ({total_elapsed:.1f}s elapsed)", file=sys.stderr)
        sys.exit(1)

    if running_snapshot:
        oldest_tool = min(running_snapshot.values())
        if now - oldest_tool > __OC_TOOL_TIMEOUT__:
            print(f"TIMEOUT:Tool execution exceeded {__OC_TOOL_TIMEOUT__}s without completing", file=sys.stderr)
            sys.exit(1)
    elif not model_active and idle_elapsed > __OC_IDLE_TIMEOUT__:
        print(f"TIMEOUT:Agent stalled: No activity received for {idle_elapsed:.1f}s (idle timeout of {int(__OC_IDLE_TIMEOUT__)}s based on max prefill)", file=sys.stderr)
        sys.exit(1)

with state_lock:
    error = execution_error
if error is not None:
    message = json.dumps(error, default=str) if not isinstance(error, str) else error
    print(f"ERROR:{message}", file=sys.stderr)
    sys.exit(1)

print("__JSON_START__{}__JSON_END__")
'''
        script = (
            script_template
            .replace("__OC_REPETITION_GUARD__", REPETITION_GUARD_SOURCE)
            .replace("__OC_PORT__", str(self.port))
            .replace("__OC_SESSION_ID__", repr(session_id))
            .replace("__OC_AUTH__", repr(self._auth_headers))
            .replace("__OC_DEFAULT_ANSWER__", repr(DEFAULT_QUESTION_ANSWER))
            .replace("__OC_NUDGE_THRESHOLD__", str(DEFAULT_NUDGE_REPEAT_THRESHOLD))
            .replace("__OC_IDLE_TIMEOUT__", str(int(idle_timeout)))
            .replace("__OC_TOOL_TIMEOUT__", str(int(tool_timeout)))
            .replace("__OC_TIMEOUT__", str(int(timeout)))
        )
        agent_response = sandbox.exec_python_json(
            script,
            stdin=json.dumps({"text": prompt}),
            label="OpenCode message",
        )
        intervention = agent_response.get("intervention") if isinstance(agent_response, dict) else None
        tokens_after = self._session_tokens(sandbox, session_id)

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
        if tokens_before is not None and tokens_after is not None:
            turn.tokens_in = max(0, tokens_after[0] - tokens_before[0])
            turn.tokens_out = max(0, tokens_after[1] - tokens_before[1])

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
            response = self._api(sandbox, f"/api/session/{session_id}")
            session = response.get("data") if isinstance(response, dict) else None
            if not isinstance(session, dict):
                return {}
            directory = (session.get("location") or {}).get("directory")
            if directory and "directory" not in session:
                session = {**session, "directory": directory}
            session.setdefault("path", session.get("subpath", ""))
            if self._server_version:
                session.setdefault("version", self._server_version)
            return session
        except Exception as e:
            logger.warning("Could not retrieve OpenCode session info: %s", e)
            return {}

    def get_all_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve full message history."""
        return self._get_messages(sandbox, session_id)

    def get_server_log(self, sandbox: SandboxClient) -> str:
        """Retrieve the OpenCode server log if available."""
        server_log = sandbox.read_file(self._log_path)
        return f"=== OpenCode Server Log ===\n{server_log}" if server_log else ""

    @property
    def server_log_filename(self) -> str:
        return "opencode_server.log"

    # ----- Internal helpers -----

    def _api(self, sandbox: SandboxClient, path: str, **kwargs: Any) -> Any:
        """Call the authenticated OpenCode v2 API."""
        return sandbox.api_request(self.port, path, headers=self._auth_headers, **kwargs)

    def _session_tokens(self, sandbox: SandboxClient, session_id: str) -> tuple[int, int] | None:
        """Return cumulative (input, output+reasoning) tokens for a session."""
        try:
            response = self._api(sandbox, f"/api/session/{session_id}")
        except Exception:
            return None
        session = response.get("data") if isinstance(response, dict) else None
        tokens = (session or {}).get("tokens") or {}
        return (
            int(tokens.get("input") or 0),
            int(tokens.get("output") or 0) + int(tokens.get("reasoning") or 0),
        )

    def _get_messages(self, sandbox: SandboxClient, session_id: str) -> list[dict[str, Any]]:
        """Retrieve every message from an OpenCode session, following pagination."""
        messages: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            if cursor:
                path = f"/api/session/{session_id}/message?cursor={quote(cursor, safe='')}"
            else:
                path = f"/api/session/{session_id}/message?order=asc&limit=200"
            try:
                response = self._api(sandbox, path)
            except Exception:
                return messages
            batch = response.get("data") if isinstance(response, dict) else None
            if not isinstance(batch, list):
                return messages
            messages.extend(batch)
            next_cursor = (response.get("cursor") or {}).get("next") if isinstance(response, dict) else None
            if not batch or not next_cursor or next_cursor in seen_cursors:
                return messages
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def _write_config(
        self,
        sandbox: SandboxClient,
        model_id: str,
        llm_base_url: str,
        max_context: int = DEFAULT_CONTEXT_WINDOW,
        reasoning_effort: str | None = None,
        thinking_token_budget: int | None = None,
        mcp_servers: dict[str, Any] | None = None,
    ) -> None:
        """Write the OpenCode v2 configuration inside the sandbox."""
        buffer_percent = int(DEFAULT_COMPACTION_CONTEXT_FRACTION * 100)
        reserve = compaction_reserve_tokens(max_context)
        logger.info(
            "OpenCode compaction: %d%% buffer (triggers at %d / %d tokens)",
            buffer_percent, max_context - reserve, max_context,
        )
        config_data: dict[str, Any] = {
            "$schema": "https://opencode.ai/config.json",
            "share": "disabled",
            "permissions": [{"action": "*", "resource": "*", "effect": "allow"}],
            "compaction": {
                "auto": True,
                "buffer": f"{buffer_percent}%",
                "keep": {"tokens": DEFAULT_COMPACTION_KEEP_RECENT_TOKENS},
            },
            "providers": {
                self.provider_id: {
                    "name": self.provider_id,
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": llm_base_url},
                    "models": {
                        model_id: _build_model_entry(
                            model_id, max_context, reasoning_effort, thinking_token_budget
                        ),
                    },
                },
            },
        }
        if mcp_servers:
            config_data["mcp"] = {
                "servers": {
                    name: {
                        "type": "local",
                        "command": [spec["command"], *spec.get("args", [])],
                        "environment": spec.get("env", {}),
                    }
                    for name, spec in mcp_servers.items()
                },
            }
        config_json = json.dumps(config_data, indent=2)
        setup_cmd = f"mkdir -p ~/.config/opencode && cat << 'EOF' > ~/.config/opencode/opencode.json\n{config_json}\nEOF"
        sandbox.exec(setup_cmd)

    def _start_server(self, sandbox: SandboxClient, workspace: str) -> None:
        """Start the OpenCode v2 server and wait for it to become responsive."""
        logger.info("Starting OpenCode server in %s on port %d...", workspace, self.port)
        start_cmd = (
            f"killall opencode 2>/dev/null || true; "
            f"mkdir -p $(dirname '{self._log_path}'); "
            f"export PATH=$HOME/.opencode/bin:$HOME/.local/bin:$PATH; "
            f"export OPENCODE_SERVER_PASSWORD={shlex.quote(self._server_password)}; "
            f"export OPENCODE_DISABLE_MODELS_FETCH=1; "
            f"export OPENCODE_DISABLE_AUTOUPDATE=1; "
            f"cd {workspace} && (nohup opencode serve --port {self.port} --hostname 0.0.0.0 "
            f"--print-logs --log-level debug </dev/null >{self._log_path} 2>&1 & disown)"
        )
        sandbox.exec(agent_exec(start_cmd), user="root")

        check_script = f"""import urllib.request, sys
headers = {self._auth_headers!r}
try:
    req = urllib.request.Request('http://127.0.0.1:{self.port}/api/info', headers=headers)
    with urllib.request.urlopen(req, timeout=1) as resp:
        sys.exit(0 if resp.status == 200 else 1)
except Exception:
    sys.exit(1)
"""
        for _ in range(30):
            res = sandbox.exec_python(check_script)
            if res.returncode == 0:
                logger.info("✓ OpenCode server responsive at http://127.0.0.1:%d", self.port)
                try:
                    info = self._api(sandbox, "/api/info")
                    self._server_version = str(info.get("version") or "")
                except Exception:
                    self._server_version = ""
                return
            time.sleep(0.5)

        log_content = sandbox.read_file(self._log_path, max_lines=100)
        logger.error("OpenCode server failed to start. Logs:\n%s", log_content)
        raise RuntimeError("OpenCode server failed to start inside sandbox.")

    def _parse_turn(self, step_messages: list[dict], step_start_iso: str) -> TurnData:
        """Parse OpenCode v2 messages into normalized TurnData."""
        turn = TurnData(raw_messages=step_messages)

        for msg in step_messages:
            msg_type = msg.get("type")
            msg_time = msg.get("time") or {}
            msg_created = msg_time.get("created")
            msg_iso = (
                datetime.fromtimestamp(msg_created / 1000.0, timezone.utc).isoformat()
                if msg_created else step_start_iso
            )

            if msg_type == "assistant":
                for part in msg.get("content") or []:
                    p_type = part.get("type")

                    if p_type == "reasoning" and part.get("text"):
                        text = part["text"]
                        turn.reasoning.append(text)
                        turn.events.append({"type": "reasoning", "timestamp": msg_iso, "content": text})

                    elif p_type == "text" and part.get("text"):
                        text = part["text"]
                        turn.text.append(text)
                        turn.events.append({"type": "response", "timestamp": msg_iso, "content": text})

                    elif p_type == "tool":
                        state = part.get("state") or {}
                        tool_time = part.get("time") or {}
                        start_ms = tool_time.get("ran") or tool_time.get("created")
                        end_ms = tool_time.get("completed")
                        duration_ms = end_ms - start_ms if start_ms and end_ms else None
                        tool_iso = (
                            datetime.fromtimestamp(start_ms / 1000.0, timezone.utc).isoformat()
                            if start_ms else msg_iso
                        )
                        output = state.get("output")
                        if output is None:
                            output = _content_text(state.get("content"))
                        if output == "" and state.get("error"):
                            output = state["error"]

                        exit_code = (state.get("metadata") or {}).get("exit")
                        if exit_code is None:
                            if state.get("status") == "completed":
                                exit_code = 0
                            elif state.get("status") == "error":
                                exit_code = 1
                        tc = ToolCallEvent(
                            tool=part.get("name", ""),
                            call_id=part.get("id"),
                            status=state.get("status"),
                            input=state.get("input"),
                            output=output,
                            exit_code=exit_code,
                            duration_ms=duration_ms,
                            timestamp=tool_iso,
                        )
                        turn.tool_calls.append(tc)
                        turn.events.append({"type": "tool", "timestamp": tool_iso, "data": tc.to_dict()})

                msg_toks = msg.get("tokens") or {}
                if msg_toks:
                    m_in = int(msg_toks.get("input") or 0)
                    m_out = int(msg_toks.get("output") or 0) + int(msg_toks.get("reasoning") or 0)
                    turn.tokens_in += m_in
                    turn.tokens_out += m_out
                    turn.peak_context_tokens = max(turn.peak_context_tokens, m_in + m_out)

            elif msg_type == "compaction":
                if msg.get("status") != "running":
                    turn.compactions.append({
                        "timestamp": msg_iso,
                        "reason": msg.get("reason"),
                        "summary": msg.get("summary") or "",
                        "details": msg,
                    })

        # Promote final reasoning to response if no explicit text was emitted
        if not turn.text and turn.reasoning:
            for i in range(len(turn.events) - 1, -1, -1):
                if turn.events[i]["type"] == "reasoning":
                    turn.events[i]["type"] = "response"
                    turn.text.append(turn.events[i]["content"])
                    break

        return turn
