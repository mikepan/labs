#!/usr/bin/env python3
"""Run a Blender benchmark prompt through a model using MCP tools."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.request
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

WORK_DIR = Path(os.environ["BLENDER_WORK"])
MODEL_BASE_URL = os.environ.get("MODEL_BASE_URL", "http://spark:8000/v1").rstrip("/")
MODEL_ID = os.environ["MODEL_ID"]
MODEL_LABEL = os.environ.get("MODEL_LABEL", MODEL_ID)
MAX_TURNS = int(os.environ.get("MAX_TURNS", "8"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "4096"))
MAX_OUTPUT_TOKENS_CEILING = int(os.environ.get("MAX_OUTPUT_TOKENS_CEILING", "32768"))
MAX_NUDGES = int(os.environ.get("MAX_NUDGES", "5"))
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("MODEL_REQUEST_TIMEOUT_SECONDS", "1800"))
EXTRA_BODY = json.loads(os.environ.get("MODEL_EXTRA_BODY", "{}"))

SYSTEM_PROMPT = """You are an expert Blender technical artist controlling Blender exclusively through MCP tools.
Your first action must be a call to execute_blender_code containing one complete bpy script that performs the task.
Do not narrate, explain, or ask questions. Never reply with a code block; run code through execute_blender_code."""

USER_PROMPT = os.environ["BLENDER_PROMPT"]
INITIAL_FILE = os.environ.get("BLENDER_INITIAL_FILE", "")
SAVE_SCENE = os.environ.get("BLENDER_SAVE_SCENE", "1") == "1"
RENDER_AFTER = os.environ.get("BLENDER_RENDER_AFTER", "1") == "1"

ALLOWED_TOOLS = {
    "execute_blender_code",
    "get_objects_summary",
    "get_object_detail_summary",
    "render_viewport_to_path",
    "get_blendfile_summary_datablocks",
}


def tool_payload(result) -> dict:
    if getattr(result, "structuredContent", None) is not None:
        payload = result.structuredContent
    else:
        text = "".join(block.text for block in result.content if block.type == "text")
        payload = json.loads(text)
    if isinstance(payload, dict) and set(payload) == {"result"}:
        payload = payload["result"]
    return payload


def chat(messages: list[dict], tools: list[dict], tool_choice: str, max_tokens: int) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    payload.update(EXTRA_BODY)
    request = urllib.request.Request(
        f"{MODEL_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.load(response)


def assistant_message(message: dict) -> dict:
    entry = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        entry["tool_calls"] = message["tool_calls"]
    return entry


def write_report(path: Path, model_label: str, model_id: str, tool_calls: int,
                 nudges: int, tokens_in: int, tokens_out: int,
                 transcript: list[dict], partial: bool) -> None:
    path.write_text(json.dumps({
        "model": model_label,
        "model_id": model_id,
        "tool_calls": tool_calls,
        "nudges": nudges,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "partial": partial,
        "transcript": transcript,
    }, indent=2))


async def main() -> None:
    server = StdioServerParameters(command="blender-mcp", args=[])
    transcript: list[dict] = []
    tool_calls_total = 0
    tokens_in = 0
    tokens_out = 0

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tool_defs = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                }
                for tool in listed.tools
                if tool.name in ALLOWED_TOOLS
            ]

            if INITIAL_FILE:
                open_code = (
                    "import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={INITIAL_FILE!r})\n"
                    "result = {'file': bpy.data.filepath}\n"
                )
                opened = tool_payload(await session.call_tool("execute_blender_code", {"code": open_code}))
                transcript.append({"role": "harness", "name": "open_scene", "content": opened})

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ]
            nudges = 0
            max_tokens = MAX_OUTPUT_TOKENS

            for _ in range(MAX_TURNS):
                response = await asyncio.to_thread(
                    chat, messages, tool_defs,
                    "required" if tool_calls_total == 0 else "auto",
                    max_tokens,
                )
                usage = response.get("usage") or {}
                tokens_in += int(usage.get("prompt_tokens") or 0)
                tokens_out += int(usage.get("completion_tokens") or 0)
                choice = response["choices"][0]
                finish_reason = choice.get("finish_reason")
                message = choice["message"]
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                assistant_entry = assistant_message(message)
                if assistant_entry.get("content") or assistant_entry.get("tool_calls"):
                    messages.append(assistant_entry)
                transcript.append({
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": message.get("tool_calls"),
                    "finish_reason": finish_reason,
                    "reasoning_chars": len(reasoning),
                })

                calls = message.get("tool_calls") or []
                if not calls:
                    if finish_reason == "length":
                        max_tokens = min(max_tokens * 2, MAX_OUTPUT_TOKENS_CEILING)
                    if nudges < MAX_NUDGES:
                        nudges += 1
                        nudge = (
                            "Your previous response did not call a tool. "
                            "Use execute_blender_code to run the Blender code. "
                            "Do not paste code or narrate in your reply."
                        )
                        messages.append({"role": "user", "content": nudge})
                        transcript.append({"role": "user", "content": nudge})
                        continue
                    break

                for call in calls:
                    tool_calls_total += 1
                    name = call["function"]["name"]
                    try:
                        arguments = json.loads(call["function"].get("arguments") or "{}")
                    except json.JSONDecodeError as error:
                        arguments = None
                        output = {"status": "error", "message": f"invalid arguments: {error}"}
                    if arguments is not None:
                        try:
                            output = tool_payload(await session.call_tool(name, arguments))
                        except Exception as error:  # noqa: BLE001
                            output = {"status": "error", "message": str(error)}
                    text = json.dumps(output)[:12000]
                    messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": text})
                    transcript.append({"role": "tool", "name": name, "content": text})

                write_report(
                    WORK_DIR / "model_report.partial.json",
                    MODEL_LABEL, MODEL_ID, tool_calls_total, nudges,
                    tokens_in, tokens_out, transcript, partial=True,
                )

            if SAVE_SCENE:
                save_code = f"""
import bpy
scene = bpy.context.scene
bpy.ops.wm.save_as_mainfile(filepath={str(WORK_DIR / 'scene.blend')!r})
result = {{
    "engine": scene.render.engine,
    "objects": sorted(obj.name for obj in bpy.data.objects),
}}
"""
                save = tool_payload(await session.call_tool("execute_blender_code", {"code": save_code}))
                transcript.append({"role": "harness", "name": "save_scene", "content": save})

            if RENDER_AFTER:
                render_code = """
import bpy
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 256
scene.render.resolution_y = 256
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
if hasattr(scene, "eevee"):
    scene.eevee.taa_render_samples = 8
result = {"engine": scene.render.engine}
"""
                await session.call_tool("execute_blender_code", {"code": render_code})
                render = tool_payload(
                    await session.call_tool("render_viewport_to_path", {"output_path": str(WORK_DIR / "eevee.png")})
                )
                transcript.append({"role": "harness", "name": "render", "content": render})
                render_path = render.get("result", {}).get("filepath")
                if render_path:
                    copy_code = (
                        "import shutil\n"
                        f"shutil.copyfile({render_path!r}, {str(WORK_DIR / 'eevee.png')!r})\n"
                        "result = {'copied': True}\n"
                    )
                    await session.call_tool("execute_blender_code", {"code": copy_code})

    write_report(
        WORK_DIR / "model_report.json",
        MODEL_LABEL, MODEL_ID, tool_calls_total, nudges,
        tokens_in, tokens_out, transcript, partial=False,
    )
    print(json.dumps({
        "model": MODEL_LABEL,
        "tool_calls": tool_calls_total,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }))


if __name__ == "__main__":
    asyncio.run(main())
