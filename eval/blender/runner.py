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
EXTRA_BODY = json.loads(os.environ.get("MODEL_EXTRA_BODY", "{}"))

DEFAULT_SYSTEM_PROMPT = """You are an expert Blender technical artist controlling Blender exclusively through MCP tools.
Your first action must be a call to execute_blender_code containing one complete bpy script that performs the task.
Do not narrate, explain, or ask questions. After the tool result confirms success, reply DONE."""

SYSTEM_PROMPT = os.environ.get("BLENDER_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT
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


def chat(messages: list[dict], tools: list[dict], tool_choice: str) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": 0,
        "max_tokens": 4096,
    }
    payload.update(EXTRA_BODY)
    request = urllib.request.Request(
        f"{MODEL_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def assistant_message(message: dict) -> dict:
    entry = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        entry["tool_calls"] = message["tool_calls"]
    return entry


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

            for _ in range(MAX_TURNS):
                response = await asyncio.to_thread(chat, messages, tool_defs, "required" if tool_calls_total == 0 else "auto")
                usage = response.get("usage") or {}
                tokens_in += int(usage.get("prompt_tokens") or 0)
                tokens_out += int(usage.get("completion_tokens") or 0)
                message = response["choices"][0]["message"]
                messages.append(assistant_message(message))
                transcript.append({"role": "assistant", "content": message.get("content"),
                                   "tool_calls": message.get("tool_calls")})

                calls = message.get("tool_calls") or []
                if not calls:
                    if nudges < 2:
                        nudges += 1
                        nudge = "Use the execute_blender_code tool to apply the scene changes."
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

    report = {
        "model": MODEL_LABEL,
        "model_id": MODEL_ID,
        "tool_calls": tool_calls_total,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "transcript": transcript,
    }
    (WORK_DIR / "model_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "model": MODEL_LABEL,
        "tool_calls": tool_calls_total,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }))


if __name__ == "__main__":
    asyncio.run(main())
