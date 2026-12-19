"""Agentic classroom Principled-BSDF conversion benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from eval.tests.framework import CheckResult, Step, Test, custom_check


WORKSPACE = "/home/agent/workspace"
VERIFIER_PATH = "/tmp/blender_verify_scene.py"
REFERENCE_PATH = f"{WORKSPACE}/shader_reference.png"
CURRENT_FILE = Path(__file__).resolve()
TEST_DATA = CURRENT_FILE.parents[2] / "data"
VERIFIER_SOURCE = CURRENT_FILE.parents[2] / "blender" / "shader_verify.py"
REFERENCE_SOURCE = CURRENT_FILE.parents[2] / "blender" / "shader_reference.png"

PROMPT = """
The classroom project is in the workspace at `classroom/classroom.blend`. It uses linked asset libraries under `classroom/assets/` and textures under `classroom/textures/`. Its materials were authored for Blender 2.79 and doens't usep principled shader.

Upgrade every surface material in the classroom scene and in every linked asset file to Principled BSDF while preserving the existing intend and look. Use Blender MCP.

- Keep the existing library links. Do not append, make local, duplicate or replace linked assets. Keep library paths relative.
- Remove the legacy surface shaders (Diffuse, Glossy/Anisotropic, Glass, Emission, Transparent, Translucent and Mix Shader) from every material.- Use exactly one Principled BSDF per material, connected directly to the material output.
- Save every `.blend` file you edit. The linked asset files own their materials, so changes there must be saved in those files.
- Re-save the main `classroom.blend` after the asset files.
- No need to edit other scenes. Just the primary scene.
"""


def validate_shader_conversion(workspace_dir: str) -> CheckResult:
    """Run the hidden Blender verifier and return its weighted 10-point score as credit."""
    workspace = Path(workspace_dir)
    verifier_output = workspace / "verify.json"
    env = os.environ.copy()
    env["BLENDER_WORK"] = str(workspace)
    env["BLENDER_REFERENCE"] = REFERENCE_PATH
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"

    command = [
        "blender", "--background", "-noaudio", "--disable-autoexec",
        "--gpu-backend", "opengl", str(workspace / "classroom" / "classroom.blend"),
        "--python", VERIFIER_PATH,
    ]
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return CheckResult(False, "Blender verifier timed out after 1800s")
    except Exception as error:  # noqa: BLE001
        return CheckResult(False, f"Could not run Blender verifier: {error}")

    if not verifier_output.is_file():
        message = (result.stderr or result.stdout or "verifier produced no report").strip()
        return CheckResult(False, f"Blender verifier did not write verify.json: {message[-1000:]}")

    report = json.loads(verifier_output.read_text(encoding="utf-8"))
    score = float(report.get("score", {}).get("earned_score", 0.0))
    max_score = float(report.get("score", {}).get("max_score", 10.0))
    checks = report.get("checks", [])
    passed_checks = sum(1 for check in checks if check.get("passed"))
    credit = min(max(score / max_score, 0.0), 1.0) if max_score else 0.0
    return CheckResult(
        passed=score > 0,
        message=(
            f"Shader conversion score: {score:.2f}/{max_score:.2f} "
            f"({passed_checks}/{len(checks)} checks passed)"
        ),
        details={"checks": checks, "verifier_exit_code": result.returncode},
        credit=credit,
    )


TEST = Test(
    name="blender_shader",
    assets_path=str(TEST_DATA),
    setup=[
        "python3 -c 'import subprocess; f=open(\"/tmp/blender_mcp_bridge.log\",\"w\"); subprocess.Popen([\"blender-mcp-bridge\"], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); f.close()'",
        "for i in $(seq 1 120); do (exec 3<>/dev/tcp/127.0.0.1/9876) 2>/dev/null && break; sleep 0.5; done",
    ],
    mcp_servers={
        "blender": {
            "command": "/usr/local/bin/blender-mcp",
            "args": [],
            "env": {"BLENDER_MCP_PORT": "9876"},
        }
    },
    steps=[
        Step(
            name="Classroom Principled shader conversion",
            prompt=PROMPT,
            checks=[custom_check(validate_shader_conversion)],
            point=10,
            timeout_seconds=7200,
            verification_assets={
                VERIFIER_PATH: str(VERIFIER_SOURCE),
                REFERENCE_PATH: str(REFERENCE_SOURCE),
            },
        )
    ],
)
