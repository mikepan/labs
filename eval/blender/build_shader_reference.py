#!/usr/bin/env python3
"""Render the original classroom scene as the shader-conversion reference.

The reference deliberately keeps the original Blender 2.79 shaders so the
verifier measures the true delta of the Principled conversion.

Usage:
    blender --background --factory-startup /path/classroom/classroom.blend \
        --python eval/blender/build_shader_reference.py -- /path/reference.png
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import bpy

RENDER_WIDTH = 1280
RENDER_HEIGHT = 720


def render_reference(output: Path) -> None:
    scene = bpy.data.scenes["_mainScene"]
    bpy.context.window.scene = scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.use_compositing = False
    scene.render.resolution_x = RENDER_WIDTH
    scene.render.resolution_y = RENDER_HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output)
    started = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"REFERENCE_RENDER_SEC {time.time() - started:.2f}")
    print(f"REFERENCE {output} {RENDER_WIDTH}x{RENDER_HEIGHT}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if len(argv) != 1:
        raise SystemExit("usage: ... -- <reference.png>")
    render_reference(Path(argv[0]))
