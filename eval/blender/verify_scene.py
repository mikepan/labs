#!/usr/bin/env python3
"""Independent checks for the blockout smoke scene and EEVEE render."""

from __future__ import annotations

import array
import json
import math
import os
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

WORK_DIR = Path(os.environ["BLENDER_WORK"])
SCENE = WORK_DIR / "scene.blend"
RENDER = WORK_DIR / "eevee.png"

checks: list[dict] = []


def check(name: str, condition: bool, detail: object) -> None:
    checks.append({"name": name, "passed": bool(condition), "detail": detail})


def close(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(float(a) - b) <= tol


def vector_close(values, expected, tol: float = 1e-3) -> bool:
    return len(values) == len(expected) and all(close(a, b, tol) for a, b in zip(values, expected))


bpy.ops.wm.open_mainfile(filepath=str(SCENE))
bpy.context.view_layer.update()
scene = bpy.context.scene
objects = bpy.data.objects

expected = {
    "Blockout_Base": {"type": "MESH", "dimensions": (2, 2, 2), "location": (0, 0, 1)},
    "Blockout_Orb": {"type": "MESH", "dimensions": (1, 1, 1), "location": (2, 0, 1)},
    "Blockout_Rod": {"type": "MESH", "dimensions": (0.8, 0.8, 1), "location": (-2, 0, 0.5)},
    "ShotCam": {"type": "CAMERA", "location": (7, -7, 5)},
    "KeySun": {"type": "LIGHT", "location": (0, 0, 10)},
}

for name, spec in expected.items():
    obj = objects.get(name)
    check(f"{name} exists", obj is not None, name)
    if obj is None:
        continue
    check(f"{name} type", obj.type == spec["type"], obj.type)
    if "dimensions" in spec:
        check(f"{name} dimensions", vector_close(obj.dimensions, spec["dimensions"]), list(obj.dimensions))
    if "location" in spec:
        check(f"{name} location", vector_close(obj.location, spec["location"]), list(obj.location))

for name in ("Blockout_Base", "Blockout_Rod"):
    obj = objects.get(name)
    if obj:
        min_z = min((obj.matrix_world @ Vector(corner)).z for corner in obj.bound_box)
        check(f"{name} rests on floor", close(min_z, 0.0), min_z)

cam = objects.get("ShotCam")
if cam:
    check("ShotCam lens", close(cam.data.lens, 50.0), cam.data.lens)
    forward = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    target = (Vector((0, 0, 1)) - cam.matrix_world.translation).normalized()
    check("ShotCam aims at target", forward.dot(target) > 0.999, forward.dot(target))
    check("ShotCam is scene camera", scene.camera == cam, scene.camera.name if scene.camera else None)

    for name in ("Blockout_Base", "Blockout_Orb", "Blockout_Rod"):
        obj = objects.get(name)
        if obj:
            center = sum((obj.matrix_world @ Vector(corner) for corner in obj.bound_box), Vector()) / 8.0
            co = world_to_camera_view(scene, cam, center)
            check(f"{name} visible to camera", co.z > 0 and 0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0,
                  [round(co.x, 3), round(co.y, 3), round(co.z, 3)])

sun = objects.get("KeySun")
if sun:
    check("KeySun energy", close(sun.data.energy, 3.0), sun.data.energy)
    check("KeySun rotation", close(sun.rotation_euler.x, math.radians(45), 1e-4), sun.rotation_euler.x)

check("EEVEE engine", "EEVEE" in scene.render.engine, scene.render.engine)
check("render resolution", scene.render.resolution_x == 256 and scene.render.resolution_y == 256,
      [scene.render.resolution_x, scene.render.resolution_y])
check("render exists", RENDER.is_file(), str(RENDER))

if RENDER.is_file():
    image = bpy.data.images.load(str(RENDER), check_existing=False)
    width, height = image.size
    check("render dimensions", width == 256 and height == 256, [width, height])

    pixels = array.array("f", [0.0]) * (width * height * 4)
    image.pixels.foreach_get(pixels)
    luminance = [
        0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]
        for i in range(0, len(pixels), 4)
    ]
    mean = sum(luminance) / len(luminance)
    variance = sum((value - mean) ** 2 for value in luminance) / len(luminance)
    stddev = math.sqrt(variance)
    check("render not blank", stddev > 0.002 and max(luminance) > 0.05, {"mean": mean, "stddev": stddev, "max": max(luminance)})

try:
    scene.render.film_transparent = True
    alpha_path = WORK_DIR / "alpha.png"
    scene.render.filepath = str(alpha_path)
    bpy.ops.render.render(write_still=True)
    alpha_image = bpy.data.images.load(str(alpha_path), check_existing=False)
    alpha_pixels = array.array("f", [0.0]) * (alpha_image.size[0] * alpha_image.size[1] * 4)
    alpha_image.pixels.foreach_get(alpha_pixels)
    alpha_values = alpha_pixels[3::4]
    coverage = sum(1 for value in alpha_values if value > 0.5) / len(alpha_values)
    check("render object coverage", coverage > 0.01, coverage)
except Exception as error:  # noqa: BLE001
    check("render object coverage", False, str(error))

report = {"passed": all(item["passed"] for item in checks), "checks": checks}
(WORK_DIR / "verify.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
sys.exit(0 if report["passed"] else 1)
