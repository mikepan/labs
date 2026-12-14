#!/usr/bin/env python3
"""Independent checks for the classroom Principled-BSDF conversion."""

from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
import numpy as np

WORK = Path(os.environ["BLENDER_WORK"])
REFERENCE = Path(os.environ["BLENDER_REFERENCE"])
TEST_RENDER = WORK / "shader_test.png"

EXPECTED_LIBRARIES = sorted([
    "//assets/books/books.blend",
    "//assets/chairs/chairs.blend",
    "//assets/coatStand/coatStand.blend",
    "//assets/desks/desks.blend",
    "//assets/dustBin/dustBin.blend",
    "//assets/lamps/lamps.blend",
    "//assets/officeSupplies/officeSupplies.blend",
    "//assets/radiator/radiator.blend",
    "//assets/suitcase/suitcase.blend",
    "//assets/wallClock/wallClock.blend",
    "//assets/wastes/wastes.blend",
])
EXPECTED_MATERIALS_PER_ASSET = {
    "books": 5,
    "chairs": 3,
    "coatStand": 2,
    "desks": 8,
    "dustBin": 3,
    "lamps": 6,
    "officeSupplies": 10,
    "radiator": 1,
    "suitcase": 2,
    "wallClock": 4,
    "wastes": 1,
}
EXPECTED_POLYGONS = 308289
EXPECTED_OBJECTS = 304
EXPECTED_INSTANCES = 56
MIN_LINKED_MATERIALS = 40
MIN_LINKED_COLLECTIONS = 17
MIN_LINKED_OBJECTS = 117
RENDER_WIDTH = 1280
RENDER_HEIGHT = 720
RMSE_LIMIT = 0.12

LEGACY_SHADERS = {
    "ShaderNodeBsdfDiffuse",
    "ShaderNodeBsdfGlossy",
    "ShaderNodeBsdfAnisotropic",
    "ShaderNodeBsdfGlass",
    "ShaderNodeBsdfTranslucent",
    "ShaderNodeBsdfTransparent",
    "ShaderNodeBsdfEmission",
    "ShaderNodeEmission",
    "ShaderNodeMixShader",
}

checks: list[dict] = []


def check(name: str, condition: bool, detail: object) -> None:
    checks.append({"name": name, "passed": bool(condition), "detail": detail})


def material_problems(materials) -> list[str]:
    problems = []
    for material in materials:
        if not material.use_nodes or not material.node_tree:
            problems.append(f"{material.name}: no node tree")
            continue
        nodes = material.node_tree.nodes
        principled = [node for node in nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"]
        legacy = [node.name for node in nodes if node.bl_idname in LEGACY_SHADERS]
        if len(principled) != 1:
            problems.append(f"{material.name}: {len(principled)} Principled nodes")
        if legacy:
            problems.append(f"{material.name}: legacy {', '.join(legacy[:3])}")
        if principled:
            outputs = [node for node in nodes if node.bl_idname == "ShaderNodeOutputMaterial"]
            connected = any(
                output.inputs["Surface"].is_linked
                and output.inputs["Surface"].links[0].from_node == principled[0]
                for output in outputs
            )
            if not connected:
                problems.append(f"{material.name}: Principled not connected to output")
    return problems


def group_problems() -> list[str]:
    problems = []
    for group in bpy.data.node_groups:
        if group.bl_idname != "ShaderNodeTree":
            continue
        legacy = [node.name for node in group.nodes if node.bl_idname in LEGACY_SHADERS]
        if legacy:
            problems.append(f"{group.name}: {', '.join(legacy[:3])}")
    return problems


def image_path(image) -> Path:
    if image.library and image.filepath.startswith("//"):
        library = Path(bpy.path.abspath(image.library.filepath))
        return (library.parent / image.filepath[2:]).resolve()
    return Path(bpy.path.abspath(image.filepath))


def missing_images() -> list[str]:
    missing = []
    for image in bpy.data.images:
        if image.source != "FILE" or not image.filepath:
            continue
        # books.blend already ships with this missing texture; it is not a
        # reference break introduced by the conversion.
        if image.filepath.endswith("livre2/livre2.jpg"):
            continue
        if not image_path(image).is_file():
            missing.append(f"{image.name} -> {image.filepath}")
    return missing


def load_pixels(path: Path) -> tuple[int, int, np.ndarray]:
    image = bpy.data.images.load(str(path), check_existing=False)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return width, height, pixels.reshape(height, width, 4)


def render_test_shot(scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.use_compositing = False
    scene.render.resolution_x = RENDER_WIDTH
    scene.render.resolution_y = RENDER_HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(TEST_RENDER)
    bpy.ops.render.render(write_still=True)


scene = bpy.data.scenes.get("_mainScene")
scene_names = sorted(item.name for item in bpy.data.scenes)
check("_mainScene present", scene is not None, scene_names)
check("Scenes intact", scene_names == ["_mainScene", "dustParticules", "volumeLight"], scene_names)
if scene is None:
    (WORK / "verify.json").write_text(json.dumps({"checks": checks}, indent=2))
    raise SystemExit(1)

bpy.context.window.scene = scene
main_materials = list(bpy.data.materials)
main_path = Path(bpy.data.filepath)

libraries = sorted(library.filepath for library in bpy.data.libraries)
check("Libraries intact", libraries == EXPECTED_LIBRARIES, libraries)

library_paths = [Path(bpy.path.abspath(library.filepath)) for library in bpy.data.libraries]
missing_libraries = [str(path) for path in library_paths if not path.is_file()]
check("Library files exist", not missing_libraries, missing_libraries)

check("Scene objects intact", len(scene.objects) == EXPECTED_OBJECTS, len(scene.objects))
check("Render camera intact", scene.camera is not None and scene.camera.name == "renderCam",
      scene.camera.name if scene.camera else None)
instances = sum(1 for obj in scene.objects if obj.instance_type == "COLLECTION")
check("Collection instances intact", instances == EXPECTED_INSTANCES, instances)

depsgraph = scene.view_layers[0].depsgraph
polygons = sum(
    len(instance.object.data.polygons)
    for instance in depsgraph.object_instances
    if instance.object.type == "MESH" and instance.object.data
)
check("Polygon count intact", polygons == EXPECTED_POLYGONS, polygons)

main_missing = missing_images()
check("Main textures resolve", not main_missing, main_missing[:5])

linked_materials = sum(1 for material in main_materials if material.library)
linked_collections = sum(1 for collection in bpy.data.collections if collection.library)
linked_objects = sum(1 for obj in bpy.data.objects if obj.library)
check("Linked materials preserved", linked_materials >= MIN_LINKED_MATERIALS, linked_materials)
check("Linked collections preserved", linked_collections >= MIN_LINKED_COLLECTIONS, linked_collections)
check("Linked objects preserved", linked_objects >= MIN_LINKED_OBJECTS, linked_objects)

main_problems = material_problems(main_materials)
main_principled = sum(
    len([node for node in material.node_tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"])
    for material in main_materials
    if material.use_nodes and material.node_tree
)
check("Main materials converted", not main_problems, main_problems[:6])
check("Main shader groups converted", not group_problems(), group_problems()[:6])
check("Main Principled count", main_principled == len(main_materials),
      f"{main_principled} Principled / {len(main_materials)} materials")

render_error = ""
try:
    render_test_shot(scene)
except Exception as error:  # noqa: BLE001
    render_error = str(error)
check("Test render written", TEST_RENDER.is_file(), render_error or str(TEST_RENDER))

test_pixels = None
if TEST_RENDER.is_file():
    width, height, test_pixels = load_pixels(TEST_RENDER)
    luminance = test_pixels[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mean = float(luminance.mean())
    stddev = float(luminance.std())
    check("Render not blank", stddev > 0.01 and mean > 0.01,
          {"mean": round(mean, 4), "stddev": round(stddev, 4)})
else:
    check("Render not blank", False, "no render")

if test_pixels is not None and REFERENCE.is_file():
    ref_width, ref_height, ref_pixels = load_pixels(REFERENCE)
    if (ref_width, ref_height) != (width, height):
        check("Reference match", False,
              f"size {width}x{height} vs reference {ref_width}x{ref_height}")
    else:
        delta = test_pixels[:, :, :3] - ref_pixels[:, :, :3]
        rmse = float(np.sqrt(np.mean(delta * delta)))
        check("Reference match", rmse <= RMSE_LIMIT, f"RMSE {rmse:.4f} (limit {RMSE_LIMIT})")
else:
    check("Reference match", False, "reference image missing")

asset_problems: list[str] = []
all_materials = len(main_materials)
all_principled = main_principled
for library_path in library_paths:
    if not library_path.is_file():
        check(f"{library_path.stem}.blend converted", False, "file missing")
        asset_problems.append(f"{library_path.stem}: file missing")
        continue
    try:
        bpy.ops.wm.open_mainfile(filepath=str(library_path))
    except Exception as error:  # noqa: BLE001
        check(f"{library_path.stem}.blend converted", False, str(error))
        asset_problems.append(f"{library_path.stem}: {error}")
        continue
    materials = list(bpy.data.materials)
    expected = EXPECTED_MATERIALS_PER_ASSET.get(library_path.stem)
    problems = material_problems(materials)
    problems.extend(group_problems())
    if expected is not None and len(materials) != expected:
        problems.append(f"{len(materials)} materials, expected {expected}")
    image_problems = missing_images()
    if image_problems:
        problems.extend(image_problems)
    asset_problems.extend(f"{library_path.stem}: {problem}" for problem in problems)
    check(f"{library_path.stem}.blend converted", not problems, problems[:5])
    all_materials += len(materials)
    all_principled += sum(
        len([node for node in material.node_tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"])
        for material in materials
        if material.use_nodes and material.node_tree
    )

check("All asset files converted", not asset_problems, asset_problems[:8])
check("Principled count matches materials", all_principled == all_materials,
      f"{all_principled} Principled / {all_materials} materials across {len(library_paths) + 1} files")

report = {
    "file": str(main_path),
    "checks": checks,
}
(WORK / "verify.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
