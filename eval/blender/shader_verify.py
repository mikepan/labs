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
SCORE_MAX = 10.0
VISUAL_POINTS = 5.0
FULL_CREDIT_RMSE = 0.07
ZERO_CREDIT_RMSE = 0.20
FULL_CREDIT_SSIM = 0.95
ZERO_CREDIT_SSIM = 0.80
SSIM_WINDOW = 8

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
earned_total = 0.0


def award(name: str, earned: float, maximum: float, detail: object) -> None:
    """Record a check with partial credit and keep the weighted totals."""
    global earned_total
    maximum = float(maximum)
    earned = round(max(0.0, min(float(earned), maximum)), 4)
    checks.append({
        "name": name,
        "passed": earned >= maximum,
        "detail": detail,
        "points": earned,
        "max_points": maximum,
    })
    earned_total += earned


def check(name: str, condition: bool, detail: object, points: float = 0.1) -> None:
    award(name, points if condition else 0.0, points, detail)


def score_payload() -> dict[str, float]:
    return {"earned_score": round(earned_total, 2), "max_score": SCORE_MAX}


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


def group_problems(local_only: bool = False) -> list[str]:
    problems = []
    for group in bpy.data.node_groups:
        if group.bl_idname != "ShaderNodeTree":
            continue
        if local_only and group.library:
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


def mean_ssim(test_pixels: np.ndarray, reference_pixels: np.ndarray) -> float:
    """Mean structural similarity over local luminance blocks."""
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    test = test_pixels[:, :, :3] @ luma
    reference = reference_pixels[:, :, :3] @ luma
    height = test.shape[0] - test.shape[0] % SSIM_WINDOW
    width = test.shape[1] - test.shape[1] % SSIM_WINDOW
    test = test[:height, :width].reshape(
        height // SSIM_WINDOW, SSIM_WINDOW, width // SSIM_WINDOW, SSIM_WINDOW
    )
    reference = reference[:height, :width].reshape(
        height // SSIM_WINDOW, SSIM_WINDOW, width // SSIM_WINDOW, SSIM_WINDOW
    )
    test_mean = test.mean(axis=(1, 3))
    reference_mean = reference.mean(axis=(1, 3))
    test_variance = test.var(axis=(1, 3))
    reference_variance = reference.var(axis=(1, 3))
    covariance = ((test - test_mean[:, None, :, None]) * (
        reference - reference_mean[:, None, :, None]
    )).mean(axis=(1, 3))
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = (
        (2 * test_mean * reference_mean + c1) * (2 * covariance + c2)
    ) / (
        (test_mean ** 2 + reference_mean ** 2 + c1)
        * (test_variance + reference_variance + c2)
    )
    return float(ssim.mean())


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
    (WORK / "verify.json").write_text(json.dumps({"checks": checks, "score": score_payload()}, indent=2))
    raise SystemExit(1)

bpy.context.window.scene = scene
main_materials = list(bpy.data.materials)
main_path = Path(bpy.data.filepath)

libraries = sorted(library.filepath for library in bpy.data.libraries)
library_paths = [Path(bpy.path.abspath(library.filepath)) for library in bpy.data.libraries]
missing_libraries = [str(path) for path in library_paths if not path.is_file()]
check(
    "Libraries intact",
    libraries == EXPECTED_LIBRARIES and not missing_libraries,
    {"paths": libraries, "missing": missing_libraries},
    points=0.5,
)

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
check("Polygon count intact", polygons == EXPECTED_POLYGONS, polygons, points=0.2)

main_missing = missing_images()
check("Main textures resolve", not main_missing, main_missing[:5])

linked_materials = sum(1 for material in main_materials if material.library)
linked_collections = sum(1 for collection in bpy.data.collections if collection.library)
linked_objects = sum(1 for obj in bpy.data.objects if obj.library)
check("Linked materials preserved", linked_materials >= MIN_LINKED_MATERIALS, linked_materials)
check("Linked collections preserved", linked_collections >= MIN_LINKED_COLLECTIONS, linked_collections)
check("Linked objects preserved", linked_objects >= MIN_LINKED_OBJECTS, linked_objects)

main_problems = material_problems(main_materials)
main_groups = group_problems(local_only=True)
main_issues = main_problems + [f"group {problem}" for problem in main_groups]
main_ok = not main_issues
check("Main materials converted", main_ok, main_issues[:6], points=1.2)

render_error = ""
try:
    render_test_shot(scene)
except Exception as error:  # noqa: BLE001
    render_error = str(error)
raw_visual = 0.0
visual_detail = "render missing"
test_pixels = None
width = height = 0
if TEST_RENDER.is_file():
    width, height, test_pixels = load_pixels(TEST_RENDER)

if test_pixels is None:
    visual_detail = render_error or "test render missing"
elif not REFERENCE.is_file():
    visual_detail = "reference image missing"
else:
    ref_width, ref_height, ref_pixels = load_pixels(REFERENCE)
    if (ref_width, ref_height) != (width, height):
        visual_detail = f"size {width}x{height} vs reference {ref_width}x{ref_height}"
    else:
        delta = test_pixels[:, :, :3] - ref_pixels[:, :, :3]
        rmse = float(np.sqrt(np.mean(delta * delta)))
        ssim = mean_ssim(test_pixels, ref_pixels)
        if rmse <= FULL_CREDIT_RMSE:
            rmse_similarity = 1.0
        elif rmse >= ZERO_CREDIT_RMSE:
            rmse_similarity = 0.0
        else:
            rmse_similarity = (
                (ZERO_CREDIT_RMSE - rmse) / (ZERO_CREDIT_RMSE - FULL_CREDIT_RMSE)
            )
        if ssim >= FULL_CREDIT_SSIM:
            ssim_similarity = 1.0
        elif ssim <= ZERO_CREDIT_SSIM:
            ssim_similarity = 0.0
        else:
            ssim_similarity = (
                (ssim - ZERO_CREDIT_SSIM) / (FULL_CREDIT_SSIM - ZERO_CREDIT_SSIM)
            )
        raw_visual = VISUAL_POINTS * min(rmse_similarity, ssim_similarity)
        visual_detail = (
            f"RMSE {rmse:.4f}, SSIM {ssim:.4f}; "
            f"full credit RMSE <= {FULL_CREDIT_RMSE}, SSIM >= {FULL_CREDIT_SSIM}; "
            f"zero at RMSE >= {ZERO_CREDIT_RMSE}, SSIM <= {ZERO_CREDIT_SSIM}"
        )

conversion_ok = main_ok
library_by_stem = {path.stem: path for path in library_paths}
for stem in sorted(EXPECTED_MATERIALS_PER_ASSET):
    library_path = library_by_stem.get(stem)
    if library_path is None:
        check(f"{stem}.blend converted", False, "library missing", points=0.2)
        conversion_ok = False
        continue
    if not library_path.is_file():
        check(f"{stem}.blend converted", False, "file missing", points=0.2)
        conversion_ok = False
        continue
    try:
        bpy.ops.wm.open_mainfile(filepath=str(library_path))
    except Exception as error:  # noqa: BLE001
        check(f"{stem}.blend converted", False, str(error), points=0.2)
        conversion_ok = False
        continue
    materials = list(bpy.data.materials)
    expected = EXPECTED_MATERIALS_PER_ASSET[stem]
    problems = material_problems(materials)
    problems.extend(group_problems())
    if len(materials) != expected:
        problems.append(f"{len(materials)} materials, expected {expected}")
    image_problems = missing_images()
    if image_problems:
        problems.extend(image_problems)
    check(f"{stem}.blend converted", not problems, problems[:5], points=0.2)
    if problems:
        conversion_ok = False

visual_points = raw_visual if conversion_ok else 0.0
if not conversion_ok:
    visual_detail += "; visual credit withheld until the conversion is structurally complete"
award("Reference match", visual_points, VISUAL_POINTS, visual_detail)

report = {
    "file": str(main_path),
    "checks": checks,
    "score": score_payload(),
}
(WORK / "verify.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
