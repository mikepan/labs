# Classroom shading upgrade

The classroom scene at `classroom/classroom.blend` is open. It uses linked asset libraries under `assets/` and textures under `textures/`. Its materials were authored for Blender 2.79 and use Diffuse BSDF, Glossy/Anisotropic BSDF, Glass BSDF, Emission, Transparent BSDF, Translucent BSDF and Mix Shader nodes.

Upgrade every surface material in the classroom scene and in every linked asset file to Principled BSDF while preserving the existing look and all texture, bump and displacement inputs.

- Keep the existing library links. Do not append, make local, duplicate or replace linked assets. Keep library paths relative.
- Do not change geometry, object transforms, collection instances, cameras, lights, world settings or texture paths.
- Remove the legacy surface shaders (Diffuse, Glossy/Anisotropic, Glass, Emission, Transparent, Translucent and Mix Shader) from every material.
- Use exactly one Principled BSDF per material, connected directly to the material output.
- Save every `.blend` file you edit. The linked asset files own their materials, so changes there must be saved in those files.
- Re-save the main `classroom.blend` after the asset files.

A 1280x720 CPU Cycles test shot at 32 samples with denoising enabled and compositing disabled will be checked against the original look.

When finished, reply DONE.
