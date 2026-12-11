# Blockout scene

I need a quick blockout scene for a product shot.

- Clear the default scene.
- Add a cube named `Blockout_Base`, 2 m on each side, centered at `(0, 0, 1)` so it rests on the floor.
- Add a UV sphere named `Blockout_Orb`, radius `0.5 m`, centered at `(2, 0, 1)`.
- Add a cylinder named `Blockout_Rod`, radius `0.4 m` and depth `1 m`, centered at `(-2, 0, 0.5)`.
- Add a camera named `ShotCam` at `(7, -7, 5)`, aimed at `(0, 0, 1)`, with a 50 mm lens. Make `ShotCam` the active scene camera.
- Add a sun light named `KeySun` at `(0, 0, 10)` with energy `3`, rotated 45° around X.
- Use a dark grey world background.
- Set the render engine to EEVEE at 256 × 256. The harness will save and render the scene.
