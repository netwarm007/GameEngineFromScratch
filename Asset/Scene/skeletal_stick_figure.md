# Skeletal stick figure test

The original Blender scene is `../Blender/skeletal_stick_figure.blend`. Open it
in Blender, select `StickFigureRig`, and play frames 1–49 at 24 fps. The mesh
has six bone vertex groups and an Armature modifier. The figure, material,
camera, sun, and the engine's three constant-color textures are original.

`skeletal_stick_figure.ogex` contains the mesh, six bones, bind matrices,
weights, and sampled bone animation. The engine parses OpenGEX Skin and
deforms positions, normals, and tangents on the CPU before streaming the
affected vertex buffers to the renderer. Matrix rotation keys use shortest-path
quaternion interpolation to avoid Euler-angle flips. The existing animation
timeline plays once and remains at its final pose. The Viewer accepts a scene
path as its first positional argument, for example
`Viewer.exe --rhi opengl Scene\skeletal_stick_figure.ogex` in a Windows
runtime-RHI build, or `ViewerOpenGL.exe Scene\skeletal_stick_figure.ogex` in a
single-backend build. The scene must be in the Viewer's asset search path; it
does not load by default.

The current skinning path requires a float3 position stream; normal and tangent
streams, when present, must also be float3. It requires valid referenced bones,
invertible bind and mesh transforms, and a nonzero weight sum for every vertex.
Singular blended transforms are rejected when normal deformation is needed.
It does not implement GPU skinning or morph targets.

The export used the Blender exporter from
[OpenGEX](https://github.com/miguelcartaxo/OpenGEX/tree/89f501882d008ec7b9bea65d9e0f1bbbe16ffd53/ExporterBlender),
with forced sampled animation. Blender 5.3 requires adapting its legacy
`Action.fcurves` lookup; forced sampling allows the bone curve collection to be
empty. The final sampled bone timestamp must also use
`(endFrame - beginFrame) * frameTime`. The exporter itself is not included.
The exported camera's `fovy` was renamed `fov` for the engine's vertical-FOV
parameter, and a `camera_target` extension matches the Blender framing. A
float3 tangent orthogonal to each exported normal was added for the flat
normal-map basis. The engine material uses constant 2×2 albedo, flat-normal,
and metallic/roughness/AO textures under `../Textures`.

The repository ignores `Asset/Blender`; adding the source to Git later requires
an explicit `git add -f` for that file.
