# Real-time FFT water roadmap

Status: proposed. The Grand Tour Blender scene is a visual reference, not an
engine implementation or a dependency at runtime. The goal is reusable
real-time water for coastal and inland scenes, with Grand Tour as the first
integration case.

## What does not carry over from Blender

| Area | Current gap |
| --- | --- |
| Scene export | The existing Grand Tour prototype exporter snapshots environment geometry at frame 1 and samples vehicle and camera transforms. An evaluated water mesh can therefore be exported as a still, but Blender's Ocean modifier, time driver, Geometry Nodes attenuation, and material graph do not transfer. The prototype export also does not target the new continuous world. |
| Wave simulation | GEFS has [compute pass scheduling](../../Framework/Manager/GraphicsManager.cpp), but no FFT water pass. The [Vulkan dispatch path](../../RHI/Vulkan/VulkanGraphicsManager.cpp) currently enforces the BRDF pass's 512×512 output; its existence does not establish support for arbitrary FFT stages, resource transitions, or cross-backend parity. |
| Water shading | The [PBR vertex shader](../../Asset/Shaders/HLSL/pbr.vert.hlsl) transforms static mesh positions. The [PBR fragment shader](../../Asset/Shaders/HLSL/pbr.frag.hlsl) provides normal mapping, Fresnel and IBL building blocks, but not wave displacement, time-varying normals, crest foam or water-specific shading. |
| Environment lighting | The [scene defaults](../../Framework/SceneGraph/Scene.hpp) use an existing DDS sky set. Six Blender EXR faces are source data, not a drop-in replacement for the [sky, irradiance and radiance assets](../../Framework/SceneGraph/SceneObjectSkyBox.hpp). Their orientation and alignment with the directional sun need checking. |

Baking the reference mesh's full position and normal arrays at 24 fps for
180 seconds would use about 26.8 GiB before indices, encoding or compression
(277,873 vertices × 4,320 frames × 24 bytes). Do not use this as a runtime
format. Export the rest mesh and compact simulation inputs; evaluate waves
at runtime.

## Milestones

| Milestone | Work and completion evidence |
| --- | --- |
| P0 — Asset contract | Export water as an independent rest mesh from the continuous world, with explicit world scale, water level and smoothly varying sea exposure. Define a versioned water descriptor, using a scene-linked sidecar unless an OGEX extension is justified. Verify a round trip in Viewer on a small connected river/coast fixture; the exporter must not freeze an evaluated FFT mesh and present it as the rest surface. |
| P1 — Compute foundation | Extend the existing compute path for multi-stage GPU work, typed read/write resources and compute-to-render synchronization. Exercise non-BRDF dimensions and repeated dispatch, and verify that the existing BRDF pass is unchanged. |
| P2 — Dynamic geometry | Evolve a seeded Phillips spectrum from elapsed simulation time, run a 2D inverse FFT, and generate displacement plus slopes/normals. Sample displacement in the water vertex shader. Compare small-grid results to a CPU reference, and verify that positions and normals change at fixed timestamps without a gap at the river mouth. |
| P3 — Viewer visual baseline | Shade using dynamic normals, water Fresnel, sun glint and the cooked HDR sky/IBL. Render breaking crests with a foam mask derived from wave compression, attenuated with sea exposure. Match the reference qualitatively at the coast, river mouth and bridge; inspect actual Viewer captures at multiple times. |
| P4 — Optional water interactions | Evaluate depth-based refraction, local reflections, shoreline breakers, bridge-pier disturbances and vessel wakes separately. These are not requirements for the first Viewer baseline. |
| P5 — Scale and validate | Profile water GPU time, frame time and transient memory in the continuous scene at a recorded resolution and on named hardware. Set a budget from baseline measurements; add distance LOD or additional spectral scales where needed. Verify the exact implementation revision on enabled Windows, Linux and macOS CI, and inspect captures from the supported backends before acceptance. |

P0 and P1 can proceed independently; P2 needs both. P3 needs P2; P5
requires the P3 baseline and does not wait on optional P4 features. Derive
backend shaders from shared HLSL sources. If a backend cannot run the
simulation, report that explicitly; a still-water fallback is not a pass
for FFT verification.

## Reference and limits

Blender uses a 271 m simulation patch, wind speed 11 m/s, depth 28 m,
choppiness 0.85 and a sheltered river displacement multiplier of 0.17.
Sampled vertical RMS was about 0.28 m offshore and 0.05 m in the river.
Use those values as tuning references, not bit-for-bit parity requirements.
The first Viewer baseline does not promise shallow-water fluid dynamics,
terrain-aware wave breaking, local reflections or refraction (P4), or
large-scene performance before it is measured (P5).
