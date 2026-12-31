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

P0 and P1 can proceed independently; P2 needs both. **P2 carries an explicit
entry condition (PM 12-31): it must not be scheduled on the assumption that the
buffer side is ready.** P1.3 delivers `RWStructuredBuffer` slots as a contract
plus a D3D12 binding only — no shared HLSL stage has written a storage buffer on
a device yet, and Vulkan/OpenGL still accept texture slots alone. P2's first
deliverable is therefore that missing device evidence (its FFT stage writes a
`RWStructuredBuffer`), and its completion claim is not valid until that lands.
That same first buffer-allocation change must also land the `CreateStorageBuffer`
duplicate-handle check; it is an acceptance condition of the P2 PR, not a later item.
P3 needs P2; P5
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

## P1 progress and known limitations

The compute foundation lands one backend at a time. Each increment keeps the
BRDF integrator on the single-slot write-only path it has always used.

Landed:

- A shared stage vocabulary in
  [ComputeStructure.hpp](../../Framework/Common/ComputeStructure.hpp): typed
  storage slots (`kMaxComputeStorageSlots`), an explicit access mode per
  binding, a per-stage thread group size and covered extent, and backend-
  independent validation that rejects an unusable list before any backend is
  asked. Group counts are derived as `ceil(extent / threadGroupSize)`, so a
  stage whose extent does not tile its group still covers every thread.
- `IGraphicsManager::SupportsComputeStages`, `BindTextureForAccess` and
  `BarrierCompute` next to the legacy `BindTextureForWrite` and `Dispatch`
  pair. `BaseDispatchPass::DispatchStages` drives an ordered stage list inside
  one compute region: pipeline, bindings, dispatch, barrier.
- D3D12: one UAV descriptor heap per compute region with per-slot views, tracked
  resource states so re-binding a resource does not replay a stale transition,
  a per-region UAV barrier between stages, and a return of every touched
  resource to COMMON on close. The single-resource
  `EndCompute(ID3D12Resource*)` overload is removed rather than deprecated: both
  call sites moved to the tracked `EndCompute()`, and the header records why —
  region tracking already closes every binding, so a hand-closed single resource
  could leave the rest unordered-access, and two semantic entry points for one
  region is the hazard worth deleting.
- Vulkan: a staged region is entered by binding through `BindTextureForAccess`,
  which is what keeps the legacy BRDF path on its exact 512×512 single-slot
  contract. Compute descriptor-set layouts now declare the whole storage slot
  range (graphics layouts are unchanged), bound images stay in `GENERAL` for the
  region, `BarrierCompute` records a compute-to-compute barrier before the next
  dispatch, and `EndCompute` hands every touched image back to `SHADER_READ_ONLY`
  in one step. A staged grid may be any non-zero size that fits
  `maxComputeWorkGroupCount`, so a stage is no longer tied to the LUT's 512.
- Tests: `ComputeStageTest` (fast, headless) checks the contract, the call
  order, the unsupported-backend report and that the BRDF pass still issues
  exactly its legacy sequence; `TEST_D3d12Compute` runs a two-stage float4 pass
  over a 7×3 extent with repeated regions and reads the result back;
  `VulkanGraphicsTest` now runs a staged region over a 64×64 float4 image with a
  second slot bound, an empty-grid rejection, two dispatches (8×8 then 4×4) and a
  barrier between them, and verifies the written texels against the same
  independent CPU reference the BRDF check uses.

Open, in order:

- OpenGL and Metal report `SupportsComputeStages() == false`, so
  `DispatchStages` throws there instead of silently under-dispatching. Each
  needs its own increment before P2 can claim cross-backend parity.
- Vulkan's staged path binds storage images only. A stage whose second slot is
  not addressed by that program is exercised by the current test, but a real
  two-program pipeline (producer and consumer as separate shaders) still needs
  its shaders in the Vulkan build list.
- Storage buffers are contract- and D3D12-complete but **not yet GPU-exercised**.
  `ComputeBuffer` (typed stride/count/size, validated before any backend is asked)
  plus `CreateStorageBuffer` / `ReleaseStorageBuffer` / `BindBufferForAccess` are in
  the shared surface, and D3D12 allocates a `ALLOW_UNORDERED_ACCESS` buffer and
  binds it as a structured UAV through the same per-region slot table as textures.
  No shared HLSL stage in the build writes to a `RWStructuredBuffer` yet, so the
  first GPU evidence arrives with the FFT stage shaders (P2) rather than being
  claimed here. Vulkan and OpenGL accept texture slots only; a buffer binding
  reaches them in their own increments.
- Two bound-follow-ups the P1.3 review raised. The buffer byte ceiling is an
  **engine-side** bound, not a device guarantee: a conformant Vulkan device may
  report `maxStorageBufferRange` as low as 131072 bytes, so the backend that can
  query the device has to clamp per allocation the way dispatch limits are checked
  per dispatch. Slot aliasing now compares a buffer by its device `handle` rather
  than by the wrapper object's address (two objects naming one handle are one
  resource). What remains open is handle issuance: **P2's first real buffer
  allocation PR must land the `CreateStorageBuffer` duplicate-handle check in the
  same change, or that PR does not pass** (PM 12-31 binding, so this is a dated
  acceptance condition and not a "later").
- Dispatch group limits are now the conservative 65535 on every axis, because a
  conformant Vulkan device may legally report no more than that; backends that can
  query the device tighten or relax it per dispatch (Vulkan checks
  `maxComputeWorkGroupCount`).
- One resource may not occupy two storage slots of the same pass, and a slot may
  not change kind (texture versus buffer) or element type between stages: the
  last writer would win with no layer stating it, and a spectral ping-pong is
  supposed to use distinct resources anyway.
- Read-only sampled bindings inside a compute stage (`Texture2D` on a `t`
  register) are not expressible; a stage reads another stage's output through
  an unordered-access view. This is enough for the spectral ping-pong, and the
  distinction has to exist before P4 reads the scene depth buffer.
- No compute cost is measured yet, so no P5 budget exists.
