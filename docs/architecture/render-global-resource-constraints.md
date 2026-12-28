# Global render resource constraint decisions (K-48)

## Status

Decision record for card K-48 (deadline D44, 2026-12-31; delivered 2026-12-29
target). This document is the upstream answer for the four lines that contend
for the same fixed binding budgets: K-41 R5 (CSM, PR #137), K-33 deferred
(G-buffer), K-43 visibility buffer, and K-44/K-45 interior mapping. It changes
no code; every row below is justified by path:line evidence on master
`20fb24d` and states the decision, the fallback under conflict, and the four
lines' reference points to backfill when it lands.

Scope rule from the card: per-backend constraints are listed separately and
never merged into one fictional "Vulkan-like" budget.

Citation convention: line numbers are against master `20fb24d` unless a row
explicitly names the K-33 branch — the G-buffer alias/substitution seams live
on `feat/k33-deferred` (`a966b7e`, in review as PR #132) and will land as
described once that PR merges; nothing in this document assumes they are
already on master.

## 1. The SRV slot table (twelve slots, one shared contract)

The shared HLSL declares exactly twelve `Texture2D/Array/CubeArray` bindings
`t0..t11` and one or two samplers —
`Framework/Common/cbuffer.h:242-276` (material six, `brdfLUT` t6,
`shadowMap` t7, `globalShadowMap` t8, `cubeShadowMap` t9, `skybox` t10,
`terrainHeightMap` t11; `samp0` s0, Vulkan-only `shadowSampler` s1).
`material_textures` mirrors it (`cbuffer.h:221-228`).

Per-backend realization of the same twelve:

| Backend | Mechanism | Evidence |
| --- | --- | --- |
| D3D12 | one descriptor table `SRV(t0, numDescriptors = 12)` in `MyRS1`; per draw 12 SRV + 2 CBV written from a fixed 12-entry pointer array | `cbuffer.h:272-283`; `RHI/D3d/D3d12GraphicsManager.cpp:39` (`kDescriptorsPerDraw = 14`), `:1007-1041` (the array and per-slot SRV views), `:40-43` (draw-heap count capped at the device feature limit, `bf492f3`) |
| Vulkan | descriptor set bindings 32..43 (`kTextureBase`), sampler base 64, storage-image base 96; SPIR-V binding shifts applied by the shader build | `RHI/Vulkan/VulkanShaderBindings.hpp:6-16`; `cmake/VulkanShaders.cmake:14-19`; `RHI/Vulkan/VulkanGraphicsRendering.cpp:670-712` (per-draw 12 sampled images) |
| OpenGL | texture units 0..10 after SPIRV-Cross renaming (`SPIRV_Cross_Combined<tex>…`) | `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:989-1015` (units 0-5), `:893-896` (brdf=6), `:995-1010` (shadow 7/8, cube 9), `:900-907` (sky=10) |
| Metal | fragment buffer indices 0..10, argument numbering fixed at pipeline compile (`-x` decorations) | `RHI/Metal/Metal2RHI.mm:1073-1117` (0-5 + substitution), `:978-982` (sky=10, brdf=6), `:1218-1232` (7/8/9) |

Real demand against the twelve today, per pass family:

- Forward PBR scene draws: t0..t9 + t10 = 11 live; t11 terrain only in
  terrain scenes (GL binds no terrain unit at all —
  `OpenGLGraphicsManagerCommonBase.cpp` contains no `GL_TEXTURE11`; Metal
  index 11 is a *vertex* constant buffer, `Metal2RHI.mm:1015-1020`).
- K-33 deferred G-buffer pass (PR #132, under review) : writes
  the MRT pair and never samples it during the write phase; the resolve pass
  samples G0/G1 through **declared aliases** `gbuffer0/gbuffer1` on the
  aoMap/heightMap slots (`Framework/Common/cbuffer.h:260-267` on
  `feat/k33-deferred`), substituted per backend only while
  `Frame::resolveGBuffer` is set (D3D12/Vulkan/GL/Metal substitution blocks in
  that branch, e.g. `D3d12GraphicsManager.cpp` texture-array override). No
  slot is consumed by K-33.
- K-41 R5 CSM (PR #137): explicitly **zero new SRV/root-constant slots** —
  cascades reuse the existing 8-layer `globalShadowMap` array (t8) selected
  by `GfxConfiguration.csmCascadeCount`.
- K-43 visibility (design `docs/architecture/visibility-buffer-rendering-design.md:115`):
  buffer path — structured-buffer UAVs plus indirect args, not SRV slots;
  its only texture read requirement is the depth of the resolved frame.
- K-44/K-45 interior: radiance wants *cube-array* sampling; the skybox slot
  is already a `TextureCubeArray` (t10) with spare layers
  (`RHI/Vulkan/VulkanGraphicsRendering.cpp:223-236`, fallback sky is a
  12-layer cube array; `SkyBox` packing 18 images, `Metal2RHI.mm:978`).

### Decision D-A (slot budget): the twelve stay frozen across backends

`t0..t11` is a *shared source contract*, and only Metal has slack (31
fragment buffers device-wide); D3D12's table is sized at exactly 12 and
Vulkan/GL mirror it. New consumers must take one of three legal routes:

1. **array growth** — add slices to an existing array-typed slot
   (`skybox`, `shadowMap`, `globalShadowMap`, `cubeShadowMap`);
2. **pass-scoped aliasing** — reuse a named slot the *current pass* does
   not sample, behind an explicit alias macro pair (the `gbuffer0/1`
   pattern), with the write-phase/read-phase exclusivity the K-33 seams
   already enforce (`Frame::bGBuffer` vs `Frame::resolveGBuffer`);
3. **buffer path** — structured buffer / UAV (K-43 style) when the data is
   not sampled with filtering.

Rejected: widening the shared table (breaks the D3D12 root table size, the
Vulkan set layout, and the GL mirror simultaneously for a slot any single
backend cannot guarantee); a second descriptor set per draw (Vulkan-only
feature, would fork the pipeline manager).

### Allocation map after the decision (conflict fallbacks included)

| Slot | Owner today | Interior (K-44/45) | Visibility (K-43) | Deferred (K-33) | R5 CSM |
| --- | --- | --- | --- | --- | --- |
| t0..t3 | material diffuse/normal/metallic/rough | untouched | untouched | untouched | untouched |
| t4/t5 | ao/height | untouched | untouched | **G0/G1 alias in resolve pass only** | untouched |
| t6 | brdfLUT | untouched | untouched | untouched | untouched |
| t7/t8 | spot/area + sun shadow arrays | untouched | untouched | untouched | **cascade slices inside t8** (8 layers today; >8 cascades extend `layers`, same slot) |
| t9 | cube (point) shadow arrays | untouched | untouched | untouched | untouched |
| t10 | skybox cube array | **interior radiance cube slices appended to the same array** (per-room-type slice, design K-44 §11); conflict rule below | untouched | untouched | untouched |
| t11 | terrain heightmap | free for interior-index tables *only where terrain is absent* (GL binds nothing; treat as terrain-owned contract on VK/D3D12) | **frame-depth SRV alias** in the visibility read pass (`depthBuffer` alias, read-phase only) | — | — |

Interior conflict fallback: a view through a window *into another interior*
(needs two cube arrays sampled by one shader) has no free slot — the
decision is explicit degradation to the single nearest interior's slices
(record the limit in the K-45 plan's §5 staging; revisit only via route 3
buffer path if it ever becomes a product requirement).

## 2. Root-constant budget (b11): full, and the routing rule

`PerBatchConstants` = `modelMatrix` (16 × f32) + `vegetationWindMode`
(1 × u32) = **17 of 17** declared in `MyRS1`
(`Framework/Common/cbuffer.h:76-83`, `:272-278`; bound wholesale per draw:
D3D12 `RHI/D3d/D3d12GraphicsManager.cpp:1046-1048`, Vulkan dynamic UBO
`VulkanShaderBindings.hpp:11`, GL UBO block, Metal `setVertexBytes`
`Metal2RHI.mm:1015-1020`). There is no spare 32-bit root constant.

### Decision D-B (new per-draw data routing)

- **Per-instance varying data** → instance stream (vertex attributes on
  `SV_InstanceID`-indexed buffers). Precedent: vegetation instance
  transforms (`Framework/Common/FrameStructure.hpp:71-73`, consumed
  D3D12 `:916-933`, Vulkan `:734-741`). Zero CB/root-constant cost, no
  signature change.
- **Per-batch semantic data** (material identity, interior style id,
  visibility token) → **material-carrying CBV** through the existing b12
  descriptor table (currently 2 slots: `LightInfo`, `ShadowMapConstants`,
  `cbuffer.h:85-98` + `RHI/D3d/D3d12GraphicsManager.cpp:1015-1025`);
  extend the table (`numDescriptors = 2 → N`), never the root constants.
  Vulkan mirrors with a third `eUniformBufferDynamic` binding at 14
  (`VulkanShaderBindings.hpp:11-13`).
- Rejected: splitting b11 across two root-constant ranges (region size is
  signature-wide, D3D12 limit 64B forces the same squeeze), or a second
  root signature per feature (multiplies PSO variants across four
  backends).

## 3. MRT attachment ceilings (K-33 G-buffer vs K-43 visibility)

| Backend | Hard ceiling | Notes |
| --- | --- | --- |
| D3D12 | 8 simultaneous render targets | `D3D12_REQ_RENDER_TARGETS`; pipeline count must equal bound RTVs (`RHI/D3d/D3d12GraphicsManager.cpp:457-466`, `:815-830`) |
| Vulkan | `maxColorAttachments`, guaranteed ≥4 | per-subpass count in the render pass (`RHI/Vulkan/VulkanGraphicsRendering.cpp:537-566`); pipeline blend-attachment count must match the subpass (checked at bind time since `a966b7e`: `RHI/Vulkan/VulkanGraphicsManager.cpp:138-146`) |
| OpenGL | `GL_MAX_DRAW_BUFFERS`, guaranteed ≥4 (core 4.2+) | draw buffers set per pass (`RHI/OpenGL/OpenGLGraphicsManager.cpp:364-372`, `:408-428`) |
| Metal | **4 color attachments** | smallest ceiling of the four; two-color G-buffer already uses half (`RHI/Metal/MetalPipelineStateManager.mm:242-249`) |

### Decision D-C (engine MRT policy = 2 color attachments max)

The intersection ceiling is 4 (Metal), but the engine policy caps *scene*
MRT at **2** (G0/G1) and keeps 2 for future use. Consequences, pinned here
so no line invents its own G2:

- K-33 keeps G0(albedo+alpha)/G1(normal+rough+metal) exactly as shipped
  (`Asset/Shaders/HLSL/gbuffer.frag.hlsl:14-17` on `feat/k33-deferred`);
  **world position is not an MRT target** — the deferred resolve reconstructs
  from replayed interpolants, and any later position need goes through depth
  reconstruction, not a third attachment.
- K-43's visibility output is a **buffer/UAV pass, not an extra color
  attachment** (design §"buffer path"), so deferred+visibility together
  still stay ≤2 color attachments per subpass; the shared MSAA decision
  stays single-sample G-buffer (`GfxConfiguration::EffectiveSampleCount` on
  `feat/k33-deferred`).
- Fallback if any future pass needs 3+ colors: route it as its own render
  pass pair (D3D12 8-RT room), never by breaking the Metal-4 intersection.

## 4. Reference points to backfill when this lands

- K-33 (PR #132, awaiting solo review): the G-buffer alias comment in
  `cbuffer.h` gains a pointer to D-A/D-C; no code change needed — the shipped
  seams already obey both.
- K-43 implementation: visibility pass consumes t11-aliased depth per the
  table; design doc §5 line "Lighting pass consumes GBuffer" updated to the
  buffer-path wording (design-only edit).
- K-45 plan: interior radiance = skybox t10 slice extension (replaces the
  plan's "separate interior texture" assumption; the degradation rule from
  D-A goes into its §3 budget section).
- K-41 R5: PR #137 already compliant (zero new slots); the roadmap card
  gets the t8 "layers grow in-slot" note.

## 5. Open questions (tracked, non-blocking)

- Interior array growth beyond the skybox 12-layer budget (per-room-type
  slices × variants) — decide at first interior pilot, candidate route 3.
- K-39 water: whether it needs one more sampler (s2) or fits `samp0`
  convention; deferred with the P2 design face.
