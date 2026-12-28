# Window interior runtime capture and update plan

## Status

This is the K-45 design card for **runtime** interior-environment capture and
update behind building windows. It is documentation only: it authorizes no
production code, adds no pass, and changes no runtime behavior.

The red line for this document, restated so a reviewer can check it, is a hard
split between two things that are easy to conflate:

- **Existing offline capability** - what the engine can prove today, and what
  is produced outside the engine by the asset pipeline. Sections 1.1 and 1.3.
- **Future goal** - what K-45 is actually proposing. Everything in sections 2
  through 7. A future capability is written as a candidate with its missing
  prerequisite named; it is never described as available.

Baseline inspected: `origin/master` at `7bf03d3e90a2` on the
`docs/k45-interior-runtime` worktree. All four rendering backends were read:
OpenGL (`RHI/OpenGL`), Direct3D 12 (`RHI/D3d`), Vulkan (`RHI/Vulkan`) and
Metal (`RHI/Metal`). The deferred base is
[K-33](deferred-rendering-and-gfx-config-plan.md) (PR#132), which is designed
and not implemented; hook points below are stated against both the current
forward pass set and the K-33 pass table.

The sibling card is K-44, the window interior mapping **research** record at
[window-interior-mapping-research.md](window-interior-mapping-research.md),
committed on `docs/k44-interior-research` at `a9d9831`. It was read in full
while this plan was being written, so section 4 reconciles against that
document's own section 10 hand-off rows rather than guessing them. Where K-44's finding
changed a K-45 assumption, K-45 gave way and the change is marked. The three
rows K-44 leaves genuinely open are marked **open for K-44 review**.

## 1. Inventory: what exists today

### 1.1 Runtime capabilities that already work

These are the pieces a future capture path can be built on. They are not the
capture path.

| Capability | Evidence | Shape of the existing API |
| --- | --- | --- |
| Explicit per-pass GPU target boundary | `Framework/DrawPass/BaseDrawPass.cpp:13-17`, `Framework/DrawPass/BaseDrawPass.hpp:14-18` | `BeginPass()` sets `frame.renderToTexture`/`frame.clearRT`, then calls the backend |
| Offscreen render-to-texture on all four backends | `RHI/OpenGL/OpenGLGraphicsManager.cpp:355-418`; `RHI/D3d/D3d12GraphicsManager.cpp:794-821`; `RHI/Vulkan/VulkanGraphicsRendering.cpp:590-608`; `RHI/Metal/Metal2RHI.mm:814-857` | Backend-internal FBO / RTV+DSV / render pass / `MTLRenderPassDescriptor` |
| Offscreen color+depth target allocation | `Framework/Manager/GraphicsManager.cpp:133-178` | `RGBA8` color, `D32` depth, one MSAA intermediate, `kMaxInFlightFrameCount` copies |
| Render into **one slice of a texture or cube array** | `Framework/Interface/IGraphicsManager.hpp:53-59`; `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:1097-1111`; `RHI/D3d/D3d12GraphicsManager.cpp:1253-1262`; `RHI/Metal/Metal2RHI.mm:1145-1155` | `BeginShadowMap(light, target, layer_index, frame)` / `EndShadowMap(...)`; a cube face run uses `FirstArraySlice = layer*6` with `ArraySize 6`, or `renderTargetArrayLength = 6` |
| Cube-map-array allocation at runtime | `Framework/Manager/GraphicsManager.cpp:365-371`; GL `OpenGLGraphicsManagerCommonBase.cpp:1032-1061`, D3D12 `D3d12GraphicsManager.cpp:1013-1024`, Vulkan `VulkanGraphicsManager.cpp:165-177`, Metal `Metal2GraphicsManager.mm:300-303` | `GenerateCubemapArray(TextureCubeArray&)` |
| Compute dispatch into a writable texture | `Framework/DispatchPass/BRDFIntegrator.cpp:7-26`; `Framework/Interface/IGraphicsManager.hpp:35-36,66-78` | `BeginCompute` -> `SetPipelineState` -> `GenerateTextureForWrite` -> `BindTextureForWrite` -> `Dispatch` -> `EndCompute` |
| Array-slice to 2D view for on-screen preview | `Framework/Interface/IGraphicsManager.hpp:43`; GL `OpenGLGraphicsManager.cpp:338-353` (`glTextureView`), D3D12 `D3d12GraphicsManager.cpp:1114-1149`, Vulkan `VulkanGraphicsGui.cpp:163-169`, Metal `Metal2GraphicsManager.mm:350-355` | `CreateTextureView(view, array, slice, mip)` |
| Debug panel that already previews every cube sub-image | `Framework/DrawSubPass/GuiSubPass.cpp:463-551`, `:553-586` | The global-texture panel walks `globalShadowMap`, `shadowMap`, `cubeShadowMap` and the 18 skybox sub-images, and lays the six cube faces out as a cross |
| Render-session retirement and generation epoch | `Framework/Manager/RenderSession.hpp:12-46` | `Activate`/`Retire` publish a `RenderSessionGeneration`; borrowed GPU references invalidate on change |
| Backend hot switch with a first-frame settle gate | `Runtime/RhiSwitch.hpp:15,58,67,69-70` | `Running -> FirstFrame -> Running`, settle bound 120 frames / 10 s |
| Scene change signal | `Framework/Manager/SceneManager.hpp:25-27`; `Framework/Manager/GraphicsManager.cpp:82-105` | Monotonic `GetSceneRevision()` plus an immutable rendering snapshot |

### 1.2 What does not exist (named gaps, not opinions)

Any implementation of section 2 must close these first. Each was checked in the
backend source, not assumed:

1. **No HDR color render target is creatable.** `GenerateTexture()` accepts
   only `RGBA8` and `D32`: Vulkan throws otherwise
   (`RHI/Vulkan/VulkanGraphicsManager.cpp:236-245`), D3D12 asserts otherwise
   (`RHI/D3d/D3d12GraphicsManager.cpp:1061-1062,1072`), and
   `createFramebuffers()` hard-codes `PIXEL_FORMAT::RGBA8`
   (`Framework/Manager/GraphicsManager.cpp:144`). Note this is a *render-target*
   gap only: half-float already exists as a **sampled** format, since the Vulkan
   BC6H material path maps to `PIXEL_FORMAT::RGBA16` and
   `eR16G16B16A16Sfloat` (`RHI/Vulkan/VulkanGraphicsRendering.cpp:161-163`), and
   the `R16G16B16A16_FLOAT` render-graph format is declared
   (`Framework/RenderGraph/RenderPipeline/TextureFormat.hpp:15-16`). What is
   missing is allocating half-float as something you can render *into*.
2. **`GenerateCubemapArray()` is depth-only on two backends.** D3D12 asserts
   `pixel_format == D32` and calls `CreateDepthTextureArray`
   (`RHI/D3d/D3d12GraphicsManager.cpp:1015-1019`); Vulkan throws for anything
   but `D32` and requests only `eSampled | eDepthStencilAttachment` usage
   (`RHI/Vulkan/VulkanGraphicsManager.cpp:169-175`). A color cube array used as
   a capture destination does not exist there. Metal already derives the format
   from `pixel_format` with `RenderTarget | ShaderRead`
   (`RHI/Metal/Metal2RHI.mm:1118-1129`); GL derives the format from the pixel
   format but ignores the caller's mip count entirely.
3. **A generated cube array has exactly one mip level.**
   `glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, ...)`
   (`RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:1052`) and
   `CreateDepthTextureArray` (`RHI/D3d/D3d12GraphicsManager.cpp:1017`) both
   allocate a single level. A roughness pyramid for an interior probe therefore
   has nowhere to live today.
4. **No runtime mip chain generator outside D3D12, and none for cubes at all.**
   `Asset/Shaders/HLSL/generate_mips.comp.hlsl:5-6` declares `Texture2D` ->
   `RWTexture2D` only, so it cannot walk cube faces or array layers, and it is
   compiled for D3D12 alone (`Asset/Shaders/CMakeLists.txt:105`) and loaded
   lazily inside `CreateTexture`
   (`RHI/D3d/D3d12GraphicsManager.cpp:1339-1341`). Vulkan, OpenGL, Metal and
   WebAssembly have no equivalent. Any captured probe therefore has to be
   filtered explicitly, or carry authored levels, not rely on a driver
   `GenerateMipmaps`.
5. **No convolution or prefilter compute path.** The only registered compute
   pipeline is `PBR BRDF CS`
   (`Framework/Manager/PipelineStateManager.cpp:105-112`, shader
   `Asset/Shaders/HLSL/integrateBRDF.comp.hlsl`). Irradiance convolution and
   roughness prefiltering exist **only** as the offline `cmft_cli` tool; see
   1.3.
6. **The compute dispatch contract is BRDF-shaped, not general.** Vulkan
   requires `GenerateTextureForWrite` formats `RG32`/`RGBA32` with one mip
   (`RHI/Vulkan/VulkanGraphicsManager.cpp:251-254`), requires storage slot zero
   (`:264-266`), and rejects any dispatch that is not exactly 512x512x1
   (`:277-280`). GL hard-codes `GL_RG32F` in `BindTextureForWrite`
   (`RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:1273-1274`). A probe filter
   is a new contract, not a reuse.
7. **No CPU readback in the RHI.** Nothing in `IGraphicsManager` or any backend
   reads a texture back; the only `glReadPixels` in the tree is a test-side GL
   shortcut (`Game/Billiard/BilliardPhysicsRegression.cpp:48`). Acceptance
   therefore has to be visual and GPU-side, or must add readback as an
   explicitly named new capability.
8. **Texture slot budget has no spare environment array.** `global_textures` is
   `brdfLUT`/`skybox`/`terrainHeightMap`
   (`Framework/Common/cbuffer.h:230-234`) bound `t6`/`t10`/`t11`, and
   `frame_textures` is `t7`/`t8`/`t9` (`:236-240`, `:242-258`). The shared root
   signature declares exactly `SRV(t0, numDescriptors = 12)` (`:275`) and the
   Vulkan pipeline layout binds exactly 12 sampled images
   (`RHI/Vulkan/VulkanPipelineStateManager.cpp:175-176`). A thirteenth is
   possible but is a declared change to every backend, not a free slot.
   Resolved by the merged K-48 decision (D-A): no thirteenth slot — the
   interior set grows as extra layers inside `t10` (see 2.3 Slots).

### 1.3 What is offline today, and must stay labelled offline

The engine's current answer to "what lights an interior" is authored outside
the runtime and loaded as files. This is the half of the red line:

- The skybox/IBL triple is **baked by `cmft_cli`**:
  `hdr_skybox.bat:2` (raw faces, `dds,rgba16f,facelist`), `:5` (irradiance,
  `--filter irradiance --dstFaceSize 512`), `:8` (radiance,
  `--filter radiance --mipCount 9 --glossScale 10 --glossBias 1
  --lightingModel phongbrdf`). There is no runtime equivalent of any of the
  three.
- The scene format asks for **18 face files** per environment: `posx` to `negz`,
  `irradiance_posx` to `irradiance_negz`, `radiance_posx` to `radiance_negz`
  (`Framework/SceneGraph/SceneObjectSkyBox.hpp:18-92`; `GetTexture(index)`
  asserts `index < 18` at `:84-86`).
- Loading packs them into a **two-cube array** with a fixed layout
  (`skybox.size = 2`): GL
  `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:482-603`
  (`GL_TEXTURE_CUBE_MAP_ARRAY` at `:491`, `kMaxMipLevels = 10` at `:485`,
  `glTexStorage3D` depth `faces * 2` at `:513-517`, `size = 2` at `:568`);
  D3D12 `RHI/D3d/D3d12GraphicsManager.cpp:639-670` (`CreateTextureCubeArray
  (format, w, h, 2, mipLevels)`, which allocates `DepthOrArraySize = cubes * 6`
  per `RHI/D3d/D3d12RHI.cpp:1278-1287`); Vulkan
  `RHI/Vulkan/VulkanGraphicsShadow.cpp:87-153` (`GenerateTextureResource(sky,
  12, eCubeArray, eSampled, ...)` at `:93-94`, `size = 2` at `:90`).
- The resulting **layout and mip contract** is: cube layer 0 holds the visible
  skybox at mip 0 and the irradiance map at mip 1; cube layer 1 holds the
  prefiltered radiance chain. The shader proves it: irradiance is sampled at
  `float4(N, 0.0f)` level `1.0f`, radiance at `float4(R, 1.0f)` level
  `rough * MAX_REFLECTION_LOD` with `MAX_REFLECTION_LOD = 9.0f`
  (`Asset/Shaders/HLSL/pbr.frag.hlsl:121-148`). The Viewer panel uses the same
  split - slices 0-5 at mip 0, slices 0-5 at mip 1, then slices 6-11 at mip 0
  (`Framework/DrawSubPass/GuiSubPass.cpp:518-551`).
- Interior indirect light for the walk-up and mixed-use buildings is **baked
  Cycles atlases**, selected by a generator flag (`--bake-lighting`,
  `scripts/generate_city_building.py:40`; implementation
  `scripts/city_building/lightmap.py:1,300-373`), described in
  [procedural-city-building.md](procedural-city-building.md):1363-1373.
  Packages without them fall back to a **flat 14% interior environment** term
  (same document, `:1370-1371`).
- Room cells, apertures and glazing classification are compiled **at export
  time**, not at runtime: `scripts/city_building/visibility.py:1` ("Compile
  room cells and visibility apertures from the authored solids"), the glazing
  surface set at `:9`, per-storey room cells at `:28-35`, aperture coverage at
  `:37-83`.
- The K-40 HDR sky effort is an input to all of this and is a *baked*
  deliverable that is **still in flight, not merged**: it exists on
  `feat/k40-hdr-skybox` as a scene-scoped environment selection
  (`Scene::m_EnvironmentPrefix`, `m_EnvironmentExtension`, `m_EnvironmentExplicit`
  and `HasExplicitEnvironment()` in `Framework/SceneGraph/Scene.hpp`, with
  `SkyBox->SetName(...)` driving the 18-file load), verified read-only from that
  branch. `docs/architecture/visibility-buffer-rendering-design.md:22` records
  K-40 as an independent HDR-sky effort and
  `docs/architecture/modularization-roadmap.md:598` still lists the K-39/K-40
  plan deliverables as pending. Two consequences for this plan: none of it is
  runtime capture, and its model selects **one** environment per scene, so a
  per-material pool of interior sets is not available from K-40 as it stands
  (K-44 section 11-1 calls that extension "the actual K-46 plumbing").

Explicitly **absent** from the repository today: interior mapping as a live
shading feature, a runtime-captured interior cubemap, and any probe abstraction.
Two claims need care in both directions:

- A parallax-occlusion-mapping function **does** exist but is dead code:
  `Asset/Shaders/HLSL/functions.h.hlsl:331-370` implements `ParallaxMapping`,
  `heightMap` is bound at `t5` (`Framework/Common/cbuffer.h:247`), and the only
  call site is commented out (`Asset/Shaders/HLSL/pbr.frag.hlsl:6-9`). It is
  therefore not a capability the runtime uses, but it is not absent either, and
  K-44 (E13) records it as a reserved lever. This plan does not claim to add the
  first POM support.
- There is no probe abstraction of any kind in master: no reflection-probe
  component, and exactly one scene-scoped environment
  (`global_textures.skybox`, `cbuffer.h:230-234`). The only cube array the
  runtime ever writes is depth (`GraphicsManager.cpp:365-371`). K-44 states the
  same conclusion (section 9 risks): distance and blend work for probes is *new engine
  feature* work and must be scoped as such, not assumed present.

Any claim that this engine already captures or shades interiors at runtime would
be false.

## 2. Section 1 - the runtime interior capture path (future goal)

### 2.1 Candidates

**Candidate A - extend the shadow-map path.** Treat an interior probe like an
omni light: reuse `BeginShadowMap`/`EndShadowMap`
(`Framework/Interface/IGraphicsManager.hpp:53-59`) and the per-layer loop in
`Framework/DrawPass/ShadowMapPass.cpp:13-81`, but bind a color target.

- Pro: six-face iteration, per-slice target binding and a dedicated geometry
  pipeline variant already exist and run on all four backends.
- Con: the interface is named for depth and takes `light_index` first; the two
  backends that need it most allocate cube arrays as depth-only resources
  (gap 1.2-2). Reaching through it for color means renaming a stable interface
  while every existing caller still means depth. The shadow path is also
  registered with `PIPELINE_FLAG::SHADOW` and `A2V_TYPES_POS_ONLY`
  (`Framework/Manager/PipelineStateManager.cpp:118-133`), which cannot show a
  probe the room's materials - the one thing an interior capture needs.

**Candidate B - a dedicated capture pass plus a widened resource API.** Add an
`InteriorProbePass` implementing the existing `IDrawPass`
(`Framework/Interface/IDrawPass.hpp`), registered into `m_DrawPasses`
(`Framework/Manager/GraphicsManager.cpp:55-64`) **before** the geometry pass;
add `IGraphicsManager::BeginProbeFace(probe, face, frame)` /
`EndProbeFace(...)` modelled on the shadow pair; and add a generalized
color cube-array allocation that closes gaps 1.2-1, 1.2-2 and 1.2-3.

- Pro: pass ownership of begin/end framebuffer state stays exactly where the
  K-33 design puts it ("pass ownership should decide begin/end and framebuffer
  state", `deferred-rendering-and-gfx-config-plan.md`); the shadow contract is
  untouched; the missing color cube array becomes an explicit, reviewable
  interface change instead of a side effect; and the capture pass can reuse the
  real `PBR` pipeline so a probe sees what the player sees.
- Con: four backends each need a new resource path, and the pipeline table
  needs a capture variant (culling and depth-write policy for an interior,
  shadow write off).

**Candidate C - keep it offline, add per-room authored probe sets.** Generate
one baked environment per room with the existing `cmft` and Cycles tooling and
index it by room id.

- Pro: zero RHI change, zero frame cost, matches how 1.3 already works.
- Con: it is not a runtime capability at all. A closing door, a moved fixture
  or a different sun angle cannot change it, which is precisely the deficiency
  recorded at `procedural-city-building.md:1416-1422`.

**Recommendation: Candidate B, staged, with Candidate C retained as the
permanent fallback tier.** A is rejected because it stretches a depth-only
contract across four backends to carry a color result, and because its
pipeline cannot show materials. C is kept as the degradation target, not the
mechanism. B is the only candidate whose first step is a reviewable interface
widening rather than new rendering behavior, and it leaves the shadow path
byte-identical.

### 2.2 Capture timing, frequency and scheduling

Nothing in this table exists yet; these are the proposed values.

| Aspect | Proposal | Why it fits the engine as built |
| --- | --- | --- |
| Trigger | Event-driven only: room-cell entry or exit, a door leaf crossing an openness threshold, a light-state change bucket, or an explicit "recapture now" debug action | `GetSceneRevision()` (`SceneManager.hpp:25`) changes once per scene load, far too coarse; the exporter already distinguishes rooms and apertures (`visibility.py:28-83`) |
| Amortization | One cube face per frame per in-flight probe, so a capture spans 6 frames | Per-slice binding is already the norm (`OpenGLGraphicsManagerCommonBase.cpp:1099-1110`, `D3d12GraphicsManager.cpp:1257-1258`, `Metal2RHI.mm:1151-1152`), so face-at-a-time adds no new backend state |
| Concurrency | At most one probe mid-capture; a bounded queue of 4 requests, oldest superseded request dropped | Keeps the cost to one small render pass per frame and copies the one-request-per-frame-boundary precedent of the RHI switch controller (`RhiSwitch.hpp:58`) |
| Minimum interval | 250 ms floor per probe, 1000 ms default | Keeps a dwell-triggered recapture off the frame budget throughout a door animation |
| Frame budget | 1.5 ms or less of added GPU time at the default face size, measured inside the existing readout (`GuiSubPass.cpp:447-459`) | The Viewer already plots frame rate, so a regression is visible without new instrumentation |
| Never runs | While `RhiSwitchState != Running` (`RhiSwitch.hpp:73`), during a session retirement window (`RenderSession.hpp:41-44`), or while a settle gate is open | Probe arrays are session-owned GPU resources; the K-33 rule that deferred-only resources "remain session-owned and are retired before RHI/session replacement" applies verbatim |

### 2.3 Target texture format, mips and slots

- **Format.** `RGBA16F` per face, matching the offline contract's own choice
  (`hdr_skybox.bat` writes `dds,rgba16f`) so a captured probe and a baked
  environment are interchangeable at the sampler, exactly as K-44 section 10 fixes it:
  `RGBA16F` in memory with `BC6H` cooked on disk where possible (its E11). The
  render-target gap is 1.2-1; the sampled-side formats already exist.
  `RGBA32F` is rejected: it doubles capture bandwidth for no headroom a room
  needs.
- **Mips.** Base face plus four filter levels for the first release, capped by
  the existing shader ceiling `MAX_REFLECTION_LOD = 9`
  (`pbr.frag.hlsl:133`) and deliberately below the baked chain's nine levels,
  because runtime mip generation is 2D-only and D3D12-only (gap 1.2-4, K-44 E9),
  which is also why K-44 section 10 requires **authored** levels rather than a driver
  `GenerateMipmaps`. Widen only if the visual gate demands it. This requires
  closing gaps 1.2-3 and 1.2-4 first.
- **Layout.** Per the K-48 global resource decisions (merged 2026-12-28,
  `render-global-resource-constraints.md` D-A row t10), the interior set is
  **not a new binding and not a standalone array**: it rides the existing
  `frame.skybox` `TextureCubeArray` at `t10` as **appended cube layers**
  beyond the loader's current packing. Within that array the original
  discipline stands: **`size = 2 x probe count`** pairs — cube layer `2i` is
  probe `i`'s prefiltered radiance chain and cube layer `2i + 1` is the same
  probe's irradiance; radiance and irradiance are separate **layers**, never
  the same cube's mip 0 and mip 1 (K-44 hazard H-K40: the loader's
  irradiance-is-mip-1 arrangement is an accident of
  `slice = i % 6, mip = i / 6` with an asserted half resolution
  (`RHI/D3d/D3d12GraphicsManager.cpp:645-655`) and must not be inherited by
  interior layers). The former "never pack into `frame.skybox`" objection
  assumed unconditional global sampling of layers 0/1
  (`Asset/Shaders/HLSL/pbr.frag.hlsl:128`); it is resolved by the per-material
  base-layer selection below (K-48 D-B material-carrying block, budget slot
  (3)), not by a new slot.
- **Slots (original sketch, superseded below).** The plan initially assumed an
  `interiorProbe` array at a new `t12`, appended to `global_textures`
  (`cbuffer.h:230-234`) and the `REGISTER` block (`:242-258`) — a genuine
  widening, since `SRV(t0, numDescriptors = 12)` (`:275`), the Vulkan
  `texture < 12` binding loop
  (`RHI/Vulkan/VulkanPipelineStateManager.cpp:175-176`), the Vulkan per-draw
  pool of `12 * block` sampled images
  (`RHI/Vulkan/VulkanGraphicsRendering.cpp:618-622`) and the D3D12 fixed
  12-entry per-draw array (`RHI/D3d/D3d12GraphicsManager.cpp:955-961`) would
  all have to move together. K-44's consequence was accepted as the cost
  driver: *"the binding budget, not the algorithm, is the expensive part."*
  A WebAssembly `Texture2DArray` variant stays mandatory either way, because
  `cubeShadowMap` and `skybox` already carry one (`cbuffer.h:251-253`) and
  K-44 E8 records that WASM has no cube type at all, so the interior layers
  need the same hand-written face selection.
- **Slots — decided by K-48 (no widening).** The `t12` sketch above is
  superseded: K-48 D-A froze the twelve-slot contract across backends and
  assigned the interior set to **route 1 (array growth) inside `t10`**, with
  the per-material base-layer index carried through the b12 material CBV
  table under D-B budget slot (3) (N is pinned at 6; interior style block is
  one of the six). No `numDescriptors` change, no Vulkan loop/pool edit, no
  D3D12 12-entry array widening is part of this plan anymore; if measured
  VRAM or layer budgets ever exceed what `t10` growth can carry, that is a
  K-48 revision (N/layers change only there), not a feature-PR decision.
- **When the slot decision is made.** Done — 2026-12-28, by the merged K-48
  decision record, ahead of the "end of K45.3" fallback this section
  originally set. The measurements criteria 2 and 5 still feed the *layer
  budget* (probe count, face size, recapture interval), just not the slot
  route. K-33's `t4`/`t5` alias precedent (3.4) remains the model for how a
  pass-scoped alias must declare itself (t11 hard rule applies to any future
  depth reuse).
- **Selection in the shader.** Per-material, not per-draw. K-44 E4 is decisive
  and I accept it: the D3D12 root signature declares
  `RootConstants(num32BitConstants = 17, b11)` (`cbuffer.h:272`) and
  `PerBatchConstants` already occupies exactly 17 floats - `modelMatrix` 16 plus
  `vegetationWindMode` 1 (`cbuffer.h:78-85`). There is no room for one more
  per-draw scalar without changing the root signature on all four backends, so
  the interior-set index rides the material, through `material_textures`
  (`cbuffer.h:221-228`) and the existing `DrawBatchContext.material` member
  (`FrameStructure.hpp:22`), and the K-45 decision is only *how the index is
  assigned*: per room type for an authored set, per captured room for a runtime
  set, with a distinct sentinel value meaning "no interior set" (section 4 row 1).
  Note this makes the probe index a **material-level** choice, so a single
  window pane cannot vary it per instance; per-instance variation is a K-46
  plumbing item, consistent with K-44 section 11-1.

### 2.4 Multi-room budget

With the H-K40 split of 2.3, one probe is **two** cubes: a base face plus four
prefiltered radiance levels (about 1.33 x face-area x 6 faces x 8 bytes for
`RGBA16F`) and a single-level irradiance cube (6 x face-area x 8 bytes, no chain
needed after convolution). That is about 0.4 MiB per 64 px probe and about
1.5 MiB per 128 px probe:

| Face size | Per probe | 8 probes | 16 probes | Verdict |
| --- | --- | --- | --- | --- |
| 64 px | 0.4 MiB | 3.2 MiB | 6.4 MiB | Default. Adequate for a diffuse-dominant room seen through glass. |
| 128 px | 1.5 MiB | 12 MiB | 24 MiB | Permitted only for the single probe nearest the camera. |
| 256 px | 6 MiB | 48 MiB | 96 MiB | Rejected for a first release; no current budget reserves this. |

For scale, the engine's existing cube-array allocation is 512x512 `D32` with
`size = kMaxShadowMapCount`, i.e. 8 cubes and 48 depth layers, about 48 MiB
(`Framework/Manager/GraphicsManager.cpp:365-371`, format constants at
`Framework/Common/GfxConfiguration.hpp:48-55`), even though
`Framework/DrawPass/ShadowMapPass.cpp:26-27` only fills up to
`kMaxCubeShadowMapCount = 2` of them per frame. The proposal is therefore
**8 resident probes at 64 px (about 3 MiB) plus one promoted 128 px probe (about
1.5 MiB)** - a small fraction of what the cube shadow path already reserves.
Reuse the detail-prefetch slot discipline directly: one promoted slot at a time,
capped at 1 MiB, released on exit rather than cached twice
(`procedural-city-building.md:844-866`, and "No new cache or second speculative
upload slot is required" at `:862-863`). Tie residency to the same rule as
interior geometry: a probe lives only while its room cell lives, so leaving a
building releases its probes with the interior scene objects (`:838-842`).

## 3. Section 2 - window interior follow-up update (future goal)

### 3.1 Viewpoint and anchor sampling refresh

- The capture happens at a **room anchor**, never at the camera. Anchors come
  from the authored room cell (centre at eye height), derived from data the
  exporter already writes (`visibility.py:28-35`). This is what keeps head
  motion from changing a room's environment.
- The **view** side selects the probe by the room the *window* belongs to.
  Camera position (`Framework/Common/cbuffer.h:70`, carried per frame by
  `DrawFrameContext : PerFrameConstants`,
  `Framework/Common/FrameStructure.hpp:15`) drives selection only; it must
  never drive capture.
- Two independent clocks follow from this: anchor capture (2.2 triggers, tens
  of frames) and per-batch probe selection (every frame, and free - an integer
  index).

### 3.2 Orientation switch, hysteresis and throttling

- A room whose anchor sits within about 0.75 m of an aperture with a strong
  exterior gradient is the only case where capture orientation matters. For
  those, capture at the fixed cell centre and rely on the filter chain rather
  than switching anchors; switching on view direction produces oscillation for
  no measured gain.
- Where an orientation choice is genuinely needed (a long gallery), require a
  **0.5 s dwell** past the threshold plus a **0.15 cosine hysteresis band** before
  switching, and route the switch as an ordinary capture request through the
  2.2 queue. The precedent for a state change guarded by a settle window is the
  switch controller (`Runtime/RhiSwitch.hpp:67,69-70`).
- Coalescing: a request arriving while its probe is mid-capture collapses into
  one trailing capture instead of extending the queue, mirroring the existing
  streaming rule "turning away defers a not-yet-published chunk without
  dropping a resident one" (`procedural-city-building.md:857-860`).
- The throttle is the 250 ms per-probe floor plus the single in-flight probe of
  2.2. There is no separate timer and no per-frame cost.

### 3.3 Relationship to the existing skybox, IBL and shadow probes

This is where the design is most likely to be got wrong, so it is stated as
invariants:

1. **The exterior skybox/IBL array keeps its exact layout.** Layer 0 mip 0 is
   the skybox, layer 0 mip 1 is irradiance, layer 1 is the radiance chain
   (`pbr.frag.hlsl:121-148`; loaders
   `OpenGLGraphicsManagerCommonBase.cpp:506-568`,
   `D3d12GraphicsManager.cpp:639-670`,
   `VulkanGraphicsShadow.cpp:96-149`). Interior capture never writes
   `frame.skybox`.
2. **Interior and exterior ambient is an energy *partition*, not an addition.**
   K-44 section 9 is accepted verbatim on this point, and it is the one place where
   reading K-44 changed K-45's proposed shading rule. `pbr.frag.hlsl:150-153`
   computes `ambient = (kD * diffuse + kS * specular) * ambientOcc` and then
   `linearColor = ambient + Lo`, so *adding* an interior term to that `ambient`
   is a guaranteed overbright, and roughness-dependent double counting follows if
   the same authored radiance is also fed through the `kS` prefiltered path.
   Inside the window footprint the interior term **replaces** the sky ambient,
   scaled by one `interiorWeight` (mask x NoV x distance fade), with the pair
   summing to at most 1. `ambientOcc`, the `metallicMap` blue channel sampled at
   `:114`, keeps its occlusion meaning and must not be reused as the interior
   weight. The aperture graph the exporter already compiles supplies the mask
   (`scripts/city_building/visibility.py:9,35`), so the weight is derived data and
   not a new authoring burden.
3. **Degradation, and which floor is which.** Two different fallbacks must not be
   conflated. Per K-44 section 10 the *default* path is **no interior at all** - opaque
   tinted glazing on the backends that do not blend (E16) and the legitimate
   empty window of the streaming-unload case (E17,
   `procedural-city-building.md:120-124`). Separately, the baked-package fallback
   of a flat 14% interior environment term
   (`procedural-city-building.md:1370-1371`) applies to interiors whose atlases
   are absent. A failed capture must fall back to the first of these, never to
   black and never to a stale frame's content, and the numeric target for a
   working capture is K-44's asserted ratio rather than an opinion: an interior in
   the 150-300 lux bedroom / 300-750 lux kitchen band against a 1000-2000 lux
   overcast sky (section 9, REF-5) - darker than the sky by day, much brighter at night.
4. **The BRDF LUT is shared and is never recaptured.** `frame.brdfLUT` is
   material-independent and produced once by an init pass
   (`Framework/DispatchPass/BRDFIntegrator.cpp:15-26`), which runs in
   `GraphicsManager::BeginScene` (`Framework/Manager/GraphicsManager.cpp:338-344`)
   and therefore is not part of the frame loop at all.
5. **Interior probes are not shadow maps and consume no shadow budget.** The
   `t7`/`t8`/`t9` arrays (`cbuffer.h:249-251`) and `kMaxShadowMapCount = 8`
   (`GfxConfiguration.hpp:48`) stay untouched.
6. **Baked Cycles atlases remain authoritative for static indirect, and one
   receiver has one owner.** A captured probe supplies the *dynamic* term only,
   and the two must not be blended into one texture. Per K-44 section 8 and section 12-6, baked
   or hero interiors (real geometry plus lightmap atlases) and interior-mapped
   windows are **mutually exclusive per window**: "never both on one receiver".
   K-45 encodes whichever flag the package carries and adds no runtime override,
   so the renderer cannot break the rule - which is the specific artifact K-44
   calls unfixable in a shader (a captured exterior array bleeding through a
   window of a loaded interior, section 9 risks). The recorded finding that baked bounce
   does not follow a moving door, with the explicit caution that "an indirect
   probe was not added for this case" and that a probe is only justified at an
   interior opening with stronger indirect transfer
   (`procedural-city-building.md:1416-1422`), is simultaneously the reason to
   propose this and the reason to scope it narrowly.
7. **Probes are for real interiors; interior-mapped panes are not a probe.** K-44
   section 9 recommends option B - the interior ray *is* the parallax correction, so a
   fake room is authored radiance of a known volume rather than an environment
   probe. K-45 accepts that division and scopes itself to the case K-44 labels C:
   diffuse irradiance for *real* resident interiors, with cross-room
   contributions admitted only through visible apertures and probes behind walls
   rejected independently of any box-projected lookup (K-44 E18, quoting
   `procedural-city-building.md:1408-1416`). Where a pane is interior-mapped, the
   authored route stays and this plan's capture path must not run for it. This is
   why 2.2 triggers on room-cell residency rather than on window visibility.

### 3.4 K-33 deferred hook points (explicit)

The K-33 design record is on master and its own gate is recorded at
`docs/architecture/modularization-roadmap.md:633-636`. More useful for this plan,
the in-flight `feat/k33-deferred` branch (PR#132) has already landed the part of
K-33 that this design touches, and two of its decisions bind K-45 directly:

- **The G-buffer is exactly two attachments**: `G0` albedo + material alpha and
  `G1` octahedral normal + roughness + metallic
  (`feat/k33-deferred:Asset/Shaders/HLSL/gbuffer.frag.hlsl:12-14,51-53`,
  `deferredlight.frag.hlsl:5-7`), allocated as fixed single-sample RGBA8 next to
  the existing offscreen targets
  (`feat/k33-deferred:Framework/Manager/GraphicsManager.cpp:169-183`). There is
  **no object/material id attachment**, so this plan must not assume one; K-45's
  probe index is therefore a material input (2.3), never something resolved out
  of the G-buffer.
- **K-33 obtained its two extra sampled textures by aliasing, not by widening the
  table.** It binds G0/G1 over the `aoMap` and `heightMap` material slots
  (`feat/k33-deferred:Framework/Common/cbuffer.h:260-267`, with the reason given
  in-place: neither is sampled by any compiled shader, since AO texturing is
  unused and `ParallaxMapping` is disabled), substituting them in the existing
  12-entry per-draw array only while `Frame::resolveGBuffer` is set
  (`feat/k33-deferred:RHI/D3d/D3d12GraphicsManager.cpp:1007-1020`,
  `Metal2RHI.mm:1099-1105`). This is the precedent K-45 should follow wherever an
  alias exists, and the reason 2.3's `t12` widening is presented as a cost rather
  than a formality.

Where each stage attaches:

| K-33 pass row / branch pass | Interior role |
| --- | --- |
| Shadow / visibility (`ShadowMapPass`) | unchanged; probes never compete for shadow slots (3.3-5) |
| Geometry (`DeferredGeometryPass`, `m_bGBuffer` at `feat/k33-deferred:Framework/DrawPass/DeferredGeometryPass.hpp:18`) | the **capture pass runs before this row**, as its own `IDrawPass`, re-rendering the room with the existing material pipeline into one probe face |
| Sky / environment (`SkyBoxSubPass`, now inside the lighting pass) | source of the exterior term; the 3.3-2 aperture weight is evaluated here or in lighting, never by writing `frame.skybox` |
| Lighting / G-buffer resolve (`DeferredLightingPass`, `m_bGBufferResolve` at `feat/k33-deferred:Framework/DrawPass/DeferredLightingPass.hpp:25`) | the **only consumer** of the interior probe, reading `t12` with the layer supplied per material (2.3) |
| Transparency | the windows themselves: glass keeps its forward path and is excluded from capture content, otherwise a room captures its own glazing and self-oscillates |
| Overlay (`OverlayPass`) | debug preview of captured faces, added to the existing global-texture panel beside the 18 skybox sub-images (`Framework/DrawSubPass/GuiSubPass.cpp:518-586`) |

Per-pass target state follows the K-33 requirement that all formats, clear values
and packing be declared once for pass setup, and the branch's mechanism for that
is the per-pass flag pair on the base class
(`feat/k33-deferred:Framework/DrawPass/BaseDrawPass.cpp:17-18`,
`BaseDrawPass.hpp:30-33`) - so an interior capture pass should be expressed as a
third such flag, not as a special case inside `GeometrySubPass`. Because the
capture pass needs no G-buffer at all and takes its layer index from the
material, this design consumes no G-buffer attachment budget.

## 4. Section 3 - K-44 research handoff interface

K-44 was read at `a9d9831` (its own section 10 defines this hand-off, and its
section 1 engine-baseline rows, cited here as **E3**, **E4**, **E8** to **E11**,
**E16** to **E22**, plus its section 9 carry the load). This section is a
reconciliation, not a guess: each row states what K-44 fixes, what K-45 answers,
and - importantly - where reading K-44 **changed** this plan. K-44 wins any
conflict.

| # | Interface (K-44 section 10 row) | K-44 fixes | K-45 answer, and what changed here |
| --- | --- | --- | --- |
| 1 | **Set identity** | An interior set is one cube-array slice group, addressed by an index carried **on the material or instance, never a per-draw float**, because E4 shows the 17 root constants are exactly full. | Capture writes one cube layer per room and the material carries the layer index. **Changed:** an earlier K-45 draft routed this through `DrawBatchContext` per batch; E4 (`cbuffer.h:78-85,272` - `modelMatrix` 16 + `vegetationWindMode` 1 = 17, matching `RootConstants(num32BitConstants = 17, b11)`) makes that impossible without a root-signature change on four backends, so 2.3 now puts it on the material. Per-instance variation is deferred to K-46, matching K-44 section 11-1. |
| 2 | **Slice and mip convention** | Identical to the skybox convention so one sampler and one roughness rule serve both (`E6`: radiance mip = `rough * LOD_max`, `pbr.frag.hlsl:133-146`). | Accepted: captured radiance levels are prefiltered into the same LOD-to-roughness mapping so `brdfLUT` and `MAX_REFLECTION_LOD = 9` are reused verbatim. |
| 3 | **Irradiance placement** | Hazard **H-K40** (K-44 section 11-2): the D3D12 loader derives `slice = i % 6`, `mip = i / 6` for `i < 12` and *asserts* irradiance is exactly half resolution (`D3d12GraphicsManager.cpp:645-655`), coupling irradiance to slice 0 / mip 1 as a coincidence. K-44 requires an interior set **not** to smuggle irradiance into a mip level. | Accepted. **Changed:** 2.3 now allocates `size = 2 x probe count` - one radiance cube and one separate irradiance cube per probe - instead of reusing the skybox packing. The cost is stated in 2.4 and it also drops a hidden resolution constraint (a captured irradiance level no longer has to be exactly half the radiance base). |
| 4 | **Storage format** | `RGBA16F` in memory, `BC6H` cooked on disk where possible (E11), and **authored mips** because runtime mip generation is D3D12-only (E9). | Accepted: 2.3 targets `RGBA16F`, and gap 1.2-4 is now recorded as both "2D-only" and "D3D12-only" per E9. A captured probe is filtered by K-45's own passes rather than trusting a driver `GenerateMipmaps`. |
| 5 | **Energy contract** | section 9: `ambient = (kD * diffuse + kS * specular) * ambientOcc` then `+ Lo` (`pbr.frag.hlsl:150-153`), so adding an interior term to the same `ambient` is "a guaranteed overbright". It must be a **partition** - inside the window footprint the interior replaces the sky term, scaled by a mask - and the sum stays at most 1. `ambientOcc` (the `metallicMap` blue channel, `:114`) keeps occlusion semantics and must not carry the interior weight. Also: no shared exposure exists, because `pbr.frag` uses Reinhard (`:156`) while `skybox.frag` uses the exponential curve (`:19`) - E10. | Accepted, and this is the largest rewrite in this document. **Changed:** 3.3-2 now states a partition with a single `interiorWeight` rather than my earlier additive exterior/interior blend, and 3.3-6 adds the double-lighting invariant K-44 borrows from UE: one lighting source per receiver per term. The tone-map inconsistency becomes an explicit K-45 prerequisite (new K45.0b below), since no energy assertion means anything while two curves disagree. The numeric acceptance target is K-44's: interior luminance in the 150-300 lux bedroom / 300-750 lux kitchen band against a 1000-2000 lux overcast sky (section 9, REF-5) - i.e. assert the ratio, not a screenshot opinion. |
| 6 | **Ownership rule** | section 8 and section 12-6: baked or hero interiors (real geometry plus lightmap atlases) and interior-mapped windows are **mutually exclusive per window**; "never both on one receiver". K-44 names the worst artifact as a captured exterior cube array bleeding through a window of a loaded interior. | Accepted as a hard rule in 3.3-7. K-45 consumes whichever flag the package carries and adds no runtime override, so the rule cannot be broken from the renderer. |
| 7 | **Authoring and transfer** | Cross-layout 2D images cooked to cube arrays (section 3 option D), reusing the K-32 cook and manifest design. K-45 must decide whether a capture is persisted as a cooked asset or is volatile per session. | K-45 decides **volatile per session** for the first release: captured probes are session-owned GPU resources retired with the render session (3.3, 2.2), never written back to a package. A disk cache is a K45.6 item, and 3.3-3 keeps the baked asset authoritative when present. |
| 8 | **Degradation** | section 10: a "no interior" path must exist and be the **default** - opaque tinted glazing per backend (E16) and the streaming-unload case (E17, `procedural-city-building.md:120-124`). | **Changed:** 3.3-3 previously named the flat 14% term as the floor. Per E16/E17 the default is no interior at all, and the 14% term is the *package-level* fallback when no baked atlases exist; the two are now stated separately so a reviewer cannot read either as the other. |
| 9 | **Inspection** | E21 (K-44): reuse the Viewer face and mip debug views through `CreateTextureView` (`GuiSubPass.cpp:518-586`). | Accepted, and made testable: 2.2's staleness and section 5 criterion 1's required artifacts are exactly "which slice, which mip, how stale", expressed as panel rows rather than a new tool. |

Two K-44 rows still need its confirmation rather than being settled here, and
both are **open for K-44 review**: (a) whether an interior set reuses the
`environment` asset-prefix mechanism or gets its own metric, given K-40's
scene-scoped single-environment selection (K-44 section 11-1, verified on
`feat/k40-hdr-skybox` as `Scene::m_EnvironmentPrefix` /
`HasExplicitEnvironment()` with `SkyBox->SetName(...)`), which K-44 itself calls
"the actual K-46 plumbing" for a many-set pool; and (b) whether the strict-load
completeness rule K-40 chose (a missing or undecodable member fails the load by
name) applies to a *captured* set, where a face can legitimately fail to render.
K-45's assumption for (b) is fail-soft with a logged name and the 3.3-3 floor,
because a capture failure is a runtime condition and not an asset error.

## 5. Acceptance criteria

These define `done` for a later implementation segment, not for this document.

1. **The captured frame is visible.** In the Viewer, the global-texture panel
   shows all six faces of the live interior probe for the room the camera
   occupies, updating while the session runs, in the way it already shows the
   18 skybox sub-images (`Framework/DrawSubPass/GuiSubPass.cpp:518-586`).
   Required artifacts: one screenshot of that panel and one through-window
   screenshot of the room, both inspected for the affected platform and exact
   revision per `AGENTS.md`. A successful build or an unopened file is not
   evidence.
2. **Update latency budget.** From trigger (room-cell entry, or a door leaf
   crossing its threshold) to the probe visibly reflecting it: 6 frames or
   fewer for the face chain plus one settle frame, and 1000 ms or fewer wall
   clock at the default interval, measured per backend. No frame may exceed
   the 1.5 ms added GPU budget of 2.2. A stall, a black face, or a face still
   stale past the bound is a failure, not a partial pass.
3. **Energy partition is measured, not asserted by eye.** K-44 section 9 requires a test
   instead of an opinion, and this plan adopts it: render the same fixed camera
   twice, with and without the interior term, and require the pane region's mean
   luma to move by a bounded factor while the frame *outside* the pane moves by
   essentially nothing. Both halves of that discipline already exist in the repo -
   cross-backend skybox face-selection, tone-mapping and vertical-orientation
   checks in `Test/RHI/Vulkan/VulkanGraphicsTest.cpp` (K-44 E22, whose
   "vertical texture orientation" trap a new cube producer hits again), and
   matched-crop luma deltas on bakes
   (`procedural-city-building.md:1416-1420`). The target ratio is K-44's REF-5
   band from 3.3-3. Because the two shaders tone-map differently (K-44 E10:
   `reinhard_tone_mapping` at `pbr.frag.hlsl:156` against
   `exposure_tone_mapping` at `skybox.frag.hlsl:19`), this criterion is
   meaningless until segment K45.0b of section 6 lands, and the run must record
   the exposure used.
4. **Three-platform CI.** Every implementation segment in section 6 changes
   source, so none gets the documentation exemption: the exact revision must
   pass Windows, Linux and macOS in the full CircleCI scope of
   `.circleci/config.yml`, plus a revision-specific record under
   `docs/verification/` produced with the CircleCI troubleshooting skill
   (`.github/skills/circleci-troubleshooting/SKILL.md`). A quick-scope or
   single-platform run never counts, and pending, skipped or absent jobs are
   reported as unknown.
5. **No regression on existing paths.** Forward rendering parity with the
   feature off; `frame.skybox` layout, the `t7`-`t9` shadow arrays and the
   `PBR BRDF CS` init pass unchanged (3.3-1, 3.3-4, 3.3-5); every existing
   binding index identical whether 2.3 aliases or widens; the K-33 deferred
   `gbuffer0`/`gbuffer1` alias of `t4`/`t5` unbroken if K-45 lands on top of it;
   and `ctest -L fast` still runs with no window or GPU
   (`Test/CMakeLists.txt:106-114`).
6. **Cross-backend and session identity.** Probes invalidate correctly across a
   backend hot switch and a session `Retire` (`RenderSession.hpp:41-44`,
   `RhiSwitch.hpp:58`), with no growth in live texture handles after N
   switches - the same shape as the borrowed-reference assertions already in
   `Test/Framework/RenderServicesTest.cpp`.

## 6. Implementation staging (event anchors)

Anchors are events, not dates, and each needs its own authorization. This
document authorizes none of them.

| Segment | Output | Anchor that opens it | Exit gate |
| --- | --- | --- | --- |
| K45.0 | This plan reviewed; section 4's nine reconciliation rows accepted by K-44 and its two open rows answered | `k45:plan-reviewed` **and** `k44:final` | Section 4 has no "open for K-44 review" rows |
| K45.0b | Shared tone-map and exposure resolution, so an energy assertion means anything: `pbr.frag` and `skybox.frag` currently use different curves (criterion 3, K-44 E10). K-44 section 12-3 lists this as the first-slice cost driver of its own HDR item, and K-45 depends on it | K45.0 accepted, **and** a scope ruling on who owns E10 - K-45 needs it, and it is not obviously interior work | Visual parity on all four backends; criterion 5 |
| K45.1 | Close gaps 1.2-1, 1.2-2 and 1.2-3: an HDR color render target and a color cube array with mips on all four backends; no rendering behavior change | K45.0 accepted | Focused resource tests per backend; criterion 4 |
| K45.2 | `InteriorProbePass` plus `BeginProbeFace`/`EndProbeFace` as a third per-pass target-state flag (3.4); one probe captured, faces amortized, sampled by nothing | K45.1 accepted | Criterion 1 on one backend |
| K45.3 | Filter chain: cube mip generator, irradiance convolution and roughness prefilter into the two-layer H-K40 layout of 2.3, replacing the `cmft` step for the interior path only. Also produces the measured VRAM and ALU numbers K-44 sequencing item 6 requires before any slot decision | K45.2 accepted | Criteria 1 and 2 on all four backends, plus the measurement set |
| K45.4 | Consumption: interior layers appended to the `t10` skybox array (K-48 D-A route 1; the former alias-or-`t12` choice is closed), material-carried base-layer index with a "no set" sentinel through the b12 block (K-48 D-B slot (3)); the 3.3-2 energy partition and the 3.3-3 fallback | K45.3 accepted, **and** `k33:implementation-landed` for the deferred resolve hook of 3.4, **and** K45.0b accepted | Criteria 1, 3, 4 and 5 |
| K45.5 | Multi-room residency, the 8+1 promotion budget of 2.4, the dwell and hysteresis of 3.2, and the 3.3-7 exclusion of interior-mapped panes from capture | K45.4 accepted | Criteria 2, 5 and 6 |
| K45.6 | Deferred: 256 px quality tier, readback-based automated comparison (gap 1.2-7), a cooked cache instead of a volatile per-session set (section 4 row 7), WebAssembly variant, probe sharing across adjacent rooms | Separate authorization | Out of K-45 scope |

Note that K45.0b may be absorbed by K-44's own follow-up or by K-33's transparency
row instead of becoming K-45 work; the dependency, not the ownership, is what this
plan asserts.

**Cross-window degradation (K-48 D-A, name it in every acceptance view).** Because
the interior set shares the single `t10` binding, a view through one window into
a room that itself shows another interior has no second array to sample: the
shading **degrades to the single nearest interior's layers** for that window,
never to two interiors. This is a pinned behavior change versus the plan's
pre-K-45 draft assumption of independent per-window interior sets, and any
staging demo or visual gate that could observe it must cite this paragraph
rather than treat the degradation as a bug.

## 7. Risks and fallback

| Risk | Why it is real here | Mitigation and fallback |
| --- | --- | --- |
| Backend capability, not the shader, is the critical path | Gaps 1.2-1, 1.2-2 and 1.2-3 are four independent new resource paths, Vulkan is the strictest (`VulkanGraphicsManager.cpp:169-175,251-280`), and K-44 section 1 consequence 1 reaches the same conclusion from the other direction: "the binding budget, not the algorithm, is the expensive part" | K45.1 is standalone and revertible on its own. If a backend cannot take a color cube array, that backend stays on the 3.3-3 default (no interior) while others proceed; no per-backend format improvisation |
| A new binding slot silently mis-binds | `t12` requires the descriptor counts of 2.3 to move together (root signature `numDescriptors = 12`, the Vulkan `texture < 12` loop, the `12 * block` pool, the D3D12 12-entry array), and a missed one mis-binds rather than failing. K-33's alias precedent (`cbuffer.h:260-267`) also means `t4`/`t5` may already be occupied by a G-buffer when K-45 lands | Try the alias route first and only widen if no unsampled slot exists; make criterion 5's "every existing binding index identical" the first gate of K45.4. If a backend cannot take a thirteenth sampled image, K45.4 does not ship - it does not reuse the skybox slot |
| Captured self-contamination and feedback | Window glass and the probe's own anchor geometry get captured into the probe, so repeated captures amplify; K-44 section 9 names the analogous cross-bleed (a captured array seen through a window of a loaded interior) as the worst artifact and "not fixable in the shader alone" | Exclude the glazing surface set (`visibility.py:9`) and that room's transmissive batches from the capture draw by filtering the existing batch list; enforce the 3.3-6 one-owner rule in data, not in the shader |
| Overbright and double lighting | K-44 section 9 gives three concrete mechanisms - additive ambient into `pbr.frag.hlsl:150-153`, the same authored radiance consumed by both the `kD` and `kS` paths, and tone-map position hiding the error | The 3.3-2 partition is the fix, and criterion 3 makes it a measurement: matched fixed-camera luma inside and outside the pane, with the exposure recorded. Never accept "it looks fine in the screenshot" while E10 stands |
| Energy mismatch between captured and baked environments | Baked radiance comes from `cmft --lightingModel phongbrdf` with a documented mip ladder (`hdr_skybox.bat:8`); a runtime filter will not be numerically identical, and K-44 section 11-3 asks interior radiance to reuse the same LOD-to-roughness mapping | Prefilter into the `MAX_REFLECTION_LOD = 9` convention (2.3), keep the two as separate terms (3.3-2, 3.3-6), and gate K45.3 on a matched-pair comparison in the style of `procedural-city-building.md:1416-1420` |
| Frame-time regression in dense interiors | Six faces times up to nine rooms is a real cost, and the streaming path already shows 55 to 122 ms frame gaps during interior uploads (`procedural-city-building.md:884-891`) | One in-flight probe, 64 px default, 1.5 ms budget measured with the existing FPS plot (2.2, criteria 2 and 5); drop to the 3.3-3 default whenever the budget is missed rather than queueing deeper |
| Resource lifetime across hot switch | Probe arrays are session-owned, and Vulkan refuses to release a texture during frame recording (`VulkanGraphicsManager.cpp:193-195`) | Tie every probe to the `RenderSessionGeneration` and retire with the session (`RenderSession.hpp:41-44`); criterion 6 tests it directly |
| K-44 revises an interface row after this plan | Section 4 records two rows still open for K-44 review, and K-44 is dated the day after this plan was drafted | K45.0 is a hard gate: no source segment opens while a section 4 row is open. The reconciliation column makes any later K-44 change a one-row edit instead of a rewrite |

## 8. Explicit non-goals

- No production code, shader, CI configuration or asset change. This file is
  the only artifact.
- No claim that any runtime capture exists today. Section 1.3 lists what is
  offline; section 1.2 lists what is absent.
- No interior *mapping* shading decision of its own. K-44 sections 2 to 9 owns the
  octahedral, atlas, parallax-blinds, glass-tint, sun-overlay and
  layered-furniture choices, including its section 9 finding that an interior-mapped pane
  is **not** a probe case (3.3-7). This plan only fixes the hand-off it inherits.
- No replacement of the baked Cycles lightmap path
  (`procedural-city-building.md:1363-1373`), which stays authoritative for
  static indirect light and for the receiver it owns under 3.3-6.
- No change to K-33, K-40 or K-43 scope; this document only names where it
  attaches to them, including the K45.0b dependency that may belong elsewhere.
