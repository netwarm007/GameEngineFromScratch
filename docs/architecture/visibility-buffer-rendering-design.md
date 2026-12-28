# Visibility Buffer rendering pipeline design (K-43)

## Status

Design only. This document authorizes no production code. It is the review
basis for K-43, ordered by the user on 2026-12-25 ("generate a Visibility
Buffer first, then render a GBuffer from the Visibility Buffer, then
lighting") and dispatched by 司需 with the reference article by John Hable,
*Visibility Buffer Rendering with Material Graphs*
(https://filmicworlds.com/blog/visibility-buffer-rendering-with-material-graphs/).
Process: design → 司需 initial review → user final review; implementation
starts only after `k43:user-final-approval`.

Related work:

- **K-33 deferred rendering is a hard prerequisite.** The user ruled on
  2026-12-25 that deferred rendering is implemented first and Visibility
  Buffer second. K-33 is designed
  (`deferred-rendering-and-gfx-config-plan.md`) but **not implemented** on
  `abe61f8` (survey: no `DeferredGeometryPass`, no G-buffer shader, no
  deferred path; only the design document).
- K-39 FFT water and K-40 HDR sky are independent; this design reuses the
  same shared-HLSL rule (no per-frame vertex baking, backend shaders derived
  from shared HLSL) and does not block them.

## 1. Requirements and acceptance criteria

1. Geometry is rasterized once into a **Visibility Buffer**: a packed U32 per
   pixel, `(drawCallId << NUM_TRIANGLE_BITS) | triangleId`.
2. A **Material pass** (compute) turns the Visibility Buffer into a GBuffer:
   fetch the triangle's vertices, reconstruct perspective-correct attributes
   with derivatives, evaluate the material, write the same G-buffer layout the
   K-33 deferred path defines.
3. A **Lighting pass** (compute) consumes the GBuffer as a **buffer/UAV
   product per the K-48 global resource decisions**
   (`render-global-resource-constraints.md`): the product route is **D-A
   route 3** (structured-buffer/UAV instead of new SRV slots); the color
   attachment count constraint comes separately from **D-C** (scene MRT ≤ 2
   and no G3) and must not be read as a side effect of choosing the buffer
   path — they are independent clauses. Any depth read in the visibility
   pipeline aliases t11 under the t11 one-purpose-per-pass hard rule — the
   implementation PR must declare which phase (write or read) claims t11 and
   commit the alias together with its binding code.
4. The Visibility path must be selectable at run time (forward / deferred /
   visibility) with the existing frame-boundary and session-reconstruction
   invariants, and must keep forward as the compatibility mode.
5. Material coverage matches the engine's current PBR material set (base
   color, metallic/roughness, normal, AO, emissive, alpha) with texture
   sampling driven by analytic derivatives.

Out of scope for the first implementation is listed in §6.

## 2. Reference model (what the article establishes)

Three passes, with the material step split from lighting so a GBuffer still
exists for later effects:

```
Visibility pass : rasterize geometry, output U32 (drawCallId | triangleId)
Material pass   : CS, per material, ID -> vertices -> barycentric + analytic
                  derivatives -> MaterialEval -> GBuffer (UAV)
Lighting pass   : CS, GBuffer -> light (identical to deferred lighting)
```

Multi-material handling is a classify-then-dispatch chain:

1. count pixels per material (Material Count),
2. prefix sum (Material Start),
3. second pass over the visibility buffer appending each pixel's XY into a
   per-material region of the Pixel XY buffer,
4. one **indirect compute dispatch per material** over that material's pixel
   range.

The decisive technique is **analytic partial derivatives**: reconstruct
`CalcFullBary` (DAIS paper Appendix A; the article's 2022 corrected form) to
get the perspective-correct barycentrics *and* their screen-space derivatives,
then `InterpolateWithDeriv` for every vertex attribute and the chain rule down
every path to a texture sample, ending in an explicit `SampleGrad`. Only nodes
on a path to a texture sample need derivatives (Arnold's "derivative sink";
the article estimates 5–10% of nodes), so the extra ALU is small while the
win is quad utilization: at ~1 px/triangle the deferred material pass runs 4
invocations per pixel against 1 for visibility; at ~10 px/triangle about 2
against 1. The article's Dx12 toy-engine numbers at 1080p (RTX 3070) show the
visibility material pass equal to the deferred material pass at low density
and ahead as density rises, with an extra ~0.3 ms of classify/sort overhead —
i.e. the win is workload-dependent, not universal.

## 3. Current engine state (integration facts, `abe61f8`)

| Area | Evidence | Consequence for K-43 |
| --- | --- | --- |
| Pass model | `Framework/Interface/IDrawPass.hpp:8` (`Draw(Frame&)`), `Framework/DrawPass/BaseDrawPass.hpp:10-24` (subpass list, `BeginPass/Draw/EndPass`), `BaseDrawPass.cpp:5-17` (subpass order = vector order) | A visibility pass is a new `IDrawPass` with ordered subpasses; no registry changes needed. |
| Pass construction | `Framework/Manager/GraphicsManager.cpp:35-60` — `m_InitPasses`, then `m_DispatchPasses`, then `m_DrawPasses = {ShadowMapPass, ForwardGeometryPass, OverlayPass}` | Insertion point is this constructor; the visibility pass set replaces/precedes `ForwardGeometryPass` in the draw order and must keep `OverlayPass` last. |
| Frame execution | `GraphicsManager::Draw()` `GraphicsManager.cpp:243-256`; `BeginScene()` `:289-295` dispatches init passes; `Tick()` `:64-128` | New dispatch passes must be added to `m_DispatchPasses`/`m_InitPasses` in the same way as `BRDFIntegrator`. |
| Compute support | `Framework/Interface/IDispatchPass.hpp:7`, `Framework/DispatchPass/BaseDispatchPass.hpp:7-12`, `BRDFIntegrator.cpp:7-25` (shader by name, `GenerateTextureForWrite`, `BindTextureForWrite`, `Dispatch`), `IGraphicsManager.hpp:61-67` | The material/lighting passes are `IDispatchPass` implementations; only texture UAV exists today, so **structured-buffer UAV helpers are new**. |
| Frame targets | `GraphicsManager::createFramebuffers()` `:130-175`, `ResizeCanvas()` `:177-207` — single RGBA8 color + optional MSAA + shared D32 depth | **No MRT/G-buffer allocator exists**; the G-buffer target set is new shared infrastructure (owned by the graphics manager, recreated on resize). |
| Draw-time data | `GeometrySubPass.cpp:8-16` selects `"PBR"`, sets pipeline state, `DrawBatch(frame)`; backends realize batches | Per-draw and per-primitive identity is **not** exposed today; the visibility pass needs a stable drawCallId/triangleId contract (§5.1). |
| Indirect commands | none found (OpenGL `glDispatchCompute`; D3D12 direct `Dispatch`) | **Indirect dispatch is a new backend capability** (§6 deferral candidate). |
| Shaders | shared HLSL sources (`Asset/Shaders/HLSL/*.comp.hlsl`), D3D12 loads compiled artifacts (`D3d12PipelineStateManager.cpp:10-48`), Metal builds compute pipelines (`MetalPipelineStateManager.mm:135-165,224-229`) | Material/lighting CS derive from shared HLSL; per-backend artifact generation and coverage must be explicit (article's approach assumes Dx12). |
| Reconstruction | `Runtime/RhiComposition.hpp:20-40,81-92`, `Runtime/RhiSwitch.cpp:74-112,139-156` | Passes and G-buffer targets are session-owned; a switch rebuilds them and the frame plan. |

## 4. Target architecture

### 4.1 Pass set

```
m_InitPasses    : BRDFIntegrator (unchanged)
m_DispatchPasses: [new] VisibilityClassifyPass   (count + prefix sum + pixel XY)
m_DrawPasses    : ShadowMapPass
                  VisibilityGeometryPass        (new; replaces ForwardGeometryPass
                                                 in visibility mode)
                  GBufferResolvePass           (new; fullscreen/CS material pass)
                  LightingPass                 (new; CS, from the K-33 design)
                  SkyBoxSubPass / transparency  (unchanged, after lighting)
                  OverlayPass                   (unchanged, last)
```

Two new interfaces are needed:

- `IGraphicsManager::CreateColorTarget/CreateDepthTarget/CreateBufferUAV…`
  style helpers for an MRT set (G0 albedo+alpha, G1 normal+roughness, G2
  position/reconstruction, depth) following the K-33 G-buffer layout.
- Structured-buffer UAV creation/binding and a **buffer-backed indirect
  dispatch** entry point (`DispatchIndirect`), implemented per backend
  (D3D12 `DispatchIndirect`, Vulkan `vkCmdDispatchIndirect`, Metal
  `dispatchThreads:threadsPerThreadgroup:` with an indirect buffer, OpenGL
  `glDispatchComputeIndirect` where available).

### 4.2 Per-draw identity

The visibility pass writes `(drawCallId, triangleId)`. Both must be stable and
recoverable:

- `triangleId` = primitive index within the draw (the engine already tracks
  index arrays and material indices in `SceneObjectMesh`; see
  `SceneObjectMesh.hpp:16-17,43-61`). It is assigned at batch build time.
- `drawCallId` = index into a per-frame **draw-call table** that the
  visibility pass fills: vertex-buffer start, index start, material id, and
  the transform/instance data the material pass needs. This table is the
  "draw call element data" of §2 and does not exist today; it is built once
  per frame by the pass (CPU) or by a compute pass.

The material id used for classification is the **engine material key**
(`SceneObjectMaterial` name/key), not a generated shader permutation: today the
engine has one PBR pipeline (`"PBR"`), so the first implementation classifies
by *material object*, and material graphs remain a single shared shader (see
§6 for the material-graph boundary).

### 4.3 Material classification

`VisibilityClassifyPass` (compute, one thread per pixel, or tile-based):

1. `MaterialCount[id]++` for each visibility pixel (atomics),
2. prefix sum into `MaterialStart`,
3. second pass: `PixelXY[MaterialStart[id] + atomic offset] = pixel coord`.

Then one indirect dispatch per material with the pixel count from
`MaterialCount`. This is exactly the article's flow and is unchanged in the
first implementation; tile classification (article §"multiple materials")
is only needed when a material's pixels are spread across many tiles.

### 4.4 Material pass and derivatives

Per material, for each of its pixels:

1. Load `U32 id`, split `drawCallId`/`triangleId`.
2. Load the draw-call element record (vertex/index offsets, material id).
3. Load the 3 indices, then the vertex attributes (position, normal, tangent,
   texcoord, color) as today laid out in `SceneObjectVertexArray`
   (`SceneObjectVertexArray.hpp:7-11`: `position`, `normal`, `texcoord`,
   `tangent`).
4. `CalcFullBary` (article's corrected form) on the homogeneous clip-space
   positions to get `m_lambda, m_ddx, m_ddy` (pixel-scaled, y-flipped).
5. `InterpolateWithDeriv` for each attribute; chain-rule the derivatives
   through the material's UV math to a `SampleGrad`.
6. Write G0/G1/G2 through UAVs.

Because the engine's material path is a fixed PBR shader (not a graph), the
derivative chain is hand-written in the shared HLSL material CS, mirroring the
existing `pbr.frag.hlsl` math. This is the boundary the article's generator
would otherwise automate (§6).

### 4.5 Lighting pass

Unchanged from the K-33 deferred design: a compute pass that reads G0–G2 +
depth and writes the lit color target. Reusing it is the point of producing a
GBuffer rather than shading directly from the visibility buffer.

### 4.6 Hot switch and reconstruction

Mode selection (forward / deferred / visibility) follows the K-33 plan: a
frame-boundary request, no overlap, explicit preflight failure with the old
mode retained. The pass set and G-buffer targets are session-owned, so a
reconstruction retires them with the session and rebuilds the frame plan; the
visibility draw-call table and classification buffers are per-frame and must
not survive a switch (they hold stale batch pointers).

## 5. Work breakdown

### 5.1 Prerequisites (K-33 first)

User-ruled order: K-33 implemented, then K-43. Concretely K-43 depends on:

- the G-buffer layout and target ownership from K-33 (`DeferredGeometryPass`,
  `GBufferResolve`, `LightingPass`),
- the forward↔deferred hot-switch machinery.

This design is written so the visibility pass can be designed and reviewed
before K-33 lands, but **no K-43 implementation starts before
`k33:implementation-landed`**.

### 5.2 Stages

| Stage | Scope | Gate |
| --- | --- | --- |
| K43.1 | Shared HLSL visibility geometry shader (output packed id) + draw-call table + visibility buffer target; CPU-side classification on a fixed scene; headless pass-order test. | `k43:user-final-approval` and `k33:implementation-landed`. |
| K43.2 | Material CS with `CalcFullBary`/`InterpolateWithDeriv`/`SampleGrad` + G-buffer UAV write; single-material (PBR) path. | K43.1 accepted. |
| K43.3 | Classification compute (count/prefix/pixel-XY) + per-material indirect dispatch; multi-material. | K43.2 accepted; indirect dispatch implemented per backend. |
| K43.4 | Mode switch (forward/deferred/visibility) reusing the K-33 transition; three-platform verification. | K43.3 accepted. |
| K43.5 | Deferred items from §6 as demanded. | Separate authorization. |

## 6. Coverage and explicit deferrals

| Item | Decision | Reason |
| --- | --- | --- |
| Forward / deferred / visibility run-time switch | In scope (K43.4) | User requirement; reuses K-33 transition. |
| PBR material coverage (base color, metallic/roughness, normal, AO, emissive, alpha) | In scope (K43.2) | Matches the engine's current material set. |
| Material graphs (artist node graphs, per-node derivative sinks) | **Deferred** | The engine has one PBR shader, no graph IR; the article's generator is not applicable yet. The design keeps the derivative chain hand-written in shared HLSL. |
| MSAA | **Deferred** | Visibility + MSAA needs the article's part 2 (decoupled visibility multisampling); the engine's current MSAA path is forward-only. |
| Transparency | **Deferred** | Needs a separate visibility/GBuffer policy; K-33 already defers it after lighting. |
| Indirect dispatch | In scope for K43.3, but per-backend capability work | No indirect commands exist today (§3). |
| Tile-based material classification | **Deferred** | Only needed for materials whose pixels are spread across many tiles; the count/prefix/pixel-XY chain covers the first implementation. |
| Software VRS, visibility TAA | **Deferred** | Article parts 3–4; not required. |
| Nanite-style virtualized geometry | **Out of scope** | Different problem (custom rasterizer); the article positions it as complementary. |
| Shadow pass, sky, overlay | Unchanged | Not part of the visibility chain. |

## 7. Risks and open questions

1. **Backend coverage**: indirect dispatch and structured-buffer UAVs must be
   implemented and tested per backend (D3D12, Vulkan, Metal, OpenGL). OpenGL
   may lack `glDispatchComputeIndirect`; the fallback is a small number of
   direct dispatches (one per material) until an indirect path exists.
2. **Bandwidth**: the article's win is workload-dependent; at low triangle
   density the visibility path can be *slower* (extra classify/sort passes).
   Acceptance must therefore measure, not assume: triangle-density sweep at a
   recorded resolution and hardware, compared against the deferred path.
3. **Draw-call table cost**: building the table per frame is CPU work and must
   be measured; a cached table invalidated by the scene revision is the likely
   answer (`SceneManager::GetSceneRevision` already exists).
4. **Depth**: the visibility pass needs depth for the lighting pass; the first
   implementation reuses the existing depth target and writes the G-buffer
   without a pre-pass (the article's PrePass is an optimization).
5. **Material identity**: classification by material object is correct only
   while one material maps to one pipeline; if per-material shader variants
   appear, the id must become a shader-permutation key.

## 8. Test plan

- **Headless framework tests** (`Test/Framework`, fake graphics manager in the
  style of `RenderServicesTest.cpp:27-100`): pass order, classification buffer
  contents on a synthetic visibility buffer, G-buffer target creation and
  resize, and that a session reconstruction drops the visibility targets.
- **Shader-level tests**: the barycentric/derivative math against a CPU
  reference on known triangles (perspective-correct interpolation and
  derivatives at a known pixel), including the y-flip and pixel scaling.
- **Visual acceptance**: a fixed scene at a recorded triangle density, screen
  captures from forward, deferred, and visibility compared; the same captures
  across Windows/Linux/macOS.
- **Gate**: full-scope CircleCI on the exact revision, plus the measured
  density sweep from §7.2.

## 9. Implementation anchors

- `k43:design-merged` — this document merged. No code may precede the next
  anchor.
- `k43:user-final-approval` — user's final review passes; required for any
  implementation.
- `k33:implementation-landed` — K-33 deferred rendering implemented (user
  ruled order; K-33 is not implemented on `abe61f8`).
- K43.1 starts only after both approvals above; the earliest practical window
  follows the K-33 implementation segments (planned from 2026-12-26).
