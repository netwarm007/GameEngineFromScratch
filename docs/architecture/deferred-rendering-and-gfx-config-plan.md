# Deferred rendering and graphics configuration plan

## Status

This is a design and sequencing record for K-33. It does not implement
deferred rendering or change runtime behavior. K-34 is a read-only manifest
review: the requested `application-gfx-config-manifest-plan.md` is not present
on the inspected master baseline (`89a13969`), so the manifest card is marked
open and revision work is required before implementation.

The target date is `2026-12-16 23:59 +08:00`. Dates below are event anchors,
not estimates of agent turnaround time.

The rebased master baseline is `4367346e`; K-26 first segment is anchored at
`fc323dbb`. K-32 Phase B (`gefscook` extraction, manifest, atomic writes) is
authorized as a later design-implementation step only after this event anchor;
it is not implemented by this document.

## Existing evidence

### Draw passes and sub-passes

- `GraphicsManager::Initialize()` owns pass creation. It currently constructs
  `ShadowMapPass`, `ForwardGeometryPass`, and `OverlayPass`
  (`Framework/Manager/GraphicsManager.cpp`).
- `ForwardGeometryPass` contains `GeometrySubPass` and `SkyBoxSubPass`
  (`Framework/DrawPass/ForwardGeometryPass.hpp`). `OverlayPass` contains
  `DebugOverlaySubPass` and `GuiSubPass`
  (`Framework/DrawPass/OverlayPass.hpp`).
- `BaseDrawPass::Draw()` executes sub-passes in vector order.
  `BeginPass()`/`EndPass()` remain the pass-level backend boundary
  (`Framework/DrawPass/BaseDrawPass.cpp`).
- Passes receive `IGraphicsManager` and `IPipelineStateManager`; sub-passes
  receive the same services. This supports narrowly adding pass/sub-pass
  composition without introducing a second universal GPU API.

### Runtime RHI switching

- The runtime already owns reconstruction and cross-backend switching. The
  frame-boundary controller is `Running -> FirstFrame -> Running`, with
  retirement, recovery, and orderly exit behavior in
  `Runtime/RhiSwitch.hpp` and `Runtime/RhiSwitch.cpp`.
- `RhiFrameDriver` keeps simulation paused for switching and reconstructs the
  scene session without reloading the CPU scene.
- Viewer uses `IRhiSelectionProvider` and `RhiSwitchController` through the
  existing ImGui `渲染后端` menu. Fresh `GuiSubPass` instances are re-bound
  after reconstruction.

### Application configuration

- `GfxConfiguration` is the existing application/graphics configuration object.
  It contains dimensions, sample counts, depth/stencil settings, app name,
  and the OpenGL perspective convention.
- `AppDescriptor` is the application composition description. It carries app
  name, logic/module factories, and whether the RHI selection UI is enabled.
- No application graphics-config manifest file was found in the inspected
  baseline. `GfxConfiguration` and `AppDescriptor` are therefore the evidence
  inputs for a future manifest design, not proof that one already exists.

## K-33 target architecture

### DrawPass composition

Add a deferred implementation selected by the graphics-mode state rather than
adding mode-specific branches throughout frame traversal:

| Pass | Shared responsibility | Forward mode | Deferred mode |
| --- | --- | --- | --- |
| Shadow/visibility | Light data, indices, shadow commands | Unchanged | Unchanged |
| Geometry | Produce scene material/geometry work | Existing `GeometrySubPass` writes color/depth | G-buffer sub-pass writes MRT data and depth |
| Sky/environment | Environment/supplemental scene rendering | Existing sky-box sub-pass | Sky/atmosphere sub-pass after lighting or explicit fallback |
| Lighting | Resolve visible scene | Combined in forward geometry | G-buffer resolve pass plus point/spot/directional lighting |
| Transparency | Alpha-blended work | Existing/overlay ordering | Post-G-buffer forward pass, explicitly avoiding G-buffer overwrite |
| Overlay | Debug, ImGui, capture UI | Existing `OverlayPass` | Existing `OverlayPass`; render last and do not depend on G-buffer textures |

The implementation should introduce a deferred `DrawPass` or pass set behind a
common graphics-manager selection boundary. Sub-passes should remain small
pipeline units; pass ownership should decide begin/end and framebuffer state.
The exact C++ names are implementation choices, not part of this design
acceptance.

### G-buffer and sub-pass split

The first implementation should minimize format/backend variance:

| Resource | Proposed use | Format/format handling |
| --- | --- | --- |
| G0 | Packed albedo/diffuse plus alpha policy | Backend-compatible renderable format agreed before implementation |
| G1 | Normal and roughness | Normal encoding choice must be shared by HLSL/SPIR-V/DXIL/metal artifacts |
| G2 | World/view position or position-reconstruction data | Reject per-backend ad-hoc transforms; document clip-space convention |
| G3 | Object/material ID and emissive/mask data | Only if needed; prefer no unused channel |
| Depth/stencil | Geometry depth and stencil gating | Reuse shared depth semantics; preserve MSAA decision |

All formats, clear values, and packing must be declared once for pass setup.
Shared HLSL should continue to generate backend artifacts; deferred GLSL/MSL
copies are not an acceptable source architecture.

Sub-pass stages:

1. `DeferredGeometrySubPass`: draw opaque geometry and populate MRT/depth.
2. `DeferredLightVolumeSubPass` or full-screen deferred resolve:
   directional, global, point and spot light data; sample/volume form chosen
   from backend evidence.
3. `DeferredTransparencySubPass`: forward-compatible blended geometry after
   lighting.
4. `DeferredSkySubPass`: environment rendering after lighting with depth test.
5. `OverlayPass`: debug and ImGui after scene resolution.

Light accumulation should use existing clip-space and shadow-map contracts.
A deferred implementation must not redefine camera/light matrices per pass.

### Runtime graphics-mode state

Graphics mode is independent of RHI backend: `Forward` and `Deferred` may be
available on a backend only if preflight proves pipelines/resources are ready.

Suggested state:

```text
Running(Forward|Deferred)
  -> ModePreflight -> ModeActivating -> FirstFrame -> Running(new mode)

ModePreflight failure -> Running(old mode) + explicit error
Mode activation failure before retirement -> old pass set/resources
Failure after retirement -> reject new pass set; reconstruct old mode once
Recovery failure -> stop rendering and exit orderly
```

The controller should process one mode request at a complete frame boundary,
similar to RHI switching. It must reject overlapping requests, expose active
and pending mode, and provide no silent fallback. The UI request is a state
transition, not direct vector mutation or in-place pass rewiring.

Use a pass generation independent of scene revision. Rebuilding the pass set
invalidates borrowed render targets, pipeline caches, sub-pass references, and
GUI/resource caches. CPU scene and ImGui layout state remain intact.

### Viewer hot switch

Add a graphics mode control beside the existing `渲染后端` menu in Viewer.
The first form is a small `渲染管线` menu: `Forward`, `Deferred`, with the
active mode checked and unavailable targets disabled with a reason.

The same `GuiSubPass` may draw the control, but the request must reach a
runtime-owned mode controller. A switch is not complete until a usable
framebuffer has been presented and the first mode frame passes its settle
gate. The existing RHI switch progress/error patterns should be reused, not
duplicated.

Preserve docking, floating positions, GUI interaction state, and scene state.
No GUI/panel layout rebuild is allowed merely to change graphics mode.

### Shared RHI and graphics-mode migration

Backend switching and graphics-mode switching are separate, but both retire
GPU resources. A combined backend + deferred-mode request is not the first
release contract. Sequence:

1. Stop simulation at a complete frame boundary.
2. Quiesce/present wait and retire the active pass set/resources.
3. Recreate the target graphics pass set for the unchanged RHI backend, or
   execute RHI reconstruction and then create the selected pass set.
4. Restore scene GPU resources and ImGui renderer state using the generation
   contract.
5. Publish success only after one rendered/presented frame.

If RHI switching and mode switching are requested together, reject or queue
only as one explicit operation; do not overlap two state machines.

## Fallback and coexistence

- Forward remains the compatibility/default mode.
- Deferred is opt-in until backend-specific first-frame and visual acceptance
  are complete.
- Preflight failures keep Forward and report a reason.
- A backend may omit deferred pipelines and remain usable in Forward.
- A later automatic fallback policy is possible only as an explicit manifest
  rule; a factory or UI must not silently change modes.
- Forward and Deferred share shadow, sky, camera, lighting CPU preparation,
  overlay, scene snapshot, RHI reconstruction, and ImGui ownership.
- Deferred-only resources and pipelines remain session-owned and are retired
  before RHI/session replacement.

## K-34 gfx-config manifest review

The initial K-34 review found no `application-gfx-config-manifest-plan.md` in
the repository. This is a pre-implementation blocker for manifest work, not a
reason to invent a replacement schema in C++.

Before implementation, the manifest plan must define:

- authoritative field names and merge precedence, including `gfx.rhi.default`,
  `gfx.rhi.override`, `gfx.mode.default`, and `gfx.mode.override` (names remain
  pending Phase-1 schema approval);
- startup default and explicit override behavior, with source provenance;
- RHI and graphics-mode availability constraints and explicit diagnostics;
- Viewer/Billiard ownership and inherited defaults;
- unsupported fields, unknown keys, and unknown manifest-version behavior;
- CLI/config/manifest precedence (`CLI > config/explicit manifest >
  app-specific defaults > portable build defaults`, exact merge order pending
  schema review);
- hot-reload rules, if any;
- schema validation and diagnostics;
- secrets-free portable data (no host/absolute-path/runtime secrets);
- fallback policy explicitly separated from compatibility mode.

This document proposes no production schema yet. It is consistent with the
existing RHI roadmap's rule that unavailable support and failed initialization
must be reported, and it extends that rule to graphics mode.

## Acceptance

### Focused tests

- Pass/sub-pass construction and draw order, forward mode parity.
- Deferred G-buffer layout/clear and MRT state setup.
- Deferred point/directional/spot lighting, shadow and sky ordering.
- Mode preflight and rejection; no overlapping mode requests.
- Active mode and first-frame settle timeout.
- Forward -> Deferred -> Forward transitions.
- RHI switch with Forward and Deferred state, recovery and orderly exit.
- Scene, ImGui, docking and floating layout preservation.
- Invalid G-buffer format/config produces explicit failure, not fallback.

Mark window/GPU-free tests `fast`. Native tests remain the visual gate.

### Native verification

Exercise each supported backend's Forward baseline and Deferred mode on
Windows, Linux, and macOS. Inspect:

- geometry, normals, albedo and depth behavior;
- shadow and point-light correctness;
- transparency and sky/environment order;
- no G-buffer leakage, stale textures or resource growth;
- Viewer debug panel and ImGui visibility;
- live hot switch and RHI cross-switch recovery;
- saved layout/docking and floating placement.

Single-platform success, compile-only success and screenshot creation do not
replace the exact-revision three-platform CircleCI gate.

## Event anchors

| Anchor | Output | Gate |
| --- | --- | --- |
| 2026-12-16 design freeze | K-33/K-34 evidence and G-buffer contract reviewed | No unresolved pass/resource ownership |
| 2026-12-16 implementation authorization | K-33 first pass and K-34 manifest revision scope approved separately | Human scope decision |
| 2026-12-16 K-33 pilot | Forward/Deferred split, one backend, one focused test group | Forward parity and deferred smoke |
| 2026-12-16 acceptance package | Native evidence, docs/verification record, and PR | Only after the repository source/CI gate passes |
| Deadline | `2026-12-16 23:59 +08:00` | Deliver status; unknown CI remains unknown |
