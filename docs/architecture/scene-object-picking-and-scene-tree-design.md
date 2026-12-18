# Scene object picking and scene-tree selection design

## Status

Design only. This document does not authorize production changes, roadmap
changes, commits, pushes, or pull requests. It is the review basis for the
K35 object-selection and scene-graph-linkage effort.

Related work:

- K33: forward/deferred rendering configuration.
- K34: RHI switching, session reconstruction, and selection preservation.
- Vulkan implementation plan: native presentation and resource constraints.

The implementation deadline for the initial review anchor is D24 (2026-12-16).

## 1. Requirements and acceptance criteria

The first release provides one selected drawable geometry node:

1. Left-click on a geometry object selects it.
2. Left-click on another geometry object replaces the selection.
3. Left-click on blank viewport space clears the selection.
4. The selected object gets a white extra envelope/outline.
5. The corresponding scene-graph node is selected.
6. If the scene-graph node is outside the open tree or below the viewport,
   ancestors open and the tree scrolls to reveal the node.

Acceptance is per active frame and per active RHI. A hit is a stable
`SceneGeometryNode` identity, not a graphics API handle or a `DrawBatchContext`
pointer.

### 1.1 Hit priority

| Priority | Rule |
| --- | --- |
| 1 | ImGui or another application-owned UI window owns the pointer: no scene hit test. |
| 2 | Pointer must be inside the Viewer image rect. Docking, floating windows and Retina scale may change the rect. |
| 3 | Only visible `SceneGeometryNode` instances participate. Hidden nodes, inactive scenes and destroyed scene revisions are excluded. |
| 4 | Skybox, lights, cameras, bones, terrain not in a normal geometry draw batch, and empty nodes are not selectable in the first release. |
| 5 | A valid hit must be a PBR/geometry draw batch visible in the current frame. |
| 6 | Overlapping geometry resolves to the nearest drawable surface in camera depth. CPU ray and GPU ID picking must agree within one drawable-depth tie tolerance. |
| 7 | Instanced or transparent geometry is explicitly out of first-release scope unless a later implementation adds its batch semantics. |

The first-release tie rule is deterministic: nearest depth, then lowest scene
node traversal rank, then node identity. This prevents GPU rasterization order
from changing selection. Backface hits follow the active mesh draw convention;
they are not silently made double-sided.

### 1.2 Blank definition

Blank means:

- outside the Viewer image;
- inside the image but over no eligible geometry;
- over the skybox;
- over a hidden or culled node;
- over depth-only/GUI/debug geometry;
- or the picking readback is invalid or stale.

A stale readback must clear no selection until the frame generation is known;
at that frame boundary, timeout/readback mismatch maps to blank or rejects the
pick according to the runtime-fallback contract. No pointer event may show an
object from a previous scene revision.

### 1.3 Overlap and depth

Overlapping objects are resolved by world-space ray intersection or the current
GPU depth/ID buffer. If the CPU and GPU implementations differ, GPU ID picking
is not authoritative unless both hit the same primitive depth and the ID pass
draw semantics match normal draws. CPU exact triangle intersection should be
the reference test for small fixtures.

Depth assertions include:

- near and far clipped triangles are not returned;
- a front object hides a rear object;
- a fully hidden object cannot be selected;
- wire/debug overlay is never part of hit tests;
- the same cursor maps to the same node after camera orbit and nonzero DPI
  scaling;
- forward and K33 deferred configurations select the same node for the same
  camera and scene.

### 1.4 Selection cardinality and transitions

The first release is single-select. It is a deliberate fixed state:

```text
NoSelection -> hit geometry -> GeometrySelected(node)
GeometrySelected(a) -> hit b -> GeometrySelected(b)
GeometrySelected(a) -> hit blank -> NoSelection
NoSelection -> blank -> NoSelection
```

No modifier or Ctrl-extend behavior is promised. Selection survives scene
animation and camera movement while the node exists and remains part of the
scene revision. Selection is cleared on scene replacement, node removal,
impossible node lookup, or a readback that cannot be attributed to the current
scene/frame generation.

### 1.5 Multi-RHI and forward/deferred consistency

The host coordinate, cursor position and scene selection state must not contain
RHI-specific pixel conventions. Implementations use the frame's viewport,
top-left/bottom-left framebuffer flag and DPI-aware rect to produce a normalized
coordinate.

Forward and deferred modes must use the same eligible-batch list and the same
stable node ID mapping. A RHI switch preserves selection by stable node key and
rebinds it after scene GPU reconstruction. Failure after retirement uses the
K34 recovery state and must not publish selection against a partially recreated
session.

## 2. Picking implementation comparison

### 2.1 CPU ray picking

Build a ray from the normalized Viewer cursor through the inverse view-projection
matrix. Intersect eligible geometry. The practical implementation has two
tiers:

1. Conservative world-space AABB first pass.
2. Exact per-mesh triangle/ray intersection in the hit candidate set.

The existing scene graph contains `SceneGeometryNode`, scene-object geometry,
mesh/vertex/index arrays and render transforms, but no documented BVH or
ray-query service. `GetRenderTransform()` can supply the batch transform.
Without a spatial index, CPU picking is acceptable for the initial small
scene but is not suitable as an unbounded general viewer solution.

Benefits: no extra GPU pass, no extra target, deterministic CPU tests, and
fallback support for every RHI.

Risks: CPU geometry copies may diverge from GPU vertex/index byte order or
mesh transforms; animation/simulation transform differences must be read from
the same `DrawBatchContext.node->GetRenderTransform()` source; visibility,
culling and MSAA do not help or hurt CPU depth, so occlusion must use a depth
query or exact front-to-back intersection.

Recommendation: implement CPU ray picking as the first release and fallback.
Add a small mesh AABB cache keyed by scene revision and a bounded exact
triangle pass. Do not claim large-scene scalability.

### 2.2 GPU color-ID picking

An ID pass renders only eligible geometry to an offscreen RGBA target using
a stable node ID encoded in RGB or RGBA. It reads one pixel after synchronization
and maps the ID back to a node weak pointer. The pass can re-use normal depth
to prevent hidden surfaces.

Benefits: uses actual rasterization and the GPU's depth/culling semantics;
does not require CPU traversal of all triangles; naturally handles overlapping
pixels and existing mesh transformations.

Risks: readback latency and GPU stalls; ID format/encoding and MSAA resolve;
index of all nodes in scene; D3D12/OpenGL/Vulkan/Metal target creation and
layout differences; pass timing and double-buffering; frame/timestamp mismatch;
selection interaction with K33 G-buffer/deferred shading; extra shader or
pipeline; skinned/instanced/batched draw mismatches.

Recommendation: not the first implementation. Preserve an interface seam so a
later GPU ID provider can replace CPU picking. GPU ID picking must be designed
with explicit frame-readback ownership and fallback rather than added as a
second rendering truth.

### 2.3 Existing RHI fit

The existing `Frame` already carries depth texture, color textures, scene
revision, `batchContexts`, and per-frame in-flight state. `GraphicsManager`
owns pass instances and per-frame targets. `GeometrySubPass` currently emits
PBR draws without selection metadata. The existing RHI target implementations
provide texture generation/readback and pipeline setup, but CPU picking needs
none of the RHI-native APIs and therefore avoids backend matrix expansion.

The picking provider should live outside PBR shader and RHI-specific code:

```text
Frame + scene snapshot + normalized viewport point
    -> IScenePickingProvider::Pick(...)
    -> SceneGeometryNode key (or no selection)
```

The provider is session-lifetime but backed by scene-revision caches. A frame
result should include `sceneRevision`, `frameIndex/generation`, and stable node
key.

## 3. Envelope/outline alternatives

### 3.1 Mesh outward expansion

Render the same mesh in a separate pass with culling inverted, a solid white
color, and a camera-facing/world-normal scale or uniform silhouette expansion.

This is simple in the existing `DrawSubPass` model but is not a robust
silhouette: backface rendering creates different widths at depth discontinuities,
thin geometry and intersecting meshes need per-pixel depth comparison, and
normal transformations can distort expansion.

Constraint: requires a dedicated pipeline/shader, ID/mask, and draw-batch
mapping. It is most useful for a constant "selection tint" rather than a
true contour.

### 3.2 Stencil outline

Draw the selected geometry into a stencil mask, re-render its expanded backfaces
or perform a stencil edge pass, then composite white only outside the mask.
The stencil mask must be backend-independent, MSAA-aware and not conflict with
the normal depth-stencil state.

Benefits: local to the selected object and independent of image edges.
Risks: additional pass/format, stencil MSAA resolve, overlap with selected mesh,
and GPU resource lifecycle under RHI switching.

This is the best general single-object outline if the engine adopts stencil
post-processing.

### 3.3 Depth-texture or depth-normal post-process

Render an ID mask or object mask, then a fullscreen pass computes silhouette
pixels from neighbor mask/depth samples and writes white. The output can
preserve the foreground only and avoid backface-only expansion.

Benefits: one fullscreen pass, consistent scale in pixels, useful for K33
forward/deferred shared post-processing.

Risks: K33 may change G-buffer and depth conventions; MSAA depth; half-pixel
origin; edge thickness; multiple selected objects; transparent objects; and
additional full-screen textures. It cannot select the object merely by depth
unless the mask is present.

Recommendation: use a two-stage mask + fullscreen outline, with a
`SelectionOutlineSubPass` after scene geometry and before Debug/GUI. The
first release should implement a solid mask or stencil outline, not modify PBR
geometry shaders. Runtime fallback can be a subtle mesh expansion or disable
the outline if stencil/post resources are unavailable. White must be exact
sRGB-independent at the final compositing step or accepted via a constant
`float4(1,1,1,1)`.

The outline must never leak to a new RHI session: resources are session-owned
and invalidated with the render-session generation.

## 4. Scene-graph bidirectional linkage

### 4.1 Object to tree

Selection state should be owned by a small `SelectionService` in Framework,
borrowing the active scene and a stable node key. `GuiSubPass` is a consumer,
not the source of truth.

Data flow:

```text
pointer
  -> Input/Viewer host forwards position
  -> picking provider
  -> SelectionService::Select(node)
  -> scene-graph highlight request
  -> outline state
```

The service should clear when `sceneResourceRevision` or scene pointer changes.
It should expose `SelectedGeometryNode()` and `SelectedGeometryKey()`.

`GuiSubPass` resolves the weak node on draw and sets
`ImGuiTreeNodeFlags_Selected`. It must not keep the only strong pointer if the
scene is replaced.

### 4.2 Tree to object

`DrawSceneNode` treats an `IsItemClicked()` on a `SceneGeometryNode` as a
selection request through `SelectionService`, which sets the stable node key
and outline. Other node kinds may remain inspectable/details-only without
changing object selection. Clicking an already selected geometry is a no-op,
not a clear.

Tree selection and Viewer selection are one state machine; they must not set
the selected weak pointer independently.

### 4.3 Expand and scroll

Dear ImGui APIs available at the current integration point support
`SetNextItemOpen(open, condition)` and `SetScrollHereY(ratio)`.

For external or Viewer selection:

1. Record an expand/scroll request keyed by stable node ID.
2. In `DrawSceneNode`, open ancestors using `SetNextItemOpen(true,
   ImGuiCond_Always)`.
3. When rendering the target item, call `SetScrollHereY(0.5f)` immediately
   after/at the item, on the next draw frame only.
4. Clear the request after it has been applied and the node is visible.
5. Retry once for a scene or layout that was reconstructed.

Node visibility/collapse is UI state. The first release does not persist
scene-graph expanded state across scene switches. It may reuse ImGui saved
layout state, but selection expansion is always derived from the selected node.

For a node hidden under a closed ancestor, ancestry must be calculated once
from the node parent chain or via a scene index. Recurse is not sufficient:
the target draw must call open for each ancestor before that child is reached.

### 4.4 Conflict and invalidation boundaries

- Tree click wins for the frame where both an ImGui click and Viewer viewport
  click occur; ImGui must first consume UI pointer state.
- Viewer blank clears object and tree selection.
- Tree selection of a node that is hidden/not drawable may show details but
  must not draw an outline and should be shown with a visible "not rendered"
  state.
- Tree selection of a removed node is stale and clears itself.
- Scene replacement clears selection once and preserves no stale weak pointer.
- RHI switching preserves selection by stable key, not GPU ID or batch pointer.
- If outline or picking is unavailable, selection state and tree highlight still
  work and the UI reports the degraded outline/picking mode.

## 5. Module boundary

### 5.1 Proposed modules

| Module | Responsibility |
| --- | --- |
| Platform/input/Viewer host | Convert native mouse down and coordinates to a Viewer-local frame event; reject UI-owned pointers. |
| `IInputManager` / `IGameLogic` | Narrow picking request dispatch; coordinates belong to a frame-relative API, not raw delta-only mouse callbacks. |
| `SelectionService` | Own single-selected state, stable key, scene revision, and tree reveal request. |
| `IScenePickingProvider` | Convert normalized point + frame/scene to a stable geometry-node key or miss. |
| `CPUScenePickingProvider` | AABB/triangle/ray implementation and fallback. |
| `SelectionOutlineSubPass` | Draw/update white envelope in the active RHI pass graph. |
| `GuiSubPass` | Render scene tree/details and consume selection state for highlight/reveal/scroll. |
| `SceneManager` | Publish immutable-ish scene snapshots and revisions; resolve stable keys/nodes. |
| `GraphicsManager` / RHI | Recreate selection outline resources and provide session generation. |

No RHI backend should know ImGui tree IDs. No `GuiSubPass` should implement
ray/triangle math. No scene graph node should hold GPU outline resources.

### 5.2 Stable identity

Use `SceneGeometryNode` plus scene-object key. Candidate identifiers:

1. Scene-object geometry key, for node-to-object mapping.
2. Scene-geometry node stable identity, required because multiple nodes can
   reference the same geometry object.

The selected key must contain both the scene revision and node identity:

```text
{sceneRevision, geometryNodeName, geometryNodeStableId}
```

The stable ID should be allocated by SceneManager/Parser and survive renames
and RHI reconstruction. If no parser ID exists in the first implementation,
use a parser/name plus parent traversal path with explicit uniqueness
validation. Pointer addresses and draw-batch indices are forbidden as persistent
IDs.

### 5.3 Frame data

Add, or expose via a narrow frame/module service, the following:

```text
PickingRequest {
  normalizedViewportX;
  normalizedViewportY;
  sceneRevision;
  frameGeneration;
  width;
  height;
}

PickingResult {
  enum Hit | Miss | Stale | Unavailable;
  geometryNodeKey;
  depth;
  requestGeneration;
}
```

The host supplies normalized coordinates; the provider validates origin and
DPI. The result is published only after frame-generation validation.

### 5.4 State migration

```text
SceneRevision change:
  SelectionService.clear()
  picking cache invalidated
  outline mask/resources cleared

RHI session generation change:
  preserve selected (sceneRevision,nodeKey) while no scene change
  rebind CPU cache and GPU resources
  reject outline until first frame succeeds

RHI switch failure:
  follow K34 old-session/recovery/exit contract
  selection remains only if node key resolves in the live scene

Scene change during RHI switch:
  sceneRevision takes precedence
  clear selection even if node name matches
```

## 6. Forward/deferred and RHI fallback

The current baseline is forward PBR in `ForwardGeometryPass`; K33 has not
established the deferred implementation on the current master baseline. The
picking design is therefore independent of G-buffer layout:

- eligible geometry comes from normal scene batchContexts;
- CPU picking uses CPU scene and render transforms;
- optional ID/outline mask consumes the active RHI's existing pass/depth
  targets;
- no change to PBR shader ABI is required by the first release.

On RHI switching, CPU ray remains available and outline resources are rebuilt
with the session. A no-outline RHI implementation is a runtime capability,
not a silent alternate selection behavior.

Runtime fallback levels:

1. Full outline: mask/depth/stencil post-pass supported.
2. Reduced outline: mesh expansion or disabled outline with white tree highlight.
3. Picking-only fallback: CPU exact ray.
4. Pick unavailable: report and leave selection unchanged or clear on pointer
   blank, with an explicit UI diagnostic.

Automatic fallback must not silently choose a different RHI; this follows the
K34 explicit-fallback contract.

## 7. Test plan and acceptance gates

At minimum add:

- normalized point, DPI, top-left/bottom-left origin and nonzero viewport origin;
- UI-owned pointer consumes no scene pick;
- hidden/culled/skybox/light/camera/empty node misses;
- front object wins overlap;
- blank clears selection;
- another object replaces selection;
- scene replacement clears stale selection;
- node removal clears stale selection;
- tree-to-object and object-to-tree both converge on the same key;
- closed ancestors open and target scroll request is consumed once;
- floating/docked saved-layout scroll position remains usable;
- RHI switch preserves by stable key and rejects stale batch pointers;
- forward/deferred mode parity for same fixture;
- CPU exact ray agrees with fixture depth and tie rules;
- outline no more than requested pass/bounds and no GUI inclusion;
- K34 switch failure/recovery does not publish selection for partial resources;
- retained UI layout and scene selection are independent across reconstruction.

The existing `GuiSubPassLayoutTest` is the headless scene-tree/UI layout
baseline. A new picking test should be independent of a window/GPU. Real
Viewer captures on all accepted desktop platforms remain required to confirm
viewport hit rect and visible white outline.

## 8. Roadmap draft (not applied)

The existing runtime-RHI switching roadmap is the maintained roadmap. After
design review, add K35 as a follow-on card rather than modifying a completed
M5 checkpoint:

| Card | Scope |
| --- | --- |
| K35.1 Stable selection identity and selection service | Scene node key, revision invalidation, tree/picking state machine. |
| K35.2 Viewer mouse-coordinate contract | Cross-platform down event with Viewer-local coordinates and UI hit ownership. |
| K35.3 CPU ray/AABB fallback | Eligibility, exact triangle reference, cache lifetime and headless tests. |
| K35.4 Outline sub-pass | Select mask/stencil/post-pass, session resources and runtime fallback. |
| K35.5 Bidirectional scene tree | Tree highlight, ancestor open and scroll-to-target. |
| K35.6 RHI/K33 acceptance | Forward/deferred parity and switch/reconstruction matrix. |

Open limitations should be recorded in the owning roadmap's
"Known limitations and follow-ups" section only after implementation approval.

## 9. Pending decisions

1. Should stable node IDs be parser-assigned or derived from
   node-name/parent-path?
   **Resolved (K35.1, 2026-12-18):** derived from node-name plus
   root-relative parent path, per the section 5.2 fallback — the parser
   assigns no node IDs, and `LUT_Name_GeometryNode` already assumes one node
   per name. `MakeSceneNodeKey` validates the derivation before a key is
   accepted: unique sibling names, the name lookup resolving back to the
   same node, and the built path re-resolving from the scene root. A
   violation yields no key instead of an unresolvable one.
2. Should CPU ray remain exact and block for the first release, or is a
   bounding-volume-only hit acceptable?
3. Which object kinds are in scope: geometry only, or also lights/cameras/
   terrain/bones?
4. Stencil outline versus depth/mask post-process as the final outline
   implementation.
5. Does a tree click on a hidden geometry select it for a later outline if
   visibility returns, or details-only selection without scene selection?
6. Should the outline use red? The requirement fixes white.
7. Is Ctrl/multi-select out of scope permanently or planned later?
8. GPU color-ID picking deferred or required for scenes beyond a CPU
   complexity threshold.

## 10. Implementation anchor

Initial implementation should proceed in this order after design approval:

1. Stable node key and selection service.
2. Mouse coordinate contract and UI-consumption gate.
3. CPU ray provider and unit fixtures.
4. Viewer/tree bidirectional linkage.
5. Outline sub-pass and fallback.
6. RHI switch and forward/deferred parity tests.

The D24 initial-review evidence should include this design, code-point
references, accepted fallback, and a reviewed acceptance matrix before
production implementation begins.
