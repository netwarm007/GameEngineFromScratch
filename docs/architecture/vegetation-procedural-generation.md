# Procedural vegetation generation

## Status

Design and implementation tracking for the GEFS procedural vegetation effort.
This document does not authorize unrelated runtime or asset-pipeline changes.

## Scope

The first milestone provides deterministic procedural bush templates:

- a reproducible Blender generator;
- three mesh LODs;
- GLB exports for each LOD;
- one engine-native OGEX scene containing all three mesh LODs;
- a JSON manifest for species, seed, bounds and LOD thresholds;
- optional Viewer loading from a catalog and species ID;
- headless validation of required files and expected LOD reduction.

The catalog and species manifests load through the engine asset-reader
interface. A CPU scene-loading helper reads the resolved OGEX path, invokes the
engine scene parser, and requires one geometry with LOD0 through LOD2. The
SceneManager can append that scene to an existing scene after rejecting
colliding object keys and loading its resources. GPU instancing, wind rendering,
collision, and a C++ vegetation scene component remain open.

## Asset contract

```text
vegetation_bush_manifest.json
vegetation_bush_lod0.glb
vegetation_bush_lod1.glb
vegetation_bush_lod2.glb
vegetation_bush_scene.ogex
```

The manifest is the source of truth for the asset package:

```json
{
  "schema": "gefs.vegetation.v1",
  "species": "procedural_bush",
  "seed": 2026,
  "height": 3.0,
  "radius": 1.8,
  "engine_scene": "vegetation_bush_scene.ogex",
  "lods": [
    {"lod": 0, "file": "vegetation_bush_lod0.glb", "distance": 0.0},
    {"lod": 1, "file": "vegetation_bush_lod1.glb", "distance": 25.0},
    {"lod": 2, "file": "vegetation_bush_lod2.glb", "distance": 60.0}
  ]
}
```

## Runtime integration boundary

The existing scene model supports one or more meshes through
`SceneObjectGeometry::GetMeshLOD()`. The vegetation scene loader applies the
manifest's distance thresholds to its three-LOD geometry, and the CPU geometry
model can select an LOD for a distance. Per-LOD GPU resource creation and
distance-based draw filtering are implemented in the RHI source paths, but
cross-backend compilation and visual behavior are not yet verified.

The generator now emits a native OGEX scene per species with its three mesh
LODs and material slots. The Viewer can load one species into a base scene. When the generated catalog
and species folders are installed at the asset-reader root:

```text
Viewer -vegetation vegetation_catalog_manifest.json shrub-rounded Scene/example.ogex
```

The option accepts an asset-reader catalog path and species ID. It appends the
species scene once; placement of repeated instances and GPU instancing are not
provided by this option.

Use a backend-neutral vegetation subsystem to provide:

- stable species and instance IDs;
- spatial placement;
- shared mesh/material handles;
- LOD selection;
- reference-counted resource publication;
- frame-boundary resource swaps.

## Stages

1. Deterministic Blender bush generator and manifest.
2. Engine-neutral schema validation and asset packaging tests.
3. LOD-aware scene/resource representation.
4. GPU instancing for repeated placements.
5. Spatial streaming, unloading and cancellation.
6. Wind and cross-RHI visual validation.

## Acceptance criteria

The first stage is complete when:

- the same seed produces byte-stable mesh exports and manifest values;
- all three GLB files exist and open in Blender;
- LOD1 and LOD2 have fewer vertices and triangles than LOD0;
- the manifest resolves every referenced file;
- the reproducible runtime package is versioned under `Asset/Vegetation`;
- transient generated build outputs remain untracked.

## Vegetation target catalogue

The first playable asset set should cover the broad visual and rendering needs
of a real game scene without attempting botanical realism. Each family below
has one or two procedural parameters for shape variation and three ship-ready
representatives.

| Family | Representative A | Representative B | Representative C | Primary rendering challenge |
| --- | --- | --- | --- | --- |
| Ground grass | low meadow grass | dense clump grass | dry roadside grass | high instance count and alpha cutout |
| Shrub | rounded hedge | thorny scrub | broad multi-stem shrub | branch silhouette and dense leaf clusters |
| Broadleaf tree | young deciduous tree | mature deciduous tree | wind-bent canopy tree | canopy alpha, crown shape and trunk LOD |
| Conifer | small pine | mature spruce | sparse alpine pine | branching density and distant silhouette |
| Groundcover/vine | fern cluster | trailing vine | moss/creeping groundcover | thin geometry, close-up overlap and crossfade |
| Flower | daisy-like cluster | tall bell flower | broad-petal field flower | small silhouettes, masked petals and high instance density |

Each representative is a species template, not one hard-coded model. A template
contains procedural seeds and bounded parameter ranges rather than bespoke
meshes. The runtime must be able to request hundreds of instances from one
template and vary scale, yaw, tint and seasonal state without duplicating GPU
geometry.

## Initial asset targets

| Milestone | Deliverable |
| --- | --- |
| P0 | 1 deterministic bush template, 3 LOD files, manifest and validator |
| P1 | add 3 shrub representatives and 1 low grasses representative |
| P2 | add 3 grass, 3 fern/groundcover, 3 broadleaf/conifer and 3 flower models |
| P3 | add cross-family materials, impostor/billboard LOD and seasonal variants |
| P4 | add instance placement, spatial chunks and runtime streaming |

P0 is complete in the current prototype. P1 begins with existing shrub geometry
and adds separate branch/leaf silhouette variation. P2 is the minimum catalog
for a varied outdoor scene. P3 and P4 require engine integration and must not
be assumed from Blender output alone.

## Mesh and budget targets

Budgets are package targets, not guarantees for arbitrary seeds or authoring
mistakes.

| Family | LOD0 triangles | LOD1 triangles | LOD2 triangles | Billboard |
| --- | ---: | ---: | ---: | --- |
| Shrub | 2,000-6,000 | 600-1,800 | 160-500 | 1-2 quads |
| Broadleaf tree | 15,000-35,000 | 4,000-10,000 | 800-2,000 | 1-2 quads |
| Conifer | 8,000-20,000 | 2,000-6,000 | 400-1,200 | 1-2 quads |
| Grass | 300-1,500 | 80-400 | 20-120 | optional |
| Groundcover/vine | 1,000-4,000 | 300-1,200 | 80-300 | optional |
| Flower | 400-1,200 | 120-400 | 40-120 | optional |

Recommended package size:

- one LOD package should be below 8 MiB before platform compression;
- texture atlases should begin at 1024 or 2048 px and include no separate
  unused derivative per representative;
- a species should have 3 LOD meshes, 1 material set and one manifest;
- source `.blend` files remain authoring data and are not runtime assets.

## Geometry and material contract

Every runtime mesh record must expose:

- stable species ID and seed;
- world bounds and shadow bounds;
- LOD mesh references;
- transform and instance orientation;
- material set and tint/season key;
- near and far fade or crossfade thresholds;
- streaming chunk ID;
- collision proxy separately from visual LOD;
- authored wind response mode:
  `none`, `trunk`, `branch`, `leaf`.

Albedo and alpha should use a shared atlas or atlas slot. Normal, roughness,
AO and optional subsurface information should be authorable but only generated
where used. Transparent leaves are cutout or masked by default; blended
transparency is deferred until a measured performance need justifies it.

## Deterministic production rules

- seed plus bounded parameters is the complete mesh-generation input;
- Blender scripts set units, frame, transforms and export options explicitly;
- no scene collection, file name, username or system time enters the asset;
- exports use sorted object names and stable JSON key ordering;
- source scene and output directories are never removed recursively;
- generated build outputs remain untracked;
- manifest hashes include source parameters and all output SHA-256 values.

## Validation plan

### Asset validation

For every species package:

- manifest schema and required files pass validation;
- every GLB is importable in Blender and contains at least one mesh;
- the OGEX scene parses and exposes three meshes through
  `SceneObjectGeometry::GetMeshLOD()`;
- all exported coordinates are finite and within the declared bounds;
- LOD triangle/vertex counts strictly decrease;
- LOD1/LOD2 boundary positions are within the authored thresholds;
- no isolated empty mesh, NaN transform or unreferenced material slot remains;
- source parameters reproduce the manifest and files byte-identically;
- only the reproducible runtime package under `Asset/Vegetation` is committed;
- transient generated build outputs remain untracked.

### Visual validation

- inspect LOD0, LOD1 and LOD2 on a neutral ground plane;
- inspect close-up silhouette, alpha edges, shadow and branch density;
- inspect far view for pop, blank canopy and billboard mismatch;
- inspect each seasonal/tint variant;
- inspect all enabled desktop RHIs: OpenGL, D3D12 and Vulkan;
- confirm Metal is included when macOS verification is enabled;
- retain screenshots for the exact revision and each platform.

### Runtime validation

The first engine integration checkpoint requires headless tests for:

- species manifest parsing and missing-file fallback;
- stable placement and seed replay;
- LOD selection at exact thresholds;
- instance batching with shared geometry/material handles;
- chunk activation/deactivation;
- async load cancellation and stale-load rejection;
- unload after the final reference is released;
- frame-boundary GPU resource publication;
- no partial scene/resource swap on load failure.

### Performance gates

The prototype must not be reported as real-time-ready until it measures:

- 1,000 identical grass/shrub instances in one headless batch test;
- 10,000 identical flower/grass instances in one headless placement test;
- flower material variants share geometry and only vary tint or atlas slot;
- 100 unique placements from a shared species template;
- a target of at least 3 LOD transitions per species;
- bounded CPU preparation and no main-thread GPU allocation stall;
- no loading failure that replaces a working asset silently;
- memory accounting for resident species, meshes and textures.

Numeric frame-rate thresholds belong to a later benchmark record and must not
be invented before a representative benchmark scene and target hardware exist.

## Delivery order

1. **P0 - Asset proof:** current bush generator and deterministic validation.
2. **P1 - Shrub/grass families:** two additional shrubs and one grass family,
   with 3 LODs and manifests.
3. **P2 - Broadleaf/conifer/flower:** twelve representative species minimum,
   modular trunk/crown/branch assets where practical and shared petal geometry
   variants where practical.
4. **P3 - Groundcover/vine/flower:** thin alpha, masked petal and close-up
   overlap material tests.
5. **P4 - Runtime representation:** species/placement/resource interfaces,
   LOD selection and reference counting.
6. **P5 - Instancing:** shared geometry batching and per-instance transforms.
7. **P6 - Streaming:** spatial chunks, budgets, cancellation and fallback.
8. **P7 - Wind/material polish:** cross-RHI shader support and visual review.
9. **P8 - Three-platform verification:** exact-revision CI and visual artifacts.

Each milestone needs its own design/checkpoint record before implementation.
P0 remains a tooling/asset milestone, not proof of engine runtime support.

## Implementation status

- **P0 - Asset proof:** completed. One deterministic bush is exported in three
  LOD files and validated by a manifest and SHA-256 repeat test.
- **P1 - Shrub/grass catalog:** completed for first prototypes:
  meadow grass, rounded shrub, thorny shrub and broad shrub. Each has three
  LOD manifests and passes repeat-generation validation.
- **P2 - Flower catalog:** completed for the first three representatives:
  daisy-like, tall bell and broad-petal flowers. Each has three LOD manifests
  and passes repeat-generation validation.
- **P2 - Broadleaf/conifer catalog:** completed for the first six prototypes:
  young deciduous, mature deciduous, wind-bent deciduous, small pine, mature
  spruce and sparse alpine pine. Each has three LOD manifests and passes
  repeat-generation validation.
- **P3 - Masked material prototypes:** material atlas generator and alpha
  leaf/petal/groundcover PNG prototypes are implemented; no visual platform
  acceptance is claimed.
- **P3 - Groundcover/vine catalog:** fern, trailing vine and moss prototypes
  are implemented with three LOD manifests each and pass repeat-generation
  validation.
- **P4 - Engine-neutral species/LOD/resource representation:** implemented
  in `VegetationCatalog`; catalog manifest paths are retained, and species
  manifests validate ordered LOD IDs, finite increasing distance thresholds,
  and decreasing vertex/triangle budgets. Every species package also emits a
  native OGEX scene with three mesh LODs and diffuse/roughness material values.
  Catalog and species manifests can be loaded through `IAssetReader`, and the
  species OGEX can be parsed into a CPU `Scene`; manifest thresholds are
  applied to the scene geometry for CPU LOD selection. Renderer resource
  publication and per-LOD GPU resources are not yet connected to this catalog.
- **P5 - Engine-neutral instance batching:** implemented for 10,000 placements
  and validated in `VegetationSystemTest`. Batches are separated by species,
  chunk and LOD so streamed chunks can be unloaded independently. Batches can
  now be packed into contiguous row-major per-instance transform arrays for
  GPU upload; invalid placements fail without replacing the previous output.
  The frame-local feeder now groups placements by camera-selected species LOD
  and assigns immutable transform sources to matching draw batches without
  mutating contexts shared by in-flight frames. Loading a species supplies one
  prototype placement by default; callers can use
  `Scene::ReplaceVegetationPlacements` to transactionally submit repeated
  instances. Shared shader inputs and per-backend upload/draw plumbing are
  present in source. Cross-RHI compilation and visual validation remain open.
- **P6 - Streaming prototype:** implemented the chunk state transitions and a
  background CPU loader queue. Completion is accepted only on the owner thread
  when its request generation is current; cancellation drops stale results and
  loader failures surface an error with fallback state. Accepted results can
  now atomically publish or remove chunk placements from the active scene; load
  failures preserve the last published placement set, and results whose request
  generation is no longer active are rejected. The callback is not yet
  connected to engine asset I/O; chunk-specific resource allocation is not
  implemented, while published placements reuse resident species resources
  and the normal frame transform upload.
- **P7 - Shared wind semantics:** a shared HLSL wind helper and CPU wind mode
  contract exist; cross-RHI integration and visual acceptance remain open.
- **P8 - Three-platform verification:** exact-revision CI is green. Pipeline
  <https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/1283>
  (workflow `build-and-test`, all 18 jobs, revision
  `005b7866a0905e9a2949bf602b2a7d3b9f19597c`) passes on Windows, Linux and
  macOS; the revision-specific record is
  `docs/verification/005b7866a0905e9a2949bf602b2a7d3b9f19597c.md`. Local
  verification on this Windows worktree (initialized `External` submodules
  and configured dependencies): 95/96 `ctest` — the sole local failure is
  `TEST_VulkanFrameLoop`, which needs `VK_EXT_surface_maintenance1`, absent
  from this machine's AMD driver and present in all three CI platforms —
  plus the standalone Vulkan ABI suite at 7/7. Real Viewer screenshots for
  the revision are retained as `screenshots/vegetation-*.png` and were
  reviewed with qianwen-vision: placement, lit bark/leaf color and the
  ground shadow render on D3D12 and OpenGL with matching pixels. A pull
  request from this branch completes the acceptance step; deliverable
  acceptance remains with the reviewer.

### P5 renderer integration contract

The renderer-side instance stream uses the same row-major, row-vector `float4x4`
layout produced by `BuildVegetationInstanceTransforms`. The shared HLSL vertex
inputs expose its four rows as `TEXCOORD4` through `TEXCOORD7`, with per-instance
stepping; shaders apply the instance transform before the existing node
`modelMatrix`. The frame owns one contiguous transform stream, and each draw
batch references a checked offset and count into it. Non-instanced draws use a
single identity record so existing model transforms keep their semantics and
the renderer does not allocate per-draw upload buffers.

All four backends must bind this stream and issue instance-count-aware draws.
The point-shadow paths are part of the contract: geometry-shader paths instance
over vegetation records, while Metal's six-face path preserves one vegetation
transform across its six face invocations and Vulkan's single-face fallback
reuses the same instance range for each face. The shared stream, draw ranges,
and backend upload/draw paths now implement this contract; platform compilation
and visual behavior are still unverified.

## Versioned runtime package

The reproducible deliverable package is checked in under:

```text
Asset/Vegetation/ProceduralCatalog/
Asset/Vegetation/Materials/
```

It contains 16 species, 48 LOD GLBs, 16 native OGEX scenes, their manifests
(including the locked structure/appearance blocks from the K-41
structure-first round), the catalog manifest, and eight texture atlases: leaf
and groundcover alpha-cutout grids, three per-species flower-petal
alpha-cutout grids, opaque grass-blade and conifer-needle atlases
(quality-phase round 3), and the original flower-petal prototype. Transient
copies under `build/` remain ignored. `scripts/validate_vegetation.py`
verifies this package against the generated reference catalog, checks
deterministic output hashes, and enforces the locked structure/appearance
briefs, grounding, canopy bounds and family triangle budgets.

## K-41 growth-structure round (structure-first)

The K-41 structure-first round locked growth structure before appearance or
modeling work:

- `docs/architecture/k41-growth-structure-brief.md` and its machine-readable
  source `scripts/vegetation_structure_spec.json` lock species morphology,
  trunk/stem and branch hierarchy, proportions, canopy bounds, LOD policy
  (distances, decimation ratios, branch density), placement bounds, wind
  response and a visual-only collision boundary (no collision proxy).
- `docs/architecture/k41-appearance-brief.md` and
  `scripts/vegetation_appearance_spec.json` consume the locked structure and
  only choose canopy form wording, leaf/petal/bloom density, leaf sizes,
  seasonal palettes and bark/leaf roughness; alpha cutout stays at the 0.5
  shader threshold. The validator rejects any manifest whose structure or
  appearance block differs from the locked specs, so appearance cannot alter
  structure silently.
- Every species manifest now embeds the full `structure` and `appearance`
  blocks plus `structure_revision`/`appearance_revision`, and records the real
  species `height`/`radius` from the structure brief instead of the old shared
  `3.0`/`1.8` values.
- Generator families were rebuilt to the locked structure:
  - shrubs are multi-stem basal clumps with two branch levels and leaf cards
    anchored along primary/secondary branches;
  - broadleaf trees have a central leader, scaffold primaries, secondaries and
    tertiary twigs with leaf cards anchored on all levels; `broadleaf-wind`
    grows a curved downwind leader from a grounded base instead of rotating a
    whole rigid tree;
  - conifers are excurrent trunks with whorled drooping fronds and secondary
    twiglet sprays (double-sided ribbons over the needle atlas) instead of
    stacked smooth cones;
  - grass is a tiller clump of bent, tapered double-sided blade ribbons over
    the opaque striped atlas;
  - flowers add a basal leaf rosette and keep stem-attached terminal blooms;
  - groundcover is an arching pinnate fern (rachis + paired pinna cards),
    ground-hugging vine runners with alternating leaves, and a mound colony of
    moss shoots.
- Leaf cards are clamped with their card extent inside the locked canopy
  envelope; every LOD grounds at grade and stays inside height/radius bounds.
- Family triangle budgets from this document are now enforced by the
  validator; the generated LOD0/LOD1/LOD2 counts are:
  - shrubs 3892-5968 / 1198-1630 / 340-422 (budget 2000-6000 / 600-1800 /
    160-500);
  - broadleaf trees 15020-15318 / 5221-5493 / 1655-1727 (budget 15000-35000 /
    4000-10000 / 800-2000);
  - conifers 8508-11284 / 2407-3602 / 723-1022 (budget 8000-20000 /
    2000-6000 / 400-1200);
  - grass 1200 / 330 / 56 (budget 300-1500 / 80-400 / 20-120);
  - groundcover 1664-2880 / 520-904 / 131-168 (budget 1000-4000 /
    300-1200 / 80-300);
  - flowers 648-1084 / 192-296 / 54-67 (budget 400-1200 / 120-400 /
    40-120).
- `scripts/report_vegetation_budgets.py` re-derives this table from the
  installed OGEX catalog for reproducible records (quality-phase round 4).
  The sub-budget grass (280/93/19) and conifer (308/96/30) counts carried in
  the quality-phase round 2/3 limitations belong to the round-1-era package;
  the structure-first regeneration restored the in-budget counts listed above
  (verified again at `6f16ae7a`, `lod_budgets=PASS`).
- Seasonal palettes are authored and parameterized in the appearance block;
  runtime seasonal texture/shader variants are not implemented yet.

## Outstanding implementation and acceptance work

The following work is still open; source integration and generated assets do
not imply runtime or cross-platform acceptance:

- **P3 materials — leaf cards textured at quality-phase round 1:** the
  leaf/groundcover atlases are now 4x4 grids of alpha-cutout leaf cells with
  per-cell colour variation (`scripts/generate_material_textures.py`); the
  generator emits quad leaf cards with per-card atlas UVs, a `texcoord`
  vertex stream (with seam splitting) and `Texture (attrib = "diffuse")`
  material references, and raises shrub/groundcover/broadleaf-crown leaf
  counts within the mesh budgets. `pbr.frag` alpha-cuts below 0.5, and leaf
  cards are emitted as double-sided geometry (two opposed quads) so silhouettes
  come from the atlas while the PBR pass keeps its back-face-culling and
  planar-shadow contract (verified by `TEST_RenderServicesTest`). The
  transmission term (GPU Gems 3 4.4.1) applies whenever the light sits
  behind the leaf relative to the viewer. Verified locally with
  qianwen-vision-reviewed D3D12 and
  OpenGL captures (`screenshots/vegetation-q1-final-*.png`). Quality-phase
  round 3 replaced the remaining colour-only placeholders: flower petals
  are double-sided cards sampling per-species alpha-cutout petal atlases
  (`flower-petal-atlas-<species>.png`, radiating orientation with a
  drooping bell variant), grass blades carry per-blade atlas UVs over an
  opaque striped atlas, and conifer tiers sample an opaque needle-streak
  atlas; the catalog manifest now stores full
  `Vegetation/ProceduralCatalog/` species paths so clean checkouts and CI
  resolve the package without an exe-adjacent flat copy. Round-3
  D3D12/OpenGL captures (`screenshots/vegetation-q3-*.png`) passed a
  qianwen-vision review of all three families plus the shrub regression.
  The
  OpenGL path needed two fixes for multi-material meshes: per-draw
  element-buffer binding (the shared VAO binding made foliage draws read
  the bark index buffer) and explicit `glDisable(GL_BLEND)` mirroring
  D3D12's disabled blend state.
- **P4–P5 runtime/rendering:** the catalog/scene parser and batching paths are
  implemented, but catalog-driven GPU resource publication, full backend
  compilation, and end-to-end instance rendering remain unverified. The
  10,000-placement test is not a GPU performance benchmark. The color-only
  material and zero-tangent fixes are verified by local D3D12/OpenGL Viewer
  captures and, since quality-phase round 3, by full-scope CI captures that
  run `Viewer -vegetation` on Windows, Linux and macOS (Metal).
- **P6 streaming:** chunk state transitions, cancellation, generation guards,
  and transactional placement publication are tested; the completion path is
  not connected to engine asset I/O and chunk-specific resource allocation is
  not implemented.
- **P7 wind/material behavior:** shared wind semantics and backend source paths
  are present, but shader/runtime behavior and visuals have not been verified
  across the enabled RHIs.
- **P8 exact-revision CI — resolved at `005b7866`:** pipeline 1283 passes
  the full configured scope on Windows, Linux and macOS; see
  `docs/verification/005b7866a0905e9a2949bf602b2a7d3b9f19597c.md`.
- **P8 visual evidence — resolved locally with limitations:** real Viewer
  screenshots for the revision are retained under `screenshots/` and were
  reviewed with qianwen-vision (placement, lit bark/leaf materials and the
  ground shadow on D3D12 and OpenGL); quality-phase round 3 adds
  qianwen-vision-reviewed flower/conifer/grass texture captures
  (`screenshots/vegetation-q3-*.png`) and full-scope CI jobs on Windows,
  Linux and macOS now run `Viewer -vegetation` and store vegetation
  screenshot artifacts (the macOS job is the first Metal vegetation
  capture). That round-3 Metal capture rendered the bark branches only:
  `Metal2GraphicsManager::initializeGeometries` created one draw batch per
  mesh LOD from the first index array, so the leaf-card index group of the
  multi-material catalog meshes never reached any pass (silent, no validation
  errors). Resolved in quality-phase round 4: Metal now submits one batch per
  material index group like the other backends, the macOS job gates the
  capture with a leaf-card pixel assertion (>= 2 % green canopy pixels;
  calibrated against the missing-leaf captures at <= 0.8 %), and the round-4
  Metal capture matches the Windows/Linux foliage (qianwen-vision crop review:
  leaf-shape cutout edges and background gaps present). See
  `docs/verification/6f16ae7af11ccf298d8a307e066bb2a8d7e6607b.md`. Wind
  motion, LOD transitions and native Vulkan vegetation captures remain
  unverified: this machine's AMD Vulkan driver cannot run the Viewer
  natively.
- **P8 PR and acceptance:** the pull request is opened from this branch after
  this documentation-only commit; deliverable acceptance (the reviewed
  three-platform result plus review) remains with the reviewer.
- **Local build limitation — resolved:** this worktree now has initialized
  `External` submodules and configured Windows dependencies, so the full
  CMake/Viewer build and the complete test suite run locally (see the P8
  status bullet for results).

## Visual quality roadmap (SpeedTree-style)

The package proves deterministic assets and runtime integration, but the
rendered look is still behind production vegetation middleware such as
SpeedTree. The following phased follow-up work is grounded in NVIDIA GPU Gems
3 chapter 4, "Next-Generation SpeedTree Rendering" (Kharlamov, Cantlay,
Stepanenko); each phase keeps the standing acceptance rule of exact-revision
three-platform CI plus retained, reviewed Viewer screenshots.

1. **Textured leaf cards (P3 completion) — implemented in the quality-phase
   round 1.** Emit UVs in the generator, bind the prototype atlases with
   alpha cutout, and raise leaf-card density and cluster placement; the
   broadleaf crown is now a card cluster instead of ico-sphere blobs.
   Quality-phase round 3 completed the remaining families: per-species
   flower-petal cutout atlases, an opaque grass-blade stripe atlas and an
   opaque conifer-needle streak atlas, plus CI vegetation captures on all
   three platforms. Every step below assumes this one.
2. **Alpha-to-coverage with MSAA** (section 4.6) — implemented in the
   quality-phase round 2: the PBR pipeline enables alpha-to-coverage when
   `msaaSamples > 1` on D3D12, OpenGL, Vulkan and Metal, so cutout leaf
   edges resolve through the MSAA coverage mask (opaque alpha = 1 keeps
   full coverage for everything else).
3. **Two-sided leaf lighting** (section 4.4.1): blend toward a transmitted
   yellow hue when the view looks into the light and reduce specular on back
   faces — implemented in `pbr.frag.hlsl` in the quality-phase round 1
   (back-face normal flip, specular suppression, transmission term).
4. **Leaf self-shadowing** (section 4.3.1) — implemented in round 2 with
   two documented approximations: shadow-map vegetation casters are pushed
   half a card (0.1 m) toward the light in `shadowmap.vert` (spot/area/sun
   passes; gated on authored wind mode != none, so non-vegetation batches
   and wind-none groundcover are unchanged; the point-light/omni path is
   not offset), and the `shadow_test` lookup shifts 0.02 m along the view
   vector instead of using a per-leaf coefficient texture (that texture is
   a follow-up). The shadow pass is depth-only, so leaf shadows remain
   solid card silhouettes.
5. **Specular stability** (section 4.4.2) — implemented in round 2: direct
   specular fades out between 25 m and 100 m and the normal-map sample
   biases up to +3 mip levels with distance in `pbr.frag.hlsl`.
6. **Cascaded shadow maps** (section 4.3.2) with per-cascade update
   frequency, once streaming (P6) produces larger scenes. Resource note
   (K-48 D-A, backfilled 2026-12-28): cascades grow **in-slot** — extra
   layers of the existing `globalShadowMap` array at `t8`, not a new
   binding. The step-6 implementation (PR #137) already conforms
   (zero new SRV/root-constant slots); any future need beyond the 8-layer
   budget extends `layers` in place, per the frozen twelve-slot contract.
7. **Silhouette detail** (section 4.2): geometry-shader fin extrusion with
   height-trace clipping and distance falloff for trunk silhouettes, plus
   relief mapping for bark parallax — the most expensive item, last.
8. **HDR rendering** (section 4.5) belongs to the wider renderer roadmap
   rather than this vegetation card.

These are the implementation boundary and verification limits of this
prototype. Do not describe the unverified backend, asset-visual, streaming-I/O,
or performance paths as accepted or production-ready.
