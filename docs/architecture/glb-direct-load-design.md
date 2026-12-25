# GLB (glTF 2.0 binary) direct asset loading design (K-38)

## Status

Design only. This document does not authorize production changes. It is the
review basis for the K-38 effort: the engine must load assets defined in GLB
format directly, without an offline conversion step (user order,
2026-12-20 16:53). Process: design → 司需 initial review → user final review;
production code starts only after the user's final approval. The initial
review deadline is D28 (2026-12-22 23:59 +08:00).

Related work:

- OpenGEX pipeline: the current scene format (`.ogex` via `OgexParser`), which
  this design coexists with rather than replaces (§3).
- K-32 material baking (`material-baking-design.md`): the cooked-artifact
  pipeline that later stages may reuse for GLB-derived assets.
- K-35 scene picking: shares the scene graph; implementation must be
  sequenced to avoid conflicting edits (§9).

## 1. Requirements and acceptance criteria

"Direct load GLB" means, concretely:

1. A `.glb` path accepted wherever a scene file is accepted today (Viewer
   CLI positional scene argument, scene cycle, `SceneManager::LoadScene`)
   loads the asset with no prior conversion, export, or tool invocation.
2. A GLB file is self-contained: its JSON chunk and binary (BIN) chunk carry
   meshes, materials, embedded images, and buffers. The first release does
   not require sibling `.bin`/`.gltf`/image files on disk (see §4 for the
   external-URI scope decision).
3. Loading produces the same engine scene structures an equivalent `.ogex`
   would: `Scene` graph, `SceneObjectGeometry`/`SceneObjectMesh` vertex and
   index arrays, `SceneObjectMaterial` PBR parameters and textures,
   `SceneObjectAnimationClip`/`SceneObjectTrack` animation, and
   `SceneObjectSkin` skinning. Downstream rendering, physics, animation, and
   selection code consumes these structures unchanged.
4. Embedded images (PNG/JPEG inside the BIN chunk) decode in memory and are
   attached to their `SceneObjectTexture`; no texture file is written to
   disk and no external texture path is required.
5. Unsupported or malformed input fails explicitly (non-zero load result and
   a diagnostic on stderr), matching the existing `SceneManager` error
   conventions (`SceneManager.cpp:27-48`); it never yields a silently empty
   or half-populated scene.
6. The `.ogex` path is byte-for-byte unaffected: all existing parser,
   scene-loading, animation, and physics tests pass without modification.

Acceptance for the implementation stages is the normal repository gate:
focused headless tests plus the exact-revision three-platform CircleCI
matrix, and a visual Viewer load of representative Khronos sample models
(§6).

## 2. Parsing option analysis

glTF 2.0 is a JSON document (plus a binary container for `.glb`); the
repository currently contains no JSON library (searched: no nlohmann,
rapidjson, jsoncpp, or jsmn anywhere in the tree), so any option must bring
its own JSON handling.

### 2.1 Option A — cgltf (recommended)

- **Form:** single-file, stb-style C99 loader/writer (`cgltf.h`,
  `cgltf_write.h`); exactly one translation unit defines
  `CGLTF_IMPLEMENTATION`. Embeds the JSMN JSON tokenizer; zero dependencies
  (only `stddef/stdint/string/stdlib/stdio/limits/assert`).
- **License:** MIT (Copyright 2018-2021 Johannes Kuhlmann) — compatible with
  the repository's dependency set; the LICENSE notice ships with the file.
- **Coverage:** glb and gltf containers; meshes (accessors, buffer views,
  buffers), materials (textures, samplers, images), scenes and nodes, skins,
  animations, cameras, morph targets, extras. Extension hooks include
  `KHR_draco_mesh_compression`, `KHR_texture_basisu`, `EXT_texture_webp`,
  `KHR_lights_punctual`, `KHR_materials_*`, `KHR_texture_transform`,
  `EXT_mesh_gpu_instancing`, `EXT_meshopt_compression`.
- **Fit:** parses only — it does not decode images or load external buffers
  unless asked (`cgltf_load_buffers`), which suits this engine: image
  decoding already exists in `SceneResourceLoader`/`PngParser`/`JfifParser`
  (`SceneResourceLoader.cpp:24-49`) and asset-path resolution already exists
  in `AssetLoader`.
- **Proven users:** bgfx, Filament, gltfpack, raylib, Unigine. Ships a test
  suite that runs the full glTF-Sample-Models corpus.
- **Risks:** C99 in a C++20 build (trivial: wrap with `extern "C"` or
  compile as C); single-maintainer upstream (mitigated: single file, vendor
  as pinned submodule, no active-patch dependency).

### 2.2 Option B — tinygltf

- **Form:** historically a header-only C++ loader requiring configured
  `nlohmann/json` and `stb_image`; the current `release` line is a C11
  rewrite (`tiny_gltf_v3.h`/`tiny_gltf_v3.c` plus a bundled JSON parser
  `tinygltf_json_c.h`) with experimental glTF 2.1 support.
- **License:** MIT.
- **Coverage:** core glTF 2.0/2.1, loader and writer, image loading built
  in (configurable callbacks / stb_image).
- **Concerns:**
  - The repo's documented pull-request policy accepts PRs only from
    contributors with US$5,000+ one-time sponsorship — an unusual upstream
    governance constraint for a dependency we may need to patch.
  - The v2→v3 language/API break means the widely-read documentation and
    examples describe an API that is no longer current.
  - Built-in image decoding duplicates the engine's existing decode path
    instead of reusing it.

### 2.3 Option C — self-hosted parser

Writing our own means implementing, without a reference implementation: the
GLB container (header, chunk alignment), a JSON parser (none exists in the
repository), the accessor/bufferView/buffer model including sparse accessors
and normalized integer components, material/animation/skin semantics, and
spec-conformance testing against the Khronos sample corpus. Estimated
multiple weeks of work with ongoing spec-drift maintenance, saved only by
avoiding a permissive single-file dependency the ecosystem already trusts.

**Recommendation: Option A, cgltf, vendored as a pinned submodule under
`External/src/cgltf`** (matching the repository convention that dependencies
under `External/src` are git submodules, and the `tinyobjloader` precedent
of a narrow single-purpose asset library).

## 3. Relationship with the OpenGEX pipeline

### 3.1 Case 1 — coexist (recommended)

Add a GLB parser alongside `OgexParser`; scene loading dispatches on file
extension (§5.2). Both formats remain first-class: existing scenes, tests,
the MaterialBaker, and the OpenGEX export path (PR #112) are untouched;
`.glb` becomes available for new assets immediately.

- Pros: no migration risk; satisfies the "direct load" requirement exactly;
  each format can be validated independently; reversible per-parser.
- Cons: two scene-authoring formats to document; dispatch surface in
  `SceneManager`.

### 3.2 Case 2 — import-time conversion

An offline step (e.g., a `gefscook` stage) converts GLB → `.ogex` (or an
engine intermediate) before load; runtime stays OGEX-only.

- Pros: runtime untouched; reuses the hardened ODDL parser.
- Cons: **does not satisfy the user's requirement** — the asset is not
  loaded directly; conversion loses anything OGEX cannot express and adds a
  toolchain step to every asset iteration; debugging points at the converter
  rather than the file.

Rejected as the primary design. It may still appear later as an explicit
*export* aid, never as the load path.

### 3.3 Case 3 — replace OpenGEX

GLB becomes the only scene format and `.ogex` retires.

- Premature: every current asset (`Asset/Scene/*.ogex`), the test corpus,
  the material baker input, and the freshly merged OpenGEX export (PR #112)
  are OGEX. Replacement would be a separate, later decision made after K-38
  acceptance proves the GLB path at parity — not part of this card.

## 4. Coverage and trade-offs

### 4.1 In first-release scope

| Area | glTF source | Engine target | Notes |
| --- | --- | --- | --- |
| Container | GLB (magic `glTF`, v2, JSON + BIN chunks) | `Buffer` via `SyncOpenAndReadBinary` | External-URI `.gltf`+`.bin` deferred (pending D1). |
| Meshes | `POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0` | Vertex arrays named `"position"`, `"normal"`, `"tangent"`, `"texcoord"` | These four names are hard-consumed by all three backends (`D3d12GraphicsManager.cpp:487-488`, `OpenGLGraphicsManagerCommonBase.cpp:186-189`, `VulkanGraphicsRendering.cpp:280`) and skinning (`SceneSkinning.cpp:60-68`). |
| Index types | `unsigned byte/short/int` | existing `SceneObjectIndexArray` types | Normalize/expand to engine-expected layout at load. |
| Primitive mode | `TRIANGLES` (required), `TRIANGLE_STRIP` | `kPrimitiveTypeTriList` / `kPrimitiveTypeTriStrip` (`OGEX.cpp:366-371`) | Points/lines rejected explicitly. |
| Component types | byte/short/normalized integers (e.g. `COLOR_0`, quantized positions) | float vertex data | Engine `VertexDataType` has only float/double variants (`SceneObjectVertexArray.hpp:58-104`); integer accessors are converted to float during load. |
| Materials | `pbrMetallicRoughness`: `baseColorFactor/Texture`, `metallicFactor`, `roughnessFactor`, `metallicRoughnessTexture`, `normalTexture`, `occlusionTexture`, `emissiveTexture/Factor`, `alphaMode`, `alphaCutoff`, `doubleSided` | `SceneObjectMaterial` `m_BaseColor`, `m_Metallic`, `m_Roughness`, `m_Normal`, `m_AmbientOcclusion`, `m_Emission`, `m_Opacity`/`m_Transparency` (`SceneObjectMaterial.hpp:14-30`) | glTF packs metallic (B) and roughness (G) in one texture; the engine stores separate texture slots — split into two images at load or sample channels (pending D2). |
| Textures | images embedded as buffer views (PNG/JPEG) | `SceneObjectTexture::SetTextureImage` | `SceneResourceLoader::Load` already skips textures that already carry an image (`SceneResourceLoader.cpp:96-99`), so parser-attached images flow through untouched. |
| Texture transform | `KHR_texture_transform` | `SceneObjectTexture::AddTransform` | Direct map. |
| Hierarchy | scenes/nodes with TRS or matrix, node names, default scene | `BaseSceneNode` tree + `SceneObjectTranslation/Rotation/Scale` (`SceneObjectTransform.hpp`) | glTF is Y-up right-handed; multi-scene files use the default scene (pending D3). |
| Animation | channels targeting node translation/rotation/scale, sampler interpolation `LINEAR` | `SceneObjectAnimationClip` + `SceneObjectTrack` (`kScalar`/`kVector3`/`kQuoternion`) + `CurveType::kLinear` (`Curve.hpp:7`) | `STEP` and `CUBICSPLINE` handled per pending D4. |
| Skinning | `skins`: joints, `inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0` | `SceneObjectSkin` (`SceneObjectSkin.hpp:12-20`: `meshBind`, `boneNames`, `inverseBoneBinds`, `boneIndices`, `boneWeights`) | Same structure the OGEX skin path already fills (PR #112). |
| Cameras | `cameras` (perspective/orthographic) | `SceneObjectCamera` | Node-attached via camera nodes. |

### 4.2 Explicitly deferred (recorded, not silently dropped)

| Item | Reason | Revisit trigger |
| --- | --- | --- |
| `.gltf` JSON + external `.bin`/image URIs | User order names GLB; GLB is self-contained (pending D1 confirms). | A concrete external-asset workflow. |
| `KHR_draco_mesh_compression` | Requires the Google Draco library (new native dependency); offline de-Draco is an alternative. | Asset pipeline decides on Draco-authoring. |
| `KHR_texture_basisu` / KTX2 | Requires basis_universal transcoding; cooked BC/ASTC path (K-32) covers runtime formats. | K-32 bake integration proposal. |
| `EXT_texture_webp` | Extra decoder dependency. | Demand. |
| `COLOR_0` vertex colors | No vertex-color attribute in the engine's consumed set (§4.1); needs backend + shader work. | Rendering feature request. |
| Morph targets | Partial engine plumbing (`SceneObjectVertexArray` morph index) but no glTF animation mapping yet. | Skeletal/blend-shape feature. |
| `KHR_lights_punctual` | Engine lights come from OGEX scene lights; mapping needs a light-model decision. | Lighting card. |
| `STEP` / `CUBICSPLINE` interpolation | Engine curves are linear/Bezier only (pending D4). | Animation fidelity demand. |
| Sparse accessors, `KHR_mesh_quantization`, `KHR_materials_pbrSpecularGlossiness` (legacy) | Niche/legacy; conversion possible later. | Sample-model demand. |
| Texture sampler wrap/filter modes | `SceneObjectTexture` has no addressing-mode field; engine defaults apply. | Sampler state card. |

## 5. Top-level design

### 5.1 Module boundaries

New code stays inside the existing scene-parsing boundary:

- `Framework/Parser/GLB.hpp` / `GLB.cpp` — `GlbParser`, the GLB container +
  cgltf-driven conversion into engine scene structures. Depends on
  `ISceneParser`, `Scene*` graph types, and `External/src/cgltf` only; no RHI,
  window, or platform dependencies (same rule as `OGEX.cpp`).
- `External/src/cgltf` — pinned submodule (two headers, one C file),
  compiled as its own small static target or a single `cgltf.c` added to the
  parser target; `LICENSE` retained.
- No changes to `SceneObject*`, `Scene`, `SceneResourceLoader`, or the RHI
  backends in the first release: the parser emits what those types already
  consume.

### 5.2 Load path and dispatch

Today `SceneManager::LoadScene` reads the file as *text*
(`SceneManager.cpp:27`, via `SyncOpenAndReadTextFileToString`) and passes the
string to one constructor-injected `ISceneParser`
(`SceneManager.hpp:11-14`). Two facts force a small, explicit change:

1. GLB is binary. The text path opens files in text mode
   (`AssetLoader.cpp:150-155`, `fopen(..., "r")`), which translates CRLF on
   Windows and would corrupt a GLB byte stream — binary reads must go
   through `SyncOpenAndReadBinary` (`AssetLoader.cpp:199`).
2. The parser is chosen at construction, with no file-name knowledge.

Recommended shape:

- `SceneManager::LoadScene` dispatches on the `.glb` extension (same
  extension-dispatch precedent as `SceneResourceLoader.cpp:26-48`): for
  `.glb` read binary and call a new
  `ISceneParser::ParseBinary(const Buffer&)`; otherwise keep the current
  text read and `Parse(const std::string&)` byte-for-byte.
- `ISceneParser::ParseBinary` has a default implementation that returns
  `nullptr` with a diagnostic, so every existing single-parser wiring
  (tests, `MaterialBaker.cpp:160-162`, `Billiard/main.cpp:237-239`) keeps
  compiling and behaves as "GLB not supported by this parser".
- The Viewer/EngineMain wiring (`EngineMain.hpp:302-304`) constructs a small
  `SceneParserRouter` holding an `OgexParser` and a `GlbParser`: `Parse` →
  OGEX, `ParseBinary` → GLB. Constructor signatures of `SceneManager` do not
  change; only the object passed at the Viewer call site does.

Alternatives considered: sniffing the `glTF` magic bytes instead of the
extension (more robust against mislabeled files, but hides author errors and
still requires deciding the read mode up front); a registry/plugin loader
(overkill for two built-in formats). Recorded as pending D5.

### 5.3 Conversion rules (summary; full table in §4.1)

- Accessors → de-indexed/expanded float vertex arrays under the four
  consumed attribute names; integer/normalized components widened to float;
  sparse accessors densified.
- One glTF mesh primitive group → one `SceneObjectGeometry` per node
  reference (multi-primitive meshes follow the OGEX mesh/LOD layout only if
  a sample requires it).
- Materials map factor-for-factor; the packed metallic-roughness image is
  split into two in-memory images at load (pending D2).
- Embedded images decode via the existing PNG/JPEG parsers on the buffer
  bytes and are attached with `SetTextureImage` before
  `SceneResourceLoader::Load` runs — the loader's already-loaded check
  (`SceneResourceLoader.cpp:96-99`) leaves them in place.
- Node hierarchy converts depth-first with TRS decomposition; the default
  scene's root becomes `Scene::SceneGraph`.
- Animations become one `SceneObjectAnimationClip` per glTF animation with
  `SceneObjectTrack`s bound to target nodes; skins map inverse binds and
  joint/weight accessors into `SceneObjectSkin`.
- Every rejected construct (unsupported primitive mode, missing required
  accessor, out-of-range index) fails the load with a line-attributable
  message, per requirement 5 in §1.

### 5.4 Error handling and diagnostics

`GlbParser` reports cgltf result codes and the offending object index/name
to stderr with a `[GlbParser]` prefix (matching `[SceneResourceLoader]` /
`[OGEX]` conventions), and returns `nullptr`; `SceneManager` already turns
that into a non-zero load result (`SceneManager.cpp:35-48`).

## 6. Test plan and acceptance gates

1. **Headless parser tests** (`Test/Parser/GlbParserTest.cpp`, labeled
   `fast`): build minimal GLB byte sequences in-test (no binary fixtures
   committed) covering: header/chunk validation, attribute renaming and
   float widening, material factor mapping, embedded-PNG attachment, node
   hierarchy, `LINEAR` animation sampling, skin inverse binds, and the
   failure cases (bad magic, truncated chunk, unsupported primitive,
   out-of-range index).
2. **Dispatch tests:** `SceneManager` routes `.glb` to `ParseBinary` and
   `.ogex` to the text path; a default `ParseBinary` fails explicitly.
3. **Regression:** the existing `OgexParserTest`, `SceneLoadingTest`,
   `AnimationTest`, and physics integration tests pass unchanged (requirement
   6 in §1).
4. **Implementation-stage visual acceptance:** Viewer loads representative
   Khronos sample models (static `Box`, textured `BoxTextured`,
   `BoxAnimated`, `RiggedSimple`); screenshots inspected on all three
   platforms. If a sample asset is vendored, its CC-BY 4.0 attribution is
   recorded; the preferred fixture is generated in-test to avoid licensing
   overhead.
5. **Gate:** implementation PRs follow the repository's exact-revision
   three-platform CircleCI full matrix; this design change is documentation
   only (`[ci skip]`).

## 7. Roadmap draft

Applied in this change to
[the modularization roadmap](modularization-roadmap.md) as card **K-38**
under a new "Asset pipeline cards" section:

| Stage | Scope | Gate |
| --- | --- | --- |
| K38.1 Direct-load core | Submodule + `GlbParser` + dispatch + static meshes/materials/embedded textures/hierarchy. | `k38:user-final-approval`, then normal CI gate. |
| K38.2 Animation and skinning | Channels, samplers, skins → clips/tracks/`SceneObjectSkin`. | K38.1 merged and accepted. |
| K38.3 Deferred extensions | Any item from §4.2 that gains demand (Draco, KTX2, `COLOR_0`, …) | Separate authorization; never implicit. |

## 8. Pending decisions

1. **External-URI scope:** is GLB-only sufficient for the first release, or
   must plain `.gltf` with sibling `.bin`/image files load too? (Design
   assumes GLB-only, per the user's wording.)
2. **Metallic-roughness packing:** split the packed image into two in-memory
   images at load (design default), or add channel-select sampling to the
   material path later?
3. **Multi-scene files:** use glTF's `scene` default, or first scene, or
   expose a Viewer selector? (Design default: declared default scene, else
   scene 0.)
4. **Animation interpolation:** map `STEP` to a nearest-hold approximation,
   add a step curve type, or reject with a clear error? Same question for
   `CUBICSPLINE` (design default: densify cubic splines to linear samples at
   load — no engine curve change).
5. **Dispatch mechanism:** extension-based (design default, §5.2) vs
   magic-byte sniffing vs parser registry.
6. **cgltf integration form:** pinned submodule under `External/src`
   (design default, per AGENTS.md) vs a copied single file.

## 9. Implementation anchor

Event anchors, not calendar deadlines (K-32 precedent):

- `k38:design-merged` — this documentation PR merged. No code may precede
  the next anchor.
- `k38:user-final-approval` — user's final review passes; **the mandatory
  gate for any production code.**
- **K38.1 start:** after `k38:user-final-approval`, sequenced to avoid
  concurrent edits with in-flight K-35 cards (shared scene-graph files) and
  the K-39/K-40 plan deliverables (D29/D30, due 2026-12-23); earliest
  practical window 2026-12-24.
- K38.2 follows K38.1 acceptance; K38.3 only by separate authorization.

Evidence attached at initial review: this design, the option comparison
(§2), the OpenGEX case analysis (§3), the coverage/deferral tables (§4), and
the dispatch design with code-point references (§5).
