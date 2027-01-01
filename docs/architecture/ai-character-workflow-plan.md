# AI-driven character creation workflow design (K-47)

## Status

Design only. This document authorizes no production code and adds no
dependency. It follows the K-38 / K-43 process exactly: design → 司需 initial
review → user final review; implementation starts only after the event anchor
`k47:user-final-approval`. The commit carrying this file is documentation-only
(`[ci skip]`, per the repository rule in `AGENTS.md`).

- User order: 2026-12-26 11:58 (+08:00) — produce the seven-stage AI-driven
  character-creation workflow plan; zero production code in this phase.
- Inspected baseline: `origin/master` at `7bf03d3` (this worktree
  `GEFS-k47`, branch `docs/k47-ai-character-workflow`).
- Design deadline: D42 = 2026-12-29 23:59 (+08:00); target delivery 12-27/12-28.

### Standing creative decisions (from the user)

1. Default art direction is **Japanese anime style (日系二次元)** at start.
   Deviating to another style is an appearance change and needs a human gate.
2. Character rendering is an **independent NPR stylized shader line** that runs
   in parallel with — not instead of — the forward/deferred main pipeline.
3. The first milestone is **one character, end-to-end, reproducible**. Breadth
   (multiple characters, style families) is explicitly out of the pilot scope.

### Machine capability facts that constrain every recommendation

Measured on the 云轩 workstation for this task (2026-12-26):

| Fact | Value | Consequence |
| --- | --- | --- |
| GPU | NVIDIA RTX 5880 Ada-**4Q** (vGPU slice), ~4 GB reported | Local SDXL/TRELLIS/Stable-Fast-3D inference is **not** viable: TRELLIS documents ≥16 GB, TripoSR ≈6 GB, SF3D similar. |
| CUDA toolkit | not installed (`nvcc` absent) | No local torch/CUDA build without a new install and driver work. |
| ComfyUI / webui | not installed | No existing local generation entry point to reuse. |
| Zero-cash constraint | hard | Generation must go through **already-paid cloud quota**, or through CPU-only / hand-tool routes. |

Therefore the recommended pilot line is: **AI for concept and reference art
through the existing quota; Blender (already the free main line) for mesh, rig
and skinning; scripted deterministic export to GLB; engine-side NPR shader for
verification.** Open-weights image-to-3D is a *staged option*, not the pilot
critical path, both for hardware and for license reasons (§6).

---

## 1. Seven-stage toolchain and model selection

Every stage lists candidates, the recommendation, and the reason. License
verdicts live in §6; here we only record the selection consequence.

### 1.1 Concept design (概念设计)

| Candidate | Route | Notes | Verdict |
| --- | --- | --- | --- |
| Qwen text models via 百炼 API (existing paid quota) | LLM brief expansion | Character sheet: silhouette, costume beats, palette, personality tags | **Recommended** |
| GitHub Copilot chat (included allowance) | LLM brief + reviewer | Interactive only; never unattended batch (§6.1) | Auxiliary |
| Local ComfyUI + SDXL / Animagine XL | Text-to-image | Needs ≥8 GB NVIDIA; not available here | Deferred option |
| Paid consumer services (Midjourney etc.) | Text-to-image | New cash + output-rights ambiguity for redistribution | Not recommended |

**Recommendation.** Concept = LLM-authored **style card** plus a small image set
from the existing paid API. The style card is the proven artifact shape in this
repository: `docs/architecture/assets/city-building-exterior/style-card.md` and
the appearance/structure split in `docs/architecture/k41-appearance-brief.md:1-16`
already define what may and may not drift. For a character we reuse that exact
contract: structure (proportions, silhouette, costume topology) locked;
appearance (palette, ramp levels, trim colours) tunable.

**Setting metadata first, then the concept image — both archived together
(用户 2027-01-01 19:36 定，concept 出图前置要求)**. The order is mandatory:

1. **先落仓角色设定**（非角色对象=对应类型的设定）：a setting/metadata document
   committed to the repo **before** any concept image is generated — the machine-
   readable half of the eventual style card (identity, silhouette beats, part
   inventory, palette, position priors such as hair length class). This document
   is the single source of truth that the semantic QC framework (playbook 总则
   10) derives its constraints from; an object whose setting metadata is missing
   may not enter the pipeline (无设定元数据的产物不进产线).
2. **出 concept 图**：image generation consumes the committed setting metadata as
   its brief — the picture illustrates the setting, it does not define it.
3. **一并入档**：the setting document and the concept image(s) are archived in
   the same commit/record (setting sha + image sha side by side), so every later
   gate can trace both the pixels and the text they were supposed to obey.

Retroactive note: p01's setting metadata exists (style card §1 structure lock +
`p01-palette.json`), but was written alongside/after the concept rather than
strictly before it; for new objects the order above is binding.

**Reason.** Concept output is cheap and disposable, but it is the single object
that keeps a multi-stage AI pipeline from drifting. Locking it as a reviewable
text+image artifact, not as a chat transcript, is what makes later gates
checkable.

### 1.2 Character reference art (角色原画)

| Candidate | Route | Notes | Verdict |
| --- | --- | --- | --- |
| 百炼 `wan2.x` / `Qwen-Image` text-to-image + image edit | turnaround draft | Single paid call path; output rights stay with the caller under the paid-service terms (§6.2), **trial/体验 quota excluded** | **Recommended** |
| Local SDXL/Animagine + ControlNet pose guidance | turnaround draft | Same artifact shape, needs the GPU above | Deferred option |
| Hand-drawn / commissioned art | any | Cash or staff time | Out of zero-cash scope |

**Recommendation.** Produce one **turnaround set** per character: front, side,
back, 3/4, plus a face/expression sheet and a flat colour-key (ramp swatches)
at fixed canvas size, fixed camera framing, neutral background, no line-art
bake-in of perspective. Then a **mandatory human correction pass**
(face, hands, garment layering) before anything downstream may consume it.

**Reason.** Every 2D→3D option inherits its quality from this sheet, and anime
readability lives in the line layering (hair chunks, eye highlight, garment
silhouette) that image models most often break. The repository already has the
pattern of "AI draft → validated + human-reviewed artifact":
`scripts/validate_vegetation.py` and the `qianwen-vision` review rounds recorded
in `docs/architecture/vegetation-procedural-generation.md`.

### 1.3 Modelling (建模)

| Candidate | Type | Blocking property | Verdict |
| --- | --- | --- | --- |
| Blender 4.x hand/semi-automatic modelling | DCC | GPL-2.0+ tool; created meshes are the user's | **Recommended for the pilot** |
| TRELLIS (microsoft) | image→3D, MIT | ≥16 GB VRAM (undeployable here) | Staged option |
| TripoSR (VAST-AI) | image→3D, MIT | ≈6 GB VRAM; coarse, no clean topology/UV | Blockout reference only |
| Stable Fast 3D | image→3D, Stability Community License | Annual-revenue threshold clause; low-poly single object, no rig | Not for the pilot |
| InstantMesh / Wonder3D / CRM | image→3D, Apache-2.0 / MIT (weights separate) | Multi-view; needs verification per-weights | Staged option |
| Tencent Hunyuan3D 2.x | image→3D, Community License | Territory ban on distributing outputs (EU/UK/KR), MAU clause, no using outputs to improve other models | **Excluded from the asset line** |
| Meshy / Tripo cloud API | image→3D service | Per-generation cash; free tier requires attribution and keeps IP with the provider | Not recommended |
| Fully procedural character body | code | Anime faces/hands do not decompose procedurally | Rejected |

**Recommendation — the 图生3D vs 程序化 trade-off, stated.** Use image-to-3D
only for **blockout and proportion study** (a throwaway OBJ/GLB the reviewer
looks at, never shipped). The shipped mesh is authored in Blender on top of the
approved turnaround: anime characters need *deliberate topology* (eye socket,
mouth corner, hair chunk boundaries, skirt hem) because the NPR line reads
silhouette and normal continuity directly; the auto-meshes come out as dense
triangle soup with non-manifold regions, pinched UVs and broken finger loops,
which no shader can rescue. Procedural generation stays where it demonstrably
works in this repo — repeated hard-surface/vegetation structure
(`vegetation-procedural-generation.md`, `procedural-city-building.md`) — so for
characters it is limited to **symmetry, mirror, array/bevel of costume trim and
skirt pleats**, with the organic silhouette hand-authored.

### 1.4 Skeleton and skinning (骨骼蒙皮)

| Candidate | Purpose | Verdict |
| --- | --- | --- |
| VRM 1.0 humanoid bone naming/mapping (vrm-c spec, glTF-based) | *Semantic* skeleton standard, so any future VRM/MMD tooling can read our rig | **Recommended as naming standard** |
| Own GLB node names + `rig-map.json` | Runtime contract consumed by K-38 skinning | **Recommended as runtime carrier** |
| Blender Rigify (GPL, built-in) | Generate the humanoid rig inside Blender | **Recommended rig source** |
| Blender Automatic Weights + manual weight painting | Skin binding | **Recommended** |
| QuadriFlow / Instant Meshes for retopology | Mesh cleanup | Optional, MIT / BSD-3-class |
| ZRemesher, commercial retopology | Mesh cleanup | Not recommended (cash) |
| Auto-skinning web services | Bind | Rejected (cash + redistribution unknown) |

**Recommendation.** Author one versioned template rig
`Asset/Characters/_template/humanoid-rig.blend`, exported with VRM-style bone
names (`Hips/Spine/Chest/Neck/Head/LeftArm/…`). Do **not** ship a `.vrm` file
as the runtime asset: the engine's runtime target is plain GLB (§1.6, §7), and
the K-38 design defers extension handling, so a VRM extension blob would be
silently ignored. The VRM layer is metadata-by-naming: bone names + a
`rig-map.json` documenting the VRM 1.0 mapping, so a future VRM importer or a
community animation exchange is a data change rather than a re-rig.

Skinning budget (validator-checked, see §2.3): ≤4 joint influences per vertex,
weights summing to 1 within the engine's own `1e-4` check
(`Framework/SceneGraph/SceneSkinning.cpp:100-101`), no vertex with zero weight,
symmetric joints within 1e-3, `inverseBindMatrices` present for every joint.

**Reason.** VRM is the only anime-relevant open, glTF-native skeleton
vocabulary (UniVRM is MIT; the spec is a public glTF extension document),
so adopting its *naming* costs nothing and buys interop, while keeping the
file format at plain GLB keeps us inside the K-38 contract that the engine
actually implements (`docs/architecture/glb-direct-load-design.md` §4.1 maps
`skins`/`JOINTS_0`/`WEIGHTS_0` → `SceneObjectSkin`).

### 1.5 Animation binding (动画绑定)

| Candidate | Source of motion | Redistribution | Verdict |
| --- | --- | --- | --- |
| Hand-authored Blender keyframes (idle, walk) | artist | Ours, clean | **Recommended for pilot** |
| MediaPipe pose (Apache-2.0 code) | video → 2D joint tracks as *reference* | Tool clean; model terms separate | Reference only |
| 4D-Humans / SMPL-family mesh capture | video → animated body | Underlying body model commercial rights unproven | **Excluded from asset line** |
| Mixamo characters + animation library | auto-rig + clip library | Free for commercial use **but raw character/animation files may not be redistributed**, and its additional terms forbid using the content to train/improve AI | Internal reference only; never committed |
| Rokoko / DeepMotion | mocap service | Paid or terms unproven for redistribution | Not recommended |
| Reuse of a shipped third-party anime asset pack | library | Usually engine-specific or non-redistributable | Rejected (K-46 lesson, §6.3) |

**Recommendation.** The pilot ships exactly two clips, `idle` and `walk`,
authored in Blender against the template rig and baked into the same GLB. The
glTF→engine mapping is already designed: channels targeting node
translation/rotation/scale with `LINEAR` sampling
(`glb-direct-load-design.md` §4.1); `STEP`/`CUBICSPLINE` are K-38 deferred
items, so the exporter must emit `LINEAR` only.

**Facial expression is explicitly deferred.** Morph targets are a recorded K-38
deferral (§4.2, "Morph targets … no glTF animation mapping yet"). In the pilot,
the anime face read is carried by the diffuse texture (eye/brow set) and by the
NPR line, not by blendshapes; blendshape support becomes a K-38 follow-up
dependency, tracked in §7.4.

### 1.6 Asset export (资产导出)

**Recommendation.** One self-contained GLB per character,
`Asset/Characters/<id>/<id>.glb`, plus `asset-manifest.json`:

| Item | Rule | Grounded in |
| --- | --- | --- |
| Container | GLB (JSON + BIN chunk), embedded PNG textures, no external URI | `glb-direct-load-design.md` §1.2 |
| Vertex attributes | `POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0` + `JOINTS_0`, `WEIGHTS_0` | §4.1 table: those four names are hard-consumed by all three backends and by `SceneSkinning.cpp:60-68` |
| Components | float only (no quantization extension) | §4.1 / deferral list |
| Primitives | `TRIANGLES` only | §4.1 |
| Hierarchy | Y-up, right-handed, single default scene | §4.1, pending D3 |
| UV orientation | glTF V-up as authored; **the engine's PBR vertex stage already flips V** (`pbr.vert.hlsl:38`, `o.uv.y = 1.0f - a.inputUV.y`) — the exporter must not flip a second time | verify in S4 frame check |
| Alpha | cutout threshold 0.5 to match the shader discard (`pbr.frag.hlsl:19-21`; `scripts/validate_vegetation.py` states the same rule) | repo precedent |
| Metallic/Roughness | keep the glTF packed channels B=metallic, G=roughness; do not pre-split | §4.1 pending D2 |
| Unlit extension | **not** used — NPR is our own shader line (§3), `KHR_materials_unlit` is unlit, not toon | §3.5 |
| Provenance | manifest records tool+version, seed/params of every AI artifact, per-file SHA-256, and a license row id pointing into §6 | K-41 deterministic-package precedent |

`tinyobjloader` is the existing vendored-asset-library precedent and the
repository keeps `THIRD_PARTY_NOTICES.md` as the notice index; any tool output
that ships inside the repo needs a row there.

### 1.7 In-engine verification (引擎内验证)

| Mechanism | Existing form | Use in K-47 |
| --- | --- | --- |
| Headless unit tests | `ctest -L fast` label convention (`Test/CMakeLists.txt:106-112`) | Rig/manifest/GLB structural validators |
| RHI frame tests | `Test/RHI/Vulkan/VulkanFrameLoopTest.cpp:331-355` requests a screenshot and validates the PPM header, dimensions and pixel count | NPR smoke: capture must be non-empty, correct size, deterministic |
| Viewer captures | `-screenshot` path exercised in `Test/Framework/ViewerLogicTest.cpp:202-214` | Pilot look-dev captures per platform |
| Image comparison | `scripts/compare_captures.py` (size, blank-frame and tolerance checks) | Regression vs approved reference frames |
| Vision review | `qianwen-vision` review rounds already recorded for vegetation (`vegetation-procedural-generation.md`) | Style acceptance (§4.1) |
| CI | exact-revision CircleCI matrix, Windows/Linux/macOS (`AGENTS.md`) | Final verification for every source stage |

---

## 2. Orchestration architecture

### 2.1 Shape

A **scripted, manifest-driven pipeline**, not a long-lived service and not an
in-process engine feature. Design-level layout (files are created only in the
implementation phase, after `k47:user-final-approval`):

```
Asset/Characters/
  _template/humanoid-rig.blend      # versioned rig template (project-owned)
  _style/anime-default/style-card.md
  <id>/concept/*.png                # approved concept artifacts (frozen)
  <id>/turnaround/*.png             # approved reference art (frozen)
  <id>/<id>.glb                     # single shipped asset
  <id>/asset-manifest.json          # provenance + hashes + license row ids
scripts/char_pipeline/
  stage.py                # stage registry, contracts, `--stage`, `--dry-run`
  tools/*.py              # per-stage adapters (image API, blender headless, glb check)
  validate.py             # deterministic validators (rig, skin, glb, manifest)
  run_pilot.py            # end-to-end replay from the manifest
```

Rules that make the pipeline auditable and replayable:

1. **One stage = one command = one manifest entry.** Every invocation writes
   `{stage, inputs(+sha256), outputs(+sha256), tool+version, model+params,
   seed, call_channel, reviewer, gate, timestamp}`. No implicit inputs.
2. **Blender runs headless** (`blender --background --python …`) so rig/export
   steps are reproducible and CI-runnable; interactive Blender sessions are
   allowed only for authoring, and their result must be a committed `.blend`.
3. **AI calls are never in a tight retry loop**; each call is recorded with its
   channel so the §6.1 waterfall is enforceable after the fact.
4. **Rejected output is quarantined** (`out/char/<id>/rejected/`, gitignored),
   never overwritten into the approved directory — mirrors the K-41 rule that
   an appearance edit may not silently alter locked structure
   (`k41-appearance-brief.md:1-16`).
5. `run_pilot.py --from <approved refs>` must reproduce the shipped GLB
   bit-for-bit (§4.3 determinism boundary).

### 2.2 Stage input/output contracts

| # | Stage | Input (required) | Output | Validator | Human gate |
| --- | --- | --- | --- | --- | --- |
| 1 | Concept | character brief | `style-card.md`, 3–6 concept pngs | card schema, image size | `k47:concept-approve` |
| 2 | Reference art | approved card | turnaround (F/S/B/3-4), face sheet, colour key | panel count, alpha-clean bg | `k47:art-approve` |
| 3 | Blockout (optional) | turnaround | throwaway GLB/OBJ study | non-manifold report | review-only, not committed |
| 4 | Modelling | turnaround | `<id>.mesh.blend` | poly budget, non-manifold=0, closed shell, UV overlap report, tangent recompute | `k47:mesh-approve` |
| 5 | Rig | template rig | `<id>.rig.blend` | bone-name set vs `rig-map.json`, hierarchy depth | `k47:rig-approve` |
| 6 | Skinning | mesh+rig | weights | ≤4 influences, Σw=1, no zero-weight verts, symmetry tolerance | `k47:skin-approve` |
| 7 | Animation | rig | `idle`, `walk` (LINEAR) | clip length/fps, channel target resolution | `k47:anim-approve` |
| 8 | Export | approved blend | `<id>.glb` + manifest | §1.6 table + `validate.py glb` | none (deterministic) |
| 9 | Engine load | GLB | parsed scene | headless test: node/mesh/skin/clip counts | none |
| 10 | NPR verify | GLB + pipeline | captures per backend | `compare_captures.py`, style checklist | `k47:visual-approve` |
| 11 | Acceptance | all above | PR + verification record | three-platform CI green | `k47:user-final-approval` |

### 2.3 Human gates: what may pass on AI output alone

**May pass without a human stop** (purely deterministic or purely mechanical):

- format/container conversion, GLB repack, PNG resize, colour-space tagging;
- manifest + hash registration, provenance rows, `THIRD_PARTY_NOTICES.md`
  candidate entries;
- structural validators and their reports (a *pass* is machine-decidable);
- LOD candidate generation from an approved mesh (decimation only, budget-
  checked — the approved silhouette is preserved by construction);
- texture atlas packing where the source is already approved;
- running the existing tests and packaging captures.

**Must stop for a human** (nothing AI produced here is self-certifying):

1. `k47:concept-approve` — style direction and IP-safety of the concept;
2. `k47:art-approve` — turnaround coherence (face, hands, garment layering);
3. `k47:mesh-approve` — topology and silhouette under the NPR line;
4. `k47:rig-approve` / `k47:skin-approve` — joint set and deformation quality;
5. `k47:anim-approve` — weight/pose believability (AI/heuristic motion reads
   wrong in anime style far more often than in realistic style);
6. `k47:visual-approve` — in-engine look vs the approved reference;
7. `k47:user-final-approval` — implementation authorization (process gate,
   identical to K-38/K-43).

Every gate is recorded in the manifest with reviewer identity and timestamp; an
unrecorded gate blocks the next stage mechanically, not by convention.

---

## 3. NPR rendering plan (独立风格化着色线)

### 3.1 The existing shared-shader system (evidence)

The repository maintains a **single HLSL source set** and derives every backend
target from it:

- The list `MYGE_SHARED_SHADER_SOURCES` in `cmake/VulkanShaders.cmake:1-14`
  is the one registry. `myge_add_vulkan_shaders`
  (`cmake/VulkanShaders.cmake:20-56`) compiles each entry with
  `glslang -V --target-env vulkan1.1 --define-macro MYGE_GLSLANG=1
  --define-macro MYGE_VULKAN=1` plus UBO/texture/sampler/image binding shifts
  (`cmake/VulkanShaders.cmake:14-19`), entry name derived as
  `<file-with-underscores>_main` (`:26-33`), and every `.hlsl` in
  `Asset/Shaders/HLSL` is a `CONFIGURE_DEPENDS` dependency (`:23`).
- `Asset/Shaders/CMakeLists.txt:5-6` includes that file and sets
  `HLSL_SHADER_SOURCES` from the same list; `:42-58` runs
  HLSL → SPIR-V (`--uniform-base 1`) → desktop GLSL 420 via SPIRV-Cross;
  `:60-70` (APPLE) adds SPIRV-Cross `--msl --msl-version 020101
  --msl-decoration-binding --flip-vert-y`; `:98-131` (WIN32) runs
  `dxc -T vs_6_1|ps_6_1|cs_6_1|gs_6_1 -E <name>_<stage>_main` producing `.cso`.
  Geometry shaders are excluded from the Metal loop by comment and handled
  separately (`:73-81`), which is why `shadowmap_omni.geom` is not in the
  shared list.
- Shader source names become C++ constants and a **named pipeline state** in
  `Framework/Manager/PipelineStateManager.cpp:12-13`
  (`VS_PBR_SOURCE_FILE "pbr.vert"`, `PS_PBR_SOURCE_FILE "pbr.frag"`) and
  `:100-102` (`pipelineStateName = "PBR"`). Draw code selects by name:
  `Framework/DrawSubPass/GeometrySubPass.cpp:9` fetches `"PBR"`.
- The HLSL/C++ shared header contract lives in `Framework/Common/cbuffer.h`:
  dual-mode macros (`unistruct`/`REGISTER`/`SEMANTIC`, `:26-40`),
  `MYGE_INSTANCE_LOCATION` under `MYGE_GLSLANG` (`:42-46`),
  `PerFrameConstants(b10) … LightInfo(b12) … DebugConstants/ShadowMapConstants(b13)`
  (`:67-129`), the `a2v` input struct with instance rows at `TEXCOORD4-7`
  (`:133-163`), texture slots fixed `t0`–`t11` and samplers `s0`/`s1`
  (`:242-266`), and the D3D12 root signature `MyRS1` (`:269-`), where
  `b11` is bound as 17 inline root constants.
- Output structs are centralized in `Asset/Shaders/HLSL/vsoutput.h.hlsl`
  (`pbr_vert_output`, `:13-24`); `#if defined(OS_WEBASSEMBLY)` /
  `#if defined(MYGE_VULKAN)` guards show how per-platform divergence is
  expressed (`cbuffer.h:252-266`).
- Entry conventions: `pbr_vert_main` (`pbr.vert.hlsl:5`),
  `MYGE_ROOT_SIGNATURE(MyRS1) float4 pbr_frag_main(pbr_vert_output …)`
  (`pbr.frag.hlsl:4`), tone map + gamma at the tail
  (`pbr.frag.hlsl:155-161`).

There is today **one** PBR graphics pipeline state and no toon/ramp/outline
code in `Asset/Shaders/HLSL`; the K-43 design records the same fact
("The engine has one PBR pipeline and no material-graph IR",
`modularization-roadmap.md` K-43 limitations).

### 3.2 The parallel NPR line, concretely

Adding a character shader is **additive**, and it stays parallel to the PBR
line by construction — a batch selects its pipeline state by name, so PBR
batches never change:

1. New files `Asset/Shaders/HLSL/npr.vert.hlsl` and `npr.frag.hlsl`, entries
   `npr_vert_main` / `npr_frag_main`, included headers exactly as `pbr.*` does
   (`cbuffer.h`, `functions.h.hlsl`, `vsoutput.h.hlsl`).
2. New struct `npr_vert_output` in `vsoutput.h.hlsl`. Reuse the
   `SV_Position / NORMAL0 / NORMAL1 / POSITION1 / POSITION2 / TEXCOORD0`
   semantic block already proven across D3D12/GL/Metal; drop the tangent-space
   matrix (`MATRIX0`) unless the hair highlight pass needs it — `MATRIX0` is
   one of the riskiest cross-compiler outputs, and SPIRV-Cross Metal emission
   with `--flip-vert-y` plus the `clip_space_type` convention must be rechecked
   for any new interpolation type.
3. One registration line in `MYGE_SHARED_SHADER_SOURCES`
   (`cmake/VulkanShaders.cmake:1-14`) — that single edit feeds the Vulkan SPV
   target, the GLSL and Metal conversion loops, and the D3D `dxc` loop, because
   all of them iterate the same list.
4. New source-name defines and a `pipelineState.pipelineStateName = "NPR"`
   branch in `Framework/Manager/PipelineStateManager.cpp` (mirroring
   `:12-13`, `:100-102`), plus the per-backend special cases where `"PBR"` is
   currently matched by name (`RHI/Vulkan/VulkanPipelineStateManager.cpp`,
   `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:186-189`,
   `RHI/D3d/D3d12GraphicsManager.cpp`) and the material→pipeline selection in
   the geometry sub-pass (`Framework/DrawSubPass/GeometrySubPass.cpp:9`).
5. NPR parameters. Slots `b10-b13` and `t0-t11` are fully occupied, and `b11`
   is inline root-constant in `MyRS1`, so the design adds a dedicated
   `unistruct NPRConstants REGISTER(b14)` (shadow tint, rim/shade band weights,
   outline width, ramp count) and extends `MyRS1` + the Vulkan descriptor
   shifts consistently. Registering a new buffer is a **cross-backend change**;
   it is the main reason §3 is written now rather than during implementation.
6. Skinning stays on the existing CPU path (`Framework/SceneGraph/SceneSkinning.cpp:79-101`
   validates each vertex's influence list, requires `|Σw − 1| ≤ 1e-4`, and blends
   the bone palette matrices; the vertex stage then consumes `modelMatrix` /
   `GetInstanceTransform`), so the pilot needs **no GPU skinning** — and the
   normal must be transformed by the same bone rotation, which is a known
   first-pilot defect source.

All three backends are produced from the one HLSL file, so the NPR look cannot
diverge per platform; the per-platform escapes stay in the existing macro
guards.

### 3.3 Shading model (ramp + posterize)

Anime readability is low-continuous, so the pilot fragment stage replaces the
Cook-Torrance loop of `pbr.frag.hlsl` with:

- **band-quantized diffuse**: `NdotL` mapped through a 3-band step function
  (shadow / base / highlight) with a soft edge parameter; band colours come from
  the colour key approved in stage 2, not from light colour alone;
- **shadow tint** instead of a shadow term: shaded area is tinted, not merely
  darkened, matching the approved palette;
- **posterized specular**: a single hard-edged hair/eye highlight from a fixed
  anisotropic-ish approximation; no GGX;
- **albedo straight from the diffuse map** with `inverse_gamma_correction`
  preserved and tone mapping **removed** for NPR (the PBR line's Reinhard step,
  `pbr.frag.hlsl:155-161`, would flatten the ramp — the character line outputs
  the authored ramp colours), gamma kept;
- **alpha cutout at 0.5** parity with the existing discard rule, and no
  two-sided/back-face trick unless a costume layer needs it.

### 3.4 Outline

Two candidate techniques; the pilot takes (A) because (B) depends on a buffer
that K-33 has not implemented yet:

| | Technique | Dependency | Cost | Quality risk |
| --- | --- | --- | --- | --- |
| A | **Inverted hull** (second draw of the same mesh, normals expanded along a per-vertex width, front-face culled) | none beyond §3.2 | +1 draw call per character mesh; needs a per-vertex-width channel or constant | hard edges at high curvature; must stay silent on LOD0→1 switch |
| B | Post edge detection on depth + normal (Sobel / chromatic) | depth+normal buffer ⇒ **K-33 deferred G-buffer** (`modularization-roadmap.md:525-574`) | one fullscreen pass | outlines bleed on background geometry; needs object-ID mask |

(B) is the end-state once K-33 lands, because the deferred G-buffer gives both
normal and depth for free and the outline can then be tuned per object; the
design keeps the A→B switch inside the shader/pipeline registration only, so
asset output never changes. `Asset/Shaders/HLSL/msaa_resolver.hlsl` shows the
fullscreen-resolve pattern, and `passthrough.vert` + `texture.frag` give the
existing pair to copy for any later screen-space stage.

### 3.5 Deliberate exclusions (recorded, not silently dropped)

- No `KHR_materials_unlit` route: unlit ≠ NPR; it discards the shadow/ramp
  structure that defines the style.
- No material-graph IR (K-43 lists the same limitation); NPR parameters stay a
  plain constant buffer.
- No subsurface scattering, no MMD/shader-pack source porting (third-party
  engine-specific or unclear terms, §6.3), no screen-space ray tracing.
- No new render pass in the pilot: NPR is a pipeline state consumed by the
  existing forward geometry sub-pass, so K-33/K-43 remain parallel tracks.
- Vulkan-native and Metal character captures are reported as unverified where
  the machine cannot run them natively (same disclosure discipline as
  `vegetation-procedural-generation.md` P8 notes).

---

## 4. Pilot definition and acceptance criteria

### 4.1 Pilot definition (P-01)

One anime-styled humanoid character, single outfit, 2 clips, shipped as
`Asset/Characters/p01/p01.glb` + manifest + approved reference art + NPR shader
line + per-platform captures. Budget: ≤25k triangles LOD0, one 2048² diffuse,
one 1024² normal, one 1024² packed mask; one material; ≤60 bones.

### 4.2 Acceptance — three independent proofs

**A. Vision review (qianwen-vision, against the approved reference).**
A fixed checklist, per item pass/fail + reviewer note, images retained:
silhouette match (hair chunks, skirt hem), face readability at 2 m framing,
ramp band count and shadow tint vs the colour key, outline continuity and
absence of hull spikes, UV-induced texture seams, eye highlight placement.
Reference format = the recorded vegetation `qianwen-vision` rounds
(`vegetation-procedural-generation.md`), including the practice of naming the
artifact files in the record (`screenshots/character-p01-<backend>-*.png`).

**B. In-engine frame check.**
1. Headless `fast` tests: GLB→scene structural equality (node/mesh/skin/clip
   counts, ≤4 influences, Σw=1), and an NPR pipeline-registration smoke test;
2. Viewer `-screenshot` capture on D3D12, OpenGL, and Metal where runnable,
   compared with `scripts/compare_captures.py` against the approved frame set
   using the tolerance convention recorded in `docs/engineering-lessons.md`;
3. Animation sanity: capture of a fixed sampled time for `idle` and `walk`
   (deterministic sample time, no wall-clock dependence);
4. Regression: existing PBR/vegetation captures unchanged — the pilot must be
   provably additive (§3.2 point 4);
5. Exact-revision three-platform CircleCI for every source stage (docs-only
   commits stay exempt per `AGENTS.md`).

**C. Same-input replay identity — with an explicit determinism boundary.**
Splitting this is what makes the criterion reachable rather than aspirational:

| Zone | Steps | Requirement on replay |
| --- | --- | --- |
| AI-direct (non-deterministic by nature) | concept, reference art, optional blockout | the **approved artifact is frozen and hashed**; replay reuses the file, never regenerates it. Recorded: model, params, seed, call channel |
| Deterministic transforms | Blender headless rig/skin/export, GLB write, manifest build, validators | **bit-identical** outputs (SHA-256) from the frozen inputs — the K-41 precedent: deterministic export + manifest + SHA-256 repeat test (`vegetation-procedural-generation.md` P0) |
| GPU render | in-engine captures | frame comparison within the recorded tolerance, not bit-equality across vendors |

Failure of C is a blocker, not a note.

### 4.3 Non-goals of the pilot

No second character, no costume variant system, no facial blendshapes (K-38
morph deferral), no Vulkan-native character capture on hosts that cannot run
it, no screen-space outline, no material graph, no runtime hot-reload of
characters, no network distribution of AI tooling.

---

## 5. Phased implementation plan (event anchors)

Dates below are **event anchors, not estimates of agent turnaround time**
(same convention as `deferred-rendering-and-gfx-config-plan.md`, "Event
anchors").

| Anchor | Output | Gate |
| --- | --- | --- |
| 2026-12-26 K-47 design freeze | this document, seven sections complete | 司需 initial review + user final review, `docs/architecture/ai-character-workflow-plan.md` §Status |
| 2026-12-27 toolchain proof (S1) | zero-cash path validated end-to-end on a throwaway target: paid-quota image call recorded with channel, Blender headless GLB export, `validate.py` rig report | every artifact redistributable per §6; no trial-quota output |
| 2026-12-28 style lock (S2) | style card + turnaround approved | `k47:concept-approve`, `k47:art-approve` |
| 2026-12-29 mesh + rig (S3) | `p01.mesh.blend`, template rig, weights | `k47:mesh-approve`, `k47:rig-approve`, `k47:skin-approve` |
| 2026-12-30 animation + export (S4) | `idle`, `walk`, `p01.glb` + manifest, §1.6 table all green | `k47:anim-approve`; deterministic replay green |
| after `k38:user-final-approval` + K38.1/K38.2 (S5) | GLB loads in-engine; `fast` structural tests pass | K-38 stages merged (§7.1) |
| after `k47:implementation-approval` (S6) | `npr.*.hlsl` + `"NPR"` pipeline state + `NPRConstants`; three-backend compiles | §3.2 checklist; forward PBR captures unchanged |
| S7 acceptance package | vision review + frame check + replay identity + PR + `docs/verification/<sha>.md` | `k47:visual-approve`, exact-revision three-platform CI |
| S8 extension | second character from the same template; style-family cards; optional image→3D staging with adequate GPU; screen-space outline | `k33:implementation-landed` for the outline; separate authorization per extension |
| Deadline | 2026-12-29 23:59 +08:00 (D42) for the design deliverable | status reported; unknown CI stays unknown |

S1–S4 and S6 are **asset/shader-design work that does not need production code
in `Framework/`**, except S6 itself, which is source and therefore requires its
own authorization anchor; S5 is entirely gated by K-38. This is why the pilot
can proceed while K-33/K-38/K-43 implementation runs (§7).

---

## 6. Cost and compliance

### 6.1 AI-call waterfall (hard rule)

| Priority | Channel | Use | Constraint |
| --- | --- | --- | --- |
| 1 | Qwen TP (existing paid 百炼 quota) | generation + orchestration | must be a **paid/正式 API 调用**; the manifest records the channel |
| 2 | DeepSeek flash (existing) | text orchestration, validation reports, script drafting | no asset generation |
| 3 | GitHub Copilot included allowance | **interactive only** — review, judgement, one-off drafting | never the engine of an unattended batch pipeline |
| 4 | Cash API | none authorized | **not recommended**; any switch needs an explicit user decision |

New cash subscriptions: **none**. Paid services (image→3D APIs, mocap
services, ZRemesher, SpeedTree, commercial asset packs) may be listed as
options but are marked 不推荐 and are not part of any anchor above.

### 6.2 The load-bearing license facts (verified 2026-12-26)

Sources are primary where possible; the third-party summary rows are marked and
must be re-checked against the official text before S1 consumes them.

| # | Component | License (as verified) | Commercial | Free redistribution of output | Verdict for MYGE |
| --- | --- | --- | --- | --- | --- |
| 1 | Blender 4.x | GPL-2.0+ ([blender.org/about/license](https://www.blender.org/about/license/)) | yes | **yes** — GPL attaches to the tool, not to user-created data | main line, zero cash |
| 2 | Rigify (bundled addon) | GPL | yes | yes (output = data) | approved |
| 3 | ComfyUI | GPL-3.0 ([Comfy-Org/ComfyUI LICENSE](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE)) | yes | yes for the tool; keep it out-of-process so no engine linking | conditional on GPU |
| 4 | SDXL base | CreativeML OpenRAIL++-M ([license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md)) | yes, with use restrictions | outputs usable/redistributable; do not use outputs to train competing models | approved if run locally with paid quota absent |
| 5 | SD 1.5 | CreativeML OpenRAIL-M ([card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)) | yes | yes, with use restrictions | legacy |
| 6 | Anime fine-tune weights (e.g. Animagine XL) | per-weight card ([model](https://huggingface.co/cagliostrolab/animagine-xl-4.0)) | **per-LoRA verification required** | **per-weight verification required** | block until each weight has a row |
| 7 | FLUX.1 [schnell] | Apache-2.0 ([card](https://huggingface.co/black-forest-labs/FLUX.1-schnell)) | yes | yes | approved |
| 8 | FLUX.1-dev | non-commercial model license ([license](https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-dev)) | **no** (running the model commercially needs a separate grant) | n/a | **forbidden in the asset line** |
| 9 | SD3.5 Large | Stability Community License ([license](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/blob/main/LICENSE.md)) | free commercial below the USD 1M annual-revenue threshold; above ⇒ enterprise license | outputs not treated as model derivatives | allowed, must record threshold status |
| 10 | TRELLIS | MIT ([repo](https://github.com/microsoft/TRELLIS)) | yes | yes (verify bundled weights) | staged option (≥16 GB) |
| 11 | TripoSR | MIT ([README license note](https://github.com/VAST-AI-Research/TripoSR/blob/main/README.md#L27-L41)) | yes | yes | staged option (blockout only) |
| 12 | Stable Fast 3D | Stability Community License, USD 1M threshold ([model card](https://huggingface.co/stabilityai/stable-fast-3d)) | below-threshold yes | derivatives of outputs also gated | not in pilot |
| 13 | Tencent Hunyuan3D 2.x | Tencent Hunyuan Community License ([license §32-44](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE)) | monthly-active-user clause | **distribution of outputs barred in EU/UK/KR; outputs may not improve other models** | **excluded** |
| 14 | InstantMesh / Wonder3D / CRM | Apache-2.0 / MIT / MIT ([InstantMesh](https://github.com/TencentARC/InstantMesh/blob/main/LICENSE), [Wonder3D](https://github.com/xxlong0/Wonder3D/blob/main/LICENSE), [CRM](https://github.com/thu-ml/CRM/blob/main/LICENSE)) | yes | yes for code; **weights verified separately** | staged option |
| 15 | Meshy / Tripo cloud | service terms, per-generation price ([pricing](https://developers.tripo3d.ai/en/pricing)) | paid tier | free tier requires attribution and keeps IP with provider; redistribution terms **unverified** | 不推荐 |
| 16 | 阿里 通义万相 / Qwen-Image | 百炼服务协议 (paid API) vs C端/体验 terms ([third-party comparison, verify against official](https://www.chooseai.io/news/7826/)) | paid API: commercial use not prohibited, no resale, no competitor training from outputs | **trial/体验 or consumer-app quota explicitly forbids commercial use** | paid channel only; record channel |
| 17 | Mixamo (Adobe) | free "technology preview", royalty-free commercial use, **raw character/animation files may not be redistributed**; additional terms forbid AI training ([Adobe community FAQ](https://community.adobe.com/questions-696/mixamo-faq-licensing-royalties-ownership-eula-and-tos-589400)) | yes (in-product) | **no** | internal reference only; never committed |
| 18 | MediaPipe | Apache-2.0 ([license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE)) | yes | yes (code); model terms separate | reference pose only |
| 19 | 4D-Humans / SMPL body model | code MIT ([repo](https://github.com/shubham-goel/4D-Humans)); SMPL research license, commercial rights unproven | uncertain | **no** | excluded from asset line |
| 20 | QuadriFlow / Instant Meshes | MIT ([repo](https://github.com/hjwdzh/QuadriFlow)) / BSD-3-class ([license](https://github.com/wjakob/instant-meshes/blob/master/LICENSE.txt)) | yes | yes (outputs are data) | approved retopology |
| 21 | cgltf (K-38 dependency) | MIT, single-header ([design §2.1](docs/architecture/glb-direct-load-design.md)) | yes | yes, notice ships with the file | approved via K-38 |
| 22 | glTF 2.0 / GLB | Khronos open standard ([spec](https://github.com/KhronosGroup/glTF/tree/main/specification/2.0)) | yes | yes | chosen runtime format |
| 23 | VRM 1.0 spec + VRM Public License 1.0 | public spec ([VRMC_vrm-1.0](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm-1.0)); VRM-PL is a **content** license for VRM files ([text](https://vrm.dev/licenses/1.0/pdf/en.pdf)) | n/a | our own characters: set permissions to allow commercial + redistribution | naming standard only, not runtime format |
| 24 | UniVRM | MIT ([repo](https://github.com/vrm-c/UniVRM?tab=readme-ov-file)) | yes | yes | interop reference |
| 25 | Assimp | ISC/BSD-style ([license](https://github.com/assimp/assimp/blob/master/LICENSE)) | yes | yes | not needed for K-47 |
| 26 | FBX SDK + FBX2glTF | FBX2glTF BSD-3 but links the **proprietary** Autodesk FBX SDK ([README §License](https://github.com/facebookincubator/FBX2glTF/blob/main/README.md#L140-L147)) | constrained | redistribution constrained by SDK terms | **avoided**: no FBX in the pipeline |
| 27 | Khronos glTF sample models | CC-BY 4.0 | yes | yes with attribution (record in `THIRD_PARTY_NOTICES.md`) | test fixtures only if needed; prefer generated fixtures (K-38 §6.4) |
| 28 | DeepMotion / Rokoko / ZRemesher / SpeedTree | commercial | paid | **SpeedTree-class licenses are engine-specific ⇒ void for MYGE** | 不推荐 / excluded |

### 6.3 The K-46 lesson, written as a rule

**"Free to use inside a specific game engine" is not a license for our own
engine.** Any grant scoped to Unity, Unreal, Godot or a marketplace ecosystem
(including their bundled shader packs, "runtime-free" middleware, and asset-store
packs) provides **zero** rights for MYGE, and must never be treated as an
existing dependency just because another project uses it. Correspondingly, any
license with a commercial-use restriction (non-commercial,
field-of-use, revenue/MAU/territory clauses) must be listed **item by item with
its clause** in §6.2 rather than summarized as "open source". This is why rows
8, 13, 17, 19, 26 and 28 are excluded, and why rows 9, 12 and 16 need a recorded
threshold/channel statement.

### 6.4 Redistribution rule for shipped assets

Anything committed under `Asset/Characters/` must satisfy, for every input:
tool license permits the output as the author's data; model/weight license does
not restrict the output's territory, platform or revenue in a way that touches
this project; no component's terms limit use to a third-party engine; the
provenance row exists in the manifest; and any notice obligation is mirrored in
`THIRD_PARTY_NOTICES.md`. Trial/体验-tier generations never enter this tree.

---

## 7. Dependencies and parallelism

### 7.1 K-38 — GLB direct load (starts 2026-12-27)

K-38 is the **hard dependency for stage S5 only**
(`glb-direct-load-design.md`; roadmap card
`modularization-roadmap.md:575-610`, stages K38.1 direct-load core / K38.2
animation+skinning / K38.3 deferred extensions, gated by
`k38:user-final-approval`). It explicitly maps what this workflow needs:
`skins`, `inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0` → `SceneObjectSkin`
(`SceneObjectSkin.hpp:12-20`), and animation channels → `SceneObjectAnimationClip`
/ `SceneObjectTrack`.

- Parallelizable now: S1–S4 (concept → GLB on disk) need no engine change. The
  exported GLB is verifiable with an offline validator, and the rig/skin path
  can be smoke-checked through the existing OpenGEX skinning route (PR #112 as
  recorded in the K-38 design table).
- Conflict avoidance: **do not** add a model loader, a parser change, or an
  `External/src` submodule from K-47. cgltf arrives through K-38, and K-47
  consuming it is a data-side contract, not a code-side one.
- If K-38 slips, S6 (NPR shader) can still be verified on an existing `.ogex`
  rigged scene; only the GLB-in-engine proof waits.
- K-38's morph-target deferral is exactly why pilot expressions are texture-based
  (§1.5); that dependency is recorded rather than worked around silently.

### 7.2 K-33 PR #132 — deferred rendering base

K-33 (roadmap `:525-574`) defines pass/sub-pass ownership, the G-buffer, and
its own event anchors, and remains designed-not-implemented on the current
baseline. For K-47:

- **S6 does not depend on K-33**: inverted-hull outline + ramp shading are pure
  forward-path pipeline states (`GeometrySubPass` selection, §3.4 A).
- **S8 does depend on it**: the screen-space outline variant consumes the
  deferred depth/normal, and the roadmap states K-43 requires
  `k33:implementation-landed` (`:611-644`).
- Therefore K-47 runs **fully parallel** to K-33/K-43 implementation, and the
  only shared surface is `PipelineStateManager` / sub-pass selection, where the
  NPR branch is additive. Coordinate by keeping the `"NPR"` name registration in
  one small commit so K-33's pass-ownership edits do not collide.
- Note for reviewers: I could not confirm PR #132's exact content from this
  baseline; the parallelism claim rests on the roadmap text and the source
  files cited in §3.1, not on the PR.

### 7.3 Other in-flight cards

| Card | Relation to K-47 | Handling |
| --- | --- | --- |
| K-32 material baking | cooked-texture path could consume character textures later | no interaction in the pilot |
| K-35 picking / scene tree | a character is a scene node; selection UI unaffected | none |
| K-41 procedural vegetation | **process template**: style card, locked structure vs tunable appearance, manifest + SHA-256 replay, `qianwen-vision` rounds, `validate_*.py` | reused shape, no shared files |
| K-43 visibility buffer | would need the character's material to be classified; deferred | tracked as post-pilot |
| K-33/K-43 shader list | both touch `MYGE_SHARED_SHADER_SOURCES` and pass registration | rebase on master before S6; keep the NPR edit additive |

### 7.4 Recorded unknowns / follow-ups

1. Per-weight license cards for anime fine-tunes (row 6) are unverified; block
   S1 until each candidate has its own row.
2. The 百炼 consumer-vs-paid-API terms contrast in row 16 comes from a
   third-party summary; re-verify against the official agreement text, and
   record the clause number in the manifest format.
3. `npr.vert` interpolation semantics under SPIRV-Cross Metal (`--flip-vert-y`,
   `MATRIX0`) are unproven until S6 compiles; fallback = reuse
   `pbr_vert_output` verbatim.
4. `NPRConstants` at `b14` needs the `MyRS1` root-signature and Vulkan
   descriptor-shift extension; unverified across three backends until S6.
5. Whether `PipelineStateManager` requires a new `A2V_TYPES_*` entry for a
   character vertex layout (skinning normal transform) is open; §1.6 attributes
   deliberately reuse the existing `a2v` set.
6. Engine-side GPU skinning and blendshapes do not exist; the pilot's two-clip,
   texture-expression scope is a consequence, not a stylistic choice.
7. Registering the K-47 roadmap card (asset-pipeline section, next to K-38) is
   left for 司需's review pass — this change ships the design document only.
8. Vulkan-native and Metal character captures on hosts without those drivers
   remain unverified and must be reported as unknown, not passed.
9. S4 candidate `p01_s4_v1.*` / `v2.*` / `v3.*` / `v4.*` / `v40.*`
   (`build-nprcheck/s13/`) known limitations, for S4.5 cleanup / S5 calibration
   / S6 shader alignment:
   - v34 decal finishing (`p01_s4_v2.*`) resolved the v1 neck/collar AO band,
     temple skin-bleed, blank eye sockets, and forehead UV-island seam: face
     base is now a contour-masked uniform skin tone with feature-only decals
     (blue irises, solid brows, circular blush), under-jaw repaint, and silver
     hair cleanup. Acceptance closeups (front/34/side) + fullbody pass vision.
   - v36 face微调 (`p01_s4_v3.*`): eyes enlarged to ~90% socket area and
     centered on mesh-measured socket centers (IPD 0.092), mouth raised to the
     nose-base–chin philtrum (~z1.418), blush temporarily disabled (params
     archived in `s13_v3_post.json` for re-enable).
   - v38 quick-fix (`p01_s4_v4.*`, current hero candidate): bangs-forehead
     notch local Laplacian-smoothed; bow repainted to concept-A navy butterfly
     + coat/skirt white-blotch cleanup (shirt preserved); brows redrawn as
     solid filled anime arcs on continuous forehead skin (below bangs edge).
     Closeups front/34 + fullbody pass vision; albedo two-run hash reproducible.
   - v37 Tripo full-auto reference (`s13/autofull/`, 25cr rig v3.0 vrm on the
     v35.2 delight-textured H3.1): correct on-model base, clean hair/outfit,
     arm-45 deformation mostly clean, but washed eyes (no pupil/catchlight),
     melted bow, and baked under-jaw/neck AO persist — delight+VRM does NOT
     resolve them. Verdict: viable as fallback / fast-tier / LOD / base mesh,
     not hero; keep self-authored v4 for hero/closeup.
   - v39 OFFICIAL direct chain (`s13/official/`, 45cr H3.1 one-shot
     multiview+quad+smart_low_poly+texture+pbr from R2v2b + 25cr native rig
     v3.0 vrm = 70cr): three-way face comparison ranks official direct BEST
     (eyes sharp + bow defined), v4 hero next (crisp saturated eyes but bow
     UV-blocky), v37 retexture WORST (delight washes eyes/bow to blobs). The
     one-shot PBR preserves high-frequency decal work; geo-first + later
     retexture (v37) is a REGRESSION on face decals. Official arm-45 deform
     clean. Face metallic mean 0.036 (max 0.216, 5.8% texels >0.1 — mild
     tutorial face-metallic problem; v4 metallic=0 avoids it). Verdict:
     official direct chain IS a viable standard production line (faithful,
     rigs clean, fewer steps); v37 retexture route is redundant. Ship caveats:
     fix eye desaturation + under-jaw AO + hair glitch.
   - v40 local polish (`p01_s4_v40.*`): lash red-liner noise RESOLVED
     (R-dominant pixels neutralized); hairline subdivide+smooth and shirt
     smudge-lift applied. Residual hairline UV-seam scratches and chest
     white-block/blotch persist (H3.1 atlas UV-island seams + low-poly bangs);
     fix = UV repack + retopo + re-bake (S4.5). Albedo two-run hash reproducible.
   - Residual: low-poly hair-strand faceting and faint UV-island seam scribbles
     on cheek/jaw/skirt/gold-trim from the H3.1 atlas; fix = mesh smoothing /
     UV repack + re-bake (S4.5).
   - UV overlap 0.303% inherited from the H3.1 atlas (contract target 0);
     fix = UV repack + re-bake.
   - 10 residual interior non-manifold fold edges (body surface watertight,
     hair boundaries legal); fix = interior-fold cleanup.
   - Shoulder-cap/armpit LBS hotspots (worst 0.23% faces, expansion 2.11,
     armpit compression 0.085 at arm ±45°) are inherent to the 21-bone
     template; twist bones / corrective shapes are out of template scope.
   - Mirror asymmetry up to 3.9 cm (Tripo sculpt, informational; the 1e-3
     symmetry gate applies to procedural meshes only).
   - Viewer import calibration deferred to S4.5: worktree submodules are
     uninitialized and K-38 GLB direct load is design-only. Interface ready:
     `p01_s4_v2.glb` (six attributes, 21-joint skin, inverseBindMatrices,
     Z-up, embedded albedo); OGEX skin path exists via
     `scripts/OpenGex-Blender.py` `ExportSkin`; `npr.vert.hlsl`/`npr.frag.hlsl`
     present; Viewer CLI takes a positional scene file plus `-screenshot`.
   - v35 texture experiment (`s13/texlab/`, 60/100 credits): native Tripo
     `/models/texture` v3.5-detailed gives the best anime eyes but retains the
     under-jaw AO; S-v1.0-delight removes the AO but washes out eyes/mouth;
     extreme 8K gives no meaningful gold-trim/button gain (mesh+UV bound).
     No brush-mask texture-edit API exists (text/image/style whole-model +
     `part_names` part-local only; brush editing is Studio-web UI). Conclusion:
     keep the self-authored decal route (v2 eyes beat Tripo); Tripo delight
     base is a optional reference, not a replacement.

---

## Appendix A — engine evidence index

| Claim | Evidence |
| --- | --- |
| Shared shader list is the single registry | `cmake/VulkanShaders.cmake:1-14`, `:20-56`; `Asset/Shaders/CMakeLists.txt:5-6` |
| Vulkan compile flags + binding shifts | `cmake/VulkanShaders.cmake:14-19` |
| HLSL→SPV→GLSL420 and →MSL | `Asset/Shaders/CMakeLists.txt:42-58`, `:60-70` |
| D3D `dxc` entry-name derivation | `Asset/Shaders/CMakeLists.txt:105-131` |
| Geometry shaders excluded from Metal | `Asset/Shaders/CMakeLists.txt:73-81` |
| Pipeline-state names/shader constants | `Framework/Manager/PipelineStateManager.cpp:12-13`, `:100-102` |
| Draw path selects `"PBR"` by name | `Framework/DrawSubPass/GeometrySubPass.cpp:9` |
| Backend special-casing of `"PBR"` | `RHI/Vulkan/VulkanPipelineStateManager.cpp`, `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:186-189`, `RHI/D3d/D3d12GraphicsManager.cpp` |
| Buffer/register slots and root signature | `Framework/Common/cbuffer.h:67-129`, `:242-266`, `:269-` |
| Vertex input contract `a2v` | `Framework/Common/cbuffer.h:133-163` |
| Vertex output structs | `Asset/Shaders/HLSL/vsoutput.h.hlsl:13-24` |
| V-flip of UV in the vertex stage | `Asset/Shaders/HLSL/pbr.vert.hlsl:38` |
| Alpha cutout 0.5 and tone-map tail | `Asset/Shaders/HLSL/pbr.frag.hlsl:19-21`, `:155-161` |
| CPU skinning exists (weight sum checked to 1e-4) | `Framework/SceneGraph/SceneSkinning.cpp:79-101` |
| Animation clips/tracks exist | `Framework/SceneGraph/SceneObjectAnimation.hpp`, `Framework/Manager/AnimationManager.hpp` |
| GLB→engine mapping incl. skinning | `docs/architecture/glb-direct-load-design.md` §4.1, §4.2, §6 |
| Roadmap cards K-33 / K-38 / K-43 | `docs/architecture/modularization-roadmap.md:525-574`, `:575-610`, `:611-644` |
| Event-anchor table format | `docs/architecture/deferred-rendering-and-gfx-config-plan.md` ("Event anchors") |
| Deterministic package + vision review precedent | `docs/architecture/vegetation-procedural-generation.md` (P0, quality rounds) |
| Structure/appearance gate | `docs/architecture/k41-appearance-brief.md:1-16` |
| `fast` test label rule | `Test/CMakeLists.txt:106-112` |
| Frame capture assertions | `Test/RHI/Vulkan/VulkanFrameLoopTest.cpp:331-355`, `Test/Framework/ViewerLogicTest.cpp:202-214` |
| Image comparison tool | `scripts/compare_captures.py` |
| Third-party notice index | `THIRD_PARTY_NOTICES.md` |
