# Material baking: independent pipeline and runtime reload (design, K-32)

Status: **design proposal** for maintainer review. No production behaviour changes
are made by this document. Owner: GEFS main dev. Tracking card: K-32
(`bake independent + viewer-triggered + runtime fallback/reload`). This is an
offline/cooked material pipeline design, not runtime procedural material
generation; see the
[procedural generation workflow](procedural-generation-workflow.md) for the
workflow boundary and current status.

## 1. Where baking happens today (evidence)

| Concern | Current implementation | Evidence |
| --- | --- | --- |
| Shader conversion | `HLSL -> SPIR-V` (`glslang`), `SPIR-V -> GLSL` (`spirv-cross`), `SPIR-V -> Metal` (Apple `metal`), injected as `PRE_BUILD` custom commands of target `Engine_Asset_Shaders` | `Asset/Shaders/CMakeLists.txt` |
| Texture/material baking | `Utility/MaterialBaker` (PVR reader, `ispc_texcomp` BC compression, TGA writer) writing into `build/Asset/Materials` | `Utility/MaterialBaker.cpp`, `scripts/cook_material.sh` |
| Invocation | CI build steps `Cook Asset` (Windows `scripts/cook_material`, Unix `scripts/cook_material.sh`); shader command runs as part of the asset target | `.circleci/continue_config.yml` lines ~465, ~1389, ~1791 |
| Consumption | `IAssetLoader` reads from search paths (`AddSearchPath`, `OpenFile`, `SyncOpenAndReadText`) with no notion of cooked-vs-source or of reload | `Framework/Interface/IAssetLoader.hpp` |
| Viewer UI | ImGui context exists (`GuiContext`), Viewer logic is a `GameLogic` subclass with only input overrides | `Framework/Common/GuiContext.hpp`, `Viewer/ViewerLogic.{hpp,cpp}` |

Consequences of the current shape:

1. Baking cost is charged to every build (and therefore to CI wall time), even
   when no asset changed.
2. Baking tools become build-time prerequisites on each platform (`dxc`,
   `glslang`, `spirv-cross`, `metal`, ISPC-compiled baker), so the build graph
   encodes toolchain availability rather than data freshness.
3. There is no supported way to re-bake and pick up a material inside a running
   Viewer, and no defined behaviour when a cooked artifact is missing.
4. The cooked tree has no manifest, so "is this artifact current for this
   source + baker version?" cannot be answered.

## 2. Target shape

A single **baker process** (`gefscook`) that owns every conversion, invoked from
three entry points:

- **Viewer menu** (primary, user-facing): `Assets -> Bake…`, progress and log in
  an ImGui panel; runs as a child process so the render thread never blocks.
- **CI/tag packaging** (opt-in): the same binary with `--all --platform <p>`.
- **Developer command line** (manual, documented).

The engine no longer depends on CMake to produce cooked data. CMake keeps only:
optional "bake if explicitly requested" hooks, and validation that a cooked set
exists for release packaging.

## 3. Boundary: what leaves CMake

| Step | Leaves CMake | Stays |
| --- | --- | --- |
| HLSL/GLSL shader compilation to SPIR-V/GLSL/Metal | yes — `gefscook shaders` | — |
| Texture transcode/compress (PVR -> BC/ETC), material assembly | yes — `gefscook materials` | — |
| Asset copy into the build tree | no — plain `file(COPY)`/install rule | yes |
| Packaged release check ("cooked set present and current") | no | yes (validation only, no conversion) |

Rationale: conversion needs platform tools and is data-driven; copying is
toolchain-free and must stay in the build so a fresh clone still runs.

## 4. Artifact layout and manifest

```
Asset/.cooked/
  manifest.json                # per-source: hash, platform, baker version, outputs
  <platform>/<source-hash>/<file>
```

`manifest.json` (one record per source file):

```json
{"source": "Asset/Materials/splash.mymaterial",
 "source_sha256": "…", "baker": "gefscook/0.1.0",
 "platform": "windows", "outputs": [{"path":"…","sha256":"…"}],
 "built_at": "2026-…Z"}
```

Rules:

- Writes are atomic: build into `<tmp>` then `rename` over the final path; the
  manifest is rewritten last, so a crash never yields a manifest pointing at a
  half-written artifact.
- `baker` version participates in the key: upgrading the baker invalidates
  cooked data without touching sources.
- The cooked tree is ignored by git; CI caches it keyed on
  `source-hash + baker version + platform` (reuses the K-4c cache pattern).

## 5. Viewer integration

- `Assets` menu is added through the existing ImGui context.
- `Bake…` opens a modal: scope (selection/all), platform (current), options
  (force), then spawns `gefscook` as a child process; stdout/stderr stream into
  a scrolling log; cancel sends a terminate signal and leaves the previous
  cooked set intact.
- Completion triggers the reload path (section 6) rather than a restart.
- Failure is user-visible and non-fatal: the Viewer keeps running on the old
  artifacts and prints the baker exit code and the first error line.

## 6. Runtime fallback and reload

Load order for any asset (`IAssetLoader` extension, new `ICookedAssetResolver`):

1. **cooked hit** — manifest record exists, `source_sha256` and `baker` match,
   artifact sha matches → load artifact.
2. **cooked miss, source available** — fall back to the source path and either
   (a) decode/convert in-process when the format allows it, or (b) load a
   pre-baked default; a structured warning (`ASSET_FALLBACK` event) is emitted.
3. **neither** — load the built-in default material and mark the object degraded;
   never crash.

Reload:

- Watch source mtimes plus the manifest; on change, enqueue an incremental bake
  (only stale records), then load new artifacts into a temporary resource set and
  swap handles atomically on the frame boundary.
- Failure keeps the previous resource set (fail-safe), logs the reason, and does
  not partially swap.

## 7. Transition and removal of the CMake path

| Stage | CMake behaviour | Runtime behaviour |
| --- | --- | --- |
| T1 (this design) | unchanged | resolver reads cooked tree when present |
| T2 | bake target becomes opt-in (`GEFS_BAKE_ON_BUILD=ON`, default OFF); release packaging turns it ON | menu + reload active |
| T3 | bake target removed; only "cooked set exists/current" validation for release | same |
| T4 | validation removed once packaging bakes in its own pipeline step | same |

Each stage is independently revertible; T2 must keep CI green with baking OFF
(the resolver's fallback path is what makes that possible).

## 8. Sequencing (event anchors, not calendar deadlines)

| Stage | Content | Anchor | Exit criteria |
| --- | --- | --- | --- |
| A | this design + roadmap entry | now | maintainer review |
| B | extract `gefscook` (shader + material), manifest, atomic writes | after K-26 first segment lands (`k26:core-entry-landed`) | CLI produces a manifest identical in content to today's cooked tree; CI unchanged |
| C | Viewer `Assets -> Bake…` + progress panel | after B merged | menu bake rebuilds only stale records |
| D | resolver fallback + hot reload | after C merged | deleting cooked dir falls back with warnings; editing a source reloads without restart |
| E | CMake demotion (T2→T3) | after D has one release cycle | CI green with baking OFF; tag packaging bakes explicitly |

Rationale for order: B is pure extraction and can be validated by byte-comparing
outputs; C and D are UI/runtime and need B's manifest; E is a removal and must
wait for D to prove the fallback path.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| Two sources of truth while both paths exist (T1–T2) | single manifest + `baker` version in the key; CI validation compares cooked tree hash against a freshly baked one |
| Platform tool availability (`dxc` on Linux, `metal` only on macOS) | `gefscook` reports per-platform capability and refuses with a clear error instead of producing partial output |
| Baker CPU cost moves from build to interactive use | incremental by source hash; bake runs out-of-process with a worker count flag |
| Silent visual regressions from a bad bake | keep previous artifact set on failure; hash-recorded outputs make "what changed" answerable |
| Fallback masking a packaging error | fallback always emits `ASSET_FALLBACK`; release validation treats any fallback event during smoke tests as a failure |

## 10. Acceptance for K-32

1. Menu-triggered bake produces a manifest whose records match the sources.
2. With the cooked tree deleted, the Viewer starts and renders with
   `ASSET_FALLBACK` warnings, no crash.
3. Editing one material and re-baking updates only that record and swaps at a
   frame boundary.
4. A failed bake leaves the previous set loaded and reports the error.
5. CI stays green with baking OFF (T2) and with explicit baking ON (release).
