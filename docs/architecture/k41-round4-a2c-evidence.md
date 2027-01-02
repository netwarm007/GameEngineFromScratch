# K-41 quality round 4 (first progress): alpha-to-coverage cutout, measured

Status artifact for SpeedTree roadmap step 2 (see
[vegetation-procedural-generation.md](vegetation-procedural-generation.md),
"Visual quality roadmap", which this document does not edit while PR #133
owns that file). Baseline: `origin/master` at `86def39d` (the dispatch ticket
recorded `447b75b8`; the drift was already mutually acknowledged).
Branch: `agents/k41-quality-round4-a2c`.

## Finding

Quality round 2 enabled alpha-to-coverage (A2C) at the pipeline-object level
on all four RHIs whenever the PBR pipeline renders into a multisampled
target (`pipelineStateName == "PBR" && sampleCount > 1`). It did not become
effective at the pixels, though: the fragment program still hard-discarded
every sample with `alpha < 0.5`
([`pbr.frag.hlsl:19-21`](../../Asset/Shaders/HLSL/pbr.frag.hlsl)), so the
coverage converter never received the lower half of the leaf-atlas alpha
gradient. Round 2's verification record
([`165b5a70…`](../verification/165b5a70a32a4cce3627d18bb6afe08dc917e1e1.md))
observed exactly this from screenshots ("A2C edge gains are subtle in still
screenshots") but could not quantify it. Per the current review rule that
graphics judgments need re-computable measurements, round 4 starts with the
quantification and the fix of the nullifier.

## Change

- New [`Asset/Shaders/HLSL/pbr_a2c.frag.hlsl`](../../Asset/Shaders/HLSL/pbr_a2c.frag.hlsl):
  a textually derived permutation of `pbr.frag.hlsl`. The cutout `discard`
  statement is neutralized through the preprocessor and the entry point is
  renamed (`pbr_a2c_frag_main`), following the `shadowmap_omni_single`
  single-source precedent. The permutation carries no duplicated lighting
  model, so future edits to `pbr.frag.hlsl` (including the CSM changes in
  flight on PR #137) propagate automatically.
- [`cmake/VulkanShaders.cmake`](../../cmake/VulkanShaders.cmake): `pbr_a2c.frag`
  joins `MYGE_SHARED_SHADER_SOURCES`, so the existing build-time pipeline
  emits `.cso` (DXC), `.spv` (glslang), desktop `.glsl` and `.metal`
  (SPIRV-Cross) without rule changes.
- [`Framework/Manager/PipelineStateManager.cpp`](../../Framework/Manager/PipelineStateManager.cpp):
  the `PBR` registration binds `pbr_a2c.frag` when `sampleCount > 1` and the
  original `pbr.frag` otherwise. No root-signature, descriptor or SRV-slot
  change (same `MyRS1`); no per-backend state code changes; the four existing
  A2C enable gates now actually drive edges because the bound shader emits
  smooth coverage alpha.
- `Viewer/CMakeLists.txt`, `Game/Billiard/CMakeLists.txt`: the Apple
  metallib source lists include the new permutation.

## Measurement method (scriptable, re-runnable)

Captures: Windows D3D12, default 4x MSAA (`GfxConfiguration::msaaSamples = 4`
is hardcoded on Windows), engine self-capture (`GEFS_SCREENSHOT_PATH` +
`GEFS_SCREENSHOT_WAIT_FOR` marker written 15 s after process start; the
capture happens on the next present and the app exits). Commands:

```powershell
# after = this revision's build; before = the same command with the changes reverted
$env:GEFS_SCREENSHOT_PATH = "<abs path>\k41r4-after-tree1.png"
$env:GEFS_SCREENSHOT_WAIT_FOR = "$env:GEFS_SCREENSHOT_PATH.ready"   # touch after 15 s
build\Viewer\Viewer.exe --rhi d3d12 -vegetation Vegetation/ProceduralCatalog/vegetation_catalog_manifest.json broadleaf-mature
```

Metrics: [`scripts/k41_a2c_edge_metrics.py`](../../scripts/k41_a2c_edge_metrics.py)
(PIL + numpy, PNG bytes only). For a fixed analysis rect it reports local
silhouette statistics from the greenness channel
(`greenness = G - max(R, B)`, background anchored at the window border
median): the share of silhouette-band pixels that jump from background to
interior in one pixel (`hard_step_share`), the share with graded partial
neighbors (`soft_edge_share`), the partial-coverage population
(`fringe_density`, `intermediate_px`), the isolated-dot fraction
(`dither_isolation`, the coverage-dither signature) and sub-pixel leaf area
(`leaf_coverage`).

Noise floor: two independent runs per state. Every metric reproduced
byte-exact within a state (same-executable deltas of 0.0000 in all fields),
so the before/after shifts below are attributable to the shader change and
not to the wall-clock wind phase at the capture instant.

## Results

broadleaf-mature, rect (494, 46, 793, 186), crown silhouette:

| metric | before (discard) | after (A2C) | delta |
|---|---|---|---|
| hard_step_share | 0.7795 | 0.7159 | -6.36 pp (-8.2%) |
| soft_edge_share | 0.3718 | 0.4926 | +12.08 pp (+32.5%) |
| fringe_density | 3.4136 | 4.0125 | +17.5% |
| dither_isolation | 0.0962 | 0.1188 | +23.5% |
| intermediate_px | 7602 | 8374 | +10.2% |
| band_px | 2227 | 2087 | wind framing |
| leaf_coverage | 0.3916 | 0.3842 | wind framing |

shrub-rounded, rect (585, 201, 715, 291), secondary case: hard_step
0.8463 -> 0.8401, soft_edge 0.1776 -> 0.2082 (+17.2% relative),
fringe_density 0.4989 -> 0.5420, dither_isolation 0.2385 -> 0.2708,
intermediate_px 1107 -> 1156.

Reading: hard one-pixel background-to-interior jumps are converted into
graded, partially covered edge pixels, and the partial population grows
with a larger isolated-dot share - the coverage-mask dither signature that
A2C is supposed to produce. This confirms the roadmap step 2 mechanism is
now effective end to end (PSO gate + shader alpha), on the D3D12 path
verified locally.

Visual artifacts (before / after / change-map, stacked):

- [`assets/k41-round4-a2c/k41r4-tree-stack.png`](assets/k41-round4-a2c/k41r4-tree-stack.png)
  (broadleaf-mature crown, 3x nearest zoom)
- [`assets/k41-round4-a2c/k41r4-shrub-stack.png`](assets/k41-round4-a2c/k41r4-shrub-stack.png)
  (shrub-rounded, 3x nearest zoom)
- Full 1016x760 windowed captures are kept in the job directory
  `screenshots/` (untracked by design, same convention as rounds 1-3);
  the machine-readable values behind both tables are committed:
  [`assets/k41-round4-a2c/k41r4-metrics-tight.json`](assets/k41-round4-a2c/k41r4-metrics-tight.json)
  and
  [`assets/k41-round4-a2c/k41r4-metrics-shrub.json`](assets/k41-round4-a2c/k41r4-metrics-shrub.json)
  (regenerable with one command from the committed script).

## Non-regression evidence

- Splash scene (no vegetation in view) rendered with the permutation:
  **0 of 346,775 canvas pixels differ** (max per-pixel luma-channel delta
  0) - fully opaque materials are pixel-identical under A2C, as expected
  from `alpha = 1` giving full coverage.
- Runtime shader selection proof: the before build logs
  `Read file 'Shaders/HLSL/pbr.frag.cso', 13612 bytes`; the after build logs
  `Read file 'Shaders/HLSL/pbr_a2c.frag.cso', 13428 bytes`; removing
  `pbr_a2c.frag.cso` from an after build stops the viewer from producing a
  capture (missing-bytecode root signature error), confirming the PBR
  pipeline loads the permutation.
- `ctest -L fast` on this revision: 81/82 pass. `TEST_OgexParserTest` fails
  identically from an unmodified checkout of this machine's repository
  ("invalid index array must fail parsing"), i.e. pre-existing and in a file
  domain this PR does not touch; not masked here.
- Cross-platform: not verified locally (this machine has no Metal, and the
  AMD driver falls back for native Vulkan). The full CircleCI scope for this
  revision is the verification gate; the permutation compiles through the
  same glslang/DXC/SPIRV-Cross toolchain locally on all shared outputs.

## Known limits and follow-ups (roadmap step 2 remaining)

- The flower-petal atlases store fully binary alpha (0 intermediate texels),
  so their A2C softening comes only from bilinear/mip filtering; silhouette
  AA during atlas generation (P3 asset work) would unlock the full benefit.
  The leaf atlas keeps only ~5% intermediate-alpha texels along the rim.
- Shadow-map casters stay depth-only solid cards (roadmap step 4
  approximation, unchanged here).
- Metal leaf-card drawing (second submesh) is tracked by PR #133; this
  revision does not interact with it. The roadmap document's step-2 wording
  update is intentionally deferred to #133's file domain.
- A2C is intentionally not attempted when `msaaSamples == 1`; the classic
  alpha-test permutation remains bound in that configuration.
