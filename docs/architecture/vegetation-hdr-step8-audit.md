# K-41 step 8 (HDR vegetation shading) — dependency audit

## Status

Audit of roadmap step 8, "HDR rendering (GPU Gems 3 section 4.5)" from the
[procedural vegetation roadmap](vegetation-procedural-generation.md),
performed in K-41 quality round 5 (2026-12-26). Verdict: **step 8 is a
prerequisite-gated item; it has no landable vegetation-only code step at
this revision.** The vegetation side is already HDR-ready at the shading
level; the missing pieces are engine-wide and belong to the renderer
roadmap owners named below.

## What step 8 requires

The roadmap item asks vegetation shading to render into an HDR pipeline:
linear radiance held in a floating-point render target, one shared
exposure/tone-map stage applied after composition, and display transform
applied once (GPU Gems 3 section 4.5). The round-5 dispatch rule is
explicit: tone-map unification is a K-49/D45 prerequisite; touching global
curves is annotation-only, not self-change.

## Current pipeline state (evidence at `20fb24d5`)

1. **No HDR color render target is creatable.** Color and MSAA targets are
   created through `GenerateTexture` (`Framework/Manager/GraphicsManager.cpp:147,158`),
   which currently accepts only `RGBA8` and `D32` formats — Vulkan throws on
   other formats, D3D12 asserts, and `createFramebuffers()` hard-codes
   `PIXEL_FORMAT::RGBA8` (`Framework/Manager/GraphicsManager.cpp:144`). This
   is gap 1 ("No HDR color render target is creatable") of the
   [window interior runtime plan](window-interior-runtime-plan.md), with
   closure tracked there as K45.1. Vegetation therefore has no surface to
   write linear radiance into even if the shader changed.
2. **Tone mapping is applied per fragment shader, and the shaders
   disagree** (K-44 finding E10,
   [window interior mapping research](window-interior-mapping-research.md)):
   `Asset/Shaders/HLSL/pbr.frag.hlsl` ends with `reinhard_tone_mapping`
   then gamma, `skybox.frag.hlsl` uses `exposure_tone_mapping`,
   `basic.frag.hlsl` uses `exposure_tone_mapping`. There is no shared
   exposure value and no post pass. K-45 lists the shared tone-map
   resolution as its own prerequisite (K45.0b) and the roadmap assigns
   tone-map unification to **K-49/D45**.
3. **The K-40 effort covers the sky, not the scene target.**
   `feat/k40-hdr-skybox` (head `7773aad0` as of 2026-12-26) produces baked
   HDR sky/IBL content; it does not introduce an HDR main color target or
   a shared curve, so it cannot carry vegetation step 8 by itself.

## Vegetation readiness (what is already true after rounds R1-R5)

- `pbr.frag` computes physically-scaled linear radiance (`ambient + Lo`
  unbounded before the tone-map line); removing the two tail lines
  (`reinhard_tone_mapping`, `gamma_correction`) is the entire vegetation
  shader change once an HDR target + shared post pass exist. The R5 step 6
  cascaded sun shadows are tone-map agnostic (depth only) and need no
  rework.
- Alpha-to-coverage edges (step 2) and leaf self-shadowing (step 4) are
  format-independent and carry over unchanged to float targets.
- Authoring note: vegetation atlases are inverse-gamma-corrected in the
  shader (`inverse_gamma_correction`), which already places albedo in
  linear space — consistent with an HDR pipeline.

## Blocked-on

| Need | Owner card | Note |
|---|---|---|
| Shared tone-map + exposure point (one curve, one place) | K-49 / D45 prerequisite | E10 precedent; K-44 recommends fixing this before any HDR claim |
| HDR color render target on all four backends | K-45.1 (window interior plan) / engine resource work; interacts with descriptor budgets under K-48 | step 6 deliberately added no SRV/heap pressure, so it neither helps nor blocks this |
| HDR sky/IBL content and upload pattern | K-40 (`feat/k40-hdr-skybox`) | integration point for environment radiance once scene targets are HDR |
| Vegetation hook (delete tail tone-map/gamma from `pbr.frag` behind the shared post pass) | follow-up inside this vegetation card | ~2 lines, only meaningful after the two rows above land |

## Decision

Per the K-41 round-5 contract ("任一阶段判定需 K-48/K-49 先行 → 回停点 +
理由，不硬闯"): step 8 stops here with this audit as the deliverable. No
global tone curve, render-target creation, or shared-post-pass change was
made from the vegetation line. When the prerequisite cards land, the
vegetation hook is a two-line shader change plus a verification capture,
and roadmap step 8 can then be checked off in the design doc (that file
edit is intentionally deferred: it currently sits in the reserved file
domain of the in-review K-41 round-4 PR #133).
