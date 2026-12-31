# K-49 — shared tone map and exposure (design)

Status: design reviewed at the content level (2026-12-31) and open for user final review; no code
in this change. Rulings from that pass are recorded in §7. Purpose: settle one tone curve and one
exposure value for the whole renderer, because every HDR brightness claim in the
open work (K-40 sky/interior conclusions, K-44 §9 overbright analysis, K-45's
`K45.0b`, K-39 P3 water shading) is currently unmeasurable while two curves
disagree. K-44 tracked this as evidence item **E10**; this document is where the
"who owns E10" question that K-44 §12-3 and K-45 left open gets answered — §7
ruling 2 settles it as K-49's.

## 1. What the code does today

Definitions, both in `Asset/Shaders/HLSL/functions.h.hlsl:202-211`:

```hlsl
float3 reinhard_tone_mapping(float3 color)  { return color / (color + 1.0f.xxx); }
float3 exposure_tone_mapping(float3 color)  { const float exposure = 1.0f;
                                              return 1.0f.xxx - exp(-color * exposure); }
```

Call sites — the renderer splits four ways, none of them reads an engine value:

| site | curve | note |
| --- | --- | --- |
| `Asset/Shaders/HLSL/pbr.frag.hlsl:156` | Reinhard | PBR geometry (`ambient + Lo`) |
| `Asset/Shaders/HLSL/skybox.frag.hlsl:19` | exponential | direct sky |
| `Asset/Shaders/HLSL/basic.frag.hlsl:133` | exponential | unlit/basic materials (Reinhard line kept commented at `:132`) |
| `Asset/Effects/BasicLit.mgefx:151` | exponential | material-graph variant of the same shader |

Supporting facts, checked rather than assumed:

- There is **no engine-side exposure at all**: no `exposure` symbol anywhere in
  `Framework`, `RHI` or `Viewer`. The only exposure is the `const float exposure = 1.0f`
  inside the function above, so it cannot be set, animated, or matched to a reference.
- There is **no post-process sub-pass**: `Framework/DrawSubPass/` contains
  `GeometrySubPass`, `SkyBoxSubPass`, `GuiSubPass`, `DebugOverlaySubPass` only.
  Tone mapping and gamma therefore happen per fragment, inside each pass.
- The frame colour target is **LDR RGBA8** (`Framework/Manager/GraphicsManager.cpp:144,173`,
  and the Vulkan render target path at `RHI/Vulkan/VulkanGraphicsRendering.cpp:65`), so any
  linear HDR buffer that a post pass would need does not exist yet.
- Radiance `.hdr` files carry an `EXPOSURE=` header (present as `EXPOSURE=1` in the
  shipped `Asset/Textures/hdr/*.hdr` faces) and `Framework/Parser/HDR.hpp` **ignores it**.
  The sky is authored with a metadata knob the engine never reads.

## 2. How far apart the two curves are

Pre-tonemap value `c`, both curves, then each pushed through the existing
`gamma_correction` (`pow(1/2.2)`) and expressed in 8-bit levels:

| linear `c` | Reinhard | exponential | Δ after gamma | Δ in RGBA8 levels |
| --- | --- | --- | --- | --- |
| 0.05 | 0.0476 | 0.0488 | 0.0027 | 0.7 |
| 0.10 | 0.0909 | 0.0952 | 0.0071 | 1.8 |
| 0.20 | 0.1667 | 0.1813 | 0.0172 | 4.4 |
| 0.50 | 0.3333 | 0.3935 | 0.0475 | 12.1 |
| 1.00 | 0.5000 | 0.6321 | 0.0821 | 20.9 |
| 2.00 | 0.6667 | 0.8647 | 0.1044 | 26.6 |
| 4.00 | 0.8000 | 0.9817 | 0.0881 | 22.5 |
| 10.0 | 0.9091 | 1.0000 | 0.0424 | 10.8 |

The project's own visual-parity tolerance for a rendered sky direction is **1.5 RGBA8
levels** (`docs/verification/33e9ecbff70d8637da95bf6ef1bd3d586a1c14bb.md`, six-direction
face/orientation/exposure checks). The two curves disagree by **8× to 18× that tolerance**
through the mid- and high-range, and they agree only in deep shadow.

Three concrete consequences:

1. A sky pixel and a PBR pixel of identical radiance do not match, so the horizon and any
   geometry silhouetted against sky carry a brightness step that no lighting change can remove.
2. The same authored radiance reaches the screen twice by different routes — directly through
   `skybox.frag`, and again through `pbr.frag`'s IBL specular term (`skybox.SampleLevel(...)`
   at `pbr.frag.hlsl:142-144`, consumed at `:148`) then Reinhard at `:156`. A reflection of
   the sky is therefore *darker* than the sky it reflects. This is exactly the mechanism K-44
   §9 lists for "overbright hidden by Reinhard compression at one exposure and revealed at
   another".
3. Any assertion of the form "interior is N× dimmer than sky" (K-45's lux-band criterion) or
   "this bake is not overbright" (K-40 §③) is curve-dependent, so it is not a measurement
   until one curve is shared. K-45 already blocks `K45.0b` on this.

## 3. Options

### A. One shared curve + one per-frame exposure, still per fragment — recommended first step

Replace both functions with a single `tonemap(float3 color, float exposure)` in
`functions.h.hlsl` and call it from all four sites. No new render target, no new sub-pass,
no budget exposure (K-48 D-A/D-B/D-C untouched). Two sub-choices, and the choice should be made
by measurement, not taste:

- **A1 extended Reinhard with a white point** — `c(1 + c/w²)/(1 + c)`. Keeps the current PBR
  look (PBR is the majority of the image), brightens sky/basic toward it, and stays monotonic
  with no new constants beyond `w`.
- **A2 exponential with real exposure** — keeps the current sky/basic look and darkens PBR.

A1 is predicted to be the smaller visual diff against existing CI screenshots, because PBR covers
more pixels than sky — a prediction only, so §5 measures both and §7 records that the choice is
made from that data rather than from this recommendation.

### B. Move tone map and gamma into a single post pass — correct target, not now

Render linear into an HDR (RGBA16F) offscreen target, then one full-screen pass applies
exposure → tone map → gamma once. This is what makes auto-exposure, per-material emission
budgets, K-39 P3 water shading and K-50 runtime materials tractable later.

Why it is not the first slice: it needs an HDR frame target (item 3 of §1), an MSAA-resolve
interaction (`GraphicsManager.cpp:173`, `D3d12RHI::EndFrame` resolve), one new sub-pass, and
K-48 budget treatment for the extra attachment. It also collides with the deferred/visibility
route decisions in K-33/K-43, where the G-buffer layout is still moving. Do B after that route
settles; A is compatible with B afterwards because the shared function moves verbatim into the
post pass.

### C. Keep both curves and expose a selector — rejected

A `toneMapCurve` switch in the constant buffer would institutionalize E10 rather than fix it:
the disagreement between two passes remains, and every downstream claim still needs a curve
name in addition to an exposure value. Only worth revisiting if a measured A1/A2 result shows
neither is acceptable.

## 4. Plumbing for A

| change | site | note |
| --- | --- | --- |
| `float exposure;` in `PerFrameConstants` | `Framework/Common/cbuffer.h:67-77` | struct is currently 172 bytes and its size is asserted/strided in three backends — see the ABI note below |
| populate it | `Framework/Manager/GraphicsManager.cpp` (`BeginFrame`/`UpdateConstants`), value from `GfxConfiguration` with a scene-level override | default `1.0f` so nothing changes before the curve switch |
| upload paths | `RHI/D3d/D3d12GraphicsManager.cpp:916-921`, `RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:913-924` (+ block-size assert at `:837`), `RHI/Vulkan/VulkanGraphicsRendering.cpp:468,481`, `RHI/Metal/Metal2RHI.mm:968-970` | all four copy `sizeof(PerFrameConstants)` verbatim, so the field must be added once and each backend re-verified, not assumed |
| shader call sites | the four rows of §1 | one shared function, no per-pass variants left behind |
| scene override | same object that will carry the K-39 P0 `WaterDescriptor` | P0 already defines smoothly varying *sea exposure*; that descriptor is the first author-side consumer of the value this card creates, so the two must not invent separate knobs |

**ABI caution.** `PerFrameConstants` layout is pinned in three places — the OpenGL path asserts
the uniform block size is at least `sizeof(PerFrameConstants)`
(`RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:837`), the Vulkan path derives an upload stride
from it (`RHI/Vulkan/VulkanGraphicsRendering.cpp:468`), and the shader ABI tooling/tests
(`Test/RHI/Vulkan/ShaderAbi.cmake`, `Test/RHI/Vulkan/VulkanShaderTest.cpp`,
`Test/RHI/D3d12RHITest.cpp`) consume the same block. Adding a field is therefore not free: it
must be verified on all enabled platforms in CI, not locally.

## 5. Verification (measurement, not screenshot opinion)

1. **Numeric parity harness (new, `ctest -L fast` where possible).** A CPU reference
   implementation of the chosen curve, tested for monotonicity over `c ∈ [0, 1024]`,
   `tonemap(0)=0`, no band inversion, and the documented exposure behaviour
   (`tonemap(c, 2·e)` brightens, never clips to a constant). This is the only part that can be
   fully checked headless.
2. **The E10 discriminator (GPU).** One scene, fixed camera, one authored radiance value `L`
   reaching the screen by both routes: directly as sky, and as a perfect mirror reflection in a
   PBR quad. Assert `|Δ| ≤ 2` RGBA8 levels after unification (against today's predicted ~21-27,
   see §2). Run at `exposure ∈ {0.5, 1, 2}` and check the three pairs move monotonically
   together — this is what makes "exposure is shared" a tested statement instead of a claim.
3. **Reuse the existing method.** The six-sky-direction check (face selection, orientation,
   exposure/gamma within 1.5 RGBA8 levels, black-environment control) already exists in the
   Vulkan graphics test suite; extend it rather than inventing a second comparison style.
4. **Cross-backend and baselines.** Full-scope CI on Windows, Linux and macOS with shader
   changes is the gate. Screenshots must be diffed against the current master baselines; the
   expected result is a *uniform* shift explained by the curve choice, and any new baseline has
   to be recorded with the exposure used. A vision-model side-by-side check (the qianwen-vision
   route used for earlier acceptance) is acceptable as a secondary qualitative pass only.
5. **No silent look change.** If A1/A2 measurement shows the chosen curve moves existing
   approved scenes beyond the accepted band, that is a decision for the user, not a detail to
   absorb in the implementation.

## 6. Slices

| slice | content | evidence | depends on |
| --- | --- | --- | --- |
| S1 | `exposure` in `PerFrameConstants` (default 1.0) + shared `tonemap()` wrapper that keeps each site's current curve selected through an explicit parameter | ABI green on 3 platforms; §5.1 numeric tests; screenshots bit-comparable to master | nothing |
| S2 | all four sites switched to a single curve, **A1 or A2 chosen from the S1 measurements** | §5.2 parity numbers for *both* candidates plus the current-state baseline; baseline note per revision | S1 measured data; the curve is then locked at S2 kickoff |
| S3 | scene-level exposure value consumed through the K-39 P0 `WaterDescriptor` sea-exposure field | K-40 §①③ conclusions re-verified under a known exposure | S2 + K-39 P0 |

S1 is deliberately behaviour-preserving so the risky part (the curve switch) lands alone.

## 7. Rulings recorded (2026-12-31, review pass)

1. **The S2 curve is not decided here and not decided now.** S1 exists precisely to produce the
   comparable baseline; picking A1 or A2 before that would be using a recommendation as a
   conclusion. S2 must arrive with the measured numbers for both candidates under §5.2 and the
   curve is locked at S2 kickoff.
2. **E10 ownership is K-49's** (governance call). K-45's `K45.0b` and K-40's HDR items become
   consumers of this card instead of carrying their own prerequisite rows.
3. **A Viewer exposure control is out of scope for this card.** The value stays scene-level only;
   interactive control belongs to the viewer-experience line as its own card. This document must
   not grow the feature surface while it is a design card.
4. **`EXPOSURE=` in Radiance headers stays unread for now.** The author-side source of truth is the
   scene/config value; honouring file metadata would create a second one, so it needs its own
   ruling after §5 has numbers. Until then the risk is only recorded, in §8.

## 8. Known limitations and follow-ups

- No HDR render target and no post pass until B; tone map and gamma stay per-fragment, so any
  future bloom/auto-exposure work still needs B first.
- No auto-exposure or histogram; the value is static per scene until S3 adds a scene-level override.
- No per-material tone-map override; emission-heavy materials will still need B.
- `EXPOSURE=` in Radiance headers remains unread. Two candidate truth sources (file metadata vs
  scene value) therefore coexist in authored content today, and nothing resolves the conflict;
  a later ruling has to pick one rather than layer a second read path on top.
- No interactive exposure control by design (ruling 3), so any user-facing adjustment needs the
  viewer-experience line to take it.
- K-40's earlier HDR/over-bright conclusions predate this card and must be re-read as
  curve-dependent until S2 lands; K-44 §9's overbright mechanisms are not falsified by this
  document, only made measurable.
