# K-44 — Window interior mapping: offline route evaluation (research)

Status: **research document only**. No production code, shader, asset, build or CI
configuration is changed by this file. Every statement about the engine below is a
read-only observation with a `path:line` reference to `origin/master` at
`7bf03d3` (the base of this branch), plus the two in-flight branches named in the
text. Tracking card: **K-44** (GEFS roadmap, user-approved 2026-12-25). Sibling
card: **K-45** = *runtime* interior capture; K-44 deliberately stops at the
offline/authored boundary and defines the hand-off surface in §10.

The eight scope items of the card are evaluated one per section (§2–§9). Each
section has the same five blocks: **problem**, **candidates (≥2)**, **GEFS
adaptation cost**, **recommendation**, **risks**. §1 collects the engine facts the
cost estimates rest on, §10 is the K-45 interface, §11 the K-40 reuse points, §12
the one-line verdict table, §13 the references.

---

## 1. Engine baseline that constrains every option

| # | Fact | Evidence |
|---|---|---|
| E1 | One shared HLSL source tree feeds four backends: `HLSL → SPIR-V` (glslang), `SPIR-V → desktop GLSL 420` and `SPIR-V → MSL` (SPIRV-Cross), plus `dxc` for D3D12 CSOs. A new shader stage must be added to *both* lists. | `cmake/VulkanShaders.cmake:1-19`, `Asset/Shaders/CMakeLists.txt:38-66`, `Asset/Shaders/CMakeLists.txt:105` |
| E2 | glslang shifts bindings: `--shift-texture-binding 32 --shift-sampler-binding 64 --shift-UBO-binding 0`; target env `vulkan1.1`. | `cmake/VulkanShaders.cmake:12-16` |
| E3 | The SRV budget is fixed at **12 slots** (`t0…t11`) and the D3D12 root signature hard-codes `SRV(t0, numDescriptors = 12)`; samplers `s0` (+`s1` on Vulkan only) with `numDescriptors = 8`. | `Framework/Common/cbuffer.h:242-264`, `Framework/Common/cbuffer.h:269-279` |
| E4 | Per-draw constants are D3D12 **root constants**, `num32BitConstants = 17`, and `PerBatchConstants` already occupies exactly 17 floats (`modelMatrix` 16 + `vegetationWindMode` 1). There is no room for one more per-draw scalar without changing the root signature and all four backends. | `Framework/Common/cbuffer.h:269-279`, `Framework/Common/cbuffer.h:78-85` |
| E5 | Material texture set is a fixed 6-channel struct (`diffuse/normal/metallic/roughness/ao/height`); `metallicMap.rgb` is consumed as (metallic, roughness, ambientOcc) in the PBR shader. | `Framework/Common/cbuffer.h:221-228`, `Asset/Shaders/HLSL/pbr.frag.hlsl:19-31`, `:114` |
| E6 | The environment is a **`TextureCubeArray` with 2 slices** at `t10`: slice 0 = visible skybox (mip 0) plus the irradiance faces uploaded as mip 1, slice 1 = prefiltered radiance mip chain. PBR samples slice 0 at LOD 1 for diffuse irradiance and slice 1 at `rough * 9` for specular. | `RHI/D3d/D3d12GraphicsManager.cpp:639-670`, `Asset/Shaders/HLSL/pbr.frag.hlsl:121-146`, `Framework/SceneGraph/SceneObjectSkyBox.hpp:21-77`, `:116` |
| E7 | `SceneObjectSkyBox::SetName` writes **18** file names (6 skybox + 6 irradiance + 6 radiance) from one prefix; the irradiance faces are required to be exactly half the skybox resolution, because they are uploaded into slice 0 / mip 1. | `Framework/SceneGraph/SceneObjectSkyBox.hpp:44-60`, `RHI/D3d/D3d12GraphicsManager.cpp:645-655` |
| E8 | The WebAssembly target has **no cube-map type**: `skybox` and `cubeShadowMap` become `Texture2DArray` and every direction lookup goes through a hand-written face selector, including the WebGL-safe `convert_xyz_to_cube_uv`. | `Framework/Common/cbuffer.h:251-257`, `Asset/Shaders/HLSL/skybox.frag.hlsl:9-15`, `Asset/Shaders/HLSL/cubemaparray.frag.hlsl:6-16`, `Asset/Shaders/HLSL/functions.h.hlsl:397` |
| E9 | Runtime mipmap generation (`generate_mips.comp`) is compiled **for D3D12 only** and is loaded lazily from `Shaders/HLSL/generate_mips.comp.cso` inside `CreateTexture`. Vulkan/OpenGL/Metal/WASM get no equivalent. | `Asset/Shaders/CMakeLists.txt:105`, `RHI/D3d/D3d12GraphicsManager.cpp:1323-1358` |
| E10 | Tone mapping and gamma are applied **per fragment shader**, and the two shaders disagree: `pbr.frag` uses Reinhard, `skybox.frag` uses the exponential "exposure" curve. There is no HDR post pass and no shared exposure value. | `Asset/Shaders/HLSL/pbr.frag.hlsl:152-157`, `Asset/Shaders/HLSL/skybox.frag.hlsl:17-22`, `Asset/Shaders/HLSL/functions.h.hlsl:202-211` |
| E11 | Wide-gamut storage exists in the RHI layer: `R16G16B16A16_FLOAT` is a declared render-target format, the Vulkan backbuffer path can select `eR16G16B16A16Sfloat`, and BC6H is known to the DDS/PVR readers. | `Framework/RenderGraph/RenderPipeline/TextureFormat.hpp:15-18`, `RHI/Vulkan/VulkanGraphicsRendering.cpp:163`, `Framework/Parser/DDS.hpp:24`, `:108-110`, `Framework/Parser/PVR.hpp:30` |
| E12 | Forward lighting is a per-pixel loop over `MAX_LIGHTS = 100` lights with 288-byte `Light` records, plus shadow taps inside the loop. | `Framework/Common/cbuffer.h:16`, `:49-66`, `:87-89`, `Asset/Shaders/HLSL/pbr.frag.hlsl:56-108` |
| E13 | A parallax function already exists but is **dead code**: `ParallaxMapping()` is written in the shared header, `heightMap` is bound at `t5`, and the call in `pbr.frag` is commented out. Tangent-space view (`camPos_tangent`) and `TBN` are already interpolated. | `Asset/Shaders/HLSL/functions.h.hlsl:331-370`, `Framework/Common/cbuffer.h:247`, `Asset/Shaders/HLSL/pbr.frag.hlsl:6-10`, `Asset/Shaders/HLSL/vsoutput.h.hlsl:13-24` |
| E14 | Alpha cutout via `discard` is already in the opaque PBR path (leaf atlases). Any interior feature that also branches/discards interacts with it. | `Asset/Shaders/HLSL/pbr.frag.hlsl:17-19` |
| E15 | The procedural-city pipeline is the actual consumer of window interiors today: real interior geometry, real furniture, four baked Cycles atlases (`window`, `sky_bounce`, `fixture_bounce`, `sun_bounce`), half/quarter lightmap levels, and a signed door-window delta patch. | `scripts/city_building/lightmap.py:1-15`, `docs/architecture/procedural-city-building.md:1363-1372`, `:1408-1432` |
| E16 | Glazing is already modelled as a *thin* approximation: tint/roughness/grazing opacity, back-to-front blend with depth test and no depth write on D3D12 only, a fixed 78 % retention of direct sun through a pane; other backends keep opaque tinted glazing. | `docs/architecture/procedural-city-building.md:1336-1346`, `scripts/city_building/appearance.py:40-47` |
| E17 | Distant views through a window may legitimately show **no interior at all**, because the floor can be unloaded outside the 2.5 m streaming radius. | `docs/architecture/procedural-city-building.md:120-124` |
| E18 | The repo's own stated probe policy for dynamic indirect light: prefer diffuse irradiance probes over a specular reflection cubemap, interpolate inside the receiver's room, admit cross-room light only through visible apertures, and reject probes behind walls independently of the box-projected lookup. | `docs/architecture/procedural-city-building.md:1408-1416` |
| E19 | Octahedral vector packing is **not** in master, but exists on the in-flight deferred branch as a matched pair, duplicated across two files: `PackOctahedral` in `gbuffer.frag.hlsl:18-28` and `UnpackOctahedral` in `deferredlight.frag.hlsl:22` (`feat/k33-deferred`, PR #132). | verified with `git grep Octahedral feat/k33-deferred` |
| E20 | Pipeline states are registered by name from one central table (`"PBR"`, `"SkyBox"`, `"PBR BRDF CS"`, …), so a new interior pass is a registration + per-backend binding change, not a new mechanism. | `Framework/Manager/PipelineStateManager.cpp:13-33`, `:82-100` |
| E21 | The Viewer already renders debug face/mip views of the skybox cube array and an irradiance table through `CreateTextureView`, which is the natural inspection tool for an interior set. | `Framework/DrawSubPass/GuiSubPass.cpp:516-560`, `:588-592` |
| E22 | Headless coverage exists for skybox face selection, tone mapping and vertical orientation across backends (`VulkanGraphicsTest`), and `ctest -L fast` is the headless gate. | `Test/RHI/Vulkan/VulkanGraphicsTest.cpp:600-665`, `AGENTS.md` (verification section) |

Three consequences worth stating up front:

1. **The binding budget, not the algorithm, is the expensive part.** Every option
   below that needs a new texture (E3) or a new per-draw parameter (E4) costs four
   backends plus the root signature/descriptor layouts, before a single line of
   shading math is written.
2. **The city pipeline already solved interior lighting offline** (E15/E16). K-44
   is therefore *not* a green field: the interesting question is which parts of
   interior mapping replace the existing baked route and which parts must reuse it.
3. **Interior mapping must degrade**, because of E8 (no cube maps on WASM), E9 (no
   runtime mips outside D3D12) and E17 (interiors legitimately absent at distance).
   A route that cannot be switched off per material or per platform is not usable.

---

## 2. Item ① — octahedral encoding

**Problem.** An interior route needs unit directions in three places: normals of
the fake room surfaces (for lighting and for the glass reflection blend), the
direction→texel parameterisation of any 2D-stored environment map, and (later) the
per-texel "which wall did I hit" tag. Storage is the question: 8-bit per component,
two components, or one 2D lookup.

**Candidates.**

- **A. Six-face cube map, hardware sampling** (what `t10` does today, E6). No
  encode/decode anywhere; the sampler resolves the major axis, and — the part that
  is easy to forget — bilinear filtering across a face border is handled by
  hardware seam correction. The cost is storage: six face-squares where oct needs one
  double-resolution square (about a third more texels at matched resolution), plus a
  real cube type on every platform.
- **B. Octahedral ("oct") mapping into a `Texture2D`.** A unit vector is projected
  onto the L1 sphere and unfolded into the unit square. Cigolle et al. survey the
  alternatives and call oct "the best overall method: fast to encode and decode, and
  a near-uniform mapping", with quantified error per bit depth and a `hemi-oct`
  variant that beats both plain oct and xy-only encoding over the hemisphere
  [REF-1]. It also *is* the encoding the deferred branch already chose for G1
  normals (E19).
- **C. Lat-long / spherical.** Half the texels of a cube map and a trivial decode,
  but severe pole compression and a seam at ±π that breaks filtering; Cigolle et
  al. rank it worse than oct for equal bits except for decode speed [REF-1].
- **D. `hemi-oct`** for the two hemisphere-restricted cases: an interior ray entering
  through a window can only ever hit the far half of the room box, so a hemisphere
  parameterisation is legitimate there and buys real bits at 8-bit storage.

**GEFS adaptation cost.** Low, and asymmetric:

- B/C/D need a pair of shared functions. `PackOctahedral`/`UnpackOctahedral` exist
  only inside the two K-33 fragment shaders (E19); the third consumer is exactly
  the case that argues for hoisting them into `Asset/Shaders/HLSL/functions.h.hlsl`
  next to `convert_xyz_to_cube_uv` (`functions.h.hlsl:397`). That is a move of ~20
  lines plus two call-site edits — a K-46-sized change, not a K-44 one.
- Adding an oct-encoded *vector attribute* (rather than texture) touches the
  `a2v`/`pbr_vert_output` layout (`cbuffer.h:133-160`, `vsoutput.h.hlsl:13-24`),
  the Vulkan vertex-attribute numbering (`RHI/Vulkan/VulkanPipelineStateManager.cpp:270`)
  and the per-backend input layouts: medium cost, four backends.
- Using oct as an *environment* store means giving up the `TextureCubeArray`
  already wired end-to-end (E6), and giving up hardware seam filtering; on the WASM
  path it would instead *remove* a special case (E8 already converts directions to
  2D UVs by hand).

**Recommendation.** Two answers, deliberately split:

1. **For normals: adopt oct**, and adopt it by reusing K-33's exact pair rather than
   writing a third one. Single convention, one shared header, and the G-buffer and
   the interior route then agree bit-for-bit, which matters when K-43/K-33 shading
   has to reproduce forward results.
2. **For interior radiance/lookups: keep cube / cube-array**, i.e. stay on the E6
   mechanism. The reason is specific to interiors: a fake room is *seen at grazing
   angles through a pane*, so face-border filtering quality dominates over the
   storage the mechanism would save (about a third at matched texel count, per the
   comparison above), and the cube-array slice is the natural unit of
   "one room variant". Record oct-as-environment-map as a later memory lever, not a
   foundation.

**Risks.** Two implementations of the same encoding diverge (the branch already
carries it twice, E19) — any K-46 work must delete the duplicates, not add a third.
Oct is discontinuous along the diagonal band: at 8 bits the worst-case angular error
is the number to quote in a review, not the average. A decode that returns a
non-normalised vector will silently change specular energy; K-33's decode normalises
and the shared helper must keep doing so. Finally, `hemi-oct` is a different mapping
from full oct; mixing them under one function name would be a defect factory.

---

## 3. Item ② — five-face-to-2D atlas layout and sampling

**Problem.** An interior box viewed through a window never shows the face nearest
the camera — the ray enters there. van Dongen's formulation is that of the six box
faces, "a ray that enters through the glass can only leave through 3: the side wall
it heads toward, the floor or the ceiling, and the back wall", so a *per-ray*
candidate set is three faces and a *per-window* storage set is at most five
[REF-2][REF-3]. The item asks: do we exploit that by packing room faces into a 2D
atlas, and how do we sample such an atlas correctly?

**Candidates.**

- **A. One cube-array slice per room variant.** `TextureCubeArray`, slice index
  selected by material/instance. Zero new sampling code (E6/E8 patterns exist),
  hardware seam filtering, 1/6 of storage wasted, and the mip chain per slice is
  exactly the radiance convention PBR already uses (`rough * 9`, E6).
- **B. Five-face 2D atlas (`Texture2DArray`, one layer per variant) with a manual
  face selector.** Saves the near face and works on WASM with no special case
  (E8). Costs: a direction→(layer, u, v, faceId) function, per-face clamping, and
  *no* hardware cross-face filtering — bilinear taps that straddle a face border
  read a different wall. That needs gutter padding, and mips must never average
  across a face boundary, which the runtime mipmap generator does not do (E9).
- **C. Semantic atlases instead of geometric faces: separate floor / ceiling /
  wall-U / wall-V textures.** This is what the source paper actually measured: four
  separate textures were *not slower* than one combined texture, because the extra
  ALU to pick a coordinate set costs more than the extra binds, and it lets artists
  author each surface independently [REF-2]. For GEFS, C is attractive because it
  maps onto `material_textures` (E5) as ordinary 2D textures with ordinary mips.
- **D. Cross/strip layout as an *authoring and transfer* format only** — the
  horizontal-cross convention that tooling already understands (`texassemble
  cube-from-hc`, `v-cross-fnz`) [REF-4], cooked into a cube array offline by
  `gefscook` rather than sampled at runtime.

**GEFS adaptation cost.**

| Option | Binding change (E3/E4) | Backend plumbing | Notes |
|---|---|---|---|
| A | none if it *replaces* the `skybox` slice count (2 → N), one new `t12` slot if it coexists | 4 backends × descriptor/root-signature edit for a new slot | Slice count is a texture property, not a constant, so N is free |
| B | as A | as A, plus a hand-written selector in the shared header and a cook-time gutter/mip policy | WASM gets simpler, D3D/VK/Metal get riskier |
| C | up to 4 new slots (t12…t15) — the 12-slot budget is exceeded | 4 backends, plus `material_textures` growth and every material definition | Real cost centre; also breaks the single-sampler convention |
| D | none at runtime | cook-side only (`Utility/MaterialBaker`, K-32 manifest) [REF-4] | Cheapest; needs a cook step and a documented layout |

Option C is where E3 bites: `numDescriptors = 12` in `MyRS1` and the
`--shift-texture-binding 32` block must both grow, and the same 12-slot assumption
is repeated in the Vulkan binding arrays (`RHI/Vulkan/VulkanGraphicsRendering.cpp:638`,
`RHI/Vulkan/VulkanGraphicsManager.cpp:109`), the OpenGL unit assignment
(`RHI/OpenGL/OpenGLGraphicsManagerCommonBase.cpp:901-909`) and the D3D12 descriptor
tables. That is the single most expensive structural change contemplated in this
document, and it is shared by everything (not just interiors), so it should be
scheduled deliberately rather than smuggled in with an interior pilot.

**Recommendation.** **A now, D as the authoring format, B and C as measured
follow-ups.**

- Ship the first interior pilot as **cube-array slices** — reuse of E6, hardware
  filtering, and one clean "interior set" object that K-45 can also write into.
- Author and store rooms as **cross-layout 2D images cooked to cube arrays** (D), so
  the wasted near face costs disk bytes, not VRAM, and so a K-32-style manifest can
  hash the source images.
- Keep **B** open as the answer to a *measured* VRAM problem (slice count × 6 faces ×
  RGBA16F gets large fast) and **C** as the answer to an art-pipeline problem
  (artists wanting per-surface atlases). Both require the E3 slot-growth decision
  first, so they are sequenced after it, not before.

**Risks.** Atlas seams are the classic failure: a 5-face atlas with a shared sampler
and no per-face clamp shows the neighbouring wall through the corner of every window.
Mip chains that average across faces produce visible "colour bleed" halos, and E9
means only D3D12 can generate mips at runtime — so B's mip policy must be authored
offline for three of four backends. The paper's corner warning also applies: keep
the exterior opaque exactly at building corners, or the fake interior wraps around
the corner [REF-2]. Finally, "five faces" is a *view-dependent* statement; a camera
inside the building (the Viewer walkthrough, E15) sees the near face, so a
five-face-only store must have a defined fallback when the viewer is indoors.

---

## 4. Item ③ — HDR interior and night lighting

**Problem.** A lit room behind a pane in daylight is a dynamic-range problem, not a
colour problem. In physical units, bright sunlight is ~100 000–120 000 lux, an
overcast sky at midday 1 000–2 000 lux, a ceiling lamp for a regular room 400–800
lumens, a bedroom 150–300 lux, and a city street at night ~30 lux [REF-5]. (Note the
units are not all the same quantity: lux is illuminance, lumens is flux; what matters
here is the order-of-magnitude gap.) On that reference scale a daylight exterior and
a lit interior sit three to four orders apart, while a night exterior and a lit
interior reverse the sign. Interior content has
to be authored and stored so that both ends survive, and so that whatever tone
mapping the engine has is applied once (E10).

**Candidates.**

- **A. LDR room textures (RGBA8/BC7) plus an `interiorGain` scalar.** Cheapest,
  matches how the lightmap atlases are stored today (PNG), and matches the D3D12
  BC-compression path (E9/E11). Loses the highlight rolloff: a lamp in an 8-bit
  texture cannot be brighter than white, so night windows look flat and the
  daylight/night switch is a plain cross-fade.
- **B. HDR interior set (RGBA16F, or BC6H on disk — E11).** Radiance-like mip chain,
  per-room emissive weight. Storage roughly doubles; needs a BC6H-capable cook and a
  format that all four backends can bind (E11 shows the pieces exist in the DDS/PVR
  readers and the RHI format tables).
- **C. Reuse the city baked atlases as the interior radiance source** (E15): the
  `window`/`sky_bounce`/`fixture_bounce`/`sun_bounce` layers already encode room
  lighting for real geometry, and half/quarter levels already exist. Zero new asset
  class; but the atlases are per-*receiver-surface* lightmaps in a shared UV2 chart,
  not per-*window* cube sets, so the addressing is different.
- **D. Runtime capture (K-45).** Out of scope here by construction, but it must be
  named as the intended destination format: whatever K-44 chooses has to be a format
  a runtime capture can also write.

**GEFS adaptation cost.** Medium, concentrated in the tone-mapping decision rather
than in storage:

- E10 is the blocker. `pbr.frag` Reinhard and `skybox.frag` exposure-curve are two
  different tonemap points; an interior sample entering before tonemap in `pbr.frag`
  (`:152-157`) will be crushed differently from the sky drawn by `skybox.frag`. An
  HDR interior route needs one shared curve and one shared exposure, which is a
  small but genuinely cross-cutting shader change.
- BC6H/R16F binds exist (E11), but the *upload* path in D3D12 keys compression
  handling on BC1–BC7 for runtime mip generation (`D3d12GraphicsManager.cpp:1331-1342`),
  so BC6H textures would silently skip the mipmap path; the interior set must be
  cooked with its mips.
- Night lighting needs no new light type if the per-room lit state is data on the
  interior set (see §7 and [REF-2]'s noise-driven "room is either lit or unlit"),
  which keeps E12 (100 forward lights, 288 bytes each) untouched. Adding real
  per-window lights would immediately exhaust that budget.

**Recommendation.** **B (HDR interior set) with D as the eventual producer, and C as
the fallback for city packages that already have bakes.** Concretely for K-45/K-46:

1. Store interior radiance as an RGBA16F cube-array set cooked offline with a full
   mip chain; BC6H on disk, following the E6 slice/mip conventions so the roughness
   LOD rule is identical to the skybox's.
2. Feed the interior term into the existing ambient block *before* tone mapping, and
   fix E10 first: one tonemap function, one exposure, used by both passes. This is
   the cheapest prerequisite in the whole document and it is a precondition for any
   HDR claim.
3. Express night as a per-room scalar on the interior set (lit/unlit × warm/cool),
   not as scene lights, and derive the per-window variation from a stable hash of the
   window id — the pattern both the paper and shipping interior-cubemap material
   systems use [REF-2][REF-6].

**Risks.** Double tone mapping and uncontrolled exposure (E10) will make the first
pilot look "wrong" for reasons unrelated to interior mapping — fix the tonemap before
judging the feature. LDR authoring that is later declared HDR is a documentation
hazard. BC6H on non-D3D12 backends is untested in this repo; E9 says the runtime mip
generator is D3D12-only, so a format that works on Windows can be broken on the
other three. Finally, matching the fake interior's brightness against a *real* loaded
interior (E15/E17) will produce visible pops at streaming boundaries unless one
route is authoritative per building (see §8).

---

## 5. Item ④ — parallax blinds

**Problem.** Blinds, shutters and louvers are the element that most obviously
fails to be a flat image: they must shift against the room behind them and occlude
part of it as the camera moves. This item is about *how much depth illusion to buy
per pixel*.

**Candidates.**

- **A. Height-map parallax / POM on a dedicated blind layer.** The general
  technique marches the view ray through a height field in tangent space; step count
  is the cost knob (8 steps for small relief, 32–64 for steep ledges, plus binary
  refinement), depth scale typically 0.02–0.2 in texture units, with a fade toward
  plain normal mapping when distance or mip level removes the signal
  [REF-7][REF-8]. GEFS already contains a layered-parallax implementation with an
  8–32 layer ramp (`functions.h.hlsl:331-370`) that nothing calls (E13).
- **B. A fixed-depth "blind card" inside the virtual room** — the same plane test the
  interior ray already performs, one extra intersection. This is exactly van
  Dongen's "furniture plane" [REF-2] and the "interior card layers at configurable
  virtual depths" of the shipping interior-cubemap material system [REF-6]. Cost is
  one plane test plus one sample.
- **C. Real thin geometry** for the handful of hero windows: the city generator
  already models window trim, frames and glazed leaves as geometry
  (`scripts/city_building/layout.py:313-330`, `scripts/city_building/appearance.py:46-47,80`),
  so C is an existing, art-reviewed route rather than a new one.
- **D. Fully analytic slats** — a procedural function of the room-space coordinate,
  no texture, occlusion by the slat period. Tempting (zero assets), but it needs a
  second ray-box-style march to look right and it will alias badly at distance.

**GEFS adaptation cost.**

- A is nearly free *to write* (E13: function exists, `heightMap` bound at `t5`,
  tangent view and TBN interpolated, `pbr.frag` is already tangent-space) and
  expensive *to run*: the march would sit inside the E12 light loop region of the
  same shader, on pixels that are already doing shadow taps, and the engine has no
  per-material quality tier to limit it (E4).
- B costs one extra branch and one extra sample in the interior function, plus two
  authored parameters (virtual depth, card alpha) — and those parameters have
  nowhere to live until E4 is resolved, so realistically they ride on the material
  definition (`.mymaterial`, `Asset/Materials/splash.mymaterial`) or on the interior
  set's own metadata.
- C costs only draw calls and triangle budget — the engine's instancing path exists
  (`a2v` instance rows, `cbuffer.h:133-142`).

**Recommendation.** **B as the default, C for hero storefronts, A behind a
documented distance/quality gate and only after E4.** A blind is a thin,
periodically-occluding object at a known shallow depth: a card at a virtual depth
gives the correct parallax-vs-room behaviour for one plane test, whereas POM spends a
per-pixel march to model something whose height field is a straight-line ramp. Keep
the existing `ParallaxMapping` code path reserved for *material* relief (brick,
panels), which is what its 8–32 layer ramp was written for, and re-enable it with
the fade-out advice of [REF-7], not for blinds.

**Risks.** Blinds are geometry-adjacent to the glass blend: on D3D12 the panes blend
back-to-front with depth test and *no depth write* (E16), so a card that wants to
occlude must be resolved inside the single interior evaluation, not as a second
transparent pass. `discard`-based cutout (E14) plus a march plus the light loop is
the worst possible instruction mix for coherent wave execution — measure before
committing to A. MSAA (`msaa_resolver.hlsl`, `sampleCount = msaaSamples`) makes thin
high-contrast slats shimmer; the repo's own leaf-shimmer precedent (the `SampleBias`
distance bias, `pbr.frag:25-28`) is the pattern to copy. And E17 means blinds on
unloadable interiors are pure cost with nothing behind them.

---

## 6. Item ⑤ — glass tint and refraction

**Problem.** The pane sits in front of the interior and does four things at once:
transmits with tint, reflects the exterior, blocks/attenuates the interior
visibility at grazing angles, and (optionally) displaces what is behind it. The
engine today does the first two-ish and explicitly not the fourth (E16).

**Candidates.**

- **A. Keep the thin approximation, add the interior as the transmitted layer.**
  Fresnel-weighted mix of (interior × tint) and (exterior reflection). Physically the
  right family: UE's Thin Translucent shading model exists precisely so that a
  material "display[s] white specular highlights and properly tint[s] the background
  in a single pass", with transmittance as the controllable term [REF-9]. Zero new
  buffers, zero ordering change.
- **B. Fresnel-weighted UV offset of the *interior* sample** (a fake refraction that
  never touches the screen): displace the room lookup along the perturbed tangent of
  the pane normal, scaled by `1 − cosθ`, i.e. the same qualitative behaviour UE
  describes for refraction being weak head-on and strong at glancing angles [REF-10].
  Cost: a few ALU and one re-sample. No new binding.
- **C. Screen-space refraction of the already-drawn scene** — what UE's translucent
  refraction actually does when the model requests it [REF-10]. In GEFS this needs a
  resolved colour texture bound as an SRV *during* the pass that draws the panes.
  That is E3 (a slot) plus a pass-ordering change (panes currently draw after opaque
  and after the sky on D3D12 only, E16), plus behaviour that cannot exist on WASM
  (E8) and is resolution-dependent on MSAA.
- **D. Two-pass true transmission** (a second render of the interior into its own
  buffer per pane). Correct, and obviously out of budget.

**GEFS adaptation cost.** A ≈ free (existing Fresnel helpers
`fresnelSchlickRoughness`, `functions.h.hlsl:230-234`, and the F0/roughness
plumbing in `pbr.frag:43-45,111-150`). B ≈ a handful of lines in one shared header.
C ≈ the E3 slot change plus a colour-resolve dependency and a fallback path — the
same structural cost that makes option C in §3 expensive, paid once and shared.

**Recommendation.** **A + B, with an explicit energy rule, and C deferred until a
resolved HDR colour target exists as a first-class engine feature.** B is worth
doing because refraction is the one cue that says "there is glass here and not a
hole in the wall", and because offsetting the interior sample (rather than the
screen) is the only version of "refraction" that is free of the missing
screen-access dependency. Note the honest scope limit, which the repo already states
for its own glazing: this is "a thin-glass approximation, not refracted views", and
"stacked transmission through multiple panes" is not modelled (E16). Interior
mapping does not change that statement; it only gives the approximation something to
look through to.

**Risks.** Double specular: the interior route adds a layer that can itself
contribute a highlight, while `pbr.frag` already computes a sky prefiltered
specular (E6) — the two must be partitioned by Fresnel, not summed. Per-backend
drift: only D3D12 has the translucent pane ordering today (E16), so a glass+interior
composite will look right on Windows and differently elsewhere unless the *opaque
tinted glazing* fallback is defined for the other three (it already is, for the
city). And a fake refraction offset that is not clamped produces interior geometry
leaking past the window frame; the mask (§3, E17) is the clamp.

---

## 7. Item ⑥ — window sunlight overlay

**Problem.** Direct sun through an aperture: a moving bright patch on the interior
floor/walls, plus the pane's own glare. This is the item where GEFS is *furthest*
ahead already, and where the risk of making things worse is highest.

**Candidates.**

- **A. Keep the offline bake authoritative** (E15). The `window` lightmap layer is
  literally "direct sky/window light", denoised per chart, with half/quarter mip
  levels, a tile-packed *signed delta* for the first shop door, and published
  accuracy numbers: mean floor luma 33.92 closed → 42.69 open against an independent
  open-door reference of 42.75, MAE falling 8.83 → 0.14 at 1024 px
  [REF-11 = `docs/architecture/procedural-city-building.md:1405-1440`]. Nothing in
  K-44 should displace that evidence.
- **B. Runtime projective cookie** (sun × window mask projected into the room). The
  `Light` record has no cookie/IES/gobo field (E12/`cbuffer.h:49-66`), no spot light
  in `functions.h.hlsl:120-200` samples a projection texture, and the sun is an
  *infinity* light taking a directional shadow map. B is therefore a data-structure
  change (Light grows), an upload change, and a shader change on four backends — the
  most expensive candidate in this section by a wide margin.
- **C. Volumetric light shafts** — the UE route (volumetric fog with a directional
  light, scattering distribution near 0 to see shafts from the side) [REF-12]. GEFS
  has no volumetric fog, no depth prepass for translucency, and no post chain (E10).
  C is a separate roadmap item, not an interior feature.
- **D. Analytic overlay on the interior sample**: when the interior ray lands on the
  back wall or floor, boost by a term keyed to `dot(sunDir, −windowNormal)` and to
  the hit position's distance from the aperture. Cheap, wrong-ish, but *view- and
  sun-reactive*, which the bake is not (E15: "atlases retain the exported door pose
  and bake-time sun angle").

**GEFS adaptation cost.** A = zero (exists). D = a few lines in the interior function
plus a per-building aperture descriptor; it must reuse the sun's existing
direction/intensity so that no new light slot is consumed (E12). B = Light struct
growth (288 B × 100 already, `cbuffer.h:49-66`), plus the E3/E4 slot decisions, plus
per-backend shadow/spot plumbing (e.g. `RHI/D3d/D3d12GraphicsManager.cpp:1305-1322`).
C = a new pass family.

**Recommendation.** **A as the authority for buildings that have bakes; D as the
runtime-reactive bridge for everything that does not (which is most of a city, and
all of the fake interiors); B and C explicitly out of scope for the interior line.**
The division of labour to write down for K-45/K-46 is: *real geometry interiors keep
baked window light; interior-mapped windows get D and never bake anything*. That
single rule is what keeps the two mechanisms from double-counting the sun.

**Risks.** Double lighting is the named risk and the repo already guards it — the
baked layers "exclude material albedo and do not duplicate runtime sun or fixture
direct light" (E15). Any overlay D added on top of an A-baked surface would break
that invariant, so D must be gated by "this receiver has no window bake". Staleness
is second: A is fixed to bake-time sun angle (E15), so a moving sun makes the patch
stop matching; if D animates the patch while A keeps a static one, the seam between
them is where users will look. Third, the mismatch scale changes: today a stale
window patch affects a hand-built storefront; interior mapping applies the same
patch to every window of every tower, so an error multiplies by ~10³ in screen
coverage — the auto-LOD behaviour of the ray-box approach ([REF-2]: cost is linear
in covered pixels, constant in building/window count) does *not* transfer to an
overlay that keeps a per-window sun term.

---

## 8. Item ⑦ — layered furniture

**Problem.** Furniture has to read as *inside* the room (occluding the back wall,
shifting against it) without being geometry, and it has to vary per window so a
tower does not repeat one room 200 times.

**Candidates.**

- **A. One furniture plane** at a fixed inset: van Dongen's original, "an extra plane
  parallel to the surface of the building but displaced a fixed distance to the
  inside", intersected with the ray and shown if it is nearer than the wall hits
  [REF-2]. One intersection, one sample.
- **B. 2–3 card layers** at different virtual depths (foreground plant / furniture /
  people-or-curtain), each with its own offset and depth. This is what the OSL
  `JIWindowbox` line of tools does — two furniture layers plus a people layer, with an
  optional transparency pass that can hide walls for offices — and what the shipping
  interior-cubemap system calls "configurable interior card layers" with selective
  wall visibility [REF-6][REF-13].
- **C. Depth-impostor room**: store RGB+depth of one real render of the room and
  ray-march that depth buffer instead of a box. Strictly better occlusion (arbitrary
  silhouette, real self-occlusion), and the layered-depth-image idea is well
  established in the literature [REF-14][REF-15]. Costs: a two-channel store (colour
  + depth), a march loop, and precision tuning; effectively a per-window light probe.
- **D. Real geometry** — the city already furnishes interiors procedurally, with
  named objects (sofa, floor lamp at the window end, console between the front
  windows, bathtub, mirrors, framed pictures) (`scripts/city_building/walkup_interior.py:105-110,196-230,287-359`).

**GEFS adaptation cost.** A ≈ +1 plane test. B ≈ +N plane tests and N samples, all
inside one shader with no new bindings (colour layers can live in one `Texture2DArray`
if §3 option A is kept, so no E3 growth). C ≈ a new asset class *and* a march:
depth precision in a cube-array face (no D24 available; must pack depth in a channel),
plus the E9 mip hazard applies to depth as colour — averaging depth across a mip is
wrong, and only D3D12 can generate mips at runtime anyway. D ≈ triangles and draw
calls, mitigated by the existing instancing path (`cbuffer.h:133-142`).

**Recommendation.** **B with a fixed 2-layer budget (furniture + curtain/people), and
D as the coexisting route for hero interiors — with a hard rule that one and only one
of them owns any given window.** Rationale: A is one test short of reading as depth
(a single plane against a back wall slides correctly but shows no interior
occlusion), C is a research project that belongs next to K-47's asset-generation
line rather than in a first interior pass, and D is already shipping for walk-ups
[REF-11], so the value of interior mapping is precisely the *long tail* of windows D
cannot afford. Concretely: the split is by building role (baked/hero vs. mass) and
by screen coverage, and it must be encoded in the package so the renderer never has
to guess.

**Risks.** Divergent parallax between fake and real furniture when both appear in
one view. Curtain/wall visibility: [REF-6] exposes "selective wall visibility"
because a fake back wall seen through an open-plan office is wrong; authoring that
mask is art work, not shader work. Layers multiply the per-pixel sample count in a
shader that already runs a 100-light loop (E12) — so interior evaluation must be
*outside* the light loop (it is ambient/emissive in nature, cf. §4 recommendation 2)
and early-out by `NoV` and by coverage. And the hash-seeded variation must be
stable per window id across frames, or windows will flicker when the camera moves;
[REF-6] calls this "stable per-window variation" and it is a real requirement: seed
from the persistent window identifier, which the city package already has for doors
(`leaf.interaction_id`, `scripts/city_building/export.py:379`).

---

## 9. Item ⑧ — probe distance, overbright, double lighting, HDR energy

**Problem.** The four failure modes named in the card are the standard reflection-
probe pathology list, and interior mapping both inherits them and fixes one of them
for free.

**Candidates (as strategies, not implementations).**

- **A. Probe-style lookup with parallax correction** (box-projected / "parallax
  corrected capture"): the probe's cubemap is sampled along the reflected ray from
  the *corrected* position inside a box, which is what makes a floor reflection
  stop looking like the sky at grazing angles. UE documents the mechanism and its
  failure modes: smaller captures override larger ones, and — critically for
  interiors — a cubemap alone on a rough surface "results in an overly bright
  reflection that has significant leaking due to lack of local occlusion", which UE
  fixes by mixing the capture with lightmap indirect specular on a roughness ramp
  (full mixing by roughness ≈ 0.3, none below ≈ 0.1) [REF-16].
- **B. The interior ray *is* the parallax correction.** For the fake room we do not
  need a probe at all: the room box is positioned relative to the window, so its
  depth, occlusion and viewpoint shift are correct by construction [REF-2]. The
  interior term should therefore be treated as *authored radiance of a known
  volume*, not as an environment probe.
- **C. Diffuse irradiance probes for the real interiors**, per the repo's own policy
  (E18): interpolate within the receiver's room, cross-room contributions only
  through visible apertures, depth/directional-visibility rejection of probes behind
  walls, independent of any box-projected lookup.
- **D. Interior-only ambient, no probes at all** (the mass case).

**Overbright / energy analysis, expressed in this engine's terms.** Three concrete
mechanisms produce the reported symptoms, all visible in the current code:

1. **Additive ambient.** `pbr.frag` computes `ambient = (kD·diffuse + kS·specular)·
   ambientOcc` from the *skybox* slices (E6/`pbr.frag:111-150`) and then adds `Lo`.
   Adding an interior term to that same `ambient` without reducing the sky term is a
   guaranteed overbright. The partition must be: inside the window footprint,
   `ambient ← interior radiance`, and the sky diffuse term is scaled by the window
   mask, not summed with it. `ambientOcc` (the `metallicMap.b` channel,
   `pbr.frag:114`) is the existing multiplicative guard and should carry the occlusion
   semantics, not the interior weight.
2. **Mismatched solid angle.** A room texture is authored as *what the eye sees
   through the aperture*, i.e. it already integrates the room's exitance. Feeding it
   through the `kD·diffuse` path (which is an irradiance → radiance convolution) and
   *also* through a `kS·specular` path (which is a prefiltered radiance) counts the
   same energy twice, and the double count is roughness-dependent — which is exactly
   how "overbright at grazing angles" gets reported. The card's own §4/§6 conclusions
   imply the fix: the interior contributes one term, weighted by view/Fresnel.
3. **Tone-map position.** Because tonemapping is per-shader and inconsistent (E10),
   an overbright can be hidden by Reinhard compression at one exposure and revealed
   at another. Any "it looks fine in the screenshot" claim about interior energy is
   therefore only valid with a fixed exposure and a matched reference capture.
   Physical reference values from [REF-5] give the target: interior luminance should
   sit near the 150–300 lux bedroom / 300–750 lux kitchen band relative to a
   1 000–2 000 lux overcast sky, i.e. *darker* than the sky in daylight and much
   brighter at night. That ratio is the number to assert.

**Double lighting.** Already handled once for the city — baked layers exclude albedo
and do not duplicate runtime sun/fixture direct light (E15). UE's version of the same
warning is sharper: static lights must not be used with a reflection environment
because they put direct lighting into the lightmap, so only indirect light may be
mixed [REF-16]. GEFS must keep the same invariant for interiors: one lighting source
per receiver per term, and a documented rule for which one.

**Recommendation.** **B + D for interior-mapped windows, A only where real
reflective receivers need it (wet pavement, shop glass), C reserved to real
interiors per E18.** Concretely, and this is the part K-45 must inherit:

- Define one `interiorWeight` per window (mask × `NoV` × distance fade) and make the
  interior and sky ambient terms sum to ≤ 1 under it — an energy *partition*, not an
  addition.
- Add an acceptance test rather than an opinion: render the same camera twice, with
  and without interior mapping, and require the pane region's mean luma to change by
  a bounded factor and the *frame* outside the pane to change by ~nothing. The repo
  already has precedent for both halves of that discipline: cross-backend
  skybox/face-selection checks (E22) and matched-crop luma numbers on bakes (E15).
- Distance/LOD: rely on the ray-box property that cost is linear in covered pixels
  and constant in the number of rooms/buildings [REF-2], plus a fade to a plain
  tinted-glass shader by screen size — a cheap, well-understood LOD that the
  existing `SampleBias`-style distance ramps (E13/`pbr.frag:25-28`) can drive.

**Risks.** Probe-influence-radius blending between the fake room and the real
building interior (a captured exterior cube array bleeding through a window of a
loaded interior) is the worst-looking artifact and is not fixable in the shader
alone; it needs the ownership rule of §8. Overbright will be attributed to the
texture if the energy partition is not measured, so the test above must land in the
same change as the feature. Finally, the card's "probe distance" symptom is
under-specified in GEFS terms today: there is no probe abstraction at all in master
(no reflection-probe component; one scene-scoped environment, E6/E7 and §11), so
"distance/blend" work is really *new engine feature* work and should be scoped as
such rather than assumed present.

---

## 10. Hand-off surface to K-45 (runtime capture)

K-44 evaluates the *offline/authored* route. K-45 must produce, at runtime, data
that this document's consumers can read without a shader change. The contract K-44
proposes:

| Interface | What K-44 fixes | What K-45 must decide |
|---|---|---|
| **Set identity** | an *interior set* is one cube-array slice group, addressed by an index carried on the material/instance (never a per-draw float, because of E4) | how the index is assigned (per room type, per captured room, per LOD tier) |
| **Slice/mip convention** | identical to the skybox convention so one sampler and one roughness rule serve both (E6: radiance mip = `rough · LOD_max`) | how many mips a captured room needs and whether its irradiance rides in slice 0 / mip 1 (see §11 hazard H-K40) |
| **Storage format** | RGBA16F in memory, BC6H cooked on disk where possible (E11), with authored mips because runtime generation is D3D12-only (E9) | capture target format and whether a fallback LDR set is produced for WASM (E8) |
| **Energy contract** | one `interiorWeight` partition, no additive ambient (§9) | the capture's exposure reference: a captured room must be authored to the same tonemap/exposure as everything else (E10 fix is a K-45 prerequisite too) |
| **Ownership rule** | baked/hero interiors (real geometry + lightmap atlases) and interior-mapped windows are mutually exclusive per window (§8) | how the rule is encoded in the package/scene (a per-window flag, or a per-building class) |
| **Authoring/transfer format** | cross-layout 2D images cooked to cube arrays (§3 option D), reusing the K-32 cook + manifest design | whether a capture is persisted as a cooked asset (cache) or is volatile per session |
| **Degradation** | a "no interior" path must exist and be the *default*: opaque tinted glazing per backend (E16) and the streaming-unload case (E17) | capture budget, invalidation and lifetime; scheduling policy; the RT family and its cost |
| **Inspection** | reuse the Viewer face/mip debug views (E21) for interior slices | what to expose for a live capture (which slice, which mip, staleness) |

Explicit non-goals for K-44 → K-45: capture cadence, render-target budget,
per-frame vs. on-demand triggers, scene-change invalidation, and the cost model of
capturing rooms at all. Nothing in §2–§9 depends on those choices, which is the
point of splitting the line this way.

---

## 11. Reuse points from K-40 (HDR skybox / IBL)

K-40 is in flight on `feat/k40-hdr-skybox` (5 commits ahead of master at the time of
writing; not yet merged). Its two relevant pieces are exactly the ones interiors
need:

1. **Scene-scoped environment selection.** `Scene::SetEnvironment(prefix,
   extension)` + `HasExplicitEnvironment()` (commit `9befdb7`), driven by an OpenGEX
   `environment` metric carrying a prefix and an optional extension (commit
   `2176099`), with *strict* loading: a missing or undecodable member fails the load
   with the offending name instead of mixing skies or silently substituting a
   fallback (`Framework/Manager/SceneResourceLoader.cpp:81-107` on that branch).
   **Reuse:** this is the right template for an `interior_environment` metric and for
   the completeness rule — an interior set with a missing face must fail loudly, for
   the same reason. **Limitation to design around:** it selects *one* environment per
   scene, while interiors need *many simultaneously*; K-40's model is the per-scene
   default, not a per-material index. Extending it to "a scene may reference a pool of
   environment sets, a material references one by index" is the actual K-46 plumbing.
2. **The cube-array upload pattern** (`RHI/D3d/D3d12GraphicsManager.cpp:639-670`):
   `CreateTextureCubeArray(format, w, h, slices, mips)`, then per-face upload into
   `subresource = mip + slice · mipLevels`, with `size` recorded on the
   `TextureCubeArray`. **Reuse:** an interior set is the same call with
   `slices = N`. **Hazard H-K40:** the current code derives `slice = i % 6` and
   `mip = i / 6` for `i < 12`, and *asserts* the irradiance faces are exactly
   half-resolution (`face->Width == image->Width >> mip`). That couples "irradiance"
   to "mip 1 of slice 0" and hard-codes a 2-slice layout. Copying the pattern without
   copying this coincidence is the safe version: an interior set should carry
   radiance mips and, if needed, a separate irradiance slice, not smuggle irradiance
   into a mip level.
3. **BRDF/IBL conventions**: the `brdfLUT` at `t6` and the
   `fresnelSchlickRoughness` + `MAX_REFLECTION_LOD = 9` rule (`pbr.frag:133-146`) are
   the environment-specular contract; `integrateBRDF.comp` is already shared across
   backends (`cmake/VulkanShaders.cmake:1-11`), so interior radiance should be
   prefiltered into the same LOD↔roughness mapping to reuse it verbatim.
4. **WASM fallback** (`convert_xyz_to_cube_uv`, `Texture2DArray` cube emulation, E8)
   and the **cross layout** tooling (§3 D, [REF-4]) together give a portable author
   → cook → bind path for interior sets without waiting for cube-array support.
5. **Verification precedent** (E22) — `VulkanGraphicsTest`'s skybox checks
   (face selection, tone mapping, vertical orientation) are the template for an
   interior-set headless test, including the "vertical texture orientation" trap
   that a new cube-array producer will hit again.

---

## 12. Verdict summary

| Item | One-line verdict | First-slice cost driver |
|---|---|---|
| ① octahedral | Yes for **normals** (reuse K-33's pair, hoisted to the shared header); no for interior radiance — keep cube arrays | shared helper move (E19) |
| ② five-face atlas | Ship **cube-array slice per room**; author as cross layout cooked offline; 5-face 2D atlas and 4-texture split only after the 12-slot decision | SRV budget `numDescriptors = 12` (E3) |
| ③ HDR interior/night | **HDR interior set** (RGBA16F, BC6H cooked, authored mips) + per-room lit flag from a stable window hash; **fix the two-tone-map problem first** | per-shader tonemapping (E10); D3D12-only runtime mips (E9) |
| ④ parallax blinds | **Fixed-depth card layer**, real geometry for hero panes; POM stays reserved for material relief behind a distance gate | no per-material quality channel (E4) |
| ⑤ glass tint/refraction | **Thin approximation + Fresnel-weighted offset of the interior sample**; no screen-space refraction until a resolved colour target exists | screen access during the pane pass (E3, E16) |
| ⑥ window sun overlay | **Bake stays authoritative for real interiors; analytic overlay for mapped ones; never both on one receiver** | no cookie field in `Light` (E12) |
| ⑦ layered furniture | **2-layer cards** (furniture + curtain/people), one-owner rule against real furnished interiors | sample count inside the 100-light shader (E12); stable window id |
| ⑧ probe/overbright/energy | **Interior ray = the parallax correction**; partition interior vs sky ambient by one weight; assert energy with a matched-capture test | no probe abstraction in master; per-shader tonemap hides errors |

Suggested sequencing for the successor work (K-46 implementation slice, or the first
pilot inside K-45's plan), cheapest prerequisite first:

1. Shared tonemap/exposure point (E10) — unblocks every HDR claim, ~1 file.
2. Hoist oct helpers into `functions.h.hlsl` (E19) — 1 file, deletes a duplicate.
3. One interior set as a cube-array slice group reusing the K-40 upload pattern,
   with `slices = N` and no irradiance-in-mip coupling (§11 H-K40).
4. Interior evaluation **outside** the light loop, partitioned ambient, window mask,
   `NoV` gate, distance fade (E17/E16 fallbacks).
5. Card layers (⑦) and blind layer (④).
6. *Then* decide the E3 slot growth and E4 per-draw parameter channel, informed by
   measured VRAM/ALU numbers, because that decision is shared with the rest of the
   engine (K-33/K-43 material work will want the same slots).

---

## 13. References

Primary/academic:

- [REF-1] Cigolle, Donow, Evangelakos, Mara, McGuire, Weier, *A Survey of Efficient
  Representations for Independent Unit Vectors*, JCGT vol. 3 no. 2 (2014).
  <https://www.jcgt.org/published/0003/02/01/> (PDF:
  <https://jcgt.org/published/0003/02/01/paper.pdf>)
- [REF-2] Joost van Dongen, *Interior Mapping — A new technique for rendering
  realistic buildings* (2008).
  <https://www.joostvandongen.com/Oogst3D/CODING/InteriorMapping/InteriorMapping.pdf>
  (mirror: <https://archive.org/details/random-papers2>)
- [REF-14] *Depth Images / layered depth images* lecture material, Stanford CS468
  (2008). <https://graphics.stanford.edu/courses/cs468-08-winter/slides/sid1.pdf>
- [REF-15] *Real-Time Rendering of Cloudy Natural Phenomena with Hierarchical Depth
  Impostors.* <https://www.academia.edu/110494993/>

Vendor documentation:

- [REF-5] Unity, *Understand physical light units in URP* / HDRP *Physical Light
  Units*. <https://docs.unity.com/zh-cn/engine/7000.0/manual/lighting-overview/lighting/physical-light-units-in-urp>
  and <https://github.com/Unity-Technologies/Graphics/blob/master/Packages/com.unity.render-pipelines.high-definition/Documentation~/Physical-Light-Units.md>
- [REF-6] Robert Filip, *Interior Cubemap System — user guide* (UE material system:
  procedural room parallax, Texture2DArray interior selection, stable per-window
  variation, day/night lighting, configurable interior card layers, selective wall
  visibility). <https://robertofilip.com/docs/interior_cubemap_system_user_guide.pdf>
- [REF-9] Epic, *Lit Translucency in Unreal Engine* (Thin Translucent shading model,
  transmittance, forward-shading translucent specular with parallax-corrected
  captures). <https://dev.epicgames.com/documentation/unreal-engine/lit-translucency-in-unreal-engine>
- [REF-10] Epic, *Using Refraction in Unreal Engine* (IOR table, Fresnel-weighted
  refraction strength, translucent Blend Mode / Lighting Model requirements).
  <https://dev.epicgames.com/documentation/unreal-engine/using-refraction-in-unreal-engine>
- [REF-12] Epic, *Volumetric Fog in Unreal Engine* (directional-light shafts,
  scattering distribution). <https://dev.epicgames.com/documentation/unreal-engine/volumetric-fog-in-unreal-engine>
- [REF-16] Epic, *Reflections Captures in Unreal Engine* (capture override by size,
  roughness-based mixing with lightmap indirect specular, leaking, influence radius,
  the static-light/double-direct-lighting warning). <https://dev.epicgames.com/documentation/unreal-engine/reflections-captures-in-unreal-engine>
- [REF-4] Microsoft *DirectXTex* `texassemble`: cubemap ↔ horizontal/vertical cross
  layouts (`cube-from-hc`, `v-cross-fnz`). <https://github.com/microsoft/DirectXTex/blob/main/skills/texture-assembler/reference/examples.md>
- [REF-8] Vulkan cube-map-array usage example (array-of-cubes as one image, per-layer
  selection). <https://github.com/SaschaWillems/Vulkan/blob/master/examples/texturecubemaparray/texturecubemaparray.cpp>
- [REF-7] *Parallax Occlusion Mapping* practitioner guide (step budget, depth scale,
  angle-dependent sampling, fade to normal mapping, deferred interaction).
  <https://craftpbr.com/guides/parallax-occlusion-mapping>
- [REF-3] *Interior mapping city: how it works* — modern walkthrough of the ray/box
  formulation (three candidate faces of six, nearest wins; furniture plane;
  hash-seeded room content; per-room lamp). <https://vidar.games/posts/interior-mapping-city/>
- [REF-13] *Creating the Parallax Effect With the Power of OSL and JIWindowbox*
  (80.lv): single-EXR multi-layer fake interior, extra furniture and people layers,
  wall-transparency option for offices. <https://80.lv/articles/creating-the-parallax-effect-with-the-power-of-osl-and-jiwindowbox>

In-repo evidence:

- [REF-11] `docs/architecture/procedural-city-building.md` — glazing approximation
  (§"Baked interior lighting" area, lines 1338–1346), baked atlases and their
  exclusions (1360–1412), probe policy (1417–1424), door-window delta pilot and its
  matched numbers (1425–1460).

### Notes on source verification

- [REF-1][REF-5][REF-6][REF-7][REF-9][REF-10][REF-12][REF-16] were retrieved from
  search results and quoted from the vendors'/authors' own text; the numbers cited
  in this document (bit-depth error rankings, lux/lumen reference values, roughness
  mixing thresholds, IOR values) come from those pages.
- [REF-2] is cited from its abstract/OCR text and the search index; the primary PDF
  host (archive.org) was unreachable from this environment at the time of writing, so
  the long quotes are taken from the mirrored OCR text and from [REF-3], which
  attributes the technique to the same author.
- No claim in §1 is sourced from the web; each carries a repository `path:line`.
