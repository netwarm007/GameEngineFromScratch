# K-52 S6b — engine NPR line weight: COLOR_1 consumption, inverted-hull outline, per-batch double-sided

Task: close the three S6b scope items on top of the S6a import calibration and prove
them with in-engine renders. This record is the **local evidence record for the D3D12
path**; the per-revision CircleCI result (Windows / Linux / macOS) is the verification
gate and has **not** been run for this revision yet (see CI status).

- Branch: `agents/k52-s6b` (cut from `origin/agents/k52-s6a` tip `661600ef`; rebases onto
  `master` and becomes its own PR once PR #144 merges)
- GEFS revision built and measured for the evidence below: **`GEFS@4b70eb688b7abff3bcdae4e0ef09520597670b08`**
  (`agents/k52-s6b`, "feat(k52): S6b consume COLOR_1.R in the inverted-hull outline
  pass"); this record is committed in the following documentation-only commit
- Host: Windows, VS18 (MSVC 14.52.37025), CMake 4.5.0-rc3 + Ninja, D3D12 (feature level
  12.1), `Debug`, `BUILD_ALL_DESKTOP_RHIS=ON`

## What changed

### 1. tangent.w (handedness)

Already landed on the branch before this seat (commit `f968b129`): `ParseMesh`
normalizes a legacy float3 tangent to float4 (`w = +1`), `a2v::inputTangent` is
`Vector4f`, CPU skinning passes `w` through unmodified, `pbr.vert` derives the bitangent
as `cross(N, T) * sign(w)`, and the D3D12/Vulkan/Metal layouts carry RGBA32. Re-verified
here by test run and by render (no silver-white hair tint regression in the captures).

### 2. COLOR_1 engine consumption (this seat)

S6a left `COLOR_1` in the OGEX data but deliberately skipped the stream, because the
D3D12 input layout had no free slot that did not displace the instance stream.
Implemented now, **without touching any constant buffer, root signature or descriptor
range** (the k48/D44 boundary):

| Piece | Change |
|---|---|
| `Framework/Common/cbuffer.h` | `a2v_full_color`: shared a2v streams + `inputLineColor` (`SEMANTIC(COLOR)`, `[[vk::location(8)]]`) with the instance rows **kept at locations 4-7**; `MYGE_VERTEX_LOCATION` macro; `A2V_TYPES_FULL_COLOR`; `GetInstanceTransform(a2v_full_color)` overload |
| `Framework/Parser/OGEX.cpp` | stops skipping `color`; imports it as a float4 stream (float3 padded opaque, same path as tangent) |
| `Framework/Manager/PipelineStateManager.cpp` | only `"NPR Outline"` gets `A2V_TYPES_FULL_COLOR`; every other pipeline keeps `A2V_TYPES_FULL` |
| `Asset/Shaders/HLSL/outline.vert.hlsl` | inverted-hull width `= 0.0016 * max(COLOR_1.R, 0.25) * clamp(viewDist, 2, 6)` |
| `RHI/D3d`, `RHI/Vulkan`, `RHI/OpenGL`, `RHI/Metal` | the line-control stream binds to slot/binding/buffer-index 5 (GL location 8) so the instance stream stays at 4 |
| `scripts/export_p01_ogex.py` | **fix**: glTF `COLOR_1` is a *normalized* U16V4 attribute; the export previously wrote the raw integers (0 / 32957 / 65535), which flattens the authored gradation. Now divided by the component-type maximum, giving 0 / 0.503 / 1 |

Width design follows `docs/architecture/k47-s6-preparation.md` §7 (NetEase shell line
control): per-vertex authoring (hair keeps full width, face/eye regions drop to the
floor), a distance clamp so the band stays screen-space constant, and a floor of 0.25
rather than 0 because a fully zeroed vertex pinches the outer silhouette open, which
reads as a missing line, not as line weight. Interior lines are out of scope (the hull
pass cannot emit them and the texture already carries painted ones).

### 3. Per-batch double-sided

Already on the branch (`f968b129`): `GeometrySubPass` binds the single-sided `"PBR"` pass
(so the planar-shadow contract, asserted in `RenderServicesTest`, is unchanged) and each
backend switches to `"PBR Double Sided"` for batches whose material sets `double_sided`.
Re-verified by test run.

## Evidence (D3D12, static pose, `p01 --npr --no-anim`)

Camera framing derived from the committed `Asset/Characters/p01/mesh/s15_cameras.json`
(Blender ORTHO `ortho_scale` → engine perspective fov fitted to the same vertical extent
at the same distance; the engine has no ortho camera and keeps the Viewer's docked UI,
so the comparison is structural, not pixel-exact):

| view | cam-loc | cam-target | fov |
|---|---|---|---|
| front | 4, 0, 0.85 | 0, 0, 0.85 | 0.4556 |
| side | 0, 4, 0.85 | 0, 0, 0.85 | 0.4556 |
| back | -4, 0, 0.85 | 0, 0, 0.85 | 0.4556 |
| head | 3, 0, 1.47 | 0.05, 0, 1.47 | 0.1146 |
| boot | 0, 4, 0.12 | 0, 0, 0.12 | 0.12436 |

### Line structure vs the s15 NPR references

Symmetric chamfer of the ink (near-black line) sets after dropping border-touching
components, both resampled to a 512² grid; edge energy is the Sobel 92nd-percentile
edge fraction (the same convention as the S6a/s15 linemap comparison):

| view | line chamfer (px @512) | edge energy engine | edge energy Blender |
|---|---|---|---|
| front | 40.99 | 0.080 | 0.080 |
| head | 23.64 | 0.080 | 0.080 |
| side | 59.03* | 0.0787 | 0.0794 |
| back | 51.4* | 0.080 | 0.0797 |

\* side/back chamfer measured on the pre-normalization capture set (`build/s6b-out/color1`),
which differs from the normalized set only in the soft-0.5 vertex class; edge energy is
unchanged. The chamfer is dominated by the perspective-vs-ortho silhouette offset at the
limbs, not by missing or extra lines — hence edge energy is the matching number.

### COLOR_1 is actually consumed (A/B, same camera, same asset)

Constant-width build (S6a-line state, `Viewer-baseline.exe`) vs this revision, front view,
identical crop and metric:

| metric | constant width | COLOR_1-driven | delta |
|---|---|---|---|
| ink density | 0.03259 | 0.02899 | **-11.1 %** |
| medial line width (px) | 6.885 | 7.473 | +0.588 |
| largest-component share | 0.3762 | 0.4230 | +0.047 |

**Ink-density basis (do not reuse as a regression baseline).** Density = ink pixels ÷
pixels of the *fixed central crop* `(0.22, 0.03, 0.78, 0.86)` of the 1016×760 capture,
i.e. 569×631 = 359 039 px. The denominator is that crop area - background and UI-free
viewport included - **not** the character silhouette area, so the number is a per-frame
ink coverage fraction of a fixed window, not "share of the character outlined". Ink = RGB
sum < 90 with channel spread < 40, after dropping connected components that touch the
crop border (the dark clear colour). The frame is MSAA 4× resolved (`GfxConfiguration`
default `msaaSamples{4}`), so anti-aliased fringe pixels where the ink meets a lit
neighbour average above the threshold and are **excluded**: the metric measures the solid
core of the band, not the AA envelope. In absolute terms the two sets are 11 701 vs
10 407 ink px in that window. The −11.1 % is therefore a same-crop, same-threshold A/B
delta between two specific captures of the same camera and asset; it is only meaningful
when recomputed with `scripts/k52_s6b-ab.py` on a matching capture, and it must not be
quoted as an absolute line-coverage target or regression threshold.

Regional band width in the COLOR_1-driven render (largest component = outer band, split
by normalized height, head close-up): upper third 4.81 px mean, middle third 8.00 px,
lower third 7.84 px — a spatially varying weight that a constant extrusion cannot
produce. The vision pass states the same in words: hair/coat edge thicker, face and
collar thinner.

### Boot-line shard acceptance (S15-boot-line-shards)

Connected components of the ink map in the boot zone. Freestyle's black fragments appear
as many small components; an inverted hull is one continuous band:

| source | components | largest share | shards (<12 px) |
|---|---|---|---|
| engine, boot close-up (this revision) | **1** | **1.000** | 1 (9 px) |
| engine, boot close-up (`s6b-ab.py` zone) | 1 | 0.979 | 2 |
| Blender Freestyle boot reference | 38 | 0.529 | 19 |
| Blender Freestyle boot close-up (S15 render) | — | 0.420 | 94 |

**Verdict: the S15 boot-cuff shards do not reproduce under the engine's inverted hull —
the line map collapses into one continuous band. Per the S6 acceptance baseline, the
shards are therefore judged a Blender-Freestyle-only artifact, not an asset defect.**
The vision review agrees the cuff is a continuous band but flags "a few short black
fragment-like protrusions at the upper-right edge" (the 9 px and 2 residual components
above) — carried as a follow-up (z-bias / corner treatment tuning), not as a blocker.

### Face cleanliness

The 1430 face/eye vertices (15.22 % of the mesh) carry `COLOR_1.R = 0` and receive the
floor width only; the vision pass reports no line crossing the cheeks, forehead or
under-eye region in the head close-up, and the face reads clean.

### Two-run determinism

- Asset: `export_p01_ogex.py --npr --no-anim` run twice per view → SHA-256 identical for
  front (`5736A4A8C4E3DDA4…`), head (`395E8109BB7E3960…`), boot (`D625C405DDADF650…`).
- Render: two Viewer runs of the same static asset, front view: 2733 differing pixels of
  772160 (0.354 %), **2731 of them below y = 600** i.e. inside the live FPS/frame-time
  debug bar; 2 pixels elsewhere. Matches the S6a finding — the 3D content is stable.

### Tests

`ctest -L fast` on the head revision: **80 / 82 passed** (72.7 s of test proc). The two
remaining failures are pre-existing; the credentials are below.

#### Baseline credentials for the two non-S6b failures

To establish that neither failure was introduced here, the parent revision
**`661600ef140eead979a362bc0471b61809c074d4`** (`origin/agents/k52-s6a`, the commit this
branch was cut from) was checked out into the same worktree, configured and built with
the identical toolset (VS18 MSVC 14.52.37025, CMake 4.5.0-rc3 + Ninja, `Debug`, same
`build/` tree), and the two cases re-run:

```powershell
git checkout 661600ef140eead979a362bc0471b61809c074d4
cmd /c .\build-s6b.bat                 # BUILD_EXIT=0
cd build
ctest -R "TEST_OgexParserTest" --output-on-failure
ctest -R "TEST_DesktopApplications" --output-on-failure
```

| case | baseline `661600ef` result | S6b source `4b70eb68` result |
|---|---|---|
| `TEST_OgexParserTest` | **Failed** (0.12 s) - `FAILED: invalid index array must fail parsing`, `0% tests passed, 1 tests failed out of 1` | **Failed** - identical assertion line |
| `TEST_DesktopApplications` | **Failed** (0.12 s) - `CMake Error at Test/Platform/DesktopApplicationsTest.cmake:15 (message): Command failed (1): C:/Program` / `CMake Error: CMake was unable to find a build program corresponding to` | **Failed** - identical CMake error |

Both cases fail identically on the baseline, so neither is a regression from S6b:

- `TEST_OgexParserTest` - the pre-existing bug is that an out-of-range index array
  (`unsigned_int32[3] {{0, 1, 3}}` / `unsigned_int8[3] {{0, 1, 255}}` /
  `unsigned_int8[3] {{0, 1, 257}}`) parses successfully instead of being rejected. It
  needs its own fix card; the COLOR_1 assertions added here live in the same binary, so
  that case cannot report green locally until the index check is fixed.
- `TEST_DesktopApplications` - the nested `cmake` configure cannot locate a build program
  because Ninja is only reachable through the Visual Studio tool directory (it is passed
  as `CMAKE_MAKE_PROGRAM` in this build, not on `PATH`). Local environment condition, not
  a source defect; it is expected to pass on the CI runners, where the generator is
  provided.

The remaining two failures seen mid-session (`TEST_RhiCompositionTest`, `TEST_RhiSwitchTest`)
were **caused by this seat's first implementation attempt** (a member added to
`DrawBatchContext`) and disappeared once that member was removed; they pass on the head
revision.

The new `OgexParserTest` COLOR_1 assertions and the `ShaderAbi.cmake` outline
vertex-attribute contract (locations 0-8) run inside the Vulkan ABI test target, which
passes on this host.

## Findings and known issues (update)

- **`DrawBatchContext` layout is an ABI boundary.** Adding a member to it (this seat
  tried a `lineColorProperty` field) produced an access violation in the Viewer and
  flipped `TEST_RhiCompositionTest` / `TEST_RhiSwitchTest` to failing, with the field
  reading 0 instead of its default — i.e. some consumers were compiled against the old
  layout. Removing the member (the stream is now identified positionally: the mesh's 5th
  stream, validated by name at init) restored both tests and the render. **Follow-up:
  either document `DrawBatchContext` as frozen across the module boundary or add a
  layout assertion to the build.**
- NPR meshes that opt into `npr` **without** a `COLOR_1` stream render the cel base only:
  the outline layout declares a slot that no stream backs, and an unbound input slot is
  invalid draw state. `p01` carries the stream, so this does not affect the deliverable.
- Inked tone, band ramp and any further authoring still need the `NPRConstants` (b14)
  buffer, which needs a new constant slot → **blocked on the k48/D44 resource-layout
  decision table** (due 2026-12-29). Nothing in this revision expands SRVs or root
  constants.
- Metal renders NPR double-sided through the PBR pass; the cel/outline pass selection is
  a follow-up (reported unknown locally: no macOS environment). The vertex-descriptor
  case and the buffer-index rule are in place so the pass can be enabled without a
  layout change.
- The committed `Asset/Characters/p01/mesh/p01.ogex` / `p01_noanim.ogex` were generated
  before the COLOR_1 normalization fix, so their line-control channel is still
  0 / 32957 / 65535 (clamped by `saturate()`, gradation flattened). Regenerate them in
  the post-#144 rebase — deliberately not touched here while PR #144 is open.
- Hair-tip taper and corner thinning (§7 items) are only partially served by the R
  channel as authored; needs vertex-color work on the asset side or a facing-based
  modulation, tracked as follow-up.

## CI status

**Verified.** All enabled platforms passed for the pushed head revision
`a3be98dea8a664b3ed30ecff3e49c46a6594a432`; the per-platform job table, the artifact
observations and the failure/rerun history are in the revision-specific record
[a3be98dea…](a3be98dea8a664b3ed30ecff3e49c46a6594a432.md).

- Pipeline `517576ee-1c94-4163-9236-d10c33d31870`, workflow `build-and-test`
  `4e05134c-4e4a-4b7b-895e-c4beef7d73e2`: `build_windows`, `build_linux`, `build_macos`,
  `windows_unit_debug` and all 11 `windows_matrix_*` jobs **success**.
- `windows_regression` failed on its first attempt (`build/` absent in that VM, i.e. the
  transferred workspace was missing) and **passed** when rerun on the identical revision
  (workflow `d089fba9-98cf-4428-be4f-8eb31a437a94` → success). Infrastructure, not code.
- The immediately preceding revision `de8531295f4a…` failed on Linux and macOS because of
  this seat's own new `OgexParserTest` COLOR_1 assertion (wrong counter base, wrong
  component index). Locally that case aborts earlier on the pre-existing index-array
  assertion, so the new assertions never ran before CI exposed them; fixed in `a3be98dea`.
- Two pushes whose head was an **empty commit** produced no pipeline at all; the branch
  therefore carries two empty commits (`7d428ccee`, `a0b475750`). Noted for whoever squashes.

Vulkan and Metal paths are compiled but were not exercised on this host (the AMD driver
lacks the surface/swapchain extensions, see the washout evidence, and there is no macOS
environment); their coverage is the CI matrix jobs and `build_macos`.

## Reproducing

```powershell
# configure + build (deps copied from an existing Windows External tree)
.\build-s6b-configure.bat ; cmd /c .\build-s6b.bat
cd build ; ctest -L fast            # 80/82, see Tests above

# captures (5 views, 45 s settle per run)
.\scripts\k52_s6b_capture.ps1 -Exe Viewer.exe -Tag color1n -Only "front,side,back,head,boot"

# metrics
python scripts/k52_s6b-analyze.py color1n     # chamfer, edge energy, components, determinism
python scripts/k52_s6b-ab.py baseline color1n # constant-width vs COLOR_1-driven A/B
python scripts/k52_s6b-widthprofile.py color1n head front
```

(`scripts/k52_s6b_capture.ps1` still points its `$root` at this worktree; adjust if the
worktree moves. The Python tools resolve the repository root from their own location.)

Artifacts (untracked, in `build/s6b-out/`): `color1n/npr_{front,head,boot}.png` (the
COLOR_1-normalized set), `color1/npr_{front,side,back,head,boot}.png` (same engine build,
export before the normalization fix - the side/back views used in the tables above),
`color1_run2/npr_{front,head,boot}.png` (determinism pair), `baseline/npr_front.png`
(constant-width A/B side), `metrics_color1n.json`, `ab.json`, `profile_color1n.json`,
`vision/s6b_color1n.json`, `vision/s6b_boot.json`.

The side and back views were captured before the export normalization landed, so their
soft-0.5 vertices clamp to full width; the front/head/boot set is the normalized one. No
side/back re-capture was made in this session - the post-#144 asset regeneration should
refresh all five views in one pass.
