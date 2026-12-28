# Procedural generation workflow (K-42)

This document is the single authority for the end-to-end workflow, stage gates,
responsibilities, freeze/change control, evidence rules and maintenance duties
for procedural building assets in GEFS. It covers the K-42 library/market pilot
and the intended path for later buildings. It does not replace the
implementation guide in
[procedural-city-building.md](procedural-city-building.md), the material
design proposal in [material-baking-design.md](material-baking-design.md), the
project rules in [AGENTS.md](../../AGENTS.md), or revision-specific
verification records under [docs/verification](../verification/).

Current-state statements in this document were checked against the committed
baseline `4c8bc72065e6ceee968fe3a89a9081a9d1b81340`. This is a working
agreement for authors, reviewers and maintainers; it is **not** an automated
process and nothing here claims automatic synchronization or automatic
acceptance.

## 1. Scope, goal and authority map

**User goal for K-42:** all K-42 assets should ultimately be procedurally
generated and generated/loaded on demand as needed. This includes runtime
on-demand generation/evaluation of materials as well as building content. It
is a **target**, not a description of current capability. The building workflow
in this document is the current building-phase practice that brings assets to
a validated package; it is not the final fully runtime-generated end state.

Current implementation and target must remain distinguishable:

1. **Content generation today** (mostly offline/authoring): parametric scripts
   and Blender export produce offline packages; manual assets and textures can
   also be imported and used by GEFS; AI or other sources may supply concept or
   source assets with recorded provenance. This produces package inputs or
   exported files. For interior/furniture assets, **Infinigen Indoors is the
   user-recommended current workflow path**: generate source scenes/assets in
   Infinigen, bake procedural materials offline to standard texture maps (for
   example with the Infinigen exporter or Blender material bake), then bring
   the assets and maps into GEFS's existing asset/package formats and verify
   them in the Viewer. The Infinigen-side generation/export behavior is
   documented by the local tool checkout; the GEFS-side conversion, package
   integration and Viewer validation steps are **not yet verified** for K-42.
   Current offline material baking/export is permitted and is distinct from
   runtime procedural material generation. Generating final building assets on
   demand at runtime (instead of offline) is **not implemented/verified**.
2. **Runtime streaming and loading today**: `BuildingStream` and the Viewer
   consume exported packages (chunks, collision, doors, optional visibility and
   lighting data) on demand. Current capability is limited to the building
   grammar and package contracts implemented in `Game/CityBuilding`; it is not
   a general city generator or a drop-in Viewer feature. It loads pre-exported
   chunk geometry and packaged textures; it does not itself generate new
   building geometry or materials at runtime.
3. **Future runtime material generation**: on-demand material evaluation or
   generation at runtime is a **separate requirement** and is not implemented
   in GEFS. Current GEFS city packages consume fixed PBR/texture maps and
   swatches. That does not forbid current offline content preparation: baking
   procedural materials to standard texture maps (for example Infinigen's
   asset exporter baking albedo/roughness/normal/metallicity maps, or a Blender
   material bake) and exporting them for the existing GEFS material boundary is
   permitted now; such offline preparation is not runtime procedural material
   generation. Blender's `--bake-lighting`/`--bake-door-window` lightmap bake is
   lighting data preparation and must not be confused with material texture
   baking.
4. **Unified multi-source asset lifecycle (long-term target)**: long-term
   support for manual, AI-generated and procedural sources in one
   generation/streaming lifecycle. GEFS already imports and uses manual assets
   and textures; what is not verified/implemented is the unified multi-source
   generation, provenance, versioning and streaming lifecycle. Do not deny
   existing manual asset/texture support, and do not claim the unified
   lifecycle is implemented.
5. **Interior mapping / offline room cubemap capture (target/experimental,
   not baseline)**: an offline static-room capture path is being explored to
   produce a window/interior cubemap that can show a room without resident
   interior geometry and optionally supply interior IBL. Baseline
   `4c8bc720` contains no interior-mapping material attribute, room cubemap
   provider, capture/encode/compose script or packaged room-cubemap asset;
   only generic environment/skybox/shadow cubemap infrastructure and a
   commented-out generic parallax helper exist. Interior-mapping room
   cubemaps are distinct from environment reflection cubemaps, shadow
   cubemaps and lighting lightmaps. The user's separate requirement for
   runtime capture/update of room interiors is a different, unimplemented
   capability and is not satisfied by this offline capture path.

| Subject | Authoritative source | Notes |
| --- | --- | --- |
| End-to-end stages, gates, roles, freeze/change control, evidence labels, maintenance duties | This document | Process authority. Summary text elsewhere must link here rather than duplicate it. |
| Generator modules, CLI, package format, runtime/Viewer behavior, measured prototype evidence and limitations | [procedural-city-building.md](procedural-city-building.md) | Implementation and evidence reference. Where this document defines a gate or duty, that process rule wins; for implementation facts and measurements the guide and the code/tests win. |
| Code and test truth | [`scripts/city_building`](../../scripts/city_building), [`scripts/generate_city_building.py`](../../scripts/generate_city_building.py), [`Game/CityBuilding`](../../Game/CityBuilding), [`Test/Generator`](../../Test/Generator), [`Viewer/CityBuildingPreview.cpp`](../../Viewer/CityBuildingPreview.cpp) | Actual behavior; code/tests must be updated with behavior changes. |
| Workspace isolation, verification/acceptance rules, safety, Viewer layout rules | [AGENTS.md](../../AGENTS.md) | Project-level PR gate; see also [CircleCI troubleshooting skill](../../.github/skills/circleci-troubleshooting/SKILL.md). |
| Revision-specific CI results | [docs/verification](../verification/) named by full tested commit SHA | Only for that exact revision and listed configurations. Do not create a shared "latest verified" index or put routine results in README. |
| Independent material-baking pipeline design (K-32) | [material-baking-design.md](material-baking-design.md) | Status is **design proposal**, not implemented behavior. It covers cooked/baked material pipeline design, not runtime procedural material generation. |
| Interior/furniture generation and offline material bake/export | This document stage 4; [procedural-city-building.md](procedural-city-building.md) for GEFS package/runtime evidence | User-recommended current path uses Infinigen Indoors for interior/furniture assets and offline bake/export (for example the Infinigen exporter or Blender material bake) for texture maps. Tool-side generation/export is documented in the local Infinigen checkout; GEFS conversion/package/Viewer integration for K-42 is not yet verified. Runtime procedural material generation remains a separate future requirement (§1). |
| Furniture support/contact gate | This document stage 4; [procedural-city-building.md](procedural-city-building.md) for current generator/package data and limitations | Required after every stage-4 furniture export and before formal stage-5 visual or stage-6 streaming verification. The review is a process gate now; a reusable automatic support checker is blocked until furniture groups, support surfaces and intended support chains are represented in exported data. |
| Per-room interior finishes and lighting design (interior walls, floors, ceilings/equipment/clear height, natural/artificial lighting, day/night scenes, exportable assets, bake versus real-time rendering) | This document stage 4 and stage 5 | Required workflow scope [A] for every in-scope room; not an implementation or acceptance claim. K-42 per-room design records, exported assets and Viewer verification are [U]. Prototype finishes, fixtures and lightmap behavior documented in [procedural-city-building.md](procedural-city-building.md) are [F] prototype evidence only, not K-42 per-room design/acceptance. Keep offline material texture bake/export, lighting lightmap bake, interior-mapping room cubemaps and runtime lighting/material generation distinct. |
| Per-building visual seed concept (visual-consistency boundary; K-42 library wing / linear market research) | [procedural-building-visual-seed.md](procedural-building-visual-seed.md) | Concept definition and candidate boundary data only: not an implemented schema or unified manifest. Research evidence is local-only and refers to a then-uncommitted snapshot. Does not change stage responsibilities: structure freeze stays stage 1 and stall interior design stays stage 4. |
| Interior mapping / static room cubemap capture, encoding, material binding and far-view interior appearance | This document stage 4; feature-branch/worktree evidence recorded as text (not baseline links) | **Target/experimental, not in baseline `4c8bc720`.** Offline capture/encode/compose tooling, captured probe assets and an `InteriorCubemap` provider exist only on feature branch `feat/window-interior-cubemap` / related worktrees (commit `52d5cff5` plus uncommitted changes), not in baseline or `origin/master` at inspection. Package/streaming integration, automatic near/far switching, general building/room support and K-42 capture are [U]. Keep distinct from environment reflection cubemaps, shadow cubemaps, lighting lightmaps and offline material texture bakes. |
| Runtime interior capture/update (separate user-requested capability) | Separate requirement card / maintainer record | Not implemented/verified in baseline or the experimental offline worktree; offline static room probe capture does not implement or satisfy it. Do not claim completion or merge it into offline bake scope. Card creation/ID were not confirmed. |
| Future runtime on-demand generation/materials and unified multi-source asset lifecycle | Separate requirement card / maintainer record | User-confirmed goal includes all K-42 assets procedural and generated/loaded on demand. Runtime procedural material generation is a separate requirement; card creation/ID were not confirmed at this baseline. Existing manual asset/texture import and use is supported; the unified multi-source generation/streaming lifecycle is not verified/implemented. Do not describe targets as implemented or invent a card ID. |
| Durable entry points | [README.md](../../README.md) | Links and durable instructions only, not routine status. |

## 2. Labeling and status vocabulary

Use explicit markers in briefs, notes, reports and doc updates:

- **[F]** — source fact readable in a repository file or a cited evidence
  artifact (include path/command/artifact and, where useful, line range or
  hash).
- **[A]** — design assumption, proposal or freeze decision. It is not law, not
  a structural/fire/code certification, and not user approval unless an
  approval is explicitly recorded. A decision changed by review must be
  recorded as superseded or revised, not left ambiguous.
- **[U]** — unverified, unknown, unresolved or not yet tested. Unknown values
  stay unknown instead of being filled with invented defaults.

Status words must match the evidence:

- **Implemented / verified**: exact behavior or revision and scope are stated.
- **Prototype implemented, local checks only**: code exists and named local
  tests passed; it is not cross-platform CI verification, visual acceptance or
  deliverable acceptance.
- **Design proposal only**: is not implementation, even when specification is
  detailed.
- **In progress (uncommitted)**: work exists outside the committed baseline and
  must not be treated as integrated behavior.
- **Target / not yet implemented or verified**: goal or direction; state
  exactly which part exists and which part is unverified; must not be written
  as a current capability.

Do not:

- present a plan or requirement as already implemented;
- equate offline material baking/export (Infinigen exporter, Blender material
  bake) or fixed packaged PBR textures with runtime procedural material
  generation, or conflate lighting lightmap baking with material texture
  baking;
- conflate offline material texture bake/export, lighting lightmap bake,
  runtime/real-time fixture or direct lighting, and interior-mapping room
  cubemaps; they are different products with different producers, consumers
  and verification evidence;
- conflate environment/skybox/reflection cubemaps, shadow cubemaps, lighting
  lightmaps and window/interior room cubemaps captured for interior mapping;
  they have different producers, consumers and verification evidence;
- claim physical safety, structural, fire, accessibility, code or
  illuminance/lighting-standard compliance from per-room finish/ceiling/
  lighting design, Viewer captures, engine relative light units or geometric
  checks;
- treat a furniture AABB, bounding-box height, visual shadow, apparent
  proximity, material name or chunk membership as proof of real support
  contact; treat a small measured gap as contact without an explicit
  contact-surface query; or waive a floating tabletop as "wall-mounted"
  without its designed wall/anchor/bracket support and evidence;
- present prototype finishes, fixtures, lighting or lightmaps as a completed
  K-42 per-room interior design or acceptance;
- describe an offline static room capture/bake as runtime capture/update, or
  claim that a static captured cubemap represents dynamic objects, occupants,
  door or lighting state changes, exact parallax/depth or another room/window
  state that was not captured;
- claim package/exporter/loader/streaming integration for interior mapping
  from standalone Viewer scenes, authored fallback cubemaps or scripts not
  wired into the package generator and runtime;
- treat concept art as a dimensionally measurable drawing or construction
  document;
- treat text-only concept notes, a pure specification/parameter table or an
  engineering four-view/SVG schematic as concept art, or record a labeled
  exploratory draft as a Stage 2 PASS;
- accept author self-description ("done"/"approved"), a chat summary or a
  message/transfer receipt as a stage gate review or acceptance;
- treat headless tests, routine screenshot capture, pixel/luma metrics or
  offline renders as a substitute for actual Viewer visual verification;
- treat local focused tests, a single-platform run or a partial checklist as
  full verification or deliverable acceptance.

## 3. End-to-end stages

The standard sequence is:

`site/program (where applicable) → spatial structure freeze → concept art and consistency review → modeling → interior/furniture → rendering and visual verification → modular streaming verification → integration/verification/acceptance`

Exploratory work may happen early, but it must be labeled exploratory and must
not bypass a required gate. For buildings, concept art is never skipped even
when user approval is waived: the owning reviewer must still review visual and
structural consistency.

### Stage 0 — Site, program and planning feasibility (where applicable)

- **Inputs**: caller-supplied site grid/buildable cells and street edges,
  functional program with size ranges/target areas/adjacencies, planning
  scenarios and explicit assumptions, or an existing building grammar.
- **Outputs**: planning report or structured brief; explicit assumptions,
  unknowns and rejected/unresolved options. Site-first tools
  (`scripts/city_building/site_program.py`, `site_envelope.py`,
  `block_plan.py`, `land_use.py`, `population_demand.py`, `housing_demand.py`,
  `mobility.py`, etc.) are planning/prototype tools: they do not by themselves
  produce a general runtime building package. The single-storey Grand Tour
  site-first library demo is a specific demonstration, not a general exporter.
- **Responsibilities**: proposing author prepares the analysis; owning
  reviewer decides whether the site/program is sufficiently defined to enter
  structure design. The author must not invent surveyed parcels, setbacks,
  zoning, FAR, density or code compliance from diagrams or images.
- **Completion criteria**: inputs and assumptions explicit; unknowns preserved;
  footprint/program trade-offs recorded; all non-architectural claims marked
  unverified. Planning arithmetic is labeled as arithmetic, not a legal or
  code determination.
- **Freeze/change control**: planning assumptions are not frozen structure.
  If they change later, affected stages must be revisited and the change
  recorded.
- **Evidence and labels**: site/program inputs, reports and outputs tagged
  [F]/[A]/[U]; tests for planning tools are not a building acceptance claim.

### Stage 1 — Spatial structure freeze

This is the first binding gate for a building. "Structure" here means the
architectural/spatial organization frozen for downstream work: floors and
storey heights, slab/roof levels, footprint/outline topology, load-bearing
system concept and column/structural grid, functional rooms/areas/adjacency,
stairs/core/egress geometry, and door/window openings ("window spacing" is the
opening schedule and facade module constraints). For market buildings, the
structural freeze also covers stall boundaries, primary/secondary and
logistics circulation channels, and fixed structure at stall level (column
grid, load-bearing/fixed walls and openings). Stall interior design (business
type, counters, furniture, displays, finishes and lighting) is stage 4 scope,
not part of the structural freeze. It does **not** claim structural
engineering verification or code compliance.

- **Inputs**: site/program constraints from stage 0 (or a documented bounded
  grammar), existing prototype code/parameters to correct, reference research,
  and the runtime contract the building is expected to use.
- **Outputs**: versioned structure brief with a **frozen baseline table**:
  - coordinate system/units/origin and street-facing axis;
  - floors, storey heights, slab thickness/elevations, roof top;
  - footprint rectangles/outline, recesses/courtyards, exterior wall planes;
  - structural system concept and column grid (with explicit note that it is a
    design freeze, not structural calculation or certification);
  - room/space table with ids, uses, rectangles, areas, adjacency and doors;
  - stair/core geometry and principal circulation routes (geometric only, not
    an egress/code certification);
  - opening schedule: wall/floor, id, position span, sill/head, size, type,
    and whether interactive or static;
  - market stall structure (where the building has market stalls): frozen
    stall boundaries/ids and stall-level fixed structure (columns,
    load-bearing and fixed walls, openings), primary/secondary customer and
    logistics circulation channels with geometric clear widths/clear zones
    (geometric design freezes only, not structural-safety, fire or egress
    certification). Business type, counters, furniture and displays are not
    frozen structure by default (stage 4). Where a brief has not frozen stall
    boundaries/passages, list them as open [U] instead of inventing them or
    treating schematic stall contents as frozen. A prototype counter's chunk
    membership (for example in the `shell` chunk) is not by itself a
    load-bearing or structural-freeze classification;
  - facade design boundary: what decorative work may change and the allowed
    projection limit; what must never change;
  - runtime contract note: e.g. multi-storey packages (manifest versions 1–4
    with doors/stairs) versus single-storey site-first demo (manifest version
    5, static open entries, no doors);
  - interior mapping scope (if used): which room types/instances and window
    types are mapped, stable room/window identity keys (for example
    `roomType@buildingInstance` when implemented), probe placement
    constraints inside the frozen room volume, and the intended far/exterior
    appearance use versus real 3D interior use. This is a mapping scope note,
    not permission to alter frozen walls, openings, levels or room bounds;
  - unresolved items [U], source facts [F] and design decisions [A],
    including where the frozen table intentionally corrects prototype script
    conflicts.
- **Responsibilities**: author (spatial/architectural analysis) prepares the
  brief; the **owning/parent reviewer seat** reviews and confirms the frozen
  baseline and resolves conflicting proposals. Per the user's direct ruling of
  2026-12-25 23:03Z (recorded verbatim: "???????????????????
  ???????????????????????????????????"), the
  user's approval is not a required gate for concept art under current K-42
  policy; the exemption is sourced, not inferred, and does not waive the
  owning reviewer's structure freeze or later consistency reviews.
- **Completion criteria**: owning reviewer decision recorded; every frozen
  value is unambiguous; source facts versus assumptions versus unknowns are
  labeled; prototype-script conflicts are explicitly resolved; unavailable
  engineering verification is listed as [U]; downstream stages have an
  unambiguous baseline to consume. If interior mapping is planned, its scope
  and room/window identity mapping are recorded with the frozen baseline (or
  explicitly listed as open [U]); downstream stages must not invent keys or
  change frozen rooms/windows to fit a captured cubemap. For market buildings,
  stall boundaries, primary/secondary and logistics passages and stall-level
  fixed structure are recorded in the frozen table (or explicitly listed as
  open [U]); schematic business types, counters and furniture are not treated
  as frozen structure. No final modeling or facade work may treat an unfrozen
  assumption as frozen.
- **Freeze/change control**: frozen values change only through a recorded
  change request approved by the owning reviewer. The change record states
  what changed, why, who approved it, affected downstream artifacts
  (concept art, facades, geometry, metadata, tests, streaming contract) and
  required re-verification. Any structural or opening change found during
  concept art or modeling returns to this stage; it must not be silently made
  in a later stage. Superseded proposals must be visibly marked superseded
  (for example, the K-42 market brief's proposed interior column grid was not
  accepted; the frozen decision is a column-free interior, and that is not a
  structural-safety conclusion).
- **Evidence and update targets**: brief version/date and hash or committed
  path; cited source lines/tests; reviewer sign-off. Stage-1 summaries and
  limitations belong in this document; detailed implementation/evidence
  belongs in [procedural-city-building.md](procedural-city-building.md).
  Local-only briefs are not stable links for other environments.

### Stage 2 — Concept art and visual/structural consistency review

Concept art defines the visual direction for facades and finishes. It is a
concept, not a measured drawing. Images may be AI-generated, hand-drawn or
programmatic visualizations, but every image must carry explicit provenance
and limitations. This building concept-art gate applies to procedural buildings
(K-42 and later buildings). Other asset classes (for example non-visual
assets, materials or audio) are not forced through building concept art; they
follow their applicable asset lifecycle and record the stages required for that
asset class.

**What counts as concept art.** Concept art requires at least one actual final
concept-art **image file** (raster image or rendered image) that establishes a
visual direction for the building's appearance beyond the structural
specification. Programmatic original art/images (for example a script-rendered
concept illustration or facade/palette study) are valid concept art: AI,
hand-drawn and programmatic sources are all eligible when they carry a real
visual direction, provenance and a real visual and structural-consistency
review. The tool type does not decide eligibility. Text-only descriptions, a
pure specification or facade parameter table and an engineering four-view/SVG
line schematic are structural/specification artifacts; they may accompany the
gate but cannot stand in for concept art or be recorded as a Stage 2 PASS. A
concept-art image is still not a measured drawing or construction document.

**Formal Stage 2 PASS.** Recording "Stage 2 PASS" and allowing formal modeling
to proceed requires all of the following, verified by the owning reviewer
against the actual readable artifact files (not from an author report, chat
summary or message/transfer receipt):

- actual final image file(s) for **this building**, at a cited path, with
  SHA-256 of each image computed from the final file; another building's,
  superseded or unreadable evidence is invalid;
- the concept-art note recording visual intent, palette/material tokens,
  opening/layout conformance, deviations and unmeasurable items, provenance
  (tool/model/version, prompt/reference context where available) and
  license/usage status (unknown rights remain unknown);
- the images and note checked against the **same frozen structure version**
  (record the structure brief version/identifier/hash); images never change
  the frozen structure, and any structural change need returns to Stage 1;
- a real visual-inspection record covering the actual final image files
  (file identities/hashes and what was viewed); a vision-model pass is
  assistance, not the approval decision; a text note, specification table or
  four-view schematic alone has no visual-inspection basis;
- the owning reviewer's explicit formal decision (approve / revise / reject)
  with reviewer identity, date and reasons, citing the reviewed image hashes,
  note version and frozen structure version; structural consistency and
  deviations are recorded as part of that review.

Only such a recorded decision is a gate pass. Content that lacks an actual
concept-art image, visual inspection, provenance/usage status, hashes,
consistency review or formal decision is **not passed**, even if it was
described as ready or "approved" in a report.

**Exploratory drafts are not a gate pass.** Visual exploration, schematic
studies or trial modeling may happen before the gate, but they must be
explicitly labeled *exploratory draft — not Stage 2 approved* (with building,
frozen structure version if any, date and owner). An exploratory draft must
not be cited as Stage 2 PASS or as accepted downstream concept direction; must
not be used to dispatch or count formal modeling as the approved stage; and
must not override, replace or cover the frozen structure. There is no
"draft pass" status. Turning a draft into a concept-art candidate requires the
full gate (final image files, note, visual/structural review and owning-reviewer
decision); a later progress report never retroactively approves a draft.

**Gate failure, return and reopening.** When the required evidence is missing,
unreadable or belongs to another building or structure version, the owning
reviewer records Stage 2 as **not passed** and returns it (revise or reject)
listing the missing items; formal modeling must not start, and modeling
dispatched on that basis is stopped or recorded as blocked (any trial work
stays labeled exploratory). The concept-art author fixes the artifacts (new or
replaced final images with new hashes, updated note, new visual inspection)
and the reviewer records a new decision citing the final hashes. If the fix
requires changing frozen structure, it returns to Stage 1 first; the structure
change record updates the version, and affected concept art is re-reviewed
against the new version. Reopening a previously passed Stage 2 follows the
same full review, marks the prior decision superseded and records which record
is current; a prior PASS never silently carries over to new images or a new
structure version.

- **Inputs**: frozen structure brief and opening schedule; facade boundary and
  projection limit; design direction/references; provenance, license and
  privacy constraints. Prior facade text proposals are reference only unless
  approved as concept art.
- **Outputs**: concept art image(s) plus a concept-art note containing:
  - visual intent, palette/material tokens and element counts;
  - opening/layout conformance checklist against the frozen opening table
    (what the image visually shows versus what cannot be measured from it);
  - known deviations, simplifications and unmeasurable items (pixel ratios,
    exact dimensions/elevations, structural or code conclusions cannot be
    measured from the image);
  - source/provenance: tool/model/version and prompt/reference context when
    available, SHA-256 of each final image file, whether visible watermarks
    were retained (do not remove or misrepresent provenance);
  - vision-inspection record referencing the actual final files and the model
    used; a vision-model pass is assistance, not the approval decision;
  - license/usage status per actual evidence; unknown rights remain unknown;
  - owning reviewer decision (approve / revise / reject), revisions and
    reasons.
- **Responsibilities**: concept/visual author creates the images and notes and
  records provenance; the owning reviewer reviews **both visual quality and
  structural consistency**. Under current K-42 policy the user does not need
  to approve concept art, and future buildings follow the same owning-seat
  review; skipping concept art or this review is not allowed. Vision-capable
  models may assist review subject to privacy/cost rules, but must operate on
  cropped/target content and must not replace the reviewer's decision. Before
  any building proceeds to formal modeling or is counted as Stage 2 PASS, the
  owning/parent reviewer reads back the actual concept-art image files, note,
  hashes, provenance/usage status, visual-inspection record, structural
  consistency review and decision for the same frozen structure version, and
  confirms the evidence belongs to the current building. Author self-report,
  chat summaries and message/transfer receipts are not verification.
- **Completion criteria**: owning reviewer decision recorded; conformance and
  deviations recorded; images explicitly marked non-measurable; provenance,
  hashes and license evidence recorded; approved concept notes give enough
  visual direction for modeling without contradicting the frozen structure.
  The completion record is a formal Stage 2 PASS only when it meets the
  "Formal Stage 2 PASS" evidence above; otherwise the gate is recorded as not
  passed and returned/reopened as above. Exploratory drafts stay labeled
  exploratory and are not completion.
- **Freeze/change control**: approved concept art direction is frozen as the
  modeling reference for decorative appearance. Decorative changes that stay
  within the frozen structure and projection limit may be revised through the
  same concept review; any need to change outline, wall planes, levels, column
  grid, stair/core, opening positions/sizes or partitions returns to stage 1.
  Concept art never overrides the frozen structure table, and modeling must
  regenerate geometry from the table rather than tracing image pixels.
- **Evidence and update targets**: concept notes, image hashes, vision records
  and reviewer decision. Until committed or copied to a controlled repository
  path, they are local-only evidence; record them as such and do not present
  them as guaranteed stable links. Once integrated, link the stable location
  and update the evidence section of
  [procedural-city-building.md](procedural-city-building.md).

**Pre-modeling concept-art handoff check (copyable; fill from this building's
own files; any unanswered item means not passed and no formal modeling
dispatch):**

```text
Building / frozen structure brief version + hash:
Concept-art note path/version + author/date:
Images (one row per final image file; never reuse another building's row):
| image file path | SHA-256 (computed from final file) | visually inspected (who/how, record path) | role/scope | provenance + rights status |
| --- | --- | --- | --- | --- |
Opening/layout conformance and recorded deviations:
Structural change requests -> returned to Stage 1? (yes: change record path / no):
Unmeasurable items recorded as unmeasurable (not measured from image):
Owning reviewer visual + structural consistency decision (approve/revise/reject), reviewer/date, cited image hashes + note version:
Exploratory status (must be "formal PASS" before formal modeling dispatch):
```

This handoff gate is a **manual reviewer check**; no repository script
currently enforces it, and passing it is not claimed as automated validation.

### Stage 3 — Modeling and package export

- **Inputs**: approved frozen structure brief (stage 1); a recorded formal
  Stage 2 PASS decision for the same frozen structure version, citing the
  approved concept-art image hashes and note version (not an exploratory
  draft, self-reported pass or transfer receipt); generator source/CLI and tests,
  package/
  manifest contract for the building type, current material boundary (GEFS
  package PBR/texture maps and swatches, sourced from existing palette/pattern
  maps, manual textures, or offline material baking/export from a source asset,
  with the bake tool/version/settings and source provenance recorded; runtime
  procedural material generation is a separate unimplemented requirement),
  provenance for any manual/AI-sourced asset, and (where interior mapping is
  planned) the room/window identity mapping, capture/provenance records and
  binding plan from stage 4 or an explicit [U] that they are not yet
  available.
- **Outputs**: implementation changes in an isolated git worktree/branch;
  regenerated package(s) containing `building.stream`, OpenGEX chunk files,
  `building.json`, optional `building.visibility`, `.blend`, baked material
  texture maps and lighting lightmap artifacts where applicable (the two bake
  purposes are recorded separately); if interior mapping is included,
  per-room captured cubemap assets/provenance, material key bindings and
  room/window resource mapping as separate resources (kept distinct from
  material texture maps and lighting lightmaps), or an explicit statement
  that they are not yet packaged/integrated; metadata that truthfully states
  facade/system placeholders and limitations; focused tests and reproducible
  generation commands; recorded artifact hashes/scope; doc updates.
- **Responsibilities**: modeling implementer makes changes and runs focused
  checks; owning reviewer confirms frozen-structure conformance and facade
  boundary compliance. The implementer does not silently alter frozen
  geometry or openings to make a facade fit.
- **Completion criteria**: frozen dimensions and openings are generated
  parametrically and covered by checks; decorative work stays within the
  approved boundary; known visual limitations are recorded; any offline
  material bake/export records source tool/version/commit, bake resolution and
  settings, resulting maps and lossy/unsupported-feature limitations; package
  manifest/metadata match the actual building type and runtime contract;
  metadata does not claim runtime procedural materials; if interior-mapping
  resources are included in a package, the room/window keys, asset names,
  capture provenance and metadata are consistent and covered by loader/layout
  tests — standalone Viewer scene composition without exporter/loader
  integration must not be described as packaged support; targeted tests pass;
  regeneration reproduces the stated outputs for the stated configuration/
  machine (state exactly what was compared; Blender `.blend` files may be
  excluded from byte comparison with that limitation stated); work is
  committed only when authorized and the owning reviewer has a reviewable
  diff. This completion is modeling acceptance only, **not** final render,
  streaming acceptance or cross-platform verification.
- **Freeze/change control**: structure remains frozen; structure-affecting
  deviations go back to stage 1; decorative-only deviations go back to stage
  2 or are recorded as a modeling revision. Keep generator parameters/source
  as the source of truth instead of hand-editing generated outputs. Package/
  manifest changes require exporter, runtime, tests and
  [procedural-city-building.md](procedural-city-building.md) updates in the
  same change. Offline material bake/export for the packaged material boundary
  is allowed current preparation; do not fold the separate runtime-material
  requirement into modeling scope or claim it as implemented. Adding,
  removing or changing interior-mapping resource names, room/window key
  bindings or captured cubemap references is a package/resource contract
  change when integrated: update material binding, loader/exporter tests,
  documentation and re-verify; never mutate or silently substitute captured
  cubemap files without recording provenance.
- **Evidence and update targets**: generation commands, test outputs, package
  hashes, material bake/export records and map hashes, metadata, diff/commit
  and reviewer decision; if interior mapping is included, capture/encode
  provenance, face/package hashes, material binding and Viewer evidence kept
  separate from material-bake and lightmap records; [F]/[A]/[U] labels.
  Local/ignored build outputs are current-machine evidence only.

#### Reusable modeling verification principles

These principles come from K-42 modeling practice and apply to later
buildings. They refine the stage 3 completion criteria; they do not change
projection/collision values frozen for any building or add or waive any
approval gate.

1. **Use that building's frozen projection bound and collision contract.**
   Facade elements, door hardware and moving leaves (doors, windows, gates)
   must be checked against the projection limit and collision contract stated
   explicitly in that building's structure/appearance freeze. Read the numeric
   values from the building's own frozen table: a bound recorded for one
   building (for example a specific arm/facade projection value) is valid only
   for that building's frozen configuration and must not be generalized to
   other buildings. Elements that exceed the bound or violate the contract are
   non-conforming, not implicitly allowed.
2. **Swept motion, not just sampled poses.** For every declared opening/
   closing trajectory of a moving leaf, either give a mathematical or
   conservative continuous sweep proof, or state honestly that only discrete
   sample poses were checked and continuous motion is unverified. Five samples
   or a high-density sample set are not a continuous proof. Record these
   results separately rather than as one pass/fail: (a) 3D geometric
   intersection, (b) line-of-sight / projection occlusion, (c) exact clearance
   margins, and (d) real-world safety/fire/code compliance (not verified by
   these checks). A passing drawing check, sampled test or visual review is not
   a safety or code-compliance conclusion.

### Stage 4 — Interior and furniture

**Recommended path (user recommendation, current workflow):** interior and
furniture assets are recommended to be generated with **Infinigen Indoors**,
then have their procedural materials baked/exported offline to standard texture
maps, then be brought into GEFS's existing asset/package formats and verified
in the Viewer. This is the recommended path for the current workflow, not a
claim that the K-42 interior integration is complete. The distinct future
requirement is runtime procedural material generation (§1); it does not forbid
using Infinigen or offline material baking now.

If interior mapping is also adopted, an additional offline static-room capture
step runs only after the GEFS package's room geometry, per-room finishes,
furniture placement, lighting design and the required per-scene state
(for example day/night and luminaire on/off states) are stable and determined,
and its captured cubemap is a separate resource from the Infinigen material
bake and lighting lightmaps (see the offline interior-mapping subsection
below). It does not replace real interior/furniture geometry, collision or
routes, and it does not implement runtime interior capture/update. Changes to
finishes, lighting, fixtures, scene state or geometry invalidate affected
static captures and require re-capture/re-bake.

What is evidenced versus still unverified:

- **[F] Infinigen Indoors tool-side capability (local checkout only, not a
  stable repository link):** the local checkout at `D:\tools\infinigen`
  (commit `3a33ea7191a9cece395eb572ee6136643b3c2a80`, BSD-3-Clause per
  `LICENSE`/`pyproject.toml`) documents indoor scene generation with
  `infinigen_examples.generate_indoors` (single room, whole home, or an
  existing/predefined floor plan) and individual indoor asset generation with
  `infinigen_examples.generate_individual_assets` plus indoor mesh/material
  lists. Sources: `docs/source/HelloRoom.md`,
  `docs/source/GeneratingIndividualAssets.md`.
- **[F] Offline material bake/export behavior (same local checkout):**
  `docs/source/ExportingToExternalFileFormats.md` documents
  `python -m infinigen.tools.export` (or `--export` for individual assets)
  baking procedural materials into standard texture maps (it handles Albedo,
  Roughness, Normal and Metallicity; other procedural parameters are ignored)
  and exporting OBJ/FBX/STL/PLY/USDC. The same documentation states export uses
  a rendering engine, is slow and lossy with finite texture resolution,
  transparent/glass materials may have incorrect textures, and full-scene
  instancing is only supported for `.blend`/USDC. Record the actual tool
  version/commit, command, seed/config, resolution and resulting maps as
  evidence.
- **[U] GEFS-side integration is not yet verified:** exported Infinigen
  assets/maps are not yet demonstrated as a K-42 GEFS package. Conversion to
  the GEFS/OpenGEX chunk and texture-map layout, conformance to the frozen
  structure, placement into chunk residency, collision metadata, reproducible
  packaging and actual Viewer visual verification remain to be
  implemented/verified and recorded. The local Infinigen checkout also had
  uncommitted modifications when inspected; do not treat it as a fixed
  reproducible tool revision.

#### Per-room interior finish and lighting design (required)

This is a workflow requirement ([A]) for every in-scope room; it is not an
implementation or acceptance claim. The implementation guide's prototype
finishes, fixtures and lighting/lightmap behavior
([procedural-city-building.md](procedural-city-building.md), "PBR surfaces and
interior lighting") are [F] prototype evidence only; they do not establish a
K-42 per-room design, exported assets or Viewer acceptance. K-42 per-room
wall/floor/ceiling/lighting design records, exported assets and day/night
verification evidence are [U]. Engine light intensities are currently
relative engine units, not illuminance measurements ([F]
[lighting-units-research.md](lighting-units-research.md)).

For every in-scope room (generic room types may be grouped only when the
record states which rooms/instances share the design and why), items 2–5
below are the four required per-room elements (interior walls, floors,
ceilings/ceiling-mounted equipment and clear height, and natural/artificial
lighting); items 1, 6 and 7 are shared context that ties them to room
function/frozen constraints, day/night scene states and exportable assets:

1. **Room function and frozen constraints.** Room id/type, use and adjacency,
   visual/legibility intent, and the frozen values the design obeys (storey
   heights/slab elevations, walls, load-bearing elements/columns, wall
   openings, stair/core, room bounds and collision). Interior walls, floors,
   ceilings, ceiling-mounted equipment and lighting must not change frozen
   floor heights, load-bearing elements, wall openings or structure; any
   conflict returns to stage 1 rather than being resolved in stage 4.
2. **Interior walls.** Per-room wall finish for each relevant surface
   (paint/plaster, tile, panel, wainscot, skirting, exposed structure or a
   declared placeholder), material/texture/finish definition (base color,
   roughness, normal, metallicity or swatch; texture source/provenance and UV
   projection/assignment), how openings and facade boundaries are respected,
   and which finish geometry/maps are exported versus omitted or [U]. Wall
   finishes must not move or replace frozen walls or alter collision.
3. **Floors.** Per-room floor finish (for example hardwood, vinyl, tile,
   epoxy or a declared placeholder), material/texture/finish, thresholds and
   transitions between rooms, relation to the actual deck/chunk and existing
   collision, and exported finish geometry/maps versus [U].
4. **Ceilings, ceiling-mounted equipment and clear height.** Per-room ceiling
   design (exposed slab, finished ceiling, soffit/coffer/suspended treatment
   or declared placeholder), visible ceiling-mounted equipment/services
   (luminaires, panels, grilles/diffusers and similar as applicable),
   material/texture/finish, and the resulting **clear height** relative to
   the frozen floor/slab elevations. Record the designed clear height, what
   occupies the ceiling zone, and a geometric check against frozen storey
   height, structure, openings and stair headroom. This is a geometric design
   check only, not a structural, fire, code, accessibility or building
   services compliance assessment; it must not change frozen storey heights or
   structure.
5. **Natural daylight and artificial lighting.** Per-room daylight intent
   through the frozen window/opening schedule (orientation, shading/glazing
   assumptions and any prototype glazing approximation) and artificial
   lighting design: luminaire schedule (type, position/mounting,
   room/instance/chunk association, fixture geometry and emissive
   appearance), the actual light sources used by the renderer (for example
   area/spot/point emitters per luminaire, with color/intensity in engine
   relative units or a documented calibration), and which contributions are
   real-time direct/fixture light versus offline lighting lightmap bake. Do
   not claim illuminance, uniformity, glare, color-rendering or
   lighting-standard compliance.
6. **Day/night and other required scene states.** Define each required scene
   state for the in-scope rooms (at minimum day and night where applicable,
   plus any requested artificial-lighting on/off/dim, sun/time, door or
   occupancy state) in terms of sun/sky/window daylight, artificial
   luminance/fixtures and runtime configuration. Record which states are
   required, how each state is represented in exported data and rendered
   (real-time, offline bake or both), and which states remain [U].
7. **Exportable assets and bake/real-time path.** Map every designed finish,
   luminaire and state to actual exportable assets and GEFS/Viewer
   consumption: exported chunk/OpenGEX geometry, material/swatch/PBR texture
   maps (offline Infinigen Indoors or Blender material bake/export or another
   approved preparation is permitted and distinct from lightmaps and runtime
   procedural materials), fixture/light records and runtime light parameters,
   and optional offline lighting lightmap bake
   (`--bake-lighting`/`--bake-door-window`, distinct lighting data). Record
   what is real-time versus baked, what is scene-state dependent, tool/
   version/commit, seed/config, texture/lightmap resolution,
   provenance/license and lossy/unsupported limitations. Do not confuse these
   assets with interior-mapping room cubemaps or claim runtime procedural
   material generation.

**Market stalls and business-type interior design.** For market buildings,
stall interior design belongs to this stage and is designed inside the frozen
stall boundaries, primary/secondary customer and logistics channels, and
stall-level fixed structure (columns, load-bearing/fixed walls, openings) from
stage 1. For each in-scope stall, the interior design decides the business
type/trade, interior counter(s) and layout, fixtures/furniture, displays and
goods, materials/finishes and lighting (including day/night states via item
6). Design must differ substantively by business type—for example display,
storage and service needs of produce, dry goods, crafts, books or seafood are
not interchangeable—rather than repeating one schematic counter. It must
obey the frozen stall boundaries, passages and structure; any need to change
a stall boundary, passage or fixed structure returns to stage 1. Schematic
business types, counters or furniture in a structure brief, concept art or
prototype code are not frozen structure by default. If prototype code places
a counter inside the `shell` chunk (or another structural/base chunk), that
chunk membership alone does not make it load-bearing or frozen structure;
record its function/ownership separately. Record the business-to-stall
mapping (stall/room id, business type, rationale and constraints), the
per-stall verification evidence (conformance to frozen boundaries/passages/
structure, route/collision checks, per-stall/business-type Viewer coverage),
and label business/functional suitability and operational constraints as
[A]/[U] unless actually verified; never claim code, fire, structural or
operational compliance. K-42 current status for this item is [U] (§4).

- **Inputs**: modeled package/structure, room program/adjacency and metadata,
  per-room interior finish and lighting design requirements covering every
  in-scope room: spatial function and frozen constraints; interior wall,
  floor and ceiling/finish design including ceiling-mounted equipment and
  clear height; natural-daylight and artificial-lighting requirements
  including luminaire schedule and actual light sources; required day/night
  (and other) scene states; exportable-asset expectations and the chosen
  offline bake/export and/or real-time rendering path; material/texture
  provenance; collision/residency policy (required floor chunk versus
  optional non-colliding detail), accessibility/legibility limitations,
  frozen structure/room geometry that generated interiors must conform to,
  and for market stalls the frozen stall boundaries, primary/secondary and
  logistics passages and any recorded business-to-stall mapping or open [U],
  provenance/version/license for any source tool or asset (including
  Infinigen Indoors when used), and (where interior mapping is used) stable
  room/window identity mapping, a package with `building.json`/`.blend`,
  probe placement/clearance constraints, capture tool version and
  render/capture settings, and the intended far/exterior versus real-interior
  use.
- **Outputs**: generated or sourced interior/furniture/fixtures (for the
  recommended path, Infinigen Indoors source `.blend`/renders plus baked and
  exported mesh/texture maps and the bake/export record); a per-room interior
  finish and lighting design record covering walls, floors, ceilings/
  ceiling-mounted equipment and clear-height check, natural/artificial
  lighting with luminaire schedule and actual light sources, required
  day/night scene states, and exportable-asset/bake-versus-real-time mapping;
  exported wall/floor/ceiling finish meshes and material/PBR texture maps,
  ceiling/equipment geometry, fixture/light records, day/night state
  configuration, and offline material-bake/export and (where used) offline
  lighting lightmap bake records kept separate; converted GEFS asset/package
  content in chunk placement, collision bodies and metadata, updated
  routes/capsule checks where affected, notes distinguishing schematic
  placeholders from production-ready assets, for market stalls the
  business-to-stall mapping and per-stall interior design/verification
  records, and (where interior mapping is used) captured room cubemap
  faces/provenance, material key bindings and
  evidence of Viewer far/exterior and interior use, with any
  package/streaming integration marked implemented or [U]. Record where
  Infinigen output was processed/converted and what remained unverified.
- **Responsibilities**: interior implementer authors/builds the per-room
  finish/lighting design and assets, runs generation/export/bake with recorded
  tool version/seed/config, integrates into GEFS package/chunks, and verifies
  collision/residency; for market stalls, records business-to-stall mapping
  and per-business stall interior design/verification, keeping schematic
  contents distinct from frozen structure; where interior mapping is used,
  the interior-mapping author captures/encodes/binds the room cubemap and
  records scope, probe, versions, hashes and limitations. Owning reviewer
  checks per-room completeness of the four elements, functional fit,
  legibility, conformance to frozen structure (including that storey heights,
  load-bearing elements, wall openings and structure are unchanged),
  clear-height geometric check, provenance/license, placeholder status,
  day/night state coverage, market stall boundaries/passages and
  business-to-stall mapping/design conformance (including substantive
  differences by business type and that schematic types, counters, furniture
  or `shell`-chunk membership are not treated as structural freeze), that
  material-bake, lighting-lightmap, runtime-lighting and cubemap resources and
  claims are kept distinct, and that no safety, fire, code or illuminance
  compliance is claimed.
- **Completion criteria**: in-scope rooms have the documented interior
  content; every in-scope room has an explicit per-room design record
  covering interior walls, floors, ceilings/ceiling-mounted equipment and
  clear height, and natural/artificial lighting (luminaires and actual light
  sources), with room function, materials/textures/finishes, day/night scene
  states, and exported assets plus bake-versus-real-time mapping recorded; the
  recommended Infinigen Indoors + offline bake/export path was used and
  recorded, or a documented alternative/deviation is approved; generated/
  exported assets and texture maps are tied to the frozen structure and GEFS
  package contract; tool version/commit, seed/config, bake resolution/
  settings, license/provenance and known export limitations recorded;
  collision/residency behavior is verified (required furniture blocks when
  resident and releases with its chunk; non-colliding detail is declared and
  does not claim collision); placeholder versus finished status recorded for
  finishes, fixtures, lighting and scene states; ceiling/equipment clear-height
  geometric check recorded without changing frozen storey heights, load-
  bearing elements, wall openings or structure; affected routes/capsule
  sweeps pass; Viewer visual verification for each in-scope room and required
  day/night state is covered in stage 5 (or explicitly recorded as [U]/not
  yet verified); for market stalls, business-to-stall mapping and per-stall
  interior design records exist (business type, counters/layout, fixtures,
  displays, finishes, lighting) with substantive differences by business type,
  conformance to frozen stall boundaries/passages/fixed structure is verified,
  and functional suitability/unverified items are labeled honestly; if
  interior mapping is used, the offline interior-mapping
  completion criteria below are met, otherwise record that it was not used;
  no claims of capacity, accessibility, structural/fire/code compliance or
  illuminance/lighting-standard compliance are made. Infinigen renders or
  test output do not by themselves prove GEFS Viewer integration or
  acceptance; the stage-4 support/contact report is also PASS for the exact
  package hash before stage 4 can close.
- **Freeze/change control**: interior/furniture/finishes/ceilings/lighting
  must not change frozen walls, openings, columns, load-bearing elements,
  storey heights, levels or stair/core; if any design needs such a change,
  return to stage 1. For market stalls, interior design must not alter frozen
  stall boundaries or primary/secondary/logistics passages; such changes
  return to stage 1. Schematic business types, counters or furniture are not
  frozen structure and must not be cited as structure; a counter's `shell`
  or other chunk membership is not structural classification. When Infinigen
  Indoors generates its own floor plan, it
  must be constrained to the frozen structure (for example by supplying a
  predefined floor plan or by placing individually generated assets; the
  integration option is [U] until verified); never replace the frozen
  structure with a generated floor plan. Changing collision policy or moving
  objects between chunks requires runtime tests and updated evidence in
  [procedural-city-building.md](procedural-city-building.md). Material bake/
  appearance/finish/lighting/day-night changes follow stage 5 material/render
  rules; changing the bake/export tool, resolution, mapping, luminaire
  schedule, actual light sources or scene-state definition is versioned and
  re-verified. If interior mapping is used, geometry/furniture/finish/
  lighting/fixture or scene-state changes invalidate affected static captures
  and require re-capture/re-bake/versioning; capture rig, probe, encoder or
  material-binding changes are versioned and re-verified.
- **Evidence and update targets**: interior metadata, per-room finish/
  lighting design records, luminaire schedule/actual light-source records,
  day/night state definitions, Infinigen version/commit and generation/bake/
  export commands and configs, map hashes/resolution, placeholder/final
  inventory, license/provenance records, GEFS integration diff/tests, Viewer
  capture links where relevant, for market stalls business-to-stall mapping,
  per-stall design and verification records and function/unverified labels,
  revised limitations; where interior mapping
  is used, capture/encode provenance, face/package hashes, material binding
  scenes and Viewer verification evidence, kept separate from material-bake
  and lighting-lightmap evidence. Local-only tool checkout or build outputs
  are current-machine evidence only.

#### Post-export furniture support/contact gate (required; stage 4 to 5/6)

Run this gate on the **final stage-4 export**, after all furniture and interior
geometry is integrated, and before formal stage-5 visual verification or
stage-6 streaming verification. The report and every later stage must identify
the same package hash; any geometry or placement change invalidates the
affected results and requires re-export and re-review. This is a geometric
contact check, not a load-capacity, structural-engineering, fire, code,
accessibility, collision, egress or door-sweep certification. Existing door
sweep and fire-claim boundaries do not change.

- **Inventory and grouping.** Inventory each placed furniture item and each
  furniture/fixture assembly that can carry or transfer load. Give every item
  and component a stable id and classify its support intent. Record all parts
  of an assembly and the intended support links as a directed chain to a
  fixed support. Validate the assembly, not every mesh part independently:
  for example, a table top may be supported by its legs and the legs by the
  floor; an object on the tabletop is supported by the tabletop and need not
  touch the floor. A seat, bench, counter or reception desk is a functional
  item and cannot be relabeled as decorative to bypass the gate.
- **Coordinate frame and contact tolerance.** Evaluate the final exported
  geometry, including applied object/instance transforms and evaluated
  modifiers, in one building-local frame: metres, X/Y horizontal and Z up
  (`XYZ_Z_up`); convert all parts into that frame before comparing them.
  A 0.002 m tolerance is only a broad-phase/numeric uncertainty margin for
  finding candidate pairs. Any positive surface gap, even one smaller than
  0.002 m, is **not a passing contact**: record it as REVIEW/FAIL and repair
  and re-export; the allowed geometric gap for PASS is 0.000 m. Passing
  requires a narrow-phase
  query of the actual evaluated mesh surfaces to establish touching or
  physically coherent bearing contact, with the contacting object ids,
  surface/face ids and a witness point (and measured gap/overlap) recorded.
  AABB overlap/proximity may nominate candidate pairs only; it cannot be the
  contact proof. Visible shadows and rendered appearance are not contact
  evidence.
- **Support chain and accepted endpoints.** Each functional item's load path
  must terminate at a designated floor/ground, fixed wall/structure through
  its real mounting hardware, or an explicitly identified furniture support
  surface such as a tabletop or shelf whose own chain is verified. Parts
  within an assembly may be supported transitively; do not require every
  tabletop, shelf or decorative component to contact the ground directly.
  Verify that nominated surfaces actually meet in the final geometry; a
  support declaration alone is not proof.
- **Intent classes and exceptions.** `floor_supported` requires a contact
  chain to the floor/ground or another verified fixed base. `supported_on`
  names the supporting object's actual top/bearing surface and continues its
  chain. `wall_mounted` requires actual contact through the designed bracket,
  cleat, fastener or other mounting geometry to the wall; merely being near a
  wall does not pass. `suspended` requires a documented ceiling/beam anchor
  and physical connection through the hanger/rod/chain; a gap or shadow is
  not an anchor. `decorative_attached` remains physically attached to its
  declared host/support. A genuinely intentionally-floating non-functional
  art/VFX prop is an exception only when it is explicitly excluded from
  furniture/function, has a design rationale and reference, exact object ids,
  owner and owning-reviewer approval in the report; this exception cannot
  cover furniture, a tabletop, counter, bench or reception desk, nor turn an
  unverified wall mount into a pass. For each exception record its class,
  rationale, evidence and reviewer; no silent/blank/`unknown` exemption is
  allowed.
- **Current automation boundary and data contract.** The current generator
  exposes building-local `Box` bounds/materials grouped by chunk, and package
  metadata records rooms/routes/walls; it does not provide stable furniture
  object/part ids, support-surface labels, mount/anchor geometry relations or
  intended support chains. Materials, chunk names, AABB height or arbitrary
  touching box pairs cannot safely infer those semantics. Existing layout,
  collision, route and export checks do not test furniture bearing contact.
  Existing positive/non-empty box-bound checks and package/collision/route
  checks remain useful for those separate claims only; they are not this
  support gate's automated portion.
  Therefore a reusable automatic checker is **blocked** for current outputs;
  no automated support PASS is claimed. Until the data contract is present,
  the author must create the inventory/support-chain report from the final
  evaluated export, and the owning reviewer must inspect the actual mesh
  surfaces/contact locations in the authoring scene or an equivalent
  geometry inspection—not just a render or bounding boxes. If object identity
  or contact cannot be resolved, the result is BLOCKED, not inferred.
  Enabling an automated checker requires exported, stable per-instance
  furniture ids; component-to-assembly membership; support-intent and
  support-target ids; semantic bearing/mounting surfaces (including anchors);
  transforms/units/axis and evaluated geometry identity; and machine-readable
  contact evidence/results. A checker can then validate schema/references,
  support-graph completeness and narrow-phase mesh contact; visual appearance
  and whether an exception is justified remain reviewer decisions. Update
  the exporter/package contract and focused geometry/contact tests before
  claiming automation.
- **Report, decision and repair.** Emit a per-package report containing the
  package hash, generator/exporter and tool versions, coordinate convention,
  tolerance, every item/group and intent class, all links in each support
  chain, contact witnesses or explicit exception evidence, unresolved
  limitations, author and reviewer, and a final PASS/FAIL/BLOCKED decision.
  On FAIL, repair the source placement/geometry or support chain, regenerate
  and re-export, then repeat the affected geometry/contact review; record
  superseded report/package hashes. Stage 5/6 must use only the package hash
  whose gate report is PASS. A camera view may reveal a concern but cannot
  replace this geometric check; the stage-5 visual review remains a separate
  gate.

#### Offline interior-mapping (static room cubemap) capture and bake

This subsection defines the offline preparation path when window/interior
mapping is used. It is a **target/experimental path**, not a baseline
capability. In baseline `4c8bc720` there is no interior-mapping material
attribute, room cubemap provider, capture/encode/compose script or packaged
room-cubemap asset; only generic environment/skybox/shadow cubemap support
and a generic (currently commented out in the PBR fragment shader) parallax
helper in [`Asset/Shaders/HLSL/functions.h.hlsl`](../../Asset/Shaders/HLSL/functions.h.hlsl)
exist, and that helper is not interior mapping. Baseline window/streaming
behavior is documented in [procedural-city-building.md](procedural-city-building.md):
interior chunks unload on leaving and the Viewer does not infer occlusion
from distance or view angle, so a distant window/entrance may show no
interior. Offline capture does not fix that by itself; package/streaming
integration and near/far switching remain separate work.

**Keep resource types distinct.** Use these names in records and labels:

- **Environment/skybox/reflection cubemap**: outdoor IBL/skybox/radiance and
  shadow cube-array data already handled by the baseline renderer and
  shaders; it is not a room interior capture.
- **Lighting lightmap**: offline Cycles lightmap bake
  (`--bake-lighting`, `--bake-door-window`, [`scripts/city_building/lightmap.py`](../../scripts/city_building/lightmap.py))
  attached to geometry/materials. It is lighting data, not an interior view
  or interior material.
- **Interior-mapping room cubemap**: six faces captured offline from one
  static room probe (or an authored fallback), stored as an interior cubemap
  asset and bound to window/glass or interior-IBL material parameters. This
  is the only resource called interior mapping here. It is also distinct from
  offline material texture bake/export (Infinigen/Blender albedo/roughness/
  normal/metallicity maps recorded in stage 3/4).

**What exists on feature/worktree evidence only (not baseline):**

- **[F] Feature commit** `52d5cff50f4180d8951854b6d8360024d1997ea5`
  ("feat: add interior/window cubemap IBL support", parent
  `7133eb63d13d58924314df3e0f31a013defaa5b9` = `origin/master` at inspection;
  on branches `feat/window-interior-cubemap`,
  `verify/walkup-runtime-streaming` and
  `docs/interior-mapping-future-options`, not in baseline `4c8bc720` nor
  merged `origin/master`) adds the shared CPU provider
  `Framework/SceneGraph/InteriorCubemap.hpp` (six faces in skybox order
  `+X,-X,+Y,-Y,+Z,-Z` = `posx,negx,posy,negy,posz,negz`; square power-of-two
  linear RGBA16F faces with complete box-filtered mip chain and preserved
  alpha; `InteriorCubemapCache` keyed by `roomType@buildingInstance` with LRU
  lifetime), `SceneResourceLoader` captured-asset loading over `IAssetReader`,
  material parameters `interior_cubemap_mode` (bit 0 interior IBL, bit 1
  window/glass interior view), `interior_cubemap` name and
  `interior_cubemap_intensity`, a separate `interiorCubemaps` cube-array
  binding (`t12`) kept separate from exterior `skybox` (`t10`),
  `GEFS_INTERIOR_CUBEMAP` / `GEFS_INTERIOR_CUBEMAP_SOURCE` /
  `GEFS_INTERIOR_CUBEMAP_EXT`, and design doc
  `docs/architecture/window-interior-cubemap.md` (exists on those branches,
  not in baseline). Its shipped `apartment`, `shop` and `stockroom` faces are
  **deterministic authored fallbacks**, not captures from procedural-city
  geometry/furniture. The feature branch also changes shaders/RHI/loader/tests
  and is not merged or cross-platform verified at this baseline.
- **[F] Uncommitted evidence in worktree `window-interior-cubemap`** (branch
  `feat/window-interior-cubemap`, local only): offline capture script
  `scripts/capture_room_probe.py` (run under Blender; opens the package's
  `building.blend` and never saves geometry/furniture/materials/lights;
  currently requires a `walkup`/`masonry` package and ground-floor living
  room `home0_0_living`, probe inside room bounds with >= 0.5 m clearance;
  keeps collections `shell, floor0, detail0, stair0`; hides upper-floor lights
  above 3.0 m; adds a capture-only emissive daylight card not saved to the
  package; renders six 256x256 Cycles CPU faces at 128 samples with denoising
  and Standard view transform; optional magenta leak-sentinel pass; writes
  `capture.json` with package/room/probe/render/face hashes), encoder
  `scripts/encode_room_probe_cubemap.py` (horizontal flip per face to the
  Z-up hardware cube layout; writes
  `Asset/Textures/InteriorCubemaps/<key>_<face>.png` and
  `<key>.provenance.json` with face hashes/stats, leak check and an optional
  octahedral candidate; requires Python with numpy/Pillow), scene composer
  `scripts/compose_walkup_cubemap_scenes.py` (copies `city_*.png` maps and
  writes Viewer OpenGEX scenes; exterior scenes load only `shell` with window
  glass `interior_cubemap_mode=2` and an explicit daylight light proxy;
  interior scenes load `shell,floor0,detail0` with
  `interior_cubemap_mode=1`), one captured probe key
  `apartment@walkup-sample` (room `home0_0_living`, probe
  `(3.0,2.2,1.55)`, source package
  `walkup-final-merged-20261225/walkup`, package/face/provenance hashes,
  256x256 faces), and standalone scenes
  `Asset/Scene/interior-ibl-walkup-probe.ogex` /
  `Asset/Scene/window-view-walkup-probe.ogex`. These files are uncommitted,
  not in baseline, and not wired into `scripts/generate_city_building.py` or
  `scripts/city_building`.
- **[A]/[U] Research options** on `docs/interior-mapping-future-options`
  commit `5f2e340b095bfaa5d8389c2a3e2ba4fc0ac31512` (recorded in
  `window-interior-cubemap.md` on that branch): octahedral encoding,
  five-face 2D projection, interior lighting/night appearance, window
  shutters/parallax, glass color/refraction, sunlight overlay, layered
  "3D print" interiors, and an indoor probe distance/energy investigation.
  None is implemented, verified or acceptance. The encode script's optional
  octahedral candidate is a measurement candidate only; the standard
  six-face cubemap remains the default asset path.

**Offline capture/bake procedure and gates (manual authoring path; no
automatic package bake/export command is defined):**

1. **Scope and dependencies.** Record in stage 1/4 which building/instance,
   room ids or room types, window types/materials and probe positions are
   mapped, and whether the use is far/exterior window appearance, interior
   IBL, or both. Capture from the stable GEFS building package built from
   frozen structure plus approved interior/furniture (including converted
   Infinigen Indoors assets; capturing the raw Infinigen scene alone is [U]
   and would not match the GEFS package), the approved per-room wall/floor/
   ceiling finishes, luminaires/actual light sources and the required
   scene-state configuration. **Do not capture until lighting is stable and
   each required per-scene state (at minimum day/night where applicable, and
   luminaire on/off or other configured states) is determined and
   reproducible in the package.** Capture during lighting or scene-state
   iteration is invalid; any later finish, fixture, light, scene-state,
   furniture, door or geometry change invalidates affected captures and
   requires re-capture/re-bake/versioning. A static capture represents one
   determined state; if multiple day/night states are required, record which
   state was captured and capture each other required state separately after
   it is stable, or mark it [U] (do not present one state as covering another).
   The current capture script hard-codes walk-up/masonry/`home0_0_living`
   assumptions; K-42 library/market or other rooms require reviewed
   generalization [U].
2. **Capture (offline static bake).** Run the Blender-side capture with
   recorded Blender version/commit, package `building.json`/`building.blend`
   hashes, room id/bounds, probe position/clearance, face size, samples, view
   transform, capture-only objects and collection set. Verify the probe is
   inside the frozen room and clear of walls/furniture, and that package
   files are unchanged after the run. The capture represents one static
   state: it cannot represent moving/dynamic objects, occupant/equipment
   state changes, door animation or changing lights. Any such requirement is
   [U] and belongs to the separate runtime capture/update task.
3. **Encode and pack resources.** Encode the six faces into the standard
   Z-up cube layout under a stable key (`roomType@buildingInstance` once that
   key scheme is integrated), keep provenance with per-face hashes, package
   hashes, capture/render settings and leak-sentinel outcome, and verify
   face presence, RGBA/alpha, orientation and mip/format validation. Record
   encoder tool versions (Python/numpy/Pillow) and output asset hashes. Do
   not overwrite an existing captured asset without versioning and recording
   prior hashes; do not silently substitute a captured asset for the authored
   fallback.
4. **Material and resource mapping.** Bind the key to room/window material
   parameters (`interior_cubemap_mode`, `interior_cubemap`,
   `interior_cubemap_intensity` where the feature branch is present) and
   record the mapping from room/window identity -> key -> asset files ->
   package revision. Interior IBL must remain isolated from exterior skybox
   IBL; window-transmitted daylight is a separately controlled effect. The
   current composer and scene files are standalone Viewer evidence with
   manual asset-tree copies; packaging the key/resource mapping into
   `building.json`/`building.stream` and package export/loader tests is not
   implemented/verified [U]. Do not claim automatic export/bake or runtime
   streaming support.
5. **Far/exterior use versus real 3D interior/near use.** A captured cubemap
   may supply distant/exterior window appearance only where real interior
   geometry is not resident or is deliberately not rendered (baseline manifest
   v5 distant windows can show no interior when the floor unloads; see
   [procedural-city-building.md](procedural-city-building.md)). Real 3D
   interior chunks remain authoritative for entering, collision, routes,
   furniture and close views; interior mapping must not replace collision or
   permit unloading required interior chunks. Automatic near/far switching,
   fade/transition rules, residency-linked key selection and per-window
   mapping are not implemented or verified [U]; the feature worktree's
   separate exterior shell-only and interior scenes are manual evidence, not
   an integrated switch. Any switch must be verified with stage 6 streaming
   and stage 5 Viewer routes before it is claimed.
6. **Limitations to record.** Record the room/probe count (current evidence
   has one captured key; a single cubemap has no parallax/view-dependent depth
   beyond sampling, so nearby windows and oblique angles can be wrong),
   resolution, static-only content, capture-only daylight card versus runtime
   lighting, lack of captured rooms beyond `apartment@walkup-sample`,
   authored-fallback status for other keys, unresolved indoor IBL
   energy/brightness (probe distance/energy investigation is open), and
   platform/backend verification status. Optional methods (five-face 2D
   projection, parallax shutters, layered 3D-print interiors, octahedral
   default) are research options, not current capability.

- **Responsibilities**: interior-mapping author captures/encodes/binds and
  records scope, tool versions, hashes, probe clearance and limitations;
  owning reviewer checks frozen-structure conformance, provenance/license,
  resource-type separation, static-vs-runtime boundary and that no
  geometry/collision/furniture was changed; rendering and streaming reviewers
  verify Viewer/route evidence.
- **Completion criteria for this offline path**: mapping scope/key map and
  package identity recorded; capture input package hashes identify the exact
  revision and are unchanged after capture; probe/bounds/clearance checks
  pass; six-face layout/size/format/alpha/mip validation passes; no missing,
  black or magenta-leak face; provenance includes tool/version, render
  settings, package/face hashes and leak result; material binding and
  interior/skybox isolation verified in actual Viewer captures (stage 5);
  package/streaming integration and far/near switching are either implemented
  with loader/streaming tests and evidence or explicitly marked not
  implemented/[U]; static-only/dynamic-object limitation and unresolved IBL
  energy recorded; no claim of runtime capture/update or runtime procedural
  materials. If required integration or verification is missing, the work is
  incomplete and blocked at the responsible stage, not accepted.
- **Blockers and next steps (explicit, not silently implemented)**: (a) K-42
  and non-walkup/other-room capture is blocked on generalizing the capture/
  encoder invocation and validating probe/room selection across building
  types and packages — owner: interior/city-building implementer; next step:
  reviewed script generalization and a captured K-42 room after its interior/
  furniture is stable. (b) Package/streaming integration is blocked on
  exporter/manifest/loader schema for room/window keys, resource packaging and
  a near/far or exterior-only residency/selection rule — owner:
  CityBuilding exporter/runtime + renderer; next step: design + code + tests,
  not just a composed scene. (c) Baseline rendering lacks the feature
  branch's interior-cubemap material/loader/RHI support; using it requires
  merging or implementing those engine/Viewer changes with cross-platform
  verification — owner: rendering/RHI implementer; next step: review/merge
  the feature branch or a replacement. (d) Runtime interior capture/update is
  a separate requirement/task with no implemented design here — owner:
  maintainer/requirement card; next step: separate design/evidence, not a
  static bake.
- **Freeze/change control**: capture/probe/rig/encoder/material-binding
  changes are versioned and re-verified; geometry/furniture/wall-floor-ceiling
  finish/luminaire/actual-light/lighting/day-night scene-state changes
  invalidate affected captures and require recapture/re-bake; capture only
  after lighting is stable and the captured per-scene state is determined;
  never change frozen walls/openings/levels/room bounds or collision to fit a
  cubemap; changing the mapping method (2D projection, parallax, layered
  capture, runtime update) needs a design/requirement decision and updates
  this workflow, tests and evidence; runtime capture/update remains a
  separate task.
- **Evidence and update targets**: capture directory (`capture.json`), raw
  faces and hashes, leak-pass results, encoded assets/provenance, scene/
  material files and diffs, Viewer captures, test results, and local-only
  labels. Update `procedural-city-building.md` implementation/limitations
  when integration or behavior changes; update
  `docs/architecture/window-interior-cubemap.md` on branches where it exists;
  keep this workflow's stage/status/boundaries accurate. Local worktree or
  ignored build artifacts are not stable repository links.

### Stage 5 — Rendering and visual verification

- **Inputs**: modeled/interior package(s), per-room interior finish and
  lighting design records (walls, floors, ceilings/ceiling-mounted equipment
  and clear height, natural/artificial lighting with luminaire schedule and
  actual light sources, required day/night scene states), the stage-4
  furniture support/contact report with PASS for the exact package hash,
  approved
  concept/appearance direction, offline-baked material texture maps from
  stage 3/4 where used (kept distinct from lighting data), lighting/bake
  options if used (offline Blender lightmaps) and their bake/real-time
  boundary, exported finish/fixture/light assets and scene-state configuration
  if any, any interior-mapping room cubemap assets/provenance and material-
  binding scenes where used (kept distinct from environment/skybox/shadow
  cubemaps, material texture maps and lighting lightmaps), a Viewer build and
  target backend, capture plan (covering each in-scope room and required
  day/night state), and exact revision/package identities.
- **Outputs**: offline Blender previews/renders if requested; native Viewer
  captures (cropped to the target window/region per privacy rules) covering
  each in-scope room and its required day/night (and other) scene states,
  including interior wall/floor/ceiling finishes, ceiling-mounted equipment
  and visible clear-height relationships, natural daylight and artificial
  lighting/fixtures/actual light sources, plus any Viewer state-configuration
  or capture logs; optional offline material bake/export artifacts recorded
  under stage 3/4; optional offline lighting lightmap artifacts (separate from
  material texture maps) and a record of which lighting is baked versus
  real-time; where interior mapping is used, Viewer captures of the exterior
  window view (and interior-IBL view if applicable), cubemap-on/off or
  fallback comparison, asset-read logs and provenance kept separate; trace
  logs; visual review notes with findings, limitations and pass/fail for the
  reviewed rooms, day/night states, views and routes.
- **Responsibilities**: rendering/visual implementer runs exports/renders/
  captures for the in-scope rooms and day/night states and records
  environment/options; the owning reviewer performs actual visual review of
  the final room/state images/captures against the per-room design record
  (vision-model assistance must record the real model/inputs/results, and the
  reviewer remains accountable). Crop unrelated content before any external
  vision service; never upload unredacted private evidence.
- **Completion criteria**: the stage-4 furniture support/contact gate is PASS
  for the exact package under review; actual Viewer walkthrough captures/views
  exist for the specified build/backend/route and were visually inspected, not merely
  produced; for every in-scope room, actual inspected Viewer captures cover
  the required day/night (and other configured) states and verify the per-room
  interior walls, floors, ceilings/ceiling-mounted equipment and clear-height
  appearance, natural daylight and artificial lighting/fixtures/actual light
  sources, with exported assets and baked-versus-real-time lighting
  distinguished; missing rooms, missing states or unverified items are marked
  [U]/not accepted rather than inferred; visual findings and limitations
  recorded; offline previews clearly labeled offline; runtime rendering
  distinguished from offline material texture baking/export (permitted current
  preparation), offline lighting lightmap baking, offline interior-mapping
  room cubemap capture and future runtime procedural materials; reviewer
  records whether visual acceptance is granted, rejected or pending, and makes
  no physical safety, fire, code or illuminance/lighting-standard compliance
  claim. If interior mapping is used, actual Viewer captures verify the
  window/glass interior view and interior-IBL isolation from the exterior
  skybox: no opaque-card, missing-texture, black-face or magenta-leak
  artifact; the intended room key is selected (asset-read logs match the key);
  record comparison against the authored fallback and any capture-only
  daylight proxy; state single-probe/static/no-dynamic-object limitations and
  do not claim true parallax/interior mapping beyond the captured cubemap or
  runtime capture/update. Offline capture/encode outputs and headless tests do
  not replace Viewer visual verification. Routine checks, headless tests,
  pixel/luma measurements and offline renders do not replace actual Viewer
  visual verification.
- **Freeze/change control**: appearance/finish/ceiling-equipment/lighting/
  day-night changes are versioned and regenerated; any structure change
  returns to stage 1; any new runtime material capability is a separate
  requirement/design, not an unreviewed rendering tweak. Record the
  tool/version (Blender/Infinigen as applicable), bake purpose (material
  texture bake versus lighting lightmap), bake options/resolution and package
  identity so a bake/export can be reproduced within the stated scope.
  Lighting/fixture/scene-state changes invalidate affected interior-mapping
  captures and require re-capture/re-bake only after the final state is
  stable. Interior-mapping cubemap assets, material bindings and capture/rig
  settings are versioned with their provenance; appearance options (night
  bloom/HDR, sunlight overlay, shutters/parallax, glass refraction) are
  feature designs to evaluate, not silent rendering tweaks.
- **Evidence and update targets**: capture paths/hashes, logs, actual model
  names/results, package/revision identity, per-room finish/lighting design
  records, day/night state configuration, material-bake, lighting-lightmap
  and interior-cubemap records kept separate, and limitations. Local captures/
  build outputs are current-machine evidence, not stable repository links.

### Stage 6 — Modular streaming verification

- **Inputs**: final modified package(s) with contract version and a matching
  stage-4 furniture support/contact report marked PASS, runtime
  `BuildingStream` and companion tests, Viewer build, exact test routes/
  capsule dimensions/load delays and the revision being tested; where
  interior mapping is integrated, packages with room/window key/resource
  metadata and routes covering distant/exterior window views and near/entered
  rooms.
- **Outputs**: executed checks and evidence: plain-Python layout tests
  (`CheckCityBuilding_Layout` / `CityBuildingLayoutTest.py`), visibility tests,
  `CityBuildingWalk` route/streaming/collision/door/reload/multi-instance
  checks, public-building pair checks where relevant, trace logs and Viewer
  walkthrough captures/logs; if interior mapping is integrated, evidence that
  far/exterior window cubemap use and near real-interior residency do not
  conflict (or an explicit [U] if integration is absent); an acceptance
  checklist with honest pass/fail/open status and exact evidence pointers.
- **Responsibilities**: runtime/test implementer runs the contract-appropriate
  checks and records commands/results; owning reviewer verifies evidence
  integrity and signs the streaming result. Cross-platform CI verification
  follows [AGENTS.md](../../AGENTS.md) for the exact revision; local tests are
  never presented as full CI or deliverable acceptance.
- **Completion criteria**: the stage-4 furniture support/contact gate is PASS
  for the exact package under test; the correct contract for the building type
  is tested — multi-storey packages (versions 1–4, doors, stairs, door
  interaction) are not validated with single-storey manifest version 5 rules
  (version 5 is single-storey, `core none`, static open entries, no door
  records). Required residency/collision/door/reload/multi-instance/visibility
  behaviors pass for the tested configuration; CPU residency/collision tests
  and Viewer rendering checks are both represented; actual Viewer walkthrough
  visual review is complete; all checklist items are honest (no unknown,
  skipped, failed or unexecuted item written as passed); known limitations
  recorded. Package/manifest/contract tests verify the exact package artifact
  hashes and tested revision. If interior mapping is integrated, verify real
  interior chunks, collision and routes load on approach/entry and unload per
  existing rules, while the cubemap only supplies distant/exterior
  appearance; no black/missing/opaque artifact or wrong room key at
  transitions; room/window key mapping matches package hashes. Do not unload
  collision or required interior chunks for a cubemap. If only standalone
  scene composition exists (as in the current feature worktree), do not claim
  streaming integration or near/far switching; mark it [U] and record the
  next step. Static captured cubemaps cannot track dynamic objects, door or
  lighting changes; runtime capture/update is a separate unimplemented
  requirement.
- **Freeze/change control**: manifest/package/runtime format changes require
  exporter, runtime, tests and documentation updates together with
  compatibility checks for existing versions. Interior-mapping resource/key
  mapping changes follow the same rule and must not change collision/
  residency rules; geometry/furniture/wall-floor-ceiling finish/lighting/
  fixture/scene-state changes invalidate affected captures and require
  re-capture only after the final state is determined. Do not enable opt-in
  pacing/prefetch/lighting/interior-mapping
  pilots by default without repeated evidence meeting their stated gates. If
  evidence is invalidated (mismatched artifact hashes, checklist
  self-reference inconsistency, missing logs or changed revision), mark the
  affected items unverified and re-run/re-capture; do not edit a pass flag to
  cover a mismatch.
- **Evidence and update targets**: checks and traces in
  [procedural-city-building.md](procedural-city-building.md) / verification
  records as appropriate; update limitations in the roadmap/workflow source.
  Keep artifact hashes separate from the hash of the report itself.

**Known evidence-integrity warning**: an earlier local multi-floor streaming
acceptance checklist was found to contain a self-referential SHA
inconsistency (reported to the owning seat). It is not treated as proof that
all checklist items passed, and this document change neither fixes nor
re-runs that checklist. Any reuse requires re-running and re-capturing
evidence against the exact revision and artifact hashes. As a general rule,
never embed a report's own hash inside the same hashed set; record the tested
revision and artifact SHA-256s outside the hashed artifact, and verify them.

### Stage 7 — Integration, CI verification and deliverable acceptance

These are project-level gates, not automatic consequences of local tests.

- **Inputs**: committed revision(s), changed-file classification, CI scope,
  test and visual artifacts, implementation/evidence docs.
- **Outputs**: exact-revision CI results and, when required, a verification
  record `docs/verification/<full-tested-commit-sha>.md` using the
  [CircleCI troubleshooting skill](../../.github/skills/circleci-troubleshooting/SKILL.md);
  PR/acceptance record per project rules.
- **Responsibilities**: implementer provides exact revision and evidence;
  owning reviewer/PR review checks project rules; delivery acceptance follows
  the project's acceptance gate (roadmap/tasks complete, enabled platform CI,
  PR as defined in [AGENTS.md](../../AGENTS.md)). Documentation-only commits
  are exempt from the CircleCI gate and use `[ci skip]`; that exemption does
  not verify a source revision.
- **Completion criteria**: project rules in [AGENTS.md](../../AGENTS.md) are
  satisfied for the claim being made; local work is not called verified until
  exact-revision full CI on every enabled platform (currently Windows, Linux,
  macOS) passes; required visual artifacts were inspected; known limitations
  are in the appropriate roadmap/workflow document.
- **Freeze/change control**: limitations found during verification are added
  to the authoritative limitation source and removed/marked resolved when
  fixed in the same change; failed/unavailable/pending jobs are reported as
  such, never as passed.

## 4. Current baseline and K-42 status

This section is a status summary at baseline
`4c8bc72065e6ceee968fe3a89a9081a9d1b81340`; details and measured evidence live
in [procedural-city-building.md](procedural-city-building.md). Do not treat
this summary as a substitute for re-checking the actual code, tests and
configuration when implementing changes.

| Area | Status at baseline | Evidence / boundary |
| --- | --- | --- |
| Parametric offline building generators | Prototype implemented: mixed-use, walk-up, market-hall (legacy and linear) and library-hall (wing/compact) in `scripts/city_building`, CLI `scripts/generate_city_building.py`; pure-Python layout generation; Blender required for export/scene/lightmap. Local tests only; not cross-platform or visual acceptance. | [`scripts/city_building`](../../scripts/city_building), [`CityBuildingLayoutTest.py`](../../Test/Generator/CityBuildingLayoutTest.py), [procedural-city-building.md](procedural-city-building.md) |
| Site-first/planning/study tools | Planning/prototype tools (`site_program`, `site_envelope`, `block_plan`, `land_use`, demand/housing/mobility/evolution studies, Grand Tour pilots); they do not constitute a general city generator or general exporter. | [`scripts/city_building`](../../scripts/city_building), [`scripts`](../../scripts), [procedural-city-building.md](procedural-city-building.md) |
| Package export and runtime streaming | Implemented/prototype: OpenGEX chunks, `building.stream` versions 1–5, `building.json`, optional `building.visibility`; `CityBuildingStream` (`Game/CityBuilding`) handles chunk residency, collision, doors and visibility; opt-in Viewer preview `--city-building`. Tests exist for layouts, visibility and walk/route/streaming cases; cannot be generalized to all grammars/platforms or treated as final acceptance. | [`Game/CityBuilding`](../../Game/CityBuilding), [`Test/Generator`](../../Test/Generator), [`Viewer/CityBuildingPreview.cpp`](../../Viewer/CityBuildingPreview.cpp) |
| Materials and lighting | Fixed PBR/texture architecture: `appearance.py` palette/pattern maps and asset-map repacking, optional offline Cycles lightmap bake (`--bake-lighting`, `--bake-door-window`), Viewer D3D12 PBR rendering with packaged maps and baked layers. Offline material texture bake/export (for example the Infinigen exporter baking albedo/roughness/normal/metallicity maps, or a Blender material bake) is permitted current content preparation and is distinct from lighting lightmap baking; GEFS integration of baked Infinigen materials is not yet verified. **No runtime procedural material generation is verified/implemented**. [material-baking-design.md](material-baking-design.md) is a design proposal only. Environment/skybox/reflection cubemaps and shadow cubemaps are existing renderer resources, not window interior-mapping room cubemaps. | [`scripts/city_building/appearance.py`](../../scripts/city_building/appearance.py), [`lightmap.py`](../../scripts/city_building/lightmap.py), [`Game/CityBuilding/BuildingMaterials.cpp`](../../Game/CityBuilding/BuildingMaterials.cpp) |
| K-42 structure stage | Structure briefs exist only as local session evidence on the current machine; owning reviewer decisions include concrete two-storey baseline for library wing (retaining the 0.32 m interior grid) and linear market (column-free interior; not a structural-safety conclusion). Briefs are not committed and must not be cited as stable links. Confirmed 2026-12-27 against the market structure brief: it freezes four stall slots with coordinates/centers/facing (stall boundaries [F]), the public main-route and per-stall/receiving/storage routes (primary passages [F]), and the business-to-stall mapping rule (`trades` set {produce,dry_goods,crafts,books}, exactly 4 chosen, `seafood` disabled, per-slot centers [F/A]); aisle `x 7..11` 4.0 m is frozen. The one open item is rear loading/unload logistics (no rear dock/lift; whether to add a dedicated service flow changes the frozen rear wall and needs an owning-seat decision) and remains [U]; no structural/fire/accessibility compliance is claimed. | Local-only brief files (session-state 465d76f0 `02-market-structure-brief.md` §4/§5/§127/§135) |
| K-42 market stall boundaries, passages and business-type interior design | **Not yet verified ([U]).** This document records the workflow requirement [A] that stage 1 freezes stall boundaries, primary/secondary and logistics passages and stall-level fixed structure, and that stage 4 designs each stall's interior (business type, counters/layout, fixtures, displays, materials/finishes, lighting) inside those freezes with substantive differences by business type. Prototype market code contains [F] schematic trades/counters (see `market.py`, `market_stall.py`), but schematic business types, counters and furniture are not frozen structure and chunk membership (including a `shell` chunk) does not establish load-bearing status. No K-42 business-to-stall mapping, per-stall design or verification evidence is confirmed by this document; no functional, structural, fire, code or operational compliance is claimed. | This document stage 1/4; [`scripts/city_building/market.py`](../../scripts/city_building/market.py), [`scripts/city_building/market_stall.py`](../../scripts/city_building/market_stall.py) (prototype evidence only); local-only structure briefs |
| K-42 concept art stage | Six AI-generated concept images and notes exist in a local/ignored build output on the current machine, including SHA-256 and vision-check records. They are concepts, not measurable drawings. Concept art is not skipped; user approval is not a gate for K-42, but owning-seat visual/structural consistency review is still required. | Local-only evidence inventory below |
| K-42 modeling stage | In progress, uncommitted, in a separate worktree (`agents/k42-library-market-modeling`) on the current machine; not part of baseline `4c8bc720`. Local unit/regen claims are not integrated, final render, streaming or cross-platform acceptance. | Local-only evidence inventory below |
| Furniture support/contact verification | **Required stage-4 post-export gate; automation blocked for current data ([A]/[U]).** Current `Box` geometry and package metadata lack stable furniture/part ids, semantic support surfaces, support intent/targets and support chains; existing tests do not prove furniture contact. Until the exporter provides the data contract described in stage 4, each package needs a reviewer-inspected geometry report; no automated PASS is claimed. The gate applies to new stage-4 exports and any older package submitted for new stage-5/6 verification. Existing package files are not mutated or retroactively certified by this process change. | This workflow stage 4; [procedural-city-building.md](procedural-city-building.md), "Furniture support/contact: data boundary and limitations"; `scripts/city_building/geometry.py`, `layout.py`, `metadata.py` |
| K-42 interior/furniture, rendering, modular streaming verification | Not yet completed for the K-42 baseline. The user-recommended current path for interior/furniture assets is Infinigen Indoors generation → offline material bake/export → GEFS existing asset/package formats → Viewer verification; Infinigen-side capability is documented in the local checkout (not a stable link), while GEFS conversion/package integration/Viewer validation for K-42 are not yet implemented/verified. If interior mapping is used, a separate offline static-room cubemap capture/bake step must follow stable lighting/per-scene state, interior/furniture and package integration; no K-42 interior-mapping capture is verified. Existing prototypes contain schematic/placeholder furniture and prototypes' Viewer checks; these are not K-42 acceptance. | This workflow stage 4; [procedural-city-building.md](procedural-city-building.md); local-only evidence inventory below |
| K-42 per-room interior finishes and lighting (walls, floors, ceilings/ceiling-mounted equipment/clear height, natural/artificial lighting, day/night scenes) | **In progress; design, implementation and verification not yet independently reviewed/confirmed ([U]).** The per-room design requirement in stage 4/5 is a workflow addition [A]; a separate interior work item is being executed in another worktree, and its real-time artifacts were not comprehensively inspected for this document, so their absence or completion is not asserted. The current baseline contains no acceptance/verification evidence for this requirement. [F] Existing prototype finishes, fixtures, runtime direct/fixture lights and offline Cycles lightmaps are described in [procedural-city-building.md](procedural-city-building.md) ("PBR surfaces and interior lighting") and `scripts/city_building/lightmap.py`; they are prototype evidence only and are not K-42 per-room design or acceptance. No structural, fire, code or illuminance compliance is claimed. | This document stage 4/5/6; [procedural-city-building.md](procedural-city-building.md); [lighting-units-research.md](lighting-units-research.md) |
| Interior mapping / offline static room cubemap capture and bake | **Target/experimental; not in baseline `4c8bc720`** (nor merged `origin/master` at inspection). Baseline has no interior-mapping material attribute, room cubemap provider, capture/encode/compose scripts or packaged room-cubemap assets; only generic environment/skybox/shadow cubemap infrastructure and a commented-out generic parallax helper. Feature branch `feat/window-interior-cubemap` commit `52d5cff5` (not baseline) adds `InteriorCubemap` provider, loader, optional captured-asset loading, shader/RHI material parameters and design doc; uncommitted worktree `window-interior-cubemap` adds offline capture/encode/compose scripts, captured probe asset `apartment@walkup-sample` (walk-up masonry, room `home0_0_living`, probe `(3.0,2.2,1.55)`, six 256x256 faces) with provenance, and standalone Viewer scenes. No automatic package/streaming integration, near/far switching, K-42/non-walkup room capture, or runtime capture/update is implemented/verified [U]. | This document stage 4/5/6; feature commit/worktree evidence recorded as text; not stable baseline links; keep distinct from skybox/reflection cubemaps, shadow cubemaps, lightmaps and material texture bakes |
| Runtime interior capture/update | **Not implemented/verified; separate user-requested capability.** Offline static room probe capture does not capture dynamic objects, occupants, door/lighting changes or update at runtime, and does not satisfy this requirement. Separate requirement card/design needed; do not claim completion. | This document §1/stage 4; local requirement note (current machine only); no stable card ID confirmed |
| K-42 end-to-end target vs current building phase | **Target, not implemented as a whole**: all K-42 assets should be procedurally generated and generated/loaded on demand as needed, including runtime materials. Current building phase is offline prototype generation plus on-demand loading of exported packages; runtime on-demand generation of building assets/materials is not verified/implemented. | This document §1; [procedural-city-building.md](procedural-city-building.md) |
| Multi-source assets (manual/AI/procedural) | GEFS already imports and uses manual assets and textures. The long-term unified generation/streaming lifecycle across manual, AI and procedural sources (with provenance/versioning) is not verified/implemented. | This document §1; existing asset pipeline code/assets; target requirement note (current machine only) |
| Old multi-floor streaming acceptance checklist | Has a self-referential SHA inconsistency already reported; not treated as valid proof that every item passed; neither fixed nor re-run by this documentation change. | See stage 6 warning |
| K-42 process deviation (historical practice warning) | Early K-42 modeling work started from an exploratory draft before concept art existed; concept art and its consistency review were produced afterwards and modeling continued. This is recorded as history and a local practice warning only: the early draft is not stage acceptance, does not satisfy the stage 2 concept-art gate, and is not a precedent for bypassing the workflow. No personal paths or invented verification are attached to this record. | This document stage 2/3; local-only modeling worktree evidence |

### Local-only evidence inventory (current machine, not stable repository links)

These artifacts were available while this document was written and are
evidence for the current phase only. They are not committed and must not be
linked as if every environment has them; before using them as acceptance
evidence, copy/commit them to a controlled repository location or re-create
them reproducibly.

- Structure briefs `01-library-structure-brief.md`,
  `02-market-structure-brief.md`,
  `03-facade-handoff-freeze-and-evidence.md`: held in the K-42 task session
  files directory on this machine; local-only. They include [F]/[A]/[U]
  labels, frozen tables, source line references and open items.
- K-42 concept art output directory under the modeling worktree's ignored
  `build/concept-art/` tree: notes, six PNGs with SHA-256 values and
  vision-check request/response JSON (local-only; AI-generated concept
  images with visible platform watermark retained). Not a structural drawing.
- Modeling worktree `k42-library-market-modeling` on this machine
  (`agents/k42-library-market-modeling` branch): uncommitted
  generator/facade/test/doc changes and local regenerated packages; owned by
  another active session. It is neither committed to this baseline nor
  accepted as complete.
- Runtime material requirement note in the parent task session files on this
  machine: states the user-confirmed independent requirement and requests a
  separate card; no card ID or implementation status could be confirmed.
- Local Infinigen checkout at `D:\tools\infinigen` (commit
  `3a33ea7191a9cece395eb572ee6136643b3c2a80`, `main...origin/main`,
  BSD-3-Clause; had uncommitted modifications in two files when inspected):
  local-only tool checkout used to read `docs/source/HelloRoom.md`,
  `docs/source/GeneratingIndividualAssets.md` and
  `docs/source/ExportingToExternalFileFormats.md`. It is not a stable repository
  link, not a verified GEFS dependency, and no generation/export was run for
  this documentation change.
- Interior-mapping feature/worktree evidence on this machine (local/branch
  evidence only; not in baseline `4c8bc720` or merged `origin/master`):
  commit `52d5cff50f4180d8951854b6d8360024d1997ea5` ("feat: add
  interior/window cubemap IBL support", parent
  `7133eb63d13d58924314df3e0f31a013defaa5b9`) on branches
  `feat/window-interior-cubemap`, `verify/walkup-runtime-streaming` and
  `docs/interior-mapping-future-options`; worktree
  `D:\GameEngineFromScratch.worktrees\window-interior-cubemap` (branch
  `feat/window-interior-cubemap`) has uncommitted
  `Framework/SceneGraph/InteriorCubemap.hpp`, loader/scene/shader/RHI/test/doc
  changes, `scripts/capture_room_probe.py`,
  `scripts/encode_room_probe_cubemap.py`,
  `scripts/compose_walkup_cubemap_scenes.py`,
  `Asset/Textures/InteriorCubemaps/apartment@walkup-sample_{posx,negx,posy,negy,posz,negz}.png`
  and `apartment@walkup-sample.provenance.json`, and standalone scenes
  `Asset/Scene/interior-ibl-walkup-probe.ogex` /
  `Asset/Scene/window-view-walkup-probe.ogex`; the captured probe source was
  package `walkup-final-merged-20261225/walkup` (read-only, never modified).
  Worktree `interior-mapping-future-options` (branch
  `docs/interior-mapping-future-options`) at commit
  `5f2e340b095bfaa5d8389c2a3e2ba4fc0ac31512` records future interior-mapping
  options in `docs/architecture/window-interior-cubemap.md` (proposals only).
  These are local worktree/branch evidence only, not stable links, not
  package/streaming integration and not acceptance.
- Environment/skybox/shadow cubemaps and lighting lightmaps referenced above
  are baseline renderer/lightmap resources (see `Framework`, `RHI`, shaders
  and `lightmap.py`); they are not interior-mapping room cubemaps. Their
  presence must not be cited as evidence that interior mapping is supported.

## 5. Evidence rules

1. **Cite actual sources.** Every `[F]` claim names a readable file/line,
   executed command/test result or artifact with its identity. `[A]` and
   `[U]` statements are never written as facts. If an assumption becomes a
   frozen decision, record who decided it and when.
2. **Stable vs local-only.** Repository paths and committed files are stable.
   Build outputs, ignored directories, session files and machine-specific
   paths are local-only: label them as such and do not turn them into promised
   links. Before citing local evidence as acceptance, move it to a controlled
   location or reproduce it from a documented command.
3. **Exact identity and hashes.** Record the tested commit SHA and package/
   artifact SHA-256s separately from the report/checklist that describes them.
   Do not embed a report's own hash in its hashed set or rely on a
   self-referential hash. Verify hashes against the actual files; state what
   was excluded from a comparison (for example Blender `.blend` files) and the
   scope (configuration, machine, platform, Blender/Infinigen version, bake
   resolution and settings).
4. **Reproducibility claims are bounded.** Procedural generation can be
   reproduced for a stated seed/options/tool version; record the command,
   versions and compared file set. Offline material bake/export records must
   record tool version/commit, seed/config, bake resolution/settings and
   output maps. Do not claim cross-platform deterministic byte equality from
   local samples. Manual/AI-sourced assets need their own provenance and
   reproduction notes.
5. **Provenance and licensing.** Record the actual source and rights for
   every asset: generator code, third-party textures/models and procedural
   tools (including Infinigen Indoors version/commit, license, and seed/config
   when used), and AI-generated images (tool/model/version, prompt/reference
   context when available, SHA-256, visible watermarks retained, terms
   verified or explicitly unknown). Do not invent license clearance or remove
   provenance marks. Imported texture scaling must distinguish measured source
   extent from assumed/default values.
6. **Visual evidence.** Actual Viewer visual verification means inspecting
   captures from the real Viewer build/backend/route; record what was viewed
   and the reviewer's verdict. Offline previews, tests, metrics or concept art
   cannot fill that role. When a vision model assists, record the real model
   and results; crop to the target window/region and never send unrelated
   private content.
7. **Honest verification status.** Separate local check, CI verification and
   deliverable acceptance. A missing, skipped, pending, canceled or mismatched
   check is reported as such. Do not claim all checklist items passed when the
   evidence set has unresolved inconsistencies.
8. **Interior-mapping/room-cubemap evidence.** For offline room capture/bake
   record the input package/revision and `building.json`/`building.blend`
   hashes, room id/bounds, probe position and clearance, captured collections,
   lights, capture-only cards, render engine/device/samples/denoising/color
   settings, face layout/size/format, per-face hashes, leak-sentinel result,
   encoder version/libraries and output asset hashes; for material binding
   record key mapping, scene/material diff, asset-read logs and Viewer
   captures. Keep these records separate from environment/skybox/shadow
   cubemap, lighting lightmap and material texture bake records. A static
   room capture proves only the captured static state: do not present it as
   runtime capture/update, dynamic-object representation, exact parallax/
   depth, or package/streaming integration. Verify hashes and links as in
   rules 2–4.
9. **Formal gate decisions and handoff evidence.** A stage gate PASS
   (particularly Stage 2 concept art) is accepted only from the owning
   reviewer's recorded decision that cites the actual readable artifact files,
   their hashes and the frozen structure version. Author self-description
   ("done"/"approved"), chat summaries and message/transfer receipts prove
   only transmission/delivery, not artifact existence, review or approval.
   Verify by reading the actual files and hashes; never cite another building's
   or a superseded version's evidence for the current building. Label
   exploratory drafts separately and never count them as a passed gate.
10. **Per-room interior finish and lighting evidence.** Record the per-room
   design record (room id/type/function; interior wall, floor and ceiling/
   ceiling-mounted equipment and clear-height design; material/texture/finish
   and UV/provenance; natural daylight and artificial lighting with luminaire
   schedule and actual light sources; required day/night and other scene
   states), the exporter/Viewer representation of each item, what is
   placeholder versus finished, what is real-time versus offline-bake (material
   texture bake and lighting lightmap kept separate), exported asset paths/
   hashes, and actual inspected Viewer capture evidence per room/state.
   Record ceiling/equipment clear-height geometric checks as geometric only.
   Do not claim structural, fire, code, accessibility or illuminance/lighting-
   standard compliance. Do not present prototype finishes/fixtures/lightmaps
   as K-42 per-room design or acceptance. Interior-mapping capture records
   must state the stable lighting/scene state captured and that changes
   invalidate/re-bake the capture.
11. **Furniture support/contact evidence.** Bind the report to the exact
    exported package hash; inventory each furniture item/assembly and
    component, its support-intent class and complete support chain; record
    coordinate frame (building-local metres, XYZ_Z_up), the 0.002 m
    candidate-query tolerance, evaluated mesh/object and face ids, contact
    witness coordinates and measured gap/overlap, or exact exception rationale
    and owning-reviewer decision. A positive gap, AABB/shadow/proximity,
    object material or chunk membership is not a PASS. Until machine-readable
    support metadata exists, record that the reviewer inspected actual mesh
    contacts and that the result is manual; unresolved object identity or
    contact is BLOCKED. Do not report a support checker as automated when no
    such checker exists.

## 6. Maintenance mechanism (persistent working agreement)

This is a persistent, manual/agent-executed convention. **It is not
automatically maintained or enforced.** Every author/agent who changes
practice, code, assets, evidence or requirements must update the authoritative
source below as part of the same change (or record an explicitly tracked
follow-up if the change is blocked, with owner and reason). The owning
reviewer checks this before approving a stage transition or PR.

### 6.1 Update map: when practice or a deviation occurs

| Trigger / new practice or deviation | Update which authoritative source |
| --- | --- |
| New building type/grammar, frozen structure parameter or structure change | New/revised structure brief version and decision/change record (stage 1); generator source and tests; [procedural-city-building.md](procedural-city-building.md) implementation/evidence sections; update this document only if stages/roles/gates/boundaries change. |
| Concept art revision, palette/element decision, provenance or license change | Concept-art notes/records at a stable controlled location (or marked local-only until committed); modeling metadata/tests if it affects geometry; [procedural-city-building.md](procedural-city-building.md) evidence section; structure-affecting requests go to stage 1 instead. |
| Concept-art Stage 2 gate pass/fail/return/reopen, false pass discovered or exploratory draft status change | Stage 2 record in this document (or the building's stage record): final image files with per-image SHA-256, provenance/rights, visual-inspection record, structural consistency review, owning-reviewer formal decision and cited frozen structure version; mark superseded decisions and record the return/reopen and missing items; never leave a non-passed gate or exploratory draft recorded as PASS. |
| Generator/exporter/package contract/runtime/Viewer behavior or measured evidence change | Code and tests first; [procedural-city-building.md](procedural-city-building.md) module guide, measured evidence and limitations in the same change; update this document if a stage criterion, role or boundary changes. |
| Material texture bake/export (for example Infinigen exporter or Blender material bake), lighting lightmap bake, or runtime material status change | Distinguish material texture maps from lighting lightmaps and from runtime procedural material generation. Update [material-baking-design.md](material-baking-design.md) status/design when its cooked/baked pipeline is affected; [procedural-city-building.md](procedural-city-building.md) measured behavior/limitations; this document only if the generation/streaming/material boundary changes. |
| Per-room interior finish/lighting design or implementation change (walls, floors, ceilings/ceiling-mounted equipment/clear height, natural or artificial lighting/luminaires/actual light sources, day/night or other scene states, exportable finish/light assets, bake-versus-real-time choice) | Stage 4 design/export records and stage 5 Viewer evidence in this document; [procedural-city-building.md](procedural-city-building.md) implementation/measured behavior/limitations; record per-room design, luminaire schedule, day/night states, exported assets and bake/lightmap separation; any structure/height/opening/load-bearing implication returns to stage 1; finish/lighting/scene-state changes invalidate affected interior-mapping captures and require re-capture/re-bake only after the final state is stable. |
| Market stall boundary/passage freeze or stall interior/business-type design change (stall boundaries, primary/secondary or logistics passages, stall-level fixed structure, business-to-stall mapping, counters/layout, fixtures, displays, finishes, lighting) | Stage 1 structure brief/change record for boundaries, passages or fixed structure; stage 4 business-to-stall mapping and per-stall interior design/verification records in this document; [procedural-city-building.md](procedural-city-building.md) for generator/runtime behavior and limitations; record [A]/[U] functional/unverified status; schematic business types/counters/furniture and `shell`-chunk membership are not structural freeze; changes to boundaries/passages/fixed structure return to stage 1. |
| Interior/furniture generation path change (Infinigen Indoors or an alternative) | Stage 4 evidence/records and [procedural-city-building.md](procedural-city-building.md) implementation/limitations; update this document if the recommended path, gates or boundaries change. Record tool version/commit, license, integration status and unverified steps. |
| Furniture support/contact checker or gate change | Keep this stage-4 gate, report schema and data contract in this document; update [procedural-city-building.md](procedural-city-building.md) with generator/exporter/package behavior and limitations; update exporter/runtime tests when semantic support metadata or automated contact checks are implemented. Do not mark current packages automatically supported based on material, chunk or AABB data. |
| Interior-mapping / static room cubemap capture, encoding, material binding or usage change | Stage 4 capture/provenance/limitation records and stage 5/6 Viewer and streaming evidence; on branches where `docs/architecture/window-interior-cubemap.md` exists, update it and its tests; if package/exporter/loader/runtime/streaming integration changes, update [procedural-city-building.md](procedural-city-building.md) and code/tests in the same change. Capture only after lighting and per-scene state are stable and determined; finish/fixture/lighting/scene-state/geometry changes invalidate affected captures and require re-capture/re-bake after the final state is stable. Record package/probe/face hashes, tool versions, render/capture-only settings, asset naming/key mapping and static/dynamic limitations. Keep it separate from skybox/shadow cubemaps, lighting lightmaps, material texture bakes and runtime capture/update. |
| New interior-mapping method or appearance option (five-face 2D projection, octahedral default, parallax/shutters, layered 3D print, night appearance, glass refraction, sunlight overlay, runtime capture/update) | Separate design/requirement record and research evidence; update the relevant feature-branch doc and this workflow only after an approved design; never present options as implemented or add them silently to stage 4/5/6. Runtime capture/update remains a separate requirement/task. |
| Runtime on-demand generation/material generation requirement, runtime interior capture/update, or unified multi-source lifecycle design | Separate requirement card/maintainer record; keep this document's target/status summary accurate; never mark implemented or merge into building modeling scope without an approved design and evidence; keep existing manual asset/texture import support separate from the unverified target lifecycle; offline room cubemap capture does not satisfy runtime capture/update. |
| New source/tool/license/provenance fact (AI model, third-party asset, procedural tool such as Infinigen Indoors, importer) | The affected stage evidence/notes (and [procedural-city-building.md](procedural-city-building.md) limitations where persisted); record actual evidence rather than general assumptions. |
| CI verification result | `docs/verification/<full-tested-commit-sha>.md` per skill for that exact revision; do not put routine results in README or this workflow document. |
| New limitation/follow-up or resolved limitation | The authoritative roadmap/implementation document's limitations section; update/replace entries in the same change as the code. Verification records keep only their per-revision limitations. |
| Deviation from this workflow or an approved exception | Record the deviation, reason, owner/approver, scope and expiry/review point in the stage record; if it changes the reusable process, update this document; if it contradicts another doc or code, fix the authoritative source or mark the discrepancy and owner rather than leaving silent drift. |
| Documentation contradiction or broken link discovered | Fix the authoritative source and cross-links in the same change; if facts are unclear, state the discrepancy and unresolved owner instead of duplicating guesses. |
| Durable entry/instruction change | [README.md](../../README.md) for durable pointers only; [AGENTS.md](../../AGENTS.md) for project rules/obligations; keep this document as the detailed process source. |

### 6.2 Stage-gate and pre-PR audit checklist

Before leaving a stage or approving/opening a PR, the author and owning
reviewer check:

- [ ] Inputs, outputs, owner/reviewer and completion criteria for the stage
      are satisfied and recorded.
- [ ] [F]/[A]/[U] labels are accurate; frozen values and reviewer decisions
      have a version/change record; superseded assumptions are marked.
- [ ] For buildings, concept art (once past structure) exists as actual final
      concept-art image file(s) for the current building and the same frozen
      structure version; it was visually inspected and reviewed for visual and
      structural consistency, is not treated as measurable, and has per-image
      SHA-256, provenance/usage status, license evidence and recorded
      deviations/unmeasurable items. The owning reviewer's formal
      approve/revise/reject decision cites the reviewed image hashes and note
      version; text-only notes, specification/parameter tables and engineering
      four-view/SVG schematics, author self-report and message/transfer
      receipts were not accepted as PASS; exploratory drafts are labeled
      exploratory and not counted as Stage 2 PASS or downstream acceptance;
      failed gates are recorded and returned/reopened per stage 2. For other
      asset classes, required lifecycle stages are recorded without forcing
      the building concept-art gate.
- [ ] Structure freeze was not silently changed in concept/modeling/
      interior/rendering.
- [ ] Modeling/package metadata is truthful (placeholders, manifest version,
      no unimplemented runtime material claims); targeted checks ran. Facade,
      door-hardware and moving-leaf checks used that building's own frozen
      projection bound/collision contract (not another building's value), and
      motion claims state continuous-sweep proof or discrete-sampling-only,
      with geometric intersection, line-of-sight/projection occlusion, exact
      clearance and real-world safety recorded separately.
- [ ] Interior/furniture assets follow the stage 4 recommended path
      (Infinigen Indoors + offline material bake/export) or a recorded approved
      alternative; tool version/commit, seed/config, license/provenance, bake
      resolution and resulting maps are recorded; material texture bake/export
      and lighting lightmaps are distinguished; GEFS package/Viewer integration
      and collision/residency are verified rather than inferred from Infinigen
      output. Interior-mapping room cubemap capture (if used) is kept distinct
      from Infinigen material bake and lighting lightmap.
- [ ] For every stage-4 package proceeding to stage 5 or 6, a support/contact
      report for the exact exported package hash has PASS; every furniture
      item/assembly has a stable inventory entry, intended support chain and
      real geometric contact witness or approved narrow exception. The check
      uses evaluated geometry in building-local metres, XYZ_Z_up; 0.002 m is
      candidate-query tolerance only, never permission for a positive gap.
      Tabletop/leg/component support chains are assessed transitively, while
      wall-mounted/suspended items show their actual bracket/anchor chain.
      AABB, shadow or visual proximity is not accepted as contact. Until the
      machine-readable support contract exists, the reviewer inspected actual
      geometry and a BLOCKED/unknown item cannot proceed; no automated support
      PASS is claimed. Any repair was re-exported and the affected gate rerun.
- [ ] Per-room interior finish and lighting design exists for every in-scope
      room: interior walls, floors, ceilings/ceiling-mounted equipment and
      clear height, and natural/artificial lighting (luminaire schedule and
      actual light sources), with room function, materials/textures/finishes,
      required day/night scene states and exportable assets plus
      bake-versus-real-time mapping explicitly recorded; ceiling/equipment
      clear-height check is geometric only and frozen storey heights, load-
      bearing elements, wall openings and structure are unchanged; placeholder
      status is honest; exported finish/lighting assets and maps exist or are
      marked [U]. Actual inspected Viewer captures cover each in-scope room and
      day/night state, fixtures/light sources and finishes; no physical safety,
      fire, code or illuminance/lighting-standard compliance is claimed.
      K-42 current evidence is [U] (prototype finishes/fixtures/lightmaps are
      not K-42 per-room design/acceptance).
- [ ] For market buildings, stage 1 froze stall boundaries, primary/secondary
      and logistics passages and stall-level fixed structure (or records them
      as open [U]), and stage 4 records business-to-stall mapping and
      per-business stall interior design (business type, counters/layout,
      fixtures, displays, materials/finishes, lighting) with substantive
      differences by business type, obeying frozen boundaries/passages and
      verified by recorded conformance/route/Viewer evidence; schematic
      business types, counters or furniture and `shell`-chunk membership are
      not treated as structural freeze; functional suitability and unverified
      items are labeled honestly. K-42 current evidence is [U].
- [ ] When interior mapping / static room cubemaps are used: scope and
      room/window key map are recorded; capture came from the stable GEFS
      package without modifying package/frozen structure/furniture/collision;
      capture ran only after lighting is stable and the captured per-scene
      state (for example day/night) is determined; any finish, fixture,
      lighting, scene-state, furniture, door or geometry change invalidated
      affected captures and required re-capture/re-bake; tool/version, probe,
      render/capture-only-card settings, face/leak/hash and provenance records
      exist; Viewer verification covers window view and interior-IBL isolation
      from skybox; static-only/no-dynamic-object limits are recorded;
      package/streaming integration and near/far switching are evidenced by
      tests/Viewer routes or explicitly [U]/not claimed; runtime
      capture/update is not claimed.
- [ ] Rendering/visual claims are backed by actual inspected Viewer captures,
      not only offline previews, tests or metrics.
- [ ] Streaming verification used the contract appropriate to the building
      type; evidence records exact revision/artifact hashes without
      self-reference; unresolved items stay unresolved.
- [ ] Local-only artifacts are marked as such; stable links resolve; docs
      that need updates (authority map and update map) were updated in the
      same change or have an owned follow-up.
- [ ] Verification/acceptance wording matches project rules in
      [AGENTS.md](../../AGENTS.md); no local check is called cross-platform
      verification or deliverable acceptance.
- [ ] Known limitations are recorded in the authoritative limitations source;
      resolved limitations are removed or marked resolved.

### 6.3 Review and acceptance responsibility

- **Author/implementer**: prepares stage artifacts, keeps facts/assumptions/
  unknowns labeled, runs focused checks, updates affected authoritative docs,
  and reports exact evidence/limitations honestly; for per-room interior
  finishes/lighting, authors the design record and assets for walls, floors,
  ceilings/equipment/clear height, natural/artificial lighting and day/night
  states, records bake-versus-real-time mapping, and captures Viewer evidence;
  for the stage-4 furniture support/contact gate, inventories the final
  evaluated package, documents every item/assembly and support chain, records
  mesh contact witnesses or exception evidence, binds the review to the
  package hash and regenerates/re-exports after repairs;
  for market stalls, records business-to-stall mapping, per-business stall
  interior design and verification under frozen boundaries/passages, with
  functional/unverified labels; for interior mapping, captures/encodes/binds
  room cubemaps only after
  lighting and per-scene state are stable, with recorded scope, tool versions,
  package/probe/face hashes, probe clearance, render/capture-only settings
  and static/dynamic limitations, and records any blocker/next step instead
  of implying integration.
- **Owning/parent reviewer seat**: approves structure freeze and changes,
  reviews concept art for visual and structural consistency (even when user
  approval is waived), and before any building proceeds to formal modeling or
  is counted as Stage 2 PASS reads back the actual concept-art image files,
  note, per-image hashes, provenance/usage status, vision-inspection record,
  structural consistency review and decision for the same frozen structure
  version, confirming the evidence belongs to the current building; records
  not-passed/return/reopen outcomes instead of accepting self-report or a
  message/transfer receipt. It verifies modeling/facade conformance, performs or
  confirms actual visual review, checks streaming evidence integrity and
  decides stage transitions/acceptance within delegated authority; for the
  stage-4 support/contact gate, it reads the package-bound report, confirms
  actual geometry contact/complete support chains and approves or rejects
  explicit exceptions (not AABB, visual proximity or author self-report); for
  per-room interior finishes/lighting, checks the four per-room elements,
  day/night coverage, exported assets and bake/real-time separation, frozen-
  structure/height/opening invariance and that no safety, fire, code or
  illuminance compliance is claimed; for market stalls, checks that stage 1
  froze stall boundaries/passages/fixed structure, that stage 4 business-to-
  stall mapping and per-business designs obey them with substantive
  differences by business type, and that schematic business types, counters,
  furniture or `shell`-chunk membership are not treated as structural freeze;
  for interior mapping, checks provenance,
  resource-type separation (cubemap vs skybox vs lightmap vs material bake),
  frozen-structure/furniture/collision invariance, capture stability/timing
  and invalidation, Viewer evidence and honest implemented/target/[U]
  boundaries.
- **User/maintainer**: sets requirements and acceptance expectations; the
  current user recommendation that interior/furniture assets use Infinigen
  Indoors and that offline material bake/export is permitted is recorded in
  stage 4. The user clarification that market structural design only
  partitions stall boundaries, building structure and internal passages,
  while stall interior design is left to the interior stage, is recorded in
  stages 1 and 4 and is a workflow requirement [A], not an implementation or
  acceptance claim. That recommendation does not make runtime procedural
  material generation implemented. The offline static room cubemap capture
  path in
  stage 4 is an additive target/experimental workflow, not a completed
  capability, and the separate user request for runtime interior capture/
  update is not implemented or satisfied by it. Future card/design decisions
  (for example runtime on-demand material generation, runtime interior
  capture/update, interior-mapping methods, or the unified multi-source asset
  lifecycle) enter through the requirement/design process, not by silently
  changing this workflow.
- **Project gates**: [AGENTS.md](../../AGENTS.md) PR/CI/verification rules and
  the CircleCI troubleshooting skill govern exact-revision verification and
  deliverable acceptance.

Maintenance of this document is a working obligation of every participant in
the procedural asset pipeline, not an automatic service. If practice changes
and this document is not updated, the owning reviewer should treat the change
as incomplete until the update map above is satisfied.
