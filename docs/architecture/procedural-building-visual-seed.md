# Procedural building visual seed (K-42 concept)

This document records the current K-42 concept of a **per-building visual seed**
for visually consistent procedural buildings, with the library wing and linear
market prototypes as the only worked examples. It is a **concept and candidate
boundary description**, not an implemented schema, manifest, validator or
generator feature. Status labels follow
[procedural-generation-workflow.md](procedural-generation-workflow.md):

- [A] concept definition, proposal or boundary decision;
- [F] source fact or local evidence artifact;
- [U] unverified, unknown or not yet tested.

The concept complements the stage gates in
[procedural-generation-workflow.md](procedural-generation-workflow.md): it does
not replace structure freeze (stage 1) or per-stall interior design (stage 4),
and it does not change their responsibilities.

## Definition

**Visual consistency target.** The whole procedural building (structure,
exterior, interior, furniture and lighting) should be visually consistent
across reproductions. It does **not** require equal pixels, equal image bytes or
byte-identical files. No numerical visual tolerance has been defined or agreed
by the user/project yet [U].

**Generalized seed.** Given shared rules and shared visual assets, the
generalized seed of a building instance is the **minimal independent boundary
data that determines that building's appearance and spatial design**. It is
not a single random integer. It keeps only choices that cannot be derived from
fixed rules and other inputs.

Candidate per-building data can include, where genuinely independent:

- building type/prototype and structural parameters;
- spatial topology and openings;
- facade/exterior design;
- per-room wall, floor and ceiling finishes/materials;
- furniture types and placement;
- lighting design (luminaire design parameters are part of the
  building/design);
- market per-stall trades/business types.

That list is a checklist of candidate categories, not a claim that all are
independent in current code. In the current fixed prototypes most of these are
derived from shared generator code; only the fields in the next section are
currently independent. Record the resolved values, not only an input word such
as `auto` or `default` [A].

**Not building seed.** Runtime/scene state is outside the building seed:

- **Door open/closed state** belongs to runtime/scene state, not to the
  conceptual building seed. Record it in a separate scene-state or bake
  context only when reproducing a specific moment or when baking depends on
  door state. **Honest current implementation note [F]:** the current CLI
  option `--street-doors` actually affects the exported door leaves and stream
  flags, so the current implementation couples scene state at the export
  boundary; that implementation coupling does not reclassify door state as
  conceptual building seed.
- **Dynamic lighting/environment state**: actual light switches, time of day,
  weather and other scene states belong to a separate scene/runtime state.
  Lighting **design** parameters (fixtures, schedule, colour, power) belong to
  the building/design when independently chosen.
- **Camera/observation setup** belongs to verification conditions, not the
  building seed.
- **Bake parameters** (`--bake-lighting` and related settings) are recorded
  separately for the scene/visual objective that was baked; they are not part
  of the conceptual per-building seed.
- **Output hashes, file counts, timestamps, logs and author/backup files**
  (for example `.blend`/`.blend1`) are verification/location aids. A hash can
  identify or verify an asset or boundary; it neither stores the asset nor
  becomes per-building seed data.

**Shared preconditions.** A compatible generator (source snapshot), the fixed
visual assets and the producing/exporting tools are shared prerequisites for
every building, not copied per building. Per-building seed data may reference
their identity, but hashes and tool versions are identification/verification
data, not a substitute for the assets or rules themselves. Visual consistency
does not require every building to duplicate assets or produce identical bytes.

**Derived versus saved decisions.** Most current interior/furniture/lighting
content is derived by shared code from the selected prototype and parameters.
If independent variation, external AI generation or manual decisions later
cannot be recomputed stably from that shared code, save the parameters, or the
decisions/assets sufficient to rebuild the visual result. It is not necessary
to preserve every upstream generation process.

**Responsibility boundary.** Structure design and stall interior design stay
separate responsibilities. Stage 1 freezes building structure, stall
boundaries, passages and fixed structure; stage 4 designs each stall's interior
(trade/business type, counters, layout, fixtures, materials and lighting)
inside those freezes. Structural parameters belong to the structure-side
record; per-stall trade and fit-out decisions belong to the interior-side
record. A seed-like record does not let interior work silently change frozen
structure.

## Current prototype candidates

For the fixed library wing and linear market prototypes, the current local
research found these independent per-building design inputs [F, local
uncommitted snapshot; see evidence section]:

| Prototype | Per-building independent choices | Notes |
| --- | --- | --- |
| Library wing (`library-hall` resolved form `wing`) | `profile` (`concrete`/`masonry`); resolved `library_width_m` | Current code constrains floors, depth and wing width; `profile` changes structure/facade/interior, and the resolved width changes plan, openings, facade elements and furniture placement/skips. |
| Linear market (`market-hall`, resolved form `linear`) | `profile` (`concrete`/`masonry`); slot-ordered `market_trades` | Width is fixed and the form must be resolved to `linear`; the ordered four-slot trade tuple changes stalls, facade trade plates, fit-out and surfaces. |

For both fixed prototypes the integer `--seed` has **no visual effect**: the
measured seed 17 vs seed 18 runs produced the same generated content, differing
only in recorded `seed` metadata fields [F, local evidence]. Whether a random
seed is needed depends on the generator path (for example form/width selection
under `auto`, or window-jitter paths in other grammars); building
type/prototype itself is part of the building identity and must be resolved or
recorded rather than inferred from an arbitrary seed [A/F].

Current lighting, room surface, furniture and facade-element tables in these
prototypes have no independent per-building selection field; they follow from
the listed inputs plus the shared code snapshot [F, local snapshot]. If that
changes, save the new independent parameters/decisions/assets as described
above.

## Conceptual examples

These compact examples illustrate the concept only. They are **not implemented
manifest syntax**, contain no confirmed defaults (every value is a purely
illustrative resolved example), and omit byte-reproduction environment fields,
door state, camera, bake settings and output hashes. Real records would
reference the shared generator/asset/tool boundary separately.

Library wing:

```text
kind: building-visual-seed (concept only; not implemented)
prototype: library-wing
resolved design inputs:
  profile: concrete
  library_width_m: 18.0
shared boundary: <identity of generator snapshot, fixed assets and tools>
```

Linear market:

```text
kind: building-visual-seed (concept only; not implemented)
prototype: market-linear
resolved design inputs:
  profile: masonry
  market_trades: [books, crafts, dry_goods, produce]
shared boundary: <identity of generator snapshot, fixed assets and tools>
```

`market_trades` keeps slot order `[left_front, left_rear, right_front,
right_rear]`; the values above are illustrative, not recommended defaults.
Door state, scene lighting/time/weather and bake parameters would live in
separate scene/bake records when relevant.

## Evidence status and limitations

The concept above is based on completed local research and evidence reports
from this machine, evaluated against a **then-uncommitted snapshot** of the
K-42 modeling worktree (not the committed baseline alone). Session-state report
paths on this machine are local-only evidence and **must not** be cited as
permanent repository links:

- visual-consistency seed research report and short report under the K-42
  perceptual-seed session files;
- deterministic-building-metadata report and raw digest/export evidence under
  the K-42 reproducibility session files;
- a 35-file script baseline SHA-256 manifest recorded beside that report
  identified the tested source snapshot.

Measured findings from that local snapshot [F, local evidence only]:

- fixed library wing and linear market: seed 17 vs seed 18 generate identical
  content (only seed metadata differs);
- pure-Python generation across 12 configurations repeated identically;
- repeated non-baked exports of the two buildings produced identical runtime
  package files on the same machine.

Limitations [U]: no visual-tolerance experiment was run; no cross-platform,
cross-Blender-version or cross-CPU comparison was run; bake determinism was not
tested; door-state, texture-repeat and other parameter visual comparisons were
not newly measured. The identical-file result proves package equality under
one local environment, not a visual tolerance range. Therefore the candidate
fields are a practical necessary set for the current code, **not a
mathematically absolute minimum**, and this document is **not an implemented
unified manifest**.

Stable repository references that exist in this worktree and describe the
baseline source/implementation context include
[scripts/generate_city_building.py](../../scripts/generate_city_building.py),
[scripts/city_building/layout.py](../../scripts/city_building/layout.py),
[scripts/city_building/library.py](../../scripts/city_building/library.py),
[scripts/city_building/market.py](../../scripts/city_building/market.py),
[scripts/city_building/appearance.py](../../scripts/city_building/appearance.py),
[scripts/city_building/export.py](../../scripts/city_building/export.py),
[scripts/city_building/lightmap.py](../../scripts/city_building/lightmap.py)
and
[procedural-city-building.md](procedural-city-building.md). Some K-42 facade,
interior, interior-surface and market-trade-interior modules used by the tested
snapshot are uncommitted local worktree files and are intentionally not linked
as stable repository files; their snapshot identity is local-only evidence.
