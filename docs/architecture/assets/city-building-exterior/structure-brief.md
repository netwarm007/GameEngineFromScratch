# City-building structure brief — approved masonry walk-up (14.4 × 15.6 m)

Status: **authoritative structure lock** for the approved `masonry` / `walkup`
four-storey sample (`exterior_design = warm_sandstone_pine`, seed 17).
Owner: structure authority seat. Date: 2026-12-26.

This brief is the only input an exterior/appearance specialist may consume.
Any facade, material, rail, vegetation, street-furniture, or concept-view work
must fit these values. Values marked **LOCKED** cannot be changed by the
appearance seat. If a proposed detail does not fit, record it as a blocked
option or submit a new massing proposal for structure review; never edit the
structure silently.

## 1. Source authority

| Source | Lines | Role |
| --- | --- | --- |
| `scripts/city_building/layout.py` | 11–19 (`PROFILES`), 26–36 (`DEPTH`, core/stair constants) | profile, footprint, core/stair constants |
| `scripts/city_building/layout.py` | 177–200 (`Building.__init__`) | derived geometry (`c`, `core_left/right`, `left/right`, `stair_x`) |
| `scripts/city_building/layout.py` | 942–944 (`door`), 1257–1291 (`floor_structure`) | opening helper, slabs, core/stair walls |
| `scripts/city_building/layout.py` | 1292–1394 (`make_walkup`) | approved facade openings, floors, roof, routes |
| `scripts/city_building/layout.py` | 1396–1405 (`facade_openings`) | fixed front window centers |
| `scripts/city_building/layout.py` | 1506–1514 (`_walkup_central_axis`) | central blind slit/grille fallback |
| `scripts/city_building/layout.py` | 1516–1553 (`_walkup_street_context`) | sidewalk, planter, prohibited vegetation placement |
| `scripts/city_building/layout.py` | 1555–1574 (`_walkup_hip_roof`) | roof geometry and profile |
| `scripts/city_building/layout.py` | 1618–1702 (`homes`) | unit/room footprint and interior doors |
| `scripts/city_building/layout.py` | 1704–1720 (`check_zoning`) | zone containment/no-overlap/area budget |
| `scripts/city_building/layout.py` | 1721–1765 (`bypass`, `stair`) | stair flight geometry and bypass |
| `scripts/city_building/export.py` | 188, 210–228, 303, 391, 413–416 | collision vs non-colliding finish/vegetation rules |
| `docs/architecture/procedural-city-building.md` | 37–58 (structure-first handoff), 1995–2025 (audit) | approved envelope audit |
| `docs/architecture/assets/city-building-exterior/style-card.md` | §2, §6 | approved concept A hard constraints |

Source hashes and the brief lock hash are recorded in
`structure-brief.lock.json` (and the same contract in `structure-brief.json`).

## 2. Locked massing and floors

- **Footprint LOCKED:** `14.4 × 15.6 m` (width `w = 6 × 2.4 m` masonry bays
  = 14.4 m; depth `DEPTH = 15.6 m`), local coordinates `x ∈ [0, 14.4]`,
  `y ∈ [0, 15.6]`, `z` up, street facade at `y = 0` (outdoor side is `-y`).
  Gross floor area 224.64 m² per storey.
- **Floors LOCKED:** exactly `4` storeys (`floor0`–`floor3`), each `3.0 m`
  storey height (`h = 3.0`), elevations `z = 0.0 / 3.0 / 6.0 / 9.0`, eave
  datum `z = 12.0 m`. Profile wall thickness `0.30 m`, slab thickness
  `0.24 m`, masonry/timber construction.
- **Building type LOCKED:** `walkup`, `masonry`, `exterior_design =
  warm_sandstone_pine`. No shops, balconies, passenger lift, roof shafts, or
  rear escape are part of this brief.

## 3. Locked core, lobby, and stair geometry

Derived from `c = w/2 = 7.20 m`, `CORE_WIDTH = 3.50 m`,
`CORE_FRONT = 6.5 m`, `STAIR_START = 8.0 m`, `STAIR_END = 13.6 m`,
`CORE_ENTRY_Y = 7.15 m`.

- **Central axis LOCKED:** `x = 7.20 m`.
- **Core LOCKED:** `x ∈ [5.45, 8.95]` (`core_left = 5.45`,
  `core_right = 8.95`), width `3.50 m`.
  - Ground floor common/lobby zone: `x 5.45–8.95, y 0–15.6`.
  - Upper floors common zone: `x 5.45–8.95, y 6.5–15.6` (front of core
    begins at `y = 6.5`, the `CORE_FRONT` lobby/party wall line).
- **Stair screen wall LOCKED:** at `x = left = 7.15 m` (`core_right − 1.8`),
  `y ∈ [8.0, 13.6]`, thickness `0.30 m`.
- **Stair flight LOCKED:** occupies `x ∈ [7.15, 8.95]` (clear width 1.80 m),
  `y ∈ [8.0, 13.6]` (horizontal run 5.60 m), centred on `stair_x = 8.05 m`;
  17 risers per storey, rise `3.0/17 = 0.17647 m`, run `5.6/17 =
  0.32941 m`; flights `stair0`–`stair2` connect floors 0→1, 1→2, 2→3.
  Route points run from `(8.05, 7.65, z)` to `(8.05, 14.25, z+3.0)`.
- **Core walls/doors LOCKED:** two core walls at `x = 5.45` and `x = 8.95`,
  thickness `0.30 m`; ground floor span `y 0–15.6`, upper floors `y 6.5–15.6`.
  Each floor has a 1.06 m wide × 2.20 m high lobby door centred at
  `y = 7.15 m` (`door(x)` default half-width 0.53 m, height 2.2 m) in both
  core walls. Lobby front wall at `y = 6.5 m` between `x 5.45–8.95`.

## 4. Locked primary structure (columns/beams)

- **Approved masonry walk-up LOCKED:** load-bearing masonry with timber floor
  construction. The generator has **no structural column grid and no primary
  beams** for this profile. Load-bearing elements are the walls: exterior
  walls `0.30 m` thick (front `y = 0`, rear `y = 15.6`, sides `x = 0` /
  `x = 14.4`), core/stair walls `0.30 m` thick (Section 3), and floor decks
  `0.24 m` thick (full slab at ground; upper slabs omit the stair well
  `x 7.15–8.95, y 8.0–13.6`).
- Interior partitions are not primary structure: party wall at `x = 7.20`
  (`y 0–6.5`, upper floors), `0.15 m` thick unit partitions (Section 8).
- The appearance seat must not add or remove columns, beams, load-bearing
  walls, core walls, stair screening, or slab edges. (The `concrete` profile's
  0.32 × 0.32 m frame columns are a different profile and are **not** part of
  this approved brief.)

## 5. Locked facade openings

All coordinates are building-local metres; `a,b` are opening edges in x (or y
for a side wall), low/high are relative to the storey base `z = floor*3.0`.

- **Front windows LOCKED:** 4 per storey on all four floors, fixed centres
  `x = [1.60, 5.05, 9.10, 12.55]`, each `1.25 m wide × 1.65 m high`,
  sill `z = 0.90 m`, head `z = 2.55 m` above storey base. Edges are
  `center ± 0.625`: `[0.975,2.225]`, `[4.425,5.675]`, `[8.475,9.725]`,
  `[11.925,13.175]`. Window-pair axis is `7.075 m`; entrance axis is
  `7.20 m` (the 0.125 m offset is a retained hard constraint).
- **Entrance LOCKED:** ground floor (`floor0`) front only, single opening
  centred `x = 7.20 m`, clear opening `1.90 m wide × 2.50 m high`
  (`x 6.25–8.15`, `z 0–2.50`). One interactive leaf `residential_entrance`,
  leaf slab `1.10 m × 2.20 m`, recessed `0.45 m`; the rest of the opening is
  glazed sidelights/transom and frame within the same 1.90 × 2.50 envelope.
- **Rear windows LOCKED:** 3 per storey on all floors at fixed centres
  `x = 2.725`, `7.200`, `11.675`, each `1.25 × 1.65 m`, sill `0.90 m`,
  head `2.55 m` (stair window at the centre axis plus one bedroom window per
  unit).
- **Side walls LOCKED:** side exhaust vents only (kitchen `0.32 × 0.24 m`,
  bath `0.46 × 0.30 m`, top at `z = h − 0.36 = 2.64 m`), centred on their
  rooms on the exposed side wall; no decorative window openings may be cut.
- The appearance seat may change frames, mullions, glazing, trim, sills,
  guards, colour, and material within the fixed openings, but must not move
  opening centres, resize openings, change sill/head, add new openings, or
  block existing ones.

## 6. Central axis / blind-slit fallback (LOCKED)

- Target: a `0.55 m wide × 1.85 m high` vertical light slit centred at
  `x = 7.20 m` on upper floors 2–4 (not on the ground floor).
- **Structural fact:** the stair/platform does not align with the front
  central wall band, so no real window opening is cut there.
- **Authoritative fallback:** a non-opening blind grille/window relief on the
  exterior face, `0.55 m × 1.85 m`, centred `x = 7.20 m`, vertical extent
  `z = floor*3.0 + 0.575 … floor*3.0 + 2.425` on floors 2, 3, 4 (i.e.
  `z 3.575–5.425`, `6.575–8.425`, `9.575–11.425`), frame projecting
  0.012–0.055 m, three `roof_seam` vertical bars at `x = 7.04 / 7.20 / 7.36`.
  It must remain blind (no cut through the wall) unless a separate structure
  review relocates the stair and reissues this brief.

## 7. Roof relation (LOCKED)

- **4-storey envelope relation:** flat roof deck at `z = 12.0 m` plus the
  approved shallow hip standing-seam roof, eave `z = 12.0 m` (`eave_z_m`),
  ridge `z = 14.24 m` (`ridge_z_m`), rise `2.24 m`, ridge line at `y = 7.80 m`
  (`DEPTH/2`), ridge from `x = 2.20` to `x = 12.20`, eave/overhang perimeter
  `x ∈ [-0.45, 14.85]`, `y ∈ [-0.45, 16.05]`, overhang `0.45 m`, pitch
  `atan(2.24/7.8) = 16.02°`, overhang eave z = `11.8708 m`. Two flat
  skylights `0.80 × 1.10 m` at front-slope plan centres `(4.20, 3.25)` and
  `(10.20, 3.25)`; ridge profile stays clean (no roof clutter, no front
  rooftop units).
- The 4 m front-elevation inspection views (camera `y = −4.0`, e.g.
  `3.3,-4.0,5.6` and `10.8,-4.0,8.3`) and the 3/4 view are observation
  references only; they do not authorize changing the roof or massing.
  Roof type/height/overhang/footprint are LOCKED; roof finish/material and
  seam detail are appearance-level.

## 8. Door and room-unit footprint (LOCKED)

- **Two units per floor**, unit 0 on the left (`x < 7.2`) and unit 1 on the
  right (`x > 7.2`); 6 rooms per unit + shared core, enforced by
  `check_zoning` (no overlaps, full-floor area accounting 224.64 m², upper
  common share ≤ 0.17 of gross).
- **Unit bounds LOCKED** (metres, `x1,y1,x2,y2`):
  - Core/common: ground `5.45, 0, 8.95, 15.6`; upper `5.45, 6.5, 8.95, 15.6`.
  - Gallery (both units): unit 0 `4.00, 6.5, 5.45, 11.0`; unit 1
    `8.95, 6.5, 10.40, 11.0`.
  - Living: ground floor within unit width `0–5.45` / `8.95–14.4`,
    `y 0–living_end`; upper floors `0–7.2` / `7.2–14.4`, `y 0–living_end`.
    `living_end = Random(seed+unit).uniform(4.10, 4.50)` (seed 17 gives
    deterministic values; generated JSON is authoritative for the instance).
  - Kitchen: ground `0–5.45` / `8.95–14.4`, `y living_end–6.5`; upper
    `0–7.2` / `7.2–14.4`, `y living_end–6.5`.
  - Bath: unit 0 `0, 6.5, 4.00, 8.8`; unit 1 `10.40, 6.5, 14.4, 8.8`.
  - Utility: unit 0 `0, 8.8, 4.00, 11.0`; unit 1 `10.40, 8.8, 14.4, 11.0`.
  - Bedroom: unit 0 `0, 11.0, 5.45, 15.6`; unit 1 `8.95, 11.0, 14.4, 15.6`.
- **Doors LOCKED:** entrance opening 1.90 × 2.50 at `x = 7.20` (leaf
  1.10 × 2.20); interior unit doors default `1.06 m wide × 2.20 m high`
  (`door(x, half=0.53, height=2.2)`): lobby doors at `y = 7.15` in both core
  walls; unit doors at `hall_x = 4.725` (unit 0) / `9.675` (unit 1) on
  `y = CORE_FRONT = 6.5` and `y = BEDROOM_START = 11.0`; bath door on
  `service_wall` at `y = 7.75`, utility door at `y = 9.85`. No new doors or
  removed doors; no furniture may block the door clearance.

## 9. Routes and collision boundaries (LOCKED)

- **Routes LOCKED (10 total, from `make_walkup`):**
  - `outside`: `[(0.5, -2.0, 0), (13.9, -2.0, 0)]` along the sidewalk; must
    remain clear (0.11 m capsule sweep; planter/shrub/tree stay outside it).
  - `walkup_flat{floor}_{unit}` for floors 0–3 × units 0–1 (8 routes): each
    starts and ends at street entry `(7.20, -2.0, 0)`, climbs via the lobby
    and stairs to the flat on the target floor, visits living, bath, utility
    and bedroom, and returns.
  - `all_stairs_and_homes`: concatenation of all eight flat routes.
- **Collision LOCKED:** exported chunks `shell`, `floor0`–`floor3`
  (including `stair0`–`stair2`) collide; `detail0`–`detail3` are
  non-colliding (`collide = not name.startswith("detail")`);
  `finish_*` / `node_finish_*` meshes are skipped for collision. Collision
  geometry derives from the same wall/slab/stair solids as the layout; do not
  add colliding decoration or remove structural collision. Door leaves are
  animated with authored collision; interior fit-out must not obstruct the
  routes or door swings.

## 10. Vegetation no-collision proxy boundary (LOCKED)

- The two K-41 vegetation placements are **finish-only visual geometry**
  (`finish_shell_vegetation_bark` / `finish_shell_vegetation_leaf`) and create
  **no collision body and no collision proxy**; the colliding shell retains
  only the grounded basalt/soil boxes.
- Fixed placements (LOCKED): `broadleaf-young` street tree at
  `(3.60, -1.10, 0.02)`, scale `0.40`, soil bed
  `x 2.85–4.35, y −1.85–−0.45, z 0.001–0.02`; `shrub-rounded` at
  `(13.525, -0.75, 0.47)`, scale `0.29`, on planter soil
  `x 13.09–13.96, y −1.21–−0.29, z 0.46–0.47`, within basalt planter
  `(13.05, -1.25, 0.02) – (14.0, -0.25, 0.46)`.
- Boundaries: tree/shrub bounds must stay within their soil/planter footprint
  x/y ranges; tree must stay clear of the facade plinth and the `outside`
  route (`y = -2.0`, radius 0.11 m); planter must stay out of the building
  and out of the `outside` sweep; sidewalk band is `y ∈ [-2.20, -0.15]`.
  Vegetation may be swapped/re-tuned within these bounds by the appearance
  seat only if the no-collision proxy rule and these clearance boundaries
  remain unchanged.

## 11. Appearance-seat authority vs. blocked changes

May change (decorative/finish level only): brick/stone/panel colours and
materials, mortar/relief profiles, cornice/belt/plinth finish and projections
within existing wall envelope, window frames/mullions/glazing/sills/guards,
entrance canopy/door hardware/sidelight styling inside the fixed opening,
roof finish/seam appearance (not geometry), street furniture within the
sidewalk band, vegetation species/appearance within the fixed proxy/clearance
budget, and concept/screenshot views.

Must not change (LOCKED): footprint 14.4 × 15.6 m; 4 storeys × 3.0 m; core
x 5.45–8.95 and stair x 7.15–8.95 / y 8.0–13.6; absence of added frame
columns/beams; front window centres `[1.60, 5.05, 9.10, 12.55]`, size
1.25 × 1.65, sill 0.90, head 2.55; entrance axis 7.20 and opening
1.90 × 2.50; rear/side opening positions; central axis blind-slit fallback
0.55 × 1.85 at x = 7.20 floors 2–4; roof eave/ridge/overhang/pitch;
room/unit footprint and door positions; routes and collision classification;
vegetation placement bounds and no-collision rule.

## 11a. Perspective limitation for the appearance seat (LOCKED rule)

- The original `concept-A-warm-sandstone-pine.png` (and concept B) is a
  **decorative/style reference only**. It must not be used to derive exterior
  geometry, horizontal or vertical window perspectives/alignment, corner
  distances, or storey-height proportions.
- Every exterior form and dimension must cite the code-locked values in this
  brief and real orthographic / GEFS screenshots (for example the 4 m
  front-elevation readback frames and `geometry-audit.json`). Concept images
  do not override code values and must not be reverse-engineered into
  structure.
- The appearance specialist must explicitly identify and avoid perspective
  distortion in its own concept/review views (use orthographic or matched
  camera/lens and report camera parameters); do not infer or adjust window
  spacing, sill/head lines, or floor heights from a perspective image.

## 12. Lock and traceability

- Contract lock: `structure-brief.lock.json` contains SHA-256 of this file,
  `structure-brief.json`, and every source file above, pinned to worktree
  branch `agents/procedural-city-incremental-uploads` base revision
  `37176227f334e84168bd1f16755c8fa72cafd3fd`.
- Any later structure change requires a new brief revision and new lock hash;
  the appearance seat consumes this lock hash only.
