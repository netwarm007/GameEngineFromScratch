# K-41 growth structure brief (locked)

Status: **LOCKED revision 1** (growth-structure authority).
Machine-readable normative source: `scripts/vegetation_structure_spec.json`
(`schema = gefs.vegetation-structure.v1`).

This brief was locked before any appearance or modeling work in the K-41
structure-first round. The appearance brief
(`docs/architecture/k41-appearance-brief.md`) consumes this document and may not
change morphology, trunk/branch hierarchy, proportions, canopy bounds, LOD
policy, placement bounds, wind response or collision boundary.

## Authority order

1. Growth-structure authority (this brief) locks morphology, trunk/branch
   hierarchy, proportions, placement bounds, LOD policy, species silhouette,
   wind behaviour and the visual-only collision boundary.
2. Appearance specialist consumes the locked structure and may only design
   canopy form wording, leaf/branch density, seasonal palette, bark/leaf
   material family, roughness, alpha/cutout threshold and bounded parameter
   ranges. It cannot alter growth topology or silhouette constraints.
3. Modeling/assets produces Blender/OGEX/atlas outputs from both specs and
   proves deterministic repeat, package integrity and real Viewer acceptance.

## Global structural rules

- Every plant is grounded at `z = 0` with its base anchored at the placement
  origin (`placement.anchor = "base"`). Geometry may not sink below grade
  (validator tolerance: `-0.05*height - 0.01 m`) and must reach grade within
  `0.15*height + 0.02 m`.
- Canopy bounds are enforced as a hard envelope: vertical span
  `[bottom_ratio, top_ratio] * height` and horizontal extent bounded by
  `radius * spread_ratio` (or `bounds_radius_m` for wind-offset crowns).
  Leaf cards are clamped with their card extent included.
- Trunk, scaffold branches, secondary branches and twigs (broadleaf) or
  whorled tier fronds and twiglet sprays (conifer) are real tapered geometry.
  Leaf cards and petal cards are placed only on branch/frond/stem anchors
  inside the locked envelope, never as free-floating scatter.
- LOD policy is structure-owned: three LODs, strictly decreasing vertex and
  triangle counts, explicit distances, decimate ratios and branch-density
  multipliers. Family triangle budgets from the vegetation design doc are
  enforced by the validator.
- Placement uses shared templates: one base-anchored template per species with
  `min_spacing_m`, `bounds_radius_m` and `max_slope_deg`. Runtime instancing
  reuses the template; placement does not edit geometry.
- Wind response is authored per species as `none`, `trunk`, `branch` or
  `leaf` with a strength range and stiffness class; it is metadata for the
  shared wind contract and does not change static structure.
- Collision boundary: **no collision proxy** is emitted (`proxy = false`).
  The visual envelope is recorded as `envelope_height_m` and
  `envelope_radius_m` and is visual-only. A collision proxy requires a
  separate authored specification before it may be added.

## Family morphology

| Family | Morphology locked by this brief |
| --- | --- |
| Shrub | Multi-stem basal clump (3-5 stems from a common crown), each stem forks into two branch levels (primaries and secondaries); leaf cards anchor on branch segments. |
| Broadleaf | Single central leader (straight or wind-curved downwind) with scaffold primaries, secondaries and tertiary twigs; leaf cards anchor on all branch levels. |
| Conifer | Excurrent monopodial trunk with whorled tier fronds radiates from the trunk and secondary twiglet sprays along each frond; droop and tier taper define the conical crown. |
| Grass | Tuft of bent, tapered double-sided blades grouped into basal tillers; blades arch outward from grounded tiller centres. |
| Flower | Basal leaf rosette with unbranched stems, each stem ending in one terminal bloom head (drooping for bell); petal cards radiate from the terminal attachment. |
| Groundcover fern | Basal crown of arching pinnate fronds; a tapered rachis carries paired pinna leaf cards. |
| Groundcover vine | Ground-hugging runners radiating from the root with alternating leaves along the runner path. |
| Groundcover moss | Low cushion colony of overlapping low mounds with short shoots and dense tiny leaf cards on the mound surfaces. |

## Species structure table

| Species | Family | Morphology | H / R (m) | Trunk / stems | Branch hierarchy | Canopy bounds | LOD policy | Placement | Wind | Collision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `grass-meadow` | grass | tufted meadow grass with bent tapered blades rising from basal tillers | 0.75 / 0.90 | none | L1; tillers=9; angle=0-42 deg | tuft z=[0.00,1.00]H spread=0.85 | dist 0/12/30 m; decimate 1/0.75/0.5; density 1/1/1 | base; spacing>=0.25m; radius=0.9m; slope<=25deg | leaf; strength 0.25-0.65; flexible | proxy=false (visual envelope 0.75 x 0.9 m) |
| `shrub-rounded` | shrub | rounded multi-stem shrub, stems fork into two branch levels with leafed outer canopy | 1.80 / 1.55 | 4 x h=0.66H r=0.026H taper=0.35 | L2; primaries=12; secondary/primary=2; angle=35-70 deg | ellipsoid z=[0.20,0.98]H spread=1.00 | dist 0/22/55 m; decimate 1/0.65/0.35; density 1/0.65/0.4 | base; spacing>=1m; radius=1.55m; slope<=28deg | branch; strength 0.35-0.8; medium | proxy=false (visual envelope 1.8 x 1.55 m) |
| `shrub-thorny` | shrub | stiff angular thorny scrub with upright stems and sparse open interior | 2.20 / 1.20 | 3 x h=0.72H r=0.026H taper=0.32 | L2; primaries=15; secondary/primary=1; angle=20-48 deg | upright-ovoid z=[0.18,0.97]H spread=0.95 | dist 0/22/55 m; decimate 1/0.65/0.35; density 1/0.6/0.35 | base; spacing>=0.8m; radius=1.2m; slope<=32deg | branch; strength 0.3-0.7; stiff | proxy=false (visual envelope 2.2 x 1.2 m) |
| `shrub-broad` | shrub | broad spreading multi-stem shrub with layered outward branches | 2.70 / 2.10 | 5 x h=0.58H r=0.024H taper=0.35 | L2; primaries=18; secondary/primary=2; angle=45-78 deg | wide-ellipsoid z=[0.16,0.96]H spread=1.00 | dist 0/22/55 m; decimate 1/0.65/0.35; density 1/0.6/0.35 | base; spacing>=1.3m; radius=2.1m; slope<=25deg | branch; strength 0.4-0.85; medium | proxy=false (visual envelope 2.7 x 2.1 m) |
| `flower-daisy` | flower | upright forb with basal leaf rosette and terminal daisy bloom heads | 0.72 / 0.75 | none | L1; stem_segments=2; angle=0-10 deg | tussock z=[0.00,1.00]H spread=0.95 | dist 0/12/30 m; decimate 1/0.65/0.35; density 1/1/1 | base; spacing>=0.3m; radius=0.75m; slope<=25deg | leaf; strength 0.3-0.6; flexible | proxy=false (visual envelope 0.72 x 0.75 m) |
| `flower-bell` | flower | tall arching forb with basal leaf rosette and drooping terminal bell blooms | 1.15 / 0.80 | none | L1; stem_segments=2; angle=8-22 deg | tussock z=[0.00,1.00]H spread=0.95 | dist 0/12/30 m; decimate 1/0.65/0.35; density 1/1/1 | base; spacing>=0.35m; radius=0.8m; slope<=25deg | leaf; strength 0.3-0.65; flexible | proxy=false (visual envelope 1.15 x 0.8 m) |
| `flower-broad` | flower | broad-petal meadow forb with basal leaf rosette and wide terminal bloom heads | 0.85 / 0.85 | none | L1; stem_segments=2; angle=0-14 deg | tussock z=[0.00,1.00]H spread=0.95 | dist 0/12/30 m; decimate 1/0.65/0.35; density 1/1/1 | base; spacing>=0.35m; radius=0.85m; slope<=25deg | leaf; strength 0.3-0.6; flexible | proxy=false (visual envelope 0.85 x 0.85 m) |
| `broadleaf-young` | broadleaf | young excurrent deciduous tree with central leader and ascending scaffold branches | 4.80 / 1.90 | 1 x h=0.86H r=0.020H taper=0.14 | L3; primaries=6; secondary/primary=2; twigs/secondary=2; angle=32-52 deg | ovoid z=[0.30,0.98]H spread=1.00 | dist 0/35/80 m; decimate 1/0.85/0.75; density 1/0.65/0.4 | base; spacing>=2.2m; radius=1.9m; slope<=25deg | branch; strength 0.3-0.7; medium | proxy=false (visual envelope 4.8 x 1.9 m) |
| `broadleaf-mature` | broadleaf | mature decurrent deciduous tree with clear bole, spreading scaffold limbs and twigs | 7.50 / 3.30 | 1 x h=0.88H r=0.020H taper=0.12 | L3; primaries=8; secondary/primary=3; twigs/secondary=2; angle=42-66 deg | broad-dome z=[0.34,0.97]H spread=1.00 | dist 0/35/80 m; decimate 1/0.85/0.75; density 1/0.65/0.4 | base; spacing>=4m; radius=3.3m; slope<=22deg | branch; strength 0.35-0.8; medium | proxy=false (visual envelope 7.5 x 3.3 m) |
| `broadleaf-wind` | broadleaf | wind-bent deciduous tree: grounded base, leader curves downwind (+X), crown offset | 7.00 / 3.80 | 1 x h=0.86H r=0.020H taper=0.12 lean=0.16 | L3; primaries=7; secondary/primary=3; twigs/secondary=2; angle=38-62 deg | wind-swept-dome z=[0.34,0.96]H spread=0.75 | dist 0/35/80 m; decimate 1/0.85/0.75; density 1/0.65/0.4 | base; spacing>=3.8m; radius=3.8m; slope<=20deg | branch; strength 0.6-1.2; flexible | proxy=false (visual envelope 7 x 3.8 m) |
| `conifer-pine` | conifer | small pine with monopodial trunk, whorled tier branches and tapered spire | 5.50 / 1.90 | 1 x h=0.98H r=0.022H taper=0.08 | L2; primaries=9; secondary/primary=6; tiers=13; angle=78-98 deg | conical z=[0.18,0.97]H spread=1.00 | dist 0/35/80 m; decimate 1/0.9/0.85; density 1/0.72/0.5 | base; spacing>=1.6m; radius=1.9m; slope<=28deg | branch; strength 0.35-0.75; medium | proxy=false (visual envelope 5.5 x 1.9 m) |
| `conifer-spruce` | conifer | mature spruce with dense drooping whorled branches and a fine spire | 8.50 / 2.30 | 1 x h=0.99H r=0.020H taper=0.06 | L2; primaries=10; secondary/primary=7; tiers=14; angle=82-102 deg | narrow-conical z=[0.16,0.98]H spread=1.00 | dist 0/35/80 m; decimate 1/0.9/0.85; density 1/0.7/0.48 | base; spacing>=2m; radius=2.3m; slope<=26deg | branch; strength 0.4-0.85; medium | proxy=false (visual envelope 8.5 x 2.3 m) |
| `conifer-alpine` | conifer | sparse alpine pine with exposed lower trunk and open irregular crown | 4.80 / 1.05 | 1 x h=0.97H r=0.020H taper=0.07 | L2; primaries=9; secondary/primary=4; tiers=13; angle=75-100 deg | sparse-columnar z=[0.30,0.96]H spread=1.00 | dist 0/35/80 m; decimate 1/0.9/0.85; density 1/0.7/0.48 | base; spacing>=1.1m; radius=1.05m; slope<=32deg | branch; strength 0.3-0.7; stiff | proxy=false (visual envelope 4.8 x 1.05 m) |
| `groundcover-fern` | groundcover | basal crown of arching pinnate fern fronds with paired pinnae along each rachis | 0.55 / 1.10 | none | L1; fronds=14; pinnae_pairs=14; angle=50-82 deg | fountain z=[0.00,1.00]H spread=1.00 | dist 0/14/35 m; decimate 1/0.65/0.35; density 1/0.65/0.38 | base; spacing>=0.7m; radius=1.1m; slope<=32deg | leaf; strength 0.3-0.6; flexible | proxy=false (visual envelope 0.55 x 1.1 m) |
| `groundcover-vine` | groundcover | trailing ground-hugging runners radiating from a central root with alternating leaves | 0.35 / 1.25 | none | L1; runners=7; nodes_per_runner=8; angle=78-95 deg | mat z=[0.00,1.00]H spread=1.00 | dist 0/14/35 m; decimate 1/0.65/0.35; density 1/0.65/0.4 | base; spacing>=0.8m; radius=1.25m; slope<=34deg | leaf; strength 0.25-0.55; flexible | proxy=false (visual envelope 0.35 x 1.25 m) |
| `groundcover-moss` | groundcover | low cushion colony of overlapping moss mounds with dense short shoots | 0.18 / 1.00 | none | L1; mounds=6; shoots_per_mound=10; angle=55-90 deg | cushion z=[0.00,1.00]H spread=1.00 | dist 0/10/25 m; decimate 1/0.65/0.35; density 1/0.65/0.35 | base; spacing>=0.45m; radius=1m; slope<=20deg | none; strength 0-0; rigid | proxy=false (visual envelope 0.18 x 1 m) |

## Per-species structural detail

### `grass-meadow`

- Morphology: tufted meadow grass with bent tapered blades rising from basal tillers.
- Proportions: height 0.75 m, radius 0.90 m, trunk none (basal crown).
- Branch hierarchy: {"blade_segments": 2, "levels": 1, "primary_angle_deg": [0, 42], "primary_count": 0, "primary_length_ratio": [0.55, 1.0], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0, "tillers": 9}.
- Canopy bounds: tuft, z in [0.00H, 1.00H], spread 0.85, offset center none.
- LOD: distances [0, 12, 30] m, decimate [1.0, 0.75, 0.5], branch density [1.0, 1.0, 1.0].
- Placement: anchor base, min spacing 0.25 m, bounds radius 0.90 m, max slope 25 deg.
- Wind: mode leaf, strength [0.25, 0.65], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 0.75 m height x 0.90 m radius.

### `shrub-rounded`

- Morphology: rounded multi-stem shrub, stems fork into two branch levels with leafed outer canopy.
- Proportions: height 1.80 m, radius 1.55 m, trunk 4 stem(s), height 0.66H, base radius 0.0260H, taper 0.35.
- Branch hierarchy: {"levels": 2, "primary_angle_deg": [35, 70], "primary_count": 12, "primary_length_ratio": [0.5, 0.9], "secondary_angle_deg": [25, 50], "secondary_length_ratio": [0.25, 0.45], "secondary_per_primary": 2}.
- Canopy bounds: ellipsoid, z in [0.20H, 0.98H], spread 1.00, offset center none.
- LOD: distances [0, 22, 55] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.65, 0.4].
- Placement: anchor base, min spacing 1.00 m, bounds radius 1.55 m, max slope 28 deg.
- Wind: mode branch, strength [0.35, 0.8], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 1.80 m height x 1.55 m radius.

### `shrub-thorny`

- Morphology: stiff angular thorny scrub with upright stems and sparse open interior.
- Proportions: height 2.20 m, radius 1.20 m, trunk 3 stem(s), height 0.72H, base radius 0.0260H, taper 0.32.
- Branch hierarchy: {"levels": 2, "primary_angle_deg": [20, 48], "primary_count": 15, "primary_length_ratio": [0.5, 0.9], "secondary_angle_deg": [25, 55], "secondary_length_ratio": [0.25, 0.45], "secondary_per_primary": 1}.
- Canopy bounds: upright-ovoid, z in [0.18H, 0.97H], spread 0.95, offset center none.
- LOD: distances [0, 22, 55] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.6, 0.35].
- Placement: anchor base, min spacing 0.80 m, bounds radius 1.20 m, max slope 32 deg.
- Wind: mode branch, strength [0.3, 0.7], stiffness stiff.
- Collision boundary: no proxy; visual-only envelope 2.20 m height x 1.20 m radius.

### `shrub-broad`

- Morphology: broad spreading multi-stem shrub with layered outward branches.
- Proportions: height 2.70 m, radius 2.10 m, trunk 5 stem(s), height 0.58H, base radius 0.0240H, taper 0.35.
- Branch hierarchy: {"levels": 2, "primary_angle_deg": [45, 78], "primary_count": 18, "primary_length_ratio": [0.55, 0.95], "secondary_angle_deg": [28, 55], "secondary_length_ratio": [0.25, 0.45], "secondary_per_primary": 2}.
- Canopy bounds: wide-ellipsoid, z in [0.16H, 0.96H], spread 1.00, offset center none.
- LOD: distances [0, 22, 55] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.6, 0.35].
- Placement: anchor base, min spacing 1.30 m, bounds radius 2.10 m, max slope 25 deg.
- Wind: mode branch, strength [0.4, 0.85], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 2.70 m height x 2.10 m radius.

### `flower-daisy`

- Morphology: upright forb with basal leaf rosette and terminal daisy bloom heads.
- Proportions: height 0.72 m, radius 0.75 m, trunk none (basal crown).
- Branch hierarchy: {"basal_rosette": true, "bloom_attachment": "terminal", "levels": 1, "primary_angle_deg": [0, 10], "primary_count": 0, "primary_length_ratio": [0.6, 1.0], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0, "stem_segments": 2}.
- Canopy bounds: tussock, z in [0.00H, 1.00H], spread 0.95, offset center none.
- LOD: distances [0, 12, 30] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 1.0, 1.0].
- Placement: anchor base, min spacing 0.30 m, bounds radius 0.75 m, max slope 25 deg.
- Wind: mode leaf, strength [0.3, 0.6], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 0.72 m height x 0.75 m radius.

### `flower-bell`

- Morphology: tall arching forb with basal leaf rosette and drooping terminal bell blooms.
- Proportions: height 1.15 m, radius 0.80 m, trunk none (basal crown).
- Branch hierarchy: {"basal_rosette": true, "bloom_attachment": "terminal-drooping", "levels": 1, "primary_angle_deg": [8, 22], "primary_count": 0, "primary_length_ratio": [0.65, 1.0], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0, "stem_segments": 2}.
- Canopy bounds: tussock, z in [0.00H, 1.00H], spread 0.95, offset center none.
- LOD: distances [0, 12, 30] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 1.0, 1.0].
- Placement: anchor base, min spacing 0.35 m, bounds radius 0.80 m, max slope 25 deg.
- Wind: mode leaf, strength [0.3, 0.65], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 1.15 m height x 0.80 m radius.

### `flower-broad`

- Morphology: broad-petal meadow forb with basal leaf rosette and wide terminal bloom heads.
- Proportions: height 0.85 m, radius 0.85 m, trunk none (basal crown).
- Branch hierarchy: {"basal_rosette": true, "bloom_attachment": "terminal", "levels": 1, "primary_angle_deg": [0, 14], "primary_count": 0, "primary_length_ratio": [0.6, 1.0], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0, "stem_segments": 2}.
- Canopy bounds: tussock, z in [0.00H, 1.00H], spread 0.95, offset center none.
- LOD: distances [0, 12, 30] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 1.0, 1.0].
- Placement: anchor base, min spacing 0.35 m, bounds radius 0.85 m, max slope 25 deg.
- Wind: mode leaf, strength [0.3, 0.6], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 0.85 m height x 0.85 m radius.

### `broadleaf-young`

- Morphology: young excurrent deciduous tree with central leader and ascending scaffold branches.
- Proportions: height 4.80 m, radius 1.90 m, trunk 1 stem(s), height 0.86H, base radius 0.0200H, taper 0.14.
- Branch hierarchy: {"levels": 3, "primary_angle_deg": [32, 52], "primary_count": 6, "primary_height_ratio": [0.28, 0.74], "primary_length_ratio": [0.45, 0.8], "secondary_angle_deg": [28, 48], "secondary_length_ratio": [0.3, 0.5], "secondary_per_primary": 2, "tertiary_length_ratio": [0.15, 0.28], "tertiary_per_secondary": 2}.
- Canopy bounds: ovoid, z in [0.30H, 0.98H], spread 1.00, offset center none.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.85, 0.75], branch density [1.0, 0.65, 0.4].
- Placement: anchor base, min spacing 2.20 m, bounds radius 1.90 m, max slope 25 deg.
- Wind: mode branch, strength [0.3, 0.7], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 4.80 m height x 1.90 m radius.

### `broadleaf-mature`

- Morphology: mature decurrent deciduous tree with clear bole, spreading scaffold limbs and twigs.
- Proportions: height 7.50 m, radius 3.30 m, trunk 1 stem(s), height 0.88H, base radius 0.0200H, taper 0.12.
- Branch hierarchy: {"levels": 3, "primary_angle_deg": [42, 66], "primary_count": 8, "primary_height_ratio": [0.34, 0.78], "primary_length_ratio": [0.55, 0.95], "secondary_angle_deg": [28, 52], "secondary_length_ratio": [0.3, 0.5], "secondary_per_primary": 3, "tertiary_length_ratio": [0.15, 0.28], "tertiary_per_secondary": 2}.
- Canopy bounds: broad-dome, z in [0.34H, 0.97H], spread 1.00, offset center none.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.85, 0.75], branch density [1.0, 0.65, 0.4].
- Placement: anchor base, min spacing 4.00 m, bounds radius 3.30 m, max slope 22 deg.
- Wind: mode branch, strength [0.35, 0.8], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 7.50 m height x 3.30 m radius.

### `broadleaf-wind`

- Morphology: wind-bent deciduous tree: grounded base, leader curves downwind (+X), crown offset.
- Proportions: height 7.00 m, radius 3.80 m, trunk 1 stem(s), height 0.86H, base radius 0.0200H, taper 0.12, wind lean 0.16H.
- Branch hierarchy: {"levels": 3, "primary_angle_deg": [38, 62], "primary_count": 7, "primary_height_ratio": [0.34, 0.78], "primary_length_ratio": [0.55, 0.9], "secondary_angle_deg": [28, 52], "secondary_length_ratio": [0.3, 0.5], "secondary_per_primary": 3, "tertiary_length_ratio": [0.15, 0.28], "tertiary_per_secondary": 2}.
- Canopy bounds: wind-swept-dome, z in [0.34H, 0.96H], spread 0.75, offset center wind lean.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.85, 0.75], branch density [1.0, 0.65, 0.4].
- Placement: anchor base, min spacing 3.80 m, bounds radius 3.80 m, max slope 20 deg.
- Wind: mode branch, strength [0.6, 1.2], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 7.00 m height x 3.80 m radius.

### `conifer-pine`

- Morphology: small pine with monopodial trunk, whorled tier branches and tapered spire.
- Proportions: height 5.50 m, radius 1.90 m, trunk 1 stem(s), height 0.98H, base radius 0.0220H, taper 0.08.
- Branch hierarchy: {"frond_droop_ratio": 0.22, "frond_segments": 4, "length_taper": 0.82, "levels": 2, "primary_angle_deg": [78, 98], "primary_count": 9, "primary_length_ratio": [0.85, 1.0], "secondary_angle_deg": [28, 48], "secondary_length_ratio": [0.25, 0.42], "secondary_per_primary": 6, "tiers": 13}.
- Canopy bounds: conical, z in [0.18H, 0.97H], spread 1.00, offset center none.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.9, 0.85], branch density [1.0, 0.72, 0.5].
- Placement: anchor base, min spacing 1.60 m, bounds radius 1.90 m, max slope 28 deg.
- Wind: mode branch, strength [0.35, 0.75], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 5.50 m height x 1.90 m radius.

### `conifer-spruce`

- Morphology: mature spruce with dense drooping whorled branches and a fine spire.
- Proportions: height 8.50 m, radius 2.30 m, trunk 1 stem(s), height 0.99H, base radius 0.0200H, taper 0.06.
- Branch hierarchy: {"frond_droop_ratio": 0.3, "frond_segments": 4, "length_taper": 0.86, "levels": 2, "primary_angle_deg": [82, 102], "primary_count": 10, "primary_length_ratio": [0.85, 1.0], "secondary_angle_deg": [28, 50], "secondary_length_ratio": [0.25, 0.42], "secondary_per_primary": 7, "tiers": 14}.
- Canopy bounds: narrow-conical, z in [0.16H, 0.98H], spread 1.00, offset center none.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.9, 0.85], branch density [1.0, 0.7, 0.48].
- Placement: anchor base, min spacing 2.00 m, bounds radius 2.30 m, max slope 26 deg.
- Wind: mode branch, strength [0.4, 0.85], stiffness medium.
- Collision boundary: no proxy; visual-only envelope 8.50 m height x 2.30 m radius.

### `conifer-alpine`

- Morphology: sparse alpine pine with exposed lower trunk and open irregular crown.
- Proportions: height 4.80 m, radius 1.05 m, trunk 1 stem(s), height 0.97H, base radius 0.0200H, taper 0.07.
- Branch hierarchy: {"frond_droop_ratio": 0.16, "frond_segments": 4, "length_taper": 0.9, "levels": 2, "primary_angle_deg": [75, 100], "primary_count": 9, "primary_length_ratio": [0.8, 1.0], "secondary_angle_deg": [25, 45], "secondary_length_ratio": [0.22, 0.38], "secondary_per_primary": 4, "tiers": 13}.
- Canopy bounds: sparse-columnar, z in [0.30H, 0.96H], spread 1.00, offset center none.
- LOD: distances [0, 35, 80] m, decimate [1.0, 0.9, 0.85], branch density [1.0, 0.7, 0.48].
- Placement: anchor base, min spacing 1.10 m, bounds radius 1.05 m, max slope 32 deg.
- Wind: mode branch, strength [0.3, 0.7], stiffness stiff.
- Collision boundary: no proxy; visual-only envelope 4.80 m height x 1.05 m radius.

### `groundcover-fern`

- Morphology: basal crown of arching pinnate fern fronds with paired pinnae along each rachis.
- Proportions: height 0.55 m, radius 1.10 m, trunk none (basal crown).
- Branch hierarchy: {"fronds": 14, "levels": 1, "pinnae_pairs": 14, "primary_angle_deg": [50, 82], "primary_count": 0, "primary_length_ratio": [0.75, 1.0], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0}.
- Canopy bounds: fountain, z in [0.00H, 1.00H], spread 1.00, offset center none.
- LOD: distances [0, 14, 35] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.65, 0.38].
- Placement: anchor base, min spacing 0.70 m, bounds radius 1.10 m, max slope 32 deg.
- Wind: mode leaf, strength [0.3, 0.6], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 0.55 m height x 1.10 m radius.

### `groundcover-vine`

- Morphology: trailing ground-hugging runners radiating from a central root with alternating leaves.
- Proportions: height 0.35 m, radius 1.25 m, trunk none (basal crown).
- Branch hierarchy: {"levels": 1, "nodes_per_runner": 8, "primary_angle_deg": [78, 95], "primary_count": 0, "primary_length_ratio": [0.75, 1.0], "runners": 7, "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0}.
- Canopy bounds: mat, z in [0.00H, 1.00H], spread 1.00, offset center none.
- LOD: distances [0, 14, 35] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.65, 0.4].
- Placement: anchor base, min spacing 0.80 m, bounds radius 1.25 m, max slope 34 deg.
- Wind: mode leaf, strength [0.25, 0.55], stiffness flexible.
- Collision boundary: no proxy; visual-only envelope 0.35 m height x 1.25 m radius.

### `groundcover-moss`

- Morphology: low cushion colony of overlapping moss mounds with dense short shoots.
- Proportions: height 0.18 m, radius 1.00 m, trunk none (basal crown).
- Branch hierarchy: {"levels": 1, "mounds": 6, "primary_angle_deg": [55, 90], "primary_count": 0, "primary_length_ratio": [0.25, 0.45], "secondary_angle_deg": [0, 0], "secondary_length_ratio": [0, 0], "secondary_per_primary": 0, "shoots_per_mound": 10}.
- Canopy bounds: cushion, z in [0.00H, 1.00H], spread 1.00, offset center none.
- LOD: distances [0, 10, 25] m, decimate [1.0, 0.65, 0.35], branch density [1.0, 0.65, 0.35].
- Placement: anchor base, min spacing 0.45 m, bounds radius 1.00 m, max slope 20 deg.
- Wind: mode none, strength [0.0, 0.0], stiffness rigid.
- Collision boundary: no proxy; visual-only envelope 0.18 m height x 1.00 m radius.

## Validator mapping

`scripts/validate_vegetation.py` fails when:

- a species manifest structure block differs from this locked spec;
- manifest height, radius, wind mode or LOD distances drift from this spec;
- canopy bounds are unordered, collision proxy is enabled or placement anchor
  is not `base`;
- OGEX LOD geometry leaves the locked envelope, sinks below grade or fails to
  ground;
- LOD vertex/triangle counts do not strictly decrease or fall outside the
  family triangle budgets;
- generated files differ byte-wise from the deterministic reference run.

