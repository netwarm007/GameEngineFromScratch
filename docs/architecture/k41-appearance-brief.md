# K-41 appearance brief

Status: revision 1; **consumes locked growth structure revision 1**.
Input authority: `docs/architecture/k41-growth-structure-brief.md` and
`scripts/vegetation_structure_spec.json` (locked).
Machine-readable source: `scripts/vegetation_appearance_spec.json`
(`schema = gefs.vegetation-appearance.v1`).

## Scope boundary

This brief only consumes the locked structure. It may choose:

- canopy form wording for art review (it may not edit canopy bounds);
- leaf, needle, pinna, petal and bloom density counts per LOD;
- leaf/petal/blade size ranges;
- seasonal palette (spring/summer/autumn/winter) and petal palette;
- bark/stem palette, bark and leaf roughness;
- alpha cutout threshold (fixed at 0.5 to match `pbr.frag.hlsl` discard).

It may **not** change morphology, trunk/branch hierarchy, proportions, canopy
bounds, LOD distances, placement bounds, wind response or collision
boundary. The validator checks that each manifest embeds exactly the locked
structure block alongside this appearance block, so an appearance edit
cannot silently alter structure.

## Design decisions

- **Canopy silhouette** stays structure-locked; appearance names the intended
  massing (dense dome, open ovoid, layered dome, ascending/broad/wind-swept
  crowns, tiered/narrow-drooping/sparse conical crowns, tussocks, fountains,
  runners and moss cushions) for material and density tuning only.
- **Leaf density** is expressed as per-LOD card/bloom/blade counts and
  attached to structure-owned branch/frond/stem anchors. Card sizes are ratios
of the locked species height so appearance scales do not change proportions.
- **Seasonal palette** records four seasons per species: fresh spring green,
  summer body colour, autumn warm shift, winter muted/desaturated tone. Conifer
  palettes stay evergreen with slight seasonal luminance changes; grass shifts
  to dry straw in autumn/winter; flower petals keep species identity with
  spring brightening, autumn warming and winter desaturation.
- **Material families**: bark is a rough brown bark material (0.86-0.90);
  foliage/needles are alpha-cutout leaf atlases (0.64-0.72); grass blades are
  an opaque striped atlas (0.68); conifer fronds/needles are an opaque needle
  streak atlas (0.72); groundcover and fern use the leaf cutout atlas; flower
  petals use per-species petal cutout atlases. Shared atlases are reused, one
  material set per species, no per-instance texture duplication.
- **Alpha/cutout**: cutout threshold 0.5, alpha masks stored in atlas alpha;
  solid geometry (grass blades, conifer fronds) samples fully opaque atlases.
- **Parameterization range**: leaf density, leaf size, palette and roughness
  are data fields in the manifest appearance block; they scale within the
  locked structure and never move branch attachment points or bounds.

## Per-species appearance table

| Species | Canopy form | Density per LOD | Leaf / petal size ratio | Bark palette / roughness | Leaf roughness | Seasonal palette (spring / summer / autumn / winter) |
| --- | --- | --- | --- | --- | --- | --- |
| `grass-meadow` | tussock tuft | blade_counts=[150, 55, 14] | size=[0.55, 1.0] | [0.25, 0.4, 0.12] / 0.68 | 0.68 | (0.26,0.45,0.12) / (0.24,0.42,0.10) / (0.48,0.40,0.15) / (0.38,0.34,0.22) |
| `shrub-rounded` | rounded dense dome | leaf_cards=[1150, 460, 240] | size=[0.055, 0.095] | [0.24, 0.14, 0.07] / 0.86 | 0.71 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `shrub-thorny` | upright open ovoid | leaf_cards=[850, 380, 190] | size=[0.055, 0.095] | [0.24, 0.14, 0.07] / 0.86 | 0.71 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `shrub-broad` | wide layered dome | leaf_cards=[1300, 520, 230] | size=[0.055, 0.095] | [0.24, 0.14, 0.07] / 0.86 | 0.71 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `flower-daisy` | daisy-headed tussock | bloom_counts=[18, 10, 4]; rosette_cards=[6, 4, 3] | size=[0.1, 0.17]; petal=[0.9, 0.86, 0.62] | [0.18, 0.36, 0.09] / 0.75 | 0.64 | (0.26,0.44,0.14) / (0.22,0.42,0.14) / (0.38,0.34,0.13) / (0.24,0.26,0.17) |
| `flower-bell` | arching bell tussock | bloom_counts=[12, 7, 5]; rosette_cards=[6, 4, 3] | size=[0.08, 0.13]; petal=[0.48, 0.3, 0.72] | [0.18, 0.36, 0.09] / 0.75 | 0.64 | (0.26,0.44,0.14) / (0.22,0.42,0.14) / (0.38,0.34,0.13) / (0.24,0.26,0.17) |
| `flower-broad` | broad-petal tussock | bloom_counts=[18, 10, 4]; rosette_cards=[6, 4, 3] | size=[0.1, 0.17]; petal=[0.82, 0.2, 0.24] | [0.18, 0.36, 0.09] / 0.75 | 0.64 | (0.26,0.44,0.14) / (0.22,0.42,0.14) / (0.38,0.34,0.13) / (0.24,0.26,0.17) |
| `broadleaf-young` | ascending ovoid crown | leaf_cards=[3630, 1520, 510] | size=[0.04, 0.068] | [0.24, 0.14, 0.07] / 0.88 | 0.70 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `broadleaf-mature` | broad spreading dome | leaf_cards=[3530, 1440, 500] | size=[0.04, 0.068] | [0.24, 0.14, 0.07] / 0.88 | 0.70 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `broadleaf-wind` | wind-swept offset dome | leaf_cards=[3630, 1520, 510] | size=[0.04, 0.068] | [0.24, 0.14, 0.07] / 0.88 | 0.70 | (0.30,0.48,0.15) / (0.18,0.38,0.12) / (0.46,0.31,0.10) / (0.28,0.24,0.18) |
| `conifer-pine` | tiered conical crown | spray_counts=[7, 5, 2] | size=[0.04, 0.07] | [0.24, 0.16, 0.08] / 0.90 | 0.72 | (0.14,0.32,0.13) / (0.08,0.24,0.10) / (0.10,0.22,0.09) / (0.07,0.19,0.11) |
| `conifer-spruce` | narrow drooping conical crown | spray_counts=[8, 5, 2] | size=[0.04, 0.07] | [0.24, 0.16, 0.08] / 0.90 | 0.72 | (0.14,0.32,0.13) / (0.08,0.24,0.10) / (0.10,0.22,0.09) / (0.07,0.19,0.11) |
| `conifer-alpine` | sparse open columnar crown | spray_counts=[7, 4, 2] | size=[0.04, 0.07] | [0.24, 0.16, 0.08] / 0.90 | 0.72 | (0.14,0.32,0.13) / (0.08,0.24,0.10) / (0.10,0.22,0.09) / (0.07,0.19,0.11) |
| `groundcover-fern` | fountain of arching pinnate fronds | leaf_cards=[392, 180, 60]; pinnae_pairs_per_frond=[14, 10, 6] | size=[0.14, 0.24] | [0.12, 0.28, 0.08] / 0.78 | 0.66 | (0.26,0.45,0.14) / (0.20,0.42,0.12) / (0.42,0.34,0.12) / (0.26,0.26,0.17) |
| `groundcover-vine` | ground mat of trailing runners | leaf_cards=[360, 160, 70] | size=[0.2, 0.32] | [0.12, 0.28, 0.08] / 0.78 | 0.66 | (0.26,0.45,0.14) / (0.20,0.42,0.12) / (0.42,0.34,0.12) / (0.26,0.26,0.17) |
| `groundcover-moss` | overlapping cushion mounds | leaf_cards=[600, 300, 80] | size=[0.18, 0.32] | [0.1, 0.24, 0.08] / 0.80 | 0.70 | (0.20,0.40,0.13) / (0.16,0.34,0.12) / (0.24,0.33,0.11) / (0.17,0.26,0.13) |

## Material parameter summary

- `bark_roughness`: 0.68 (grass stem), 0.75 (flower stem), 0.78 (groundcover
  stem), 0.80 (moss stem), 0.86 (shrub), 0.88 (broadleaf), 0.90 (conifer).
- `leaf_roughness`: 0.64-0.72 across foliage, petals, blades and needles.
- `alpha_cutout`: 0.50 for every species (matches `pbr.frag.hlsl` discard).
- Palettes are linear RGBA base colours for the material record; textured
  foliage/petal/blade/needle materials sample the shared atlases as before.

## Open appearance follow-ups (not claimed as done)

- Seasonal palettes are authored and exposed as manifest parameters, but
  the runtime does not yet swap to a seasonal texture/shader variant; a
  rendered seasonal variant is not claimed by this round.
- Per-leaf shadow coefficient textures and normal/AO maps remain open per
  the vegetation design doc; only albedo/alpha atlases are delivered.

## Validator mapping

`scripts/validate_vegetation.py` fails when a manifest appearance block
differs from this spec, palette/roughness ranges are invalid, alpha cutout
drifts from the 0.5 shader threshold, density counts do not decrease per LOD,
or the locked structure block no longer matches the structure brief.

