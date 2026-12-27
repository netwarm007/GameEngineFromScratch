# Procedural mixed-use building sample

> **Process authority:** the end-to-end stage gates, roles, freeze/change
> control, evidence rules and maintenance duties for this pipeline are defined
> in [procedural-generation-workflow.md](procedural-generation-workflow.md).
> This document remains the implementation guide and measured-evidence
> reference for the generator, package format, runtime and Viewer.

## Project handoff

The sample is an end-to-end pipeline: a parameterized building generator, a
portable directory of generated files, and a GEFS runtime library. It is
already reusable for other instances of this **building grammar**: vary the
profile, floor count, lot frontage, seed, or exhaust route, then load the
result with the same GEFS code. It is not yet a general city generator or a
drop-in Viewer feature.

| What exists | Location | Responsibility |
| --- | --- | --- |
| Offline generator | [`scripts/city_building`](../../scripts/city_building), CLI [`scripts/generate_city_building.py`](../../scripts/generate_city_building.py) | Importable layout and geometry; Blender animation and package export are separate from generation. |
| Generated building package | One output directory per building, e.g. `build/city-masonry` | `building.blend` for visual inspection; `building.json` for layout, routes and animation metadata; `building.stream` and its sibling `.ogex` chunks for GEFS. |
| Runtime library | [`Game/CityBuilding`](../../Game/CityBuilding), CMake target `CityBuildingStream` | OpenGEX chunk residency, scene/Bullet lifetime, and per-instance door state. Loads an exported package without requiring Blender, Python, the `.blend`, or the `.json`. |
| Integration harness | [`Test/Generator/CityBuildingWalk.cpp`](../../Test/Generator/CityBuildingWalk.cpp) | Headless walk routes, collision and residency checks, and a street-door console. Not a runtime dependency. |
| Viewer sample | [`Viewer/CityBuildingPreview.cpp`](../../Viewer/CityBuildingPreview.cpp) | Opt-in Windows walkthrough with two placements, resident-scene rendering, and nearby doors. |

Local Windows Debug coverage includes the four profile/exhaust combinations,
interactive doors, two instances sharing one Bullet world, the physics scene
integration, and the Blender-free Python API.
Headless results do not replace the Viewer verification below or
cross-platform CI.

### Current scope: spatial and architectural structure

The current work prioritizes site and building footprints, floors and
connections, functional zones, entrances, circulation, and composition of
reusable functional units. Here "structure" means this architectural and
spatial organization, not a verified load-bearing or structural-engineering
design. Simple furniture and finishes may serve as placeholders for layout,
collision or legibility; they are not an interior-design deliverable. The
approved masonry walk-up is the exception: it now has a room-by-room interior
fit-out documented under **Approved walk-up interior fit-out** below.

### Structure-first design handoff

Spatial and structural constraints must be established before exterior design
work begins. The structure owner supplies the authoritative opening brief:
floor heights, floor count, footprint/topology, column and primary-beam
centrelines, core and stair geometry, facade opening centers and sizes,
entrance axis, structural clearances, and collision/residence boundaries.

An exterior-design specialist receives that brief and may change only
decorative and finish-level decisions within the fixed opening and topology:
brick/stone/panel colors, trim, sill and guard details, cornice, roof finish,
street furniture, and concept views. It must not move windows or openings,
alter storey heights, add or remove structural columns/beams, change the core,
or revise the building's exterior topology. If a desired facade detail cannot
fit the structure, it is marked as a blocked option or submitted as an alternate
massing proposal that starts a new structure review; it is never translated
silently into changed structure.

The modeling/build seat implements the approved decorative design against the
locked structure brief, then runs layout, collision, route, package and
real-Viewer checks. Interior fit-out and furniture begin only after the spatial
structure and facade opening constraints are stable. This ordering prevents a
facade adjustment from silently changing usable rooms, circulation, or furniture
clearances.

### Furniture support/contact: data boundary and limitations

The procedural workflow requires a geometric support/contact gate on each
final stage-4 furniture export, before formal stage-5 visual or stage-6
streaming verification. See
[procedural-generation-workflow.md](procedural-generation-workflow.md),
"Post-export furniture support/contact gate", for the required review,
tolerance, support-chain rules, report and failure handling. This section
records the current generator boundary; it does not claim that the gate is
automated or that existing packages have passed it.

The current source geometry is building-local, metre-scale, Z-up data
([`geometry.py`](../../scripts/city_building/geometry.py),
[`layout.py`](../../scripts/city_building/layout.py), and package metadata in
[`metadata.py`](../../scripts/city_building/metadata.py)). A `Box` contains
only `low`, `high`, `material`, `slope` and `slope_axis`; layout geometry is
grouped under chunk names. Building metadata records rooms, routes, walls,
stairs and other package properties, but does not identify each furniture
instance/component, a bearing or mounting surface, or a support target/chain.
The market `Stall` keeps solids and detail as box tuples, but does not add
part-level support relations. For example, `LibraryBuilding.make` authors a
table top and its legs as separate boxes without an assembly/support link;
`LinearMarketBuilding.make` similarly emits the assembly seating as unrelated
boxes. Materials such as `furniture`/`timber`, chunk membership, AABB height
and arbitrary geometric touch therefore cannot reliably identify furniture,
its intended support, or whether contact is load-bearing.

Existing layout checks may assert that furniture geometry exists, and
`CityBuildingWalk` checks player support, collision and route traversal around
furniture. Neither is a geometric support test between a furniture item and
its intended host. `Building.box` rejects empty/inverted authored boxes, and
layout, package/export and runtime checks remain useful for their existing
geometry-integrity, collision and route claims; none is a support-contact
check. Source boxes and exported meshes make geometric contact candidates
enumerable, but without semantic item/group/target labels a candidate pair
cannot be promoted to a support verdict. The current automated
furniture-support scope is therefore **none**; do not report an automated
pass. Until those labels exist, the workflow's per-package report
must inventory the final evaluated geometry and support chain, and the
reviewer must inspect actual mesh contact locations (not only images, shadows
or bounds). Ambiguous identities or surfaces are BLOCKED pending a revised
export or geometry inspection, not waived.

A future reusable checker requires stable per-instance furniture and part
ids, assembly membership, an intent class, support-target ids, semantic
bearing/mounting/anchor surfaces, applied transforms and units/axes, and
evaluated geometry identity in the exported package. It can then validate the
support graph and narrow-phase mesh contact; visual intent and exception
approval remain human review. Introduce that contract together with exporter/
package changes and focused contact tests; until then there is no safe
general-purpose checker over the existing material/chunk/box data.

This workflow addition does not modify, invalidate or retrofit old package
files. Older packages have no evidence under this new gate and are not
retroactively certified; if an older package is used for a new stage-5/6
verification, run the gate against its exact export or mark the result
BLOCKED. This documentation change does not repair any building instance.

### Site-first functional planning prototype

The existing building generators still choose a footprint grammar before
laying out rooms. Another workflow starts with the usable site and functional
program, arranges spaces inside that site, then derives a footprint from their
union. `site_program.py` explores this workflow independently of the existing
building exporters:

- The caller supplies buildable grid cells, outward street edges, rectangular
  functional spaces with size ranges and target areas, and desired adjacencies.
  The grid mask can represent a nonrectangular site or excluded cells.
- Spaces cannot overlap or leave the mask. The entrance must touch a supplied
  street edge, requested adjacencies are required, and all spaces must form
  a connected adjacency graph. A space can require an exposed footprint edge;
  that alone does not establish adequate daylight.
- The bounded search minimizes total absolute target-area deviation, then
  footprint perimeter. `search_complete` indicates whether all candidates
  were explored; a truncated search may return a feasible best-so-far result
  or `unknown`, not proof of optimality or infeasibility.
- `footprint_outline` derives merged outward-facing perimeter segments from a
  feasible footprint, including concave corners and courtyard boundaries.
- `site_envelope.py` selects an exterior entrance and shared-edge interior
  openings, reserving room connections without claiming code compliance.

On the same notched site, changing a reading-space requirement produced a
six-cell rectangle or an eight-cell L-shaped footprint while satisfying the
specified entrance and adjacency. The optimizer's area/perimeter objective is
illustrative: maximizing occupied land is not equivalent to maximizing spatial
usefulness. The caller must determine buildable land, setbacks and street
edges; daylight, services, structural design and regulatory constraints remain
unsolved. The general planner itself does not export a building.

### Regional city experiment: site-first library

`scripts/grand_tour_library_demo.py` applies that planner to a tentative
street-facing slot in the existing Grand Tour detailed Blender city. Its
4-metre cells start at world `(1158, 780)`; the west entrance reaches the
existing east sidewalk of the street at `x=1150`. The assumed buildable mask
is a demonstration, not a surveyed parcel or an approved setback. The selected
slot was checked against the existing rendered geometry, terrain, roads and
neighboring generated buildings. The script loads the existing city and saves
a new `.blend`, never overwriting the original. It derives one-storey walls,
windows, roof, connected open doorways and placeholder library furniture from
the program and records the plan. The saved project can be tested with
`Test/Generator/GrandTourSiteLibraryBlenderTest.py`; its rays check sample
circulation and do not establish accessibility or a full navigation mesh.

`scripts/export_grand_tour_site_library.py` reads that saved project's tagged
objects and the plan and writes a separate GEFS package. Geometry is transformed
to local coordinates with world placement `(1158, 800, 8.3)` and yaw `-pi/2`;
the approach and surrounding city remain in the Blender project, not the
building package. The package uses existing placeholder runtime materials,
unbaked ceiling-panel lights and visibility cells derived from the exported
solids. It is not automatically placed into a GEFS city scene.

Manifest version 5 describes this specific class of one-storey building:
`core none`, a non-overlapping rectangular footprint union, and static open
entrances on local `y=0`. Entry spans must be covered by the footprint frontage;
interactive doors and rear escapes are not supported in this version. Within
2.5 m of an open entrance the streamer begins loading the ground floor without
blocking movement along the sidewalk. Beyond that radius the floor may unload,
so a distant view through a window or entrance may initially show no interior.
Versions 1–4 retain their previous multi-storey and door behavior. This is a
first integrated example, not a general multi-floor site-first exporter or an
assessment of all city plots.

### Block-level land and access review

The road network can bound a block containing one or several buildings. A block
is not automatically a legally surveyed development parcel. Before designing
individual buildings, allocate space for internal vehicle and pedestrian
routes, greenery and public facilities as well as future development.
`city_building/block_plan.py` reviews a caller-supplied block grid: allocations
must stay inside the block and not overlap, and each required building entrance
must reach a compatible public street directly or through the appropriate
connected internal road or path. It can also reserve unclassified existing
geometry so that new proposals do not treat it as vacant. It does not derive
streets, door locations, parcels or legally usable setbacks from imagery or
meshes. Its grid connectivity is not a vehicle turning, fire access,
accessibility or clearance analysis.

The review reports footprint coverage and a **planning** floor-area ratio:
the sum of supplied counted floor areas divided by the caller's block-mask
area. The denominator must be explicitly defined; a block-wide approximation
must not be reported as a statutory parcel FAR. Unknown existing allocations
or counted areas yield an unknown FAR instead of an invented value; unknown
existing allocations also make total coverage unknown. Optional limits have
no default values. Local counting rules, exemptions and above-/below-ground
area treatment require an explicit policy and are not inferred by the tool.
For example, on a 10,000 m² analysis area, four 1,000 m² footprints with three
fully counted 1,000 m² floors each have 40% coverage and a FAR of 1.2; the
remaining 6,000 m² can be allocated to circulation, green and facilities or
left unallocated. This is arithmetic, not a recommended or permitted density.
See the national [construction-land FAR management measure](https://www.gov.cn/gongbao/content/2012/content_2177023.htm)
and this [local explanation of FAR and coverage](http://www.jiangxian.gov.cn/doc/2024/07/18/462251.shtml).

`city_building/population_demand.py` provides a separate scenario calculation:
district residents = district population density × the matching gross district
area; block residents = district residents × an explicit allocation share.
Residential counted floor demand then uses an explicit area per resident, and
other counted floor demand is added separately before dividing by the stated
block land area. The calculation does not choose those inputs or establish a
legal FAR. A commercial or public block need not have the same residential
density as its district. Daytime visitors and employees, service catchments,
transport, amenity capacity and construction constraints require separate
assumptions. Core districts, ordinary peripheral areas and premium low-density
housing can therefore have different allocations and per-person areas.

`city_building/housing_demand.py` estimates household counts using a
configurable citywide average of 2.5 people per household, rounding up. This
is a population-level estimate, not a rule that each household or block has
that composition. Given an explicit distribution of household sizes and
dwelling bed-place capacities, its review assigns at most one household to
each dwelling and identifies households for which no sufficiently large
dwelling remains. For example, 100 residents suggest 40 households at the
citywide average; an illustrative mix of 6 one-person, 17 two-person, 8
three-person and 9 four-person households totals 100 people and 40 dwellings,
with at least 100 appropriately distributed bed places. A two-person bed
counts as two places. Actual household distribution, vacant housing, physical
bedrooms and furniture must be established separately; an aggregate bed count
alone cannot prove every household has a suitable dwelling.

The current adjustable scenario is 20,000 residents in the 3 km × 3 km
region: its gross density is about 2,222 residents/km², not 3,000. At 3,000
residents/km², 20,000 people correspond to approximately 6.67 km² using the
same population/area definition. The 2.5-person average gives an estimated
8,000 households and dwellings, with at least 20,000 bed places. These are
citywide targets, not verified existing or constructed capacity; the actual
distribution of households and homes across blocks remains unknown.

`city_building/housing_program.py` generates a provisional single-dwelling
functional plan for a household of one to four people, including an entry,
living area, kitchen, bathroom and one or two independently adjacent bedrooms.
It places one non-overlapping indicative single-bed rectangle per resident
within bedrooms, avoiding a simple doorway buffer. If beds do not fit in the
selected layout it reports furnishing failure rather than claiming capacity.
A larger household is explicitly unsupported rather than
silently undersupplied. These are grid-space and furniture plans only, not
physical meshes, whole-room circulation, wet-area fixtures, accessibility
checks or existing homes; floors and shared access of multi-unit buildings
still need design.

The separate Grand Tour residential pilot turns selected plans into physical
Blender geometry: one detached three-person dwelling, a four-storey walkup, a
12-storey tower, and a two-tower 24-storey group with shared access and open
land, plus three small shops. The heights are adjustable examples, **not**
definitions of density classes. Each multi-storey floor has two example
households and four actual bed-place meshes; together the samples contain
129 dwellings and 259 bed places. These figures are sample capacity, not
existing city population or a citywide target.

`scripts/grand_tour_residential_pilot.py` takes the saved library-city copy and
a geometry-scan JSON. Its `--medium-floors`, `--high-floors`, and
`--ultra-floors` parameters must increase, and the scan must reach above the
tallest roof. The scan considers visible face bounding boxes conservatively;
its cells remain unclassified, not surveyed parcels or known building
footprints. Road and path connections are provisional, and colored green and
facility surfaces indicate reserved land. Access through existing sidewalks,
terrain, utilities and other obstacles requires further study.

The existing walkup layout is extended experimentally for taller samples.
Samples with six or more storeys reserve a separate passenger-lift shaft, floor
openings and landing doors, and publish lift-ride route metadata; the shaft
opening is kept clear of the separate stair and its tested route. The Blender
pilot shows a static car at the ground stop, not an operating lift. It is not
exported into the GEFS runtime, and no structural engineering, dimensions for a
specific jurisdiction, accessibility, fire protection, evacuation-lift
operation or code compliance have been validated. An ordinary passenger lift
is not an exit stair and is not assumed to be available during fire; keep the
independent stair path. Accessible evacuation is a distinct, specifically
protected and managed system and is not part of this sample. Door leaves are
omitted, kitchens and sanitary fixtures are placeholders, and the high-rise
samples have not been integrated into or tested in the GEFS runtime. A
standalone four-storey residential package can be generated with
`scripts/export_grand_tour_medium_residential.py`; native streaming and capsule
routes were tested independently. It is not placed into the Grand Tour engine
scene, and its visual-detail furniture has no collision.
The two towers currently reuse the same floor-plan
grammar; they demonstrate a multi-building arrangement, not a fully developed
high-density neighborhood. Neither height nor aggregate bed counts establish
legal, fire, structural, accessibility or household-fit compliance.
`Test/Generator/GrandTourResidentialPilotBlenderTest.py` reopens the saved
scene and checks doorway rays, sampled routes, all 259 bed meshes and 1,077
individual stair-tread supports. This is not a capsule sweep, complete
circulation proof or accessibility test. The pilot also saves contextual
renders and isolated floor and shop views; visual review still found schematic
fixtures, repetitive facades and simplified shared land.

`scripts/city_building/housing_typology.py` and
`scripts/grand_tour_residential_typology_study.py` separately catalogue
adjustable dwelling programs (studio, one-/two-/three-/four-bedroom examples,
and a one-home-per-floor large flat) and floor access patterns (single-loaded
open gallery, double-loaded internal corridor, and a point/core cluster).
Their SVGs are newly drawn arrangement, core and area-budget schematics, not
room-by-room construction plans. The elevator/stair diagram deliberately
distinguishes the passenger lift from the independent stair. A hypothetical
400 m² gross plate reserves
24% for the shared core/circulation and fits the reference mixes of one 240 m²
large flat, two 120 m² three-bedroom/two-living units, four 70 m² two-bedroom
units, or eight 26 m² studios by area arithmetic only. On the existing 15.6 m
square pilot plate, none of those reference mixes fits the same allowance.
This makes explicit that the 1/2/4/8-unit examples are alternatives for
different floorplates and cores, not claims about the sampled city parcel.
The user's two-bedroom 60–80 m² and single-room under-30 m² ranges are
preserved as adjustable examples; all other bands and the 24% circulation
allowance are planning inputs, not universal standards. Public housing design
references inform the room vocabulary and possible high-unit-count cores, but
the current jurisdiction and applicable code edition are unknown. See the
study JSON for sources and assumptions.

### Whole-floor daylight-frontage experiment

`scripts/grand_tour_residential_constraints_study.py` compares three explicit
three-home floorplates at a 0.5 m grid: a straight bar, a stepped/sawtooth bar,
and a courtyard-facing wing. Candidate windows are counted only where a room
touches a declared exterior or open-court edge; party walls, corridors and
cores cannot be declared as outdoor air. The screen uses adjustable contiguous
opening widths of 1.8 m for living rooms, 1.5 m for bedrooms, 1.2 m for
kitchens and 0.6 m for bathrooms. The sawtooth slots are assumed to have 2 m
clear width and the courtyard 6 m; an additional 1.8 m minimum court-width
screen is applied to the stepped option. These are experiment inputs, not
design standards.

The linear bar fits the 16 m × 16 m medium pilot footprint by bounding
dimensions and has 8 of 9 living/bedroom opening candidates: the middle
apartment's second bedroom has no declared exterior wall. Its units take 88.9%
of the occupied floorplate and the straight shared corridor 11.1%. The
sawtooth variant supplies that missing room edge through the assumed side
slots, reaching 9/9 required-room candidates; its unit and corridor shares are
86.3% and 13.7%. The courtyard wing also reaches 9/9 and gives all three
bathrooms a candidate natural-ventilation edge, but its 6 m open court occupies
24.6% of the notched study mask. The corresponding bathroom counts are 1/3,
2/3 and 3/3. Among hard-feasible options, sawtooth and courtyard remain on the
Pareto frontier: the former reserves less open area, while the latter provides
more bathroom frontage. There is no single weighted winner.

Three existing city-design anchors were screened, not treated as vacant legal
lots: the compact 12 m × 12 m pilot bounds do not fit the 15 m × 13.5 m
three-home module; both the linear and stepped floorplates fit the medium
16 m × 16 m pilot bounds; and the courtyard-wing cells fit the larger 24 m
notched library-demonstration mask with no uncovered cells. That last mask
already contains a library proposal in its saved comparison copy. The first
two checks use bounding dimensions, not the actual parcel shape; none accounts
for setbacks, neighboring buildings, orientation, solar path, actual daylight
factor, ventilation rates, privacy or local approval.

The room rectangles are schematic and the study does not validate internal
door access, furniture, structure, services, fire egress or accessibility.
An opening candidate is not proof of adequate daylight or ventilation, and a
room with no exterior edge may still require mechanical ventilation. The
finite Pareto comparison and its assumptions are recorded in
`build/grand-tour-residential-constraints-20261224-01/residential_constraints_study.json`;
`floorplate_facade_comparison.svg` is a schematic, not a construction plan.

### Furnished apartment prototypes

Two supplied plans—a 56 m² compact one-bedroom and an 80 m² multiaspect
two-bedroom—were used to generate furnished scenes with Infinigen Indoors from
the isolated clone at `D:\tools\infinigen`; this is a workflow tool, not a
project dependency. Blender 4.5.10 rendered 1280 × 720 previews. The reviewed
artifacts are `build/grand-tour-residential-constraints-20261224-01/infinigen_samples/compact_1br/compact_1br_reviewed.png`,
`build/grand-tour-residential-constraints-20261224-01/infinigen_samples/compact_1br/compact_1br_reviewed.blend`,
`build/grand-tour-residential-constraints-20261224-01/infinigen_samples/two_bed_multiaspect/two_bed_multiaspect_reviewed.png`,
and `build/grand-tour-residential-constraints-20261224-01/infinigen_samples/two_bed_multiaspect/two_bed_multiaspect_reviewed.blend`.

Generation required clone-only compatibility workarounds: read Blender 4.2's
`MaskTag` INT attribute as `np.int64` (`result_dtype=np.int64`), disable the
optional `CoralFactory` whose implementation was missing, and normalize an
input key to the generator's story-level naming. These are not repository
dependencies. Nonfatal solver warnings remained: lighting, bedroom, kitchen
counters and rugs in the compact scene; lighting, bathroom, bedroom, kitchen
island, rugs and desk in the two-bedroom scene.

Qwen `qwen4-max` visual review found both renders legible after Blender fill
lights were added. Focused review found no obvious boundary clipping in the
two-bedroom render, but it is a single top-down view, not a circulation or
code review. The compact render remains exploratory, not visually clean: two
furniture/mesh items cross room partitions, at the living/hall boundary and
the pink-bedroom/dining junction. A targeted follow-up could not identify the
latter object confidently, so the scene was left unchanged. These are
prototype renders, not compliance evidence or final quality approval.

### Land use and travel reservations

The original regional plan is an illustrated regional concept, not a set of
surveyed zoning polygons. Its building generator classifies the pilot block as
`mixed` for visual archetypes; that is **not** a land-use designation.
`city_building/land_use.py` screens an explicitly supplied category against a
replaceable example policy: small neighborhood retail is conditional in
residential areas, large commercial facilities belong in commercial areas,
and industrial and logistics functions have their own category. Unknown
categories and unspecified rules stay unknown. A planning screen is not a
permit or a statement of local law.

`scripts/grand_tour_mobility_study.py` reads the existing pilot report and its
height-aware block scan without altering either city file. It proposes a shared
surface parking reservation for the detached home and small shops, another for
the walkup, a delivery reservation for those shops, and tentative high-rise underground-garage entrance
areas. `review_block` checks that the surface reservations do not overlap the
other allocations and that their declared access connects to the provisional
vehicle and pedestrian networks. None of those reservations is a built parking
lot, loading bay or ramp. The current proposed high-rise and tower-group ramp
strips are each 4 × 28 m. With illustrative inputs of 3.2 m drop, 15% grade
and 3 m level space at each end, a straight envelope needs at least 27.33 m;
the model does not design grade transitions, headroom, drainage, structural
clearance or actual subterranean connections. A single shared ramp does not
prove that the two towers can share a garage. No underground structure has been
surveyed or designed.

The study accepts an adjustable parking-demand scenario and a rectangular
surface parking module with adjustable stall and aisle dimensions. Its default
one-space-per-dwelling, 2.5 × 5 m stalls, a 6 m aisle and a 5 m minimum aisle
length are **illustrations**,
not local standards, measured ownership, or a recommendation. With that one
module, the first reservations for the home and shops did not fit and the
walkup reservation fit only six stalls against eight example dwellings. The
revised study reserves a shared home-and-shop lot that fits six stalls in the
selected diagram and enlarges the walkup lot to fit twelve. The marked aisle
frontages touch the proposed road network, but the road itself is only a
topological 4 m grid reservation. Shared stalls have not been allocated
between residents and shops. These stalls
are not built or validated for vehicle turns, slopes, sidewalk crossings,
accessible parking or regulation. The report also includes unplaced commercial
and industrial concept grids with separate customer-car and freight approaches
and loading reservations; they are not assigned to actual parcels, and dock
doors, truck maneuvers and public-road connections remain unresolved.

`city_building/city_evolution.py` compares explicit population, dwelling and
commercial targets against versioned sample assets and previews a same-site
replacement without changing the existing version. Unknown occupancy remains
unknown, and relocation capacity is checked separately; even enough aggregate
places does not prove individual households can be accommodated.
`scripts/grand_tour_evolution_study.py` reads a pilot report and writes an
illustrative, explicitly parameterized before/after scenario. It does not
modify the Blender city, allocate residents, approve redevelopment, or preserve
version history automatically. Future city evolution must integrate those
steps with live asset identity, relocation, infrastructure and planning rules.

`scripts/grand_tour_block_study.py` studies one road-bounded area of the
original detailed Blender city without modifying it. In Blender background
mode, open the detailed scene and pass `--python` that script followed by
`-- <output-directory>`. The script saves a labeled SVG, PNG and JSON. Its
optional `--residents`, `--area-km2`, and `--mean-household-size` arguments
override the citywide scenario defaults; `--scan-z-max` extends the
conservative height scan. The area and density must share the
same geographic definition. Its 4 m grid conservatively marks existing visible
face bounding boxes as
unclassified, retains the separate-copy library and reserves a proposed
community building, internal access, greenery and facilities. These are
planning allocations, not newly constructed objects. The study mask is
30,960 m², not a surveyed parcel; existing geometry prevents calculation of
total coverage or FAR. The density examples in the JSON are illustrative
gross-density multiplication, not actual resident counts. The mesh scan has
height, instance and terrain limitations; grid connectivity does not certify
a usable access route or a road connection through the existing sidewalk.

Separate future topics, not acceptance criteria for this phase:

- [ ] Research interior decoration and detailed furniture/equipment assets.
- [ ] Research material appearance and detailed surface finishing.

For brick-built portions, dimensional coordination belongs to the current
structural-layout scope, independently of brick appearance. The intended
default is to coordinate brickwork with the chosen brick's length, width and
mortar joints, using whole or half bricks along a course where practical.
Bond patterns, corners and opening details need explicit treatment rather
than silently creating arbitrary fragments. Brick types and local practice
vary: a traditional Chinese reference size is 240 x 115 x 53 mm, with
joint widths considered separately; see the [masonry construction reference](https://gf.cabr-fire.com/article-10110.htm)
and [brick size description](https://www.soujianzhu.cn/NormAndRules/gfnr.aspx?id=2078&conid=55022).
These sources also discuss staggered bonding, so simple repeated texture
alignment alone is not a construction design.

- [ ] Represent the selected brick and mortar module, lay out and validate
  applicable brick wall spans, thicknesses, heights and openings consistently,
  and report exceptional cuts or unresolvable constraints. Preserve other
  construction systems and existing routes.

The current masonry profile uses solid walls rather than individual bricks.
`brick_module.py` offers an advisory `review_brick_facade` for spans,
thicknesses, heights and openings using a specified brick and joint; it does
not modify geometry or solve staggered bonds, corners or exceptional cuts.
These checks do not establish structural or regulatory compliance.

Texture UV repetition is independent of brick layout. `--texture-repeat
MATERIAL WIDTH_M HEIGHT_M` can be repeated to set the physical size of one UV
repeat for a generated package, applying consistently to its color, normal and
other material maps. Defaults remain unchanged for compatibility. Source
physical extent must be verified separately: it cannot be deduced from pixel
dimensions or from the generator's chosen repeat. The ambientCG starter
importer preserves UVs, reports per-package matches, mismatches and unknown
source sizes, and labels legacy defaults as assumptions; it does not rescale
existing geometry or establish the scale of unverified original assets.

Use diverse building plans and diagrams as references for functional
relationships, not as universal templates or construction specifications.
Record what each source actually shows, uncertain details and usage rights;
do not infer dimensions or compliance from a diagram. Vision-capable models
may assist with image review, subject to privacy and cost constraints; visual
interpretation must remain distinguishable from verified facts.

Starting references include:

- The user's supermarket illustration shows perimeter product areas around a
  shared central space, with island displays and connecting paths. Checkout,
  service access and dimensions cannot be established from the image alone.
- [A supermarket plan sample](https://cadxchange.net/resources/samples/supermarket-floor-plan)
  describes a different arrangement of aisles, checkout and receiving; its
  publisher explicitly calls the drawing fictional and unsuitable for
  construction. This is one example, not a required supermarket pattern.
- [Saratoga Springs Public Library's guide](https://www.sspl.org/about/be-informed/floor-plans-and-guides/)
  describes the relationship of entrances, service desks, collections,
  stairs and an elevator.
- [West Wusutu Village Community Centre](https://www.riba.org/explore/awards/international-awards/asia-pacific-awards/west-wusutu-village-community-centre/)
  documents a community building organized around a courtyard, with distinct
  activity spaces and service rooms. The referenced floor plans have not yet
  been visually analyzed for this project.
- One [residential apartment plan](https://www.om.cn/models/detail/2588044.html)
  has an entrance leading to connected living and dining areas, with a passage
  serving bedrooms and a bathroom; kitchen and bathroom sit adjacent to one
  another, and a balcony connects to the living area. It is an individual
  apartment layout, not a whole-building circulation plan. It illustrates
  possible relationships, not mandatory dimensions, orientation or a template
  to reproduce.
- The user also supplied a [collection of residential examples](https://zhuanlan.zhihu.com/p/447507397)
  and a [residential image search](https://cn.bing.com/images/search?q=%E4%BD%8F%E5%AE%85%20%E5%B9%B3%E9%9D%A2%E5%9B%BE).
  The collection page could not be opened directly, so its individual plans
  have not yet been assessed.

Residential research must distinguish circulation between homes and building
cores from circulation inside each home. Vary the relationships between entry,
living/dining, bedrooms, wet rooms, windows and balconies rather than reusing
one unit plan; the current generator does not yet implement all such variants.

### Lessons to retain

- **Author geometry and behavior once.** Derive Blender meshes, GEFS collision
  meshes and walk routes from one layout, and export the actual traversable
  spans rather than guessing from facade openings. Keep room zoning and
  circulation checks upstream so invalid layouts fail before export.
- **Keep the package boundary independent of authoring tools.** Blender is
  needed to produce the package, not to play it. Keep the stream manifest
  versioned and carry chunks with it; use JSON for inspection and tooling,
  not as a second runtime source of truth.
- **Make residency and interaction separate.** A door group ID identifies
  the interaction; leaf mesh names identify the scene bindings. Keep the
  logical openness outside the resident scene, and apply it to both the
  scene and Bullet bodies after attachment. An open doorway must clear a
  capsule sweep; a closed one must block it again, including after reload.
- **Test the two sides of the boundary.** Walk routes and load delays expose
  failures a Blender preview cannot show. Conversely, correct CPU residency
  and collision do not demonstrate Viewer rendering or GPU eviction.
- **Load what the player can see before they can see it.** A visible floor's
  ceiling may be the slab above, and a stairwell's ceiling may be the flight
  above. Keep those dependencies without sealing the real openings. A door
  request starts loading; the door moves only after the required set can be
  drawn. Backing outside is not an unload signal while the doorway is still
  open.
- **Measure upload bytes and transition stalls separately.** Reusing the
  shells removed most of the upload traffic but still left a noticeable
  opening delay when every buffer required its own submission and fence wait.
  Batching the new copies addressed that separate cost. Neither lower byte
  counts nor a faster copy alone proves a smoother walkthrough.

### Reusable module layout

The offline generator is split without moving the CLI or GEFS target:

```text
scripts/
  generate_city_building.py     # Existing CLI and Blender entry point
  city_building/
    __init__.py                 # Public generate_building entry point
    layout.py                   # Profiles, seed, rooms, routes, and constraints
    geometry.py                 # Chunk geometry and named door-leaf descriptors
    market_stall.py             # Building-independent functional sales unit
    stall_composition.py        # Same-floor unit arrangements and conflict checks
    export.py                   # Blender scene and GEFS package export
Game/CityBuilding/
  CMakeLists.txt                # CityBuildingStream target
  BuildingStream.hpp/.cpp       # Host API; loading, collision, door state
Test/Generator/
  CityBuildingLayoutTest.py     # Plain-Python generator regression coverage
  CityBuildingWalk.cpp          # Walk, reload, and door regression coverage
docs/architecture/
  procedural-city-building.md   # Module guide, package contract, and limits
build/<output-directory>/       # Generated files; not module source
```

From the repository root, an ordinary Python process can build and inspect
a variant without importing Blender or writing files:

```python
from scripts.city_building import generate_building

building = generate_building(profile="concrete", floors=6, seed=7, exhaust="roof-shafts")
print(sorted(building.chunks))
print([leaf.interaction_id for leaf in building.leaves if leaf.street])
```

Use the existing Blender CLI to write a GEFS package. `generate_building`
returns a fresh layout, including room and route metadata, `Box` geometry
keyed by chunk, and door leaves in building-local coordinates. Invalid
floor counts, profiles, exhaust options, street-door poses, and insufficient
lot frontage raise `ValueError`.

**Remaining reuse work:**

Use a second building grammar to test the package contract before promoting
anything out of `Game/CityBuilding`. The runtime still assumes this grammar's
floor and stair chunks, three street entrances, and metre/Z-up coordinates.
Extract only the shared chunk IO/lifetime and grouped door motion. Leave
entry, stair, balcony and escape traversal policy in the building module.

## What the sample models

The sample generates a rectangular 4–6 storey building on a flat lot, with
independently accessible ground-floor shops (each with a stockroom) and two
homes per upper storey. Street shop openings measure 2.50 × 2.45 m in masonry
and 3.10 × 2.65 m in concrete; the independent residential entrance stays
1.30 m wide. Each shop has a low-sill glazed display window with framed
joinery, a sign band and a display plinth. The glass, frames and signage
stay with the shell; the plinth is loaded with the ground-floor detail.
The Blender material is translucent; the OpenGEX sample exports a solid color
and collision for the pane, not a GEFS transparency pass.
The shops have two glazed sliding leaves per entrance; the residential
entrance has a separate inward-swinging timber leaf with a glazed panel.
The shop and modern-library sliders use fixed side jambs between the wall
and the exterior door plane. Fresh Blender geometry and native walking/door
checks cover these jambs; Viewer visual verification remains pending.
For an opt-in functional-unit example, `--shop-trades produce books` places
a produce counter inside the left shop and a book counter inside the right,
each facing its own customer area and linked to that shop's stockroom.
The option changes the two existing shop interiors, not their facades or the
overall building type; it does not generate an entire street or guarantee
food-service infrastructure. Without the option, the original shop layout
is unchanged. Native collision checks traverse customer and operator routes
in both profiles, including the stockrooms; a separate concrete test includes
the roof-shaft and rear-escape variant. These are not accessibility or
life-safety certification.
The Blender timeline animates every modeled door: shop and balcony leaves
slide, and residential, internal and rear escape leaves rotate about their
hinges. Scrub frames 1–85 at 24 fps for the closed → open → closed sequence.
Each leaf has a separate named animation control. `--street-doors closed`
starts the three GEFS street entrances closed and the Blender timeline at
frame 1 rather than frame 37. Door geometry is not a fire-rated assembly.
The stream index uses the actual door spans, not the display windows. The stair and
its return passage occupy a narrow core;
opposed doors off the landing lead into short private halls. Each home has an
open living/kitchen area at the front, a bedroom at the rear, and a vertically
stacked bathroom/utility zone beside the core. Each home has a directly
accessible street-facing balcony, and glazed windows have modeled frames and
projecting sills. The masonry profile uses smaller bracketed balconies; the
concrete profile uses deeper slab balconies. The sample assumes the site
allows these projections. Each kitchen and bathroom has a separate high-level
opening in an exposed side wall, with a hood or louvered grille respectively.
The openings are linked to their rooms in `building.json`. The sample does not
simulate airflow or discharge clearances. If a side is a party wall, this
layout would need a duct to an exposed facade or the roof instead of an outlet
through that wall. One home is furnished.

## Roof-shaft and rear-escape variant

Pass `--exhaust roof-shafts` to generate an alternative without sidewall
outlets. Each stack of kitchens and each stack of bathrooms gets a separate
enclosed riser (four in all). The geometry includes room inlets, aligned
slab/roof penetrations and capped rooftop terminals. The default `sidewall`
variant is unchanged. The risers reserve part of the existing rooms rather
than enlarging the shared core.

The shaft variant also opens the rear of the residential core onto a separate
steel switchback stair, with both flights parallel to the rear wall and a
3.10 m projection into the yard. It has steel treads, stringers and guardrails,
landings at every residential level, and a ground-level discharge into the
modeled rear yard. Steel is non-combustible, but that does not establish a
fire-resistance rating for the stair. The front and rear routes
share the residential access lobby; the rear stair does not require passing
through a shop or through the main stair flight. The model assumes a rear
yard with onward access to a safe place; access beyond the modeled lot is
not represented.

[Approved Document B (England)](https://www.gov.uk/government/publications/fire-safety-approved-document-b)
is a reference for the distinction between an escape route, a protected
stair and a final discharge, not the governing code for this sample. Review
exit separation and shared travel, door assemblies and swing, fire/smoke
separation from shops and adjacent windows, riser firestopping and dampers,
headroom, capacity, accessibility and safe-site discharge before using the
layout for a real building. The sample does not simulate fire, smoke or
ventilation and does not assign tested fire ratings to geometry.
This is a constrained building grammar, not a structural or code-compliance
model and not a generator for arbitrary lot shapes.

The [London Housing Design Standards](https://www.london.gov.uk/programmes-strategies/planning/implementing-london-plan/london-plan-guidance/housing-design-standards-lpg)
inform the front/rear aspect, and the [Seattle infill case studies](https://www.mercatus.org/research/policy-briefs/seattle-special-us-citys-unique-approach-small-infill-lots)
illustrate short access routes off a compact core. These are design precedents,
not the sample's governing codes. The 3.5 × 9.1 m upper core accounts for
14.2% of the masonry floor plate or 13.1% of the concrete floor plate.
These are wall-axis allocations, including the stair opening, not statutory
net or shared areas. The 17% limit in the generator is a sample design budget,
not a code threshold. Each floor must be fully zoned with no overlaps or
unassigned area.

## Generate and inspect

From the repository root, with Blender 4.5 on `PATH`:

```powershell
blender --background --factory-startup --python-exit-code 1 `
    --python scripts\generate_city_building.py -- `
    --profile masonry --floors 5 --seed 1 --out build\city-masonry
```

Use `--profile concrete` for a frame-and-infill alternative. The profiles are
illustrative, not historical reconstructions: they change facade and structure
materials, frontage module, wall and slab thickness, storey height, window
dimensions and column placement. `--lot-width` specifies available frontage;
undersized lots fail instead of shrinking the rooms or openings. The seed varies
front window positions and the open kitchen/living boundary, not the structural grid.

Open `building.blend` and switch collections to inspect the exterior and each
floor separately. `building.json` describes the source geometry in metres,
with Z up: it includes walls and their openings, room connections, storey
packages, chunk bounds and stair links. Blender meshes and the GEFS packages
share the same triangulated surfaces, so collision does not depend on a
separately authored floor plan. The preview uses material colors; it is not
a photorealistic asset.

Pass `--building-type walkup` for a four-storey residential building with
two flats per storey. The ground-floor shops become homes, and one street
door leads to the shared lobby and stair. The walk-up uses sidewall exhaust
and does not include balconies or the rear-escape variant. The mixed-use
grammar remains the default.

`--building-type market-hall` and `--building-type library-hall` generate
two-floor public-building prototypes. Both accept the masonry and concrete
profiles and sidewall exhaust only; independent public layouts default to
concrete, while masonry remains selectable. The market has ground-floor counters and
an upstairs assembly room. The independent library layout has one principal
entry leading to a lobby, a staff zone, children's space and reading/stack
areas; a side stair connects to upper reading, quiet and group-study areas.
`--library-form wing` (the default) makes a 268.32 m² L-shaped floor; `compact`
makes a 224.64 m² rectangular floor at their default widths. `--library-width`
sets the frontage from 14.4 to 28.8 metres for either form; `--lot-width`, if
provided, must accommodate that frontage. These are bounded pilot configurations,
not a general footprint generator or copies of a particular building.
`--library-form auto` selects one of the two forms from the seed and, unless
an explicit width is given, selects a 1.2-metre-step frontage that fits the
specified lot. The same seed and options reproduce the same selection; only
frontage is fitted, not an arbitrary plot polygon or depth.
The [Saratoga Springs Public Library visitor guide](https://www.sspl.org/about/be-informed/floor-plans-and-guides/)
documents entrance services, floor-specific spaces, stairs and an elevator;
it informs the program, not these dimensions or floor plans.

The original `market-hall` is a legacy mixed-use-derived pilot. For the
independently laid out experimental version, pass `--market-form linear`.
It has a public entrance, a separate street-side receiving entry, an aisle
between four stalls, two storage rooms, an office and an upstairs assembly
space. The receiving route shares part of the stair approach; the other storage
room is reached through the public aisle. The aisle, stall and service
zones are informed by [public market planning guidance](https://www.oneplan.io/articles/public-market-site-plan-template/),
not copied from a specific plan. The prototype does not yet have a loading
yard, fully separate service circulation, food utilities or an elevator. It remains
opt-in while its visual and runtime behavior are being assessed.

The linear pilot composes four instances from `market_stall.generate_stall`:
produce, dry goods, crafts and books. A stall is a **functional unit**, not a
building type; it returns its counter geometry, display detail, footprint,
orientation and illustrative customer and operator positions independently
of its host. Counter orientation supports all four cardinal directions.
Independently sized customer and operator zones distinguish
shared customer space from operator space; the combined footprint is an
activity envelope, not necessarily an exclusively leased area. Metadata
also marks stock storage and, for produce, a perishability review as planning
needs. The linear pilot associates each stall with a shared storage room, but
does not model storage capacity or establish temperature control.
The default 0.55 m zone depths are prototype parameters, not clearance or
accessibility standards. The positions and clearances are not a compliance assessment.
The host can assign positions directly or use `place_stall_row` for a simple
parameterized row; the linear-market prototype uses the latter.
`place_concourse_units` separately arranges one to four units facing a common
center, with optional distinct cardinal sides and a configurable offset. It
is a tested composition helper, not a shopping-centre building: no current
host exports this arrangement. The caller must provide and validate the
surrounding circulation, walls, entrances and services.
`compose_stalls` checks one floor at a time, rejecting conflicts between
counters, operators and other units' customer zones while allowing customers
to share space. A host may also supply rectangular site bounds and obstacles;
the complete activity envelope must fit inside the bounds and avoid those
obstacles. This limited two-dimensional check only covers supplied rectangles.
The linear pilot checks the envelopes against its trading-floor rectangle;
it does not supply a complete obstacle model. The check does not generate
aisles, guarantee circulation or allocate services.
The units are schematic dry-trade examples, not models of food preparation
or the plumbing, cold storage and hygiene that a real trade might require.
The experimental linear host accepts four dry-trade selections via
`--market-trades LEFT_FRONT LEFT_REAR RIGHT_FRONT RIGHT_REAR` (produce,
dry_goods, crafts or books). A separate schematic seafood unit records
cold-chain, water/wastewater and waste-handling reviews; it is deliberately
not selectable in this host because those services are not represented.
[FAO fish-handling guidance](https://www.fao.org/4/P3407E/p3407e13.htm)
discusses water, drainage, waste and ice handling for fish facilities; it
does not validate this schematic unit or prescribe a universal stall layout.
Neither this layout nor its fixed four units represents an entire free market,
shopping centre or street-shopping district. Those settings need distinct
site, circulation, services and unit-composition strategies. For example,
[Dadad Market](https://www.archdaily.com/905924/dadad-market-bangkok-tokyo-architecture-plus-oph)
describes dismantlable modules and connected lanes and gathering spaces,
whereas [A Market of Vibrant Buffer](https://www.archdaily.com/1034286/a-market-of-vibrant-buffer-studio-darkwave)
uses an open canopy and a 3 m stall grid. These are individual examples, not
universal dimensions.

Future composition should distinguish at least three settings. An open
market can arrange demountable units along intersecting lanes and gathering
spaces; a shopping centre can combine kiosks, shops and larger anchors around
shared circulation, with a separate servicing strategy; street shops address
the public pavement through individual frontages. The shopping-centre example
[Ambienté](https://www.acroterionlabs.com/post/commercial-shopping-mall-ambiente)
is a conceptual design, not an operating-building survey, and explicitly
includes common circulation and back-of-house corridors. A
[Westminster shopfront guide](https://www.westminster.gov.uk/businesses/business-support-and-guidance/westminster-shopfront-design-toolkit)
addresses the relationship between individual shopfronts and their street.
Bradford Council's [Darley Street Market tenant design guide](https://www.bradfordmarkets.com/media/yrojup5o/tenant-design-guide-final.pdf)
describes distinct stall types across three trading levels, a shared atrium,
and a separate lower-level delivery, storage and waste yard served by trader
lifts. It also describes utilities that vary by stall and level. This is a
specific design reference, not a prescription for every market or evidence
that these features exist in the current generator.
These are design references, not implemented layouts or universal rules.

For the revised linear prototype, fresh open- and closed-entry exports passed
the native route checks (10 routes, 4,022 samples each). A cropped native
Viewer comparison shows that the added dry-goods shelf reads as a rack, but
its merchandise is still not visually identifiable. The four examples are
therefore functional placeholders, not visually finished assets.

The linear-market principal entry is a vertically moving grouped shutter,
normally generated open; its stacking slats approximate a shutter and do not
simulate a coiling mechanism. The service entry is separate. Modern and masonry
library profiles use sliding and hinged principal entrances respectively.
Open stair edges have schematic sloped handrails and guards. Neither these
doors nor the stairs establish accessibility, fire or structural compliance.

A native D3D12 Viewer entry check opened the closed wing-library entrance
and both closed linear-market entrances, then walked from the street to
1.12 m inside. The open compact-library entrance was also traversed.
These four checks cover only the ground-floor entry, not full building
navigation or visual acceptance. Their captures used direct-only night
lighting with fixture emission disabled.

These are geometric prototypes, not engineered buildings. Columns are
schematic; structural loads, staff access control, acoustics, accessible
vertical circulation, egress and code compliance are not modeled or verified.
There is no working lift, and neither a stair nor an unobstructed player path
establishes accessibility. A lift shaft and barrier-free routes need a future
layout revision; their locations have not been established. Furniture and
several function areas remain simple.

## GEFS streaming and verification

The compact `building.stream` index identifies each independently readable
OpenGEX file. The shell stays loaded. The current floor's base and detail are
separate. The next floor's base supplies the current ceiling, including slab
openings; the top floor uses the roof already in the shell. Both connecting
stair flights load with the floor, along with the next flight up, whose
underside forms the ceiling over the climb. The roof caps the highest flight.
At stair transitions both endpoint bases stay resident.
The shell owns the balcony slabs, guardrails and window trim; the
manifest marks each balcony as an extension of its floor, so crossing the
balcony door does not unload the home or change the storey. The streamer
parses each requested file off the frame thread, installs
collision on the caller's thread, and makes the required chunks visible
together once they are all ready. Call `Update` with small proposed foot displacements;
keep the previously accepted position on `false` and apply collision movement on
the caller's side. The GEFS walk harness uses Bullet support rays and capsule
sweeps for that purpose.

Position-only streaming releases both the interior `Scene` objects and their
Bullet bodies, shapes and backing triangle meshes when leaving. The Viewer
uses `KeepWhileOpen` to retain an exposed ground floor while any street door
is even partly open, including throughout the closing animation. It does not
infer occlusion from distance or view angle.

### Optional upper-detail prefetch

Set `GEFS_CITY_DETAIL_PREFETCH=1` before launching the native Windows Viewer
to try the pilot. It uses the companion visibility file and the incremental
geometry path; the comparison below uses packed D3D12 buffers. Only a
non-colliding upper-storey `detailN` on a supported neighboring floor can
be prefetched. Visible interior owners outrank owners one nearby open
portal away. The pilot uses room-level visibility to rank a whole existing
storey detail chunk; it does not split a package into per-room uploads.
The two-building preview allows one speculative chunk at a time, capped
at 1 MiB on disk and 512 KiB of estimated vertex/index data. The parse runs
off the frame thread; publication and GPU upload still use the normal path.

Turning away defers a not-yet-published chunk without dropping a resident
one. Normal demand takes ownership without re-uploading it. On descent,
an already-promoted chunk may return to the same optional slot if the
upper floor remains structurally supported. This avoids releasing and then
re-uploading geometry for the same stair sightline. The slot is released
on exit or when the supporting floor is no longer needed. No new cache or
second speculative upload slot is required.
Door animation, the ground-floor entry set, collision, floors, stairs and
the final portal draw mask retain their normal rules. Older exports without
visibility metadata retain their normal load behavior.

`GEFS_TRACE_CITY_DETAIL_PREFETCH=1` works with or without the pilot. Compare
`candidate` (priority 2 means potentially visible) and `published` with the
actual D3D12 geometry upload records. `eligible` means that at least one
batch passed the draw mask, not that it contributed visible pixels.
`never_drawn_bytes` counts speculative geometry retired without passing that
mask or transferring to normal demand. It does not count repeat uploads,
so compare the actual transfer totals too.

In the original prefetch pilot (before descent retention), both layouts
uploaded 8,640 bytes of first-floor detail while still on the ground-floor
stairs. The baseline first loaded that detail at the upper landing. The
prefetch reduced the interval from the first potentially visible query to
CPU residency from about 4 seconds (including the scripted turns and
climb) to roughly one frame on both. Each prefetched run transferred
10,368 extra geometry bytes: 1,728 bytes for a never-eligible second-floor
chunk and 8,640 bytes reloaded on descent for the earlier sightline.
The maximum frame gap after the street door started moving was 121.8 ->
55.7 ms in mixed-use and 55.9 -> 65.5 ms in walk-up. A second matched pair
per layout also closed and reopened the upper apartment door, crossed into
its gallery, and returned to the street for complete interior unload.
The first-look gain held (about 4 seconds to 16–18 ms), and the same
additional 10,368 bytes were transferred, but the second-floor chunk
passed the draw mask on this longer route. Peak frame gaps rose from
63.9 to 112.1 ms in mixed-use and from 60.4 to 83.8 ms in walk-up.

Correlating `CITY_FRAME gap_ms` with events since the preceding frame
showed that neither worst frame was a standalone speculative upload.
Mixed-use peaked while adding `floor2` and `stair2` on ascent (41.1 ms of
D3D12 preparation, including 20.6 ms for materials; 10.6 ms to publish the
scene). Walk-up peaked when adding `floor0` while crossing the upper
landing (25.9 ms of D3D12 preparation, including 14.9 ms for materials;
9.9 ms to publish). Copy-fence waits were under 0.6 ms on both frames.
These stages account for only part of each wall-clock gap, so the trace
does not establish that enabling prefetch caused the entire regression.

With descent retention, three new matched Windows Debug room-route pairs
per layout had identical accepted positions within each pair. The prefetch
path uploaded first-floor detail only once, retained it on descent, and
released it at exit without touching the neighboring building's detail.
The only extra transfer was 1,728 bytes for the second-floor chunk, versus
10,368 bytes in the original pilot. That chunk passed the draw mask on
these routes; the never-eligible byte counter was zero.

| Median over three routes (off -> prefetch with retention) | Mixed-use | Walk-up |
| --- | ---: | ---: |
| First potentially visible query to detail residency, ms | 4,017 -> 16.5 | 4,017 -> 16.8 |
| Maximum frame gap after first street-door motion, ms | 60.2 -> 59.7 | 55.9 -> 58.9 |
| Total geometry bytes | 3,633,984 -> 3,635,712 | 3,792,960 -> 3,794,688 |

The worst walk-up prefetch run reached 91.0 ms versus 57.8 ms in its
matched control, at the same `floor2`/`stair2` transition. Its 32.9 ms of
D3D12 preparation included 18.2 ms of material setup and 0.53 ms of copy
wait; there was no detail upload in that frame. These are local wall-clock
samples, not GPU timings. The visibility and transfer goals passed, but
the frame-time gate did not pass in both layouts, so prefetch stays off by
default.

For multiple buildings, create one `BuildingStream` per placement; they may
share a `BulletPhysicsManager`, which must outlive the streams. An optional
fourth constructor argument sets a fixed world-space origin and yaw:

```cpp
BuildingStream first(manifest, physics);
BuildingStream second(manifest, physics, {}, {{40, 25, 4}, 1.5707963f});
```

`Update` consumes world-space foot positions, while residency and the package
format stay building-local. Geometry nodes already expose world-space render
transforms, including visual-only chunks; do not apply the placement again
when drawing. Door IDs are scoped to a stream, so a host must select the
building as well as the door. `CheckCityBuilding_Instances` covers a rotated
and elevated second copy, independent door state and collision, floor reload,
and destruction without removing the first copy's bodies.

GEFS groups paired sliding leaves under a single stable ID. The Viewer passes
the current foot position to `BuildingStream::ToggleDoor(id, foot)`. Opening
a street door from the sidewalk starts loading the ground floor, its detail,
the connecting stairs and the overhead geometry immediately. `Update` keeps
the player outside and the sidewalk walkable while it assembles that set;
`TickDoors(deltaSeconds)` holds the door closed until it is resident. Closing
before the load completes or walking away cancels the preview, and crossing
the threshold reuses the loaded geometry. `ToggleDoor(id)` without a player
position just toggles the door, as in the door console.

Travel takes one second from endpoint to endpoint;
repeated interaction reverses the motion in place. The scene node and Bullet
body use the same pose. Doors in unloaded chunks do not accept interaction;
their state is reapplied when the chunk returns during the same stream session.
The host is responsible for selection, interaction distance, and preventing
closure into an occupied doorway. The sample below supplies these policies
for one player.

For package reuse, keep `building.stream` beside its `.ogex` files. The
`GEFS_BUILDING 1` header identifies the original three-entry format. Walk-up
packages use `GEFS_BUILDING 2`, which puts the entry count before the centers
in `entries` and requires the corresponding pairs in `entry_spans`. Library
packages use version 3 and identify a preferred entry; optional non-overlapping
`footprint_rect` records describe the union used for interior residency.
Without them the legacy bounding rectangle remains the footprint. Version 4
adds vertical `door_z` movement for the market shutter; visibility manifests
use version 2 when vertical door movement is present. GEFS reads stream
versions 1–4; existing packages need no conversion. The inspection JSON has
its own version and does not determine the stream format. A `chunk`
record names an OpenGEX file and its collision flag; a `door` record binds
one leaf's mesh names in a collision chunk to a group ID, authored endpoint,
pivot, and slide distance or turn angle. These use metre/Z-up coordinates and
radians. Existing manifests without `door` records still load as static
buildings.

The local Windows Debug walk checks also passed for masonry and concrete
mixed-use buildings and for both profiles of the four-storey walk-up.
The additional concrete walk-up run sampled 25,075 points with 25 ms
artificial load delay. These are headless collision and streaming checks,
not lighting, visual, code-compliance or cross-platform acceptance.

To try the street doors without a window, run:

```powershell
CityBuildingWalk "<generated-directory>" --door-console
```

Enter `list` for the IDs and current openness (`0` closed, `1` open), then
`toggle shopfront_0`, `toggle shopfront_2`, or `toggle residential_entrance`.

When Python 3 is available, CMake registers `CheckCityBuilding_Layout`
without requiring Blender. Point CMake at Blender with
`-DGEFS_CITY_BLENDER_EXECUTABLE=<blender executable>` to enable the paired
generation/walk tests. With the normal GEFS prerequisites:

```powershell
cmake --build build --config Debug --target CityBuildingWalk PhysicsSceneIntegrationTest
ctest --test-dir build -C Debug -R 'CityBuilding|PhysicsSceneIntegration' --output-on-failure
```

`CityBuildingWalk <generated-directory> [load-delay-ms]` can also walk an
already generated sample. The integration routes cross the street entrances,
visit every room and balcony on the way up, descend the stairs and return
outdoors. They verify the balcony guards block a sweep and that standing on a
balcony keeps the current floor loaded. They also
check that the facade blocks movement, that support is not dropped while an
adjacent chunk is loading, that upward rays hit shop and stair ceilings, and that
no interior bodies remain outdoors.

The walk-up fixture also walks from the street into all eight flats with
an injected load delay. `CheckCityBuilding_MixedBuildings` loads both
package versions in one Bullet world and checks that opening and unloading
one does not alter the other.

## Windows Viewer walkthrough

With the normal Viewer runtime assets installed, launch the native Windows
Viewer with the generated directory or its `building.stream`. A closed-door
package makes the first interaction easy to see:

```powershell
Viewer.exe --city-building "<generated-directory>"
```

Preview and test launches hide the ImGui overlay by default: the scene fills
the whole window without the docked panels, menu bar or dialogs, which keeps
screenshots clean and viewport-independent. Pass `--show-imgui` (or set
`GEFS_SHOW_IMGUI=1`) to restore the overlay when inspecting the scene graph,
debug panel or renderer menu. The same switch works for ordinary Viewer
launches through `--hide-imgui` / `GEFS_HIDE_IMGUI=1`; explicit command-line
flags take precedence over environment overrides.

Walk with the arrow keys, look with the right mouse button held, and press
**U** to operate the nearest doorway you are facing. The preview places two
copies side by side by default. Pass `--city-building` twice to walk between
different packages in the same scene:

```powershell
Viewer.exe --city-building "<mixed-use-directory>" --city-building "<walkup-directory>"
```

The player starts outside the first building's first street entrance. Player
collision is checked in one Bullet world. The preview refuses to close an
occupied doorway; if the player enters
the doorway during closing, it reverses. This guard checks only the preview
player and the doorway bounds, not arbitrary objects or the full hinge sweep.

The Viewer publishes a new render snapshot only when the resident chunk set
changes. D3D12 reuses vertex and index views for surviving meshes and keeps
the skybox, lighting resources and render targets. Only newly resident meshes
are uploaded, using one staging buffer and one copy-queue submission per update.
Each newly resident `(building instance, chunk)` owns one default-heap buffer.
GEFS `GpuSubAllocator` lays out aligned vertex and index ranges in that buffer;
only the views and the owning chunk buffer survive the update. A removed chunk
releases its whole buffer, not individual ranges. With `USE_ENGINE_ALLOCATORS`
enabled, the short-lived plan table uses `MemorySystem::FrameResource`; no
resident geometry or GPU upload data is stored in the frame arena.
Removed buffers and unused material textures are released after the graphics
queue is idle. The uploads are synchronous: the next draw sees the
complete snapshot, not partially uploaded floors. Door animation and visibility
changes do not upload geometry. Collision and chunk residency rules are unchanged.
Normal scenes still use whole-scene replacement.

Set `GEFS_DISABLE_CITY_INCREMENTAL=1` to compare against whole-scene rebuilds.
Set `GEFS_DISABLE_CITY_PACKED=1` to keep incremental reuse but compare against
one committed buffer per vertex stream or index group.
`GEFS_TRACE_SCENE_GEOMETRY=1` logs D3D12 mesh buffer releases, per-chunk uploaded
bytes (`building-index:chunk`), reused meshes, committed geometry allocations
and CPU preparation time
(`prepare_ms`, including draw contexts and material setup). These counters do
not measure total GPU memory or GPU execution time. `GEFS_TRACE_CITY_TIMING=1`
logs frame intervals, player positions and interaction-to-first-door-pose delay.

To check the closed-door sample, open `shopfront_0` and press **U** while
standing in its threshold to see `doorway occupied`. The trace should show
`6+1` chunks while both level markers are still `-1`, before walking in.
Crossing the threshold should not re-upload the same geometry. In the shop,
look up to see the underside of the next floor's slab. Backing out leaves
the interior visible; closing the last open street door returns to `1+1`
chunks and releases the interior geometry.

### Furnished two-floor market hall check (2026-12-22)

The furnished two-floor market-hall package now passes
`CityBuildingWalk --check-two-floor-market-hall`, including a supported
1.65 m capsule sweep through the open upper assembly doorway. The doorway
center reported by the stream is x=7.2; the earlier Viewer approach at x=6.2
is outside that opening and the same sweep is blocked there. This explains the
apparent upper-landing obstruction as an off-center approach, not a missing
portal. In the native Viewer trace the player crossed the doorway and reached
the assembly-room side at floor z=3.

The render-viewport capture
`build/city-material-starter/market-hall-furnished-review-2026-12-22/viewer-review/27-viewer-upper-assembly-centered-wide.png`
shows multiple seat rows, a central aisle, and the speaker table together.
This confirms the furnished room is visible in the app, but does not establish
full room capacity or the upper-floor context by itself. The seats remain
blocky, low-detail geometry and the table is a plain low table, not a raised
platform; those are visual-quality follow-ups, not route failures.

Two fresh Blender 4.5.10 exports using `--building-type market-hall --profile
masonry --floors 2 --seed 17 --street-doors open` produced 87 matching
non-`.blend` files by SHA-256, including the stream, visibility, metadata,
routes, meshes and textures (`market-stocked-a-8b23` and
`market-stocked-b-8b23`). The `.blend` files were excluded from the byte
comparison; this is evidence for this configuration and machine, not all
variants or platforms.

The original exported upper landing route was obstructed by the open assembly
door leaf at approximately `(6.4, 7.70, 3.0)`. The market-hall bypass now
turns around that leaf, and its landing-only route is named
`all_stairs_and_landings`. `CityBuildingWalk --check-market-route` samples the
exported `civic_assembly` route from a stall entrance to the assembly room and
back, checking streaming, support and a 1.65 m high, 0.14 m radius capsule
sweep, matching the Viewer capsule dimensions. On this Windows Debug build it
passed for seed 17 in both masonry (825 samples) and concrete (841 samples);
the original masonry route fails the new check. The CTest market fixtures
generate and check both profiles. A separate closed-door market fixture
checks the three street doors' animation and collision, interior-door
persistence after reload, and collision isolation between two placed
instances.

The market counters, assembly seats and speaker table now live in their
required floor chunks rather than optional detail chunks, so their collision
loads with the floor and unloads on exit. The route check also verifies that a
counter, seat and table block the capsule while resident and no longer block
it after exit. Storefront display details remain non-colliding. This increases
the mandatory floor payload, as measured below. The assembly floor has no
optional detail chunk, reported as `null` in metadata.
In the Windows Viewer, approaching the first stall counter stopped the player
at `(2.69, 1.38, 0)` despite further forward input. The cropped viewport capture
`build/city-material-starter/market-collision-a-8b23/viewer-collision-review/market-counter-crop.png`
shows the counters after the chunk change. A visual review found simple
materials and uneven lighting; it does not establish collision or performance.
A separate scripted Viewer walkthrough entered the stall, climbed to the
assembly room at `(7.24, 3.24, 3)`, and returned to `(3.6, -2, 0)`. Its
488 recorded positions and milestones are in
`build/city-material-starter/market-collision-a-8b23/viewer-roundtrip/`.
This is one Windows Debug route and does not establish full-building or
cross-platform performance.

Each market counter also has six deterministic packaged-goods props in the
non-colliding detail chunk. The cropped Viewer image
`build/city-material-starter/market-stocked-a-8b23/viewer-review/counter-stocked-wide.png`
shows goods on their supporting counters. Visual review still identifies
block-like products, weak material variation and simple lighting; this is a
prototype rather than a finished retail interior.

### Independent library prototype (2026-12-22)

The wing and compact forms were generated locally in both material profiles.
Windows Debug tests exercise six routes in each, with floor support,
streaming and 1.65 m high / 0.14 m radius Bullet capsule sweeps in both
directions. The closed-door test checks entry and quiet-room door motion;
another checks independent doors and floor residency for a rotated, elevated
second instance. The wing's recessed exterior is not treated as an interior.
The market and library also load concurrently. A 30-test targeted regression
had one test-harness failure caused by skipping the streaming transition at
the door; after fixing its sampling, that test and its fixture passed.
Two local seed-17 masonry wing exports had 86 matching SHA-256 files, excluding
`.blend` files and Blender's `.blend1` backup. This is not a cross-platform
or visual acceptance claim. The new forms still need actual Viewer
walkthroughs, visual review, accessibility and performance work.
Workbench renders of each floor and the exterior are available under
`build/city-material-starter/library-independent-preview-wing-8b23/` and
`build/city-material-starter/library-independent-preview-compact-8b23/`.
They are offline previews, not native Viewer captures or visual acceptance.

### Frozen library and market modeling (2026-12-25)

This stage implements the approved concrete two-storey prototypes and their
applied decorative facades only: the library wing baseline (`21.6 x 15.6 m`,
existing `0.32 m` interior column grid retained) and the linear market
baseline (`18.0 x 15.6 m`, **no interior columns**; exterior piers are applied
non-structural facade relief). The corrected opening tables from the frozen
structure briefs are used as prototype assumptions, with the upper-storey
openings offset by the concrete storey height (`+3.20 m`). Walls, slabs, roof
top (`6.50 m`), stair/core, single straight stair and interior door positions
are unchanged. The market's column-free interior is a geometry/visual freeze,
not a structural-safety conclusion. This is experimental prototype modeling,
not a structural, fire, egress, accessibility, code or final-render/
streaming-acceptance claim.

- Approved facade systems: library **L-01 Reading Court** and market
  **M-01 Stall Arcade** in `scripts/city_building/facade.py`. Applied finishes
  stay within the `0.09 m` cumulative projection envelope; window frames,
  mullions and transoms are modeled strictly inside the frozen opening bounds
  and recessed behind the wall skin. Plinths, stringcourses, cornices,
  pilasters/piers, corner boards, window surrounds, blind relief panels/frames,
  door trims, sign panels/plaques and replaceable trade plates follow the
  frozen coordinates and counts. `library.py` and `market.py` now derive both
  wall openings and facade elements from the same frozen opening tables, and
  `building.json` carries a `facade` summary (system, palette metadata, element
  counts, projection and notes).
- Material boundary: the approved palette tokens/colours are recorded in
  metadata, but the geometry uses existing GEFS material names as explicit
  placeholders (`infill`, `stone`, `baseboard`, `metal`, `shop_joinery`,
  `timber`, `shop_sign`, `brick`, trade-colour placeholders). No runtime
  procedural-material system is implemented here; that remains a separate
  requirement card. Undimensioned approval items (sign/plaque lettering glyphs,
  market blind-frame ochre paint stripes, optional library `STACKS` frieze,
  brick mortar joint relief) remain finish/typography placeholders.
- Profile and variants: the approved facade is applied to the frozen concrete
  profiles only. Masonry remains an unfrozen optional profile with the generic
  window trim and no L-01/M-01 applied kit. Library width/compact variants reuse
  the same parametric opening and facade rules and are tested for envelope/
  opening containment; only the baseline `wing` `W=21.6 m` dimensions were
  design-reviewed.
- Door hardware clearance (resolved without changing frozen openings or leaf
  interaction descriptors, all exterior hardware `<= 0.09 m`): library D0
  sliding leaves are `0.015 m` slim steel-framed glass leaves at `0.089 m`
  hardware projection, with `0.072 m` jambs and header confined to the opening
  width so they clear the render, pilasters, window surrounds and applied
  trims; the D0 head trim is an `11 mm` applied plate over the header front
  (`0.083 m` total projection). The right-pilaster plaque remains at the
  concept-art eye-level position (`x 8.82..9.18, z 1.25..1.75`, aligned with
  the lower window), now a `3 mm` applied plate (`0.073 m` projection) that the
  open leaf passes with a `1 mm` rear clearance. Market D1's shutter head is a
  `0.04 m` deep external box behind the applied head trim, ending at the sign
  soffit (`z=2.60 m`) so it no longer covers the lower `0.07 m` of the sign;
  the S0 service frame is recessed `5 mm` behind the wall skin. Applied
  finishes and exterior door hardware stay within `0.09 m` (max applied
  `0.09 m`, max hardware `0.089 m` library / `0.04 m` market). Continuous
  motion proof: axis-aligned translations use exact swept AABBs (library D0
  slide, market shutter vertical slide) and the market service-door rotation
  uses an analytically bounded conservative swept AABB over the closed
  `[0, pi/2]` angle interval (all corners plus every derivative-zero angle,
  not dense sampling); every swept bound has zero positive-volume overlap with
  every facade record, and the rotation bounds prove front-facade y separation
  (`0.09` vs `-0.10`). The old five discrete poses are retained only as
  secondary regression. Synthetic 12.5%-motion regressions (translation and
  rotation) pass the old five samples but are caught by the swept bounds.
  Known visual limitations recorded for later stages: with the frozen opening
  schedule, the library's fully open leaves visually project in front of the
  adjacent lower windows (`W1`/`W2`) and cover the right-pilaster plaque in
  some views; this is elevation/front-view projection occlusion, not a 3D
  intersection. The `1 mm` plaque-to-leaf gap is geometric modeling clearance
  only, not a physical safety/code/clearance claim. The market's raised shutter
  slats travel into the wall plane behind the shallow head box rather than a
  modeled roll housing; neither is a positive-volume intersection.
- Targeted checks: `python -B -m unittest discover -s ../Test/Generator -p
  CityBuildingLayoutTest.py` from `scripts/` passes 74 tests (63 pre-existing
  plus 11 frozen-model/facade/door-clearance/projection/continuous-sweep
  tests). Blender 4.5.10
  headless generation succeeded for both baseline packages under
  `build/k42-library-market-modeling/regen-20261225-r2/` (`library-wing-concrete`,
  `market-linear-concrete`). No native Viewer walk, final render acceptance,
  module streaming acceptance or CircleCI pipeline was run in this stage.

#### Workflow alignment, r2 evidence and limitations

- **Process authority and merge location [A]:** the end-to-end K-42 workflow
  rules (stage gates, roles, freeze/change control, evidence rules and
  maintenance duties) are being authored in the separate, unmerged document
  worktree `D:\GameEngineFromScratch.worktrees\k42-procedural-workflow-docs`
  (branch `docs/k42-procedural-workflow-docs`) at
  `docs/architecture/procedural-generation-workflow.md`. That worktree was not
  modified here. When the workflow document merges, its implementation-guide
  pointer header belongs in this document; this section is the modeling-stage
  measured-evidence and known-limitations record that the workflow's Stage 3
  and status table should consume. Process history `[F]/[A]`: an early modeling
  draft existed before the stage-2 concept art was produced and reviewed; it
  was treated as an unapproved exploratory draft only, not as a passed gate.
  Concept art and the owning-reviewer consistency review were subsequently
  completed, and only then did modeling continue to the r2 delivery. This
  out-of-order start is recorded here as a practice deviation for the workflow
  merge; it is not described as a clean gate sequence. Post-review correction
  `[F]`: independent review showed the five sampled poses did not prove the
  continuous motion interval; the earlier overclaim in the r2 report was
  withdrawn, continuous swept-bound proofs and 12.5% mid-interval regressions
  were added, and r2 model package bytes were not changed by this correction.
- **Constraint change from practice [F]/[A]:** the parent/user contract for
  modeling requires all exterior door hardware, including door leaves, to stay
  within `0.09 m` from the wall skin and to have zero positive-volume overlap
  with every facade record across the complete leaf motion envelope, while
  preserving frozen openings/structure and the concept-art plaque position.
  This is stricter than the earlier applied-finish-only `0.09 m` envelope.
  It was resolved in r2 by the `0.015 m` library D0 leaf (`0.089 m`
  projection), `0.072 m` jambs/header, `0.083 m` D0 head plate, and a restored
  right-pilaster plaque at the concept-art position (`x 8.82..9.18,
  z 1.25..1.75`) as a `3 mm` applied plate (`0.073 m` projection, `1 mm` rear
  geometric clearance to the open leaf). Market D1 head box is `0.04 m`, S0
  frame is recessed `5 mm`, and shutter slats stay inside wall thickness.
  Continuous clearance against all facade records is proven by exact swept
  AABBs for translations (library `slide`, market shutter `slide_z`) and an
  analytically bounded conservative swept AABB for the service-door rotation
  over `[0, pi/2]` (all corners and derivative-zero angles); all swept bounds
  have zero positive-volume overlap with every facade record, and rotation is
  additionally y-separated from front-facade boxes (`0.09` vs `-0.10`). The
  five-pose regression is kept only as a secondary check, and synthetic 12.5%
  translation/rotation cases confirm the sweep catches mid-interval collisions
  missed by those five samples. The workflow document's Stage 3 text does not
  yet spell out this exterior-hardware envelope and continuous swept-overlap
  requirement; record it as a proposed workflow update for the merge target
  above (the document worktree itself was left unchanged).
- **Measured evidence (local-only, current machine) [F]:** from `scripts/`,
  `python -B -m unittest discover -s ../Test/Generator -p
  CityBuildingLayoutTest.py` -> `Ran 74 tests in 1.250s — OK` (
  `Test/Generator/CityBuildingLayoutTest.py` SHA-256
  `4baf2a6a7a9bad4b35c060434ccc52b90bad9a928727ef623226728d549a4df1`).
  Blender 4.5.10 LTS re-export commands exited `0` for
  `library-hall wing concrete seed 17` and
  `market-hall linear concrete seed 17` into the ignored build output
  `build/k42-library-market-modeling/regen-20261225-r2/` (`library-wing-concrete`,
  `market-linear-concrete`; these are current-machine artifacts, not stable
  repository links; package bytes are unchanged from the r2 pre-review
  export). r2 modeling report (separate from artifact hashes, updated after
  review):
  `build/k42-library-market-modeling/regen-20261225-r2/modeling-report.md`,
  SHA-256 `d529e93920ba1477c0c7d41e9d87d6a6936c007f30d556957a79d4f1d9ddcdfa`.
  Package artifact SHA-256 (current-machine bytes; `.blend` hashes identify
  these regenerated files and are not a cross-machine byte-reproducibility
  claim): library `building.blend`
  `15bb1012f8c566d65db26a5348baed152d48138e1d8f87aac701df494d79d68a`,
  `building.json`
  `7526e738f79d5be69a84725607b13580ad3f24cacb173479723df8182a394eae`,
  `building.stream`
  `dcbe445fb954a46faab40b81c9a3bd96bae1f1fd5e7a4614a03d4e5ca0a1b5d9`,
  `shell.ogex`
  `df91b35aa868869abe3f760e2c48e51131eab6ddf529ed86f168d2420d33303e`,
  `walks.txt`
  `9209feb0e87536b8bfd1b2d5cfc296e94eacb110f5fde21f65ff8b06988a2435`;
  market `building.blend`
  `320809183222aa791f53abcd51a0a0cf464506584e02066c71541d1723693ca6`,
  `building.json`
  `3385ff297f3c13a481752dd94f746705b42a374387f5d6dcaa88e54f5d399891`,
  `building.stream`
  `645c1ead6f57e83af7a41d191478ca6e53cd30b70498956e2731c89ba313bd5e`
  (byte-identical door descriptors to r1), `shell.ogex`
  `538a1decfd29ece93a02f3b8b2d402cd6388fa53c4581d50cef42ea40a5a6810`,
  `walks.txt`
  `e5370dbf863cc09ba175d106d45891aeeb902a42b9da9d6e4802e87d55f612da`.
  Local visual checks used Cycles
  CPU renders and `qianwen-vision` `qwen3.8-flash` on actual regenerated
  model renders (`checks/*.png`, `vision_library_plaque_response.json`,
  `vision_market_r2_response.json`, `vision_overall_r2_response.json` under
  the same local build directory). Model r2 is kept unchanged pending the
  owning reviewer's independent read-only review; no commit, push, PR,
  CircleCI pipeline or verification record was created.
- **Stage status [F]/[U]:** modeling is prototype implemented with local
  checks only and independent reviewer acceptance is still pending (`[U]`);
  interior/furniture design and collision streaming were not started in this
  stage; rendering verification is limited to offline Blender renders and
  vision-model assistance (not native Viewer visual acceptance); modular
  streaming verification was not run, including `CityBuildingWalk` (no
  configured CMake build directory in this worktree), and library/market
  manifests remain multi-storey contract versions 3/4. Structural load
  calculations, fire/egress, accessibility, drainage/waterproofing and code
  compliance remain `[U]` and are not claimed.
- **Known limitations (authoritative for this stage) [F]/[U]:** the library's
  fully open leaves visually project in front of parts of adjacent lower
  windows `W1`/`W2` in elevation/front view and visually cover the
  right-pilaster plaque from some views. This is visual projection occlusion
  only, not a 3D intersection with window, wall or plaque geometry; swept
  bounds and sampled-pose tests show zero positive-volume overlap. The `1 mm`
  plaque-to-leaf gap is geometric modeling clearance only, not a physical
  safety, anti-pinch or code-clearance claim. The `0.015 m` leaf and `3 mm`
  plaque are a compromise to preserve the concept plaque position and
  `0.07 m` pilasters inside the `0.09 m` envelope (thicker hardware requires
  an owning-reviewer decision to reduce front pilasters or relocate/recess
  the plaque); the market shutter remains 14 approximate slats plus a shallow
  head box without a detailed roll mechanism; sign/plaque glyphs, market
  blind-frame ochre stripes, brick mortar joint relief and the optional library
  `STACKS` frieze remain finish/typography/material placeholders, and no
  runtime procedural material system is implemented.

### Library and market interiors, surfaces and lighting (2026-12-26)

This stage adds procedural interior/furniture plans and an explicit per-room
surface and lighting design for the frozen concrete library wing
(`21.6 x 15.6 m`, 2 storeys) and linear market (`18.0 x 15.6 m`, 2 storeys).
Frozen structure, facade, doors, openings and storey clearances are preserved:
in the re-exported packages `shell.ogex` and `stair0.ogex` are byte-identical
to `regen-20261225-r2`; `building.stream` keeps the same entry/door records
and only gains the market `detail1` chunk descriptor and chunk ordering.
This is a procedural prototype, not a structural/fire/egress/accessibility,
illuminance/glare/daylight-factor or code-compliance claim.

- **Infinigen Indoors asset pipeline.** 14 active furniture/infill assets
  (`desk`, `bookcase`, `large_shelf`, `cell_shelf`, `dining_table`, `chair`,
  `office_chair`, `bar_chair`, `desk_lamp`, `book_stack`, `rug`, `pallet`,
  `bowl`, `jar`) are generated from `D:\tools\infinigen` @ `3a33ea7` with
  `python -m infinigen_examples.generate_individual_assets -o <raw>/<id> -f
  <Factory> -n 1 -D <seed> -r none --export obj --export_texture_res 512`
  using `D:\tools\infinigen-env\Scripts\python.exe`, then normalized with
  `scripts/city_building/infinigen_preprocess.py` (weld, decimate to the
  per-asset triangle budget, ground/center, copy to a compact mesh JSON, bake
  RGBA 512 max GEFS maps `city_infinigen_*_{base,normal,mra}.png`). Six
  evaluated factories are rejected with reasons in
  `Asset/CityBuilding/Infinigen/manifest.json` (`rack_s1`,
  `fruit_container_s1`, `monitor_s1`, `kitchen_island_s1`, `arm_chair_s1`,
  `basket_s1`). `scripts/city_building/infinigen_library.py` registers the
  existing placeholder material names in `appearance.COLORS/SURFACES`;
  `export.py` emits triangle-mesh `MeshAsset` instances with UVs/smooth
  normals into the existing collision/detail chunks and copies the baked maps
  into each package (42 Infinigen textures per package). No runtime procedural
  material system is added.
- **Room programs and furniture.** `scripts/city_building/interior.py` places
  per-room furniture using Infinigen mesh assets plus existing box joinery
  where the asset catalog has no match (trolleys, benches, counters, wall
  panels). Library: staff workroom, lobby/welcome desk, children room,
  reading halls with stack rows, wing stack rooms, group study, upper hall
  display and quiet study. Market: receiving, central aisle, two storage
  rooms, office and upper civic assembly (80 chairs in three banks with cross
  aisle), plus four trade-specific stall fit-outs. Placement is validated
  against room bounds, ceiling gap, door approaches, window clear zones,
  routes, columns, stair void and existing furniture; deterministic
  generation is tested. A duplicate detail-box append in the detail-only
  branch was fixed so detail geometry is emitted once.
- **Structure/interior boundary for market stalls.** Structure authors only
  stall boundaries/rooms, the main/secondary logistics routes, fixed walls,
  openings and the column-free envelope. The earlier generic stall counter
  solids/detail were in the `floor0`/`detail0` chunks (not in `shell`), but
  are replaced by interior fit-out: `market.py` no longer injects
  `stall.solids/detail`; `market_trade_interior.py` authors each stall's
  counters, furniture, displays, facilities and placeholders into the same
  collision/detail chunks during `build_market_interior`. Stable IDs are
  `stall-LF` (left front), `stall-LR` (left rear), `stall-RF` (right front)
  and `stall-RR` (right rear); trade selection stays the supported
  `produce`/`dry_goods`/`crafts`/`books` set (seafood/bakery/flower not
  selected for these four dry-trade rooms). Each stall has a distinct
  program, e.g. produce: stepped three-tier produce island + open stock
  shelving + bowls + passive cool-cabinet placeholder; dry goods: bulk-bin
  counter + pantry shelving + sacks + jars + box-built scale placeholder;
  crafts: work counter + cell cubby shelving + display table + toolboard +
  desk/stool; books: service counter + tall wall shelving + browse table +
  book stacks + reading chair. The tall `large_shelf` bays in the produce,
  dry-goods and books stalls are filled with trade-appropriate goods detail
  boxes (produce boxes, dry-goods bins and sacks, multi-colour book rows).
  Room design lookup for floor/ceiling export is trade-aware: exported
  `market-linear-concrete/floor0.ogex` uses epoxy (produce), vinyl (dry goods)
  and timber (crafts/books) stall floors, concrete ceilings for the produce
  stall and timber ceiling for the books stall. The regression
  `test_interior_export_floor_and_ceiling_match_trade_room_designs` exercises
  the actual `export.floor_finishes` helper for all four stalls and the shared
  non-trade paths. `interior_stalls` records stable ID, trade,
  room, center/facing, zones, service needs, design, exported item/asset
  instance mapping and unimplemented items. Failure to implement cooling,
  water/drainage, weighing electronics or hygiene functions is stated in the
  mapping; placeholders are non-functional and no compliance is claimed.
- **Walls, floors and ceilings.** `scripts/city_building/interior_surfaces.py`
  defines a per-room schedule for **20 functional rooms** (10 library + 10
  market): wall base paint or exposed concrete, optional wainscot dado and
  skirting, floor material/form, ceiling form/material, daylight strategy and
  artificial fixture schedule. Exportable wall finishes are non-colliding
  detail boxes in `detail0/detail1` (paint, dado, baseboard) with door/window
  openings kept clear; floor finishes are sliced by the existing
  `export.floor_finishes` per room material (`timber`/`vinyl`/`epoxy`);
  ceilings are sliced per room material (`ceiling_paint`, `timber` acoustic
  panel placeholder, `concrete` exposed soffit placeholder) using the existing
  finish-panel mechanism. Metadata is recorded in `interior` and emitted as
  `interior_surfaces.json` per package. Design intent, materials and forms are
  placeholders; ceiling geometry remains flat panels (no modeled coffers or
  baffle slats) and wainscot uses the existing `wainscot` wood placeholder.
- **Lighting.** `interior_surfaces.build_lighting_schedule` replaces the
  generic room grid with a room-zoned fixture schedule (recessed panels,
  flush industrial fixtures, track spot accents, library stack-aisle panels
  preserved). `appearance.interior_lights` consumes it when present; export
  emits `fixture_body`/`fixture_diffuser` boxes plus OGEX
  `LightObject`/`LightNode` entries through the existing path (library 54
  fixtures, market 35 including landings/common). Daylight is described from
  frozen window openings only; no dynamic daylight simulation, lux/glare
  calculation or code compliance is claimed.
- **Optional static-capture mapping.** `scripts/city_building/interior_mapping.py`
  emits an offline `interior_mapping.json` per package (rooms, inner bounds,
  floor/ceiling z, suggested eye-level anchors, linked frozen windows/doors,
  furniture counts/asset ids, explicit gap list). The baseline runtime has
  **no interior mapping/cubemap capture or update pipeline**; the mapping is a
  future input only and no runtime capture/update code was changed. Static
  indoor capture must be generalized later for these prototypes.
- **Geometry interior proxy for unloaded public halls.** `scripts/city_building/interior_proxy.py`
  derives a reduced, deterministic set of existing opaque interior boxes
  (structural walls/columns, floor and ceiling finishes, room wall finishes
  and large furniture boxes with maximum extent >= 0.45 m) from the real
  `floorN`/`detailN`/finish sources for `library-hall` and `market-hall`
  packages. `export.py` embeds these boxes in the always-resident `shell`
  chunk as `proxy_shell_*` meshes (`node_proxy_*` nodes) with no collision
  extension, no visibility batches and no baked-lightmap receiver entry, and
  emits the same floor fixture list as `lamp_proxy_*` lights in the shell
  chunk plus `interior_proxy.json` metadata. `BuildingStream::Attach` treats
  `node_proxy_*` as decorative (no Bullet body). The Viewer publishes proxy
  nodes and binds their lights only while `Level() < 0` and neither `floor0`
  nor `floor1` is resident; as soon as real interior chunks attach it omits
  the proxy nodes and lights from the published scene, so real interior
  geometry is not occluded or overlaid and there is no proxy z-fighting.
  `GEFS_TRACE_CITY_TIMING=1` logs `CITY_VIEWER proxy=<0|1> building=<i>
  level=<n> floor0=<0|1> floor1=<0|1> chunks=<n>` on each transition.
  This is a **geometry fallback proxy**, not shader or ray-box interior
  mapping: no cubemap, room texture, view-dependent room intersection or
  capture pipeline is introduced. Infinigen mesh assets, small details and
  interior door leaves are omitted, the proxy carries no physics, baked light
  or lighting cells, and it is not claimed to be the complete authored
  interior. Manifest text and resident chunk sets are unchanged. Exterior
  wall faces remain thin boxes owned by the shell with interior linings in
  floor finishes/detail chunks; splitting inner/outer wall faces or
  single-sided wall culling is not changed here because it would move wall
  ownership, material culling, collision and visibility contracts and needs
  separate design validation.
- **P0 shader ray-box interior mapping (opt-in, default off).**
  `scripts/city_building/interior_map.py` adds a controlled P0 for exactly two
  rooms: `library_lobby` (library front door) and `market_receiving` (market
  service door). `generate_city_building.py --interior-map` (default off)
  emits one opaque, non-colliding portal quad in `shell` per selected opening
  as `node_interior_map_*` with material `interior_map_<room>_f0`, renders the
  room's six authored interior faces with Blender EEVEE into a 3x2 768x512
  atlas `city_im_<room>_f0.png`, and writes `interior_map.json` plus the
  runtime `interior_map.txt` metadata. The portal sits 11 cm behind the wall
  inner face so closed inward-hinged wooden doors still occlude it while
  their glass panel and open doorways reveal the mapping; sliding glass doors
  remain in front. The opt-in export skips the geometry proxy experiment, so
  mapping-only packages do not mix the two fallbacks.
  Runtime is gated by `GEFS_CITY_INTERIOR_MAPPING=1` (unset is the default):
  `CityBuildingPreview` publishes the mapping nodes only while `Level() < 0`
  and neither `floor0` nor `floor1` is resident, and removes them completely
  once real interior chunks attach. The PBR fragment shader tests
  `interiorOrigin.w`, transforms the camera ray into building-local space,
  intersects the room AABB, selects the exit face (6 faces) and samples the
  dedicated `interiorMap` atlas channel. Because the 3x2 atlas has no gutter
  between cells and uses linear filtering, the shader clamps each face UV to
  the centres of the cell's edge texels using `interiorYaw.z` (`0.5 / cell`
  supplied at runtime from `interior_map.txt`) and samples mip 0, so linear
  filtering never blends a neighbouring face. The atlas uses a **dedicated**
  `SceneObjectMaterial`/`material_textures` interior-map channel (D3D12
  `t17`, Vulkan descriptor binding 49, OpenGL texture unit 12), independent
  of `aoMap` and baked lightmaps; `PerBatchConstants` appends four `float4`
  values (`interiorOrigin`, `interiorYaw`, `interiorBoxMin`, `interiorBoxMax`)
  and the D3D12 root constants grow from 24 to 40 DWORDs. Vulkan pipeline
  descriptor set layouts expose each binding only to the shader stages that
  statically use it (SPIR-V call-tree reflection) and omit bindings unused by
  the pipeline; the PBR fragment stage therefore exposes 12 sampled images
  instead of 18, vertex/compute/geometry expose 0, and layout creation checks
  the device's per-stage limits. A regression reconstructs the earlier
  all-stage 18-image layout, verifies it is rejected under 16/17 sampled-image
  budgets, and verifies all production layouts fit a 16 budget. `GEFS_TRACE_CITY_TIMING=1`
  logs `CITY_VIEWER interior_map=<0|1> building=<i> level=<n> floor0=<0|1>
  floor1=<0|1> chunks=<n>`. The default non-flag export remains byte-identical
  to prior packages (no portal, material, atlas or metadata). This P0 is not
  a full interior mapping system: only two openings/rooms are covered;
  Infinigen detail omitted by the offline capture is not represented;
  single-sided wall ownership/culling, doors, collision, glass, lighting and
  baked paths are unchanged. Local Windows Debug D3D12 Viewer evidence and
  Vulkan headless shader ABI, compute, pipeline-layout, and headless graphics
  tests are recorded under `interior-mapping-20261226/`; OpenGL runtime
  rendering, windowed Vulkan rendering, and macOS Metal (which intentionally
  keeps the mapping branch compiled out and unverified) are not claimed here.
- **P1 full exterior-window and verified-entrance mapping (opt-in, default off).**
  `interior_map.py` schema/runtime version 2 extends the same shader ray-box
  path to every exterior shell window and verified movable entrance of the
  concrete `library-hall` wing (10 rooms across floors 0/1, 27 portals) and
  concrete `market-hall` linear (6 rooms, 10 portals); the scope helper,
  export and CLI reject out-of-scope combinations such as the default legacy
  market form or the compact library form instead of emitting a partial portal
  set. `front0:door:1` in the
  library and `front0:door:0` in the market are transparent glazed entrances;
  `front0:door:2` in the market is an opaque movable shutter with its 14
  leaves recorded as an occluding entrance. Each room is emitted as its own
  `(floor, room)` stable material `interior_map_<room>_f<floor>` and atlas
  `city_im_<room>_f<floor>.png`; the `room` lines in `interior_map.txt` carry
  an explicit floor index. Openings are segmented against actual adjacent room
  bounds (for example library `front0:window:2` splits at x=10 m into a
  0.2 m lobby segment and the children-room segment) with exact contiguous
  registration; unsupported opening kinds, opaque fixed doors, and openings
  without a unique adjacent room are excluded rather than given placeholders.
  Room AABBs inset only sides that have a physical wall. Runtime visibility is
  per floor: `InteriorMapVisibleFloorMask` removes only portals belonging to
  resident floors, so with floor1 resident and floor0 unloaded the library
  still publishes 14 floor0 portals; `CITY_VIEWER interior_map=...` now also
  reports `floors=<mask> portals=<count>`. Missing atlases are skipped at load
  and their portals are hidden instead of shown with invalid textures;
  portals remain non-colliding, and multi-instance placement inherits the
  same per-instance transform as P0. Default packages (no `--interior-map`)
  and the opt-in P1 open/closed packages preserve P0 geometry, stream, walks
  and visibility files byte-for-byte. Evidence and 35 real D3D12 Viewer crops
  (multi-angle windows, cross-room split, floor enter/exit, transparent doors,
  opaque shutter open/close, default-off) with vision analysis are under
  `interior-mapping-20261226/p1-*`; `verification-p1.json` records all checks.
  OpenGL runtime, windowed Vulkan, macOS Metal, physical 16/17 sampled-image
  GPUs and performance/VRAM measurements remain unverified for P1.
- **P1R residential exterior-opening mapping (opt-in, default off).**
  `interior_map.py` extends the same schema/runtime version 2 ray-box path to
  the concrete sidewall-exhaust `mixed-use` and `walkup` generators. For the
  four-storey seed-17 packages, `mixed-use` maps 18 rooms / 27 portals (2 shop
  display windows with `transparent-display-window`, 3 glazed street doors, 6
  glazed balcony doors with `transparent-glazed-balcony-door`, upper-floor
  living/bedroom windows, rear core windows) and excludes 12 louvered vents;
  `walkup` maps 20 rooms / 31 portals (1 glazed entrance, 28 windows including
  two ground front windows split exactly at the core/living partition) and
  excludes 16 vents. Exterior openings that enter the generator's common
  circulation core use a `landing` proxy room per floor derived from
  `Building.common_bounds` (validated disjoint from authored rooms); its atlas
  renders the real stair/lobby geometry. Rooms without exterior openings
  (kitchen/bath/utility/gallery/stock) get no material or atlas. Opaque
  movables, unsupported kinds, unbacked holes and roof-shafts/passenger-lift
  or masonry/non-concrete forms remain excluded or rejected explicitly instead
  of receiving placeholders. Balcony/display glazing, walking/collision,
  door motion, single-sided walls and baked lightmaps are unchanged; portal
  meshes remain non-colliding. Per-floor visibility masks cover floors 0-3,
  default-off reads no atlas, and missing atlases fail closed per portal.
  Evidence, 29 real D3D12 Viewer crops and three Qwen vision verdicts are under
  `interior-mapping-20261226/p1r-*`; `verification-p1r.json` records all checks.
  OpenGL runtime, windowed Vulkan, macOS Metal, physical low-limit GPUs and
  performance/VRAM measurements are not claimed for P1R.
- **Floor-face capture isolation (atlas floor contamination fix).** During
  offline atlas generation the `-Z` floor cell is rendered from an isolated
  floor-surface layer: upward-facing polygons inside a 2 cm slab above the
  floor plane (`FLOOR_CAPTURE_MAX_RELIEF_M = .02`, covering floor finishes at
  +0.004 m, rugs at +0.012 m and floor mats at +0.014 m) are copied into
  temporary capture meshes while all other scene meshes are hidden for that
  face only. Ceiling fixtures, furniture, shelf plinths and wall linings can no
  longer be orthographically projected onto the floor cell, while all EEVEE
  lights remain active so baked floor illumination, normal/bump maps and floor
  decals are preserved. Infinigen mesh assets participate only when they are
  floor coverings (`infinigen_rug`); furniture assets (`infinigen_desk`,
  `infinigen_dining_table`, etc.) are excluded as a whole. Wall and ceiling
  cells keep the full-scene EEVEE capture, and the scene's hide states,
  objects and lights are restored after each render. Floor captures do not
  include real-time lightmap patches or cast shadows from the hidden furniture;
  floor atlas cells therefore show the authored floor material and its direct
  EEVEE floor lighting. `Test/Generator/CityBuildingInteriorMapAtlasTest.py`
  is the Blender/EEVEE regression for this path; the unit regression is
  `test_interior_map_floor_capture_selects_only_floor_surface_layer` in
  `Test/Generator/CityBuildingLayoutTest.py`.
- **Static interior mapping capability gap.** The offline
  `interior_mapping.json` remains planning data; the opt-in P0/P1/P1R portal
  path above is implemented for the two concrete public halls and the concrete
  sidewall-exhaust mixed-use/walk-up residential types. Masonry residential
  variants, the legacy market form, roof-shafts/passenger-lift residential
  variants and window cubemaps still have no runtime interior mapping. Further
  extension requires the same explicit material/asset design plus
  three-platform verification, not a generator-only tweak.
- **Bake and loading evidence boundary.** Normal packages export mesh/light
  nodes only. `--bake-lighting --lightmap-size 512 --lightmap-samples 8`
  into `interior-infinigen-20261225-r1-baked/` produces the four existing
  `city_lm_*` maps plus mips, all non-zero for both packages (market
  `fixture_bounce` max 217, 1.26% non-zero texels; library `fixture_bounce`
  max 204, 0.76%; window/sky/sun bounce layers 0.10–0.36%). The first bake
  attempt after adding the shelf-goods detail produced all-zero maps:
  `smart_project` leaves the atlas UVs outside 0..1 once the receiver mesh
  exceeds roughly 16,384 UV islands (market 16,653 after shelf goods; library
  17,197, which is why its earlier bake was zero). `scripts/city_building/lightmap.py`
  now checks the atlas UV range and retries `smart_project` with an 89° angle
  limit, reducing islands to 14,207 (market) and 14,734 (library) and
  restoring non-zero bakes. Runtime loading was **not executed** in this
  worktree (no configured CMake build directory); code inspection shows
  `BuildingStream::Attach` transforms `LightNodes` and
  `BuildingMaterials::LoadLightmaps` reads `city_lm_*`, but no real Viewer or
  GEFS load verification is claimed. Offline Blender cutaway/ceiling renders
  and `qianwen-vision` analysis plus the armchair-free 14-asset contact sheet
  are the visual evidence; they are not Viewer/streaming acceptance.
- **Local checks.** `cd scripts; python -B -m unittest discover -s
  ../Test/Generator -p CityBuildingLayoutTest.py` passes (85 tests), including
  frozen-geometry preservation, per-room surface/lighting schedule checks,
  offline mapping linkage, trade-aware export floor/ceiling regression and
  variant coverage. Evidence lives under
  `build/k42-library-market-modeling/interior-infinigen-20261225-r1/` and
  `build/k42-library-market-modeling/infinigen-assets/` (report
  `interior-report.md`).

### Superseded library prototype evidence (2026-12-22)

The following describes the earlier rejected layout, not the current
independent library implementation.

The exported routes now start at the central entry, reach each ground-floor
reading area, the quiet room and both upper wings, then return to the street.
The Windows Debug capsule and streaming checks passed for seed 17 in both
masonry (2,977 samples) and concrete (3,019 samples). They check the solid
partitions, door collision and opening, and shelf and desk collision lifetime.
A masonry closed-door fixture checks street and interior-door interaction,
reload behavior and two-instance isolation; another check streams the market
and library together. Two independent masonry seed-17 exports of this version
produced 88 matching non-`.blend` files by SHA-256, evidence limited to that
configuration and machine.

The local Blender cutaway images
`build/city-material-starter/library-functional-8b23-v4/library-floor0-plan.png`
and `library-floor1-plan.png` show the actual floor partitions and door
openings with exterior shell and ceilings hidden. The rear wing rooms are
empty volumes, not implemented services. The generator still reuses the market
shell and side street entrances, and there is no acoustic, occupancy, staff
access or evacuation simulation. Those limitations require further design,
not just furniture changes. The newer functional layout has not yet been
walked or visually reviewed in the native Viewer.

Before the functional-layout changes, a Windows Debug Viewer walkthrough reached the study at
`(7.24, 3.24, 3)` and returned to `(3.6, -2, 0)`. Its 488 logged positions
and a cropped viewport image are in
`build/city-material-starter/library-masonry-8b23-v1/viewer-roundtrip/`.
Local visual inspection of that image shows partial desks and chairs around
the central passage, but the room is dim and no books are visible from that
viewpoint. After adding upper bookshelves, the Viewer was walked back to the
study and turned toward a shelf. Local visual inspection of
`build/city-material-starter/library-masonry-8b23-v2/viewer-review/study-shelves-clear.png`
shows a bookshelf with book-like colored blocks behind several desks and
chairs. The room still looks dim and the objects are simple block geometry;
four distributed study-room lights replace the previous two. The comparable
Viewer capture
`build/city-material-starter/library-masonry-8b23-v3/viewer-review/study-lighting.png`
shows a brighter room, more legible shelves and desks, and two visible ceiling
fixtures. Materials and objects remain simplified: the chair seats and backs
have no legs and appear to float. These views do not establish overall visual
quality, illumination uniformity or performance.

Moving furniture into the required floor chunks has a measurable cost. For
the masonry seed-17 packages before the later goods addition, the shell, two
floors and stair together grew
from 2,464,836 to 2,827,172 bytes of OpenGEX text (+14.7%); total chunk
files grew from 2,854,874 to 2,857,518 bytes. These are file sizes, not GPU
memory or runtime allocation measurements.

On the same Windows Debug Viewer, three paired first-stall entries were run in
the order A1, B1, B2, A2, A3, B3, where A is before furniture collision and B
is after, but both predate the goods addition. Both instances in each process
loaded the same package and followed the same 24-step entry path. Medians in
milliseconds:

| First-entry metric | A | B |
| --- | ---: | ---: |
| Structural collision attach | 5.63 | 11.55 |
| Viewer scene publish | 144.18 | 147.07 |
| Scene resource setup | 54.44 | 53.01 |
| Following frame gap | 243.10 | 250.41 |

Raw logs are under `build/city-material-starter/market-entry-benchmark-8b23/`.
These three local samples indicate a collision-attach and entry-gap regression,
not a validated performance budget or a cross-platform conclusion. Scene
publish and resource setup remain substantial; neither file bytes nor this
single route establishes memory usage or an FPS target.

The goods addition was measured separately against the collision-enabled
package, again using three paired 24-step entries on the same Viewer build.
The median following-frame gaps were 258.51 ms before goods and 300.71 ms
after; individual ranges were 247.51–361.04 ms and 260.32–360.46 ms,
respectively, so this small, noisy sample does not isolate a reliable goods
regression. Median Viewer process private bytes after entry were 745.68 MiB
and 745.21 MiB; these are whole-process snapshots for two building instances,
not per-building peaks or GPU VRAM. The raw timing logs and before/after
private-byte and working-set snapshots are in
`build/city-material-starter/market-goods-benchmark-8b23/`. No performance
ceiling has been approved; these metrics are a baseline, not an acceptance
threshold.

### Comparing streaming changes

1. Run the same Windows Viewer build with both packages and the same camera
   path. Enable `GEFS_TRACE_SCENE_GEOMETRY=1` and `GEFS_TRACE_CITY_TIMING=1`
   for both runs; toggle only `GEFS_DISABLE_CITY_INCREMENTAL`. Let docking
   settle and exclude startup and screenshot capture from the comparison.
2. Walk the same route for each grammar: request opening, cross the entry,
   reach the first upper landing, descend, back out while the door is open,
   close it, and reopen. Check that the uploads precede the first door pose,
   neither shell nor the untouched neighbor is uploaded again, and the final
   close retires the interior without an upload on the incremental path.
3. Keep the walkthrough logs and inspect matching render-viewport captures,
   excluding dock panels and their timing counters from pixel comparisons.
   The interactive route checks visibility and streaming order; the
   `TEST_D3d12GeometryUpload` GPU readback separately checks that both a vertex
   buffer and an index buffer get their own data from a single staging batch.

Report time from the input handler to the first changed door pose, the
longest frame interval from the opening request through the unload frame,
and vertex/index bytes uploaded over that route. These are local,
end-to-end samples, not GPU timings or universal performance targets. Repeat
the route and alternate baseline and candidate runs when evaluating a
performance change.

For attribution, `GEFS_TRACE_CITY_TIMING=1` also prints `CITY_CHUNK` worker
dispatch, load (including file read and parse), ready-to-attach, attachment
and CPU release times per chunk. Worker loads overlap: use the last required
completion, not the sum of all load durations. Ready-to-attach time can
include waiting for another chunk or for a Viewer tick. `CITY_VIEWER
publish_ms` covers proxy snapshot construction and publication.
`D3D12_CITY_TIMING` splits incremental geometry preparation into committed
mesh allocation, staging and copy submission, copy-fence wait, new material
texture creation, graphics-idle wait before retirement, and separate mesh and
texture release times.
Any gap between those stages and total frame time is not GPU execution time.

### Room visibility

New exports include `building.visibility`, an optional companion to
`building.stream`. It contains bounded rooms and landings, an exterior
cell, rectangular openings between cells, door blockers, and the cell IDs
for interior render batches. The exporter derives openings from room
boundaries and static solids, including the openings between landings in the
stairwell. A shared wall or slab batch can belong to multiple cells.

The Viewer locates its eye in building-local coordinates and clips each
successive opening against the camera frustum and the window left by the
previous openings. Different sightlines can reach the same room. Moving
door parts narrow the opening using their current pose; authored glazing
does not block the visibility query even when the pane is closed. The
visibility test is separate from the material blend and collision. It
is conservative: it does not try to occlude behind furniture, or cull
everything hidden behind a hinged leaf extending away from its opening.
The exterior shell and untagged geometry remain eligible for drawing.

Visibility changes update draw flags, not scene revisions, collision, or
residency. A package without the companion still draws all resident
geometry. `GEFS_TRACE_CITY_VISIBILITY=1` reports visible cells, query time,
and visible/total draw batches. Set `GEFS_DISABLE_CITY_VISIBILITY=1` to
compare the same package and camera without portal culling.

For portal regressions, test the direction of traversal as well as the
opening shape: the opposite facade must not become visible through a portal
entered from the wrong side. Use the actual docked render canvas projection
and exported OpenGEX node IDs for the batch bindings. A lower draw count is
not enough: compare the rendered viewport with culling disabled at the same
pose.

### PBR surfaces and interior lighting

Regenerate the building package to get the new appearance. The exporter
reuses the existing GEFS `redbricks2b`, `mahogfloor` and
`bamboo-wood-semigloss` texture sets from `Asset/Textures`; restore these
through Git LFS before generating if they are still pointers. It repacks
the maps at 512 px beside the OpenGEX chunks and embeds the same images
in `building.blend`. Base-color maps carry opacity; normal maps use
per-face tangent space; `*_mra.png` packs metalness, roughness and ambient
occlusion into RGB. UVs are projected in metres. Painted walls and
ceilings, skirting and common-area timber wainscoting cover the structural
surfaces inside; dry rooms use hardwood, wet rooms/circulation use vinyl,
and shop and stock floors use epoxy. The finish meshes follow the wall
openings and actual deck panels and do not create new collision bodies.
Animated doors keep their authored UVs as the geometry moves. The Viewer shares decoded
maps between chunks of each package and falls back to swatches if the maps
are absent; older exports still load.

City material PNGs get a full mip chain when loaded. Color is reduced
in linear light, normal-map XY and packed data are filtered separately,
and D3D12 uses an anisotropic sampler for the material maps, not for
shadow or lightmap reads. `GEFS_DISABLE_CITY_TEXTURE_LOD=1` keeps only
the original level for matched test captures.

On D3D12, window and storefront panes blend back to front after opaque
geometry and the sky, with depth testing but no depth writes. The tint,
roughness and grazing-angle opacity are a thin-glass approximation, not
refracted views. Solar shadows use a separate glazing depth layer on
D3D12; a ray through a pane retains 78% of direct sun, while opaque
walls and frames block it. This is a fixed thin-pane approximation, not
stacked transmission through multiple panes. Other Viewer backends
retain opaque tinted glazing.
The same window and door collision rules still apply.

Each shop has a two-by-two downlight grid with broad, soft cones. Tall or
long room plans get additional flush mounts or panels, and each landing
has fixtures at its approach, beside the flight and at the rear.
Blender and the D3D12 PBR Viewer render rectangular panels as area
lights; other Viewer backends approximate them with point lights.
Fixtures follow their building instance, use smooth distance falloff, and are culled with
their room when portal visibility is active. The Viewer reserves one
light slot for the sun and at most four shadow maps for nearby spots;
point and area fixtures do not cast shadows.

The sun uses a block-centered D3D12 directional shadow map. Resident
opaque geometry casts shadows even when culled from the camera view.
Solar and fixture direct light are evaluated at runtime, so moving doors
update the direct shadows.

Generate a package with `--bake-lighting` to add four Blender Cycles
atlases: diffuse sky visible through actual window openings, bounced
sky, bounced fixture light, and bounced sun. The static interior uses a
second UV set to sample the maps; the baked layers exclude material
albedo and do not duplicate runtime sun or fixture direct light. The
atlases retain the exported door pose and bake-time sun angle. Moving
doors do not receive or recompute baked light. Packages without these
maps retain the 14% interior environment fallback; exterior shell
surfaces retain full daytime environment lighting. The Viewer preloads
the four textures per package before entering the building, rather
than uploading them at the door or stair transition.

The exporter filters the bake in linear light before encoding it, using
only texels from the same UV chart. This reduces the mottling on walls and
ceilings without blending across unrelated atlas charts, changing the
live shadows, or adding Viewer work. Re-export baked packages to apply
the filter. It does not repair UV seams or invent missing resolution.

For the bake receiver only, coplanar wall panels around an opening share
vertices across same-material render batches facing the same cell before
UV unwrapping. This lets the header and side panels use a continuous
lightmap chart without changing render geometry, collision, or room
visibility boundaries. In the matched storefront bounce view, the
largest of four measured seam steps fell from 17.45 to 1.37 on an
8-bit luma scale, while the central wall patch changed by less than
half a luma level on average.

Fixture bounce additionally limits bright and dark outliers against a
local median of opposite texel pairs. Both taps must lie within 0.55 m,
on the same chart, plane and material, with no uncovered texel between
them and the center. The pair prediction preserves smooth gradients and
requires agreement across directions before clamping. The window, sky
and sun passes retain their existing filter.

New bakes also export half- and quarter-resolution lightmap levels. A
texel whose bilinear footprint can reach multiple charts is marked
invalid; the D3D12 shader uses full-resolution light where the lower
levels lack valid samples. Older packs without the extra levels retain
full-resolution sampling. This is intentionally a bounded lightmap LOD,
not an unrestricted downsample of the whole atlas.
In matched 1024-pixel, 128-sample shop bakes, the night wall patch's
local 8-bit luma variation fell from 4.88 to 1.13 while its mean changed
from 62.1 to 65.7. The window-only overcast patch fell from 0.67 to 0.40.
No light intensities or UV packing parameters changed in this comparison.

For dynamic indirect light, use diffuse irradiance probes rather than
relying on a specular reflection cubemap. Interpolate among probes in
the receiver's room, and admit cross-room contributions only through
visible apertures. Probe depth or directional visibility should reject
probes behind walls, independently of box-projected reflection lookup.
Virtual bounce lights would likewise need visibility and a bounded
influence, and share the forward lighting and shadow budgets.

In the storefront check, toggling the runtime door did not change the
fixed floor's baked sky bounce. Compared with an open-door bake, the
mean absolute floor difference was 0.82/255 for bounce alone, 8.55/255
for window direct alone, and 7.53/255 under combined overcast lighting.
The floor mismatch is mainly stale window direct, so an indirect probe
was not added for this case. This does not rule out a probe at an interior
opening with stronger indirect transfer.

The optional D3D12 pilot `--bake-door-window` (with `--bake-lighting`
and `--street-doors closed`) is available only for mixed-use packages and
reuses the same UVs and rebakes only window direct with `shopfront_0` open. The signed difference is limited to the
shop and fades out from three to four metres inside the entrance. Only
affected 32-pixel tiles are packed, with gutters and chart-safe mips;
the first rows of mip zero index the packed tiles. The Viewer preloads
one texture and scales the signed delta by actual door openness. The
closed atlas remains the fallback for older packages or when
`GEFS_DISABLE_CITY_DOOR_WINDOW=1`. The generator permits `--bake-lighting`
without `--bake-door-window` for every building type, including mixed-use, so
`CityBuildingWalk --check-baked-lighting` accepts an absent door-window patch
on any baked package. If any `city_lm_door_window*` file is present, it must
satisfy the strict patch validation regardless of package type; partially
present or corrupted patch files still fail the check. Night, disabled
window light, sun, fixture lighting and the other baked layers are unaffected. Mid-motion
light interpolates endpoints rather than tracing the moving door.
At 1024 pixels the test storefront used 38 tiles and 399,840 bytes of
uncompressed texture data including mips. In a matched D3D12 floor crop,
the fully open view's mean absolute error against an independent
open-door bake fell from 8.83 to 0.14 on the 8-bit luma scale.

To reproduce the pilot:

```powershell
blender --background --factory-startup --python-exit-code 1 `
    --python scripts\generate_city_building.py -- `
    --street-doors closed --bake-lighting --bake-door-window `
    --lightmap-size 1024 --lightmap-samples 128 --out build\city-daylit-shop-door-window
```

For the independent reference, call `generate_building(street_doors="closed")`
from Blender Python, set `leaf.street = False` only for leaves whose
`interaction_id` is `shopfront_0`, then call `export(building, out, (1024, 128))`
without a door patch. In the fixed D3D12 crop, mean
floor luma was 33.92 closed, 38.94 at about 45% openness, and 42.69
fully open (reference: 42.75). Closed and reopened endpoints repeated
exactly; the adjacent stockroom and isolated sky bounce, sun, and fixture
views were unchanged on toggle. The pilot package, open-door reference,
and `door-window-*.png` captures were saved under `build/city-gefs/` in
`city-daylit-shop-door-window`, `city-daylit-shop-door-window-single-reference`,
and `lighting-review`, respectively.

New city packages export the 0.50 × 0.96 m stockroom, kitchen, bathroom,
and utility panels as one-sided rectangular lights. Their local −Z axis
emits; local X/Y define the sides. D3D12 PBR integrates Lambert diffuse
and a fitted GGX specular lobe over the rectangle, clipping each integral
to its horizon. The `area_light` OpenGEX extension stores full width and
height and may include a third value multiplying intensity into emitter
radiance. City panels use that value to match the old on-axis floor level
at the nominal mounting height without changing fallback intensity.
Apparent size supplies geometric falloff; the existing smooth radius
fades the contribution out. This is direct lighting only. Panels are
unshadowed by default. Track spots, flush point lights, baked
lighting and diffuser self-emission keep their existing paths.
`GEFS_DISABLE_LTC_AREA_LIGHTS=1` restores the previous PBR point-light
approximation. Missing tables and other PBR backends also use that
approximation; existing packages must be regenerated to get area lights.
The GGX fit ships under `Asset/Textures/LTC/` with its license and is
from [`selfshadow/ltc_code` at `31e5e96`](https://github.com/selfshadow/ltc_code/tree/31e5e96b54f98f33098f8503003119ba2231a1c6),
based on Heitz, Dupuy, Hill and Neubelt, *Real-Time Polygonal-Light
Shading with Linearly Transformed Cosines* (SIGGRAPH 2016).

In the D3D12 stockroom direct-only check (night, no diffuser emission),
mean floor luma was 75.21/255 with LTC, 84.52/255 in point fallback,
and zero with both panels turned upward. The ceiling crop was dark
with the downward-facing LTC panels, unlike the point fallback.
Captures are `ltc-stock-{panel,point,back}.png` in the same
`build/city-gefs/lighting-review/` directory.

Fixtures in portal-culled rooms are disabled and omitted from the light
buffer. Generated opaque swing doors overlap the rough opening by 8 mm
at each edge so a closed leaf does not leave a sightline through the
jamb, head or threshold. Custom glazed doors keep their original
geometry. Regenerate existing packages to get the new leaves.
A room visible through another opening can still keep its fixtures
active: camera visibility cannot tell whether a particular light ray
is blocked by the wall or door. On D3D12, `GEFS_CITY_AREA_SHADOW_PILOT=1`
lets the nearest eligible visible panel use one additional shadow-map
layer, including opaque casters from resident off-camera rooms. The map
is a filtered center-ray approximation, not the visibility integral of
the whole emitting rectangle; other panels remain unshadowed. The
interior-shadow master switch also disables the pilot.

Before adding the overlap, the matched stockroom closed-door threshold crop
averaged 22.94/255 with and without portal culling, 4.26/255 with the
pilot, and 0.09/255 in Cycles. The open-door interior crop was unchanged
by the pilot. Turning away culled both panel lights (two resident, zero
active). D3D12 graphics-queue timestamp medians for the isolated open
view were 1.97 ms in point fallback, 3.54 ms in unshadowed LTC, and
3.34 ms with the pilot on this machine; these are whole GPU frames,
not isolated shader or shadow-pass costs. `GEFS_TRACE_D3D12_GPU_TIMING=1`
records the timestamp intervals without including swap-chain present.

Before the overlap, the matched residential kitchen doorway also retained both lights when
closed. Whole-viewport display luma fell from 4.57/255 unshadowed to
2.38/255 with the pilot, versus 0.08/255 in Cycles. The remaining light
and visible stair-stepping along the door edge are reasons to keep the
pilot off by default. In the kitchen open view, whole-frame GPU medians
were 6.22 ms in point fallback and 11.02 ms in unshadowed LTC on this
machine; they are not isolated LTC costs.

The images are `panel-shadow-*.png` in `build/city-gefs/lighting-review/`.
The optional `CheckCityBuilding_D3d12Panels` CTest checks the open and
closed states, one-sided emission, point fallback and portal exclusion.
It verifies the closed stockroom shuts off its panel lights with the
shadow pilot disabled, and uses a separate run with portal culling
bypassed to test the pilot.
With a concrete-profile mixed-use package, the closed-door pilot check
failed its existing crop threshold: 21.64/255 without the pilot and
12.54/255 with it. Isolating one panel produced the same crop means;
the cause remains unresolved, including whether the fixed crop is
appropriate for this profile. With the camera pitched further down, the
same normalized crop measured 4.65/255 unshadowed and zero with the pilot;
this is a different floor region, not a pass of the original check.
Under a flat-floor pinhole estimate, the original crop spans about 4.5 cm
along the center view ray, less than one approximately 7.3--7.8 cm
shadow-map texel at floor level in these two cases. Filtered shadow edges
may therefore make that crop sensitive to alignment; the estimate does not
establish whether the remaining light is a real leak.
These display measurements are not visual acceptance, and the pilot
remains experimental and off by default.
Enable it with `-DGEFS_CITY_D3D12_PANEL_REVIEW=ON`; it requires a Windows
interactive D3D12 desktop and Python Pillow, using the default Viewer
dock layout. The test script accepts `--viewport X Y WIDTH HEIGHT`
for a different window layout.

The PBR shader decodes incoming color textures, sums lighting and
emission in scene-linear RGB, applies the tone mapper, and only then
encodes the displayed RGB (an approximate gamma curve). LUTs and
material data textures are not color-encoded. Light intensity uses
relative engine units, not calibrated lumens or lux. The screenshot
luma values here are display comparisons, not physical measurements.
The prior unit discussion and proposed calibration checks are recorded in
[lighting-units-research.md](lighting-units-research.md); they are not yet
an implemented physical-unit contract.

For matched comparisons use `GEFS_DISABLE_CITY_SUN=1` for overcast
(disables solar direct and bounce), `GEFS_CITY_NIGHT=1` for fixtures
only, `GEFS_DISABLE_CITY_WINDOW_SKY=1` to remove daylight from the
window atlases, or `GEFS_DISABLE_CITY_BOUNCE=1` to remove all baked
indirect light. `GEFS_DISABLE_CITY_INTERIOR_LIGHTS=1` removes fixture
lighting and diffuser emission. Only diffuser materials emit in the
Viewer; their emission affects the visible surface, not direct or
bounced lighting. `GEFS_DISABLE_CITY_FIXTURE_EMISSION=1` hides only that
emission for comparisons. `GEFS_DISABLE_CITY_INTERIOR_SHADOWS=1` isolates
spotlight shadows. Launch with `GEFS_CITY_SUN_TILT_DEG` (0 to 89 degrees from zenith)
or `GEFS_CITY_SUN_AZIMUTH_DEG` (-180 to 180 degrees) to change the live
solar projection. The baked solar bounce is omitted if the direction
no longer matches the bake.

Set `GEFS_CITY_LIGHTING_VIEW` to `material`, `direct`, or `bounce` to
inspect base color, direct lights (including baked window direct), or
baked indirect light separately. The normal view remains the default,
and the existing source switches still apply to lighting views.

The Viewer uses the engine's standard `PBR` forward pipeline. Direct
lighting applies the Lambert factor only to diffuse; the GGX specular
term already includes Fresnel.

At the matched storefront camera, the Windows D3D12 Viewer and Cycles
show the same hard sun shape across the open entrance and under the
glazed pane. Overcast removes that shape without removing the softer
daylight near the storefront. At night, disabling bounce leaves the
fixture pools but removes the fill on surfaces facing away from the
lights. This is a qualitative comparison, not a photometric match.

On the same Windows Debug walk-up route, render-frame gaps in the first
second after requesting the exterior door were 33.8 ms p95 with sun and
21.2 ms p95 without (peaks 237.7 and 247.2 ms). The ascent to the first
landing was 36.5 vs. 18.5 ms p95 (peaks 127.7 vs. 89.9 ms). Both sets of
peaks coincided with geometry streaming; these timings are single local
runs and include present waits, not GPU-only shadow timings.

With only the shell resident, the closed-door street view through the
glazing still lacks the streamed furnishings and finishes.

## Next milestones

1. **Transition costs measured.** Three matching local Windows Debug
   walkthroughs per grammar showed that committed mesh-buffer allocation
   dominates open and ascent updates, not the copy-fence wait. On descent
   and after closing the door, resource release took longer than waiting
   for graphics idle. The release counter includes both mesh buffers and
   unused material textures.

   | Stage (median wall time, ms) | Mixed-use | Walk-up |
   | --- | ---: | ---: |
   | Opening: committed mesh allocation | 558 | 393 |
   | Opening: geometry copy-fence wait | 0.44 | 0.24 |
   | Ascent: committed mesh allocation | 451 | 410 |
   | Descent: GPU resource release | 172 | 155 |
   | Closed-door unload: GPU resource release | 191 | 237 |
   | Closed-door unload: graphics-idle wait | 3.93 | 0.05 |

2. **Packed one default-heap buffer per resident chunk.** Ownership and
   retirement remain per instance and chunk, and publication still waits
   for the copy fence. Three local Windows Debug pairs per grammar compared
   the original incremental path with the packed path:

   | Metric (original incremental -> packed) | Mixed-use | Walk-up |
   | --- | ---: | ---: |
   | Committed mesh allocations at entry | 480 -> 5 | 685 -> 5 |
   | Input to first door motion, median ms | 280 -> 102 | 454 -> 99 |
   | Ascent geometry preparation, median ms | 182 -> 22 | 204 -> 19 |
   | Closed-door unload preparation, median ms | 90 -> 13 | 150 -> 12 |

   Both paths uploaded the same mesh bytes. All paired entrance captures
   after reopening matched within the render viewport. The GPU readback
   test covers offset vertex and index views; native runs checked cancellation
   before motion, rapid reversal, and repeated unload/reopen.
3. **Portal-guided prefetch piloted, opt-in.** Both layouts gained earlier
   detail at a stair sightline, and descent retention removed one repeat
   upload per route. The walk-up still regressed on peak frame time.
4. **Exterior appearance approved for implementation.** On 2026-12-24, the
   user approved scheme A, Warm Sandstone & Pine. Implement the facade and
   roof modules from the linked style card while keeping structural transition
   work independent; neither track blocks the other.

## Approved exterior design reference

The primary concept, alternate palette, and measurable style card are stored
in [`assets/city-building-exterior/`](assets/city-building-exterior/):

- [Approved A — Warm Sandstone & Pine](assets/city-building-exterior/concept-A-warm-sandstone-pine.png)
- [Alternate B — Oxblood Brick & Graphite](assets/city-building-exterior/concept-B-oxblood-brick-graphite.png)
- [Style card: dimensions, materials, camera views, modules, and risks](assets/city-building-exterior/style-card.md)

The images are AI concept art, not GEFS runtime captures. The style card is the
implementation reference; verify the result in the Viewer. Structural layout
and transition-performance work continues in parallel, and does not wait for
appearance implementation.

**Implementation status (2026-12-24):** the default masonry walk-up generator
now produces the approved facade palette, recessed entry, guards, blind
stair-axis grille, street-context prototypes, and a 2.24 m-rise hip roof
(14.24 m ridge, 16.02-degree pitch, 0.45 m overhang). Its facade relief is 28
opening-aware segments (12 plinth, 12 belts, 4 cornice). The focused Python
layout suite passes (73 tests), including polygon-mesh flattening and metadata
serialization.

A separate seed-17, four-storey masonry walk-up package was exported on
2026-12-24 with Blender 4.5.10 LTS
(`D:\BlenderStudio	oolslender-4.5.10-windows-x64lender.exe`) to
`build/approved-warm-sandstone-pine-20261224/walkup`. Package checks passed:
`building.json` records `exterior_design: warm_sandstone_pine` and the roof
metadata above (including two skylights); all 12 chunks have finite,
non-inverted AABBs and existing OpenGEX files; the shell AABB spans
`[-2, -3.0, -0.12]` to `[16.4, 16.05, 14.255]`; each floor chunk covers its
3.0 m storey and the stream lists the same 12 chunks. Evidence and logs are in
`build/approved-warm-sandstone-pine-20261224/` (`package-verification.json`,
`layout-tests.log`, `export.log`).

The Viewer `--city-building` path now also accepts a single package (one
building instead of a duplicated second copy) and opt-in
`GEFS_CITY_CAMERA_POS`/`GEFS_CITY_CAMERA_TARGET` fixed cameras for repeatable
style-card captures. Actual Viewer captures S1-S4 were taken from this package
and reviewed with Qwen vision: they are genuine Viewer frames with a single
four-storey building, shallow pine-green hip roof with ridge and overhang, dark
plinth, warm brick body, pale stone belt/trim and cornice, recessed entrance
with canopy, and window guards, without visible missing textures or geometry
holes. The Viewer uses a fixed 70.5-degree vertical FOV, so S2 is wider than
the style card's 85 mm framing; S3 is an intentional entrance close-up, and
rear/left elevations, collision and runtime transition behavior were not
covered by these captures. Existing `build/transition-perf` packages and
screenshots remain pre-redesign evidence.

**Supplemental verification (2026-12-24, same package):** the Python layout
suite was re-run (`Ran 73 tests, OK`, `layout-tests-rerun-20261224.log`), and
a read-only cross-check confirmed that `building.json` and
`package-verification.json` agree on the roof metadata and all 12 chunk AABBs,
while both files retain the SHA-256 values recorded in `acceptance-summary.json`
(`roof-aabb-crosscheck-20261224.json`).

The native `CityBuildingWalk` harness was run directly on the exported package
with no harness change. It reports an open regression in the new street
context: `outside: obstructed sweep at 13.000000,-2.000000,0.000000`. A
diagnostic copy with only the `outside` route removed passes the remaining 9
routes (`routes=9 samples=24336 balconies=0 rear_escape=0 waits=650 loaded=197
released=196 peak_chunks=9 exterior_chunks=1`): street entry, stair ascent, all
eight flats and the outside return remain walkable. The failure comes from the
approved street-context planter (`scripts/city_building/layout.py`,
`_walkup_street_context`: box x 13.05-14.0, y -2.0--1.0, z 0.02-0.46), which
is exported into the colliding `shell` chunk and intersects the authored
sidewalk sweep along y = -2.0. Collision/routes acceptance for that package
remained open until the structural collision fix below resolved it in a new
independent package.

**Structural collision fix (2026-12-24):** the planter/sidewalk conflict is
resolved by a geometry-only fix in a new independent package,
`build/walkup-structural-collision-fix-20261224/walkup`; the approved package
above was left untouched. The root cause was the approved street-context
planting box at x 13.05-14.0, y -2.0--1.0, z 0.02-0.46 sitting inside the
sidewalk walking band swept by the authored `outside` route. The planter and
its foliage were moved toward the facade furniture strip to x 13.05-14.0,
y -1.25--0.25 (foliage y -1.18--0.32), still on the sidewalk and still
exported in the colliding `shell` chunk so the street prop remains visible and
unmodified in form. The facade plinth projects to y = -0.19, leaving 0.06 m
clear behind the planter. The measured minimum XY distance from the outside
route segment (0.5, -2, 0) to (13.9, -2, 0) to the planter is now 0.750 m
against the 0.11 m pedestrian capsule radius (pre-fix: 0.000 m;
`planter-sweep-measurement.log`). A regression test
(`test_masonry_walkup_street_planter_clears_outside_sidewalk_sweep`) asserts
the planter stays visible in the shell, does not overlap the outside sweep
interval, and clears the sampled sweep, and fails on the old coordinates.
The focused layout suite passes (`Ran 77 tests, OK`,
`layout-tests-walkup-collision-fix.log`), `py_compile` passes, and package
verification reports 12 chunks with finite AABBs (`package-verification.json`,
`package-verification.log`). `CityBuildingWalk.exe` on the new package exits 0
with all 10 routes including `outside`
(`routes=10 samples=24471 balconies=0 rear_escape=0 waits=673 loaded=161
released=160 peak_chunks=8 exterior_chunks=1`,
`citybuildingwalk.log`). Viewer S1-S4 captures taken from the new package via
the in-app D3D12 framebuffer readback path (window `PrintWindow` returned blank
frames, kept under `invalid-printwindow-blank/`) were reviewed with Qwen
vision (`qwen-s1-s4-analysis.md`): they are genuine Viewer frames showing the
four-storey masonry walk-up with shallow hip roof, layered facade, and the
tree, lamp, bicycle rack and basalt planter visible and grounded on the
sidewalk with the curb-side walking band clear. Compared with the existing
interior package `build/walkup-interior-20261224`, 147 files are byte-identical
(all floor/detail/stair chunks, `building.json`, `building.stream`,
`building.visibility`, `walks.txt` and textures); only `shell.ogex` (planter
geometry) and `building.blend` differ (`package-diff-vs-interior.log`). Doors,
interior furniture, other building types and the approved warm-sandstone
appearance were not changed.

A fresh Viewer route (`run-viewer-route-20261224.ps1`) with the same package
reached the street entry (foot 7.2, 7.1, 0), an inside unit (4.73, 2.55, 0),
the first upper stair landing (8.11, 14.29, 3) and returned outside
(7.2, -2, 0). Because this package authors `street_doors: open`, the Viewer's
`KeepWhileOpen` policy kept the ground-floor interior resident on the outdoor
return; the headless walk still checks exterior residency after unload. Two
additional fixed-camera captures from the same package,
`viewer-S5-rear-right.png` (style-card S5) and `viewer-S5-left-rear.png`, were
reviewed with Qwen vision (`qwen-s5-analysis.md`): both are genuine Viewer
frames showing four storeys, 3-bay windowed side elevations, a mostly blank
vented rear, continuous dark plinth/pale belt/cornice around the corners and a
shallow hipped roof with ridge and overhang, without visible black/missing
faces, holes, z-fighting, texture defects or clipping. The rear and left views
are oblique rather than orthographic, far roof faces and fine rear goods are
not resolved, and pixels cannot verify collision or routes.

### Approved walk-up interior fit-out (2026-12-24)

The approved masonry walk-up now carries a full residential fit-out on all four
floors, implemented in [`walkup_interior.py`](../../scripts/city_building/walkup_interior.py)
and invoked from `Building.make_walkup()` only when
`building_type == "walkup"` and `profile == "masonry"`. Mixed-use shops, public
halls and the experimental concrete walk-up grammar do not call this module and
retain their previous geometry. All pieces reuse the existing procedural
materials (`furniture`, `bed_cover`, `timber`, `wainscot`, `oak_door`,
`pine_metal`, `stone`, `limestone`, `basalt`, `steel`, `brass`, `glass`,
`smoked_glass`, `foliage`, `partition`, `frame`) and the existing `Box`/`Revolved`
primitives; no new materials, textures or external assets were added.

Furniture is appended to the non-colliding `detail<N>` chunks, following the
generator's existing decorative-prefurnishing convention, so collision, room
bounds, lighting placement, door leaves and the authored walk routes are
unchanged. Per flat (mirrored consistently between the two units, repeated on
floors 0–3) the rooms are furnished as follows:

- **Living:** sofa against the outer wall with cushions and legs, coffee table
  with tray/book, rug, floor lamp, low console between the front windows with
  books/vase, paired framed wall art. Clear circulation line remains along the
  hall axis to the kitchen.
- **Kitchen/dining:** refrigerator, base cabinets with stone counter, sink and
  tap, hob and extractor hood, upper cabinets, dining table with four chairs,
  pendant lamp.
- **Bathroom:** built-in bathtub with rim/water/tap, toilet, vanity with two
  fronts, stone top, basin and tap, framed mirror, towel rail/towel, bath mat.
- **Utility/laundry:** stacked washer and dryer, utility sink cabinet with wall
  shelf and baskets, tall storage cabinet.
- **Bedroom:** two single beds with headboards, pillows and foot runners (kept
  inside the bedroom bounds and re-used as the pilot's two bed places),
  nightstand with lamp, dresser with mirror and plant, wardrobe, rug, framed
  art over the beds.
- **Gallery:** runner rug, slim console with plant/books, framed picture.
- **Public entry/landings/stair (ground-floor entry hall plus every upper
  landing):** entry runner, coat bench with cushion and brass hooks, a bank of
  eight mailboxes with brass slots, framed notice board, console with plant,
  books and mirror; upper-landing console/plant/art; wooden wall handrails on
  both sides of each stair flight and landing art beside the rear window.
  Furniture is kept off the 1.2 m routes checked by `CityBuildingWalk`.

**Entrance door audit and fix.** Before this change the approved exterior
already had exactly one interactive entrance leaf (`residential_entrance`,
centered on `x = 7.2` in the 1.9 m opening, 1.10 m slab). `building.json`,
`building.stream` and the OpenGEX shell contained one `residential_entrance`
record and one oak/brass animated node pair; door opening count, leaf count and
unique leaf ids all agreed at **41** (1 centered street leaf, 8 apartment entry
leaves on the core walls, 32 internal apartment doors). The "two extra doors"
reported in review were not extra `DoorLeaf` records or lifecycle/export
duplicates: `walkup_entry_leaf()` added two static full-height opaque
`smoked_glass` panels as sidelights, which read as two dark door leaves beside
the real leaf. The entrance assembly now uses framed **clear glazing**: pine
mullions, sill, mid-rail and head around each sidelight plus a glazed transom
over the oak leaf. The single centered oak leaf remains the only interactive,
animated door at the entrance, and the street-door runtime logic is untouched.

**Verification (2026-12-24).** A separate package was exported with Blender
4.5.10 LTS to `build/walkup-interior-20261224` (seed 17, four-storey masonry
walk-up; the approved exterior package at
`build/approved-warm-sandstone-pine-20261224/walkup` was not modified). Metadata
checks confirm the same 41 leaves, one `residential_entrance` record, one
`owner="shell"` leaf, 12 chunks with finite AABBs, the approved roof/walls/rooms
metadata unchanged, and existing material maps. `CityBuildingLayoutTest` passes
76 tests, including new checks for the single centered entrance leaf, clear
glazed sidelights, room-by-room furnishing, bed placement, wall/window/door
clearance and route clearance, plus a guard that concrete walk-ups,
mixed-use, market and library buildings are not furnished. The native
`CityBuildingWalk` harness reports `routes=9 samples=24336 balconies=0
rear_escape=0 waits=516 loaded=168 released=167 peak_chunks=8
exterior_chunks=1` on a diagnostic copy without the known pre-existing
`outside` planter conflict; the unmodified package still reports that same
`outside: obstructed sweep at 13.000000,-2.000000,0.000000`, which predates
this work.

Eleven real GEFS Viewer frames were self-captured through the D3D12
`GEFS_SCREENSHOT_PATH` gate after driving the player into the building, with
the foot at level 0 for ground-floor rooms or level 1 for upper-floor views:
`build/walkup-interior-20261224-viewer/viewer-interior-{entrance,entry-mailboxes,
entry-console,mailbox-close,living,kitchen-dining,bath,bedroom,bedroom-dresser,
upper-landing,upper-living}.png`. Qwen vision review (`qwen-ground-analysis.md`,
`qwen-upper-analysis.md`) confirms these are genuine Viewer captures with chrome
and scene graph, identifies one centered door assembly with fixed glazed
sidelights/transom and one open oak leaf, describes each furnished room as
legible and uncluttered, and reports no visible black/missing geometry,
z-fighting, clipping or UI overlap. Pixel review cannot verify collision,
walk routes or levels 2–3 (layout, export and the headless walk cover all four
floors; only level 0 and level 1 were captured separately). The Viewer's
level-indexed residency can show the clear color when looking down the open
stair shaft from level 1 because the lower floor slab is unloaded; that is
runtime chunk residency, not missing interior geometry and does not affect
the captured interior views.

**Final merged acceptance (2026-12-25).** With no source logic changed (all
fixes already present in `layout.py`, `walkup_interior.py` and the export
code), a single merged package was exported with Blender 4.5.10 LTS to
`build/walkup-final-merged-20261225/walkup` (seed 17, four-storey masonry
walk-up). The approved exterior package
`build/approved-warm-sandstone-pine-20261224/walkup`, interior package
`build/walkup-interior-20261224` and collision-fix package
`build/walkup-structural-collision-fix-20261224` were only read and remain
untouched. Its 132 `city_*.png` maps are links into the shared material cache
(`map-link-check.log`), not copies. Package verification reports 12 chunks
with finite AABBs (`package-verification.json`). SHA-256 comparison
(`package-diff.log`) shows the merged package differs from the approved
exterior package in 8 files (interior furniture, door fix and planter fix all
present), from the interior package in only `building.blend` and `shell.ogex`
(the latter carries the planter collision fix), and from the collision-fix
package in only `building.blend`.

Focused checks: `py_compile` passes; `CityBuildingLayoutTest` passes
(`Ran 77 tests, OK`, `layout-tests.log`); `CityBuildingWalk.exe` on the merged
package exits 0 with all 10 routes in `walks.txt` including `outside`
(`routes=10 samples=24471 balconies=0 rear_escape=0 waits=543 loaded=166
released=165 peak_chunks=8 exterior_chunks=1`, `citybuildingwalk.log`).
Viewer evidence was captured from this package through the in-app D3D12
framebuffer readback gate (`GEFS_SCREENSHOT_PATH`/`GEFS_SCREENSHOT_WAIT_FOR`,
no `PrintWindow`): exterior S1–S4, both S5 rear views, and interior
entrance/living/bedroom plus dedicated lobby views (mailbox bank and entry
console). Qwen vision review (`qwen-exterior-s1-s5-analysis.md`,
`qwen-interior-analysis.md`, `qwen-interior-lobby-analysis.md`) confirms real
Viewer frames with UI chrome: the approved facade, shallow hip roof, street
props (including the relocated planter with a clear walking band), closed
rear/left elevations, grounded non-intersecting living and bedroom furniture,
and a lobby with wall-mounted mailboxes and console accepted with no missing
textures, holes, z-fighting, clipping or UI overlap. The entrance frame is a
street-side view through the door, so lobby furniture evidence is the
dedicated mailbox/console frames; pixel review cannot verify collision,
routes, streaming or upper-storey interiors. Evidence, hashes and commands are
recorded in `build/walkup-final-merged-20261225/acceptance-summary.json` and
`SHA256SUMS.txt`.

### Window guard audit and fix (2026-12-25)

**Withdrawn evidence.** The earlier "Window guard audit and fix" pass and its
`build/walkup-balcony-rail-20261225` package/Qwen verdict are **no longer
accepted evidence** for the French/Juliet guards. Human review of the front
elevation close-up found no readable railing; the Qwen review had accepted
faint pixel lines over the glazing as visible guards. The 0.012 m bars in that
package are superseded by the fix below.

**Independent audit of the earlier package.** The guard geometry in
`_walkup_french_guards` had the correct coordinates (outboard of the exterior
wall face at y = -0.27..-0.245, 0.95 m tall from the sill top, 0.12 m
projection, all four front windows on floors 2-4, none on the ground floor or
central stair strip). All 168 boxes were in `building.chunks["shell"]`; the
shell chunk is never visibility-culled (`Visibility.owners` returns `()` for
`shell`), `shell.ogex` contained every guard box, `building.json` listed the
shell chunk with a finite AABB, and the Viewer camera could see the exterior
front face. The railing was therefore not missing, occluded, culled or
unexported: it rendered but was visually imperceptible. Root causes: (a)
0.012 m bars and 0.025 m rails are sub-pixel at the Viewer capture scales
(0.13 px at the 32 m S2 camera, 0.5 px at the old 9 m close-up); (b) the
rendered `pine_metal` (~RGB 50,66,63) is nearly identical to the dark
`smoked_glass` behind it (~RGB 45,50,51), so antialiased hairlines vanish;
(c) the guard was a free-floating front panel 0.085 m in front of the window
frame with no side returns or wall brackets, so from straight on it had no
readable depth or silhouette except at the window edges.

**Original-match revision (2026-12-25, supersedes the 0.026 m square fix).**
The 0.026 m square bars/rails and wall brackets in
`build/walkup-rail-visible-20261225` made the guard read as a thick boxed
frame, unlike approved concept A's thin dark-pine vertical-bar Juliet guards.
`_walkup_french_guards` now follows concept A and the style card exactly:
upper-floor front windows only, 0.95 m high, 0.12 m outer projection, bottom
rail resting on the sill; vertical bars are 0.012 m square sections at
0.11 m centres (1.25 m window divided into 11 spans / 12 bars, ~0.114 m
centres); top and bottom rails are slim 0.018 m members with no thick square
frame; only two 0.012 m thin terminal side returns per rail tie back to the
wall face, with no intermediate wall brackets and no balcony slab. A 0.012 m
thin full-height side blade behind the front bar plane at each window end
completes the 0.12 m shallow projecting Juliet cage, so the guard reads as a
projecting structure from 3/4 views without a platform slab. The guard
uses the existing darker pine/charcoal `roof_seam` finish so the thin
sections read against the smoked glass in the real Viewer without inflating
their size. The style card M4 entry records the same values. The regression
test `test_masonry_walkup_upper_front_windows_have_approved_french_guards`
checks the 0.012 m bar sections, <=0.019 m rails, two thin side returns per
rail (no brackets), two thin full-height side blades, and the same
height/projection/spacing/clearance rules.

**Verification.** `py_compile` passes and the full layout suite passes
(`Ran 80 tests, OK`, `layout-tests.log`). A new independent package was
exported with Blender 4.5.10 LTS (seed 17, four-storey masonry walk-up) to
`build/walkup-rail-original-match-20261225/walkup`; approved/interior/
collision/final/earlier rail packages were only read and remain untouched.
Package verification reports `ok=True`, 12 chunks and finite AABBs.
`CityBuildingWalk.exe` exits 0 with all 10 routes including `outside`
(`routes=10 samples=24471 balconies=0 rear_escape=0 waits=732 loaded=160
released=159 peak_chunks=8 exterior_chunks=1`).

Real Viewer D3D12 framebuffer readback captures were taken from the new
package, including the 4 m front-elevation close-ups (camera 3.3,-4.0,5.6
target 3.3,0,5.6 and 10.8,-4.0,8.3 target 10.8,0,8.3) and the 3/4 close-up.
Direct human inspection against `concept-A-warm-sandstone-pine.png` confirms
thin dark vertical bars with slim top/bottom rails on all four upper front
windows of floors 2-4, none on the ground floor or central stair strip, no
thick frame, no wall brackets and no balcony slab; the 3/4 close-up shows
the shallow projecting side depth of the Juliet cage, and the bars remain
readable in the close frames. Evidence, logs and hashes are stored in
`build/walkup-rail-original-match-20261225/acceptance-summary.json`; the
superseded thick-section evidence remains under
`build/walkup-rail-visible-20261225` for traceability.

**Ground-floor basalt plinth continuity (2026-12-25).** Direct inspection of
the Viewer entrance/street frames showed the approved dark basalt plinth
broken into isolated panels: the old opening-aware band cut out the whole
plinth under each ground-floor window and stopped at the wall corners, so
brick showed below the windows and at the corners. The fixed-height 1.05 m
band also conflicted with the 0.90 m ground-floor window openings. The
walk-up facade now builds one continuous perimeter plinth in
`_walkup_continuous_plinth`: height 0.82 m (top tucked under the ground-floor
limestone sill slab, flush on the z = 0 sidewalk top, below the 0.90 m window
openings), 0.04 m projection, wrapping the full front, both sides and rear
and around the outer corners as five `plinth` segments (front split only at
the entrance opening edges a/b, two sides, one rear). The entrance door frame
divides the band cleanly with no gap, no step and no sidewalk penetration;
the 2.2 m sidewalk band and `outside` route remain clear (1.81 m from the
plinth face to the route line). Facade relief is now 21 opening-aware
segments (5 plinth, 12 belt course, 4 cornice). A new regression test
`test_masonry_walkup_basalt_plinth_is_continuous_front_and_sides` checks the
uniform base height, continuous coverage under all four ground-floor front
windows, exact termination at the entrance frame edges, full-depth side and
rear bands meeting at the corners, clear outside route, and no opening
overlap via `assert_facade_relief_clear`. Real Viewer D3D12 readback frames
`viewer-match-plinth-front-close.png`, `viewer-match-plinth-entry-close.png`,
`viewer-match-plinth-side-corner.png` and `viewer-match-S1-street.png` in
`build/walkup-rail-original-match-20261225` confirm the continuous dark band
under the windows, its clean split at the door frame and its wrap around the
side corner; the full suite passes (`Ran 80 tests, OK`), package verification
reports `ok=True` with 12 chunks and `CityBuildingWalk` exits 0 with all 10
routes (`routes=10 samples=24471 balconies=0 rear_escape=0 waits=732
loaded=160 released=159 peak_chunks=8 exterior_chunks=1`). Evidence, logs and
hashes are in the same task directory's `acceptance-summary.json`.

**Window casement proportion and overall front-elevation audit (2026-12-25).**
The approved walk-up window openings were audited against concept A and the
style card and are exactly 1.25 m wide x 1.65 m high (ratio 1:1.32) on all four
stories, sill 0.90 m and head 2.55 m, at the four fixed front centres
1.60/5.05/9.10/12.55 m (pair spacing 3.45/4.05/3.45 m; the fixed centres put
the window-pair axis at 7.075 m while the entrance axis is 7.20 m, a 0.125 m
offset retained because both values are style-card hard constraints). The
walk-up `window_trim` had an extra 0.04 m horizontal crossbar at 56% height
that split the casements into four panes, unlike concept A's two tall panes.
That crossbar is removed: the frame is now the style-card 0.05 m dark-pine
perimeter, the 0.04 m mullion sits at the window centre, and the full-height
smoked glass is unclipped behind the frame (the wall grid may split the
ground-floor glass at the 2.50 m door head, but the pieces abut with no gap).
A new regression test `test_masonry_walkup_windows_are_tall_portrait_casements`
checks the 1.25x1.65 opening ratio, sill/head, full glass coverage, frame
width, centred mullion and absence of a crossbar. The overall audit
(`geometry-audit.json` in the task directory) confirms 14.4x15.6 m footprint,
4x3.0 m storeys, eave 12.0 m / ridge 14.24 m / 16.02-degree roof with 0.45 m
overhang, 0.55x1.85 m central blind slit centred at x = 7.20 m on floors 2-4,
guards on all four front windows of floors 2-4 only (168 `roof_seam` boxes,
0.12 m projection), the continuous 0.82 m basalt plinth (5 segments, 21
facade-relief segments total), and the unchanged 10 walk routes. Real Viewer
D3D12 readback at 4 m (`viewer-match-window-front-close.png`, camera
3.3,-4.0,4.725 targeting the floor-2 window centre) measures the rendered
frame at 112 px wide x 148 px tall = 1.321 ratio at 89.6 px/m, confirming the
portrait 1.25x1.65 casement without a crossbar; the ground-floor
`viewer-match-window-ground-close.png` shows the same tall casements, sill,
continuous plinth and no guard. `CityBuildingWalk` exits 0 with all 10 routes
(`routes=10 samples=24471 balconies=0 rear_escape=0 waits=732 loaded=160
released=159 peak_chunks=8 exterior_chunks=1`), so the exterior-only changes
do not intersect interior openings or routes.

**K-41 programmatic vegetation integration (2026-12-25).** The approved
masonry walk-up now replaces the revolved placeholder street tree and planter
foliage box with two K-41 programmatic species: `broadleaf-young` (street tree
at `3.60, -1.10, 0.02`, scale 0.40) and `shrub-rounded` (on the basalt
planter soil at `13.525, -0.75, 0.47`, scale 0.29). The K-41 generated assets
are copied read-only from K-41 worktree `1dafc813` into this repository's
`Asset/Vegetation/` (`Materials/leaf-atlas.png`,
`ProceduralCatalog/broadleaf-young/broadleaf-young_scene.ogex` with manifest,
`ProceduralCatalog/shrub-rounded/shrub-rounded_scene.ogex` with manifest); the
exporter reads the generated LOD0 OGEX and atlas directly through
`scripts/city_building/vegetation.py` (`load_species`, `species_bounds`,
`city_material_name`, `placement_geometry`, `VegetationPlacement`). No
generator code was duplicated into the exporter.

The K-41 runtime `VegetationCatalog`/`VegetationSceneLoader`/streaming
placement API is not present in this branch (it depends on a newer K-41
renderer/RHI baseline and GPU-instancing/streaming code), so it is not linked
or copied here. The existing city runtime already parses multi-mesh OGEX with
material indexes and skips decorative `node_finish_*` nodes for collision; the
exporter therefore emits the vegetation as `finish_shell_vegetation_bark` and
`finish_shell_vegetation_leaf` geometry (no collision extension, no
collision proxy), with new `vegetation_bark`/`vegetation_leaf` materials whose
maps are packaged as `city_vegetation_{bark,leaf}_{base,normal,mra}.png`.
`vegetation_leaf` carries the K-41 alpha-cutout atlas unchanged; `pbr.frag.hlsl`
cuts out texels below 0.10 alpha (preserving glass' 0.18-0.30 blending alpha)
and flips the shading normal toward the viewer for two-sided leaf cards. The
planter keeps its approved position and outside-route clearance, and the soil
top/basalt box remain grounded in the colliding shell.

Verification package `build/walkup-k41-vegetation-20261225/walkup`:
`py_compile` passes; `CityBuildingLayoutTest` reports `Ran 78 tests, OK`
(including updated planter/shrub grounding and outside-sweep assertions plus
K-41 asset/material checks); `verify_package.py` reports 12 chunks, finite
AABBs and `ok=true`; `CityBuildingWalk.exe` exits 0 with all 10 routes
including `outside` (`routes=10 samples=24471 balconies=0 rear_escape=0
waits=551 loaded=165 released=164 peak_chunks=8 exterior_chunks=1`). Viewer
`pbr.frag.cso` was rebuilt with the cutout shader and real D3D12 in-app
framebuffer readback frames were captured for S1/S2/S3/S5 and tree/planter
close-ups (`viewer-veg-tree-closeup.png`, `viewer-veg-planter-closeup.png`).
Direct inspection and a Qwen `qwen4-max` review
(`qwen-vegetation-analysis.md`) confirm genuine Viewer frames with a clearly
visible brown-trunked broadleaf tree with discrete leaf-card canopy and a
grounded rounded shrub inside the planter, clean alpha-cutout silhouettes, no
black/missing-texture/opaque-card artifacts, no floating, and the sidewalk
curb walking band unobstructed. Evidence and hashes are collected in
`build/walkup-k41-vegetation-20261225/acceptance-summary.json`. This is a
local worktree verification, not a committed revision or CircleCI result;
other building types and non-vegetation geometry are unchanged.

### Brick-family material parameterization (2026-12-25)

`brick`, `masonry` and `warm_brick` previously generated separate 512 px
base/normal/MRA files even though all three read the same `redbricks2b`
source maps. They now form one parameterized brick family in
`scripts/city_building/appearance.py`:

- **Shared structure maps.** One luminance/structure map
  (`brick_family_structure.png`, luminance with source alpha preserved), one
  tangent normal (`brick_family_normal.png`) and one packed MRA
  (`brick_family_mra.png`) are written once into the shared material cache
  (`<shared-root>/procedural/`). Every family member links
  `city_<material>_{normal,mra}.png` to those two shared backings, so there is
  one 512 normal and one 512 MRA file for the whole family and no per-material
  duplicates.
- **Per-variant recipes.** `BRICK_FAMILY` maps material names to
  `BRICK_RECIPES` entries carrying `color`, `contrast`/`contrast_range`,
  `mortar` (luminance threshold, blend strength, color) and `wear` (seeded
  low-frequency strength and scale). `brick` and `masonry` share the neutral
  `red_brick` recipe, which keeps the source base map byte-for-byte. The
  approved `warm_brick` recipe recolors the shared structure map toward
  `COLORS["warm_brick"]` (`#C4A47D`) with lowered contrast, pale mortar and
  light wear; `grey_brick` (`COLORS["grey_brick"]`, neutral cool grey) is the
  darker testable third variant. `brick_recipe(name)` returns a recipe or
  `None`; `_apply_brick_recipe(structure, recipe)` is the pure recolor helper.
- **Per-recipe base backing.** Each recipe writes one shared base
  (`brick_<recipe>_base.png`); `brick`/`masonry` link to the same red backing
  while warm and grey variants each get their own, so recipes cannot mix.
  Package map filenames stay `city_<material>_{base,normal,mra}.png`, linked
  by `link_shared_file()` (hard link or symlink), preserving existing
  consumers.
- **API compatibility.** `COLORS`, `SURFACES`, `SOURCE_MAPS`,
  `texture_repeats()`, `write_maps(out, name, read_asset, shared_root=...)`
  and `_tint_asset_map()` keep their signatures and behavior for non-family
  materials. `grey_brick` is additive in `COLORS`/`SURFACES`/`SOURCE_MAPS`
  with the same 2.05 m repeat and `asset` surface type as other bricks.
- **Downstream GEFS metadata/runtime implications.** `building.json` schema is
  unchanged (`material_uv_repeat_m` still records per-material repeats, and
  brick-family members share 2.05 m). The recipe is baked into each
  material's base color map, so the runtime needs no shader, material-binding
  or texture-name change: `city_<material>_base.png` still carries final
  color/alpha and `city_<material>_{normal,mra}.png` still carry the shared
  normal/MRA. Adding a variant only requires a new material name and recipe;
  it adds one base PNG plus package links, not new normal/MRA copies. Shared
  cache backings are immutable per revision (different recipe bytes produce
  new shared files on first write), so old packages and worktrees retain
  their previous maps.
- **Focused tests.** `CityBuildingLayoutTest` covers shared structure/normal/
  MRA backing across `brick`/`masonry`/`warm_brick`/`grey_brick` and two
  written packages (same shared files, 6 shared PNGs total, deterministic
  bytes, red base shared by brick/masonry, warm/grey bases distinct) and
  recipe color ordering, contrast, mortar and wear parameterization without
  color mixing.
- **Verification (2026-12-25, local worktree).** `py_compile` passes; layout
  suite `Ran 82 tests ... OK`. A fresh masonry walk-up package (seed 17,
  four storeys) was exported to `build/brick-family-20261225/walkup`
  without touching accepted packages: 12 brick-family package maps link to
  six shared backings (all 4 members share `brick_family_normal/mra.png`,
  `brick`+`masonry` share `brick_red_brick_base.png`, warm/grey have distinct
  bases). Shared SHA-256: structure
  `9E56381BC9D3D52B618FF4DE7817F0A1F852C454B06F969E856451D9F006B6DC`,
  normal `39132EF569D7378A83CFBEF2EF23895C86897210830E47D6797D262423DDD7D1`,
  MRA `325A6B49743F1FDD3029A02F9A5EDA8227F488753B029AE9A98554BE336C9573`,
  red base `67EB76A4C4863FD8778F43D3403DBE4E8377CF7E19BF009B21D40516E80BCE4D`,
  warm base `6374247F43487682F0F436C0AA4D457ED118AFDA67BD4CCCCA39BCE6F9721F66`,
  grey base `C2C643B497C8FE08B55893CDCF57F810BDBC23E64ACB62AB98A086D4DE56BF26`.
  `verify_package.py` reports `ok=true`, 12 chunks; `CityBuildingWalk.exe`
  exits 0 with 10 routes (`routes=10 samples=24471 balconies=0 rear_escape=0
  waits=528 loaded=168 released=167 peak_chunks=8 exterior_chunks=1`).
  A real D3D12 Viewer framebuffer capture
  (`build/brick-family-20261225/viewer/viewer-brick-family-front.png`,
  SHA-256 `AE19C5A096A2B8971DC8FC92C14CCE43B28DAE79DA6B84474E9F1FB4099E8C47`)
  shows the warm-brick facade with readable brick courses/mortar, windows,
  roof, pines, planter/shrub and sidewalk at 60.0 FPS with the Viewer chrome;
  direct inspection found no missing textures, holes, z-fighting or UI
  overlap. Qwen vision API was not invoked because no API key was configured
  in this session (`detect_api_key_type` reported `not-set`).

## Future TODO: structural transition performance

- **Shared package maps and route smoke verified (2026-12-24).** All 78
  `city_*.png` names in `build/transition-perf/mixed` and `walkup` now refer
  to one shared backing file per map under
  `D:\GameEngineFromScratch.worktrees\_shared-assets\city-materials`; the 66
  missing cache entries were created by hard link, not copy. The importer
  reran without `--overwrite`, the default `appearance.write_maps()` cache
  path and focused same-file test passed, and fresh Viewer cold/warm routes
  for both layouts reached the first upper landing with the linked maps.
  Landing-event data (not cold-OS-cache measurements):

  | Layout / ascent | Scene revision / serial | Frame gap (ms) | Scene resources (ms) | Material upload (ms) |
  | --- | ---: | ---: | ---: | ---: |
  | Mixed cold | 4 / 1566 | 30.6063 | 14.9919 | 0 |
  | Mixed warm | 9 / 4442 | 32.1984 | 16.8153 | 0 |
  | Walk-up cold | 4 / 1265 | 34.7685 | 13.6968 | 0 |
  | Walk-up warm | 9 / 3534 | 41.75 | 14.8722 | 0 |

  Route controls and full Viewer logs are retained as
  `build/transition-perf/{mixed,walkup}-sharedcache-20261224-{control.log,route.stdout.log,route.stderr.log}`.
  This adds one pair per layout only; it does not establish stable medians or
  justify changing residency/prefetch policy.

- **Stage timings captured.** On 2026-12-21, one cold/warm pair per layout
  was run in the Windows Debug Viewer with the current closed-door PBR
  fixtures and prefetch disabled. Each route opened the street entrance,
  reached the first upper landing (z=3), returned outside, and repeated in the
  same process. These are paired samples, not a repeatability study. The
  following correlated rows are the frames at the first upper landing:

  | Route frame (scene revision / serial) | Frame gap | Structural attach | Render-scene build | Scene resources | Scene setup | Lighting setup | Material upload | Draw record | Submit | Present | Fence wait |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Mixed cold (4 / 1594) | 30.26 | 0.00 | 16.74 | 14.94 | 1.97 | 0.08 | 0.00 | 39.08 | 0.33 | 0.38 | 1.70 |
  | Mixed warm (9 / 4477) | 38.72 | 0.00 | 17.88 | 16.36 | 2.09 | 0.08 | 0.00 | 60.23 | 0.36 | 0.95 | 6.64 |
  | Walk-up cold (4 / 1299) | 29.10 | 0.00 | 14.37 | 12.11 | 1.64 | 0.08 | 0.00 | 33.57 | 0.34 | 0.36 | 1.50 |
  | Walk-up warm (9 / 3589) | 30.60 | 0.00 | 15.76 | 13.44 | 1.78 | 0.08 | 0.00 | 55.10 | 0.32 | 0.72 | 6.45 |

  At cold street-door entry (scene revision 2), material upload was 42.84 ms
  of 65.19 ms in scene-resource updates for mixed-use, and 36.24 ms of
  62.63 ms for walk-up; render-scene build was 158.46 ms and 144.82 ms,
  respectively. On the corresponding warm ascent, material upload was 0 ms
  for mixed-use and 9.86 ms for walk-up. The landing rows themselves show no
  material upload. Although texture work is most of the resource stage on
  the cold entry frame, scene-build time is substantially larger; texture
  reuse or off-critical-path preparation was therefore not tested.
  Raw correlated Viewer logs and route controls are retained locally under
  `build/transition-perf/`.

- **Repeat for variance before changing policy.** These single pairs complete
  the initial cold/warm comparison but do not establish stable medians. If
  repeated routes show material creation dominating the peak frame, test
  texture reuse or off-critical-path preparation before changing floor,
  stair or door residency.
- Keep prefetch off by default until repeated paired routes in both
  layouts show the earlier detail with no peak-frame regression and
  bounded extra geometry upload.
