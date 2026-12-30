"""Layout rules for the city building grammars."""

from collections import defaultdict
import math
import random

from .geometry import Box, DoorLeaf, PolygonMesh, Revolved
from .vegetation import VegetationPlacement
from .elevator import passenger_lift_boxes, plan_passenger_lift


PROFILES = {
    "masonry": dict(bay=2.4, height=3.0, wall=.30, slab=.24,
                    era="prewar street building", decking="timber",
                    system="load-bearing masonry with timber floor construction",
                    facade="brick", structure="masonry", window=1.25, sill=.95,
                    balcony_depth=1.18, balcony_width=2.35, sill_projection=.14,
                    shop_width=2.50, shop_height=2.45),
    "concrete": dict(bay=2.6, height=3.2, wall=.20, slab=.28,
                     era="postwar infill building", decking="concrete",
                     system="reinforced-concrete frame with non-load-bearing infill",
                     facade="infill", structure="concrete", window=1.65, sill=.75,
                     balcony_depth=1.48, balcony_width=2.80, sill_projection=.09,
                     shop_width=3.10, shop_height=2.65),
}
DEPTH = 15.6
STAIR_START, STAIR_END = 8.0, 13.6
CORE_FRONT = 6.5
CORE_WIDTH = 3.5
CORE_ENTRY_Y = 7.15
LIBRARY_READING_ENTRY_Y = 4.2
LIBRARY_QUIET_FRONT = 3.45
LIBRARY_WING_DIVISION = 10.4
BEDROOM_START = 11.0
MAX_UPPER_COMMON_SHARE = .17
ESCAPE_START = DEPTH + 1.25
ESCAPE_RUN = 2.8
ESCAPE_END = ESCAPE_START + ESCAPE_RUN + 1.3
PUBLIC_HALL_TYPES = ("market-hall", "library-hall")
SCHOOL_TYPE = "school"
FACADE_STYLES = (
    dict(pier_width=.30, pier_proj=.08, belt_height=.12, belt_proj=.05,
         plinth_height=.14, plinth_proj=.050, cornice_height=.16,
         cornice_proj=.14, pilaster_width=.20, pilaster_proj=.06,
         pilaster_stride=1, header_height=.10, header_overhang=.11,
         header_proj=.045, keystone_every=2),
    dict(pier_width=.33, pier_proj=.10, belt_height=.13, belt_proj=.06,
         plinth_height=.17, plinth_proj=.060, cornice_height=.18,
         cornice_proj=.16, pilaster_width=.22, pilaster_proj=.07,
         pilaster_stride=2, header_height=.12, header_overhang=.13,
         header_proj=.055, keystone_every=1),
    dict(pier_width=.28, pier_proj=.09, belt_height=.10, belt_proj=.07,
         plinth_height=.15, plinth_proj=.045, cornice_height=.14,
         cornice_proj=.18, pilaster_width=.24, pilaster_proj=.08,
         pilaster_stride=1, header_height=.09, header_overhang=.10,
         header_proj=.040, keystone_every=3),
)
WARM_SANDSTONE_FACADE = dict(
    plinth_height=.82, plinth_proj=.04, first_belt_height=.14,
    first_belt_proj=.05, upper_belt_height=.09, upper_belt_proj=.03,
    cornice_height=.27, cornice_proj=.28,
)


def _facade_free_intervals(span, covers):
    pieces = [tuple(sorted(span))]
    for cover in covers:
        a, b = sorted(cover)
        pieces = [part for lo, hi in pieces for part in (
            ((lo, hi),) if b <= lo or a >= hi else
            (((lo, a),) if a > lo else ()) + (((b, hi),) if b < hi else ()))]
    return [(lo, hi) for lo, hi in pieces if hi - lo > 1e-4]


def _mesh_quads(quads, material):
    vertices, polygons = [], []
    for quad in quads:
        start = len(vertices)
        vertices.extend(tuple(vertex) for vertex in quad)
        polygons.append(tuple(range(start, start + 4)))
    return PolygonMesh(tuple(vertices), tuple(polygons), material)


def generate_building(*, building_type="mixed-use", profile=None, floors=None, seed=1,
                      lot_width=None, exhaust="sidewall", street_doors="open",
                      library_form="wing", library_width=None, market_form="legacy", market_trades=None,
                      shop_trades=None):
    """Return a fresh layout with chunk geometry and door descriptors in metres."""
    if building_type not in ("mixed-use", "walkup", *PUBLIC_HALL_TYPES, SCHOOL_TYPE):
        raise ValueError(f"unknown building type: {building_type}")
    if profile is None:
        profile = ("concrete" if building_type in ("library-hall", SCHOOL_TYPE) or
                   building_type == "market-hall" and market_form == "linear" else "masonry")
    if profile not in PROFILES:
        raise ValueError(f"unknown building profile: {profile}")
    two_floor_types = (*PUBLIC_HALL_TYPES, SCHOOL_TYPE)
    if floors is None:
        floors = 2 if building_type in two_floor_types else 4 if building_type == "walkup" else 5
    valid_floors = (2,) if building_type in two_floor_types else range(4, 7)
    if not isinstance(floors, int) or floors not in valid_floors:
        requirement = (f"{building_type} buildings require exactly 2 floors" if
                       building_type in two_floor_types else "floors must be an integer from 4 to 6")
        raise ValueError(requirement)
    if exhaust not in ("sidewall", "roof-shafts"):
        raise ValueError(f"unknown exhaust route: {exhaust}")
    if street_doors not in ("open", "closed"):
        raise ValueError(f"unknown street door pose: {street_doors}")
    if building_type in two_floor_types and exhaust != "sidewall":
        raise ValueError(f"roof-shafts exhaust is not implemented for {building_type} buildings")
    if building_type == "walkup":
        if floors != 4:
            raise ValueError("walkup buildings require exactly 4 floors")
        if exhaust == "roof-shafts":
            raise ValueError("roof-shafts exhaust is not implemented for walkup buildings")
    if library_form not in ("wing", "compact", "auto"):
        raise ValueError(f"unknown library form: {library_form}")
    if building_type != "library-hall" and library_form != "wing":
        raise ValueError("library form is only supported for library-hall buildings")
    if market_form not in ("legacy", "linear"):
        raise ValueError(f"unknown market form: {market_form}")
    if building_type != "market-hall" and market_form != "legacy":
        raise ValueError("market form is only supported for market-hall buildings")
    if market_trades is not None:
        from .market_stall import LINEAR_MARKET_TRADES
        if building_type != "market-hall" or market_form != "linear":
            raise ValueError("market trades are only supported for the linear market")
        if (not isinstance(market_trades, (tuple, list)) or len(market_trades) != 4 or
                any(trade not in LINEAR_MARKET_TRADES for trade in market_trades)):
            raise ValueError("linear market needs four supported dry-trade selections")
    if shop_trades is not None:
        from .market_stall import LINEAR_MARKET_TRADES
        if building_type != "mixed-use":
            raise ValueError("shop trades are only supported for mixed-use buildings")
        if (not isinstance(shop_trades, (tuple, list)) or len(shop_trades) != 2 or
                any(trade not in LINEAR_MARKET_TRADES for trade in shop_trades)):
            raise ValueError("mixed-use shops need two supported dry-trade selections")
    if library_width is not None:
        if building_type != "library-hall":
            raise ValueError("library width is only supported for library-hall buildings")
        if not math.isfinite(library_width) or not 14.4 <= library_width <= 28.8:
            raise ValueError("library width must be between 14.4 and 28.8 m")
    if library_form == "auto":
        if lot_width is not None and not math.isfinite(lot_width):
            raise ValueError(f"{profile} requires at least 14.40 m of frontage")
        variants = [round(14.4 + 1.2 * step, 1) for step in range(13)]
        if lot_width is not None:
            variants = [value for value in variants if value <= lot_width]
        if not variants:
            raise ValueError(f"{profile} requires at least 14.40 m of frontage")
        rng = random.Random(seed)
        library_form = rng.choice(("wing", "compact"))
        if library_width is None:
            library_width = rng.choice(variants)
    width = (21.6 if library_form == "wing" else 14.4) if building_type == "library-hall" else (
        6 * PROFILES[profile]["bay"])
    if library_width is not None:
        width = library_width
    if building_type == "market-hall" and market_form == "linear":
        width = 18.0
    if building_type == SCHOOL_TYPE:
        if width != 30.0:
            width = 30.0
        if profile != "concrete":
            raise ValueError("school prototype is frozen to the concrete profile; "
                             "masonry is not implemented")
        if exhaust != "sidewall":
            raise ValueError("roof-shafts exhaust is not implemented for school buildings")
    if lot_width is not None and (not math.isfinite(lot_width) or lot_width < width):
        raise ValueError(f"{profile} requires at least {width:.2f} m of frontage")
    if building_type == SCHOOL_TYPE:
        from .school import SchoolBuilding
        building = SchoolBuilding(floors, profile, width, seed, street_doors)
    elif building_type == "library-hall":
        from .library import LibraryBuilding
        building = LibraryBuilding(floors, profile, width, seed, street_doors, library_form)
    elif building_type == "market-hall" and market_form == "linear":
        from .market import LinearMarketBuilding
        building = LinearMarketBuilding(floors, profile, width, seed, street_doors, market_trades)
    else:
        building = Building(floors, profile, width, seed, exhaust == "roof-shafts", street_doors,
                            building_type)
    if shop_trades is not None:
        building.shop_trades = tuple(shop_trades)
        building.stalls = []
    building.make()
    return building


class Building:
    def __init__(self, floors, profile, width, seed, shafts=False, street_doors="open",
                 building_type="mixed-use", passenger_lift=False):
        self.floors = floors
        self.building_type = building_type
        self.public_hall = building_type in PUBLIC_HALL_TYPES
        self.profile = profile
        self.rules = PROFILES[profile].copy()
        self.w = width
        self.c = width / 2
        self.h = self.rules["height"]
        self.t = self.rules["wall"]
        self.core_left = self.c - CORE_WIDTH / 2
        core_extension = .6 if passenger_lift and floors >= 6 else 0
        self.core_right = self.c + CORE_WIDTH / 2 + core_extension
        self.left, self.right = self.core_right - 1.8, self.core_right
        self.stair_x = (self.left + self.right) / 2
        self.seed = seed
        self.chunks = defaultdict(list)
        self.finishes = defaultdict(list)
        self.deck_panels = defaultdict(list)
        self.walls = []
        self.rooms = []
        self.routes = []
        self.stairs = []
        self.vegetation = []
        self.balconies = []
        self.vents = []
        self.street_entries = []
        self.leaves = []
        self.street_doors = street_doors
        self.shafts = []
        self.escape = []
        self.facade_relief = []
        self.use_shafts = shafts
        if passenger_lift and building_type != "walkup":
            raise ValueError("passenger lift is only supported for residential walkup pilots")
        self.passenger_lift = plan_passenger_lift(
            floors, self.h, core_left=self.core_left, stair_left=self.left
        ) if passenger_lift else None
        if shafts:
            for unit in range(2):
                x1, x2 = (.42, 1.10) if unit == 0 else (width - 1.10, width - .42)
                for kind, y in (("kitchen", 4.8), ("bath", 8.0)):
                    self.shafts.append(dict(id=f"shaft{unit}_{kind}", unit=unit,
                                            use=kind, xy=(x1, y, x2, y + .55),
                                            rooms=[f"home{i}_{unit}_{kind}" for i in range(1, floors)]))

    def box(self, chunk, low, high, material, slope=0, slope_axis=0):
        if not all(b > a for a, b in zip(low, high)):
            raise ValueError(f"{chunk}: inverted or empty box {low}, {high}")
        self.chunks[chunk].append(Box(low, high, material, slope, slope_axis))

    def wall(self, chunk, name, axis, line, span, z, thickness, material, holes=(),
             swing=1, custom_doors=False):
        """One wall owns both faces and every opening, in building space."""
        self.walls.append(dict(id=name, axis=axis, line=line, span=span, z=z,
                               thickness=thickness, openings=holes, owner=chunk))
        along = sorted({*span, *(p for a, b, _, _, _ in holes for p in (a, b))})
        heights = sorted({z, z + self.h, *(p for _, _, a, b, _ in holes
                                            for p in (z + a, z + b))})
        if along[0] != span[0] or along[-1] != span[1] or heights[0] != z or heights[-1] != z + self.h:
            raise ValueError(f"{name}: opening outside its wall")
        if not custom_doors:
            for index, (a, b, low, high, kind) in enumerate(holes):
                if kind != "door":
                    continue
                # Doors on narrow landings fold back against the wall instead
                # of parking across the circulation path.
                face = line
                if abs(swing) == 2:
                    face += (1 if axis == "x" else -1) * swing / 2 * (thickness / 2 + .03)
                # Overlap the jambs, head and floor so a closed opaque leaf seals the portal.
                seal = .008
                pivot = ((a, face, z + low) if axis == "x" else (face, a, z + low))
                lo, hi = (a - seal, face - .025, z + low - seal), (b + seal, face + .025, z + high + seal)
                if axis == "y":
                    lo, hi = (lo[1], lo[0], lo[2]), (hi[1], hi[0], hi[2])
                grip = b - .028
                grip_low, grip_high = (
                    ((grip - .16, face - .065, z + .98), (grip - .05, face + .065, z + 1.025))
                    if axis == "x" else
                    ((face - .065, grip - .16, z + .98), (face + .065, grip - .05, z + 1.025)))
                finish = "steel" if name.startswith("rear") else "door_wood"
                self.leaves.append(DoorLeaf(f"{name}_door_{index}", chunk, pivot,
                                            turn=swing * math.pi / 2,
                                            parts=(Box(lo, hi, finish),
                                                   Box(grip_low, grip_high, "metal"))))
        for a, b in zip(along, along[1:]):
            for lo, hi in zip(heights, heights[1:]):
                matches = [kind for x, y, bottom, top, kind in holes
                           if x <= a and b <= y and z + bottom <= lo and hi <= z + top]
                if len(matches) > 1:
                    raise ValueError(f"{name}: overlapping openings")
                if matches == ["door"] or matches == ["vent"] or matches == ["opening"]:
                    continue
                if matches:
                    half = .025
                    surface = ("shop_glass" if matches == ["display_window"] else
                               "smoked_glass" if self.building_type == "walkup" and
                               self.profile == "masonry" else "glass")
                else:
                    half = thickness / 2
                    if chunk != "shell" and material in ("masonry", "concrete"):
                        surface = "shop_paint" if z == 0 and self.building_type == "mixed-use" else "partition"
                    else:
                        surface = material
                cross = (line - half, line + half)
                low, high = ((a, cross[0], lo), (b, cross[1], hi)) if axis == "x" else (
                    (cross[0], a, lo), (cross[1], b, hi))
                self.box(chunk, low, high, surface)
                if matches:
                    continue
                sides = (-1, 1)
                if chunk == "shell":
                    sides = (1,) if line == 0 else (-1,)
                floor = int(round(z / self.h))
                finish_chunk = f"floor{floor}"
                for side in sides:
                    def trim(bottom, top, depth, finish):
                        bottom, top = max(lo, z + bottom), min(hi, z + top)
                        if top - bottom < 1e-5:
                            return
                        face = line + side * half
                        near, far = sorted((face - side * .001, face + side * depth))
                        coords = ((a, near, bottom), (b, far, top)) if axis == "x" else (
                            (near, a, bottom), (far, b, top))
                        self.finishes[finish_chunk].append(Box(*coords, finish))

                    public_shop_floor = floor == 0 and self.building_type == "mixed-use"
                    if chunk == "shell":
                        trim(0, self.h, .005, "shop_paint" if public_shop_floor else "partition")
                    trim(.002, .105, .021, "baseboard")
                    if name.startswith(("core", "lobby_front")) and not public_shop_floor:
                        trim(.105, .79, .017, "wainscot")
                        trim(.79, .825, .026, "baseboard")

    def window_trim(self, line, z, holes, outward, axis="x"):
        walkup = self.building_type == "walkup" and self.profile == "masonry"
        trim = "limestone" if walkup else "stone" if self.profile == "masonry" else "concrete"
        frame = "pine_metal" if walkup else "frame" if self.profile == "masonry" else "metal"
        sill_projection = .06 if walkup else self.rules["sill_projection"]
        edge = line + outward * (self.t / 2 + sill_projection)
        sill_y = sorted((line, edge))
        def part(low, high, material):
            if axis == "y":
                low, high = (low[1], low[0], low[2]), (high[1], high[0], high[2])
            self.box("shell", low, high, material)
        for a, b, low, high, kind in holes:
            if kind != "window":
                continue
            part((a - .09, sill_y[0], z + low - .08),
                 (b + .09, sill_y[1], z + low + .015), trim)
            if walkup:
                outer = line + outward * self.t / 2
                frame_depth = sorted((outer - outward * .05, outer + outward * .01))
                for x1, x2 in ((a, a + .05), (b - .05, b)):
                    part((x1, frame_depth[0], z + low),
                         (x2, frame_depth[1], z + high), frame)
                for z1, z2 in ((low, low + .05), (high - .05, high)):
                    part((a, frame_depth[0], z + z1),
                         (b, frame_depth[1], z + z2), frame)
                middle = (a + b) / 2
                part((middle - .02, frame_depth[0], z + low + .05),
                     (middle + .02, frame_depth[1], z + high - .05), frame)
                continue
            for x1, x2 in ((a, a + .055), (b - .055, b)):
                part((x1, line - .042, z + low),
                     (x2, line + .042, z + high), frame)
            for z1, z2 in ((low, low + .055), (high - .055, high)):
                part((a, line - .042, z + z1),
                     (b, line + .042, z + z2), frame)

    def facade_grammar(self):
        """Add original modular relief to shell exterior walls."""
        if getattr(self, "_facade_grammar_built", False):
            return
        self._facade_grammar_built = True
        walls = {}
        for wall in self.walls:
            if wall["owner"] == "shell":
                walls.setdefault(wall["id"], wall)
        if not walls:
            return
        if self.building_type == "walkup" and self.profile == "masonry":
            style = dict(WARM_SANDSTONE_FACADE, name="warm_sandstone_pine")
            self.facade_style = style
            self._warm_sandstone_facade(walls, style)
            return
        style = random.Random(self.seed + 2027).choice(FACADE_STYLES)
        self.facade_style = dict(style)
        trim = "stone" if self.profile == "masonry" else "concrete"
        w, h, t, floors = self.w, self.h, self.t, self.floors
        depth = getattr(self, "depth", DEPTH)
        roof_top = floors * h
        cornice_top = roof_top - .02
        cornice_bottom = cornice_top - style["cornice_height"]
        max_pier = min((w - .24) / 2, (depth - .24) / 2)
        for wall in walls.values():
            span_start, span_end = wall["span"]
            for a, b, *_ in wall["openings"]:
                max_pier = min(max_pier, a - span_start - .12, span_end - b - .12)
        max_pier = max(0.0, max_pier)
        pier_w = min(style["pier_width"], max_pier)
        if pier_w < .08:
            pier_w = 0.0
        if pier_w:
            self._facade_corner_piers(w, depth, t, pier_w, style["pier_proj"],
                                      cornice_bottom, trim)
        self._facade_cornice(w, depth, t, style["cornice_proj"], trim,
                             cornice_top, cornice_bottom)
        for floor in range(floors):
            for name, outward in (("front", -1), ("rear", 1)):
                wall = walls.get(f"{name}{floor}")
                if wall is None:
                    continue
                if floor == 0:
                    self._facade_band(wall, outward, floor, 0.0, style["plinth_height"],
                                      style["plinth_proj"], trim, pier_w, "plinth")
                if floor + 1 < floors:
                    top_rel = h - .10
                    self._facade_band(wall, outward, floor, top_rel - style["belt_height"],
                                      top_rel, style["belt_proj"], trim, pier_w, "belt_course")
            for side in range(2):
                wall = walls.get(f"side{floor}_{side}")
                if wall is None:
                    continue
                outward = self._facade_outward(wall)
                if floor == 0:
                    self._facade_band(wall, outward, floor, 0.0, style["plinth_height"],
                                      style["plinth_proj"], trim, pier_w, "plinth")
                if floor + 1 < floors:
                    top_rel = h - .10
                    self._facade_band(wall, outward, floor, top_rel - style["belt_height"],
                                      top_rel, style["belt_proj"], trim, pier_w, "belt_course")
        self._facade_headers(walls, floors, h, t, style, trim, pier_w)
        self._facade_pilasters(walls, floors, h, t, style, trim, pier_w,
                               cornice_bottom)

    def _warm_sandstone_facade(self, walls, style):
        self._walkup_continuous_plinth(walls, style)
        for floor in range(1, self.floors):
            for wall_id in (f"front{floor}", f"rear{floor}",
                            f"side{floor}_0", f"side{floor}_1"):
                wall = walls.get(wall_id)
                if wall is None:
                    continue
                if floor == 1:
                    self._walkup_facade_band(
                        wall, 0, style["first_belt_height"], style["first_belt_proj"],
                        "limestone", "belt_course")
                else:
                    self._walkup_facade_band(
                        wall, 0, style["upper_belt_height"], style["upper_belt_proj"],
                        "limestone", "belt_course")
        roof_top = self.floors * self.h
        self._facade_cornice(
            self.w, getattr(self, "depth", DEPTH), self.t,
            style["cornice_proj"], "limestone",
            roof_top + .05, roof_top + .05 - style["cornice_height"])
        self._walkup_roof_trim(walls)
        self._walkup_entry_surround(walls)

    def _walkup_roof_trim(self, walls):
        """Slim dark-pine eave fascia/gutter band under the standing-seam roof.

        Appearance-only trim inside the locked 0.45 m roof overhang perimeter:
        it never extends the overhang, eave, ridge or footprint, and sits just
        in front of the limestone cornice face so the light cornice reads under
        the dark roof edge as in concept A.
        """
        depth = getattr(self, "depth", DEPTH)
        t = self.t
        z1, z2 = 11.85, 11.95
        overhang = .45
        band = .02
        cornice_face_front = -t / 2 - .28
        cornice_face_rear = depth + t / 2 + .28
        cornice_face_left = -t / 2 - .28
        cornice_face_right = self.w + t / 2 + .28
        front_y = (-overhang, cornice_face_front + .002)
        rear_y = (cornice_face_rear - .002, depth + overhang)
        left_x = (-overhang, cornice_face_left + .002)
        right_x = (cornice_face_right - .002, self.w + overhang)
        for wall_id, low, high in (
            ("front3", (left_x[0], front_y[0], z1), (right_x[1], front_y[1], z2)),
            ("rear3", (left_x[0], rear_y[0], z1), (right_x[1], rear_y[1], z2)),
            ("side3_0", (left_x[0], front_y[1], z1), (left_x[1], rear_y[0], z2)),
            ("side3_1", (right_x[0], front_y[1], z1), (right_x[1], rear_y[0], z2)),
        ):
            self._facade_trim_box("roof_trim", low, high, "roof_seam", wall=wall_id)

    def _walkup_entry_surround(self, walls):
        """Limestone portal jambs and lintel outside the locked 1.90x2.50 opening.

        The trim sits entirely outside the fixed opening edges (a=6.25,
        b=8.15) and above its head (2.50 m), so the clear entrance opening is
        unchanged; it only finishes the basalt plinth break and frames the
        pine-and-oak doorway inside the wall face.
        """
        front = walls.get("front0")
        if front is None:
            return
        doors = [(a, b, low, high) for a, b, low, high, kind in front["openings"]
                 if kind == "door" and low <= .02]
        if not doors:
            return
        a, b, low, high = doors[0]
        face = -self.t / 2
        outer, inner = face - .075, face + .015
        width, cap = .08, .12
        for wall_id, x1, x2, z1, z2 in (
            ("front0", a - width, a, 0.0, high),
            ("front0", b, b + width, 0.0, high),
            ("front0", a - width, b + width, high, high + cap),
        ):
            self._facade_trim_box(
                "entry_surround", (x1, outer, z1), (x2, inner, z2),
                "limestone", wall=wall_id, floor=0)

    def _facade_trim_box(self, kind, low, high, material, **info):
        low = tuple(min(a, b) for a, b in zip(low, high))
        high = tuple(max(a, b) for a, b in zip(low, high))
        if any(top - base <= 1e-4 for base, top in zip(low, high)):
            return None
        box = Box(low, high, material)
        self.box("shell", low, high, material)
        self.facade_relief.append(dict(kind=kind, material=material, box=box, **info))
        return box

    def _walkup_continuous_plinth(self, walls, style):
        """Continuous dark basalt base around the whole walk-up perimeter.

        The previous opening-aware band cut the plinth out under every ground
        floor window and around the wall corners, so the base read as isolated
        panels.  This wraps the full front, sides and rear at the underside of
        the ground-floor limestone sills and stops cleanly at the entrance
        opening edges, where the door frame separates the band without a gap
        or a sidewalk-level step.
        """
        t, w = self.t, self.w
        depth = getattr(self, "depth", DEPTH)
        proj = style["plinth_proj"]
        height = style["plinth_height"]
        embed = .015
        outer_left, outer_right = -t / 2 - proj, w + t / 2 + proj
        outer_front, outer_rear = -t / 2 - proj, depth + t / 2 + proj
        inner_left, inner_right = -t / 2 + embed, w + t / 2 - embed
        inner_front, inner_rear = -t / 2 + embed, depth + t / 2 - embed
        front = walls.get("front0")
        doors = []
        if front is not None:
            doors = [(a, b) for a, b, low, high, kind in front["openings"]
                     if kind == "door" and low <= .02 and high >= height]
        for a, b in _facade_free_intervals((outer_left, outer_right), doors):
            self._add_facade_box(
                "plinth", (a, outer_front, 0.0), (b, inner_front, height),
                "basalt", wall="front0", floor=0)
        self._add_facade_box(
            "plinth", (outer_left, inner_front, 0.0),
            (inner_left, inner_rear, height), "basalt", wall="side0_0", floor=0)
        self._add_facade_box(
            "plinth", (inner_right, inner_front, 0.0),
            (outer_right, inner_rear, height), "basalt", wall="side0_1", floor=0)
        self._add_facade_box(
            "plinth", (outer_left, inner_rear, 0.0),
            (outer_right, outer_rear, height), "basalt", wall="rear0", floor=0)

    def _walkup_facade_band(self, wall, rel_low, rel_high, projection, material, kind):
        base = wall["z"]
        z1, z2 = base + rel_low, base + rel_high
        covers = [(a - .06, b + .06) for a, b, low, high, _ in wall["openings"]
                  if z1 < base + high and base + low < z2]
        half = wall["thickness"] / 2
        floor = int(round(base / self.h))
        for a, b in _facade_free_intervals(wall["span"], covers):
            self._facade_wall_box(
                wall, self._facade_outward(wall), (a, b),
                (half - .015, half + projection), z1, z2,
                material, kind, floor)

    @staticmethod
    def _facade_outward(wall):
        return -1 if math.isclose(wall["line"], 0, abs_tol=1e-9) else 1

    def _add_facade_box(self, kind, low, high, material, **info):
        low = tuple(min(a, b) for a, b in zip(low, high))
        high = tuple(max(a, b) for a, b in zip(low, high))
        if any(top - base <= 1e-4 for base, top in zip(low, high)):
            return None
        box = Box(low, high, material)
        self.box("shell", low, high, material)
        self.facade_relief.append(dict(kind=kind, material=material, box=box, **info))
        return box

    def _facade_wall_box(self, wall, outward, along, depth, z1, z2, material, kind, floor):
        u1, u2 = sorted(along)
        u1, u2 = max(wall["span"][0], u1), min(wall["span"][1], u2)
        d1, d2 = sorted(depth)
        if u2 - u1 <= 1e-4 or d2 - d1 <= 1e-4 or z2 - z1 <= 1e-4:
            return None
        line = wall["line"]
        if wall["axis"] == "x":
            y1, y2 = sorted((line + outward * d1, line + outward * d2))
            low, high = (u1, y1, z1), (u2, y2, z2)
        else:
            x1, x2 = sorted((line + outward * d1, line + outward * d2))
            low, high = (x1, u1, z1), (x2, u2, z2)
        return self._add_facade_box(kind, low, high, material, wall=wall["id"], floor=floor)

    def _facade_corner_piers(self, w, depth, t, pier_w, proj, top, material):
        x_left, x_left_face = -t / 2 - proj, -t / 2
        x_right, x_right_face = w + t / 2 + proj, w + t / 2
        y_front, y_front_face = -t / 2 - proj, -t / 2
        y_rear, y_rear_face = depth + t / 2 + proj, depth + t / 2
        slabs = (
            ("front", (x_left, y_front, 0.0), (pier_w, y_front_face, top)),
            ("side0", (x_left, y_front_face, 0.0), (x_left_face, pier_w, top)),
            ("front", (w - pier_w, y_front, 0.0), (x_right, y_front_face, top)),
            ("side1", (x_right_face, y_front_face, 0.0), (x_right, pier_w, top)),
            ("rear", (x_left, y_rear_face, 0.0), (pier_w, y_rear, top)),
            ("side0", (x_left, depth - pier_w, 0.0), (x_left_face, y_rear_face, top)),
            ("rear", (w - pier_w, y_rear_face, 0.0), (x_right, y_rear, top)),
            ("side1", (x_right_face, depth - pier_w, 0.0), (x_right, y_rear_face, top)),
        )
        for wall, low, high in slabs:
            self._add_facade_box("corner_pier", low, high, material,
                                 wall=wall, floor=None)

    def _facade_cornice(self, w, depth, t, proj, material, top, bottom):
        x_left, x_right = -t / 2 - proj, w + t / 2 + proj
        y_front, y_rear = -t / 2 - proj, depth + t / 2 + proj
        x_face_left, x_face_right = -t / 2 + .02, w + t / 2 - .02
        y_face_front, y_face_rear = -t / 2 + .02, depth + t / 2 - .02
        for wall, low, high in (
            ("front", (x_left, y_front, bottom), (x_right, y_face_front, top)),
            ("rear", (x_left, y_face_rear, bottom), (x_right, y_rear, top)),
            ("side0", (x_left, y_face_front, bottom), (x_face_left, y_face_rear, top)),
            ("side1", (x_face_right, y_face_front, bottom), (x_right, y_face_rear, top)),
        ):
            self._add_facade_box("cornice", low, high, material, wall=wall, floor=None)

    def _facade_band(self, wall, outward, floor, rel_low, rel_high, proj,
                     material, corner, kind):
        span_start, span_end = wall["span"]
        lo_allowed, hi_allowed = span_start + corner, span_end - corner
        if hi_allowed - lo_allowed < .08:
            return
        base = wall["z"]
        z1, z2 = base + rel_low, base + rel_high
        covers = []
        for a, b, low, high, opening in wall["openings"]:
            if kind == "plinth" and opening in ("door", "display_window"):
                covers.append((a - .10, b + .10))
            elif z1 < base + high + .01 and base + low < z2 + .01:
                covers.append((a - .06, b + .06))
        half = wall["thickness"] / 2
        for a, b in _facade_free_intervals((lo_allowed, hi_allowed), covers):
            if b - a >= .08:
                self._facade_wall_box(wall, outward, (a, b),
                                      (half - .015, half + proj), z1, z2,
                                      material, kind, floor)

    def _facade_headers(self, walls, floors, h, t, style, material, corner):
        for floor in range(floors):
            limit = floor * h + h - .20
            for name in ("front", "rear"):
                wall = walls.get(f"{name}{floor}")
                if wall is None:
                    continue
                outward, base = self._facade_outward(wall), wall["z"]
                span_start, span_end = wall["span"]
                window_index = 0
                for a, b, low, high, kind in wall["openings"]:
                    if kind != "window":
                        continue
                    start = max(span_start + corner + .02, a - style["header_overhang"])
                    end = min(span_end - corner - .02, b + style["header_overhang"])
                    z1 = base + high + .008
                    z2 = z1 + style["header_height"]
                    blocked = end - start < .08 or z2 > limit
                    if not blocked:
                        for oa, ob, olow, ohigh, _ in wall["openings"]:
                            if (z1 < base + ohigh - 1e-9 and base + olow < z2 - 1e-9 and
                                    start < ob + .02 and oa - .02 < end):
                                blocked = True
                                break
                    if not blocked:
                        self._facade_wall_box(
                            wall, outward, (start, end),
                            (t / 2 - .015, t / 2 + style["header_proj"]),
                            z1, z2, material, "window_header", floor)
                        every = style["keystone_every"]
                        if every and window_index % every == 0 and b - a >= .7:
                            width = min(.10, (b - a) * .35)
                            middle = (a + b) / 2
                            k1 = max(start, middle - width / 2)
                            k2 = min(end, middle + width / 2)
                            kz2 = min(limit, z2 + .045)
                            if k2 - k1 >= .04 and kz2 - z1 > .04 and not any(
                                    z1 < base + ohigh - 1e-9 and base + olow < kz2 - 1e-9 and
                                    k1 < ob + .02 and oa - .02 < k2
                                    for oa, ob, olow, ohigh, _ in wall["openings"]):
                                self._facade_wall_box(
                                    wall, outward, (k1, k2),
                                    (t / 2 - .015,
                                     t / 2 + style["header_proj"] + .025),
                                    z1, kz2, material, "window_keystone", floor)
                    window_index += 1

    def _facade_pilasters(self, walls, floors, h, t, style, material, corner,
                          cornice_bottom):
        width, stride = style["pilaster_width"], style["pilaster_stride"]
        for floor in range(1, floors):
            bottom = floor * h
            top = (cornice_bottom if floor + 1 == floors else
                   bottom + h - .10 - style["belt_height"])
            if top - bottom < .20:
                continue
            for wall_id in (f"front{floor}", f"rear{floor}",
                            f"side{floor}_0", f"side{floor}_1"):
                wall = walls.get(wall_id)
                if wall is None:
                    continue
                span_start, span_end = wall["span"]
                if span_end - span_start - 2 * corner < width + .10:
                    continue
                covers = [(a - .14, b + .14) for a, b, _, _, _ in wall["openings"]]
                candidates = [((lo + hi) / 2, lo, hi) for lo, hi in
                              _facade_free_intervals(
                                  (span_start + corner, span_end - corner), covers)
                              if hi - lo >= width + .08]
                if not candidates:
                    continue
                offset = (self.seed + floor) % stride
                outward = self._facade_outward(wall)
                for center, lo, hi in candidates[offset::stride]:
                    start = max(lo, center - width / 2)
                    end = min(hi, center + width / 2)
                    if end - start >= max(.08, width * .6):
                        self._facade_wall_box(
                            wall, outward, (start, end),
                            (t / 2 - .02, t / 2 + style["pilaster_proj"]),
                            bottom, top, material, "pilaster", floor)

    def storefronts(self):
        windows = []
        outside = -self.t / 2
        jamb = .075
        frame = "shop_joinery" if self.profile == "masonry" else "steel"
        for side, door in enumerate(self.street_entries[::2]):
            entry_left, entry_right, _, head, _ = door
            a, b = ((.48, entry_left - .24) if side == 0 else
                    (entry_right + .24, self.w - .48))
            sill = .43 if self.profile == "masonry" else .28
            windows.append((a, b, sill, head, "display_window"))

            def fascia(left, right, low, high, material=frame):
                self.box("shell", (left, outside - .075, low),
                         (right, outside + .012, high), material)

            for x1, x2 in ((a - jamb, a + .04), (b - .04, b + jamb),
                           (entry_left - jamb, entry_left), (entry_right, entry_right + jamb)):
                fascia(x1, x2, 0, head + .065)
            mid = (a + b) / 2
            fascia(mid - .027, mid + .027, sill, head)
            fascia(a, b, sill - .075, sill + .042)
            left, right = min(a, entry_left) - jamb, max(b, entry_right) + jamb
            fascia(left, right, head, head + .31)
            fascia(left + .07, right - .07, head + .065, head + .245, "shop_sign")
            self.box("detail0", (a + .11, .33, 0), (b - .11, .96, sill + .07), "furniture")
            for dx, size, height in ((.33, .28, .40), (.68, .21, .29)):
                x = a + dx * (b - a)
                self.box("detail0", (x - size / 2, .50, sill + .07),
                         (x + size / 2, .50 + size, sill + .07 + height), "stone")
        return windows

    def residential_entry_leaf(self, entry, glass="shop_glass", *, leaf_id="residential_entrance"):
        a, b, _, head, _ = entry
        exterior = -self.t / 2
        for x1, x2 in ((a - .055, a + .055), (b - .055, b + .055)):
            self.box("shell", (x1, exterior - .033, 0), (x2, .15, head), "door_wood")
        self.box("shell", (a - .055, exterior - .033, head - .055),
                 (b + .055, .15, head + .055), "door_wood")
        hinge, door_y = a + .055, .175
        width = b - a - .11
        parts = []

        def leaf(u1, u2, d1, d2, z1, z2, material):
            parts.append(Box((hinge + u1, door_y + d1, z1),
                             (hinge + u2, door_y + d2, z2), material))

        for u1, u2, z1, z2 in ((0, width, 0, 1.19), (0, width, 1.92, head - .055),
                                (0, .19, 1.19, 1.92), (width - .19, width, 1.19, 1.92)):
            leaf(u1, u2, -.028, .028, z1, z2, "door_wood")
        leaf(.19, width - .19, -.012, .012, 1.19, 1.92, glass)
        leaf(width - .22, width - .075, -.085, -.027, .98, 1.018, "steel")
        self.leaves.append(DoorLeaf(leaf_id, "shell", (hinge, door_y, 0),
                                    turn=math.pi / 2, parts=tuple(parts), street=True))

    def street_door_leaves(self):
        if self.building_type == "library-hall":
            for entry, name in zip(self.street_entries, ("library_side0", "library_entry", "library_side1")):
                self.residential_entry_leaf(entry, leaf_id=name)
            return
        exterior = -self.t / 2
        frame = "shop_joinery" if self.profile == "masonry" else "steel"
        for i, (a, b, _, head, _) in enumerate(self.street_entries):
            if i != 1:
                # The exterior track lets each leaf park beside the opening.
                width = (b - a) / 2
                y = exterior - .16
                self.box("shell", (a - width - .06, y - .045, head - .045),
                         (b + width + .06, exterior, head + .035), frame)
                for left, right in ((a - .08, a + .025), (b - .025, b + .08)):
                    self.box("shell", (left, y + .028, 0), (right, exterior + .005, head), frame)
                for j, left in enumerate((a, a + width)):
                    parts = []
                    right = left + width
                    for x1, x2 in ((left, left + .062), (right - .062, right)):
                        parts.append(Box((x1, y - .026, .016), (x2, y + .026, head - .045), frame))
                    for z1, z2 in ((.016, .12), (head - .115, head - .045)):
                        parts.append(Box((left, y - .026, z1), (right, y + .026, z2), frame))
                    parts.append(Box((left + .062, y - .009, .12),
                                     (right - .062, y + .009, head - .115), "shop_glass"))
                    hx = right - .085 if j == 0 else left + .085
                    parts.append(Box((hx - .017, y - .065, .91),
                                     (hx + .017, y - .025, 1.21), "steel"))
                    self.leaves.append(DoorLeaf(f"shopfront_{i}_{j}", "shell", (left, y, 0),
                                                slide=(-1 if j == 0 else 1) * (width + .04),
                                                parts=tuple(parts), street=True))
                continue

            leaf_id = "market_entry" if self.building_type == "market-hall" else "residential_entrance"
            self.residential_entry_leaf((a, b, 0, head, "door"), leaf_id=leaf_id)

    def side_vents(self, level, side, wall_x):
        y_openings = []
        outward = -1 if side == 0 else 1
        z = level * self.h
        vent_material = ("pine_metal" if self.building_type == "walkup" and
                         self.profile == "masonry" else "metal")
        outer = wall_x + outward * self.t / 2
        # Kitchen and bath both touch this exposed side wall in the sample.
        for room in self.rooms:
            if room["floor"] != level or room.get("unit") != side:
                continue
            kind = room["use"]
            if kind not in ("kitchen", "bath"):
                continue
            left, start, right, end = room["xy"]
            if (left if side == 0 else right) != wall_x:
                raise ValueError(f"{room['id']}: exhaust requires an exposed wall")
            width, height = (.32, .24) if kind == "kitchen" else (.46, .30)
            center = (start + end) / 2
            a, b = center - width / 2, center + width / 2
            top = self.h - .36
            low = top - height
            if not start < a < b < end:
                raise ValueError(f"{room['id']}: exhaust opening does not fit")
            y_openings.append((a, b, low, top, "vent"))
            self.vents.append(dict(id=room["id"] + "_exhaust", room=room["id"],
                                   floor=level, wall=f"side{level}_{side}",
                                   kind="extract_hood" if kind == "kitchen" else "exhaust_grille",
                                   opening=(a, b, low, top), owner="shell"))
            projection = .12 if kind == "kitchen" else .05
            x1, x2 = sorted((outer, outer + outward * projection))
            rim = .035
            for y1, y2 in ((a - rim, a + .012), (b - .012, b + rim)):
                self.box("shell", (x1, y1, z + low - rim), (x2, y2, z + top + rim), vent_material)
            for z1, z2 in ((low - rim, low + .012), (top - .012, top + rim)):
                self.box("shell", (x1, a, z + z1), (x2, b, z + z2), vent_material)
            slat_x1, slat_x2 = sorted((outer, outer + outward * .027))
            slats = 3 if kind == "kitchen" else 4
            for j in range(1, slats + 1):
                slat = z + low + height * j / (slats + 1)
                self.box("shell", (slat_x1, a, slat - .012),
                         (slat_x2, b, slat + .012), vent_material)
        if level and len(y_openings) != 2:
            raise ValueError(f"floor {level}, side {side}: missing kitchen or bathroom exhaust")
        return y_openings

    def horizontal_panel(self, chunk, bounds, low, high, material, holes=()):
        x1, y1, x2, y2 = bounds
        xs = sorted({x1, x2, *(x for a, _, b, _ in holes for x in (a, b))})
        ys = sorted({y1, y2, *(y for _, a, _, b in holes for y in (a, b))})
        for a, b in zip(xs, xs[1:]):
            for c, d in zip(ys, ys[1:]):
                if not any(l <= a and b <= r and f <= c and d <= k for l, f, r, k in holes):
                    self.box(chunk, (a, c, low), (b, d, high), material)

    def exhaust_risers(self, level):
        z = level * self.h
        for shaft in self.shafts:
            x1, y1, x2, y2 = shaft["xy"]
            room = next(r for r in self.rooms if r["id"] == shaft["rooms"][level - 1])
            a, b, c, d = room["xy"]
            if not (a < x1 < x2 < c and b < y1 < y2 < d):
                raise ValueError(f"{shaft['id']} does not fit {room['id']}")
            chunk = f"floor{level}"
            opening = (x1 + .14, x2 - .14, self.h - .65, self.h - .40, "vent")
            for side, y in enumerate((y1, y2)):
                self.wall(chunk, f"{shaft['id']}_{level}_end{side}", "x", y, (x1, x2),
                          z, .10, "partition", [opening] if side == 0 else [])
            for side, x in enumerate((x1, x2)):
                self.wall(chunk, f"{shaft['id']}_{level}_side{side}", "y", x, (y1, y2),
                          z, .10, "partition")
            if level + 1 == self.floors:
                roof = self.floors * self.h
                self.box("shell", (x1 - .10, y1 - .10, roof + .68),
                         (x2 + .10, y2 + .10, roof + .76), "metal")
                for xa, xb in ((x1 - .05, x1 + .04), (x2 - .04, x2 + .05)):
                    self.box("shell", (xa, y1, roof), (xb, y2, roof + .68), "metal")
                for ya, yb in ((y1, y1 + .04), (y2 - .04, y2)):
                    self.box("shell", (x1, ya, roof), (x2, yb, roof + .47), "metal")
                shaft["outlet"] = (x1, y1, x2, y2, roof + .68)

    def escape_point(self, x, y, z):
        return (self.c + y - DEPTH - .65, DEPTH + x - self.c + 1.55, z)

    def escape_stairs(self):
        left, right = self.c - 1.55, self.c + 1.55
        split = self.c
        end = ESCAPE_START + ESCAPE_RUN

        def part(low, high, material="steel", slope=0):
            self.box("shell", self.escape_point(*low), self.escape_point(*high), material, slope)

        def guard(a, b, y1, y2, z):
            part((a, y1, z + 1.02), (b, y2, z + 1.08))
            along = b - a > y2 - y1
            length = b - a if along else y2 - y1
            count = math.ceil(length / .14)
            for j in range(count):
                t = (j + .5) / count
                cx, cy = ((a + t * (b - a), (y1 + y2) / 2) if along
                          else ((a + b) / 2, y1 + t * (y2 - y1)))
                part((cx - .018, cy - .018, z), (cx + .018, cy + .018, z + 1.02))

        for level in range(self.floors):
            z = level * self.h
            part((left, DEPTH, z - .10), (right, ESCAPE_START, z))
            if level:
                guard(right - .06, right, DEPTH, ESCAPE_START, z)
                guard(left, right, DEPTH, DEPTH + .06, z)
            if level + 1 == self.floors:
                guard(split, right, ESCAPE_START - .06, ESCAPE_START, z)
                break
            half = self.h / 2
            count = math.ceil(half / .18)
            run, rise = ESCAPE_RUN / count, half / count
            points = [(split + .775, ESCAPE_START - .30, z)]
            for flight, (a, b) in enumerate(((split, right), (left, split))):
                for k in range(count):
                    y = ESCAPE_START + k * run if not flight else end - (k + 1) * run
                    top = z + flight * half + (k + 1) * rise
                    part((a, y, top - .055), (b, y + run, top))
                    for px in (a + .04, b - .04):
                        for offset in (.26, .74):
                            post = y + run * offset
                            part((px - .018, post - .018, top),
                                 (px + .018, post + .018, top + 1.12))
                    points.append(((a + b) / 2, y + run / 2, top))
                low_end = z if not flight else z + self.h
                slope = half if not flight else -half
                for px in (a + .04, b - .04):
                    part((px - .035, ESCAPE_START, low_end - .16),
                         (px + .035, end, low_end + .03), slope=slope)
                    part((px - .025, ESCAPE_START, low_end + 1.04),
                         (px + .025, end, low_end + 1.10), slope=slope)
                if not flight:
                    part((left, end, z + half - .10), (right, ESCAPE_END, z + half))
                    guard(left, right, ESCAPE_END - .06, ESCAPE_END, z + half)
                    for xa, xb in ((left, left + .06), (right - .06, right)):
                        guard(xa, xb, end, ESCAPE_END, z + half)
                    points.extend([(split + .775, end + .55, z + half),
                                   (split - .775, end + .55, z + half)])
            points.append((split - .775, ESCAPE_START - .30, z + self.h))
            self.escape.append(dict(lower=level, upper=level + 1,
                                    points=[self.escape_point(*point) for point in points]))
        for y in (end + .18, ESCAPE_END - .16):
            part((right - .18, y - .06, 0),
                 (right - .06, y + .06, (self.floors - 1.5) * self.h))
        self.box("shell", (0, DEPTH, -.20), (self.w, DEPTH + 4.65, 0), "walkway")

    def balcony(self, level, unit, x):
        z = level * self.h
        depth = self.rules["balcony_depth"]
        width = self.rules["balcony_width"]
        a, b = x - width / 2, x + width / 2
        masonry = self.profile == "masonry"
        slab = "stone" if masonry else "concrete"
        self.box("shell", (a, -depth, z - .19), (b, 0, z), slab)
        if masonry:
            for bx in (a + .32, b - .32):
                self.box("shell", (bx - .085, -.63, z - .46),
                         (bx + .085, -.10, z - .19), slab)
        rail = .055
        for xa, ya, xb, yb in ((a, -depth, b, -depth + rail),
                               (a, -depth, a + rail, -.12),
                               (b - rail, -depth, b, -.12)):
            self.box("shell", (xa, ya, z + 1.02), (xb, yb, z + 1.075), "metal")
            length = max(xb - xa, yb - ya)
            count = math.ceil(length / .13)
            for j in range(count):
                t = (j + .5) / count
                cx, cy = ((xa + t * (xb - xa), (ya + yb) / 2) if xb - xa > yb - ya
                          else ((xa + xb) / 2, ya + t * (yb - ya)))
                self.box("shell", (cx - .018, cy - .018, z),
                         (cx + .018, cy + .018, z + 1.02), "metal")
        # A fixed sidelight and a second glazed leaf on an exterior track.
        self.box("shell", (x + .24, -.024, z + .055),
                 (x + .59, .024, z + 2.16), "glass")
        for bx in (x - .63, x + .20, x + .59):
            self.box("shell", (bx, -.06, z), (bx + .04, .06, z + 2.2), "metal")
        self.box("shell", (x - .63, -.06, z + 2.16), (x + .63, .06, z + 2.2), "metal")
        self.box("shell", (x + .20, -.042, z), (x + .63, .042, z + .055), "metal")
        y = -self.t / 2 - .055
        left, right = x - .59, x + .24
        rail_end = right + (right - left)
        self.box("shell", (left, y - .025, z + 2.15), (rail_end, y + .035, z + 2.20), "metal")
        self.leaves.append(DoorLeaf(
            f"balcony{level}_{unit}", "shell", (left, y, z), slide=right - left,
            parts=(Box((left + .043, y - .012, z + .06),
                       (right - .043, y + .012, z + 2.11), "shop_glass"),
                   Box((left, y - .022, z + .015), (left + .043, y + .022, z + 2.15), "metal"),
                   Box((right - .043, y - .022, z + .015), (right, y + .022, z + 2.15), "metal"),
                   Box((left, y - .022, z + .015), (right, y + .022, z + .06), "metal"),
                   Box((left, y - .022, z + 2.11), (right, y + .022, z + 2.15), "metal"),
                   Box((left + .06, y - .06, z + .91), (left + .09, y - .022, z + 1.16), "steel"))))
        self.balconies.append(dict(id=f"balcony{level}_{unit}", floor=level, unit=unit,
                                   xy=(a, -depth, b, 0), door_x=x, owner="shell",
                                   connects=f"home{level}_{unit}_living"))

    @staticmethod
    def door(x, half=.53, height=2.2):
        return (x - half, x + half, 0, height, "door")

    def make(self):
        if self.building_type == "walkup":
            self.make_walkup()
            return
        w, c, h, t = self.w, self.c, self.h, self.t
        shell = "shell"
        facade = self.rules["facade"]
        windows = self.rules["window"]
        sill = self.rules["sill"]
        entry = (c / 2, c, 1.5 * c)
        shop_half = self.rules["shop_width"] / 2
        if self.building_type == "library-hall":
            self.street_entries = [self.door(entry[0]), self.door(entry[1], .85), self.door(entry[2])]
        else:
            self.street_entries = [self.door(entry[0], shop_half, self.rules["shop_height"]),
                                   self.door(entry[1], .65),
                                   self.door(entry[2], shop_half, self.rules["shop_height"])]
        self.street_door_leaves()
        fronts, bedrooms = self.facade_openings()
        self.box(shell, (-2, -3, -.20), (w + 2, 0, 0), "walkway")
        cuts = [(a + .05, b + .05, c - .05, d - .05)
                for a, b, c, d in (s["xy"] for s in self.shafts)]
        self.horizontal_panel(shell, (0, 0, w, DEPTH), self.floors * h - .18,
                              self.floors * h + .10, "roof", cuts)
        for i in range(self.floors):
            z = i * h
            base, detail = f"floor{i}", f"detail{i}"
            if i == 0 and self.building_type == "library-hall":
                front = self.street_entries + [
                    (.60, self.street_entries[0][0] - .25, .65, 2.40, "window"),
                    (self.street_entries[2][1] + .25, w - .60, .65, 2.40, "window"),
                ]
            else:
                front = self.street_entries + self.storefronts() if i == 0 else []
            rear = ([self.door(c, .66)] if self.use_shafts else
                    [(c - .55, c + .55, 1.0, 2.25, "window")])
            if i:
                for unit, (mid, door_x) in enumerate(zip(fronts[::2], fronts[1::2])):
                    window_width = (min(self.rules["bay"] * .82, windows + .7)
                                    if self.building_type == "library-hall" else windows)
                    window_sill, window_top = ((.65, 2.45) if self.building_type == "library-hall"
                                               else (sill, 2.35))
                    front.append((mid - window_width / 2, mid + window_width / 2,
                                  window_sill, window_top, "window"))
                    if not self.public_hall:
                        front.append(self.door(door_x, .63))
                        self.balcony(i, unit, door_x)
                rear.extend((mid - windows / 2, mid + windows / 2, sill, 2.35, "window")
                            for mid in bedrooms)
            self.wall(shell, f"front{i}", "x", 0, (0, w), z, t, facade, front, custom_doors=True)
            self.wall(shell, f"rear{i}", "x", DEPTH, (0, w), z, t, facade, rear, swing=2)
            if i or self.building_type == "library-hall":
                self.window_trim(0, z, front, -1)
            self.window_trim(DEPTH, z, rear, 1)
            self.floor_structure(i, base, cuts if i > 1 else (), flat_entries=bool(i))
            if i == 0:
                stall_units = []
                for shop, x in enumerate((entry[0], entry[2])):
                    left, right = ((0, self.core_left) if shop == 0 else (self.core_right, w))
                    self.wall(base, f"shop_back{shop}", "x", CORE_FRONT, (left, right),
                              z, t, "partition", [self.door(x)])
                    if self.building_type == "market-hall":
                        stall_id, storage_id = f"market_stall{shop}", f"market_storage{shop}"
                        stall_use, storage_use = "market_stall", "market_storage"
                    elif self.building_type == "library-hall":
                        stall_id, storage_id = f"library_reading{shop}", f"library_stacks{shop}"
                        stall_use, storage_use = "library_reading", "library_stacks"
                    else:
                        stall_id, storage_id = f"shop{shop}", f"stock{shop}"
                        stall_use, storage_use = "shop", "stock"
                    self.rooms.append(dict(id=stall_id, use=stall_use, floor=0,
                                           xy=(left, 0, right, CORE_FRONT),
                                           connects="landing0" if self.building_type == "library-hall"
                                           else "street"))
                    self.rooms.append(dict(id=storage_id, use=storage_use, floor=0,
                                           xy=(left, CORE_FRONT, right, DEPTH), connects=stall_id))
                    # Traverse both sides of the enlarged opening, not just its old center.
                    offset = shop_half - .30
                    if self.public_hall:
                        self.route(stall_id, [(x, -2, z), (x, 1.4, z), (x, 3.2, z),
                                              (x, 1.4, z), (x, -2, z)])
                    else:
                        self.route(stall_id, [(x - offset, -2, z), (x - offset, 1.4, z),
                                              (x, 1.4, z), (x, 9.5, z), (x, 1.4, z),
                                              (x + offset, 1.4, z), (x + offset, -2, z)])
                    if hasattr(self, "shop_trades"):
                        from .market_stall import generate_stall
                        center_x = left + 1.4 if shop == 0 else right - 1.4
                        stall = generate_stall(self.shop_trades[shop], center=(center_x, 4.6, z),
                                               axis="y", facing=-1)
                        stall_units.append((shop, x, stall))
                if stall_units:
                    from .stall_composition import compose_stalls
                    compose_stalls(stall for _, _, stall in stall_units)
                    for shop, entry_x, stall in stall_units:
                        self.chunks[base].extend(stall.solids)
                        self.chunks[detail].extend(stall.detail)
                        self.stalls.append(dict(room=f"shop{shop}", storage=f"stock{shop}",
                                                trade=stall.trade, floor=0, center=stall.center,
                                                footprint=stall.footprint, facing=stall.facing,
                                                axis=stall.axis, customer=stall.customer,
                                                operator=stall.operator, customer_zone=stall.customer_zone,
                                                operator_zone=stall.operator_zone, service_needs=stall.service_needs))
                        approach = [(entry_x, -2, z), (entry_x, 1.4, z), (entry_x, 3.0, z),
                                    (stall.customer[0], 3.0, z), stall.customer]
                        self.route(f"shop_counter{shop}", approach + list(reversed(approach[:-1])))
                        service = [(entry_x, -2, z), (entry_x, 1.4, z), (entry_x, 5.8, z),
                                   (entry_x, 7.3, z), (entry_x, 5.8, z),
                                   (stall.operator[0], 5.8, z), stall.operator]
                        self.route(f"shop_operator{shop}", service + list(reversed(service[:-1])))
                if self.building_type == "market-hall":
                    self.market_stalls(base, detail, z)
                elif self.building_type == "library-hall":
                    self.library_shelves(base, detail, z)
                if self.building_type != "library-hall" and not stall_units:
                    self.box(base if self.public_hall else detail,
                             (.6, 4.0, z), (2, 4.65, z + .95), "furniture")
            else:
                if self.public_hall:
                    self.public_upper(base, detail, z)
                else:
                    self.homes(i, base, detail, fronts[1::2])
                    self.exhaust_risers(i)
            for side, edge in enumerate((0, w)):
                self.wall(shell, f"side{i}_{side}", "y", edge, (0, DEPTH), z, t, facade,
                          [] if self.use_shafts or self.public_hall
                          else self.side_vents(i, side, edge))
            if i + 1 < self.floors:
                self.stair(i)

        # A continuous route across both landings on every storey, in both directions.
        spine = [(c, -2, 0), (c, CORE_ENTRY_Y, 0), (self.stair_x, CORE_ENTRY_Y, 0)]
        walk = list(spine)
        for i, stair in enumerate(self.stairs, 1):
            path = stair["points"] + self.bypass(i)
            spine.extend(path)
            if i == 1:
                # Reverse direction briefly while still inside the first link.
                turn = len(stair["points"]) // 2
                walk.extend(path[:turn] + [path[turn - 2], path[turn - 3],
                                           path[turn - 2], path[turn - 1]] + path[turn:])
            else:
                walk.extend(path)
            for name, points in self.routes:
                if name.startswith(f"home{i}_"):
                    walk.extend(points)
                    walk.append(path[-1])
        walk.extend(reversed(spine))
        route_prefix = ("market_stall" if self.building_type == "market-hall" else
                        "library_reading" if self.building_type == "library-hall" else "shop")
        self.routes = [(name, path) for name, path in self.routes if name.startswith(route_prefix)]
        all_route = ("all_stairs_and_landings" if self.public_hall
                     else "all_stairs_and_homes")
        self.route(all_route, walk)
        self.route("outside", [(.5, -2, 0), (w - .5, -2, 0)])
        if self.public_hall:
            if self.building_type == "library-hall":
                foyer = [(c, -2, 0), (c, 1.4, 0), (c, LIBRARY_READING_ENTRY_Y, 0)]
                for side, x in enumerate((self.core_left - .6, self.core_right + .6)):
                    self.route(f"library_foyer_reading{side}", foyer + [(x, LIBRARY_READING_ENTRY_Y, 0)])
                public_route = foyer + [(self.core_left - .6, LIBRARY_READING_ENTRY_Y, 0),
                                        (c, LIBRARY_READING_ENTRY_Y, 0),
                                        (c, CORE_ENTRY_Y, 0), (self.stair_x, CORE_ENTRY_Y, 0)]
            else:
                market_entry = self.street_entries[0]
                market_x = (market_entry[0] + market_entry[1]) / 2
                public_route = [(market_x, -2, 0), (market_x, 1.4, 0),
                                (market_x, 3.2, 0), (market_x, 1.4, 0),
                                (market_x, 6.9, 0), (market_x, CORE_ENTRY_Y, 0),
                                (self.core_left - .25, CORE_ENTRY_Y, 0),
                                (self.core_left + .25, CORE_ENTRY_Y, 0),
                                (self.stair_x, CORE_ENTRY_Y, 0)]
            public_route.extend(spine[3:])
            public_route.extend([(c, CORE_ENTRY_Y, h), (c, CORE_FRONT + .15, h),
                                 (c, CORE_FRONT - .35, h)])
            if self.building_type == "library-hall":
                for side, x in enumerate((self.core_left / 2, (self.core_right + w) / 2)):
                    self.route(f"library_wing{side}", public_route +
                               [(c, CORE_FRONT - .5, h), (x, CORE_FRONT - .5, h),
                                (x, CORE_ENTRY_Y, h),
                                (x, LIBRARY_WING_DIVISION + 1.0, h)])
                self.route("library_study", public_route + [(c, 5.2, h)])
                self.route("library_quiet", public_route + [(c, 5.2, h), (c, 2.6, h)])
            else:
                self.route("civic_assembly", public_route + [(c, 3.2, h)])
        if self.use_shafts:
            self.escape_stairs()
            z = (self.floors - 1) * h
            bypass_x = self.left - .75
            rear = spine + [(bypass_x, STAIR_START - .50, z), (bypass_x, 14.55, z),
                            (c, 14.55, z), (c, DEPTH + .775, z)]
            for link in reversed(self.escape):
                rear.extend(reversed(link["points"]))
                z = link["lower"] * h
                rear.append(self.escape_point(c + .775, DEPTH + .65, z))
                if link["lower"]:
                    rear.append(self.escape_point(c - .775, DEPTH + .65, z))
            rear.append((c, DEPTH + 4.15, 0))
            self.route("rear_escape", rear)
        self.facade_grammar()
        self.check_zoning()
        expected_doors = sum(hole[4] == "door" for wall in self.walls for hole in wall["openings"])
        if len(self.leaves) != expected_doors + (0 if self.building_type == "library-hall" else 2):
            raise ValueError("door leaf count does not match modeled openings")

    def market_stalls(self, chunk, detail, z):
        """Add counters and packaged goods inside each public market bay."""
        for stall, (left, right) in enumerate(((0, self.core_left), (self.core_right, self.w))):
            center = (left + right) / 2
            for counter, y in enumerate((2.0, 4.35)):
                self.box(chunk, (center - .48, y - .28, z + .04),
                         (center + .48, y + .28, z + .78), "furniture")
                self.box(chunk, (center - .58, y - .36, z + .78),
                         (center + .58, y + .36, z + .87), "stone")
                for row, dy in enumerate((-.14, .14)):
                    for column, dx in enumerate((-.32, 0, .32)):
                        x, front = center + dx, y + dy - .065
                        variant = (stall + counter + row + column) % 3
                        height = (.16, .21, .26)[variant]
                        material = ("shop_paint", "shop_sign", "baseboard")[variant]
                        self.box(detail, (x - .065, front, z + .87),
                                 (x + .065, front + .13, z + .87 + height), material)
                        self.box(detail, (x - .04, front - .003, z + .92),
                                 (x + .04, front, z + .99), "shop_joinery")

    def library_shelves(self, base, detail, z, *, start=1.4, end=5.55):
        """Place bookshelves along the outer walls, away from public routes."""
        for side in (-1, 1):
            low, high = ((.55, 1.0) if side < 0 else (self.w - 1.0, self.w - .55))
            self.box(base, (low, start, z + .04), (high, end, z + 1.85), "timber")
            book_left, book_right = ((high, high + .13) if side < 0 else (low - .13, low))
            for level in (.32, .82, 1.32):
                for index in range(min(14, int((end - start - .34) / .27) + 1)):
                    front = start + .15 + index * .27
                    material = ("shop_paint", "shop_sign", "shop_joinery", "baseboard")[index % 4]
                    height = (.27, .33, .29)[index % 3]
                    self.box(detail, (book_left, front, z + level),
                             (book_right, front + .19, z + level + height), material)

    def public_upper(self, base, detail, z):
        """Build a shared upper hall, furnished for its public use."""
        library = self.building_type == "library-hall"
        hall_id, hall_use = ("library_study", "library_study") if library else ("civic_assembly", "assembly")
        self.rooms.append(dict(id=hall_id, use=hall_use, floor=1,
                               xy=(0, LIBRARY_QUIET_FRONT if library else 0, self.w, CORE_FRONT),
                               connects="landing1"))
        for side, (left, right) in enumerate(((0, self.core_left), (self.core_right, self.w))):
            if library:
                front_id, rear_id = (("library_information", "library_staff") if side == 0
                                     else ("library_group_study", "library_meeting"))
                self.rooms.extend((
                    dict(id=front_id, use=front_id, floor=1,
                         xy=(left, CORE_FRONT, right, LIBRARY_WING_DIVISION), connects="library_study"),
                    dict(id=rear_id, use=rear_id, floor=1,
                         xy=(left, LIBRARY_WING_DIVISION, right, DEPTH), connects=front_id),
                ))
                self.wall(base, f"library_wing{side}_partition", "x", LIBRARY_WING_DIVISION,
                          (left, right), z, self.t, "partition",
                          [self.door((left + right) / 2, .65)])
            else:
                self.rooms.append(dict(id=f"market_support{side}", use="market_support", floor=1,
                                       xy=(left, CORE_FRONT, right, DEPTH), connects="landing1"))
        self.wall(base, "assembly_rear_left", "x", CORE_FRONT, (0, self.core_left),
                  z, self.t, "partition",
                  [self.door(self.core_left / 2, .65)] if library else [])
        self.wall(base, "lobby_front1", "x", CORE_FRONT, (self.core_left, self.core_right),
                  z, self.t, "partition", [self.door(self.c, .65)])
        self.wall(base, "assembly_rear_right", "x", CORE_FRONT,
                  (self.core_right, self.w), z, self.t, "partition",
                  [self.door((self.core_right + self.w) / 2, .65)] if library else [])
        if library:
            self.rooms.append(dict(id="library_quiet", use="library_quiet", floor=1,
                                   xy=(0, 0, self.w, LIBRARY_QUIET_FRONT),
                                   connects="library_study"))
            self.wall(base, "library_quiet_partition", "x", LIBRARY_QUIET_FRONT,
                      (0, self.w), z, self.t, "partition", [self.door(self.c, .75)])
            self.library_shelves(base, detail, z, start=4.1, end=6.25)
            self.library_study(base, detail, z)
            return
        for row in (2.05, 3.05, 4.05, 5.05):
            for offset in (1.45, 2.60, 3.75, 4.90):
                for side in (-1, 1):
                    x = self.c + side * offset
                    self.box(base, (x - .24, row - .22, z + .42),
                             (x + .24, row + .22, z + .49), "furniture")
                    self.box(base, (x - .24, row + .14, z + .49),
                             (x + .24, row + .22, z + 1.05), "furniture")
        self.box(base, (self.c - 1.05, .70, z + .72),
                 (self.c + 1.05, 1.40, z + .80), "stone")
        for side in (-1, 1):
            x = self.c + side * .82
            self.box(base, (x - .07, .78, z + .04),
                     (x + .07, 1.32, z + .72), "furniture")

    def library_study(self, base, detail, z):
        for row in (1.65, 5.0):
            for offset in (1.7, 3.8):
                for side in (-1, 1):
                    x = self.c + side * offset
                    self.box(base, (x - .4, row - .30, z + .72),
                             (x + .4, row + .30, z + .80), "timber")
                    for dx in (-.32, .32):
                        for dy in (-.22, .22):
                            self.box(base, (x + dx - .04, row + dy - .04, z + .04),
                                     (x + dx + .04, row + dy + .04, z + .72), "furniture")
                    self.box(base, (x - .20, row + .38, z + .42),
                             (x + .20, row + .72, z + .49), "furniture")
                    self.box(base, (x - .20, row + .66, z + .49),
                             (x + .20, row + .72, z + .98), "furniture")
                    self.box(detail, (x - .16, row - .10, z + .80),
                             (x + .16, row + .10, z + .84), "shop_paint")

    def floor_structure(self, i, base, cuts=(), *, flat_entries):
        z, w = i * self.h, self.w
        slabs = ([(0, 0, w, DEPTH)] if i == 0 else
                 [(0, 0, w, STAIR_START), (0, STAIR_END, w, DEPTH),
                  (0, STAIR_START, self.left, STAIR_END),
                  (self.right, STAIR_START, w, STAIR_END)])
        for x1, y1, x2, y2 in slabs:
            apertures = [cut for cut in cuts
                         if x1 <= cut[0] < cut[2] <= x2 and y1 <= cut[1] < cut[3] <= y2]
            if self.passenger_lift:
                lift = self.passenger_lift["shaft_xy_m"]
                if x1 <= lift[0] < lift[2] <= x2 and y1 <= lift[1] < lift[3] <= y2:
                    apertures.append(lift)
            start = len(self.chunks[base])
            self.horizontal_panel(base, (x1, y1, x2, y2), z - self.rules["slab"], z,
                                  self.rules["decking"], apertures)
            self.deck_panels[i].extend(self.chunks[base][start:])
        if self.profile == "concrete":
            for x in (self.core_left, self.core_right):
                for y in (CORE_FRONT, 10.1, 13.8):
                    self.box(base, (x - .16, y - .16, z),
                             (x + .16, y + .16, z + self.h), "concrete")
        self.wall(base, f"stair_screen{i}", "y", self.left,
                  (STAIR_START, STAIR_END), z, self.t, self.rules["structure"])
        for side, x in enumerate((self.core_left, self.core_right)):
            entries = ([self.door(CORE_ENTRY_Y)] if flat_entries or
                       self.public_hall and i == 0 and side == 0 else [])
            if self.building_type == "library-hall" and i > 0:
                entries = []
            if self.building_type == "library-hall" and i == 0:
                entries.insert(0, self.door(LIBRARY_READING_ENTRY_Y, .65))
            self.wall(base, f"core{i}_{side}", "y", x, (0 if i == 0 else CORE_FRONT, DEPTH),
                      z, self.t, self.rules["structure"],
                      entries, swing=2 if side == 0 else -2)

    def make_walkup(self):
        """Build four residential storeys around the shared lobby and stair geometry."""
        w, c, h, t = self.w, self.c, self.h, self.t
        approved_design = self.profile == "masonry"
        if approved_design:
            self.rules["facade"] = "warm_brick"
            self.rules["sill"] = .90
            self.exterior_design = "warm_sandstone_pine"
            facade = self.rules["facade"]
            windows, sill, window_top = 1.25, .90, 2.55
            self.street_entries = [self.door(c, .95, 2.50)]
            self.walkup_entry_leaf(self.street_entries[0])
        else:
            facade = self.rules["facade"]
            windows, sill, window_top = self.rules["window"], self.rules["sill"], 2.35
            self.street_entries = [self.door(c, .65)]
            self.residential_entry_leaf(self.street_entries[0], glass="glass")
        fronts, bedrooms = self.facade_openings()
        if approved_design:
            self._walkup_street_context()
        else:
            self.box("shell", (-2, -3, -.20), (w + 2, 0, 0), "walkway")
        roof_holes = ([self.passenger_lift["shaft_xy_m"]] if self.passenger_lift else [])
        roof_top = self.floors * h
        roof_high = roof_top if approved_design else roof_top + .10
        self.horizontal_panel("shell", (0, 0, w, DEPTH), roof_top - .18,
                              roof_high, "roof", roof_holes)
        if approved_design and not roof_holes:
            self._walkup_hip_roof(roof_top)
        elif approved_design:
            self.roof_profile = dict(type="flat_lift_shaft",
                                     eave_z_m=roof_top, ridge_z_m=roof_top)

        for i in range(self.floors):
            z = i * h
            base, detail = f"floor{i}", f"detail{i}"
            front = []
            if i == 0:
                front.extend(self.street_entries)
            front.extend((mid - windows / 2, mid + windows / 2, sill, window_top, "window")
                         for mid in fronts)
            rear = ([(c - windows / 2, c + windows / 2, sill, window_top, "window")]
                    if approved_design else [(c - .55, c + .55, 1.0, 2.25, "window")])
            rear.extend((mid - windows / 2, mid + windows / 2, sill, window_top, "window")
                        for mid in bedrooms)
            self.wall("shell", f"front{i}", "x", 0, (0, w), z, t, facade, front,
                      custom_doors=True)
            self.wall("shell", f"rear{i}", "x", DEPTH, (0, w), z, t, facade, rear)
            self.window_trim(0, z, front, -1)
            self.window_trim(DEPTH, z, rear, 1)
            if approved_design and i:
                self._walkup_french_guards(front, z)
                self._walkup_central_axis(z)

            self.floor_structure(i, base, flat_entries=True)
            self.homes(i, base, detail, walkup=True)
            for side, edge in enumerate((0, w)):
                self.wall("shell", f"side{i}_{side}", "y", edge, (0, DEPTH), z, t, facade,
                          self.side_vents(i, side, edge))
            if i + 1 < self.floors:
                self.stair(i)

        if approved_design:
            from .walkup_interior import furnish_walkup
            furnish_walkup(self)

        if self.passenger_lift:
            self.chunks["passenger_lift"].extend(
                passenger_lift_boxes(self.passenger_lift, floors=self.floors,
                                     floor_height_m=self.h))

        # A separate exterior-to-exterior walk exercises each flat and every public stair.
        original_routes = dict(self.routes)
        self.routes.clear()
        entry = (c, -2, 0)
        lobby = [(c, CORE_ENTRY_Y, 0), (self.stair_x, CORE_ENTRY_Y, 0)]
        for floor in range(self.floors):
            climb = list(lobby)
            for level in range(floor):
                climb.extend(self.stairs[level]["points"])
                climb.extend(self.bypass(level + 1))
            level_lobby = (self.stair_x, CORE_ENTRY_Y, floor * h)
            climb.append(level_lobby)
            for unit in range(2):
                route = [entry, *climb]
                names = (f"home{floor}_{unit}_living", f"home{floor}_{unit}_bath",
                         f"home{floor}_{unit}_utility", f"home{floor}_{unit}_bedroom")
                for name in names:
                    points = original_routes[name]
                    route.extend(points[1:])
                route.extend(reversed(climb))
                route.append(entry)
                self.route(f"walkup_flat{floor}_{unit}", route)
        flat_routes = [points for name, points in self.routes if name.startswith("walkup_flat")]
        self.route("all_stairs_and_homes", [point for path in flat_routes for point in path])
        self.route("outside", [(.5, -2, 0), (w - .5, -2, 0)])
        if approved_design:
            self._walkup_entry_canopy()
        self.facade_grammar()
        self.check_zoning()
        expected_doors = sum(hole[4] == "door" for wall in self.walls for hole in wall["openings"])
        if len(self.leaves) != expected_doors:
            raise ValueError("door leaf count does not match modeled openings")

    def facade_openings(self):
        if self.building_type == "walkup" and self.profile == "masonry":
            return (1.60, 5.05, 9.10, 12.55), (
                self.core_left / 2, (self.core_right + self.w) / 2)
        fronts = []
        for unit in range(2):
            start = unit * self.c
            shift = random.Random(self.seed + unit).uniform(-.18, .18)
            fronts.extend([start + self.rules["bay"] * k + shift for k in (.72, 2.16)])
        return fronts, (self.core_left / 2, (self.core_right + self.w) / 2)

    def walkup_entry_leaf(self, entry):
        """Single centered residential door with clearly framed clear glazing.

        The previous full-height smoked-glass sidelights were static shell
        boxes, but their dark opaque panels read as two extra door leaves.
        They are replaced here by real glazed sidelights and a transom with
        pine mullions.  Only the centered oak leaf is a DoorLeaf, so the
        entrance keeps exactly one interactive, animated door.
        """
        a, b, _, head, _ = entry
        center = (a + b) / 2
        outside = -self.t / 2
        recess = .45
        frame_back = outside + recess
        leaf_width = 1.10
        leaf_left, leaf_right = center - leaf_width / 2, center + leaf_width / 2
        jamb = .07
        rail = .055
        glass_y = (outside - .01, outside + .01)
        for x1, x2 in ((a, a + jamb), (b - jamb, b),
                       (leaf_left - rail, leaf_left), (leaf_right, leaf_right + rail)):
            self.box("shell", (x1, outside - .02, 0), (x2, frame_back, head), "pine_metal")
        self.box("shell", (a, outside - .02, head - jamb),
                 (b, frame_back, head), "pine_metal")
        # Clear glazed sidelights with sill, head, mid and vertical mullions.
        for x1, x2 in ((a + jamb, leaf_left - rail), (leaf_right + rail, b - jamb)):
            self.box("shell", (x1, glass_y[0], .14), (x2, glass_y[1], 2.16), "glass")
            self.box("shell", (x1, outside - .03, 0), (x2, outside + .02, .14), "pine_metal")
            self.box("shell", (x1, outside - .03, 2.16), (x2, outside + .02, head - jamb), "pine_metal")
            self.box("shell", (x1, outside - .03, .98), (x2, outside + .02, 1.06), "pine_metal")
        # Glazed transom above the door leaf, between head and leaf top.
        self.box("shell", (leaf_left, glass_y[0], 2.20),
                 (leaf_right, glass_y[1], 2.20 + .06), "pine_metal")
        self.box("shell", (leaf_left, glass_y[0], 2.26),
                 (leaf_right, glass_y[1], head - jamb), "glass")
        # Single centered oak leaf, sized to the opening between mullions.
        door_y = frame_back
        handle = Box((leaf_right - .14, door_y - .055, 1.00),
                     (leaf_right - .095, door_y - .005, 1.30), "brass")
        slab = Box((leaf_left, door_y - .04, .035),
                   (leaf_right, door_y + .04, 2.20), "oak_door")
        self.leaves.append(DoorLeaf(
            "residential_entrance", "shell", (leaf_left, door_y, 0),
            turn=math.pi / 2, parts=(slab, handle), street=True))

    def _walkup_entry_canopy(self):
        center = self.c
        outside = -self.t / 2
        self.box("shell", (center - 1.20, outside - .45, 2.55),
                 (center + 1.20, outside + .02, 2.65), "pine_metal")
        self.box("shell", (center - 1.20, outside - .45, 2.53),
                 (center + 1.20, outside + .02, 2.55), "roof_seam")
        self.box("shell", (center - .09, outside - .27, 2.48),
                 (center + .09, outside - .11, 2.51), "fixture_diffuser")
        self.box("shell", (center + .62, outside - .025, 1.72),
                 (center + .91, outside + .015, 1.90), "brass")

    def _walkup_french_guards(self, openings, floor_z):
        # Style card M4 / approved concept A: thin dark-pine Juliet guards on
        # every upper-floor front window, 0.95 m high, projecting 0.12 m from
        # the wall face, with 0.012 m vertical bars at about 0.11 m centres.
        # No projecting balcony slab and no thick square frame: the top and
        # bottom rails are slim 0.018 m members and the bottom rail rests on
        # the sill. The deeper roof_seam pine/charcoal finish gives the thin
        # sections enough contrast against the smoked glass to read in the
        # real D3D12 Viewer without inflating them beyond the concept.
        wall_face = -self.t / 2
        outer = wall_face - .12
        rail_h = rail_depth = .018
        bar_w = .012
        rail_y = (outer, outer + rail_depth)
        bar_y = (outer + (rail_depth - bar_w) / 2,
                 outer + (rail_depth + bar_w) / 2)
        return_y = (outer, wall_face - .002)
        blade_y = (outer + bar_w, wall_face - .002)
        for a, b, sill, _, kind in openings:
            if kind != "window":
                continue
            bottom = floor_z + sill + .015
            top = bottom + .95
            for low, high in ((bottom, bottom + rail_h), (top - rail_h, top)):
                self.box("shell", (a, rail_y[0], low),
                         (b, rail_y[1], high), "roof_seam")
                for x in (a, b):
                    self.box("shell", (x - bar_w / 2, return_y[0], low),
                             (x + bar_w / 2, return_y[1], high), "roof_seam")
            spans = max(1, round((b - a) / .11))
            for index in range(spans + 1):
                x = a + (b - a) * index / spans
                self.box("shell", (x - bar_w / 2, bar_y[0], bottom + rail_h),
                         (x + bar_w / 2, bar_y[1], top - rail_h), "roof_seam")
            # Thin full-height side blades complete the shallow projecting
            # Juliet cage (0.12 m deep) without any platform slab: the front
            # bar plane, slim side returns and side blades read as a guard
            # with real depth from 3/4 views.
            for x in (a, b):
                self.box("shell", (x - bar_w / 2, blade_y[0], bottom + rail_h),
                         (x + bar_w / 2, blade_y[1], top - rail_h), "roof_seam")

    def _walkup_central_axis(self, floor_z):
        width, height = .55, 1.85
        bottom = floor_z + (self.h - height) / 2
        face = -self.t / 2
        # Blind non-opening relief (no wall cut): a dark-pine frame projecting
        # within the locked 0.012-0.055 m envelope, a warm plaster backing
        # panel, a small warm lamp sliver and the three locked roof_seam
        # vertical bars at x = 7.20 +/- 0.16, reading as a narrow lit
        # stair-hall slot like concept A without cutting or opening the wall.
        jam = .05
        for x1, x2, z1, z2 in (
            (self.c - width / 2, self.c - width / 2 + jam, bottom, bottom + height),
            (self.c + width / 2 - jam, self.c + width / 2, bottom, bottom + height),
            (self.c - width / 2 + jam, self.c + width / 2 - jam, bottom, bottom + jam),
            (self.c - width / 2 + jam, self.c + width / 2 - jam,
             bottom + height - jam, bottom + height),
        ):
            self.box("shell", (x1, face - .055, z1), (x2, face - .012, z2), "pine_metal")
        self.box("shell",
                 (self.c - width / 2 + jam, face - .026, bottom + jam),
                 (self.c + width / 2 - jam, face - .020, bottom + height - jam),
                 "infill")
        self.box("shell",
                 (self.c - .06, face - .038, bottom + height - .24),
                 (self.c + .06, face - .030, bottom + height - .10),
                 "fixture_diffuser")
        for offset in (-.16, 0, .16):
            self.box("shell", (self.c + offset - .011, face - .050, bottom + jam),
                     (self.c + offset + .011, face - .038, bottom + height - jam),
                     "roof_seam")

    def _walkup_street_context(self):
        w = self.w
        self.box("shell", (-2, -2.20, -.12), (w + 2, 0, 0), "sidewalk_stone")
        self.box("shell", (-2, -3.0, -.08), (w + 2, -2.36, -.02), "road")
        self.box("shell", (-2, -2.36, -.02), (w + 2, -2.20, .14), "basalt")

        # K-41 programmatic broadleaf-young street tree replaces the revolved
        # placeholder; scale keeps the canopy clear of the facade plinth and
        # the outside route at y = -2.0.  It is exported as finish geometry, so
        # it is visual-only and adds no collision proxy.
        self.box("shell", (2.85, -1.85, .001), (4.35, -.45, .02), "soil")
        self.vegetation.append(VegetationPlacement(
            "broadleaf-young", (3.60, -1.10, .02), scale=.40))

        lamp_x, lamp_y = 11.50, -1.75
        self.box("shell", (lamp_x - .06, lamp_y - .06, .14),
                 (lamp_x + .06, lamp_y + .06, 4.45), "pine_metal")
        self.box("shell", (lamp_x - .03, lamp_y - .04, 4.35),
                 (lamp_x + .46, lamp_y + .04, 4.40), "pine_metal")
        self.box("shell", (lamp_x + .30, lamp_y - .11, 4.25),
                 (lamp_x + .52, lamp_y + .11, 4.34), "fixture_diffuser")

        rack_x, rack_y = 9.70, -1.55
        for x in (rack_x, rack_x + .82):
            self.box("shell", (x - .025, rack_y - .025, .02),
                     (x + .025, rack_y + .025, .72), "pine_metal")
        self.box("shell", (rack_x - .025, rack_y - .025, .68),
                 (rack_x + .845, rack_y + .025, .73), "pine_metal")

        # The planter sits in the facade furniture strip, not the sidewalk walking
        # band swept by the outside route along y = -2.0 (capsule radius 0.11 m).
        self.walkup_street_planter = ((13.05, -1.25, .02), (14.0, -.25, .46))
        self.box("shell", *self.walkup_street_planter, "basalt")
        self.box("shell", (13.09, -1.21, .46), (13.96, -.29, .47), "soil")
        # K-41 shrub-rounded sits on the planter soil, inside the planter
        # footprint and clear of the outside walking sweep.  The catalog mesh
        # keeps its authored origin above the lowest twigs, so ground the
        # visible bounds (origin - scale * mesh-min-z) on the soil top.
        from .vegetation import load_species
        mesh_min_z = load_species("shrub-rounded").bounds[0][2]
        self.vegetation.append(VegetationPlacement(
            "shrub-rounded", (13.525, -.75, .47 - .29 * mesh_min_z), scale=.29))

    def _walkup_hip_roof(self, eave_z):
        overhang, rise = .45, 2.24
        front_y, rear_y, ridge_y = -overhang, DEPTH + overhang, DEPTH / 2
        eave_run = ridge_y
        overhang_z = eave_z - rise * overhang / eave_run
        ridge_left, ridge_right = 2.20, self.w - 2.20
        left, right = -overhang, self.w + overhang
        vertices = (
            (left, front_y, overhang_z), (right, front_y, overhang_z),
            (ridge_right, ridge_y, eave_z + rise), (ridge_left, ridge_y, eave_z + rise),
            (right, rear_y, overhang_z), (left, rear_y, overhang_z),
        )
        faces = ((0, 1, 2, 3), (1, 4, 2), (5, 3, 2, 4), (0, 3, 5))
        self.chunks["shell"].append(PolygonMesh(vertices, faces, "pine_metal"))
        self.roof_profile = dict(
            type="shallow_hip_standing_seam", eave_z_m=eave_z,
            ridge_z_m=eave_z + rise, rise_m=rise, overhang_m=overhang,
            pitch_degrees=math.degrees(math.atan(rise / eave_run)),
            skylights=[(4.20, 3.25), (10.20, 3.25)])

        seams = []
        for eave_y in (front_y, rear_y):
            for x in [left + .45 + .50 * index
                      for index in range(int((right - left - .90) / .50) + 1)]:
                fraction = (x - left) / (right - left)
                ridge_x = ridge_left + fraction * (ridge_right - ridge_left)
                seams.append((
                    (x - .012, eave_y, overhang_z + .015),
                    (x + .012, eave_y, overhang_z + .015),
                    (ridge_x + .012, ridge_y, eave_z + rise + .015),
                    (ridge_x - .012, ridge_y, eave_z + rise + .015),
                ))
        self.chunks["shell"].append(_mesh_quads(seams, "roof_seam"))

        def roof_height(y):
            return overhang_z + (eave_z + rise - overhang_z) * \
                (y - front_y) / (ridge_y - front_y)

        glass_quads, frame_quads = [], []
        for center_x, center_y in self.roof_profile["skylights"]:
            x1, x2 = center_x - .40, center_x + .40
            y1, y2 = center_y - .55, center_y + .55
            z_offset = .025

            def point(x, y):
                return (x, y, roof_height(y) + z_offset)

            glass_quads.append((point(x1, y1), point(x2, y1),
                                point(x2, y2), point(x1, y2)))
            border = .035
            frame_quads.extend((
                (point(x1 - border, y1 - border), point(x2 + border, y1 - border),
                 point(x2, y1), point(x1, y1)),
                (point(x1, y2), point(x2, y2), point(x2 + border, y2 + border),
                 point(x1 - border, y2 + border)),
                (point(x1 - border, y1), point(x1, y1), point(x1, y2),
                 point(x1 - border, y2)),
                (point(x2, y1), point(x2 + border, y1), point(x2 + border, y2),
                 point(x2, y2)),
            ))
        self.chunks["shell"].append(_mesh_quads(glass_quads, "smoked_glass"))
        self.chunks["shell"].append(_mesh_quads(frame_quads, "pine_metal"))

    def homes(self, i, base, detail, balcony_doors=None, walkup=False):
        z, t = i * self.h, self.t
        if i or not walkup:
            self.wall(base, f"party{i}", "y", self.c, (0, CORE_FRONT), z, t, "partition")
            self.wall(base, f"lobby_front{i}", "x", CORE_FRONT,
                      (self.core_left, self.core_right), z, t, "partition")
        for unit in range(2):
            fixed_left, fixed_right = ((0, self.core_left) if unit == 0 else
                                       (self.core_right, self.w))
            front_left, front_right = (0, self.c) if unit == 0 else (self.c, self.w)
            if unit == 0:
                service_left, service_right = 0, self.core_left - 1.45
                hall_left, hall_right = service_right, self.core_left
            else:
                service_left, service_right = self.core_right + 1.45, self.w
                hall_left, hall_right = self.core_right, service_left
            hall_x = (hall_left + hall_right) / 2
            service_x = (service_left + service_right) / 2
            bedroom_x = (fixed_left + fixed_right) / 2
            service_wall = service_right if unit == 0 else service_left
            wet_split, bath_y, utility_y = 8.8, 7.75, 9.85
            living_end = random.Random(self.seed + unit).uniform(4.10, 4.50)
            prefix = f"home{i}_{unit}_"
            living_bounds = ((fixed_left, 0, fixed_right, living_end)
                             if walkup and i == 0 else (front_left, 0, front_right, living_end))
            kitchen_bounds = ((fixed_left, living_end, fixed_right, CORE_FRONT)
                              if walkup and i == 0 else
                              (front_left, living_end, front_right, CORE_FRONT))
            for kind, bounds, connects in (
                ("gallery", (hall_left, CORE_FRONT, hall_right, BEDROOM_START), f"landing{i}"),
                ("living", living_bounds, prefix + "kitchen"),
                ("kitchen", kitchen_bounds, prefix + "gallery"),
                ("bath", (service_left, CORE_FRONT, service_right, wet_split), prefix + "gallery"),
                ("utility", (service_left, wet_split, service_right, BEDROOM_START), prefix + "gallery"),
                ("bedroom", (fixed_left, BEDROOM_START, fixed_right, DEPTH), prefix + "gallery"),
            ):
                self.rooms.append(dict(id=prefix + kind, use=kind, unit=unit,
                                       floor=i, xy=bounds, connects=connects))

            for name, axis, line, span, openings in (
                ("front_join", "x", CORE_FRONT, (fixed_left, fixed_right), [self.door(hall_x)]),
                ("service", "y", service_wall, (CORE_FRONT, BEDROOM_START),
                 [self.door(bath_y), self.door(utility_y)]),
                ("wet_split", "x", wet_split, (service_left, service_right), []),
                ("bedroom_join", "x", BEDROOM_START, (fixed_left, fixed_right), [self.door(hall_x)]),
            ):
                swing = -1 if name == "front_join" or (name == "service" and unit == 1) else 1
                self.wall(base, prefix + name, axis, line, span, z, .15, "partition", openings,
                          swing=swing)

            landing = [(self.stair_x, CORE_ENTRY_Y, z)]
            if walkup:
                boundary = self.core_left if unit == 0 else self.core_right
                entry_x = boundary + (.25 if unit == 0 else -.25)
                landing.extend([(boundary, CORE_ENTRY_Y, z), (entry_x, CORE_ENTRY_Y, z),
                                (hall_x, CORE_ENTRY_Y, z)])
            else:
                landing.append((hall_x, CORE_ENTRY_Y, z))
            living_path = ([(hall_x, 5.3, z), (hall_x, 2.6, z), (hall_x, .45, z)]
                           if walkup else
                           [(hall_x, 5.3, z), (hall_x, 2.6, z),
                            (balcony_doors[unit], 2.6, z), (balcony_doors[unit], -.82, z)])
            for name, path in (
                ("living", living_path),
                ("bath", [(hall_x, bath_y, z), (service_x, bath_y, z)]),
                ("utility", [(hall_x, utility_y, z), (service_x, utility_y, z)]),
                ("bedroom", [(hall_x, 12.35, z), (bedroom_x, 12.35, z)]),
            ):
                path = landing + path
                self.route(prefix + name, path + list(reversed(path[:-1])))
            if (i == 1 and unit == 0 and
                    not (self.building_type == "walkup" and self.profile == "masonry")):
                for low, high in (
                    ((.45, 1.0, z), (2.35, 1.85, z + .82)),
                    ((.45, 5.75, z), (2.70, 6.35, z + .9)),
                    ((.45, 13.1, z), (1.95, 15.1, z + .55)),
                    ((.45, 6.8, z), (1.22, 7.4, z + .88)),
                ):
                    self.box(detail, low, high, "furniture")

        x = self.core_left + self.t / 2
        self.box(detail, (x, 8.82, z + .18), (x + .10, 9.46, z + .65), "fixture_body")

    def common_bounds(self, i):
        return (self.core_left, CORE_FRONT if i else 0, self.core_right, DEPTH)

    def check_zoning(self):
        for i in range(self.floors):
            common = self.common_bounds(i)
            zones = [common] + [r["xy"] for r in self.rooms if r["floor"] == i]
            for index, (x1, y1, x2, y2) in enumerate(zones):
                if not (0 <= x1 < x2 <= self.w and 0 <= y1 < y2 <= DEPTH):
                    raise ValueError(f"floor {i}: invalid zone bounds")
                if any(max(x1, a) < min(x2, c) and max(y1, b) < min(y2, d)
                       for a, b, c, d in zones[:index]):
                    raise ValueError(f"floor {i}: overlapping floor zones")
            gross = self.w * DEPTH
            total = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in zones)
            if not math.isclose(total, gross):
                raise ValueError(f"floor {i}: some floor area has no use")
            if i and (self.core_right - self.core_left) * (DEPTH - CORE_FRONT) / gross > MAX_UPPER_COMMON_SHARE:
                raise ValueError(f"floor {i}: common area exceeds the sample design budget")

    def bypass(self, i):
        z = i * self.h
        x = (self.core_left + self.t / 2 + .35 if self.passenger_lift
             else self.left - .75)
        if self.public_hall:
            # Pass the open hall door's leaf before turning toward its doorway.
            aisle = self.left - .35
            return [(x, STAIR_END + .65, z), (x, STAIR_START + .15, z),
                    (aisle, STAIR_START + .15, z), (aisle, CORE_ENTRY_Y, z),
                    (self.c, CORE_ENTRY_Y, z)]
        return [(x, STAIR_END + .65, z), (x, STAIR_START - .50, z),
                (self.stair_x, STAIR_START - .50, z)]

    def stair(self, i, open_side=False):
        z, chunk = i * self.h, f"stair{i}"
        steps = math.ceil(self.h / .18)
        run = (STAIR_END - STAIR_START) / steps
        rise = self.h / steps
        points = [(self.stair_x, STAIR_START - .35, z)]
        for k in range(steps):
            y = STAIR_START + k * run
            top = z + (k + 1) * rise
            self.box(chunk, (self.left, y, top - .23),
                     (self.right, y + run, top), "concrete")
            points.append((self.stair_x, y + run / 2, top))
        if open_side:
            rail_x = self.right - .06
            self.box(chunk, (rail_x - .025, STAIR_START, z + 1.07),
                     (rail_x + .025, STAIR_END, z + 1.13), "steel",
                     slope=self.h, slope_axis=1)
            upper = f"floor{i + 1}"
            self.box(upper, (rail_x - .025, STAIR_START, z + self.h + 1.02),
                     (rail_x + .025, STAIR_END, z + self.h + 1.08), "steel")
            count = math.ceil((STAIR_END - STAIR_START) / .14)
            for j in range(count):
                fraction = (j + .5) / count
                y = STAIR_START + fraction * (STAIR_END - STAIR_START)
                step_top = z + (min(int(fraction * steps), steps - 1) + 1) * rise
                self.box(chunk, (rail_x - .018, y - .018, step_top),
                         (rail_x + .018, y + .018, z + 1.10 + fraction * self.h),
                         "steel")
                self.box(upper, (rail_x - .018, y - .018, z + self.h),
                         (rail_x + .018, y + .018, z + self.h + 1.04), "steel")
        points.append((self.stair_x, STAIR_END + .65, (i + 1) * self.h))
        self.stairs.append(dict(id=chunk, lower=i, upper=i + 1, points=points))

    def route(self, name, points):
        self.routes.append((name, points))
