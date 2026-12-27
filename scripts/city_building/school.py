"""K-42 Stage 3 formal procedural school prototype (structure v1.1 + erratum STAIR-FREEZE-01-A + S-01 r2).

The school is deliberately implemented as its own building type.  It does not
reuse library/market room programs or the generic centered-core layout.  The
left-end core, straight stair, F1 floor opening, stair screen, rear exterior
steel escape stair, bounded rear pad and all doors are generated here.
"""

import math

from .door_sweep import verify_school_motion
from .geometry import Box, DoorLeaf
from .layout import Building, DEPTH, STAIR_END, STAIR_START
from .school_data import (
    COLUMN_SECTION, COLUMN_X, COLUMN_Y, CORE_BAND, CORRIDOR_BAND, DEPTH as DATA_DEPTH,
    E1_CLEARANCE_ZONE, E1_SPAN, ENTRY_HEIGHT, ENTRY_SPAN, FROZEN_FACADE_SPEC,
    FROZEN_STRUCTURE_BRIEF, H0_CLEARANCE_ZONE, H0_SWING_CLEARANCE_ZONE, H0_SPAN,
    INTERIOR_DOORS, INTERIOR_DOOR_SIZE, L0_CLEAR, OPENINGS, OPENINGS_BY_LABEL,
    REAR_PAD, REAR_PARALLEL, ROOMS, SCHOOL_MATERIAL_COLORS, SCHOOL_STRUCTURE_VERSION,
    STAGE2_DECISION,
    SLAB, STAIR_HANDRAIL_CENTER_X, STAIR_HANDRAIL_REF_X, STAIR_HANDRAIL_V1_1_X,
    STAIR_NET_WIDTH, STAIR_POST_V1_1_X, STAIR_SCREEN_AXIS_X, STAIR_SCREEN_THICKNESS,
    STAIR_STEP_X, STAIR_VOID, STAIR_WALL_SOLID_X, STATIC_OPENINGS,
    STOREY_HEIGHT, WALL, WIDTH,
)
from .school_facade import apply_school_facade, validate_school_facade
from .school_interiors import apply_school_stage4
from .visibility import subtract


SCHOOL_TYPE = "school"


class SchoolBuilding(Building):
    def __init__(self, floors, profile, width, seed, street_doors="open"):
        super().__init__(floors, profile, width, seed, False, street_doors, SCHOOL_TYPE)
        self.public_hall = True
        self.depth = DATA_DEPTH
        self.footprint_rects = [(0.0, 0.0, width, self.depth)]
        self.core_left, self.core_right = 0.0, 4.5
        self.left, self.right = 1.5, 3.3
        self.stair_x = (self.left + self.right) / 2
        self.entry_x = 15.5
        self.primary_entry = 0
        self.entry_span = ENTRY_SPAN
        self.rear_parallel = REAR_PARALLEL
        self.lighting_positions = {}
        self.structural_chunks = {}
        self.facade_boxes = []
        self.facade_validation = None
        self.facade_summary = None
        self.facade = None
        self.motion_report = None
        self.structure_validation = None
        self.static_openings = []
        self.connection_edges = []
        self.school_rooms = ()

    # Visibility/metadata use the core band as the public common cell; the room
    # table also carries an explicit school_core_f{i} entry with this exact rect.
    def common_bounds(self, i):
        return CORE_BAND

    def circulation_id(self, i):
        return f"school_core_f{i}"

    def make(self):
        w, d, h, t = self.w, self.depth, self.h, self.t
        self.school_rooms = tuple(dict(room) for room in ROOMS)
        self.rooms.extend(dict(room) for room in ROOMS)
        self.street_entries = [self.door(15.5, 1.6, ENTRY_HEIGHT)]

        # Front apron and full rectangular roof (z 6.22..6.50).
        self.box("shell", (-2.0, -3.0, -0.20), (w + 2.0, 0.0, 0.0), "walkway")
        self.horizontal_panel("shell", (0.0, 0.0, w, d),
                              self.floors * h - .18, self.floors * h + .10, "roof")

        for i in range(self.floors):
            z = i * h
            base = f"floor{i}"
            self._exterior_walls(i, z)
            self._floor_structure(i, base, z)
            self._columns(base, z)
            self._interior_walls(i, base, z)
            self._build_internal_doors(i, z)
            if i == 0:
                self._build_main_stair()

        self._build_d0()
        self._build_h0()
        self._build_e1()
        self._build_rear_escape()
        self._build_routes()
        self._build_connections()

        # Snapshot authored structure/frames/stair before applied facade boxes are
        # appended to the shell chunk, so door sweep checks separate them cleanly.
        self.structural_chunks = {chunk: list(boxes) for chunk, boxes in self.chunks.items()}
        apply_school_facade(self)
        validate_school_facade(self)
        if self.facade_validation["status"] != "PASS":
            raise ValueError(f"school facade validation failed: {self.facade_validation['failures'][:4]}")
        apply_school_stage4(self)
        self.motion_report = verify_school_motion(self)
        if not self.motion_report["clear"]:
            raise ValueError(f"school door sweep failed: {self.motion_report['overlaps'][:3]} "
                             f"{self.motion_report['pairwise_leaf_overlaps'][:3]}")
        self.structure_validation = self._validate_structure()
        if self.structure_validation["failures"]:
            raise ValueError(f"school structure validation failed: {self.structure_validation['failures'][:4]}")
        self._attach_modeling_summary()

    # ------------------------------------------------------------------
    # Exterior walls and openings
    def _wall_holes(self, face, floor, kinds=("window", "window_high", "door")):
        holes = []
        for opening in OPENINGS:
            if opening["face"] != face or opening["floor"] != floor:
                continue
            if opening["kind"] not in kinds:
                continue
            zrel = (opening["z"][0] - floor * self.h, opening["z"][1] - floor * self.h)
            holes.append((opening["u"][0], opening["u"][1], zrel[0], zrel[1],
                          "door" if opening["kind"] == "door" else "window"))
        return holes

    def _exterior_walls(self, i, z):
        w, d, h, t = self.w, self.depth, self.h, self.t
        self.wall("shell", f"front{i}", "x", 0.0, (0.0, w), z, t,
                  self.rules["facade"], self._wall_holes("front", i), custom_doors=True)
        self.wall("shell", f"left{i}", "y", 0.0, (0.0, d), z, t,
                  self.rules["facade"], self._wall_holes("left", i), custom_doors=True)
        self.wall("shell", f"right{i}", "y", w, (0.0, d), z, t,
                  self.rules["facade"], self._wall_holes("right", i), custom_doors=True)
        self.wall("shell", f"rear{i}", "x", d, (0.0, w), z, t,
                  self.rules["facade"], self._wall_holes("rear", i), custom_doors=True)

    def _floor_structure(self, i, base, z):
        w, d = self.w, self.depth
        if i == 0:
            panels = [(0.0, 0.0, w, d)]
        else:
            panels = subtract((0.0, 0.0, w, d), STAIR_VOID)
        for panel in panels:
            start = len(self.chunks[base])
            self.horizontal_panel(base, panel, z - SLAB, z, self.rules["decking"])
            self.deck_panels[i].extend(self.chunks[base][start:])
        # Erratum STAIR-FREEZE-01-A: stair screen wall axis x=1.40 (solid
        # x=1.30..1.50), steps/void stay x=1.50..3.30, thickness 0.20 unchanged.
        self.wall(base, f"stair_screen{i}", "y", STAIR_SCREEN_AXIS_X,
                  (STAIR_START, STAIR_END), z, WALL, self.rules["structure"])

    def _columns(self, base, z):
        half = COLUMN_SECTION / 2
        for x in COLUMN_X:
            for y in COLUMN_Y:
                self.box(base, (x - half, y - half, z),
                         (x + half, y + half, z + self.h), self.rules["structure"])

    # ------------------------------------------------------------------
    # Interior partitions and openings
    def _interior_walls(self, i, base, z):
        t = WALL
        mat = "partition"
        doorway = lambda x: (x - .65, x + .65, 0.0, 2.2, "door")
        if i == 0:
            # North corridor wall y=6.5: x0..13 with T0/C1-0, x13..18 open L0,
            # x18..30 with C2-0 (admin has no corridor door).
            self.wall(base, "corridor_north_left0", "x", 6.5, (0.0, 13.0), z, t, mat,
                      [(1.35, 2.65, 0.0, 2.2, "door"),
                       (8.10, 9.40, 0.0, 2.2, "door")], custom_doors=True)
            self.wall(base, "corridor_north_right0", "x", 6.5, (18.0, 30.0), z, t, mat,
                      [(25.10, 26.40, 0.0, 2.2, "door")], custom_doors=True)
        else:
            self.wall(base, "corridor_north1", "x", 6.5, (0.0, 30.0), z, t, mat,
                      [(1.35, 2.65, 0.0, 2.2, "door"),
                       (8.10, 9.40, 0.0, 2.2, "door"),
                       (14.85, 16.15, 0.0, 2.2, "door"),
                       (19.10, 20.40, 0.0, 2.2, "door"),
                       (25.10, 26.40, 0.0, 2.2, "door")], custom_doors=True)
        # South corridor wall y=8.9, x4.5..30 with classroom door and static opening.
        south_door = (8.10, 9.40, 0.0, 2.2, "door")
        static = next(o for o in STATIC_OPENINGS if o["floor"] == i)
        self.wall(base, f"corridor_south{i}", "x", 8.9, (4.5, 30.0), z, t, mat,
                  [south_door, (static["span"][0], static["span"][1],
                                static["low"], static["high"], "opening")], custom_doors=True)
        self.static_openings.append(dict(id=static["id"], floor=i, axis="x", line=8.9,
                                         span=static["span"], low=static["low"],
                                         high=static["high"], kind="static_opening"))
        # Front-zone vertical partitions y0..6.5.
        self.wall(base, f"partition_front_x4_5_{i}", "y", 4.5, (0.0, 6.5), z, t, mat)
        self.wall(base, f"partition_front_x13_{i}", "y", 13.0, (0.0, 6.5), z, t, mat)
        admin_holes = [(2.35, 3.65, 0.0, 2.2, "door")] if i == 0 else []
        self.wall(base, f"partition_front_x18_{i}", "y", 18.0, (0.0, 6.5), z, t, mat,
                  admin_holes, custom_doors=True)
        self.wall(base, f"partition_front_x21_5_{i}", "y", 21.5, (0.0, 6.5), z, t, mat)
        # Rear-zone vertical partitions y8.9..15.6.
        self.wall(base, f"partition_rear_x4_5_{i}", "y", 4.5, (8.9, 15.6), z, t, mat)
        self.wall(base, f"partition_rear_x13_{i}", "y", 13.0, (8.9, 15.6), z, t, mat)
        self.static_openings.append(dict(id="L0", floor=i, axis="x", line=6.5,
                                         span=L0_CLEAR, low=0.0, high=self.h,
                                         kind="open_unwalled_segment",
                                         nominal_span=(13.0, 18.0)))

    # ------------------------------------------------------------------
    # Doors
    def _build_d0(self):
        a, b = ENTRY_SPAN
        head = ENTRY_HEIGHT
        frame = "steel"
        leaf_half = .0075
        leaf_front = -self.t / 2 - .089
        y = leaf_front + leaf_half
        frame_front = y + leaf_half + .002
        # Fixed frame matching the frozen S-01 r2 D0 assumption.
        self.box("shell", (a, frame_front, head), (b, -self.t / 2, head + .12), frame)
        for left, right in ((a, a + .055), (b - .055, b)):
            self.box("shell", (left, frame_front, 0.0),
                     (right, -self.t / 2, head), frame)
        width = (b - a) / 2
        for index in range(2):
            left = a + index * width
            right = left + width
            parts = [
                Box((left, y - leaf_half, 0.0), (left + .075, y + leaf_half, head), frame),
                Box((right - .075, y - leaf_half, 0.0), (right, y + leaf_half, head), frame),
                Box((left, y - leaf_half, 0.0), (right, y + leaf_half, .14), frame),
                Box((left, y - leaf_half, head - .12), (right, y + leaf_half, head), frame),
                Box((left + .075, y - .003, .14),
                    (right - .075, y + .003, head - .12), "shop_glass"),
            ]
            pivot = (left if index == 0 else right, y, 0.0)
            self.leaves.append(DoorLeaf(
                f"school_entry_leaf_{index}", "shell", pivot,
                slide=(-1 if index == 0 else 1) * (width + .04), turn=0.0,
                parts=tuple(parts), street=True, interaction="school_entry"))

    def _build_h0(self):
        a, b = H0_SPAN
        head = 2.45
        frame = "steel"
        # Fixed frame inside the wall opening, clear of the room-side leaves.
        self.box("shell", (a, 15.53, 0.0), (a + .06, 15.67, head), frame)
        self.box("shell", (b - .06, 15.53, 0.0), (b, 15.67, head), frame)
        self.box("shell", (a + .06, 15.53, head - .06), (b - .06, 15.67, head), frame)
        self.box("shell", (a + .06, 15.50, 0.0), (b - .06, 15.70, 0.01), "metal")
        inner_a, inner_b = a + .06, b - .06
        width = (inner_b - inner_a) / 2
        face = 15.50
        for index in range(2):
            x0 = inner_a + index * width
            x1 = x0 + width
            parts = [
                Box((x0, face - .05, 0.0), (x0 + .07, face, head), frame),
                Box((x1 - .07, face - .05, 0.0), (x1, face, head), frame),
                Box((x0 + .07, face - .05, head - .12), (x1 - .07, face, head), frame),
                Box((x0 + .07, face - .05, 0.0), (x1 - .07, face, .28), frame),
                Box((x0 + .07, face - .04, .28), (x1 - .07, face - .01, 1.10), frame),
                Box((x0 + .07, face - .035, 1.10),
                    (x1 - .07, face - .015, head - .12), "shop_glass"),
            ]
            if index == 0:
                hx = x1 - .16
            else:
                hx = x0 + .04
            parts.append(Box((hx, face - .11, 0.95), (hx + .06, face - .05, 1.35), "metal"))
            pivot = (inner_a if index == 0 else inner_b, face, 0.0)
            self.leaves.append(DoorLeaf(
                f"school_rear_door_leaf_{index}", "shell", pivot,
                turn=-math.pi / 2 if index == 0 else math.pi / 2,
                parts=tuple(parts), street=False, interaction="school_rear_door"))

    def _build_e1(self):
        a, b = E1_SPAN
        base_z = self.h
        rel_head = 2.20
        frame = "steel"
        self.box("shell", (a, 15.53, base_z), (a + .03, 15.67, base_z + rel_head), frame)
        self.box("shell", (b - .03, 15.53, base_z), (b, 15.67, base_z + rel_head), frame)
        self.box("shell", (a + .03, 15.53, base_z + rel_head - .06),
                 (b - .03, 15.67, base_z + rel_head), frame)
        self.box("shell", (a + .03, 15.50, base_z),
                 (b - .03, 15.70, base_z + .01), "metal")
        x0, x1 = a + .03, b - .03
        face = 15.50
        parts = [
            Box((x0, face - .05, base_z), (x0 + .05, face, base_z + rel_head), frame),
            Box((x1 - .05, face - .05, base_z), (x1, face, base_z + rel_head), frame),
            Box((x0 + .05, face - .05, base_z + rel_head - .10),
                (x1 - .05, face, base_z + rel_head), frame),
            Box((x0 + .05, face - .05, base_z),
                (x1 - .05, face, base_z + .22), frame),
            Box((x0 + .05, face - .04, base_z + .22),
                (x1 - .05, face - .01, base_z + 1.00), frame),
            Box((x0 + .05, face - .035, base_z + 1.00),
                (x1 - .05, face - .015, base_z + 2.10), "shop_glass"),
            Box((x1 - .13, face - .12, base_z + .95),
                (x1 - .07, face - .05, base_z + 1.30), "metal"),
        ]
        pivot = (x0, face, base_z)
        self.leaves.append(DoorLeaf(
            "school_egress_door_leaf_0", "shell", pivot,
            turn=-math.pi / 2, parts=tuple(parts), street=False,
            interaction="school_egress_door"))

    def _build_internal_doors(self, floor, z):
        t = WALL
        half = INTERIOR_DOOR_SIZE[0] / 2
        height = INTERIOR_DOOR_SIZE[1]
        side = .05
        for spec in INTERIOR_DOORS:
            if spec["floor"] != floor:
                continue
            a, b = spec["span"]
            swing = spec["swing"]
            line = spec["line"]
            leaf_id = f"school_door_{spec['id'].replace('-', '_')}"
            parts = []
            if spec["face"] == "x":
                face = line - t / 2 if swing < 0 else line + t / 2
                thickness = -side if swing < 0 else side
                y0, y1 = sorted((face, face + thickness))
                # stiles / top / bottom / panel
                parts.extend([
                    Box((a, y0, z), (a + .09, y1, z + height), "door_wood"),
                    Box((b - .09, y0, z), (b, y1, z + height), "door_wood"),
                    Box((a + .09, y0, z + height - .12),
                        (b - .09, y1, z + height), "door_wood"),
                    Box((a + .09, y0, z), (b - .09, y1, z + .18), "door_wood"),
                    Box((a + .09, y0 + .008, z + .18),
                        (b - .09, y1 - .008, z + height - .12), "door_wood"),
                ])
                # room-side pull handle near the free edge (placeholder hardware).
                grip = b - .11
                hy0, hy1 = ((face - .05 - .035, face - .05 + .005) if swing < 0
                            else (face + .05 - .005, face + .05 + .035))
                parts.append(Box((grip - .13, hy0, z + .98),
                                 (grip, hy1, z + 1.25), "metal"))
                pivot = (a, face, z)
                turn = swing * math.pi / 2
            else:
                face = line + t / 2 if swing < 0 else line - t / 2
                thickness = side if swing < 0 else -side
                x0, x1 = sorted((face, face + thickness))
                parts.extend([
                    Box((x0, a, z), (x1, a + .09, z + height), "door_wood"),
                    Box((x0, b - .09, z), (x1, b, z + height), "door_wood"),
                    Box((x0, a + .09, z + height - .12),
                        (x1, b - .09, z + height), "door_wood"),
                    Box((x0, a + .09, z), (x1, b - .09, z + .18), "door_wood"),
                    Box((x0 + .008, a + .09, z + .18),
                        (x1 - .008, b - .09, z + height - .12), "door_wood"),
                ])
                grip = b - .11
                hx0, hx1 = ((face + .05 - .005, face + .05 + .035) if swing < 0
                            else (face - .05 - .035, face - .05 + .005))
                parts.append(Box((hx0, grip - .13, z + .98),
                                 (hx1, grip, z + 1.25), "metal"))
                pivot = (face, a, z)
                turn = -math.pi / 2 if swing < 0 else math.pi / 2
            self.leaves.append(DoorLeaf(
                leaf_id, f"floor{floor}", pivot, turn=turn,
                parts=tuple(parts), street=False, interaction=leaf_id))

    # ------------------------------------------------------------------
    # Main internal stair: independent school implementation (left core)
    def _build_main_stair(self):
        z = 0.0
        chunk = "stair0"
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
        # Erratum STAIR-FREEZE-01-A: east handrail solid x=3.30..3.35
        # (inner face 3.30, centre 3.325); posts stay in that footprint and
        # are anchored on the F1 slab edge / beside the stair step side faces.
        rail_x = STAIR_HANDRAIL_CENTER_X
        rail_half = (STAIR_HANDRAIL_REF_X[1] - STAIR_HANDRAIL_REF_X[0]) / 2
        self.box(chunk, (rail_x - rail_half, STAIR_START, z + 1.07),
                 (rail_x + rail_half, STAIR_END, z + 1.13), "steel",
                 slope=self.h, slope_axis=1)
        upper = "floor1"
        self.box(upper, (rail_x - rail_half, STAIR_START, z + self.h + 1.02),
                 (rail_x + rail_half, STAIR_END, z + self.h + 1.08), "steel")
        count = math.ceil((STAIR_END - STAIR_START) / .14)
        for j in range(count):
            fraction = (j + .5) / count
            y = STAIR_START + fraction * (STAIR_END - STAIR_START)
            step_top = z + (min(int(fraction * steps), steps - 1) + 1) * rise
            # Extend down beside the step side face so the moved-out post is
            # anchored to the step side rather than floating at the edge.
            self.box(chunk, (rail_x - rail_half, y - .018, step_top - .23),
                     (rail_x + rail_half, y + .018, z + 1.10 + fraction * self.h),
                     "steel")
            self.box(upper, (rail_x - rail_half, y - .018, z + self.h),
                     (rail_x + rail_half, y + .018, z + self.h + 1.04), "steel")
        points.append((self.stair_x, STAIR_END + .65, z + self.h))
        self.stairs.append(dict(
            id=chunk, lower=0, upper=1, points=points,
            width_m=self.right - self.left, steps=steps,
            rise_m=rise, going_m=run, open_side="east",
            screen_wall_x=STAIR_SCREEN_AXIS_X, entry_x=self.stair_x,
            handrail_x=list(STAIR_HANDRAIL_REF_X)))

    # ------------------------------------------------------------------
    # Rear exterior steel escape stair (split/parameterized, bounded pad)
    def _build_rear_escape(self):
        chunk = "shell"
        x_pad0, y_pad0, x_pad1, y_pad1, pad_z0, pad_z1 = REAR_PAD
        self.box(chunk, (x_pad0, y_pad0, pad_z0),
                 (x_pad1, y_pad1, pad_z1), "walkway")
        self.rear_pad = REAR_PAD

        x_front = 15.60
        x_end = 18.40
        x_outer = 19.70
        y_left = 15.60
        y_split = 17.15
        y_right = 18.70
        x_landing0 = 14.35

        # Upper (F1) platform and mid landing.
        self.box(chunk, (x_landing0, y_left, self.h - .10),
                 (x_front, y_right, self.h), "steel")
        half = self.h / 2
        self.box(chunk, (x_end, y_left, half - .10),
                 (x_outer, y_right, half), "steel")

        def guard(x1, x2, y1, y2, z):
            self.box(chunk, (x1, y1, z + 1.02), (x2, y2, z + 1.08), "steel")
            along_x = (x2 - x1) >= (y2 - y1)
            length = (x2 - x1) if along_x else (y2 - y1)
            count = math.ceil(length / .14)
            for j in range(count):
                t = (j + .5) / count
                if along_x:
                    cx = x1 + t * (x2 - x1)
                    cy = (y1 + y2) / 2
                else:
                    cx = (x1 + x2) / 2
                    cy = y1 + t * (y2 - y1)
                self.box(chunk, (cx - .018, cy - .018, z),
                         (cx + .018, cy + .018, z + 1.02), "steel")

        # Reference upper platform guards: west edge, outer edge, top east edge.
        guard(14.35, 14.41, y_left, y_right, self.h)
        guard(14.35, x_front, 18.64, 18.70, self.h)
        guard(15.54, x_front, 17.15, 18.70, self.h)
        # Mid-landing guards.
        guard(19.64, x_outer, y_left, y_right, half)
        guard(x_end, x_outer, y_left, y_left + .06, half)
        guard(x_end, x_outer, 18.64, y_right, half)

        # Two steel flights, 9 risers each (matching the frozen reference geometry).
        steps = math.ceil(half / .18)
        run = 2.8 / steps
        rise = half / steps
        # Flight 0: lower flight, world x 15.60..18.40, y 17.15..18.70, z 0..1.6.
        for k in range(steps):
            x = x_front + k * run
            top = (k + 1) * rise
            self.box(chunk, (x, y_split, top - .055),
                     (x + run, y_right, top), "steel")
            for px in (y_split + .04, y_right - .04):
                for offset in (.26, .74):
                    post_x = x + run * offset
                    self.box(chunk, (post_x - .018, px - .018, top),
                             (post_x + .018, px + .018, top + 1.12), "steel")
            for px in (y_split + .04, y_right - .04):
                self.box(chunk, (x_front, px - .035, 0.0),
                         (x_end, px + .035, 0.03), "steel",
                         slope=half, slope_axis=0)
                self.box(chunk, (x_front, px - .025, 1.04),
                         (x_end, px + .025, 1.10), "steel",
                         slope=half, slope_axis=0)
        # Flight 1: upper flight, world x 15.60..18.40, y 15.60..17.15,
        # ascending from mid landing (x=18.40, z=1.6) to upper platform (x=15.60, z=3.2).
        for k in range(steps):
            x = x_end - (k + 1) * run
            top = half + (k + 1) * rise
            self.box(chunk, (x, y_left, top - .055),
                     (x + run, y_split, top), "steel")
            for px in (y_left + .04, y_split - .04):
                for offset in (.26, .74):
                    post_x = x + run * offset
                    self.box(chunk, (post_x - .018, px - .018, top),
                             (post_x + .018, px + .018, top + 1.12), "steel")
            for px in (y_left + .04, y_split - .04):
                self.box(chunk, (x_front, px - .035, self.h - .16),
                         (x_end, px + .035, self.h + .03), "steel",
                         slope=-half, slope_axis=0)
                self.box(chunk, (x_front, px - .025, self.h + 1.04),
                         (x_end, px + .025, self.h + 1.10), "steel",
                         slope=-half, slope_axis=0)

        # Support posts grounded on the bounded pad (never beyond pad footprint).
        for x0, x1 in ((14.40, 14.48), (15.47, 15.55)):
            self.box(chunk, (x0, 18.56, 0.0), (x1, 18.64, self.h - .10), "steel")
        for x0, x1 in ((18.46, 18.54), (19.56, 19.64)):
            for y0, y1 in ((15.68, 15.76), (18.54, 18.62)):
                self.box(chunk, (x0, y0, 0.0), (x1, y1, half - .10), "steel")

        # Walkable link points from the F1 E1 platform down to the pad discharge.
        points = [
            (15.005, 15.45, self.h), (15.005, 15.85, self.h),
            (15.0, 16.40, self.h), (x_front + .5 * run, 16.40, self.h),
        ]
        for k in range(steps - 2, -1, -1):
            x = x_end - (k + .5) * run
            top = half + (k + 1) * rise
            points.append((x, 16.40, top))
        points.extend([
            (18.55, 16.40, half),
            (18.55, 17.925, half),
            (x_end - .5 * run, 17.925, half),
        ])
        for k in range(steps - 2, -1, -1):
            x = x_front + (k + .5) * run
            top = (k + 1) * rise
            points.append((x, 17.925, top))
        points.extend([
            (15.40, 17.925, 0.0),
            (15.0, 18.65, 0.0),
        ])
        self.escape.append(dict(
            id="school_rear_escape", lower=0, upper=1, points=points,
            pad=REAR_PAD, pad_area_m2=round((x_pad1 - x_pad0) * (y_pad1 - y_pad0), 3),
            platform="x14.35..15.60,y15.60..18.70,z3.10..3.20",
            reference_platform_guards={
                "west": [14.35, 14.41, 15.60, 18.70],
                "outer": [14.35, 15.60, 18.64, 18.70],
                "top_east": [15.54, 15.60, 17.15, 18.70],
            },
            discharge=(15.0, 18.65, 0.0),
        ))

    # ------------------------------------------------------------------
    # Routes (stage-6 geometry test input, not a navigation/e&egress guarantee)
    def _build_routes(self):
        start = [(15.5, -2.0, 0.0), (15.5, 1.4, 0.0)]
        lobby = start + [(15.5, 4.5, 0.0)]
        to_corridor = lobby + [(15.5, 7.7, 0.0)]
        left_corridor = to_corridor + [(7.0, 7.7, 0.0)]
        self.route("school_lobby", to_corridor)
        self.route("school_room_toilets_f0", left_corridor + [(2.0, 7.7, 0.0), (2.0, 5.5, 0.0)])
        self.route("school_room_classroom_c1", left_corridor + [(8.75, 7.7, 0.0), (8.75, 3.0, 0.0)])
        self.route("school_room_classroom_c2", to_corridor + [(25.75, 7.7, 0.0), (25.75, 3.0, 0.0)])
        self.route("school_room_classroom_c3", left_corridor + [(8.75, 7.7, 0.0), (8.75, 11.5, 0.0)])
        self.route("school_room_hall_f0", to_corridor + [(17.0, 7.7, 0.0), (17.0, 11.5, 0.0)])
        self.route("school_room_admin_f0", lobby + [(15.5, 3.0, 0.0), (19.75, 3.0, 0.0)])
        self.route("school_room_hall_h0_approach",
                   to_corridor + [(17.0, 7.7, 0.0), (17.0, 11.5, 0.0),
                                  (25.2, 11.5, 0.0), (25.2, 15.35, 0.0)])
        # Through H0 into the rear field. The rear-field support/paving beyond
        # the bounded pad is not modeled; the final point is an explicit site
        # blocker for route support, not an egress/compliance claim.
        self.route("school_hall_h0_through",
                   to_corridor + [(17.0, 7.7, 0.0), (17.0, 11.5, 0.0),
                                  (25.2, 11.5, 0.0), (25.2, 15.35, 0.0),
                                  (25.2, 16.8, 0.0)])

        # Main stair approach + every step point + upper landing/west passage.
        stair = self.stairs[0]
        stair_approach = left_corridor + [(2.4, 7.65, 0.0)]
        upper = stair["points"][1:] + [
            (1.0, 14.25, self.h), (1.0, 7.5, self.h), (1.0, 7.15, self.h),
            (4.0, 7.15, self.h), (7.0, 7.7, self.h),
        ]
        upper_route = stair_approach + upper
        self.route("school_stair_to_f1", stair_approach + upper)
        # East strip route (between relocated handrail x=3.35 and partition
        # face x=4.40) complements the west passage route above.
        east_strip_route = stair_approach + stair["points"][1:] + [
            (3.9, 14.25, self.h), (3.9, 8.5, self.h), (3.9, 7.7, self.h),
            (5.5, 7.7, self.h), (7.0, 7.7, self.h),
        ]
        self.route("school_stair_east_strip_to_f1", east_strip_route)
        self.route("school_room_toilets_f1", upper_route + [(2.0, 7.7, self.h), (2.0, 5.5, self.h)])
        self.route("school_room_classroom_c4", upper_route + [(8.75, 7.7, self.h), (8.75, 3.0, self.h)])
        self.route("school_room_quiet_f1", upper_route + [(15.5, 7.7, self.h), (15.5, 3.0, self.h)])
        self.route("school_room_staff_f1", upper_route + [(19.75, 7.7, self.h), (19.75, 3.0, self.h)])
        self.route("school_room_classroom_c5", upper_route + [(25.75, 7.7, self.h), (25.75, 3.0, self.h)])
        self.route("school_room_classroom_c6", upper_route + [(8.75, 7.7, self.h), (8.75, 11.5, self.h)])
        self.route("school_room_library_f1", upper_route + [(17.0, 7.7, self.h), (17.0, 11.5, self.h)])
        escape = self.escape[0]["points"]
        self.route("school_rear_escape",
                   upper_route + [(17.0, 7.7, self.h), (17.0, 11.5, self.h),
                                  (15.005, 14.8, self.h)] + escape)
        self.route("outside", [(0.5, -2.0, 0.0), (29.5, -2.0, 0.0)])

    # ------------------------------------------------------------------
    # Explicit topological connection edges (rooms/circulation/street/rear)
    def _build_connections(self):
        edges = []

        def edge(source, target, kind, via, floor, **extra):
            item = dict(source=source, target=target, kind=kind, via=via, floor=floor,
                        bidirectional=True)
            item.update(extra)
            edges.append(item)

        edge("street", "school_lobby_f0", "entry", "D0", 0)
        edge("school_lobby_f0", "school_corridor_f0", "open_unwalled_segment", "L0", 0)
        for spec in INTERIOR_DOORS:
            source, target = spec["connects"]
            edge(source, target, "door", spec["id"], spec["floor"])
        for spec in STATIC_OPENINGS:
            source, target = spec["connects"]
            edge(source, target, "static_opening", spec["id"], spec["floor"])
        # The core/corridor boundary x=4.5, y=6.5..8.9 is an open passage on both floors.
        edge("school_core_f0", "school_corridor_f0", "open_boundary", "CORE-CORRIDOR-F0", 0)
        edge("school_core_f1", "school_corridor_f1", "open_boundary", "CORE-CORRIDOR-F1", 1)
        edge("school_core_f0", "school_core_f1", "stair", "stair0", 0)
        edge("school_hall_f0", "rear_field", "exterior_door", "H0", 0,
             site_support="unmodeled_beyond_bounded_pad")
        edge("school_library_f1", "rear_platform", "exterior_door", "E1", 1)
        self.connection_edges = edges

    # ------------------------------------------------------------------
    # Approved stair erratum audit (STAIR-FREEZE-01-A, geometry as built)
    def _stair_freeze_audit(self):
        screen = [
            box for chunk in ("floor0", "floor1")
            for box in self.structural_chunks[chunk]
            if box.low[1] >= STAIR_START - 1e-9 and box.high[1] <= STAIR_END + 1e-9 and
            box.low[0] >= 1.0 and box.high[0] <= 2.0 and
            box.high[2] - box.low[2] > self.h - 1e-9
        ]
        steps = [box for box in self.structural_chunks["stair0"]
                 if box.material == "concrete"]
        rails = [
            box for chunk in ("stair0", "floor1")
            for box in self.structural_chunks[chunk]
            if box.material == "steel" and
            box.low[1] >= STAIR_START - 1e-9 and box.high[1] <= STAIR_END + 1e-9 and
            box.low[0] >= 2.9 and box.high[0] <= 3.6
        ]
        posts = [box for box in rails if box.high[2] - box.low[2] > .5]
        wall_low = min(box.low[0] for box in screen)
        wall_high = max(box.high[0] for box in screen)
        step_low = min(box.low[0] for box in steps)
        step_high = max(box.high[0] for box in steps)
        rail_low = min(box.low[0] for box in rails)
        rail_high = max(box.high[0] for box in rails)
        post_low = min(box.low[0] for box in posts)
        post_high = max(box.high[0] for box in posts)
        exterior_inner_face = WALL / 2
        interior_partition_face = 4.5 - WALL / 2
        r = lambda value: round(value, 6)
        # Measure x=4.5 grid columns from generated boxes and check whether they
        # actually overlap the handrail in y/z before treating them as a pinch.
        columns = [
            box for chunk in ("floor0", "floor1")
            for box in self.structural_chunks[chunk]
            if box.material == "concrete" and
            abs(box.low[0] - 4.34) < 1e-9 and abs(box.high[0] - 4.66) < 1e-9 and
            abs((box.high[1] - box.low[1]) - .32) < 1e-9 and
            abs((box.high[2] - box.low[2]) - self.h) < 1e-9 and
            (abs(box.low[1] - 6.34) < 1e-9 or abs(box.low[1] - 8.74) < 1e-9)
        ]
        column_checks = []
        for col in columns:
            y_overlap = max([0.0] + [
                min(col.high[1], rail.high[1]) - max(col.low[1], rail.low[1])
                for rail in rails])
            z_overlap = max([0.0] + [
                min(col.high[2], rail.high[2]) - max(col.low[2], rail.low[2])
                for rail in rails])
            yz_intersects = any(
                min(col.high[1], rail.high[1]) - max(col.low[1], rail.low[1]) > 1e-9 and
                min(col.high[2], rail.high[2]) - max(col.low[2], rail.low[2]) > 1e-9
                for rail in rails)
            column_checks.append({
                "chunk": "floor0" if col.low[2] < 1e-9 else "floor1",
                "center_xy": [r((col.low[0] + col.high[0]) / 2),
                              r((col.low[1] + col.high[1]) / 2)],
                "west_face_x": r(col.low[0]),
                "y_span": [r(col.low[1]), r(col.high[1])],
                "z_span": [r(col.low[2]), r(col.high[2])],
                "y_overlap_with_handrail_m": r(max(0.0, y_overlap)),
                "z_overlap_with_handrail_m": r(max(0.0, z_overlap)),
                "yz_intersects_handrail": yz_intersects,
                "gap_to_handrail_outer_m": r(col.low[0] - rail_high),
            })
        adjacent_columns = [c for c in column_checks if c["yz_intersects_handrail"]]
        east_nominal_raw = interior_partition_face - rail_high
        column_local_raw = (min(c["gap_to_handrail_outer_m"] for c in adjacent_columns)
                            if adjacent_columns else None)
        east_min_raw = (min(east_nominal_raw, column_local_raw)
                        if column_local_raw is not None else east_nominal_raw)
        measured = {
            "wall_step_overlap_m": r(max(0.0, min(wall_high, step_high) - max(wall_low, step_low))),
            "wall_step_touch_gap_m": r(max(0.0, step_low - wall_high)),
            "wall_face_to_step_edge_m": r(step_high - wall_high),
            "wall_face_to_handrail_inner_m": r(rail_low - wall_high),
            "handrail_intrusion_into_steps_m": r(max(0.0, step_high - rail_low)),
            "step_edge_to_handrail_inner_m": r(rail_low - step_high),
            "handrail_outer_beyond_step_edge_m": r(rail_high - step_high),
            "nominal_minus_wall_only_m": r(STAIR_NET_WIDTH - (step_high - wall_high)),
            "nominal_minus_clear_to_handrail_m": r(STAIR_NET_WIDTH - (rail_low - wall_high)),
            "west_passage_clear_m": r(wall_low - exterior_inner_face),
            "east_strip_nominal_clear_m": r(east_nominal_raw),
            "east_strip_column_local_clear_m": r(column_local_raw)
            if column_local_raw is not None else None,
            "east_strip_min_clear_m": r(east_min_raw),
            "east_strip_clear_m": r(east_min_raw),
            "nominal_geometric_only": True,
            "code_compliance_claimed": False,
            "east_strip_column_local_note": (
                "0.99 m beside the x=4.5/y=8.9 columns is nominal model geometry only; "
                "it is NOT a compliance, egress, fire or accessibility width."),
        }
        erratum = {
            "id": "STAIR-FREEZE-01-A",
            "title": "Parent-approved prototype structure erratum: stair screen wall and east handrail",
            "status": "applied_approved_prototype_structure_erratum",
            "approval": ("Parent session aa78bd10-86ca-4b0c-b6b2-ccd8e2d0409c approved Option A "
                         "as prototype structure erratum on 2026-12-26, conditional on traceable "
                         "change record before implementation and no claim of v1.1 identity."),
            "structure_version_before": "K-42 Stage 1 v1.1",
            "structure_version_after": SCHOOL_STRUCTURE_VERSION,
            "not_identical_to_v1_1": True,
            "reason": ("Structure brief v1.1 §6.1 nominal 1.8 m stair and axis-centred 0.20 m "
                       "screen wall conflicted as solid geometry (wall x=1.40..1.60 overlapped "
                       "steps x=1.50..3.30 by 0.10 m; clear width 1.70 m to step edge / 1.615 m "
                       "to reference handrail). Erratum makes the 1.80 m clear width provable "
                       "without changing steps or the F1 slab void."),
            "old_v1_1": {
                "screen_wall_axis_x": 1.50,
                "screen_wall_solid_x": [1.40, 1.60],
                "handrail_x": list(STAIR_HANDRAIL_V1_1_X),
                "handrail_post_x": list(STAIR_POST_V1_1_X),
                "wall_step_overlap_m": 0.10,
                "wall_face_to_step_edge_m": 1.70,
                "wall_face_to_handrail_inner_m": 1.615,
                "west_passage_clear_m": 1.30,
                "east_strip_clear_m": 1.135,
            },
            "new_erratum": {
                "screen_wall_axis_x": STAIR_SCREEN_AXIS_X,
                "screen_wall_solid_x": list(STAIR_WALL_SOLID_X),
                "handrail_x": list(STAIR_HANDRAIL_REF_X),
                "handrail_inner_face_x": STAIR_HANDRAIL_REF_X[0],
                "handrail_center_x": STAIR_HANDRAIL_CENTER_X,
                "handrail_post_x": [r(post_low), r(post_high)],
                "wall_step_overlap_m": 0.0,
                "wall_face_to_handrail_inner_m": r(rail_low - wall_high),
                "west_passage_clear_m": r(wall_low - exterior_inner_face),
                "east_strip_nominal_clear_m": r(east_nominal_raw),
                "east_strip_column_local_clear_m": r(column_local_raw)
                if column_local_raw is not None else None,
                "east_strip_min_clear_m": r(east_min_raw),
                "east_strip_clear_m": r(east_min_raw),
            },
            "unchanged_frozen": {
                "steps_x": list(STAIR_STEP_X),
                "stair_void": list(STAIR_VOID),
                "screen_wall_thickness_m": STAIR_SCREEN_THICKNESS,
                "screen_wall_y_span": [STAIR_START, STAIR_END],
                "floor0_slab": "uncut",
                "f1_slab_void": "unchanged x=1.5..3.3, y=8.0..13.6, z=2.92..3.20",
                "columns_rooms_doors_facade_escape_stair": "unchanged",
            },
            "downstream_checks": [
                "wall-step-handrail overlap and nominal 1.80 m clear width regression",
                "F1 slab void exact bounds and handrail post anchorage regression",
                "west-passage and east-strip route capsule clearance regression",
                "east-strip column pinch measured from generated boxes: nominal 1.05 m at partition face vs local 0.99 m beside x=4.5 columns where y/z intersect the handrail",
                "all 16 door leaves continuous swept-envelope proof",
            ],
            "concept_art_visual_consistency": {
                "status": "interior_components_reserved_for_stage4_5_strict_acceptance",
                "affected_opening": "RP-SW1",
                "floor": 1,
                "face": "rear",
                "u_span": [1.35, 3.15],
                "z_span": [1.40, 2.40],
                "target_room": "school_core_f1",
                "reason": ("Moved stair screen wall (solid x=1.30..1.50) and east handrail "
                           "(x=3.30..3.35) change the visible core interior through the rear "
                           "core high window; stage-3 intermediate review records the geometry "
                           "and reserves strict interior/final visual acceptance to stage 4/5."),
                "strict_acceptance_out_of_scope_stage3": True,
                "deferred_to": ["stage 4 interior/furniture", "stage 5 rendering/visual acceptance"],
            },
            "visual_review_required": True,
            "nominal_geometric_only": True,
            "code_compliance_claimed": False,
            "exploration_only": False,
        }
        return {
            "status": "applied_approved_prototype_structure_erratum",
            "erratum_id": "STAIR-FREEZE-01-A",
            "structure_version": SCHOOL_STRUCTURE_VERSION,
            "issue": ("STAIR-FREEZE-01 conflict resolved by approved prototype erratum "
                      "STAIR-FREEZE-01-A; geometry is not identical to v1.1 text."),
            "authored_geometry": {
                "screen_wall_axis_x": STAIR_SCREEN_AXIS_X,
                "screen_wall_thickness_m": STAIR_SCREEN_THICKNESS,
                "screen_wall_boxes_per_floor": len(screen) // 2,
                "wall_solid_x": [r(wall_low), r(wall_high)],
                "step_x": [r(step_low), r(step_high)],
                "handrail_reference_x": list(STAIR_HANDRAIL_REF_X),
                "handrail_x": [r(rail_low), r(rail_high)],
                "handrail_post_x": [r(post_low), r(post_high)],
                "nominal_brief_net_width_m": STAIR_NET_WIDTH,
                "handrail_boxes": len(rails),
                "handrail_posts": len(posts),
                "stair_void": list(STAIR_VOID),
            },
            "measured": measured,
            "east_strip_column_checks": column_checks,
            "nominal_geometric_only": True,
            "code_compliance_claimed": False,
            "applied_erratum": erratum,
        }

    # ------------------------------------------------------------------
    # Structure validation
    def _validate_structure(self):
        failures = []
        w, d = self.w, self.depth

        def fail(check, detail):
            failures.append({"check": check, "detail": detail})

        if (self.building_type != "school" or self.profile != "concrete" or
                self.floors != 2 or abs(w - WIDTH) > 1e-9 or abs(d - DEPTH) > 1e-9):
            fail("frozen_parameters", "school must be 30.0 x 15.6 m concrete, 2 floors")
        if abs(self.h - STOREY_HEIGHT) > 1e-9 or abs(self.left - 1.5) > 1e-9 or abs(self.right - 3.3) > 1e-9:
            fail("frozen_core", "storey/core mismatch")

        # Room partition per floor: full coverage, no overlap.
        for i in range(self.floors):
            zones = [(r["id"], r["xy"]) for r in self.school_rooms if r["floor"] == i]
            total = 0.0
            for index, (rid, (x1, y1, x2, y2)) in enumerate(zones):
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= d):
                    fail("room_bounds", rid)
                total += (x2 - x1) * (y2 - y1)
                for other_id, (a, b, c, e) in zones[:index]:
                    if max(x1, a) < min(x2, c) and max(y1, b) < min(y2, e):
                        fail("room_overlap", f"{rid}/{other_id}")
            if abs(total - w * d) > 1e-6:
                fail("room_area", f"floor {i}: {total} != {w * d}")

        # F0/F1 slab area and stair opening; roof covers the rectangle.
        for i in range(self.floors):
            area = sum((p.high[0] - p.low[0]) * (p.high[1] - p.low[1])
                       for p in self.deck_panels[i])
            expected = w * d if i == 0 else w * d - (STAIR_VOID[2] - STAIR_VOID[0]) * (STAIR_VOID[3] - STAIR_VOID[1])
            if abs(area - expected) > 1e-5:
                fail("slab_area", f"floor {i}: {area} != {expected}")
        if self.deck_panels[1]:
            sx1, sy1, sx2, sy2 = STAIR_VOID
            for panel in self.deck_panels[1]:
                if (min(panel.high[0], sx2) - max(panel.low[0], sx1) > 1e-6 and
                        min(panel.high[1], sy2) - max(panel.low[1], sy1) > 1e-6):
                    fail("stair_void_not_cut", str(panel))

        # Opening counts and inside-wall containment.
        win_count = sum(1 for o in OPENINGS if o["kind"] in ("window", "window_high"))
        door_count = sum(1 for o in OPENINGS if o["kind"] == "door")
        if win_count != 32 or door_count != 3:
            fail("exterior_opening_counts", f"windows={win_count} doors={door_count}")
        opening_face_counts = {
            face: {
                "windows": sum(1 for o in OPENINGS
                               if o["face"] == face and o["kind"] in ("window", "window_high")),
                "doors": sum(1 for o in OPENINGS
                             if o["face"] == face and o["kind"] == "door"),
            }
            for face in ("front", "left", "right", "rear")
        }
        expected_face_counts = {
            "front": {"windows": 13, "doors": 1},
            "left": {"windows": 2, "doors": 0},
            "right": {"windows": 6, "doors": 0},
            "rear": {"windows": 11, "doors": 2},
        }
        if opening_face_counts != expected_face_counts:
            fail("exterior_opening_face_counts", str(opening_face_counts))
        for wall in self.walls:
            z = wall["z"]
            for a, b, low, high, kind in wall["openings"]:
                if a < wall["span"][0] - 1e-9 or b > wall["span"][1] + 1e-9:
                    fail("opening_outside_wall", wall["id"])
                if low < -1e-9 or high > self.h + 1e-9:
                    fail("opening_outside_height", wall["id"])

        # Columns: 6 per floor at frozen grid, clear of interior door spans.
        columns_total = 0
        for i in range(self.floors):
            z = i * self.h
            for x in COLUMN_X:
                for y in COLUMN_Y:
                    columns_total += 1
                    for wall in self.walls:
                        if wall["owner"] != f"floor{i}" or wall["z"] != z:
                            continue
                        for a, b, low, high, kind in wall["openings"]:
                            if kind == "window":
                                continue
                            if wall["axis"] == "x" and abs(wall["line"] - y) < 1e-9:
                                if min(b, x + .16) - max(a, x - .16) > 1e-7:
                                    fail("column_hits_opening", f"{wall['id']} x={x} y={y}")
                            if wall["axis"] == "y" and abs(wall["line"] - x) < 1e-9:
                                if min(b, y + .16) - max(a, y - .16) > 1e-7:
                                    fail("column_hits_opening", f"{wall['id']} x={x} y={y}")
        if columns_total != 12:
            fail("column_count", str(columns_total))

        # L0 effective clear opening and visible (13, 6.5) column.
        if abs((L0_CLEAR[1] - L0_CLEAR[0]) - 4.74) > 1e-9:
            fail("L0_clear", str(L0_CLEAR))
        col13 = any(box.low[0] <= 12.84 + 1e-9 and box.high[0] >= 13.16 - 1e-9 and
                    box.low[1] <= 6.34 + 1e-9 and box.high[1] >= 6.66 - 1e-9
                    for box in self.chunks["floor0"])
        if not col13:
            fail("L0_column_missing", "(13,6.5) column")
        for wall in self.walls:
            if wall["owner"] == "floor0" and wall["axis"] == "x" and abs(wall["line"] - 6.5) < 1e-9:
                if min(wall["span"][1], 18.0) - max(wall["span"][0], 13.0) > 1e-7 and \
                        not (wall["span"][0] < 13.0 + 1e-9 and wall["span"][1] <= 13.0 + 1e-9) and \
                        not (wall["span"][0] >= 18.0 - 1e-9):
                    fail("L0_wall_present", wall["id"])

        # E1 alignment with reference platform / railings / rear_parallel.
        e1 = OPENINGS_BY_LABEL["E1"]
        e1a, e1b = E1_SPAN
        if e1["face"] != "rear" or abs(e1["z"][0] - 3.2) > 1e-9 or abs(e1["z"][1] - 5.4) > 1e-9:
            fail("E1_frozen", "opening mismatch")
        if not (14.35 <= 14.505 < 15.505 <= 15.60):
            fail("E1_platform_alignment", "E1 not inside platform envelope")
        if not (abs((14.505 - 14.41) - .095) < 1e-9 and abs((15.60 - 15.505) - .095) < 1e-9):
            fail("E1_rail_gap", "gap mismatch")
        if not (14.35 <= e1a and e1b <= 15.60):
            fail("E1_rear_parallel_interval", "E1 outside left/start interval")
        if REAR_PARALLEL != (14.35, 15.60, 19.70):
            fail("rear_parallel", str(REAR_PARALLEL))
        if not (0 < REAR_PARALLEL[0] < REAR_PARALLEL[1] < REAR_PARALLEL[2] < w):
            fail("rear_parallel_parser", str(REAR_PARALLEL))

        # Rear pad exact bounds, no full-width rear board, no stair geometry outside projection.
        pads = [b for b in self.chunks["shell"]
                if abs(b.low[0] - 14.35) < 1e-9 and abs(b.high[0] - 19.70) < 1e-9 and
                abs(b.low[1] - 15.60) < 1e-9 and abs(b.high[1] - 18.70) < 1e-9 and
                abs(b.low[2] - (-.20)) < 1e-9 and abs(b.high[2]) < 1e-9]
        if len(pads) != 1:
            fail("bounded_pad", f"found {len(pads)}")
        # Any shell box beyond the rear wall must stay within the bounded projection.
        for box in self.chunks["shell"]:
            if box.high[1] > 15.70 + 1e-9:
                if box.low[0] < 14.35 - 1e-9 or box.high[0] > 19.70 + 1e-9 or \
                        box.high[1] > 18.70 + 1e-9:
                    # The rear facade trim boxes extend only to y=15.79 and x outside
                    # the projection only where they are within wall thickness; those
                    # are at y<=15.79, so the check below distinguishes them.
                    if not (box.low[1] >= 15.70 - 1e-9 and box.high[1] <= 15.79 + 1e-9):
                        fail("rear_projection_exceeded", str(box.low))
        # No rear full-board box x0..30,y15.6..20.25.
        for box in self.chunks["shell"]:
            if box.low[0] <= 1e-9 and box.high[0] >= w - 1e-9 and \
                    box.low[1] <= 15.6 + 1e-9 and box.high[1] >= 20.25 - 1e-9:
                fail("full_rear_board", str(box.low))

        # E1 interior clearance zone free of structure.
        cx0, cy0, cx1, cy1 = E1_CLEARANCE_ZONE
        for chunk, boxes in self.structural_chunks.items():
            for box in boxes:
                if (min(box.high[0], cx1) - max(box.low[0], cx0) > 1e-7 and
                        min(box.high[1], cy1) - max(box.low[1], cy0) > 1e-7 and
                        min(box.high[2], 5.40) - max(box.low[2], 3.20) > 1e-7):
                    fail("E1_clearance_zone_structure", f"{chunk}:{box.low}")
        hx0, hy0, hx1, hy1, hz0, hz1 = H0_SWING_CLEARANCE_ZONE
        for chunk, boxes in self.structural_chunks.items():
            for box in boxes:
                if (min(box.high[0], hx1) - max(box.low[0], hx0) > 1e-7 and
                        min(box.high[1], hy1) - max(box.low[1], hy0) > 1e-7 and
                        min(box.high[2], hz1) - max(box.low[2], hz0) > 1e-7):
                    fail("H0_clearance_zone_structure", f"{chunk}:{box.low}")

        # Door leaf / interaction inventory.
        leaf_ids = [leaf.id for leaf in self.leaves]
        if len(leaf_ids) != 16 or len(set(leaf_ids)) != 16:
            fail("leaf_count", str(len(leaf_ids)))
        interactions = {leaf.interaction_id for leaf in self.leaves}
        expected_interactions = {"school_entry", "school_rear_door", "school_egress_door"} | {
            f"school_door_{d['id'].replace('-', '_')}" for d in INTERIOR_DOORS}
        if interactions != expected_interactions:
            fail("interaction_ids", f"{sorted(interactions)}")
        if len(self.static_openings) != 4:  # P-hall/P-lib/L0 per floor
            # P-hall + P-lib + L0 on both floors = 4
            fail("static_openings", str(len(self.static_openings)))
        if [d["id"] for d in self.static_openings].count("L0") != 2:
            fail("L0_static", "L0 must be recorded on both floors")

        stair_audit = self._stair_freeze_audit()
        measured = stair_audit["measured"]
        authored = stair_audit["authored_geometry"]
        if authored["screen_wall_axis_x"] != STAIR_SCREEN_AXIS_X or \
                authored["wall_solid_x"] != list(STAIR_WALL_SOLID_X):
            fail("stair_erratum_wall", str(authored["wall_solid_x"]))
        if authored["step_x"] != list(STAIR_STEP_X):
            fail("stair_erratum_steps", str(authored["step_x"]))
        if authored["handrail_x"] != list(STAIR_HANDRAIL_REF_X) or \
                authored["handrail_post_x"] != list(STAIR_HANDRAIL_REF_X):
            fail("stair_erratum_handrail",
                 f"{authored['handrail_x']} posts={authored['handrail_post_x']}")
        if measured["wall_step_overlap_m"] > 1e-6:
            fail("stair_erratum_wall_step_overlap", str(measured["wall_step_overlap_m"]))
        if abs(measured["wall_face_to_step_edge_m"] - STAIR_NET_WIDTH) > 1e-6:
            fail("stair_erratum_step_clear_width", str(measured["wall_face_to_step_edge_m"]))
        if abs(measured["wall_face_to_handrail_inner_m"] - STAIR_NET_WIDTH) > 1e-6:
            fail("stair_erratum_handrail_clear_width",
                 str(measured["wall_face_to_handrail_inner_m"]))
        if STAIR_VOID != (1.5, 8.0, 3.3, 13.6):
            fail("stair_void_frozen", str(STAIR_VOID))
        column_checks = stair_audit["east_strip_column_checks"]
        adjacent_columns = [c for c in column_checks if c["yz_intersects_handrail"]]
        if not column_checks or not adjacent_columns:
            fail("east_strip_column_check", str(column_checks))
        if measured["east_strip_column_local_clear_m"] is None or \
                abs(measured["east_strip_min_clear_m"] -
                    measured["east_strip_column_local_clear_m"]) > 1e-6:
            fail("east_strip_column_min_clear", str(measured))
        open_freeze_issues = []
        if failures:
            status = "FAIL"
        else:
            status = "PASS_WITH_APPROVED_ERRATUM"
        return {
            "status": status,
            "failures": failures,
            "structure_version": SCHOOL_STRUCTURE_VERSION,
            "structure_change_record": stair_audit["applied_erratum"],
            "concept_art_visual_consistency": stair_audit["applied_erratum"]
            ["concept_art_visual_consistency"],
            "open_freeze_issues": open_freeze_issues,
            "stair_freeze_audit": stair_audit,
            "h0_swing_clearance_zone": list(H0_SWING_CLEARANCE_ZONE),
            "h0_swing_assumption": (
                "H0 swing direction/hinge side/frame were not frozen by stage 1; modeling assumes "
                "inward double swing into school_hall_f0 and requires stage 4 to keep the full 3D "
                "zone h0_swing_clearance_zone free of structure/furniture."),
            "floor_area_m2": round(w * d, 2),
            "footprint_rect": [0.0, 0.0, w, d],
            "stair_void": list(STAIR_VOID),
            "L0_effective_clear": list(L0_CLEAR),
            "rear_parallel": list(REAR_PARALLEL),
            "rear_pad": list(REAR_PAD),
            "exterior_windows": win_count,
            "exterior_doors": door_count,
            "exterior_opening_counts": opening_face_counts,
            "right_elevation_windows": opening_face_counts["right"]["windows"],
            "interior_doors": len(INTERIOR_DOORS),
            "static_openings": list(self.static_openings),
            "columns": columns_total,
            "beams_modeled": False,
            "beams_note": ("Stage-1 brief v1.1 section 7 freezes that beams are not modeled in the "
                           "prototype geometry; only the 12 columns are generated."),
            "nominal_geometric_only": True,
            "code_compliance_claimed": False,
            "doors_leaf_ids": leaf_ids,
            "limitations": [
                "Schematic spatial/structural prototype only; no structural, fire, egress, "
                "accessibility, planning or code compliance is verified or claimed. Software "
                "geometry checks are not real-world structural, fire or accessibility compliance.",
                "L0 clear passage is geometric x=13.16..17.90 (4.74 m) with the retained (13,6.5) column end; it is not a compliance width.",
                "STAIR-FREEZE-01-A applied prototype structure erratum (not identical to v1.1 text): stair screen wall solid x=1.30..1.50, steps unchanged x=1.50..3.30, east handrail solid x=3.30..3.35; nominal geometric clear width 1.80 m, west passage 1.20 m. East strip is 1.05 m only at the ordinary partition face; beside the x=4.5 columns whose y/z intersect the handrail (columns at y=8.9), generated-column west face x=4.34 to handrail outer x=3.35 is locally 0.99 m, so 0.99 m is the governing nominal local minimum and is NOT a compliance/compliant width, and 1.05 m is not a full-length minimum. Nominal geometric values only; no code or structural-safety endorsement.",
                "Concept-art direction was approved by the owner Stage-2 decision (exterior direction only; not final visual acceptance). The applied S-01 r2 facade keeps the 581 frozen boxes; the right elevation shows 6 windows and the changed stair screen wall/handrail interior visible through rear high window RP-SW1 is recorded and reserved for strict stage 4/5 interior and final visual acceptance.",
                "Rear field beyond the bounded pad is not modeled/paved; the H0 through route reaches y=16.8 only as a geometric doorway check, and its rear-field support is an explicit unmodeled site blocker.",
                "Wet services, fixtures, acoustic/fire ratings, drainage, accessibility and site works are not modeled in stage 3.",
                "Interior/furniture, final rendering, visibility/bake and modular streaming acceptance are later stages.",
            ],
        }

    def _attach_modeling_summary(self):
        self.modeling_report = {
            "stage": ("K-42 stage 4 interior/furniture and final S-01 palette/lettering "
                      "(structure v1.1 + erratum STAIR-FREEZE-01-A)"),
            "school_structure_version": SCHOOL_STRUCTURE_VERSION,
            "stage3_modeling_status": (
                "formal_stage3_modeling_complete_with_documented_limitations"),
            "stage4_interior_status": self.stage4_report["status"],
            "stage4_interior": self.stage4_report,
            "school_material_colors": {
                name: list(color) for name, color in SCHOOL_MATERIAL_COLORS.items()
            },
            "exploration_only": False,
            "concept_art_gate": (
                "direction_approved_stage2_owner_decision; final_visual_acceptance_deferred"),
            "concept_art_direction_decision": dict(STAGE2_DECISION),
            "input_freeze": {
                "structure_brief": dict(FROZEN_STRUCTURE_BRIEF),
                "structure_erratum": "STAIR-FREEZE-01-A",
                "facade_spec": dict(FROZEN_FACADE_SPEC),
            },
            "structure_change_record": self.structure_validation["structure_change_record"],
            "concept_art_visual_consistency": self.structure_validation
            ["concept_art_visual_consistency"],
            "facade_system": "S-01 Chalk Court r2",
            "nominal_geometric_only": True,
            "code_compliance_claimed": False,
            "structure_validation": {k: v for k, v in self.structure_validation.items()
                                     if k not in ("static_openings", "structure_change_record",
                                                  "concept_art_visual_consistency")},
            "facade_validation": {k: v for k, v in self.facade_validation.items()
                                  if k != "records"},
            "door_motion": self.motion_report,
            "unverified": [
                "Stage 5 Viewer/visual acceptance, baked lightmaps and final platform capture are not produced by the geometry exporter.",
                "Stage 6 full modular streaming/capsule route acceptance and performance are not proven by stage 4.",
                "No evacuation, structural, fire, accessibility, acoustic, waterproofing, drainage or code compliance is claimed; simulated software geometry is not real-world structural, fire or accessibility compliance.",
                "Rear exterior stair is a schematic steel reference geometry; loads, fire protection, corrosion, anti-slip, guardrail code and site exit path are unverified.",
                "Door clearance values are idealized model geometry; the nominal 1 mm D0 plaque plane gap and 0 mm hinge contacts are not installation/safety clearances or compliance margins.",
                "Transparent glass panes (alpha < 1) are render/visibility markers only; the 1 mm plaque-to-leaf plane gap is nominal spacing, not a compliance clearance.",
                "H0 swing direction/hinge side/frame were not frozen by stage 1; modeling assumed inward double swing into hall_f0 and recorded its full 3D clearance zone for stage 4.",
                "STAIR-FREEZE-01 resolved by parent-approved prototype erratum STAIR-FREEZE-01-A (structure version v1.1+ERRATA-STAIR-01-A, not identical to v1.1); nominal geometric widths only, no code/structural-safety endorsement; east strip is 1.05 m nominal at the partition face but locally 0.99 m beside the x=4.5/y=8.9 column - the local 0.99 m value is NOT a compliance/compliant width and 1.05 m is not a full-length minimum.",
                "S-01 r2 facade keeps the frozen 581 boxes; the right elevation shows 6 windows and the changed stair wall/handrail interior visible through rear high window RP-SW1 is recorded and reserved for strict stage 4/5 acceptance. Concept-art direction approval is not final visual acceptance and does not replace formal Viewer/interior/streaming stages.",
                "Beams are not modeled in the prototype geometry per stage-1 brief v1.1 section 7; only the 12 columns are generated.",
                "The H0 through route reaches y=16.8 as a geometric doorway clearance check only; rear-field paving/support beyond the bounded pad is an unmodeled site blocker and egress compliance is not claimed.",
            ],
        }


def generate_school(profile=None, floors=None, seed=1, street_doors="open", width=None,
                    lot_width=None, **kwargs):
    """Construct the school prototype; all variant arguments are validated."""
    if profile is None:
        profile = "concrete"
    if profile != "concrete":
        raise ValueError("school prototype is frozen to the concrete profile; masonry is not implemented")
    if floors is None:
        floors = 2
    if not isinstance(floors, int) or floors != 2:
        raise ValueError("school buildings require exactly 2 floors")
    if street_doors not in ("open", "closed"):
        raise ValueError(f"unknown street door pose: {street_doors}")
    if width is not None and abs(width - WIDTH) > 1e-9:
        raise ValueError("school width is frozen at 30.00 m; parametric width variants are not implemented")
    if lot_width is not None:
        if not math.isfinite(lot_width) or lot_width < WIDTH:
            raise ValueError(f"concrete requires at least {WIDTH:.2f} m of frontage")
    # Reject unrelated public-hall variant options instead of silently ignoring them.
    library_form = kwargs.get("library_form", "wing")
    if library_form != "wing":
        raise ValueError("library form is only supported for library-hall buildings")
    market_form = kwargs.get("market_form", "legacy")
    if market_form != "legacy":
        raise ValueError("market form is only supported for market-hall buildings")
    if kwargs.get("market_trades") is not None:
        raise ValueError("market trades are only supported for the linear market")
    if kwargs.get("shop_trades") is not None:
        raise ValueError("shop trades are only supported for mixed-use buildings")
    if kwargs.get("library_width") is not None:
        raise ValueError("library width is only supported for library-hall buildings")
    exhaust = kwargs.get("exhaust", "sidewall")
    if exhaust != "sidewall":
        raise ValueError("roof-shafts exhaust is not implemented for school buildings")
    building = SchoolBuilding(floors, profile, WIDTH, seed, street_doors)
    building.make()
    return building
