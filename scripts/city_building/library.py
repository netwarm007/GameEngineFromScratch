"""Independent, bounded library layouts assembled from rectangular wings."""

import math

from .facade import apply_library_facade, library_openings, wall_holes
from .geometry import Box, DoorLeaf
from .interior import build_library_interior
from .layout import Building, DEPTH, STAIR_END, STAIR_START


class LibraryBuilding(Building):
    def __init__(self, floors, profile, width, seed, street_doors, form):
        super().__init__(floors, profile, width, seed, False, street_doors, "library-hall")
        self.form = form
        self.depth = DEPTH
        self.wing_width = 8.4 if form == "wing" else width
        self.footprint_rects = [(0, 0, width, 10.4), (0, 10.4, self.wing_width, self.depth)]
        self.core_left, self.core_right = 0, 4.5
        self.left, self.right = 1.5, 3.3
        self.stair_x = (self.left + self.right) / 2
        self.entry_x = 7.0
        self.primary_entry = 0
        self.lighting_positions = {}

    def common_bounds(self, i):
        return (0, 6.5, 4.5, self.depth)

    def primary_entry_leaves(self, entry):
        a, b, _, head, _ = entry
        width = (b - a) / 2
        modern = self.profile == "concrete"
        if modern:
            # Sliding leaves: 0.015 m slim steel-framed glass leaves at 0.089 m
            # front projection, on a 0.072 m jamb/header assembly confined to
            # the frozen opening width. The 1 mm rear clearance lets the open
            # leaf pass the 3 mm right-pilaster plaque without intersection
            # while all exterior door hardware stays within 0.09 m.
            frame = "steel"
            leaf_front = -self.t / 2 - .089
            leaf_half = .0075
            y = leaf_front + leaf_half
            frame_front = y + leaf_half + .002
            self.box("shell", (a, frame_front, head),
                     (b, -self.t / 2, head + .12), frame)
            for left, right in ((a, a + .055), (b - .055, b)):
                self.box("shell", (left, frame_front, 0),
                         (right, -self.t / 2, head), frame)
            for index in range(2):
                left = a + index * width
                right = left + width
                parts = [
                    Box((left, y - leaf_half, 0), (left + .075, y + leaf_half, head), frame),
                    Box((right - .075, y - leaf_half, 0), (right, y + leaf_half, head), frame),
                    Box((left, y - leaf_half, 0), (right, y + leaf_half, .14), frame),
                    Box((left, y - leaf_half, head - .12), (right, y + leaf_half, head), frame),
                    Box((left + .075, y - .003, .14),
                        (right - .075, y + .003, head - .12), "shop_glass"),
                ]
                pivot = (left if index == 0 else right, y, 0)
                self.leaves.append(DoorLeaf(
                    f"library_entry_leaf_{index}", "shell", pivot,
                    slide=(-1 if index == 0 else 1) * (width + .04),
                    turn=0, parts=tuple(parts), street=True, interaction="library_entry"))
            return
        y = .16
        frame = "door_wood"
        for index in range(2):
            left = a + index * width
            right = left + width
            parts = [
                Box((left - .008, y - .028, 0), (left + .075, y + .028, head), frame),
                Box((right - .075, y - .028, 0), (right + .008, y + .028, head), frame),
                Box((left, y - .028, 0), (right, y + .028, .9), frame),
                Box((left, y - .028, head - .12), (right, y + .028, head), frame),
                Box((left + .075, y - .014, .9),
                    (right - .075, y + .014, head - .12), "shop_glass"),
            ]
            pivot = (left if index == 0 else right, y, 0)
            self.leaves.append(DoorLeaf(
                f"library_entry_leaf_{index}", "shell", pivot,
                slide=0,
                turn=math.pi / 2 if index == 0 else -math.pi / 2,
                parts=tuple(parts), street=True, interaction="library_entry"))

    def make(self):
        w, h, t, d = self.w, self.h, self.t, self.depth
        self.street_entries = [self.door(self.entry_x, 1.6, 2.45)]
        self.primary_entry_leaves(self.street_entries[0])
        self.box("shell", (-2, -3, -.20), (w + 2, 0, 0), "walkway")
        for rect in self.footprint_rects:
            self.horizontal_panel("shell", rect, self.floors * h - .18,
                                  self.floors * h + .10, "roof")
        openings = library_openings(self)
        for i in range(self.floors):
            z, base = i * h, f"floor{i}"
            holes = wall_holes(openings["front"][i])
            self.wall("shell", f"front{i}", "x", 0, (0, w), z, t,
                      self.rules["facade"], holes, custom_doors=True)
            if self.profile == "masonry":
                self.window_trim(0, z, holes, -1)
            self.wall("shell", f"left{i}", "y", 0, (0, d), z, t, self.rules["facade"])
            side_windows = wall_holes(openings["right"][i])
            self.wall("shell", f"right{i}", "y", w, (0, 10.4), z, t,
                      self.rules["facade"], side_windows)
            if self.profile == "masonry":
                self.window_trim(w, z, side_windows, 1, axis="y")
            rear_windows = wall_holes(openings["rear"][i])
            self.wall("shell", f"rear{i}", "x", d, (0, self.wing_width), z, t,
                      self.rules["facade"], rear_windows)
            if self.profile == "masonry":
                self.window_trim(d, z, rear_windows, 1)
            if self.form == "wing":
                recess_windows = wall_holes(openings["recess"][i])
                self.wall("shell", f"recess{i}", "x", 10.4, (self.wing_width, w),
                          z, t, self.rules["facade"], recess_windows)
                if self.profile == "masonry":
                    self.window_trim(10.4, z, recess_windows, 1)
                wing_windows = wall_holes(openings["wing_side"][i])
                self.wall("shell", f"wing_side{i}", "y", self.wing_width, (10.4, d),
                          z, t, self.rules["facade"], wing_windows)
                if self.profile == "masonry":
                    self.window_trim(self.wing_width, z, wing_windows, 1, axis="y")
            else:
                wing_windows = wall_holes(openings["right_rear"][i])
                self.wall("shell", f"right_rear{i}", "y", w, (10.4, d), z, t,
                          self.rules["facade"], wing_windows)
                if self.profile == "masonry":
                    self.window_trim(w, z, wing_windows, 1, axis="y")

            for rect in self.footprint_rects:
                cuts = [(self.left, STAIR_START, self.right, STAIR_END)] if i else []
                from .visibility import subtract
                panels = [rect]
                for cut in cuts:
                    panels = [part for panel in panels for part in subtract(panel, cut)]
                for panel in panels:
                    start = len(self.chunks[base])
                    self.horizontal_panel(base, panel, z - self.rules["slab"], z,
                                          self.rules["decking"])
                    self.deck_panels[i].extend(self.chunks[base][start:])
            self.wall(base, f"stair_screen{i}", "y", self.left,
                      (STAIR_START, STAIR_END), z, t, self.rules["structure"])
            for column in range(1, int((w - .5) / 4.5) + 1):
                x = 4.5 * column
                if x >= w - .5:
                    continue
                for y in (3.0, 9.8):
                    self.box(base, (x - .16, y - .16, z), (x + .16, y + .16, z + h),
                             self.rules["structure"])
            left_use = "library_staff" if i == 0 else "library_group_study"
            middle_use = "library_lobby" if i == 0 else "library_upper_hall"
            right_use = "library_children" if i == 0 else "library_quiet"
            self.rooms.extend([
                dict(id=left_use, use=left_use, floor=i, xy=(0, 0, 4.5, 6.5), connects=middle_use),
                dict(id=middle_use, use=middle_use, floor=i, xy=(4.5, 0, 10, 6.5), connects=f"landing{i}"),
                dict(id=right_use, use=right_use, floor=i, xy=(10, 0, w, 6.5), connects=middle_use),
                dict(id=f"library_reading{i}", use="library_reading", floor=i,
                     xy=(4.5, 6.5, w, 10.4), connects=middle_use),
                dict(id=f"library_wing{i}", use="library_stacks", floor=i,
                     xy=(4.5, 10.4, self.wing_width, d), connects=f"library_reading{i}"),
            ])
            self.wall(base, f"library_left_partition{i}", "y", 4.5, (0, 6.5),
                      z, t, "partition", [self.door(4.2, .65)])
            self.wall(base, f"library_left_rear{i}", "x", 6.5, (0, 4.5),
                      z, t, "partition")
            if i:
                self.wall(base, "library_quiet_partition", "y", 10, (0, 6.5),
                          z, t, "partition", [self.door(4.2, .65)])
                self.wall(base, "library_quiet_rear", "x", 6.5, (10, w),
                          z, t, "partition")
            if i + 1 < self.floors:
                self.stair(i, open_side=True)

        start = [(self.entry_x, -2, 0), (self.entry_x, 1.4, 0),
                 (self.entry_x, 7.15, 0), (self.stair_x, 7.15, 0),
                 (self.stair_x, STAIR_START - .35, 0)]
        upper = [(1.0, STAIR_END + .65, h), (1.0, STAIR_START - .50, h),
                 (1.0, 7.15, h), (7.0, 7.15, h), (7.0, 4.2, h)]
        path = start + self.stairs[0]["points"][1:] + upper
        self.route("library_quiet", path + [(11, 4.2, h)])
        self.route("library_study", path + [(7.0, 5.7, h), (7.0, 8.0, h)])
        self.route("library_children", start[:2] + [(7.0, 5.7, 0), (12, 5.7, 0)])
        self.route("library_wing", path + [(7.0, 5.7, h), (7.0, 12.0, h)])
        self.route("library_staff", start[:2] + [(7.0, 4.2, 0), (3.5, 4.2, 0)])
        self.route("library_group_study", path + [(3.5, 4.2, h)])
        build_library_interior(self)
        apply_library_facade(self)
