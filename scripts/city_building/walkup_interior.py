"""Interior fit-out and furniture for the approved masonry walk-up design.

Only the approved Warm Sandstone & Pine four-storey masonry walk-up
(``building_type == "walkup"`` and ``profile == "masonry"``) is furnished.
Mixed-use shops, public halls and the experimental concrete walk-up grammar
remain unchanged.

Every piece reuses the existing procedural materials and the existing
Box/Revolved primitives.  Decorative geometry is appended to the non-colliding
``detail<N>`` chunks, matching the generator's existing furniture convention,
so routes, collision, door leaves and lighting are untouched.
"""

from .geometry import Box, Revolved
from .layout import DEPTH, STAIR_END, STAIR_START


PARTITION = .15
CORE_FRONT = 6.5
WET_SPLIT = 8.8
BEDROOM_START = 11.0


class _Furnisher:
    def __init__(self, building):
        self.b = building
        self.records = []
        self.beds = []
        self.floor = 0
        self.unit = None
        self.room = None

    # -- emission helpers -------------------------------------------------
    def box(self, kind, low, high, material):
        if self.unit == 1:
            w = self.b.w
            low, high = (w - high[0], low[1], low[2]), (w - low[0], high[1], high[2])
        if not all(b > a for a, b in zip(low, high)):
            raise ValueError(f"{self.room}/{kind}: inverted or empty box {low}, {high}")
        self.b.chunks[f"detail{self.floor}"].append(Box(low, high, material))
        self.records.append(dict(
            floor=self.floor, unit=self.unit, room=self.room, kind=kind,
            material=material, bounds=(low[0], low[1], low[2], high[0], high[1], high[2])))

    def sloped(self, kind, low, high, material, slope):
        self.b.chunks[f"detail{self.floor}"].append(Box(low, high, material, slope, 1))
        self.records.append(dict(
            floor=self.floor, unit=self.unit, room=self.room, kind=kind,
            material=material, bounds=(low[0], low[1], low[2], high[0], high[1], high[2])))

    def revolved(self, kind, low, high, material, profile):
        if self.unit == 1:
            w = self.b.w
            low, high = (w - high[0], low[1], low[2]), (w - low[0], high[1], high[2])
        if not (high[0] > low[0] and high[1] > low[1] and high[2] > low[2]):
            raise ValueError(f"{self.room}/{kind}: inverted or empty revolved {low}, {high}")
        self.b.chunks[f"detail{self.floor}"].append(Revolved(low, high, material, profile))
        self.records.append(dict(
            floor=self.floor, unit=self.unit, room=self.room, kind=kind,
            material=material, bounds=(low[0], low[1], low[2], high[0], high[1], high[2])))

    def at(self, floor, unit, room):
        self.floor, self.unit, self.room = floor, unit, room

    def art_y(self, kind, x0, x1, y_face, inward, z0, z1, canvas, frame="oak_door"):
        """Framed rectangle on a wall parallel to X at ``y_face``."""
        ya, yb = sorted((y_face, y_face + inward * .03))
        self.box(kind, (x0, ya, z0), (x1, yb, z1), frame)
        ca, cb = sorted((y_face + inward * .03, y_face + inward * .034))
        self.box(kind, (x0 + .05, ca, z0 + .05), (x1 - .05, cb, z1 - .05), canvas)

    def art_x(self, kind, x_face, inward, y0, y1, z0, z1, canvas, frame="oak_door"):
        """Framed rectangle on a wall parallel to Y at ``x_face``."""
        xa, xb = sorted((x_face, x_face + inward * .03))
        self.box(kind, (xa, y0, z0), (xb, y1, z1), frame)
        ca, cb = sorted((x_face + inward * .03, x_face + inward * .034))
        self.box(kind, (ca, y0 + .05, z0 + .05), (cb, y1 - .05, z1 - .05), canvas)

    # -- rooms ------------------------------------------------------------
    def living(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_living")
        t = self.b.t
        side = t / 2 + .02          # outer side wall face + gap
        front = t / 2 + .03         # front wall face + gap
        # Woven rug anchoring the seating group.
        self.box("rug", (.55, .68, z + .006), (2.60, 3.20, z + .014), "bed_cover")
        # Sofa against the outer side wall, facing into the room.
        self.box("sofa", (side, 1.10, z + .12), (side + .84, 3.20, z + .42), "furniture")
        self.box("sofa", (side, 1.10, z + .42), (side + .18, 3.20, z + .92), "furniture")
        for y0 in (1.10, 3.04):
            self.box("sofa", (side, y0, z + .42), (side + .84, y0 + .16, z + .66), "furniture")
        for y0, y1 in ((1.28, 2.10), (2.18, 3.00)):
            self.box("sofa", (side + .19, y0, z + .42), (side + .79, y1, z + .52), "furniture")
        for y0 in (1.36, 2.48):
            self.box("sofa", (side + .21, y0, z + .55), (side + .29, y0 + .48, z + .86), "bed_cover")
        for x0, y0 in ((side + .06, 1.16), (side + .72, 1.16),
                       (side + .06, 3.06), (side + .72, 3.06)):
            self.box("sofa", (x0, y0, z), (x0 + .06, y0 + .06, z + .12), "oak_door")
        # Coffee table in front of the sofa.
        self.box("coffee_table", (1.44, 1.56, z + .36), (1.98, 2.74, z + .40), "timber")
        for x0, y0 in ((1.48, 1.60), (1.89, 1.60), (1.48, 2.65), (1.89, 2.65)):
            self.box("coffee_table", (x0, y0, z), (x0 + .05, y0 + .05, z + .36), "oak_door")
        self.box("coffee_table", (1.58, 1.98, z + .40), (1.84, 2.34, z + .43), "oak_door")
        self.box("coffee_table", (1.64, 2.08, z + .43), (1.80, 2.28, z + .47), "bed_cover")
        # Floor lamp at the window end of the sofa.
        self.box("floor_lamp", (.34, 3.47, z), (.62, 3.75, z + .025), "metal")
        self.box("floor_lamp", (.47, 3.60, z + .025), (.49, 3.62, z + 1.36), "brass")
        self.revolved("floor_lamp", (.30, 3.43, z + 1.34), (.66, 3.79, z + 1.66),
                      "limestone", ((.11, 1.34), (.18, 1.42), (.18, 1.66)))
        # Low console between the front windows, with restrained decor.
        self.box("console", (2.55, front, z), (4.10, front + .30, z + .74), "wainscot")
        self.box("console", (2.52, front - .02, z + .74), (4.13, front + .34, z + .78), "timber")
        for x0, x1 in ((2.62, 3.27), (3.38, 4.03)):
            self.box("console", (x0, front + .30, z + .10), (x1, front + .32, z + .66), "pine_metal")
            self.box("console", ((x0 + x1) / 2 - .09, front + .32, z + .50),
                     ((x0 + x1) / 2 + .09, front + .34, z + .53), "brass")
        self.box("console", (2.72, front + .05, z + .78), (3.04, front + .25, z + .86), "bed_cover")
        self.box("console", (2.76, front + .07, z + .86), (3.00, front + .23, z + .93), "wainscot")
        self.revolved("console", (3.56, front + .08, z + .78), (3.86, front + .38, z + 1.06),
                      "limestone", ((.08, .78), (.12, .90), (.10, 1.02), (.06, 1.06)))
        # Wall art: paired frames above the sofa and above the console.
        self.art_x("wall_art", t / 2, 1, 1.45, 2.10, z + 1.40, z + 2.00, "furniture")
        self.art_x("wall_art", t / 2, 1, 2.35, 3.00, z + 1.40, z + 2.00, "bed_cover")
        self.art_y("wall_art", 2.72, 3.22, t / 2, 1, z + 1.32, z + 1.92, "bed_cover")
        self.art_y("wall_art", 3.42, 3.92, t / 2, 1, z + 1.32, z + 1.92, "furniture")

    def kitchen(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_kitchen")
        t = self.b.t
        side = t / 2 + .02
        back = CORE_FRONT - PARTITION / 2 - .02   # 6.405, just clear of the wall face
        # Refrigerator in the outer corner.
        self.box("fridge", (side, 5.50, z), (side + .70, back + .02, z + 1.92), "steel")
        self.box("fridge", (side + .04, 5.47, z + .04), (side + .66, 5.50, z + 1.88), "steel")
        self.box("fridge", (side + .58, 5.42, z + .86), (side + .62, 5.47, z + 1.24), "brass")
        self.box("fridge", (side + .58, 5.42, z + 1.30), (side + .62, 5.47, z + 1.56), "brass")
        self.box("fridge", (side, 5.50, z + .92), (side + .70, 5.505, z + .96), "basalt")
        # Base cabinets and stone counter along the back wall.
        cab_left, cab_right = side + .78, 3.75
        self.box("kitchen_counter", (cab_left, back - .42, z), (cab_right, back + .02, z + .08), "basalt")
        self.box("kitchen_counter", (cab_left, back - .46, z + .08),
                 (cab_right, back + .02, z + .88), "pine_metal")
        self.box("kitchen_counter", (cab_left - .02, back - .50, z + .88),
                 (cab_right + .02, back + .02, z + .92), "stone")
        for x in (1.72, 2.44, 3.16):
            self.box("kitchen_counter", (x, back - .475, z + .10), (x + .02, back - .46, z + .86), "roof_seam")
        for x in (1.20, 1.95, 2.70, 3.42):
            self.box("kitchen_counter", (x - .11, back - .50, z + .80), (x + .11, back - .46, z + .83), "brass")
        # Sink and tap.
        self.box("sink", (1.00, 5.88, z + .92), (1.62, 6.30, z + .932), "steel")
        self.box("sink", (1.05, 5.93, z + .932), (1.57, 6.25, z + .936), "basalt")
        self.box("sink", (1.29, 6.24, z + .93), (1.33, 6.28, z + 1.20), "brass")
        self.box("sink", (1.29, 6.05, z + 1.16), (1.33, 6.28, z + 1.20), "brass")
        self.box("sink", (1.29, 6.05, z + 1.08), (1.33, 6.10, z + 1.16), "brass")
        # Hob and extractor hood.
        self.box("hob", (2.30, 5.88, z + .92), (2.98, 6.30, z + .934), "basalt")
        for x0 in (2.44, 2.76):
            for y0 in (5.98, 6.18):
                self.box("hob", (x0, y0, z + .934), (x0 + .10, y0 + .10, z + .94), "metal")
        self.box("hood", (2.24, 5.82, z + 1.58), (3.04, back + .02, z + 1.74), "steel")
        self.box("hood", (2.50, 6.04, z + 1.74), (2.78, 6.36, z + 2.40), "steel")
        # Upper cabinets either side of the hood.
        for x0, x1 in ((cab_left, 2.16), (3.12, cab_right)):
            self.box("upper_cabinet", (x0, back - .38, z + 1.48), (x1, back + .02, z + 2.26), "pine_metal")
            self.box("upper_cabinet", ((x0 + x1) / 2 - .10, back - .40, z + 1.52),
                     ((x0 + x1) / 2 + .10, back - .38, z + 1.55), "brass")
        # Dining table and four chairs in the middle of the kitchen/dining zone.
        self.box("dining_table", (1.72, 4.62, z + .73), (2.50, 5.72, z + .77), "timber")
        self.box("dining_table", (1.74, 4.64, z + .67), (2.48, 5.70, z + .73), "oak_door")
        for x0 in (1.77, 2.39):
            for y0 in (4.67, 5.61):
                self.box("dining_table", (x0, y0, z), (x0 + .06, y0 + .06, z + .67), "oak_door")
        for y0, y1 in ((4.74, 5.10), (5.18, 5.54)):
            for seat_x, back_x0, back_x1 in ((1.28, 1.28, 1.33), (2.89, 3.28, 3.33)):
                self.box("dining_chair", (seat_x, y0, z + .42), (seat_x + .44, y1, z + .47), "wainscot")
                self.box("dining_chair", (back_x0, y0, z + .47), (back_x1, y1, z + .94), "wainscot")
                for y in (y0, y1 - .04):
                    self.box("dining_chair", (seat_x, y, z), (seat_x + .04, y + .04, z + .42), "oak_door")
                    self.box("dining_chair", (seat_x + .40, y, z), (seat_x + .44, y + .04, z + .42), "oak_door")
        # Pendant over the dining table.
        self.box("pendant", (2.10, 5.16, z + 2.26), (2.12, 5.18, z + 2.76), "brass")
        self.revolved("pendant", (1.88, 4.94, z + 2.04), (2.34, 5.40, z + 2.26),
                      "limestone", ((.12, 2.04), (.23, 2.16), (.20, 2.26)))

    def bath(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_bath")
        t = self.b.t
        side = t / 2 + .02
        back = CORE_FRONT + PARTITION / 2 + .02   # 6.595, just clear of wall face
        # Built-in bathtub against the back wall.
        self.box("bathtub", (side, back, z), (1.87, back + .75, z + .46), "limestone")
        self.box("bathtub", (side, back, z + .46), (1.87, back + .10, z + .56), "limestone")
        self.box("bathtub", (side, back + .65, z + .46), (1.87, back + .75, z + .56), "limestone")
        self.box("bathtub", (side, back, z + .46), (side + .10, back + .75, z + .56), "limestone")
        self.box("bathtub", (1.77, back, z + .46), (1.87, back + .75, z + .56), "limestone")
        self.box("bathtub", (side + .10, back + .10, z + .46), (1.77, back + .65, z + .48), "glass")
        self.box("bathtub", (side + .14, back + .04, z + .60), (side + .20, back + .20, z + .64), "brass")
        self.box("bathtub", (side + .14, back + .04, z + .64), (side + .20, back + .10, z + .76), "brass")
        # Toilet against the outer side wall near the wet-wall end.
        self.box("toilet", (side, 8.03, z + .40), (side + .18, 8.57, z + .84), "limestone")
        self.box("toilet", (side + .18, 8.09, z), (side + .62, 8.51, z + .40), "limestone")
        self.box("toilet", (side + .19, 8.10, z + .40), (side + .65, 8.52, z + .44), "partition")
        self.box("toilet", (side + .04, 8.26, z + .84), (side + .14, 8.34, z + .86), "brass")
        # Vanity and mirror along the back wall, clear of the door swing.
        self.box("vanity", (2.02, back, z), (2.95, back + .52, z + .82), "wainscot")
        self.box("vanity", (1.99, back, z + .82), (2.98, back + .55, z + .86), "stone")
        for x0, x1 in ((2.08, 2.47), (2.50, 2.89)):
            self.box("vanity", (x0, back + .52, z + .12), (x1, back + .54, z + .74), "pine_metal")
            self.box("vanity", ((x0 + x1) / 2 - .06, back + .54, z + .62),
                     ((x0 + x1) / 2 + .06, back + .56, z + .65), "brass")
        self.box("basin", (2.27, back + .12, z + .86), (2.73, back + .44, z + .88), "limestone")
        self.box("basin", (2.48, back + .04, z + .86), (2.52, back + .08, z + 1.06), "brass")
        self.box("basin", (2.48, back + .08, z + 1.02), (2.52, back + .28, z + 1.06), "brass")
        self.art_y("mirror", 2.25, 2.75, CORE_FRONT + PARTITION / 2, 1,
                   z + 1.18, z + 1.95, "smoked_glass", frame="brass")
        # Towel rail and bath mat.
        self.box("towel_rail", (side, 7.58, z + 1.20), (side + .035, 7.94, z + 1.24), "brass")
        self.box("towel", (side, 7.62, z + .78), (side + .06, 7.90, z + 1.20), "bed_cover")
        self.box("bath_mat", (2.16, 7.28, z + .006), (2.86, 7.60, z + .014), "furniture")

    def utility(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_utility")
        t = self.b.t
        side = t / 2 + .02
        back = WET_SPLIT + PARTITION / 2 + .02   # 8.895, just clear of wall face
        # Stacked washer and dryer against the wet wall.
        for level in (0, 1):
            low = z + level * .90
            self.box("laundry", (side, back, low + .02), (side + .62, back + .62, low + .86), "fixture_body")
            self.box("laundry", (side, back + .62, low + .20), (side + .62, back + .65, low + .62), "smoked_glass")
            self.box("laundry", (side + .04, back + .62, low + .73), (side + .58, back + .64, low + .82), "basalt")
            self.box("laundry", (side + .44, back + .64, low + .74), (side + .50, back + .66, low + .80), "brass")
            self.box("laundry", (side + .44, back + .64, low + .24), (side + .50, back + .66, low + .58), "brass")
        # Utility sink cabinet along the same wall.
        self.box("utility_sink", (.94, back, z), (2.06, back + .56, z + .82), "pine_metal")
        self.box("utility_sink", (.92, back, z + .82), (2.08, back + .58, z + .86), "stone")
        self.box("utility_sink", (1.20, back + .10, z + .86), (1.80, back + .46, z + .872), "steel")
        self.box("utility_sink", (1.48, back + .03, z + .86), (1.52, back + .07, z + 1.06), "brass")
        self.box("utility_sink", (1.48, back + .07, z + 1.02), (1.52, back + .24, z + 1.06), "brass")
        # Wall shelf with baskets above the sink.
        self.box("utility_shelf", (1.02, back, z + 1.38), (1.98, back + .28, z + 1.42), "timber")
        self.box("utility_shelf", (1.08, back + .02, z + 1.42), (1.44, back + .26, z + 1.62), "bed_cover")
        self.box("utility_shelf", (1.52, back + .02, z + 1.42), (1.90, back + .26, z + 1.58), "furniture")
        # Tall storage cabinet on the outer wall opposite the door.
        self.box("storage", (side, 9.95, z), (side + .38, 10.85, z + 1.95), "wainscot")
        self.box("storage", (side + .38, 9.98, z + .10), (side + .40, 10.82, z + .94), "pine_metal")
        self.box("storage", (side + .38, 9.98, z + 1.00), (side + .40, 10.82, z + 1.88), "pine_metal")
        self.box("storage", (side + .40, 10.34, z + .62), (side + .42, 10.44, z + .66), "brass")
        self.box("storage", (side + .40, 10.34, z + 1.44), (side + .42, 10.44, z + 1.48), "brass")

    def bedroom(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_bedroom")
        t = self.b.t
        side = t / 2 + .02
        rear = DEPTH - t / 2
        # Two single beds, heads against the rear wall, feet toward the room.
        bedroom = list(self._room_bounds(floor, unit, "bedroom"))
        unit_beds = []
        for x0 in (.45, 1.75):
            x1 = x0 + .90
            bottom, top = 13.45, 15.45
            self.box("bed", (x0, bottom, z), (x1, top, z + .30), "frame")
            self.box("bed", (x0, bottom, z + .30), (x1, top, z + .48), "bed_cover")
            self.box("bed", (x0 - .03, top - .14, z), (x1 + .03, rear - .005, z + .86), "wainscot")
            self.box("bed", (x0 + .12, top - .52, z + .48), (x1 - .12, top - .12, z + .57), "partition")
            self.box("bed", (x0, bottom, z + .48), (x1, bottom + .30, z + .51), "furniture")
            bounds = (x0, bottom, x1, top)
            if unit == 1:
                bounds = (self.b.w - x1, bottom, self.b.w - x0, top)
            unit_beds.append(dict(floor=floor, unit=unit, bounds=bounds, bedroom=bedroom))
        self.beds.extend(sorted(unit_beds, key=lambda bed: bed["bounds"][0]))
        # Rug at the foot of the beds.
        self.box("rug", (.35, 12.85, z + .006), (2.75, 13.42, z + .014), "bed_cover")
        # Nightstand and lamp between the beds.
        self.box("nightstand", (1.37, 14.92, z), (1.73, 15.40, z + .52), "timber")
        self.box("nightstand", (1.35, 14.90, z + .52), (1.75, 15.42, z + .55), "oak_door")
        self.box("nightstand", (1.50, 15.13, z + .55), (1.56, 15.19, z + .72), "brass")
        self.revolved("nightstand", (1.43, 15.06, z + .70), (1.63, 15.26, z + .92),
                      "limestone", ((.05, .70), (.10, .78), (.09, .92)))
        # Dresser, mirror and plant on the outer wall.
        self.box("dresser", (side, 11.85, z), (side + .50, 13.15, z + .84), "timber")
        self.box("dresser", (side - .01, 11.82, z + .84), (side + .53, 13.18, z + .88), "oak_door")
        for y0, y1 in ((11.89, 12.28), (12.32, 12.71), (12.75, 13.12)):
            self.box("dresser", (side + .50, y0, z + .10), (side + .52, y1, z + .80), "wainscot")
            self.box("dresser", (side + .52, (y0 + y1) / 2 - .05, z + .58),
                     (side + .54, (y0 + y1) / 2 + .05, z + .61), "brass")
        self.art_x("mirror", t / 2, 1, 12.20, 13.00, z + 1.15, z + 2.05, "smoked_glass")
        self.box("plant", (side + .12, 11.92, z + .88), (side + .34, 12.14, z + 1.06), "basalt")
        self.revolved("plant", (side, 11.79, z + 1.02), (side + .48, 12.27, z + 1.52),
                      "foliage", ((.10, 1.02), (.24, 1.16), (.22, 1.36), (.08, 1.52)))
        # Wardrobe on the core wall.
        ward_x = self.b.core_left - self.b.t / 2 - .02
        self.box("wardrobe", (ward_x - .40, 13.05, z), (ward_x, 15.35, z + 2.25), "wainscot")
        for y0, y1 in ((13.10, 14.16), (14.24, 15.30)):
            self.box("wardrobe", (ward_x - .42, y0, z + .08), (ward_x - .40, y1, z + 2.18), "timber")
        self.box("wardrobe", (ward_x - .42, 14.17, z + .05), (ward_x - .40, 14.23, z + 2.22), "oak_door")
        for y0 in (14.04, 14.30):
            self.box("wardrobe", (ward_x - .44, y0, z + 1.00), (ward_x - .42, y0 + .04, z + 1.26), "brass")
        # Wall art over the beds, clear of the rear window (x 2.1-3.35).
        self.art_y("wall_art", .70, 1.10, rear, -1, z + 1.25, z + 1.85, "furniture")
        self.art_y("wall_art", 1.48, 1.88, rear, -1, z + 1.25, z + 1.85, "bed_cover")

    def gallery(self, floor, unit, z):
        self.at(floor, unit, f"home{floor}_{unit}_gallery")
        core_face = self.b.core_left - self.b.t / 2  # 5.30
        # Hall runner.
        self.box("runner", (4.42, 6.85, z + .006), (5.02, 10.65, z + .014), "bed_cover")
        # Slim console on the core wall, clear of the 1.2 m clear walking line.
        self.box("console", (core_face - .21, 8.15, z), (core_face - .01, 9.55, z + .78), "timber")
        self.box("console", (core_face - .23, 8.12, z + .78), (core_face - .005, 9.58, z + .82), "oak_door")
        for y0 in (8.19, 9.47):
            self.box("console", (core_face - .18, y0, z), (core_face - .10, y0 + .04, z + .78), "oak_door")
        self.box("plant", (core_face - .27, 8.30, z + .82), (core_face - .07, 8.50, z + .96), "basalt")
        self.revolved("plant", (core_face - .34, 8.23, z + .94), (core_face, 8.57, z + 1.32),
                      "foliage", ((.08, .94), (.16, 1.04), (.14, 1.20), (.05, 1.32)))
        self.box("console", (core_face - .20, 8.98, z + .82), (core_face - .06, 9.26, z + .88), "bed_cover")
        self.box("console", (core_face - .18, 9.02, z + .88), (core_face - .08, 9.22, z + .94), "wainscot")
        # Framed picture above the console.
        self.art_x("wall_art", core_face, -1, 8.55, 9.35, z + 1.35, z + 2.05, "bed_cover")

    def entry_hall(self, floor, z):
        self.at(floor, None, f"landing{floor}")
        left = self.b.core_left + self.b.t / 2   # 5.60
        right = self.b.core_right - self.b.t / 2  # 8.80
        # Entry runner aligned with the centered street door.
        self.box("runner", (6.35, .55, z + .006), (8.05, 5.95, z + .016), "furniture")
        # Coat bench and hooks on the right-hand wall.
        self.box("bench", (right - .45, .95, z + .40), (right - .02, 2.55, z + .46), "timber")
        self.box("bench", (right - .42, 1.02, z + .46), (right - .04, 2.48, z + .53), "furniture")
        for x0, y0 in ((right - .42, .99), (right - .42, 2.47), (right - .12, .99), (right - .12, 2.47)):
            self.box("bench", (x0, y0, z), (x0 + .06, y0 + .06, z + .40), "pine_metal")
        self.box("hooks", (right - .06, 1.05, z + 1.62), (right, 2.45, z + 1.68), "oak_door")
        for y0 in (1.20, 1.55, 1.90, 2.25):
            self.box("hooks", (right - .12, y0, z + 1.56), (right - .06, y0 + .03, z + 1.64), "brass")
        # Mailbox bank and building notice board on the same wall.
        for y0, y1 in ((3.45, 4.13), (4.17, 4.85)):
            for z0 in (1.04, 1.25, 1.46, 1.67):
                self.box("mailbox", (right - .10, y0, z + z0), (right, y1, z + z0 + .18), "pine_metal")
                self.box("mailbox", (right - .105, y0 + .14, z + z0 + .13),
                         (right - .10, y1 - .14, z + z0 + .15), "brass")
        self.art_x("notice_board", right, -1, 5.08, 5.92, z + 1.26, z + 1.99, "partition")
        self.box("notice_board", (right - .038, 5.22, z + 1.48), (right - .034, 5.52, z + 1.82), "bed_cover")
        self.box("notice_board", (right - .038, 5.58, z + 1.42), (right - .034, 5.78, z + 1.62), "furniture")
        # Console, plant and mirror on the left-hand wall.
        self.box("console", (left + .02, 4.55, z), (left + .42, 5.75, z + .78), "timber")
        self.box("console", (left + .005, 4.52, z + .78), (left + .45, 5.78, z + .82), "oak_door")
        for y0 in (4.59, 5.63):
            self.box("console", (left + .06, y0, z), (left + .14, y0 + .04, z + .78), "oak_door")
        self.box("plant", (left + .12, 4.78, z + .82), (left + .34, 5.00, z + 1.00), "basalt")
        self.revolved("plant", (left + .02, 4.68, z + .98), (left + .44, 5.10, z + 1.48),
                      "foliage", ((.08, .98), (.21, 1.10), (.19, 1.28), (.06, 1.48)))
        self.box("console", (left + .14, 5.28, z + .82), (left + .40, 5.58, z + .90), "bed_cover")
        self.box("console", (left + .16, 5.30, z + .90), (left + .38, 5.56, z + .97), "wainscot")
        self.art_x("mirror", left, 1, 4.90, 5.40, z + 1.25, z + 2.05, "smoked_glass", frame="brass")

    def landing_decor(self, floor, z):
        self.at(floor, None, f"landing{floor}")
        left = self.b.core_left + self.b.t / 2   # 5.60
        # Rear-landing framed picture beside the central rear window.
        self.art_y("wall_art", 5.72, 6.42, DEPTH - self.b.t / 2, -1,
                   z + 1.45, z + 2.15, "bed_cover")
        # Slim console on the left core wall, clear of the bypass corridor.
        self.box("console", (left + .02, 9.20, z), (left + .30, 10.40, z + .78), "timber")
        self.box("console", (left + .005, 9.17, z + .78), (left + .33, 10.43, z + .82), "oak_door")
        for y0 in (9.24, 10.32):
            self.box("console", (left + .06, y0, z), (left + .14, y0 + .04, z + .78), "oak_door")
        self.box("plant", (left + .08, 9.70, z + .82), (left + .28, 9.90, z + .98), "basalt")
        self.revolved("plant", (left, 9.62, z + .96), (left + .36, 10.00, z + 1.40),
                      "foliage", ((.07, .96), (.17, 1.06), (.15, 1.22), (.05, 1.40)))
        self.box("console", (left + .10, 9.28, z + .82), (left + .30, 9.52, z + .88), "bed_cover")
        # Framed picture above the console on the core wall.
        self.art_x("wall_art", left, 1, 9.45, 10.15, z + 1.35, z + 2.05, "furniture")

    def stair_trim(self, floor, z):
        self.at(floor, None, f"stair{floor}")
        b = self.b
        rise = b.h
        screen_corridor = b.left - b.t / 2  # 7.00, corridor-side face of the stair screen
        right_wall = b.core_right - b.t / 2  # 8.80
        # Wall-mounted handrails on both stair enclosure walls.
        self.sloped("wall_handrail", (screen_corridor - .06, STAIR_START + .10, z + .90),
                    (screen_corridor, STAIR_END - .10, z + .96), "oak_door", rise)
        self.sloped("wall_handrail", (right_wall - .06, STAIR_START + .10, z + .90),
                    (right_wall, STAIR_END - .10, z + .96), "oak_door", rise)

    # -- assembly ---------------------------------------------------------
    def _room_bounds(self, floor, unit, use):
        for room in self.b.rooms:
            if room["floor"] == floor and room["unit"] == unit and room["use"] == use:
                return room["xy"]
        raise KeyError((floor, unit, use))

    def run(self):
        for floor in range(self.b.floors):
            z = floor * self.b.h
            for unit in (0, 1):
                self.living(floor, unit, z)
                self.kitchen(floor, unit, z)
                self.bath(floor, unit, z)
                self.utility(floor, unit, z)
                self.bedroom(floor, unit, z)
                self.gallery(floor, unit, z)
            if floor == 0:
                self.entry_hall(floor, z)
            self.landing_decor(floor, z)
            if floor < self.b.floors - 1:
                self.stair_trim(floor, z)
        self.b.walkup_furniture = self.records
        self.b.walkup_beds = self.beds
        return self.records


def furnish_walkup(building):
    """Furnish the approved masonry walk-up; return placement records."""
    if building.building_type != "walkup" or building.profile != "masonry":
        return []
    return _Furnisher(building).run()
