"""Experimental linear market hall with a shared customer aisle."""

from .geometry import Box, DoorLeaf
from .layout import Building, DEPTH, STAIR_END, STAIR_START
from .stall_composition import compose_stalls, place_stall_row
from .visibility import subtract


class LinearMarketBuilding(Building):
    def __init__(self, floors, profile, width, seed, street_doors, market_trades=None):
        super().__init__(floors, profile, width, seed, False, street_doors, "market-hall")
        self.form = "linear"
        self.depth = DEPTH
        self.footprint_rects = [(0, 0, width, self.depth)]
        self.left, self.right = 1.5, 3.3
        self.stair_x = (self.left + self.right) / 2
        self.entry_x = 9.0
        self.service_entry_x = 2.25
        self.primary_entry = 1
        self.stalls = []
        self.market_trades = tuple(market_trades) if market_trades is not None else (
            "produce", "dry_goods", "crafts", "books")

    def common_bounds(self, i):
        return (0, 6.5, 4.5, self.depth)

    def make(self):
        w, d, h, t = self.w, self.depth, self.h, self.t
        self.street_entries = [self.door(self.service_entry_x, .65), self.door(self.entry_x, 1.6, 2.45)]
        self.residential_entry_leaf(self.street_entries[0], leaf_id="market_service_entry")
        a, b, _, head, _ = self.street_entries[1]
        self.box("shell", (a - .10, -t / 2 - .18, head),
                 (b + .10, .09, head + .22), "metal")
        count = 14
        for index in range(count):
            low, high = head * index / count, head * (index + 1) / count
            slat = Box((a - .008, -.035, low - (.008 if index == 0 else 0)),
                       (b + .008, .035, high + .002), "steel")
            self.leaves.append(DoorLeaf(f"market_shutter_{index}", "shell", (0, 0, 0),
                                        parts=(slat,), street=True,
                                        slide_z=head - low + .02, interaction="market_entry"))
        self.box("shell", (-2, -3, -.20), (w + 2, 0, 0), "walkway")
        self.horizontal_panel("shell", (0, 0, w, d), self.floors * h - .18,
                              self.floors * h + .10, "roof")
        for i in range(self.floors):
            z, base = i * h, f"floor{i}"
            front = [(3.5 if i == 0 else 1, 6.5, .65, 2.4, "window"),
                     (11.5, w - .8, .65, 2.4, "window")]
            if i == 0:
                front.extend(self.street_entries)
            else:
                front.append((7.5, 10.5, .65, 2.4, "window"))
            self.wall("shell", f"front{i}", "x", 0, (0, w), z, t,
                      self.rules["facade"], front, custom_doors=True)
            self.window_trim(0, z, front, -1)
            self.wall("shell", f"rear{i}", "x", d, (0, w), z, t, self.rules["facade"])
            self.wall("shell", f"left{i}", "y", 0, (0, d), z, t, self.rules["facade"])
            self.wall("shell", f"right{i}", "y", w, (0, d), z, t, self.rules["facade"])
            panels = [(0, 0, w, d)]
            if i:
                panels = [part for panel in panels for part in
                          subtract(panel, (self.left, STAIR_START, self.right, STAIR_END))]
            for panel in panels:
                start = len(self.chunks[base])
                self.horizontal_panel(base, panel, z - self.rules["slab"], z,
                                      self.rules["decking"])
                self.deck_panels[i].extend(self.chunks[base][start:])
            self.wall(base, f"stair_screen{i}", "y", self.left,
                      (STAIR_START, STAIR_END), z, t, self.rules["structure"])
            self.wall(base, f"market_stair_partition{i}", "y", 4.5, (6.5, d),
                      z, t, "partition", [self.door(7.15, .65)] +
                      ([self.door(14.2, .65)] if i == 0 else []))
            self.wall(base, f"market_office_rear{i}", "x", 6.5, (0, 4.5),
                      z, t, "partition", [self.door(1, .65)] if i == 0 else [])
            self.wall(base, f"market_office_side{i}", "y", 4.5, (0, 6.5),
                      z, t, "partition", [self.door(4.2, .65)])
            room = "market_receiving" if i == 0 else "market_office"
            self.rooms.append(dict(id=room, use=room, floor=i, xy=(0, 0, 4.5, 6.5),
                                   connects="market_stall_left_front" if i == 0 else "civic_assembly"))
            if i == 0:
                self.rooms.append(dict(id="market_aisle", use="market_aisle", floor=0,
                                       xy=(7, 0, 11, d), connects="street"))
                stall_units = []
                for side_index, (side, x0, x1) in enumerate((("left", 4.5, 7), ("right", 11, w))):
                    trades = self.market_trades[side_index * 2:side_index * 2 + 2]
                    row = place_stall_row(trades, first_center=(6.35 if side == "left" else 11.65, 2.8, z),
                                          pitch=6.6, facing=1 if side == "left" else -1)
                    for (part, y0, y1), stall in zip((("front", 0, 6.5), ("rear", 6.5, 12)), row):
                        trade = stall.trade
                        self.rooms.append(dict(id=f"market_stall_{side}_{part}", use="market_stall",
                                               trade=trade, floor=0, xy=(x0, y0, x1, y1),
                                               connects="market_aisle"))
                        stall_units.append((f"market_stall_{side}_{part}", f"market_storage_{side}", stall))
                    self.rooms.append(dict(id=f"market_storage_{side}", use="market_storage",
                                           floor=0, xy=(x0, 12, x1, d),
                                           connects=f"market_stall_{side}_rear"))
                    self.wall(base, f"market_storage_{side}_wall", "x", 12, (x0, x1),
                              z, t, "partition", [self.door((x0 + x1) / 2, .6)])
                compose_stalls((stall for _, _, stall in stall_units), bounds=(4.5, 0, w, 12))
                for room, storage, stall in stall_units:
                    self.chunks[base].extend(stall.solids)
                    self.chunks["detail0"].extend(stall.detail)
                    self.stalls.append(dict(room=room, shared_storage=storage, trade=stall.trade, floor=0,
                                            footprint=stall.footprint, center=stall.center,
                                            facing=stall.facing, axis=stall.axis, customer=stall.customer,
                                            operator=stall.operator, customer_zone=stall.customer_zone,
                                            operator_zone=stall.operator_zone, service_needs=stall.service_needs))
            else:
                self.rooms.append(dict(id="civic_assembly", use="assembly", floor=i,
                                       xy=(4.5, 0, w, d), connects="landing1"))
                for x in (11, 13, 15, 17):
                    for y in (2, 3.5, 5):
                        self.box(base, (x - .25, y - .25, z + .04),
                                 (x + .25, y + .25, z + .48), "furniture")
                self.box(base, (12, .7, z + .04), (15, 1.4, z + .8), "stone")
            if i + 1 < self.floors:
                self.stair(i, open_side=True)

        entrance = [(self.entry_x, -2, 0), (self.entry_x, 1.4, 0)]
        for side, x in (("left", 7.4), ("right", 10.6)):
            for part, y in (("front", 2.8), ("rear", 9.4)):
                self.route(f"market_counter_{side}_{part}", entrance + [(x, y, 0)])
        self.route("market_receiving", entrance + [(9, 4.2, 0), (3.5, 4.2, 0)])
        for side, x in (("left", 5.75), ("right", 14.5)):
            self.route(f"market_storage_{side}", entrance + [(9, 11.2, 0),
                                                             (x, 11.2, 0), (x, 13, 0)])
        stair_entry = entrance + [(9, 7.15, 0), (5, 7.15, 0),
                                  (self.stair_x, 7.15, 0),
                                  (self.stair_x, STAIR_START - .35, 0)]
        upper = [(1, STAIR_END + .65, h), (1, STAIR_START - .5, h),
                 (1, 7.15, h), (7.5, 7.15, h), (7.5, 4, h)]
        upper_route = stair_entry + self.stairs[0]["points"][1:] + upper
        self.route("civic_assembly", upper_route)
        self.route("market_office", upper_route + [(7.5, 4.2, h), (3.5, 4.2, h)])
        self.route("market_delivery", [(self.service_entry_x, -2, 0),
                                       (self.service_entry_x, 1.8, 0), (1, 1.8, 0),
                                       (1, 14.2, 0), (5.75, 14.2, 0)])
