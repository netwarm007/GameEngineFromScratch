"""Procedural interior and furniture plans for the public hall prototypes.

This module places interior furniture for the frozen library-hall (wing/compact)
and linear market-hall prototypes. It only adds boxes to the existing per-floor
collision chunk (``floor<N>``) and non-colliding detail chunk (``detail<N>``);
it never touches the shell, facade, structure, stair, door leaves or openings.

Design tokens are mapped onto the existing GEFS placeholder material names
(see ``MATERIAL_PLACEHOLDERS``); no runtime procedural material system is
changed here. All dimensions are building-local metres, Z up.
"""

from dataclasses import dataclass
import math

from .geometry import Box


DESIGN_VERSION = 1
FLOOR_OFFSET = .01
ROUTE_CLEARANCE = .30
DOOR_APPROACH_DEPTH = .95
WINDOW_KEEP_CLEAR_DEPTH = .30
DOOR_SPAN_MARGIN = .02
WINDOW_SPAN_MARGIN = .02
MIN_CEILING_GAP = .08
TOL = 1e-6

BOOK_MATERIALS = ("shop_paint", "shop_sign", "shop_joinery", "baseboard")
PARCEL_MATERIALS = ("baseboard", "shop_sign", "timber")
DRY_GOODS_MATERIALS = ("shop_paint", "baseboard", "shop_sign", "produce_yellow")
CRAFT_MATERIALS = ("shop_joinery", "shop_sign", "shop_paint", "furniture")

MATERIAL_PLACEHOLDERS = {
    "oak_furniture": "timber",
    "painted_joinery": "shop_joinery",
    "upholstery": "furniture",
    "stone_tops": "stone",
    "metal_hardware": "metal",
    "steel_frames": "steel",
    "paper_and_books": "shop_paint/shop_sign/baseboard",
    "crate_and_parcel": "baseboard/shop_sign/timber",
    "soft_furnishings": "furniture/shop_paint/bed_cover",
}


def _box(x0, y0, z0, x1, y1, z1, material):
    return ((x0, y0, z0), (x1, y1, z1), material)


def _bounds(boxes):
    lows = [b[0] for b in boxes]
    highs = [b[1] for b in boxes]
    return (min(v[0] for v in lows), min(v[1] for v in lows), min(v[2] for v in lows),
            max(v[0] for v in highs), max(v[1] for v in highs), max(v[2] for v in highs))


def _overlap3(a, b, eps=TOL):
    return all(min(a[i + 3], b[i + 3]) - max(a[i], b[i]) > eps for i in range(3))


def _overlap2(a, b, eps=TOL):
    return (min(a[2], b[2]) - max(a[0], b[0]) > eps and
            min(a[3], b[3]) - max(a[1], b[1]) > eps)


def _point_segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    if length <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0., min(1., ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _point_rect_distance(px, py, rect):
    dx = max(rect[0] - px, 0., px - rect[2])
    dy = max(rect[1] - py, 0., py - rect[3])
    return math.hypot(dx, dy)


def _segment_segment_distance(a, b, c, d):
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def intersect(p1, p2, p3, p4):
        d1, d2 = cross(p3, p4, p1), cross(p3, p4, p2)
        d3, d4 = cross(p1, p2, p3), cross(p1, p2, p4)
        return ((d1 > 0 > d2 or d2 > 0 > d1) and (d3 > 0 > d4 or d4 > 0 > d3))

    if intersect(a, b, c, d):
        return 0.
    return min(_point_segment_distance(*a, *c, *d), _point_segment_distance(*b, *c, *d),
               _point_segment_distance(*c, *a, *b), _point_segment_distance(*d, *a, *b))


def _segment_rect_distance(p, q, rect):
    if (rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]) or (
            rect[0] <= q[0] <= rect[2] and rect[1] <= q[1] <= rect[3]):
        return 0.
    corners = ((rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3]))
    edges = list(zip(corners, corners[1:] + corners[:1]))
    return min(_segment_segment_distance(p, q, a, b) for a, b in edges)


@dataclass(frozen=True)
class _Room:
    id: str
    floor: int
    rect: tuple
    inner: tuple


class InteriorPlan:
    """Collects, validates and records procedural interior furniture."""

    def __init__(self, building, design):
        self.building = building
        self.design = design
        self.t = building.t
        self.h = building.h
        self.slab = building.rules["slab"]
        self.floor_z = [i * building.h for i in range(building.floors)]
        self.rooms = {}
        for room in building.rooms:
            x0, y0, x1, y1 = tuple(room["xy"])
            inner = (x0 + self.t / 2, y0 + self.t / 2,
                     x1 - self.t / 2, y1 - self.t / 2)
            raw = _Room(room["id"], room["floor"], (x0, y0, x1, y1), inner)
            self.rooms[(room["id"], room["floor"])] = raw
        self.room_inner = {key: room.inner for key, room in self.rooms.items()}
        self.chunks = {i: f"floor{i}" for i in range(building.floors)}
        self.detail_chunks = {i: f"detail{i}" for i in range(building.floors)}
        self.obstacles = {}
        for level in range(building.floors):
            z0, z1 = self.floor_z[level], self.floor_z[level] + self.h - .05
            self.obstacles[level] = [
                (b.low, b.high, b.material) for b in building.chunks[self.chunks[level]]
                if b.high[2] > z0 + .02 and b.low[2] < z1]
        self.door_zones = {i: [] for i in range(building.floors)}
        self.window_zones = {i: [] for i in range(building.floors)}
        for wall in building.walls:
            level = int(round(wall["z"] / self.h))
            if level not in self.door_zones:
                continue
            axis, line = wall["axis"], wall["line"]
            for a, b, low, high, kind in wall["openings"]:
                if kind == "door":
                    if axis == "x":
                        rect = (a - DOOR_SPAN_MARGIN, line - DOOR_APPROACH_DEPTH,
                                b + DOOR_SPAN_MARGIN, line + DOOR_APPROACH_DEPTH)
                    else:
                        rect = (line - DOOR_APPROACH_DEPTH, a - DOOR_SPAN_MARGIN,
                                line + DOOR_APPROACH_DEPTH, b + DOOR_SPAN_MARGIN)
                    self.door_zones[level].append((rect, wall["id"]))
                elif kind == "window":
                    z_abs0, z_abs1 = wall["z"] + low, wall["z"] + high
                    if axis == "x":
                        rect = (a - WINDOW_SPAN_MARGIN, line - WINDOW_KEEP_CLEAR_DEPTH,
                                b + WINDOW_SPAN_MARGIN, line + WINDOW_KEEP_CLEAR_DEPTH)
                    else:
                        rect = (line - WINDOW_KEEP_CLEAR_DEPTH, a - WINDOW_SPAN_MARGIN,
                                line + WINDOW_KEEP_CLEAR_DEPTH, b + WINDOW_SPAN_MARGIN)
                    self.window_zones[level].append((rect, z_abs0, z_abs1, wall["id"]))
        self.route_segments = {i: [] for i in range(building.floors)}
        for name, points in building.routes:
            for level in range(building.floors):
                z = self.floor_z[level]
                same = [p for p in points if abs(p[2] - z) <= .25]
                for p, q in zip(same, same[1:]):
                    if abs(p[2] - z) <= .25 and abs(q[2] - z) <= .25:
                        seg = ((round(p[0], 4), round(p[1], 4)),
                               (round(q[0], 4), round(q[1], 4)))
                        key = (min(seg), max(seg))
                        if not any(existing[0] == key for existing in self.route_segments[level]):
                            self.route_segments[level].append((key, name, seg[0], seg[1]))
        self.route_segments = {
            level: [(name, p, q, (min(p[0], q[0]), min(p[1], q[1]),
                                  max(p[0], q[0]), max(p[1], q[1])))
                    for _, name, p, q in segments]
            for level, segments in self.route_segments.items()}
        self.reserved = [rect for rect, *_ in self.door_zones[0]] * 0
        self.reserved_by_floor = {i: [] for i in range(building.floors)}
        self.stall_rooms = set()
        if hasattr(building, "stalls"):
            for stall in building.stalls:
                level = stall.get("floor", 0)
                self.stall_rooms.add(stall.get("room"))
                for key in ("customer_zone", "operator_zone"):
                    zone = stall.get(key)
                    if zone:
                        self.reserved_by_floor[level].append((tuple(zone), stall.get("room", "stall")))
        self.items = []
        self.skipped = []
        self._counters = {}
        self._collision_bounds = []
        self._details = []

    def room(self, room_id, floor):
        return self.room_inner[(room_id, floor)]

    def rect(self, room_id, floor):
        return self.rooms[(room_id, floor)].rect

    def _next_id(self, room, floor, kind):
        key = (room, floor, kind)
        self._counters[key] = self._counters.get(key, 0) + 1
        return f"{self.design}:{room}:f{floor}:{kind}:{self._counters[key]}"

    def can_place(self, room, floor, kind, boxes, detail_boxes=(), collision=True):
        """Return None when valid, otherwise a reason string."""
        if collision and not boxes:
            return "no primary boxes"
        if not collision and not detail_boxes:
            return "no detail boxes"
        inner = self.room_inner[(room, floor)]
        all_boxes = list(boxes) + list(detail_boxes)
        for low, high, material in all_boxes:
            if not all(high[i] - low[i] > TOL for i in range(3)):
                return f"degenerate box {low}..{high} ({material})"
        bounds = _bounds(all_boxes)
        if (bounds[0] < inner[0] - 1e-4 or bounds[1] < inner[1] - 1e-4 or
                bounds[2] < self.floor_z[floor] - 1e-4 or
                bounds[3] > inner[2] + 1e-4 or bounds[4] > inner[3] + 1e-4 or
                bounds[5] > self.floor_z[floor] + self.h - self.slab + 1e-4):
            return (f"outside room/floor bounds {bounds} vs inner {inner} "
                    f"z [{self.floor_z[floor]:.2f}, {self.floor_z[floor] + self.h - self.slab:.2f}]")
        if bounds[5] > self.floor_z[floor] + self.h - self.slab - MIN_CEILING_GAP + 1e-4:
            return f"too close to ceiling {bounds[5]:.3f}"
        if not collision:
            return None
        for low, high, material in boxes:
            candidate = (low[0], low[1], low[2], high[0], high[1], high[2])
            rect2 = (low[0], low[1], high[0], high[1])
            for o_low, o_high, o_mat in self.obstacles[floor]:
                if _overlap3(candidate, (o_low[0], o_low[1], o_low[2],
                                         o_high[0], o_high[1], o_high[2])):
                    return f"overlaps existing structure {o_mat} {o_low}..{o_high}"
            for other_id, other in self._collision_bounds:
                if _overlap3(candidate, other):
                    return f"overlaps furniture {other_id}"
            for rect, wall_id in self.door_zones[floor]:
                if _overlap2(rect2, rect):
                    return f"blocks door approach of {wall_id}"
            for rect, z0, z1, wall_id in self.window_zones[floor]:
                if high[2] > z0 - .02 and low[2] < z1 + .02 and _overlap2(rect2, rect):
                    return f"blocks window {wall_id}"
            for name, p, q, seg_box in self.route_segments[floor]:
                if (seg_box[2] < rect2[0] - ROUTE_CLEARANCE or
                        seg_box[0] > rect2[2] + ROUTE_CLEARANCE or
                        seg_box[3] < rect2[1] - ROUTE_CLEARANCE or
                        seg_box[1] > rect2[3] + ROUTE_CLEARANCE):
                    continue
                if _segment_rect_distance(p, q, rect2) < ROUTE_CLEARANCE - 1e-6:
                    return f"too close to route {name}"
            if room not in self.stall_rooms:
                for rect, stall_room in self.reserved_by_floor[floor]:
                    if _overlap2(rect2, rect):
                        return f"intrudes on stall activity zone of {stall_room}"
            if hasattr(self.building, "left") and self.building.public_hall:
                void = (self.building.left, 8.0, self.building.right, 13.6)
                if _overlap2(rect2, void):
                    return "intrudes on stair void"
        return None

    def add(self, room, floor, kind, boxes, detail_boxes=(), *, collision=True,
            required=True, record_skip=True, tags=None, material=None):
        boxes = [b for b in boxes if b]
        detail_boxes = [b for b in detail_boxes if b]
        if not boxes and not detail_boxes:
            raise ValueError(f"{self.design}: {room} floor {floor} {kind}: empty piece")
        if not boxes:
            collision = False
        reason = self.can_place(room, floor, kind, boxes, detail_boxes, collision)
        if reason is not None:
            if not required:
                if record_skip:
                    self.skipped.append(dict(room=room, floor=floor, kind=kind, reason=reason))
                return None
            raise ValueError(f"{self.design}: {room} floor {floor} {kind}: {reason}")
        piece_id = self._next_id(room, floor, kind)
        if collision:
            for low, high, mat in boxes:
                self.building.chunks[self.chunks[floor]].append(Box(low, high, mat))
            self._collision_bounds.append((piece_id, _bounds(boxes)))
            bounds = _bounds(boxes)
        else:
            bounds = _bounds(detail_boxes)
        if detail_boxes:
            for low, high, mat in detail_boxes:
                self.building.chunks[self.detail_chunks[floor]].append(Box(low, high, mat))
        detail_bounds = _bounds(detail_boxes) if detail_boxes else None
        self.items.append(dict(
            id=piece_id, room=room, floor=floor, kind=kind, collision=bool(collision),
            bounds=tuple(round(v, 6) for v in bounds),
            detail_bounds=(tuple(round(v, 6) for v in detail_bounds)
                           if detail_bounds else None),
            primary_material=material or (boxes[0][2] if boxes else detail_boxes[0][2]),
            box_count=len(boxes) if collision else len(detail_boxes),
            detail_count=len(detail_boxes) if collision else 0,
            tags=tuple(sorted(tags or ()))))
        return piece_id

    def add_asset(self, room, floor, kind, asset_id, cx, cy, *, yaw_deg=0.0, scale=1.0,
                  z_base=None, collision=True, required=True, record_skip=True, tags=None):
        from . import infinigen_library
        if z_base is None:
            z_base = self.floor_z[floor] + (.006 if asset_id == "rug" else FLOOR_OFFSET)
        mesh = infinigen_library.transformed_mesh(
            asset_id, cx, cy, z_base, yaw_deg=yaw_deg, scale=scale)
        b = mesh["bounds"]
        low, high = b[:3], b[3:]
        material = mesh["material"]
        reason = (self.can_place(room, floor, kind, [(low, high, material)], (), True)
                  if collision else
                  self.can_place(room, floor, kind, [], [(low, high, material)], False))
        if reason is not None:
            if not required:
                if record_skip:
                    self.skipped.append(dict(room=room, floor=floor, kind=kind,
                                             asset=asset_id, reason=reason))
                return None
            raise ValueError(f"{self.design}: {room} floor {floor} {kind} [{asset_id}]: {reason}")
        piece_id = self._next_id(room, floor, kind)
        asset = infinigen_library.make_mesh_asset(
            asset_id, cx, cy, z_base, yaw_deg=yaw_deg, scale=scale, instance_id=piece_id)
        chunk = self.chunks[floor] if collision else self.detail_chunks[floor]
        self.building.chunks[chunk].append(asset)
        if collision:
            self._collision_bounds.append((piece_id, b))
        self.items.append(dict(
            id=piece_id, room=room, floor=floor, kind=kind, collision=bool(collision),
            bounds=tuple(round(v, 6) for v in b), detail_bounds=None,
            primary_material=material, box_count=0, detail_count=0,
            source="infinigen", asset=asset_id, triangles=mesh["triangles"],
            scale=round(scale, 4), yaw_deg=float(yaw_deg),
            tags=tuple(sorted(tags or ()))))
        return piece_id

    def floor_net_height(self, floor):
        return self.h - self.slab

    def zb(self, floor):
        return self.floor_z[floor] + FLOOR_OFFSET


def add_piece(plan, room, floor, piece_kind, boxes, detail_boxes=(), **kwargs):
    kind = kwargs.pop("kind", piece_kind)
    return plan.add(room, floor, kind, boxes, detail_boxes, **kwargs)


# ---------------------------------------------------------------------------
# Reusable furniture primitives

def add_leg_table(plan, room, floor, x0, y0, wx, wy, *, top_h=.76, top_t=.04,
                  top_mat="timber", leg_mat="shop_joinery", leg=.055, inset=.06,
                  pedestal=None, kind="table", required=True, tags=()):
    z0 = plan.zb(floor)
    boxes = [
        _box(x0, y0, z0 + top_h - top_t, x0 + wx, y0 + wy, z0 + top_h, top_mat),
    ]
    under = z0 + top_h - top_t
    for lx in (x0 + inset, x0 + wx - inset - leg):
        for ly in (y0 + inset, y0 + wy - inset - leg):
            boxes.append(_box(lx, ly, z0, lx + leg, ly + leg, under, leg_mat))
    if pedestal in ("W", "E"):
        px0 = x0 + .04 if pedestal == "W" else x0 + wx - .44
        boxes.append(_box(px0, y0 + .08, z0, px0 + .40, y0 + wy - .08, under - .02, leg_mat))
    elif pedestal in ("S", "N"):
        py0 = y0 + .04 if pedestal == "S" else y0 + wy - .44
        boxes.append(_box(x0 + .08, py0, z0, x0 + wx - .08, py0 + .40, under - .02, leg_mat))
    return plan.add(room, floor, kind, boxes, (), required=required, tags=tags)


def add_chair(plan, room, floor, cx, cy, back, *, seat_h=.46, width=.44, depth=.44,
              frame="shop_joinery", seat_mat="furniture", back_mat="furniture",
              sled=False, kind="chair", required=True, tags=()):
    z0 = plan.zb(floor)
    hw, hd = width / 2, depth / 2
    boxes = []
    seat_top = z0 + seat_h
    seat_bottom = seat_top - .045
    boxes.append(_box(cx - hw, cy - hd, seat_bottom, cx + hw, cy + hd, seat_top, seat_mat))
    if sled:
        for sx in (-1, 1):
            fx = cx + sx * (hw - .015)
            boxes.append(_box(fx - .015, cy - hd + .02, z0, fx + .015, cy + hd - .02,
                              seat_bottom, frame))
    else:
        leg = .035
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx = cx + sx * (hw - .035) - leg / 2
                ly = cy + sy * (hd - .035) - leg / 2
                boxes.append(_box(lx, ly, z0, lx + leg, ly + leg, seat_bottom, frame))
    back_bottom = seat_top + .02
    back_top = seat_top + .40
    if back == "N":
        boxes.append(_box(cx - hw, cy + hd - .05, back_bottom, cx + hw, cy + hd,
                          back_top, back_mat))
    elif back == "S":
        boxes.append(_box(cx - hw, cy - hd, back_bottom, cx + hw, cy - hd + .05,
                          back_top, back_mat))
    elif back == "E":
        boxes.append(_box(cx + hw - .05, cy - hd, back_bottom, cx + hw, cy + hd,
                          back_top, back_mat))
    elif back == "W":
        boxes.append(_box(cx - hw, cy - hd, back_bottom, cx - hw + .05, cy + hd,
                          back_top, back_mat))
    else:
        raise ValueError(f"unknown chair back {back}")
    return plan.add(room, floor, kind, boxes, (), required=required, tags=tags)


def add_stool(plan, room, floor, cx, cy, *, top_h=.34, size=.28, top_mat="timber",
              leg_mat="shop_joinery", kind="stool", required=True, tags=()):
    z0 = plan.zb(floor)
    hs = size / 2
    boxes = [_box(cx - hs, cy - hs, z0 + top_h - .035, cx + hs, cy + hs, z0 + top_h, top_mat)]
    leg = .03
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx = cx + sx * (hs - .035) - leg / 2
            ly = cy + sy * (hs - .035) - leg / 2
            boxes.append(_box(lx, ly, z0, lx + leg, ly + leg, z0 + top_h - .035, leg_mat))
    return plan.add(room, floor, kind, boxes, (), required=required, tags=tags)


def add_bench(plan, room, floor, x0, y0, x1, y1, *, seat_h=.42, frame="timber",
              seat_mat="furniture", back=None, cushions=0, cushion_mat="shop_paint",
              kind="bench", required=True, tags=()):
    z0 = plan.zb(floor)
    boxes = [_box(x0, y0, z0 + seat_h - .055, x1, y1, z0 + seat_h, seat_mat)]
    along_x = (x1 - x0) >= (y1 - y0)
    support = .06
    if along_x:
        for sx in (x0 + .12, x1 - .12 - support):
            boxes.append(_box(sx, y0 + .04, z0, sx + support, y1 - .04, z0 + seat_h - .055, frame))
    else:
        for sy in (y0 + .12, y1 - .12 - support):
            boxes.append(_box(x0 + .04, sy, z0, x1 - .04, sy + support, z0 + seat_h - .055, frame))
    if back in ("N", "S", "E", "W"):
        bt = .05
        if back == "N":
            boxes.append(_box(x0, y1 - bt, z0 + seat_h, x1, y1, z0 + seat_h + .36, frame))
        elif back == "S":
            boxes.append(_box(x0, y0, z0 + seat_h, x1, y0 + bt, z0 + seat_h + .36, frame))
        elif back == "E":
            boxes.append(_box(x1 - bt, y0, z0 + seat_h, x1, y1, z0 + seat_h + .36, frame))
        else:
            boxes.append(_box(x0, y0, z0 + seat_h, x0 + bt, y1, z0 + seat_h + .36, frame))
    details = []
    if cushions and along_x:
        span = (x1 - x0) - .2
        for i in range(cushions):
            cx0 = x0 + .1 + i * span / cushions + .02
            cx1 = x0 + .1 + (i + 1) * span / cushions - .02
            details.append(_box(cx0, y0 + .04, z0 + seat_h, cx1, y1 - .04,
                                z0 + seat_h + .055, cushion_mat))
    elif cushions:
        span = (y1 - y0) - .2
        for i in range(cushions):
            cy0 = y0 + .1 + i * span / cushions + .02
            cy1 = y0 + .1 + (i + 1) * span / cushions - .02
            details.append(_box(x0 + .04, cy0, z0 + seat_h, x1 - .04, cy1,
                                z0 + seat_h + .055, cushion_mat))
    return plan.add(room, floor, kind, boxes, details, required=required, tags=tags)


def _fill_details(fill, seed, axis, length, depth, levels, z0, face_positive,
                  open_coordinate, span_start, span_end):
    """Return detail boxes for the open face of a shelf unit."""
    details = []
    materials = {
        "books": BOOK_MATERIALS,
        "face_books": BOOK_MATERIALS,
        "parcels": PARCEL_MATERIALS,
        "dry_goods": DRY_GOODS_MATERIALS,
        "crafts": CRAFT_MATERIALS,
        "produce": ("produce_red", "produce_green", "produce_yellow"),
    }.get(fill, BOOK_MATERIALS)
    for level_index, level in enumerate(levels):
        if fill in ("books", "face_books"):
            width = .24 if fill == "face_books" else .17
            pitch = width + .045
            height_range = (.27, .31, .29, .34)
            count = max(1, int((length - .06) / pitch))
            start = span_start + .035
            for i in range(count):
                a = start + i * pitch
                b = a + width - .02
                if b > span_end - .035:
                    break
                h = height_range[(i + level_index + seed) % len(height_range)]
                mat = materials[(i * 2 + level_index + seed) % len(materials)]
                depth = .045 if fill == "face_books" else .135
                if face_positive:
                    d0, d1 = open_coordinate - .022 - depth, open_coordinate - .022
                else:
                    d0, d1 = open_coordinate + .022, open_coordinate + .022 + depth
                if axis == "x":
                    details.append(_box(a, d0, z0 + level, b, d1, z0 + level + h, mat))
                else:
                    details.append(_box(d0, a, z0 + level, d1, b, z0 + level + h, mat))
        elif fill in ("parcels", "dry_goods", "crafts", "produce"):
            width = {"parcels": .34, "dry_goods": .19, "crafts": .24, "produce": .30}[fill]
            pitch = width + .05
            height_range = {"parcels": (.18, .23, .20),
                            "dry_goods": (.20, .25, .17),
                            "crafts": (.16, .22, .19),
                            "produce": (.14, .18, .16)}[fill]
            count = max(1, int((length - .06) / pitch))
            start = span_start + .035
            for i in range(count):
                a = start + i * pitch
                b = a + width
                if b > span_end - .035:
                    break
                h = height_range[(i + level_index + seed) % len(height_range)]
                mat = materials[(i + level_index + seed) % len(materials)]
                depth = .24 if fill != "produce" else .22
                if face_positive:
                    d0, d1 = open_coordinate - .022 - depth, open_coordinate - .022
                else:
                    d0, d1 = open_coordinate + .022, open_coordinate + .022 + depth
                if fill == "produce":
                    if axis == "x":
                        details.append(_box(a, d0, z0 + level, b, d1,
                                            z0 + level + .04, "timber"))
                        details.append(_box(a + .03, d0 + .03, z0 + level + .04,
                                            b - .03, d1 - .03, z0 + level + h + .02, mat))
                    else:
                        details.append(_box(d0, a, z0 + level, d1, b,
                                            z0 + level + .04, "timber"))
                        details.append(_box(d0 + .03, a + .03, z0 + level + .04,
                                            d1 - .03, b - .03, z0 + level + h + .02, mat))
                elif axis == "x":
                    details.append(_box(a, d0, z0 + level, b, d1, z0 + level + h, mat))
                else:
                    details.append(_box(d0, a, z0 + level, d1, b, z0 + level + h, mat))
    return details


def add_shelf_unit(plan, room, floor, x0, y0, x1, y1, *, height=1.75, face="E",
                   levels=(.32, .82, 1.32), fill="books", seed=0, mat="timber",
                   frame="shop_joinery", kind="shelf_unit", required=True, tags=()):
    z0 = plan.zb(floor)
    boxes = []
    t = .03
    if face in ("E", "W"):
        length = y1 - y0
        boxes.append(_box(x0, y0, z0, x0 + t, y1, z0 + height, mat) if face == "E"
                     else _box(x1 - t, y0, z0, x1, y1, z0 + height, mat))
        boxes.append(_box(x0, y0, z0, x1, y0 + t, z0 + height, frame))
        boxes.append(_box(x0, y1 - t, z0, x1, y1, z0 + height, frame))
        boxes.append(_box(x0, y0, z0 + height - t, x1, y1, z0 + height, frame))
        boxes.append(_box(x0, y0, z0, x1, y1, z0 + .06, frame))
        for level in levels:
            boxes.append(_box(x0 + (t if face == "E" else 0), y0 + t,
                              z0 + level - .022, x1 - (t if face == "W" else 0), y1 - t,
                              z0 + level, frame))
        open_coord = x1 if face == "E" else x0
        details = _fill_details(fill, seed, "y", length, x1 - x0, levels, z0,
                                face == "E", open_coord, y0, y1)
    else:
        length = x1 - x0
        boxes.append(_box(x0, y0, z0, x1, y0 + t, z0 + height, mat) if face == "N"
                     else _box(x0, y1 - t, z0, x1, y1, z0 + height, mat))
        boxes.append(_box(x0, y0, z0, x0 + t, y1, z0 + height, frame))
        boxes.append(_box(x1 - t, y0, z0, x1, y1, z0 + height, frame))
        boxes.append(_box(x0, y0, z0 + height - t, x1, y1, z0 + height, frame))
        boxes.append(_box(x0, y0, z0, x1, y1, z0 + .06, frame))
        for level in levels:
            boxes.append(_box(x0 + t, y0 + (t if face == "N" else 0),
                              z0 + level - .022, x1 - t, y1 - (t if face == "S" else 0),
                              z0 + level, frame))
        open_coord = y1 if face == "N" else y0
        details = _fill_details(fill, seed, "x", length, y1 - y0, levels, z0,
                                face == "N", open_coord, x0, x1)
    return plan.add(room, floor, kind, boxes, details, required=required, tags=tags)


def add_wall_panel(plan, room, floor, x0, y0, x1, y1, z0_rel, z1_rel, *,
                   material="shop_paint", frame=None, kind="wall_panel", required=True,
                   record_skip=True):
    base = plan.floor_z[floor]
    boxes = []
    if frame:
        t = .012
        boxes.append(_box(x0, y0, base + z0_rel, x1, y1, base + z0_rel + t, frame))
        boxes.append(_box(x0, y0, base + z1_rel - t, x1, y1, base + z1_rel, frame))
        if (x1 - x0) >= (y1 - y0):
            boxes.append(_box(x0, y0, base + z0_rel, x0 + t, y1, base + z1_rel, frame))
            boxes.append(_box(x1 - t, y0, base + z0_rel, x1, y1, base + z1_rel, frame))
        else:
            boxes.append(_box(x0, y0, base + z0_rel, x1, y0 + t, base + z1_rel, frame))
            boxes.append(_box(x0, y1 - t, base + z0_rel, x1, y1, base + z1_rel, frame))
    dx, dy = (x1 - x0), (y1 - y0)
    inset = .015
    if dx >= dy:
        boxes.append(_box(x0 + inset, y0 + .002, base + z0_rel + inset,
                          x1 - inset, y1 - .002, base + z1_rel - inset, material))
    else:
        boxes.append(_box(x0 + .002, y0 + inset, base + z0_rel + inset,
                          x1 - .002, y1 - inset, base + z1_rel - inset, material))
    if len(boxes) == 1:
        inner = plan.room_inner[(room, floor)]
        thin = boxes[0]
        low, high, mat = thin
        if high[0] - low[0] > high[1] - low[1]:
            lo = list(low)
            hi = list(high)
            mid = (lo[1] + hi[1]) / 2
            lo[1], hi[1] = mid - .008, mid + .008
            boxes = [(tuple(lo), tuple(hi), mat)]
    return plan.add(room, floor, kind, (), boxes, collision=False, required=required,
                    record_skip=record_skip)


def add_floor_mat(plan, room, floor, x0, y0, x1, y1, *, material="furniture",
                  thickness=.008, kind="floor_mat", required=True):
    base = plan.floor_z[floor]
    box = _box(x0, y0, base + .006, x1, y1, base + .006 + thickness, material)
    return plan.add(room, floor, kind, (), (box,), collision=False, required=required)


def add_reading_table(plan, room, floor, x0, y0, wx, wy, *, top_h=.76, seed=0,
                      chairs=4, lamps=2, books=2, chair_style="standard", kind="reading_table",
                      required=True, chair_required=False, tags=()):
    """Desk/table with chairs outside the footprint, lamps and books as details."""
    z0 = plan.zb(floor)
    top_z = z0 + top_h
    boxes = [_box(x0, y0, top_z - .04, x0 + wx, y0 + wy, top_z, "timber")]
    leg = .055
    inset = .07
    for lx in (x0 + inset, x0 + wx - inset - leg):
        for ly in (y0 + inset, y0 + wy - inset - leg):
            boxes.append(_box(lx, ly, z0, lx + leg, ly + leg, top_z - .04, "shop_joinery"))
    details = []
    for i in range(lamps):
        lx = x0 + wx * (i + .5) / max(1, lamps)
        ly = y0 + wy * .32
        details.append(_box(lx - .07, ly - .07, top_z, lx + .07, ly + .07, top_z + .025, "metal"))
        details.append(_box(lx - .012, ly - .012, top_z + .025, lx + .012, ly + .012,
                            top_z + .25, "metal"))
        details.append(_box(lx - .09, ly - .06, top_z + .25, lx + .09, ly + .06,
                            top_z + .33, "shop_joinery"))
    for i in range(books):
        bx = x0 + wx * (.30 + .38 * i)
        by = y0 + wy * .62
        details.append(_box(bx - .12, by - .08, top_z, bx + .12, by + .08,
                            top_z + .045 + .012 * (i % 2),
                            ("shop_paint", "shop_sign", "baseboard")[(seed + i) % 3]))
    piece_id = plan.add(room, floor, kind, boxes, details, required=required,
                        tags=tags + ("table",))
    if piece_id is None:
        return None
    if chairs >= 2:
        per_side = max(1, chairs // 2)
        centers = [x0 + wx * (i + .5) / per_side for i in range(per_side)]
        # north and south long sides; sitter faces table, backrest outermost
        for i, cx in enumerate(centers):
            for side, back, cy in (("N", "N", y0 + wy + .04 + .22),
                                   ("S", "S", y0 - .04 - .22)):
                if side == "S" and chairs == 2 and i != 0:
                    continue
                kwargs = dict(required=chair_required, tags=("table_chair",))
                if chair_style == "small":
                    kwargs.update(seat_h=.32, width=.30, depth=.30, frame="shop_joinery",
                                  seat_mat="timber", back_mat="timber")
                add_chair(plan, room, floor, cx, cy, back, kind="chair", **kwargs)
    return piece_id


def _asset_h(asset_id, scale=1.0):
    from . import infinigen_library
    return infinigen_library.asset_def(asset_id).dimensions[2] * scale


def _asset_dims(asset_id, scale=1.0, yaw_deg=0.0):
    from . import infinigen_library
    w, d, h = infinigen_library.asset_def(asset_id).dimensions
    if int(round(yaw_deg)) % 180 == 90:
        w, d = d, w
    return w * scale, d * scale, h * scale


def _inside(plan, room, floor, cx, cy, asset_id, scale=1.0, yaw_deg=0.0):
    w, d, _ = _asset_dims(asset_id, scale, yaw_deg)
    inner = plan.room(room, floor)
    return (cx - w / 2 >= inner[0] - 1e-6 and cx + w / 2 <= inner[2] + 1e-6 and
            cy - d / 2 >= inner[1] - 1e-6 and cy + d / 2 <= inner[3] + 1e-6)


def add_asset_table(plan, room, floor, cx, cy, *, scale=1.0, kind="dining_table",
                    chairs=4, required=True, chair_required=False, chair_scale=.82,
                    detail=True, tags=()):
    table_id = plan.add_asset(room, floor, kind, "dining_table", cx, cy, scale=scale,
                              required=required, tags=tags + ("table",))
    if table_id is None:
        return None
    z0 = plan.zb(floor)
    top = z0 + _asset_h("dining_table", scale)
    tw, td, _ = _asset_dims("dining_table", scale)
    half_w, half_d = tw / 2, td / 2
    if detail:
        details = []
        for dx in (-tw * .24, tw * .24):
            lx, ly = cx + dx, cy + td * .16
            details.append(_box(lx - .06, ly - .05, top, lx + .06, ly + .05, top + .022, "metal"))
            details.append(_box(lx - .010, ly - .010, top + .022, lx + .010, ly + .010,
                                top + .21, "metal"))
            details.append(_box(lx - .075, ly - .045, top + .21, lx + .075, ly + .045,
                                top + .28, "shop_joinery"))
        for i, dx in enumerate((-.10, .10)):
            bx = cx + dx
            by = cy + td * .30 - .07
            details.append(_box(bx - .10, by - .065, top, bx + .10, by + .065,
                                top + .038, ("shop_paint", "shop_sign")[i]))
        plan.add(room, floor, "table_detail", (), details, collision=False,
                 required=False, record_skip=False)
    wx, wy, _ = _asset_dims("chair", chair_scale, 0)
    # chair rotated +/-90 deg: footprint x = canonical y, y = canonical x
    half_cx, half_cy = wy / 2, wx / 2
    gap = .03
    def try_chair(chx, chy, yaw):
        if not _inside(plan, room, floor, chx, chy, "chair", chair_scale, yaw):
            return None
        return plan.add_asset(room, floor, "chair", "chair", chx, chy, yaw_deg=yaw,
                              scale=chair_scale, required=chair_required,
                              record_skip=False, tags=("table_chair",))
    if chairs >= 4:
        offset = min(half_w - half_cx - .012, half_cx + .022)
        if offset > 0:
            for sx in (-offset, offset):
                try_chair(cx + sx, cy - half_d - gap - half_cy, 90)
                try_chair(cx + sx, cy + half_d + gap + half_cy, -90)
    elif chairs == 2:
        try_chair(cx, cy - half_d - gap - half_cy, 90)
        try_chair(cx, cy + half_d + gap + half_cy, -90)
    return table_id


def add_cafe_chair(plan, room, floor, cx, cy, facing, *, scale=.82, kind="chair",
                   required=False, record_skip=False, asset_id="chair"):
    yaw = {"E": 0, "N": 90, "W": 180, "S": -90}[facing]
    if not _inside(plan, room, floor, cx, cy, asset_id, scale, yaw):
        return None
    return plan.add_asset(room, floor, kind, asset_id, cx, cy, yaw_deg=yaw, scale=scale,
                          required=required, record_skip=record_skip)


# ---------------------------------------------------------------------------
# Library interior (L-01 Reading Court: quiet, warm public library)

def _library_stack_rows(plan, room, floor, w):
    """Double-sided open-stack rows kept compatible with the existing light hints."""
    z = plan.floor_z[floor]
    z0 = plan.zb(floor)
    x = 9.2
    shelves = []
    while x + .55 < w - .6:
        shelves.append((x, x + .42))
        boxes = [_box(x, 7.65, z + .04, x + .42, 9.35, z + 1.85, "timber"),
                 _box(x, 7.65, z0, x + .42, 7.69, z + 1.90, "shop_joinery"),
                 _box(x, 9.31, z0, x + .42, 9.35, z + 1.90, "shop_joinery"),
                 _box(x, 7.63, z + 1.85, x + .42, 9.37, z + 1.90, "shop_joinery"),
                 _box(x + .02, 7.69, z0, x + .40, 9.31, z + .04, "shop_joinery")]
        details = []
        for side in (-1, 1):
            book_x = x - .12 if side < 0 else x + .42
            for level in (.32, .82, 1.32):
                for index in range(7):
                    by = 7.75 + index * .22
                    mat = BOOK_MATERIALS[(index + floor + (1 if side > 0 else 0)) % len(BOOK_MATERIALS)]
                    height = (.27, .33, .29, .31)[(index + (1 if side > 0 else 0)) % 4]
                    details.append(_box(book_x, by, z + level, book_x + .12, by + .18,
                                        z + level + height, mat))
        plan.add(room, floor, "open_stack_row", boxes, details, tags=("stacks", "books"))
        x += 1.5
    aisle_edges = ([(4.5, shelves[0][0])] +
                   [(left[1], right[0]) for left, right in zip(shelves, shelves[1:])] +
                   [(shelves[-1][1], w)])
    plan.building.lighting_positions[f"library_reading{floor}"] = [
        ((left + right) / 2, 8.5) for left, right in aisle_edges if right - left >= .6]
    return shelves


def _library_front_table(plan, room, floor, w, *, kind, chair_style="standard"):
    """Required Infinigen dining table inside the 10.0..w, 1.0..3.5 reading zone."""
    tw, td, _ = _asset_dims("dining_table", 1.0)
    cx = w - .30 - tw / 2 - .04
    cy = 1.35 + td / 2
    return add_asset_table(plan, room, floor, cx, cy, scale=1.0, kind=kind,
                           chairs=4, required=True, chair_required=False)


def _library_stack_shelves(plan, room, floor, x_start, y_low, y_high, count, seed):
    inner = plan.room(room, floor)
    for index in range(count):
        cy = y_low + .4614 + index * (.9228 + .05)
        if cy + .4614 > min(y_high, inner[3]) + 1e-6:
            break
        plan.add_asset(room, floor, "stacks_shelf", "large_shelf",
                       inner[0] + .01 + .1713, cy, scale=1.0, required=index == 0,
                       tags=("stacks", "infinigen"))


def _library_f0(plan, w):
    b = plan.building
    floor = 0
    z0 = plan.zb(floor)
    # ---- staff workroom (0,0,4.5,6.5)
    room = "library_staff"
    inner = plan.room(room, floor)
    desk_cx, desk_cy = inner[0] + .02 + .3726, inner[1] + .8 + .592
    plan.add_asset(room, floor, "staff_desk", "desk", desk_cx, desk_cy, scale=1.0)
    desk_top = z0 + _asset_h("desk", 1.0)
    plan.add_asset(room, floor, "desk_lamp", "desk_lamp",
                   inner[0] + .62, inner[1] + 1.06, scale=.35, collision=False,
                   z_base=desk_top)
    plan.add_asset(room, floor, "book_stack", "book_stack",
                   inner[0] + .36, inner[1] + 1.72, scale=.5, collision=False,
                   z_base=desk_top, yaw_deg=20)
    plan.add_asset(room, floor, "office_chair", "office_chair",
                   inner[0] + 1.058, inner[1] + 1.392, yaw_deg=180, scale=.78,
                   required=True)
    # three Infinigen bookcases as staff storage along the rear wall (open south)
    for index in range(3):
        cx = .45 + index * .60
        plan.add_asset(room, floor, "staff_cabinet", "bookcase", cx,
                       inner[3] - .01 - .3816 / 2, yaw_deg=-90, scale=1.0,
                       required=index == 0)
    # built-in book trolley and low window bench
    px0, py0 = inner[2] - .95, inner[3] - .62
    add_piece(plan, room, floor, "book_trolley", [
        _box(px0, py0, z0 + .50, px0 + .55, py0 + .38, z0 + .55, "timber"),
        _box(px0 + .02, py0 + .02, z0, px0 + .05, py0 + .36, z0 + .50, "steel"),
        _box(px0 + .50, py0 + .02, z0, px0 + .53, py0 + .36, z0 + .50, "steel"),
        _box(px0 + .02, py0 + .02, z0, px0 + .53, py0 + .05, z0 + .50, "steel"),
        _box(px0 + .02, py0 + .33, z0, px0 + .53, py0 + .36, z0 + .50, "steel"),
    ], [_box(px0 + .08, py0 + .08, z0 + .55, px0 + .47, py0 + .32, z0 + .68, "shop_paint")],
        required=False, record_skip=False)
    add_bench(plan, room, floor, inner[0] + 1.0, inner[1] + .03, inner[0] + 3.55,
              inner[1] + .40, seat_h=.42, frame="timber", seat_mat="shop_joinery",
              kind="window_bench", cushions=2)

    # ---- lobby (4.5,0,10,6.5)
    room = "library_lobby"
    inner = plan.room(room, floor)
    add_floor_mat(plan, room, floor, 5.85, inner[1] + .05, 8.25, inner[1] + .92,
                  material="furniture", kind="entry_mat")
    welcome_cx, welcome_cy = 8.88, 1.43
    plan.add_asset(room, floor, "welcome_desk", "desk", welcome_cx, welcome_cy,
                   yaw_deg=90, scale=1.15)
    welcome_top = z0 + _asset_h("desk", 1.15)
    plan.add_asset(room, floor, "office_chair", "office_chair", 8.95, 2.12,
                   yaw_deg=-90, scale=.72)
    plan.add_asset(room, floor, "desk_lamp", "desk_lamp", 9.22, 1.36, scale=.34,
                   collision=False, z_base=welcome_top)
    plan.add_asset(room, floor, "book_stack", "book_stack", 8.48, 1.36, scale=.5,
                   collision=False, z_base=welcome_top, yaw_deg=-15)
    add_piece(plan, room, floor, "book_return_bin", [
        _box(7.42, inner[1] + 1.06, z0, 7.82, inner[1] + 1.50, z0 + .82, "furniture"),
        _box(7.40, inner[1] + 1.04, z0 + .82, 7.84, inner[1] + 1.52, z0 + .88, "timber"),
    ], [], kind="return_bin")
    for index in range(2):
        plan.add_asset(room, floor, "new_arrivals_shelf", "large_shelf",
                       inner[0] + .01 + .1713, inner[1] + .5 + .4614 + index * .973,
                       scale=1.0, required=index == 0, tags=("books",))
    # west-wall library directory panel (non-colliding detail)
    add_wall_panel(plan, room, floor, inner[0], 3.08, inner[0] + .03, 3.25,
                   1.0, 2.0, material="shop_paint", frame="shop_joinery",
                   kind="directory_panel", required=False)

    # ---- children (10,0,w,6.5)
    room = "library_children"
    _library_front_table(plan, room, floor, w, kind="family_reading_table")
    inner = plan.room(room, floor)
    # low cubby divider between lobby and children (Infinigen cell shelf along y)
    plan.add_asset(room, floor, "low_divider_shelf", "cell_shelf",
                   inner[0] + .01 + .3631 * .85 / 2, inner[1] + 1.45 + 1.8189 * .85 / 2,
                   yaw_deg=180, scale=.85, required=True)
    # two Infinigen bookcases on each solid front pier (open north, away from front wall)
    for pier_x0 in (12.6, 17.0):
        for k in range(2):
            cx = pier_x0 + .20 + k * .53
            wbc, dbc, _ = _asset_dims("bookcase", .85, 90)
            if (cx - wbc / 2 >= inner[0] and cx + wbc / 2 <= inner[2]):
                plan.add_asset(room, floor, "picture_book_display", "bookcase", cx,
                               inner[1] + .01 + dbc / 2, yaw_deg=90, scale=.85,
                               required=False, record_skip=False, tags=("children",))
    # low children activity tables (Infinigen dining table scaled down)
    for index, (tx, ty) in enumerate(((11.6, 2.55), (15.6, 2.55))):
        ok = plan.add_asset(room, floor, "children_table", "dining_table", tx, ty,
                            scale=.78, required=False, tags=("children",))
        if ok:
            for sx, sy in ((-.55, 0), (.55, 0), (0, -.57), (0, .57)):
                plan.add_asset(room, floor, "children_stool", "bar_chair",
                               tx + sx, ty + sy, scale=.42, required=False,
                               record_skip=False, tags=("children",))
    # low window bench under right-wall window R2 (below sill) and story rug
    bx1 = inner[2] - .02
    add_bench(plan, room, floor, bx1 - .38, 4.05, bx1, 6.08, seat_h=.42,
              frame="timber", seat_mat="shop_joinery", kind="window_bench",
              cushions=2, required=False)
    if 14.86 >= inner[0] and 16.94 <= inner[2] and 4.31 >= inner[1] and 6.39 <= inner[3]:
        plan.add_asset(room, floor, "story_rug", "rug", 15.9, 5.35, scale=.45,
                       collision=False, required=False, tags=("children",))

    # ---- reading0 (4.5,6.5,w,10.4)
    room = "library_reading0"
    _library_stack_rows(plan, room, floor, w)
    add_asset_table(plan, room, floor, 5.8, 9.0, scale=1.0, kind="reading_table",
                    chairs=4, required=True, chair_required=False)
    add_piece(plan, room, floor, "return_cart", [
        _box(8.15, 6.75, z0 + .50, 8.70, 7.13, z0 + .55, "timber"),
        _box(8.17, 6.77, z0, 8.20, 7.11, z0 + .50, "steel"),
        _box(8.65, 6.77, z0, 8.68, 7.11, z0 + .50, "steel"),
        _box(8.17, 6.77, z0, 8.68, 6.80, z0 + .50, "steel"),
        _box(8.17, 7.08, z0, 8.68, 7.11, z0 + .50, "steel"),
    ], [_box(8.23, 6.83, z0 + .55, 8.62, 7.05, z0 + .67, "shop_paint")],
        kind="return_cart", required=False, record_skip=False)

    # ---- wing0 (4.5,10.4,wing_width,15.6)
    room = "library_wing0"
    inner = plan.room(room, floor)
    _library_stack_shelves(plan, room, floor, 5.1, 11.0, 14.3, 3, 13)
    add_bench(plan, room, floor, 5.1, inner[3] - .40, min(7.8, inner[2] - .2),
              inner[3] - .02, seat_h=.42, frame="timber", seat_mat="shop_joinery",
              kind="window_bench", cushions=2, required=False)
    add_asset_table(plan, room, floor, 6.85, 12.65, scale=1.0, kind="reading_table",
                    chairs=4, required=True, chair_required=False)


def _library_f1(plan, w):
    b = plan.building
    floor = 1
    z0 = plan.zb(floor)
    # ---- group study (0,0,4.5,6.5)
    room = "library_group_study"
    inner = plan.room(room, floor)
    add_asset_table(plan, room, floor, 1.65, 1.80, scale=1.0, kind="group_table",
                    chairs=4, required=True, chair_required=False)
    add_wall_panel(plan, room, floor, inner[0], 1.15, inner[0] + .03, 3.15,
                   1.0, 2.0, material="shop_paint", frame="shop_joinery",
                   kind="whiteboard")
    for index in range(2):
        plan.add_asset(room, floor, "study_bookshelf", "large_shelf",
                       inner[0] + .40 + .4614 + index * .973,
                       inner[3] - .01 - .3426 / 2, yaw_deg=-90, scale=1.0,
                       required=index == 0)
    add_piece(plan, room, floor, "group_cart", [
        _box(inner[2] - 1.15, 1.0, z0 + .48, inner[2] - .55, 1.40, z0 + .53, "timber"),
        _box(inner[2] - 1.13, 1.02, z0, inner[2] - 1.10, 1.38, z0 + .48, "steel"),
        _box(inner[2] - .60, 1.02, z0, inner[2] - .57, 1.38, z0 + .48, "steel"),
    ], [_box(inner[2] - 1.08, 1.07, z0 + .53, inner[2] - .62, 1.33, z0 + .64, "shop_paint")],
        kind="study_cart", required=False, record_skip=False)

    # ---- upper hall (4.5,0,10,6.5)
    room = "library_upper_hall"
    inner = plan.room(room, floor)
    add_bench(plan, room, floor, inner[0] + 1.05, inner[1] + .03,
              8.35, inner[1] + .40, seat_h=.42, frame="timber",
              seat_mat="shop_joinery", kind="window_bench", cushions=2, required=False)
    for index in range(2):
        plan.add_asset(room, floor, "hold_shelf", "large_shelf",
                       inner[0] + .01 + .1713, inner[1] + .5 + .4614 + index * .973,
                       scale=1.0, required=index == 0)
    disp_id = plan.add_asset(room, floor, "display_table", "dining_table",
                             8.95, 1.55, scale=.8, required=True)
    if disp_id:
        disp_top = z0 + _asset_h("dining_table", .8)
        plan.add_asset(room, floor, "display_table_book", "book_stack", 8.95, 1.45,
                       scale=.55, collision=False, z_base=disp_top, yaw_deg=35)
        plan.add_asset(room, floor, "display_table_bowl", "bowl", 9.15, 1.72,
                       scale=1.0, collision=False, z_base=disp_top)
    add_piece(plan, room, floor, "opac_kiosk", [
        _box(inner[2] - .48, 5.22, z0, inner[2] - .06, 5.92, z0 + .95, "shop_joinery"),
        _box(inner[2] - .44, 5.26, z0 + .95, inner[2] - .08, 5.88, z0 + 1.52, "shop_joinery"),
        _box(inner[2] - .40, 5.30, z0 + 1.10, inner[2] - .12, 5.84, z0 + 1.46, "shop_paint"),
    ], [], kind="catalog_kiosk", required=False, record_skip=False)

    # ---- quiet (10,0,w,6.5)
    room = "library_quiet"
    _library_front_table(plan, room, floor, w, kind="study_table")
    inner = plan.room(room, floor)
    for index in range(3):
        plan.add_asset(room, floor, "quiet_bookshelf", "large_shelf",
                       inner[0] + .01 + .1713, inner[1] + .4 + .4614 + index * .973,
                       scale=1.0, required=index == 0)
    tw, td, _ = _asset_dims("dining_table", 1.0)
    half_w, half_d = tw / 2, td / 2
    req_cx = w - .30 - half_w - .04
    req_rect = (req_cx - half_w - .14, 1.35 - .1, req_cx + half_w + .14, 1.35 + td + .1)
    # Row A extras (north side against front windows), skipping the required table
    # and the quiet bookshelf row along the west wall.
    shelf_right = inner[0] + .3526
    east_limit = min(inner[2], w - .30 - .04)
    cx = max(inner[0] + half_w + .15, shelf_right + .12 + half_w)
    while cx + half_w <= east_limit + 1e-6:
        cand = (cx - half_w - .12, 1.30 - .05, cx + half_w + .12, 1.30 + td + .05)
        if not _overlap2(cand, req_rect):
            add_asset_table(plan, room, floor, cx, 1.30 + half_d, scale=1.0,
                            kind="study_table", chairs=4, required=True,
                            chair_required=False)
            cx += 2.9
        else:
            cx += .4
    # Row B tables (south half, clear of the door approach and wall)
    cx = 12.7
    while cx + half_w <= east_limit + 1e-6:
        add_asset_table(plan, room, floor, cx, 4.55 + half_d, scale=1.0,
                        kind="study_table", chairs=4, required=True,
                        chair_required=False)
        cx += 2.9

    # ---- reading1 (4.5,6.5,w,10.4)
    room = "library_reading1"
    _library_stack_rows(plan, room, floor, w)
    add_asset_table(plan, room, floor, 5.8, 9.0, scale=1.0, kind="reading_table",
                    chairs=4, required=True, chair_required=False)

    # ---- wing1 (4.5,10.4,wing_width,15.6)
    room = "library_wing1"
    inner = plan.room(room, floor)
    _library_stack_shelves(plan, room, floor, 5.1, 11.0, 14.3, 3, 23)
    add_bench(plan, room, floor, 5.1, inner[3] - .40, min(7.8, inner[2] - .2),
              inner[3] - .02, seat_h=.42, frame="timber", seat_mat="shop_joinery",
              kind="window_bench", cushions=2, required=False)
    add_asset_table(plan, room, floor, 6.75, 13.55, scale=1.0, kind="reading_table",
                    chairs=4, required=True, chair_required=False)


def build_library_interior(building):
    plan = InteriorPlan(building, "library-reading-court-interior")
    _library_f0(plan, building.w)
    _library_f1(plan, building.w)
    from .interior_surfaces import add_room_wall_finishes
    add_room_wall_finishes(plan)
    _finish(plan)


# ---------------------------------------------------------------------------
# Linear market interior (M-01 Stall Arcade: warm, robust civic market hall)

def _market_f0(plan):
    floor = 0
    z0 = plan.zb(floor)
    # ---- receiving (0,0,4.5,6.5)
    room = "market_receiving"
    inner = plan.room(room, floor)
    for index in range(2):
        plan.add_asset(room, floor, "parcel_shelf", "large_shelf",
                       inner[0] + .01 + .1713,
                       inner[1] + .15 + .4614 + index * .973,
                       scale=1.0, required=index == 0)
    bench_cx = inner[2] - .02 - (1.184 * 1.05) / 2
    bench_cy = .70 + (.7452 * 1.05) / 2
    plan.add_asset(room, floor, "packing_bench", "desk", bench_cx, bench_cy,
                   yaw_deg=90, scale=1.05)
    bench_top = z0 + _asset_h("desk", 1.05)
    add_piece(plan, room, floor, "packing_bench_detail", [], [
        _box(bench_cx - .52, bench_cy - .26, bench_top, bench_cx - .06, bench_cy + .08,
             bench_top + .17, "baseboard"),
        _box(bench_cx + .10, bench_cy - .20, bench_top, bench_cx + .46, bench_cy + .14,
             bench_top + .11, "shop_sign"),
    ], collision=False)
    pallet_id = plan.add_asset(room, floor, "receiving_pallet", "pallet", 3.15, 2.35,
                               scale=.5, required=True)
    if pallet_id:
        ptop = z0 + _asset_h("pallet", .5)
        add_piece(plan, room, floor, "receiving_pallet_crates", [], [
            _box(2.92, 2.12, ptop, 3.32, 2.54, ptop + .30, "baseboard"),
            _box(3.16, 2.20, ptop + .30, 3.44, 2.48, ptop + .48, "shop_sign"),
        ], collision=False)
    add_piece(plan, room, floor, "hand_truck", [
        _box(inner[2] - .12, inner[3] - .80, z0, inner[2] - .08, inner[3] - .74, z0 + 1.15, "steel"),
        _box(inner[2] - .48, inner[3] - .80, z0, inner[2] - .08, inner[3] - .76, z0 + .08, "steel"),
        _box(inner[2] - .48, inner[3] - .78, z0 + .08, inner[2] - .12, inner[3] - .70,
             z0 + .10, "steel"),
    ], [], kind="hand_truck", required=False, record_skip=False)

    # ---- aisle rear end-cap: bench, noticeboard, bin (keep main route clear)
    room = "market_aisle"
    inner = plan.room(room, floor)
    add_bench(plan, room, floor, 8.25, inner[3] - .40, 10.75, inner[3] - .02,
              seat_h=.45, frame="timber", seat_mat="furniture", cushions=3,
              kind="aisle_end_bench")
    add_wall_panel(plan, room, floor, 8.35, inner[3] - .035, 10.65, inner[3],
                   1.05, 2.0, material="shop_paint", frame="shop_joinery",
                   kind="community_noticeboard", required=False, record_skip=False)
    add_piece(plan, room, floor, "recycling_bin", [
        _box(10.28, 13.25, z0, 10.72, 13.69, z0 + .78, "steel"),
        _box(10.30, 13.27, z0 + .78, 10.70, 13.67, z0 + .84, "shop_joinery"),
    ], [], kind="bin", required=False, record_skip=False)

    # ---- storage_left (4.5,12,7,15.6)
    room = "market_storage_left"
    inner = plan.room(room, floor)
    sy = inner[3] - .01 - .3426 / 2
    for index in range(2):
        plan.add_asset(room, floor, "storage_shelf", "large_shelf",
                       inner[0] + .20 + .4614 + index * .9728, sy, yaw_deg=-90,
                       scale=1.0, required=index == 0)
    sp_id = plan.add_asset(room, floor, "storage_left_pallet", "pallet", 6.45, 14.0,
                           scale=.5, required=True)
    if sp_id:
        ptop = z0 + _asset_h("pallet", .5)
        add_piece(plan, room, floor, "storage_left_pallet_box", [], [
            _box(6.28, 13.84, ptop, 6.62, 14.16, ptop + .32, "baseboard"),
        ], collision=False)

    # ---- storage_right (11,12,18,15.6)
    room = "market_storage_right"
    inner = plan.room(room, floor)
    sy = inner[3] - .01 - .3426 / 2
    total = 6 * .9228 + 5 * .05
    start_x = inner[0] + (inner[2] - inner[0] - total) / 2
    for index in range(6):
        plan.add_asset(room, floor, "storage_shelf", "large_shelf",
                       start_x + .4614 + index * (.9228 + .05), sy,
                       yaw_deg=-90, scale=1.0, required=index == 0)
    for index, (px, py) in enumerate(((17.35, 12.85), (11.65, 13.9))):
        pid = plan.add_asset(room, floor, "storage_right_pallet", "pallet",
                             px, py, scale=.55, required=True)
        if pid:
            ptop = z0 + _asset_h("pallet", .55)
            add_piece(plan, room, floor, "storage_right_pallet_box", [], [
                _box(px - .22, py - .20, ptop, px + .18, py + .18, ptop + .34, "baseboard"),
            ], collision=False)


def _market_f1(plan):
    floor = 1
    z0 = plan.zb(floor)
    # ---- office (0,0,4.5,6.5)
    room = "market_office"
    inner = plan.room(room, floor)
    desk_w, desk_d, _ = _asset_dims("desk", 1.05)
    desk_cx = inner[0] + .02 + desk_w / 2
    desk_cy = inner[1] + .80 + desk_d / 2
    plan.add_asset(room, floor, "office_desk", "desk", desk_cx, desk_cy, scale=1.05)
    desk_top = z0 + _asset_h("desk", 1.05)
    plan.add_asset(room, floor, "office_chair", "office_chair", 1.25, 1.72,
                   yaw_deg=180, scale=.78, required=True)
    plan.add_asset(room, floor, "desk_lamp", "desk_lamp", .70, 1.05, scale=.35,
                   collision=False, z_base=desk_top)
    plan.add_asset(room, floor, "book_stack", "book_stack", .46, 1.94, scale=.5,
                   collision=False, z_base=desk_top, yaw_deg=25)
    for index in range(2):
        plan.add_asset(room, floor, "office_credenza", "large_shelf",
                       inner[0] + .15 + .4614 + index * .973,
                       inner[3] - .01 - .3426 / 2, yaw_deg=-90, scale=1.0,
                       required=index == 0)
    iv_id = add_asset_table(plan, room, floor, 2.8, 1.75, scale=1.0,
                            kind="interview_table", chairs=2, required=True,
                            chair_required=False)
    add_wall_panel(plan, room, floor, inner[0], .95, inner[0] + .03, 2.85,
                   1.05, 1.85, material="shop_paint", frame="shop_joinery",
                   kind="office_noticeboard", required=False, record_skip=False)

    # ---- civic assembly (4.5,0,18,15.6)
    room = "civic_assembly"
    inner = plan.room(room, floor)
    add_piece(plan, room, floor, "assembly_dais", [
        _box(11.0, inner[1] + .25, z0, 15.5, inner[1] + 2.0, z0 + .14, "shop_joinery"),
        _box(10.97, inner[1] + .22, z0 + .14, 15.53, inner[1] + 2.03, z0 + .18, "stone"),
    ], [], kind="assembly_dais")
    add_piece(plan, room, floor, "lectern", [
        _box(12.45, inner[1] + .72, z0 + .18, 13.45, inner[1] + 1.28, z0 + .93, "timber"),
        _box(12.39, inner[1] + .66, z0 + .93, 13.51, inner[1] + 1.34, z0 + .98, "stone"),
    ], [], kind="lectern")
    # eight rows of Infinigen chairs in three banks with a cross aisle (80 seats)
    rows = (2.90, 3.82, 4.74, 5.66, 7.75, 8.67, 9.59, 10.51)
    bank_centers = (10.72, 11.27, 11.82, 12.37,
                    13.73, 14.28, 14.83, 15.38,
                    16.58, 17.13)
    for cy in rows:
        for cx in bank_centers:
            plan.add_asset(room, floor, "assembly_seat", "chair", cx, cy,
                           yaw_deg=-90, scale=.8, required=True, tags=("assembly",))
    add_leg_table(plan, room, floor, 10.55, inner[3] - .50, 6.0, .42, top_h=.88,
                  top_mat="timber", leg_mat="shop_joinery", kind="rear_credenza")
    add_piece(plan, room, floor, "credenza_detail", [], [
        _box(11.10, inner[3] - .42, z0 + .90, 11.55, inner[3] - .16, z0 + 1.12, "steel"),
        _box(12.30, inner[3] - .42, z0 + .90, 12.70, inner[3] - .18, z0 + 1.04, "shop_paint"),
        _box(14.10, inner[3] - .42, z0 + .90, 14.55, inner[3] - .16, z0 + 1.10, "shop_joinery"),
        _box(15.60, inner[3] - .42, z0 + .90, 16.05, inner[3] - .18, z0 + 1.02, "shop_sign"),
    ], collision=False)
    for index in range(4):
        plan.add_asset(room, floor, "assembly_display_shelf", "large_shelf",
                       inner[0] + .01 + .1713, 8.55 + .4614 + index * (.9228 + .05),
                       scale=1.0, required=index == 0)
    for index in range(3):
        plan.add_asset(room, floor, "community_cabinet", "large_shelf",
                       inner[2] - .01 - .1713, 12.15 + .4614 + index * (.9228 + .05),
                       yaw_deg=180, scale=1.0, required=index == 0)


def build_market_interior(building):
    plan = InteriorPlan(building, "market-stall-arcade-interior")
    from .market_trade_interior import build_market_trade_stalls
    build_market_trade_stalls(plan)
    _market_f0(plan)
    _market_f1(plan)
    from .interior_surfaces import add_room_wall_finishes
    add_room_wall_finishes(plan)
    _finish(plan)


# ---------------------------------------------------------------------------
# Summary / metadata

def _finish(plan):
    building = plan.building
    rooms = {}
    for item in plan.items:
        key = (item["room"], item["floor"])
        bucket = rooms.setdefault(key, dict(room=item["room"], floor=item["floor"],
                                            pieces=0, collision_pieces=0, detail_only_pieces=0,
                                            primary_boxes=0, detail_boxes=0, kinds=[]))
        bucket["pieces"] += 1
        if item["collision"]:
            bucket["collision_pieces"] += 1
            bucket["primary_boxes"] += item["box_count"]
            bucket["detail_boxes"] += item["detail_count"]
        else:
            bucket["detail_only_pieces"] += 1
            bucket["detail_boxes"] += item["box_count"]
        if item["kind"] not in bucket["kinds"]:
            bucket["kinds"].append(item["kind"])
    room_list = []
    for key in sorted(rooms, key=lambda k: (k[1], k[0])):
        bucket = rooms[key]
        bucket["kinds"] = sorted(bucket["kinds"])
        room_list.append(bucket)
    totals = dict(
        pieces=len(plan.items),
        collision_pieces=sum(1 for i in plan.items if i["collision"]),
        detail_only_pieces=sum(1 for i in plan.items if not i["collision"]),
        primary_boxes=sum(i["box_count"] for i in plan.items if i["collision"]),
        detail_boxes=sum((i["detail_count"] if i["collision"] else i["box_count"])
                         for i in plan.items),
        skipped=len(plan.skipped),
        floors=[dict(floor=f, pieces=sum(1 for i in plan.items if i["floor"] == f),
                     collision_boxes=sum(i["box_count"] for i in plan.items
                                         if i["floor"] == f and i["collision"]),
                     detail_boxes=sum((i["detail_count"] if i["collision"] else i["box_count"])
                                      for i in plan.items if i["floor"] == f))
                for f in range(building.floors)],
    )
    building.interior = dict(
        design=plan.design, version=DESIGN_VERSION, items=plan.items,
        skipped=plan.skipped, rooms=room_list, totals=totals,
        clearance=dict(route_m=ROUTE_CLEARANCE, door_approach_m=DOOR_APPROACH_DEPTH,
                       window_keep_clear_m=WINDOW_KEEP_CLEAR_DEPTH,
                       floor_offset_m=FLOOR_OFFSET, ceiling_gap_m=MIN_CEILING_GAP),
        materials=dict(MATERIAL_PLACEHOLDERS),
    )
    from .interior_mapping import build_interior_mapping
    building.interior_mapping = build_interior_mapping(building)
    if hasattr(building, "interior_stalls"):
        building.interior["market_stalls"] = building.interior_stalls
    from . import interior_surfaces as _surfaces
    schedule = _surfaces.build_lighting_schedule(building)
    building.interior_lighting = schedule
    building.interior_room_designs = {}
    for room in building.rooms:
        design = _surfaces.room_design(room["id"], room.get("trade"))
        if design is not None:
            building.interior_room_designs[(room["id"], room["floor"])] = design
    building.interior_surfaces = _surfaces.surfaces_metadata(building, schedule)
    building.interior_summary = dict(
        design=plan.design, version=DESIGN_VERSION, status="procedural-prototype",
        units="m", placement="building-local XYZ Z-up",
        clearance=building.interior["clearance"],
        material_placeholders=building.interior["materials"],
        totals=totals, rooms=room_list,
        skipped=plan.skipped,
        surfaces=building.interior_surfaces,
        **({"market_stalls": building.interior_stalls}
           if hasattr(building, "interior_stalls") else {}),
        notes=[
            "Furniture is added to existing collision floor chunks and non-colliding detail chunks; no new chunk types or runtime code.",
            "All furniture is inside its room's wall-face bounds and inside the footprint; routes, door approaches, windows above sill and stair void are kept clear as geometric checks only.",
            "No structural, fire, egress, accessibility or code compliance is claimed.",
        ])


def interior_metadata(building):
    return getattr(building, "interior_summary", None)
