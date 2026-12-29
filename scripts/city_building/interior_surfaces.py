"""Per-room interior surfaces (walls, floors, ceilings) and lighting design.

This module defines a functional room schedule for the library and linear
market prototypes and turns its wall/floor/ceiling/lighting intent into
existing-placeholder-material detail geometry and export fixture descriptors.
It does not modify frozen structure, openings, storeys or clearances, and it
does not claim fire/egress/accessibility or illuminance-code compliance.
"""

import math

WALL_MARGIN = .03
BASE_LAYER_T = .004
DADO_LAYER_T = .008
SKIRT_LAYER_T = .010
SKIRT_HEIGHT = .10
DADO_DEFAULT_H = .95
LINING_TOP = 2.82
VALID_SURFACES = {"shop_paint", "wainscot", "baseboard", "concrete", "partition",
                  "timber", "vinyl", "epoxy", "ceiling_paint", "shop_joinery"}


def _design(*, wall_base, wall_form, dado_material, dado_h, accent,
            floor_material, floor_form, ceiling_material, ceiling_form,
            daylight, artificial):
    if wall_base not in VALID_SURFACES or floor_material not in VALID_SURFACES:
        raise ValueError("unknown interior surface placeholder")
    if dado_material is not None and dado_material not in VALID_SURFACES:
        raise ValueError("unknown dado surface placeholder")
    if ceiling_material not in VALID_SURFACES:
        raise ValueError("unknown ceiling surface placeholder")
    return dict(
        wall=dict(base_material=wall_base, base_form=wall_form,
                  dado_material=dado_material, dado_height_m=dado_h,
                  baseboard_material="baseboard", baseboard_height_m=SKIRT_HEIGHT,
                  accent=accent),
        floor=dict(material=floor_material, form=floor_form),
        ceiling=dict(material=ceiling_material, form=ceiling_form),
        daylight=dict(strategy=daylight, dynamic_simulation=False,
                      source="frozen exterior wall openings/windows only"),
        artificial=dict(strategy=artificial),
    )


ROOM_DESIGNS = {
    # ---- Library (L-01 Reading Court)
    "library_staff": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material=None, dado_h=0,
        accent="no applied accent; staff notice/working wall", floor_material="vinyl",
        floor_form="sheet vinyl", ceiling_material="ceiling_paint",
        ceiling_form="flat painted soffit", daylight="front/side window openings",
        artificial="utility flush ceiling fixture(s)"),
    "library_lobby": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="directory panel on west wall (existing wall detail)",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="D0 glazed entrance and front/side windows",
        artificial="recessed panel lights along the lobby axis plus a welcome-desk track accent"),
    "library_children": _design(
        wall_base="shop_paint", wall_form="washable painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="picture-book display joinery along front piers",
        floor_material="vinyl", floor_form="sheet vinyl", ceiling_material="ceiling_paint",
        ceiling_form="washable flat painted soffit",
        daylight="front and right-side windows",
        artificial="broad panel grid plus track accents at picture-book displays"),
    "library_reading0": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="stack end panels (existing box rows)",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="timber", ceiling_form="timber acoustic panel ceiling placeholder",
        daylight="side/rear windows and lobby borrow",
        artificial="linear panel row aligned between the stack aisles"),
    "library_reading1": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="stack end panels (existing box rows)",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="timber", ceiling_form="timber acoustic panel ceiling placeholder",
        daylight="side/rear upper windows",
        artificial="linear panel row aligned between the stack aisles"),
    "library_wing0": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="wing stack shelving", floor_material="timber",
        floor_form="sealed timber boards", ceiling_material="timber",
        ceiling_form="timber acoustic panel ceiling placeholder",
        daylight="wing side/rear windows", artificial="recessed panel row along the wing"),
    "library_wing1": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="wing stack shelving", floor_material="timber",
        floor_form="sealed timber boards", ceiling_material="timber",
        ceiling_form="timber acoustic panel ceiling placeholder",
        daylight="wing side/rear upper windows", artificial="recessed panel row along the wing"),
    "library_group_study": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="whiteboard on west wall (existing wall detail)",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="front windows", artificial="panel row plus whiteboard track accent"),
    "library_upper_hall": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="display table and catalog kiosk zone",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="front/upper windows", artificial="panel grid plus display-table track accent"),
    "library_quiet": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="quiet bookshelf row on west wall",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="timber", ceiling_form="timber acoustic panel ceiling placeholder",
        daylight="front and right-side upper windows",
        artificial="panel grid over the study tables"),
    # ---- Linear market (M-01 Stall Arcade)
    "market_receiving": _design(
        wall_base="concrete", wall_form="exposed sealed concrete", dado_material=None, dado_h=0,
        accent="pallet/parcel logistics zone", floor_material="epoxy",
        floor_form="sealed epoxy resin", ceiling_material="concrete",
        ceiling_form="exposed concrete soffit placeholder",
        daylight="front window and service door opening",
        artificial="industrial flush ceiling fixtures"),
    "market_aisle": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="community noticeboard on the rear end wall",
        floor_material="epoxy", floor_form="sealed epoxy resin",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="front entries and borrowed stall-window light",
        artificial="linear panel row along the aisle plus end-cap noticeboard accent"),
    "market_storage_left": _design(
        wall_base="concrete", wall_form="exposed sealed concrete", dado_material=None, dado_h=0,
        accent="storage shelving and pallet bay", floor_material="epoxy",
        floor_form="sealed epoxy resin", ceiling_material="concrete",
        ceiling_form="exposed concrete soffit placeholder",
        daylight="no direct exterior opening",
        artificial="flush industrial ceiling fixture"),
    "market_storage_right": _design(
        wall_base="concrete", wall_form="exposed sealed concrete", dado_material=None, dado_h=0,
        accent="storage shelving and pallet bay", floor_material="epoxy",
        floor_form="sealed epoxy resin", ceiling_material="concrete",
        ceiling_form="exposed concrete soffit placeholder",
        daylight="no direct exterior opening",
        artificial="flush industrial ceiling fixture row"),
    "market_office": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="noticeboard on west wall (existing wall detail)",
        floor_material="vinyl", floor_form="sheet vinyl", ceiling_material="ceiling_paint",
        ceiling_form="flat painted soffit", daylight="front window",
        artificial="recessed panel plus desk track accent"),
    "civic_assembly": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="dais, lectern and credenza zone",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="upper side/rear windows",
        artificial="panel grid over seating plus lectern track accent"),
}


TRADE_STALL_DESIGNS = {
    "produce": _design(
        wall_base="shop_paint", wall_form="washable painted plaster",
        dado_material="shop_joinery", dado_h=DADO_DEFAULT_H,
        accent="stepped produce island, green washable dado and passive cool-cabinet placeholder",
        floor_material="epoxy", floor_form="sealed washable epoxy resin",
        ceiling_material="concrete", ceiling_form="exposed concrete soffit placeholder",
        daylight="front window for front stalls; arcade/lobby borrow for rear stalls",
        artificial="one recessed panel plus two cool-white track accents over the produce tiers"),
    "dry_goods": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="gravity-bin counter, pantry shelving and sack stack",
        floor_material="vinyl", floor_form="coved vinyl sheet placeholder",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="front window for front stalls; arcade/lobby borrow for rear stalls",
        artificial="one recessed panel plus two warm track accents over bins and pantry shelving"),
    "crafts": _design(
        wall_base="partition", wall_form="painted plaster", dado_material="timber",
        dado_h=DADO_DEFAULT_H, accent="work counter, cubby shelving, toolboard and studio display",
        floor_material="timber", floor_form="sealed timber studio boards",
        ceiling_material="ceiling_paint", ceiling_form="flat painted soffit",
        daylight="front window for front stalls; arcade/lobby borrow for rear stalls",
        artificial="neutral panel lights plus track accents over display table and workbench"),
    "books": _design(
        wall_base="shop_paint", wall_form="painted plaster", dado_material="wainscot",
        dado_h=DADO_DEFAULT_H, accent="service counter, tall wall shelving and browse table",
        floor_material="timber", floor_form="sealed timber boards",
        ceiling_material="timber", ceiling_form="warm timber acoustic panel placeholder",
        daylight="front window for front stalls; arcade/lobby borrow for rear stalls",
        artificial="two warm panels plus one warm track accent over the browse table"),
}


def room_design(room_id, trade=None):
    if room_id.startswith("market_stall_"):
        return TRADE_STALL_DESIGNS.get(trade)
    return ROOM_DESIGNS.get(room_id)


def _subtract_intervals(start, end, blocks):
    spans = [(start, end)]
    for a, b in blocks:
        nxt = []
        for s, e in spans:
            if b <= s + 1e-6 or a >= e - 1e-6:
                nxt.append((s, e))
            else:
                if a > s + 1e-6:
                    nxt.append((s, a))
                if b < e - 1e-6:
                    nxt.append((b, e))
        spans = nxt
    return [(s, e) for s, e in spans if e - s > .02]


def _strip_box(horizontal, fixed, inward, a, b, z0, z1, thickness, material):
    if horizontal:
        lo, hi = sorted((fixed, fixed + inward * thickness))
        return ((a, lo, z0), (b, hi, z1), material)
    lo, hi = sorted((fixed, fixed + inward * thickness))
    return ((lo, a, z0), (hi, b, z1), material)


def _edge_openings(building, level, floor_z, axis, line):
    walls = [w for w in building.walls
             if int(round(w["z"] / building.h)) == level and w["axis"] == axis
             and abs(w["line"] - line) <= .06]
    if not walls:
        return None
    span_lo = min(w["span"][0] for w in walls)
    span_hi = max(w["span"][1] for w in walls)
    openings = []
    for wall in walls:
        for a, b, low, high, kind in wall["openings"]:
            openings.append((a, b, floor_z + low, floor_z + high, kind))
    return span_lo, span_hi, openings


def add_room_wall_finishes(plan):
    """Add thin non-colliding wall paint/dado/skirting detail boxes per room."""
    building = plan.building
    t = building.t
    top_rel = min(LINING_TOP, plan.h - plan.slab - .08 - .02)
    trades = {(r["id"], r["floor"]): r.get("trade") for r in building.rooms}
    added = 0
    for (room_id, floor), room in sorted(plan.rooms.items(),
                                          key=lambda kv: (kv[0][1], kv[0][0])):
        design = room_design(room_id, trades.get((room_id, floor)))
        if design is None:
            continue
        wall = design["wall"]
        floor_z = plan.floor_z[floor]
        x0, y0, x1, y1 = room.rect
        ix0, iy0, ix1, iy1 = room.inner
        edges = (
            ("S", True, x0 + t / 2, x1 - t / 2, "x", y0, iy0, 1.0),
            ("N", True, x0 + t / 2, x1 - t / 2, "x", y1, iy1, -1.0),
            ("W", False, y0 + t / 2, y1 - t / 2, "y", x0, ix0, 1.0),
            ("E", False, y0 + t / 2, y1 - t / 2, "y", x1, ix1, -1.0),
        )
        boxes = []
        for _, horizontal, inner_a, inner_b, axis, line, fixed, inward in edges:
            found = _edge_openings(building, floor, floor_z, axis, line)
            if found is None:
                continue
            wall_a, wall_b, openings = found
            seg_a, seg_b = max(inner_a, wall_a), min(inner_b, wall_b)
            if seg_b - seg_a <= .04:
                continue
            # mid-height painted wall lining, leaving openings clear
            blocks = [(a - WALL_MARGIN, b + WALL_MARGIN) for a, b, *_ in openings]
            for s, e in _subtract_intervals(seg_a, seg_b, blocks):
                boxes.append(_strip_box(horizontal, fixed, inward, s, e,
                                        floor_z + .012, floor_z + top_rel,
                                        BASE_LAYER_T, wall["base_material"]))
            dado_h = wall["dado_height_m"]
            if wall["dado_material"] and dado_h > .05:
                blocks = [(a - WALL_MARGIN, b + WALL_MARGIN)
                          for a, b, lo, hi, _ in openings
                          if lo < floor_z + dado_h + .02]
                for s, e in _subtract_intervals(seg_a, seg_b, blocks):
                    boxes.append(_strip_box(horizontal, fixed, inward, s, e,
                                            floor_z + .012, floor_z + dado_h,
                                            DADO_LAYER_T, wall["dado_material"]))
            blocks = [(a - WALL_MARGIN, b + WALL_MARGIN)
                      for a, b, lo, hi, kind in openings
                      if kind == "door" or lo < floor_z + SKIRT_HEIGHT + .02]
            for s, e in _subtract_intervals(seg_a, seg_b, blocks):
                boxes.append(_strip_box(horizontal, fixed, inward, s, e,
                                        floor_z + .012, floor_z + .012 + SKIRT_HEIGHT,
                                        SKIRT_LAYER_T, wall["baseboard_material"]))
        if boxes:
            plan.add(room_id, floor, "wall_finishes", (), boxes, collision=False,
                     required=True, tags=("surfaces", "wall_finishes"))
            added += 1
    return added


def _grid(room_xy, nx, ny, *, prefix="__panel", form="panel", kind="point",
          tint=(1.0, .94, .86), power=3.6, radius=5.0, x_range=None, y_range=None):
    x0, y0, x1, y1 = room_xy
    if x_range is not None:
        x0, x1 = x_range
    if y_range is not None:
        y0, y1 = y_range
    specs = []
    for row in range(ny):
        for column in range(nx):
            x = x0 + (column + .5) * (x1 - x0) / nx
            y = y0 + (row + .5) * (y1 - y0) / ny
            specs.append(dict(name=f"{prefix}_{row}_{column}", x=round(x, 4),
                              y=round(y, 4), tint=tuple(tint), power=power,
                              radius=radius, kind=kind, form=form))
    return specs


def _one(name, x, y, *, form="panel", kind="point", tint=(1.0, .94, .86),
         power=3.6, radius=5.0):
    return [dict(name=name, x=round(x, 4), y=round(y, 4), tint=tuple(tint),
                 power=power, radius=radius, kind=kind, form=form)]


def _trade_stall_lighting(room_id, trade, xy):
    x0, y0, x1, y1 = xy
    w, d = x1 - x0, y1 - y0
    cy = (y0 + y1) / 2
    left = x1 < 10.0
    counter_x = x1 - .65 if left else x0 + .65
    outer_x = x0 + 1.05 if left else x1 - 1.05
    wide = w >= 4.0
    if trade == "produce":
        specs = _grid(xy, 1, 1, tint=(.95, .98, 1.0))
        specs += _one("__accent_tier_a", counter_x, cy - .55, form="track",
                      kind="spot", tint=(.93, .97, 1.0), power=2.2, radius=4.5)
        specs += _one("__accent_tier_b", counter_x, cy + .55, form="track",
                      kind="spot", tint=(.93, .97, 1.0), power=2.2, radius=4.5)
        return specs
    if trade == "dry_goods":
        specs = _grid(xy, 1, 1, tint=(1.0, .93, .84))
        specs += _one("__accent_bins", counter_x, cy, form="track", kind="spot",
                      tint=(1.0, .90, .78), power=2.0, radius=4.2)
        specs += _one("__accent_pantry", outer_x, cy, form="track", kind="spot",
                      tint=(1.0, .90, .78), power=2.0, radius=4.2)
        return specs
    if trade == "crafts":
        specs = _grid(xy, 2 if wide else 1, 1, tint=(1.0, .97, .92))
        if wide:
            specs += _one("__accent_display", 14.4, cy - 1.25, form="track",
                          kind="spot", tint=(1.0, .97, .92), power=2.0, radius=4.5)
            specs += _one("__accent_bench", 16.0, cy + 1.10, form="track",
                          kind="spot", tint=(1.0, .97, .92), power=2.0, radius=4.5)
        else:
            specs += _one("__accent_display", counter_x, cy + .85, form="track",
                          kind="spot", tint=(1.0, .97, .92), power=2.0, radius=4.5)
            specs += _one("__accent_bench", counter_x, cy - .85, form="track",
                          kind="spot", tint=(1.0, .97, .92), power=2.0, radius=4.5)
        return specs
    if trade == "books":
        specs = _grid(xy, 1, 2, tint=(1.0, .92, .82))
        bx = 14.4 if wide else counter_x
        specs += _one("__accent_browse", bx, cy - (1.5 if wide else 0.0), form="track",
                      kind="spot", tint=(1.0, .88, .74), power=1.9, radius=4.2)
        return specs
    return _grid(xy, 2 if wide else 1, 1)


def build_lighting_schedule(building):
    """Return {cell_name: [fixture spec...]} for the actual export lights."""
    rooms = {(r["id"], r["floor"]): r["xy"] for r in building.rooms}
    trades = {(r["id"], r["floor"]): r.get("trade") for r in building.rooms}
    out = {}
    positions = getattr(building, "lighting_positions", {})
    for (room_id, floor), xy in rooms.items():
        if room_design(room_id, trades.get((room_id, floor))) is None:
            continue
        x0, y0, x1, y1 = xy
        w, d = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if room_id in ("library_reading0", "library_reading1"):
            hints = positions.get(f"library_reading{floor}") or []
            if hints:
                specs = [dict(name=f"__panel_{i}_0", x=round(px, 4), y=round(py, 4),
                              tint=(1.0, .94, .86), power=3.6, radius=5.0,
                              kind="point", form="panel") for i, (px, py) in enumerate(hints)]
            else:
                specs = _grid(xy, 2, 1)
        elif room_id == "library_staff":
            specs = _grid(xy, 1, 1, form="flush", power=3.2, radius=4.5)
        elif room_id == "library_lobby":
            specs = _grid(xy, 2, 1)
            specs += _one("__accent_welcome", 8.88, 1.43, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
        elif room_id == "library_children":
            specs = _grid(xy, 3, 2)
            specs += _one("__accent_display_w", 12.9, 1.25, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
            specs += _one("__accent_display_e", 17.3, 1.25, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
        elif room_id in ("library_wing0", "library_wing1"):
            specs = _grid(xy, 1, 2)
        elif room_id == "library_group_study":
            specs = _grid(xy, 1, 2)
            specs += _one("__accent_whiteboard", .9, 2.2, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
        elif room_id == "library_upper_hall":
            specs = _grid(xy, 2, 2)
            specs += _one("__accent_display", 8.95, 1.55, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
        elif room_id == "library_quiet":
            specs = _grid(xy, max(2, math.ceil(w / 4.5)), 2)
        elif room_id.startswith("market_stall_"):
            specs = _trade_stall_lighting(room_id, trades.get((room_id, floor)), xy)
        elif room_id == "market_receiving":
            specs = _grid(xy, 1, 2, form="flush", power=3.3, radius=4.8)
        elif room_id == "market_aisle":
            specs = _grid(xy, 1, 3, prefix="__panel", x_range=(cx - .8, cx + .8),
                          y_range=(y0 + 1.0, y1 - 1.0))
            specs += _one("__accent_notice", cx, y1 - 1.2, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=1.8, radius=4.0)
        elif room_id == "market_storage_left":
            specs = _grid(xy, 1, 1, form="flush", power=3.2, radius=4.5)
        elif room_id == "market_storage_right":
            specs = _grid(xy, 2, 1, form="flush", power=3.2, radius=4.5)
        elif room_id == "market_office":
            specs = _grid(xy, 1, 1)
            specs += _one("__accent_desk", 1.15, 1.65, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.0, radius=4.0)
        elif room_id == "civic_assembly":
            specs = _grid(xy, 3, 2, y_range=(3.8, 11.6))
            specs += _one("__panel_dais_0_0", cx, y0 + 1.6)
            specs += _one("__accent_lectern", cx, y0 + 1.2, form="track", kind="spot",
                          tint=(1.0, .94, .84), power=2.2, radius=5.0)
        else:
            specs = _grid(xy, max(1, math.ceil(w / 4.5)), max(1, math.ceil(d / 4.5)))
        out[room_id] = specs
    return out


def lighting_design_summary(building, schedule):
    rooms = {}
    for room in building.rooms:
        room_id, floor = room["id"], room["floor"]
        if room_design(room_id, room.get("trade")) is None:
            continue
        fixtures = schedule.get(room_id, [])
        rooms[f"{room_id}:f{floor}"] = dict(
            room=room_id, floor=floor,
            fixtures=len(fixtures),
            panels=sum(1 for f in fixtures if f["form"] == "panel"),
            flush=sum(1 for f in fixtures if f["form"] == "flush"),
            track_spots=sum(1 for f in fixtures if f["form"] == "track"),
            schedule=[dict(name=f["name"], x=f["x"], y=f["y"],
                           form=f["form"], kind=f["kind"],
                           power=f["power"], radius_m=f["radius"])
                      for f in fixtures],
        )
    return rooms


def surfaces_metadata(building, schedule):
    rooms = []
    lighting = lighting_design_summary(building, schedule)
    for room in building.rooms:
        room_id = room["id"]
        design = room_design(room_id, room.get("trade"))
        if design is None:
            continue
        entry = dict(room=room_id, floor=room["floor"], xy=list(room["xy"]),
                     use=room.get("use", room_id),
                     wall=dict(design["wall"]),
                     floor_finish=dict(design["floor"]),
                     ceiling=dict(design["ceiling"]),
                     daylight=dict(design["daylight"]),
                     artificial=dict(design["artificial"]),
                     lighting_schedule=lighting.get(f"{room_id}:f{room['floor']}", {}))
        rooms.append(entry)
    return dict(
        status="procedural-design-prototype",
        compliance_claim=False,
        wall_geometries="non-colliding detail boxes in detail0/detail1 chunks (paint/dado/skirting), openings kept clear",
        floor_geometries="export floor_finishes boxes sliced per room use (timber/vinyl/epoxy)",
        ceiling_geometries="export ceiling_paint/timber/concrete finish panels sliced per room",
        fixture_geometries="export fixture_body/fixture_diffuser boxes plus OGEX LightObject/LightNode entries",
        lightmap_bake="existing scripts/generate_city_building.py --bake-lighting Cycles four-layer atlas flow; package evidence recorded separately",
        daylight_simulation=False,
        rooms=rooms,
        not_claimed=[
            "No illuminance (lux), glare, daylight-factor, fire, egress, accessibility or code compliance is calculated or claimed.",
            "Daylight is described by frozen exterior window orientation only; no dynamic sky or time-of-day daylight simulation is implemented.",
            "No runtime interior mapping/cubemap capture or dynamic light update is implemented.",
        ],
    )
