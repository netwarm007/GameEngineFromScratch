"""Experimental multi-storey residential model for the Grand Tour pilot.

The existing walkup grammar is reused above its supported production range only
in this isolated Blender study. It does not claim lift, fire or code compliance.
For the approved four-storey masonry walk-up the shared interior fit-out in
``walkup_interior`` already supplies two bed places per dwelling; those recorded
placements are returned instead of adding duplicate beds.
"""

from .geometry import Box
from .elevator import MIN_LIFT_FLOORS
from .layout import Building


def build_residential_pilot(*, floors, profile, width, seed=1):
    if not isinstance(floors, int) or isinstance(floors, bool) or floors < 1:
        raise ValueError("floors must be a positive integer")
    if profile not in ("masonry", "concrete"):
        raise ValueError("unsupported profile")
    if (profile, width) not in (("masonry", 14.4), ("concrete", 15.6)):
        raise ValueError("pilot width must match the selected profile")
    building = Building(floors, profile, width, seed, building_type="walkup",
                        passenger_lift=floors >= MIN_LIFT_FLOORS)
    building.make()
    building.passenger_lift_routes = []
    if building.passenger_lift:
        lift_x, lift_y = building.passenger_lift["approach_xy_m"]
        for floor in range(floors):
            floor_z = floor * building.h
            for unit in (0, 1):
                hall = next(room for room in building.rooms
                            if room["floor"] == floor and room["unit"] == unit and
                            room["use"] == "gallery")
                hall_x = (hall["xy"][0] + hall["xy"][2]) / 2
                core_x = building.core_left if unit == 0 else building.core_right
                entry_x = core_x + (.25 if unit == 0 else -.25)
                building.passenger_lift_routes.append({
                    "floor": floor,
                    "unit": unit,
                    "walk_to_lift": [[building.c, -2, 0],
                                     [building.c, 7.15, 0],
                                     [lift_x, 7.15, 0],
                                     [lift_x, lift_y, 0]],
                    "lift_ride_to_floor": [[lift_x, lift_y, 0],
                                           [lift_x, lift_y, floor_z]],
                    "walk_to_home": [[lift_x, lift_y, floor_z],
                                     [lift_x, 7.15, floor_z],
                                     [core_x, 7.15, floor_z],
                                     [entry_x, 7.15, floor_z],
                                     [hall_x, 7.15, floor_z]],
                    "vertical_transport_mode": "passenger_lift",
                })
    if getattr(building, "walkup_beds", None) is not None:
        # The approved masonry walk-up already ships a full interior fit-out
        # with two bed places per dwelling; reuse those placements instead of
        # duplicating beds on top of the new furniture.
        return building, list(building.walkup_beds)
    beds = []
    for floor in range(floors):
        detail = f"detail{floor}"
        building.chunks[detail] = [box for box in building.chunks[detail]
                                   if box.material != "furniture"]
        z = floor * building.h
        for unit in (0, 1):
            rooms = {room["use"]: room for room in building.rooms
                     if room["floor"] == floor and room["unit"] == unit}
            x0, y0, x1, y1 = rooms["bedroom"]["xy"]
            for index in range(2):
                left, bottom = x0 + .45 + index * 1.30, y1 - 2.45
                frame = Box((left, bottom, z), (left + .9, bottom + 2, z + .30), "frame")
                mattress = Box((left, bottom, z + .30),
                               (left + .9, bottom + 2, z + .48), "bed_cover")
                pillow = Box((left + .12, bottom + 1.45, z + .48),
                             (left + .78, bottom + 1.85, z + .56), "fixture_diffuser")
                building.chunks[detail].extend((frame, mattress, pillow))
                beds.append({"floor": floor, "unit": unit,
                             "bounds": [left, bottom, left + .9, bottom + 2],
                             "bedroom": [x0, y0, x1, y1]})
            for name in ("kitchen", "bath"):
                x0, y0, x1, y1 = rooms[name]["xy"]
                left = x0 + .20 if unit == 0 else x1 - 1.10
                width, depth = (.9, .55) if name == "kitchen" else (.65, .65)
                building.chunks[detail].append(
                    Box((left, y0 + .20, z), (left + width, y0 + .20 + depth,
                                               z + (.9 if name == "kitchen" else .45)),
                        "furniture" if name == "kitchen" else "fixture_body"))
    return building, beds
