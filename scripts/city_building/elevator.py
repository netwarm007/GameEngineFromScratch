"""Planning geometry for a passenger lift kept separate from escape stairs."""

import math

from .geometry import Box


MIN_LIFT_FLOORS = 6
LIFT_X_OFFSET = .70
LIFT_Y_OFFSET = .10
LIFT_WIDTH = 1.50
LIFT_DEPTH = 1.80
CAR_WIDTH = 1.10
CAR_DEPTH = 1.40
DOOR_WIDTH = .90
DOOR_HEIGHT = 2.10
PIT_DEPTH = .90
OVERHEAD = 1.20


def plan_passenger_lift(floors, floor_height_m, *, core_left, stair_left):
    """Return one static passenger-lift concept; never treat it as an exit stair."""
    if not isinstance(floors, int) or isinstance(floors, bool) or floors < 1:
        raise ValueError("floors must be a positive integer")
    if not math.isfinite(floor_height_m) or floor_height_m <= 0:
        raise ValueError("floor height must be finite and positive")
    if not math.isfinite(core_left) or not math.isfinite(stair_left) or core_left >= stair_left:
        raise ValueError("lift core bounds must be finite and ordered")
    if floors < MIN_LIFT_FLOORS:
        return None

    x0, x1 = core_left + LIFT_X_OFFSET, core_left + LIFT_X_OFFSET + LIFT_WIDTH
    y0, y1 = 8.0 + LIFT_Y_OFFSET, 8.0 + LIFT_Y_OFFSET + LIFT_DEPTH
    if x1 >= stair_left:
        raise ValueError("passenger-lift shaft overlaps the independent stair")
    if CAR_WIDTH >= LIFT_WIDTH or CAR_DEPTH >= LIFT_DEPTH or DOOR_WIDTH >= CAR_WIDTH:
        raise ValueError("passenger-lift car or door has no shaft clearance")
    return {
        "kind": "ordinary_passenger_lift",
        "status": "static_concept_not_runtime",
        "floors_served": list(range(floors)),
        "shaft_xy_m": [x0, y0, x1, y1],
        "car_xy_m": [x0 + (LIFT_WIDTH - CAR_WIDTH) / 2,
                     y0 + (LIFT_DEPTH - CAR_DEPTH) / 2,
                     x0 + (LIFT_WIDTH + CAR_WIDTH) / 2,
                     y0 + (LIFT_DEPTH + CAR_DEPTH) / 2],
        "door_width_m": DOOR_WIDTH,
        "door_height_m": DOOR_HEIGHT,
        "pit_depth_m": PIT_DEPTH,
        "overhead_m": OVERHEAD,
        "floor_height_m": floor_height_m,
        "approach_xy_m": [(x0 + x1) / 2, y0],
        "ordinary_lift_is_fire_exit": False,
        "stair_required_independently": True,
        "accessible_evacuation_lift": False,
        "fire_safety_status": "not_assessed",
    }


def passenger_lift_boxes(plan, *, floors, floor_height_m):
    """Return coarse shaft, landing-door and parked-car solids for a still render."""
    if plan is None:
        return ()
    x0, y0, x1, y1 = plan["shaft_xy_m"]
    door_width = plan["door_width_m"]
    door_height = plan["door_height_m"]
    center_x = (x0 + x1) / 2
    door_x0, door_x1 = center_x - door_width / 2, center_x + door_width / 2
    bottom, top = -plan["pit_depth_m"], floors * floor_height_m + plan["overhead_m"]
    wall = .10
    boxes = [
        Box((x0, y0, bottom), (x0 + wall, y1, top), "concrete"),
        Box((x1 - wall, y0, bottom), (x1, y1, top), "concrete"),
        Box((x0 + wall, y1 - wall, bottom), (x1 - wall, y1, top), "concrete"),
    ]
    for floor in range(floors):
        z = floor * floor_height_m
        boxes.extend((
            Box((x0, y0, z), (door_x0, y0 + wall, z + door_height), "steel"),
            Box((door_x1, y0, z), (x1, y0 + wall, z + door_height), "steel"),
            Box((door_x0, y0, z + door_height), (door_x1, y0 + wall,
                                                  z + floor_height_m), "concrete"),
        ))
        if floor:
            boxes.append(Box((door_x0, y0, z), (door_x1, y0 + wall, z + door_height), "metal"))

    car_x0, car_y0, car_x1, car_y1 = plan["car_xy_m"]
    car_top = min(floor_height_m - .20, door_height + .15)
    boxes.extend((
        Box((car_x0, car_y0, 0), (car_x1, car_y1, .10), "steel"),
        Box((car_x0, car_y0, .10), (car_x0 + .07, car_y1, car_top), "steel"),
        Box((car_x1 - .07, car_y0, .10), (car_x1, car_y1, car_top), "steel"),
        Box((car_x0, car_y1 - .07, .10), (car_x1, car_y1, car_top), "steel"),
    ))
    return tuple(boxes)
