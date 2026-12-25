"""Scenario-based parking demand and honest provision accounting."""

import math


def parking_scenario(*, activity_units, spaces_per_unit, existing_spaces):
    """Compare explicit inputs; None means unknown, not zero."""
    for name, value in (("activity_units", activity_units), ("existing_spaces", existing_spaces)):
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer or None")
    if (spaces_per_unit is not None and
            (isinstance(spaces_per_unit, bool) or not isinstance(spaces_per_unit, (int, float)) or
             not math.isfinite(spaces_per_unit) or spaces_per_unit < 0)):
        raise ValueError("spaces_per_unit must be nonnegative and finite or None")
    target = None
    if activity_units is not None and spaces_per_unit is not None:
        try:
            total = activity_units * spaces_per_unit
            if not math.isfinite(total):
                raise ValueError("parking demand is too large")
            target = math.ceil(total)
        except OverflowError:
            raise ValueError("parking demand is too large") from None
    shortfall = (None if target is None or existing_spaces is None else
                 max(0, target - existing_spaces))
    return {"activity_units": activity_units, "spaces_per_unit": spaces_per_unit,
            "target_spaces": target, "existing_spaces": existing_spaces, "shortfall": shortfall,
            "status": "illustrative_scenario_not_a_standard"}


def plan_surface_row(*, width_m, depth_m, entrance_side, stall_width_m, stall_depth_m,
                     aisle_width_m, min_aisle_length_m):
    """Fit one or two rows beside an aisle, not a vehicle turning simulation."""
    for name, value in (("width_m", width_m), ("depth_m", depth_m),
                        ("stall_width_m", stall_width_m), ("stall_depth_m", stall_depth_m),
                        ("aisle_width_m", aisle_width_m), ("min_aisle_length_m", min_aisle_length_m)):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite")
    if entrance_side not in ("north", "south", "east", "west"):
        raise ValueError("entrance_side must name a cardinal boundary")
    along_y = entrance_side in ("north", "south")
    cross = width_m if along_y else depth_m
    length = depth_m if along_y else width_m
    per_row_value = length / stall_width_m
    row_value = (cross - aisle_width_m) / stall_depth_m
    if not math.isfinite(per_row_value) or not math.isfinite(row_value) or per_row_value > 100_000:
        raise ValueError("parking module is too large to enumerate")
    per_row = math.floor(per_row_value)
    rows = min(2, max(0, math.floor(row_value)))
    if not per_row or not rows or length < min_aisle_length_m:
        return {"status": "no_fit_for_this_module", "spaces": 0, "aisle": None, "stalls": []}

    def rect(c0, a0, c1, a1):
        return [c0, a0, c1, a1] if along_y else [a0, c0, a1, c1]

    lane = rect(stall_depth_m, 0, stall_depth_m + aisle_width_m, length)
    stalls = []
    for row in range(rows):
        c0 = 0 if row == 0 else stall_depth_m + aisle_width_m
        for index in range(per_row):
            stalls.append(rect(c0, index * stall_width_m,
                               c0 + stall_depth_m, (index + 1) * stall_width_m))
    return {"status": "geometric_module_only", "spaces": len(stalls), "aisle": lane,
            "stalls": stalls, "entrance_side": entrance_side}


def ramp_geometry(*, drop_m, max_slope, flat_each_end_m, width_m,
                  available_length_m, available_width_m):
    """Compare a straight-ramp envelope with explicit illustrative parameters."""
    for name, value in (("drop_m", drop_m), ("max_slope", max_slope),
                        ("width_m", width_m), ("available_length_m", available_length_m),
                        ("available_width_m", available_width_m)):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite")
    if (isinstance(flat_each_end_m, bool) or
            not isinstance(flat_each_end_m, (int, float)) or
            not math.isfinite(flat_each_end_m) or flat_each_end_m < 0):
        raise ValueError("flat_each_end_m must be nonnegative and finite")
    length = drop_m / max_slope + 2 * flat_each_end_m
    if not math.isfinite(length):
        raise ValueError("ramp length is too large")
    return {"minimum_length_m": length, "minimum_width_m": width_m,
            "available_length_m": available_length_m, "available_width_m": available_width_m,
            "envelope_fits": available_length_m >= length and available_width_m >= width_m,
            "status": "dimension_envelope_only"}
