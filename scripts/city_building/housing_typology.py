"""Illustrative unit programs and per-floor household mixes."""

import math


UNIT_TYPES = {
    "studio": {
        "label": "单间",
        "bedrooms": 0,
        "living_rooms": 1,
        "combined_sleep_living": True,
        "net_area_range_m2": [24.0, 29.9],
        "reference_net_area_m2": 26.0,
    },
    "one_bed_one_living": {
        "label": "一室一厅",
        "bedrooms": 1,
        "living_rooms": 1,
        "combined_sleep_living": False,
        "net_area_range_m2": [40.0, 60.0],
        "reference_net_area_m2": 50.0,
    },
    "two_bed_one_living": {
        "label": "二室一厅",
        "bedrooms": 2,
        "living_rooms": 1,
        "combined_sleep_living": False,
        "net_area_range_m2": [60.0, 80.0],
        "reference_net_area_m2": 70.0,
    },
    "three_bed_one_living": {
        "label": "三室一厅",
        "bedrooms": 3,
        "living_rooms": 1,
        "combined_sleep_living": False,
        "net_area_range_m2": [80.0, 105.0],
        "reference_net_area_m2": 92.0,
    },
    "three_bed_two_living": {
        "label": "三室两厅",
        "bedrooms": 3,
        "living_rooms": 2,
        "combined_sleep_living": False,
        "net_area_range_m2": [100.0, 140.0],
        "reference_net_area_m2": 120.0,
    },
    "four_bed_two_living": {
        "label": "四室两厅及以上",
        "bedrooms": 4,
        "living_rooms": 2,
        "combined_sleep_living": False,
        "net_area_range_m2": [140.0, 180.0],
        "reference_net_area_m2": 160.0,
    },
    "large_flat": {
        "label": "一层一户大平层",
        "bedrooms": 4,
        "living_rooms": 2,
        "combined_sleep_living": False,
        "net_area_range_m2": [200.0, 300.0],
        "reference_net_area_m2": 240.0,
    },
}

FLOOR_MIXES = (
    {"units_per_floor": 1, "unit_type": "large_flat"},
    {"units_per_floor": 2, "unit_type": "three_bed_two_living"},
    {"units_per_floor": 4, "unit_type": "two_bed_one_living"},
    {"units_per_floor": 8, "unit_type": "studio"},
)

ACCESS_PATTERNS = {
    "single_loaded_open_gallery": {
        "label": "单侧外廊",
        "corridor": "open_air_gallery_on_one_side",
        "unit_sides": 1,
        "unit_example": ["entry_hall", "kitchenette", "bathroom", "main_room", "balcony"],
        "daylight_and_ventilation": "single_aspect_example_requires_site_specific_review",
    },
    "double_loaded_internal_corridor": {
        "label": "中置内廊双侧排布",
        "corridor": "internal_corridor",
        "unit_sides": 2,
        "unit_example": ["entry_hall", "rooms_and_living_space", "external_facade"],
        "daylight_and_ventilation": "single_aspect_risk_requires_site_specific_review",
    },
    "point_core_cluster": {
        "label": "核心筒周边组团",
        "corridor": "shared_stair_and_lift_core",
        "unit_sides": "around_core",
        "example_units_per_floor": [4, 8],
        "daylight_and_ventilation": "orientation_and_aspect_depend_on_each_unit_plan",
    },
}


def assess_floor_mixes(gross_floor_area_m2, *, shared_core_ratio=.24, mixes=FLOOR_MIXES):
    """Compare reference net unit areas to space remaining after shared circulation."""
    for name, value in (("gross floor area", gross_floor_area_m2),
                        ("shared core ratio", shared_core_ratio)):
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if gross_floor_area_m2 <= 0 or not 0 <= shared_core_ratio < 1:
        raise ValueError("gross area must be positive and shared core ratio in [0, 1)")
    available = gross_floor_area_m2 * (1 - shared_core_ratio)
    scenarios = []
    for mix in mixes:
        count, key = mix["units_per_floor"], mix["unit_type"]
        if (not isinstance(count, int) or isinstance(count, bool) or count < 1 or
                key not in UNIT_TYPES):
            raise ValueError("each floor mix needs a positive unit count and known unit type")
        program = UNIT_TYPES[key]
        requested = count * program["reference_net_area_m2"]
        scenarios.append({
            "units_per_floor": count,
            "unit_type": key,
            "unit_label": program["label"],
            "bedrooms_per_unit": program["bedrooms"],
            "living_rooms_per_unit": program["living_rooms"],
            "net_area_per_unit_m2": program["reference_net_area_m2"],
            "net_area_range_per_unit_m2": program["net_area_range_m2"],
            "required_net_area_m2": requested,
            "available_net_area_m2": available,
            "remaining_net_area_m2": available - requested,
            "status": "fits_area_budget_only" if requested <= available else "does_not_fit_area_budget",
        })
    return {
        "gross_floor_area_m2": gross_floor_area_m2,
        "shared_core_ratio": shared_core_ratio,
        "shared_core_and_circulation_area_m2": gross_floor_area_m2 * shared_core_ratio,
        "available_net_unit_area_m2": available,
        "status": "illustrative_area_budget_not_a_floor_plan_or_code_check",
        "scenarios": scenarios,
    }
