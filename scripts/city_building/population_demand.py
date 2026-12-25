"""Translate explicit population and floor-area assumptions into a planning scenario."""

import math

from .housing_demand import estimate_households


def city_population_target(*, residents, area_km2, mean_household_size=2.5):
    """Summarize demand for a stated population and matching gross area."""
    if (isinstance(area_km2, bool) or not isinstance(area_km2, (int, float)) or
            not math.isfinite(area_km2) or area_km2 <= 0):
        raise ValueError("area_km2 must be positive and finite")
    households = estimate_households(residents, mean_household_size=mean_household_size)
    return {
        "residents": residents,
        "area_km2": area_km2,
        "gross_density_per_km2": residents / area_km2,
        "mean_household_size": mean_household_size,
        "estimated_households": households,
        "estimated_required_dwellings": households,
        "minimum_bed_places": residents,
    }


def estimate_demand(*, district_density_per_km2, district_area_m2,
                    block_resident_share, residential_area_per_person_m2,
                    other_counted_floor_area_m2, block_land_area_m2):
    """Estimate demand, not measured population or an authorized FAR.

    Density and area must describe the same district. Its residents are assigned
    by an explicit share rather than assuming uniform population in each block.
    """
    values = locals()
    for name, value in values.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a nonnegative finite number")
    if district_area_m2 == 0 or block_land_area_m2 == 0:
        raise ValueError("district and block areas must be positive")
    if block_resident_share > 1:
        raise ValueError("block resident share must not exceed one")
    district_residents = district_density_per_km2 * district_area_m2 / 1_000_000
    residents = district_residents * block_resident_share
    residential_floor = residents * residential_area_per_person_m2
    total_floor = residential_floor + other_counted_floor_area_m2
    return {
        "district_residents": district_residents,
        "block_residents": residents,
        "residential_counted_floor_m2": residential_floor,
        "other_counted_floor_m2": other_counted_floor_area_m2,
        "total_counted_floor_m2": total_floor,
        "illustrative_far": total_floor / block_land_area_m2,
    }
