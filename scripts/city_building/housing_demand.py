"""Estimate households and compare household sizes with dwelling bed capacity."""

import math


def _positive_number(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number")


def estimate_households(residents, *, mean_household_size=2.5):
    """Return a rounded-up estimate, not the actual household distribution."""
    if not isinstance(residents, int) or isinstance(residents, bool) or residents < 0:
        raise ValueError("residents must be a nonnegative integer")
    _positive_number(mean_household_size, "mean household size")
    return math.ceil(residents / mean_household_size)


def _counts(values, name):
    result = {}
    for size, count in values.items():
        if (not isinstance(size, int) or isinstance(size, bool) or size <= 0 or
                not isinstance(count, int) or isinstance(count, bool) or count < 0):
            raise ValueError(f"{name} requires positive integer sizes and nonnegative integer counts")
        result[size] = count
    return result


def review_housing(households_by_size, dwellings_by_bed_capacity):
    """Assign one dwelling per household; each dwelling can hold one household.

    A bed capacity counts people, so a double bed may provide two places. This
    capacity check does not verify physical bedrooms, furnishings, floor area,
    affordability or whether dwellings are already occupied.
    """
    households = _counts(households_by_size, "households")
    dwellings = _counts(dwellings_by_bed_capacity, "dwellings")
    remaining = dict(dwellings)
    unmatched = {}
    for size in sorted(households, reverse=True):
        need = households[size]
        for capacity in sorted(remaining):
            if capacity < size:
                continue
            assigned = min(need, remaining[capacity])
            need -= assigned
            remaining[capacity] -= assigned
            if not need:
                break
        if need:
            unmatched[size] = need
    people = sum(size * count for size, count in households.items())
    beds = sum(capacity * count for capacity, count in dwellings.items())
    return {
        "residents": people,
        "households": sum(households.values()),
        "dwellings": sum(dwellings.values()),
        "bed_places": beds,
        "unmatched_households_by_size": unmatched,
        "unmatched_households": sum(unmatched.values()),
        "unassigned_dwellings": sum(remaining.values()),
        "fully_housed": not unmatched,
    }
