"""Derive a provisional apartment layout and individual bed-place rectangles."""

import math

from .site_program import Space, plan_site
from .site_envelope import derive_envelope


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _bed_positions(room, cell_size, doors, count):
    x, y, width, depth = room
    bounds = (x * cell_size, y * cell_size, (x + width) * cell_size, (y + depth) * cell_size)
    obstacles = []
    for door in doors:
        lo, hi = door["opening"]
        line = door["line"]
        if door["axis"] == "x":
            obstacles.append((lo - .25, line - .9, hi + .25, line + .9))
        else:
            obstacles.append((line - .9, lo - .25, line + .9, hi + .25))
    candidates = []
    for bed_width, bed_depth in ((.9, 2.), (2., .9)):
        for ix in range(int((width * cell_size - bed_width - .4) / .2) + 1):
            for iy in range(int((depth * cell_size - bed_depth - .4) / .2) + 1):
                left, bottom = bounds[0] + .2 + ix * .2, bounds[1] + .2 + iy * .2
                bed = (left, bottom, left + bed_width, bottom + bed_depth)
                if not any(_intersects(bed, obstacle) for obstacle in obstacles):
                    candidates.append(bed)
    for first in candidates:
        if count == 1:
            return [first]
        clearance = (first[0] - .3, first[1] - .3, first[2] + .3, first[3] + .3)
        for second in candidates:
            if not _intersects(clearance, second):
                return [first, second]
    return None


def plan_dwelling(buildable, household_size, *, street_edges, cell_size=4.,
                  max_states=100000):
    """Plan one dwelling for one household; not a constructed or compliant home.

    Bedrooms hold up to two single bed places each. Rectangles avoid a simple
    doorway buffer but are indicative, not a complete circulation assessment.
    """
    if not isinstance(household_size, int) or isinstance(household_size, bool) or not 1 <= household_size <= 4:
        raise ValueError("this prototype supports households of one to four people")
    if (isinstance(cell_size, bool) or not isinstance(cell_size, (int, float)) or
            not math.isfinite(cell_size) or cell_size < 3):
        raise ValueError("dwelling grid cell must be at least three metres")
    bedrooms = (household_size + 1) // 2
    spaces = [Space("entry", (1, 1), (1, 1), 1),
              Space("living", (1, 2), (1, 2), 2, True),
              Space("kitchen", (1, 1), (1, 1), 1, True),
              Space("bathroom", (1, 1), (1, 1), 1)]
    spaces.extend(Space(f"bedroom_{i + 1}", (1, 1), (1, 1), 1, True)
                  for i in range(bedrooms))
    connections = [("entry", "living"), ("entry", "bathroom"),
                   ("living", "kitchen")]
    connections.extend(("living", f"bedroom_{i + 1}") for i in range(bedrooms))
    plan = plan_site(buildable, spaces, connections=connections, entrance="entry",
                     street_edges=street_edges, cell_size=cell_size,
                     max_states=max_states)
    if plan["status"] != "feasible":
        return {"household_size": household_size, "plan": plan, "bed_places": None}
    envelope = derive_envelope(plan, entrance="entry", street_edges=street_edges,
                               connections=connections)
    beds = []
    for i in range(bedrooms):
        name = f"bedroom_{i + 1}"
        doors = [part for part in envelope["partitions"]
                 if name in part["spaces"] and part["opening"] is not None]
        positions = _bed_positions(plan["spaces"][name], cell_size, doors,
                                   min(2, household_size - 2 * i))
        if positions is None:
            return {"household_size": household_size, "plan": plan,
                    "connections": connections, "envelope": envelope,
                    "furnishing_status": "infeasible_for_selected_plan", "bed_places": None}
        beds.extend({"bedroom": name, "bounds_m": bed} for bed in positions)
    return {"household_size": household_size, "plan": plan, "connections": connections,
            "envelope": envelope, "furnishing_status": "feasible", "bed_places": beds,
            "limitations": ["Indicative single-bed rectangles only; no furniture mesh exists yet.",
                            "No kitchen or bathroom fixtures or regulatory validation.",
                            "A simple door buffer is checked, not whole-room circulation."]}
