"""Screen room-level candidate openings against an explicit floorplate."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Iterable, Optional, Tuple

Cell = Tuple[int, int]
Direction = Tuple[int, int]
EdgeKey = Tuple[Cell, Direction]
_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DEFAULT_OPENINGS_M = {"living": 1.8, "bedroom": 1.5, "kitchen": 1.2, "bath": .6}
_USES = frozenset((*_DEFAULT_OPENINGS_M, "entry", "service", "storage", "corridor"))


@dataclass(frozen=True)
class RoomZone:
    name: str
    unit: str
    use: str
    cells: Iterable[Cell]


@dataclass(frozen=True)
class AirEdge:
    unit: str
    cell: Cell
    direction: Direction
    source: str
    clear_width_m: Optional[float] = None


def _cells(values, name):
    result = set()
    for cell in values:
        if (not isinstance(cell, (tuple, list)) or len(cell) != 2 or
                any(not isinstance(n, int) or isinstance(n, bool) for n in cell)):
            raise ValueError(f"{name} must contain integer grid cells")
        result.add(tuple(cell))
    return result


def _positive(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
        relation = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {relation}")


def _edge_geometry(cell, direction):
    x, y = cell
    dx, dy = direction
    if dx:
        return ("y", x + (dx > 0), dx), y
    return ("x", y + (dy > 0), dy), x


def _max_run(edges, cell_size_m):
    groups = {}
    for cell, direction, source in edges:
        line, start = _edge_geometry(cell, direction)
        groups.setdefault((source, line), set()).add(start)
    longest = 0
    for starts in groups.values():
        ordered = sorted(starts)
        run = 1
        for first, second in zip(ordered, ordered[1:]):
            if second == first + 1:
                run += 1
            else:
                longest = max(longest, run)
                run = 1
        longest = max(longest, run)
    return longest * cell_size_m


def assess_floorplate(units, rooms, *, air_edges, exterior_air_cells,
                      courtyard_cells=(), circulation_cells=(), core_cells=(),
                      site_cells=None, cell_size_m=1., opening_widths_m=None,
                      min_court_clear_width_m=None):
    """Check candidate window/vent wall length for rooms on one floor.

    Air edges are declared by the caller from known exterior or open-court
    boundaries. Shared party walls and internal corridors are never inferred
    to be exterior. This is a geometric screen, not a daylight calculation.
    """
    if not isinstance(units, Mapping) or not units:
        raise ValueError("units must be a nonempty mapping")
    _positive(cell_size_m, "cell size")
    if min_court_clear_width_m is not None:
        _positive(min_court_clear_width_m, "minimum court width")
    thresholds = dict(_DEFAULT_OPENINGS_M)
    if opening_widths_m is not None:
        if not isinstance(opening_widths_m, Mapping):
            raise ValueError("opening widths must be a mapping")
        for use, width in opening_widths_m.items():
            if use not in _DEFAULT_OPENINGS_M:
                raise ValueError(f"unsupported opening threshold for {use}")
            _positive(width, f"{use} opening width")
            thresholds[use] = width

    unit_cells = {}
    occupied = set()
    for name, values in units.items():
        if not isinstance(name, str) or not name:
            raise ValueError("unit names must be nonempty strings")
        cells = _cells(values, name)
        if not cells or cells & occupied:
            raise ValueError("units must be nonempty and nonoverlapping")
        unit_cells[name] = cells
        occupied.update(cells)

    circulation = _cells(circulation_cells, "circulation")
    core = _cells(core_cells, "core")
    if circulation & occupied or core & (occupied | circulation):
        raise ValueError("units, circulation and core must not overlap")
    occupied.update(circulation)
    occupied.update(core)

    court = _cells(courtyard_cells, "courtyard")
    exterior_air = _cells(exterior_air_cells, "exterior air")
    if court & (occupied | exterior_air) or exterior_air & occupied:
        raise ValueError("open-air cells cannot overlap floorplate or each other")
    site = _cells(site_cells, "site") if site_cells is not None else occupied | court
    if not site or not occupied <= site or not court <= site:
        raise ValueError("the site mask must contain the floorplate and courtyard")

    edges = {}
    for edge in air_edges:
        if (not isinstance(edge, AirEdge) or edge.unit not in unit_cells or
                edge.source not in ("exterior", "courtyard")):
            raise ValueError("air edges need a known unit and exterior/courtyard source")
        cell = _cells((edge.cell,), "air edge").pop()
        if tuple(edge.direction) not in _DIRECTIONS:
            raise ValueError("air edge must be a cardinal boundary of its unit")
        direction = tuple(edge.direction)
        if cell not in unit_cells[edge.unit]:
            raise ValueError("air edge must be a cardinal boundary of its unit")
        neighbor = (cell[0] + direction[0], cell[1] + direction[1])
        if neighbor in occupied:
            raise ValueError("an air edge cannot pass through a unit, corridor or core")
        if edge.source == "exterior" and neighbor not in exterior_air:
            raise ValueError("exterior edge must face a declared exterior-air cell")
        if edge.source == "courtyard":
            if neighbor not in court:
                raise ValueError("courtyard edge must face a declared courtyard cell")
            _positive(edge.clear_width_m, "courtyard clear width")
        key = (edge.unit, cell, direction)
        if key in edges:
            raise ValueError("air edges must be unique")
        edges[key] = edge

    room_cells = {name: set() for name in unit_cells}
    seen_rooms = {name: set() for name in unit_cells}
    room_reports = []
    for room in rooms:
        if (not isinstance(room, RoomZone) or room.unit not in unit_cells or
                not isinstance(room.name, str) or not room.name or room.use not in _USES):
            raise ValueError("rooms need a known unit, nonempty name and supported use")
        if room.name in seen_rooms[room.unit]:
            raise ValueError("room names must be unique within each unit")
        cells = _cells(room.cells, f"{room.unit}/{room.name}")
        if not cells or not cells <= unit_cells[room.unit] or cells & room_cells[room.unit]:
            raise ValueError("room cells must be nonempty, inside one unit and nonoverlapping")
        seen_rooms[room.unit].add(room.name)
        room_cells[room.unit].update(cells)

        exposed = []
        rejected_court_widths = []
        for cell in cells:
            for direction in _DIRECTIONS:
                neighbor = (cell[0] + direction[0], cell[1] + direction[1])
                if neighbor in cells:
                    continue
                edge = edges.get((room.unit, cell, direction))
                if edge is None:
                    continue
                if (edge.source == "courtyard" and min_court_clear_width_m is not None and
                        edge.clear_width_m < min_court_clear_width_m):
                    rejected_court_widths.append(edge.clear_width_m)
                    continue
                exposed.append((cell, direction, edge.source))

        widths = {source: _max_run(
            [edge for edge in exposed if edge[2] == source], cell_size_m)
            for source in ("exterior", "courtyard")}
        max_opening = max(widths.values(), default=0)
        threshold = thresholds.get(room.use)
        has_candidate = threshold is not None and max_opening >= threshold
        required = room.use in ("living", "bedroom")
        preferred = room.use == "kitchen"
        room_reports.append({
            "unit": room.unit,
            "room": room.name,
            "use": room.use,
            "daylight_required": required,
            "daylight_preferred": preferred,
            "minimum_candidate_opening_m": threshold,
            "maximum_contiguous_candidate_opening_m": max_opening,
            "exposed_wall_m": widths,
            "opening_candidate": has_candidate,
            "natural_vent_candidate": has_candidate and room.use in ("kitchen", "bath"),
            "rejected_narrow_courtyard_widths_m": sorted(set(rejected_court_widths)),
        })

    required_rooms = [r for r in room_reports if r["daylight_required"]]
    kitchens = [r for r in room_reports if r["use"] == "kitchen"]
    baths = [r for r in room_reports if r["use"] == "bath"]
    unit_area = sum(len(cells) for cells in unit_cells.values()) * cell_size_m ** 2
    circulation_area = len(circulation) * cell_size_m ** 2
    core_area = len(core) * cell_size_m ** 2
    floor_area = len(occupied) * cell_size_m ** 2
    court_area = len(court) * cell_size_m ** 2
    site_area = len(site) * cell_size_m ** 2
    hard_failures = [f'{r["unit"]}/{r["room"]}' for r in required_rooms
                     if not r["opening_candidate"]]
    return {
        "status": "candidate_feasible" if not hard_failures else "required_room_exposure_missing",
        "hard_feasible": not hard_failures,
        "required_rooms_missing_opening_candidate": hard_failures,
        "rooms": room_reports,
        "room_counts": {
            "required_daylight": len(required_rooms),
            "required_daylight_with_candidate": sum(r["opening_candidate"] for r in required_rooms),
            "kitchens": len(kitchens),
            "kitchens_with_candidate": sum(r["opening_candidate"] for r in kitchens),
            "bathrooms": len(baths),
            "bathrooms_with_natural_vent_candidate": sum(r["natural_vent_candidate"] for r in baths),
        },
        "areas_m2": {
            "site_mask": site_area,
            "unit": unit_area,
            "circulation": circulation_area,
            "core": core_area,
            "occupied_floorplate": floor_area,
            "courtyard": court_area,
        },
        "ratios": {
            "unit_share_of_occupied_floorplate": unit_area / floor_area if floor_area else None,
            "circulation_share_of_occupied_floorplate": circulation_area / floor_area if floor_area else None,
            "site_coverage": floor_area / site_area if site_area else None,
            "courtyard_share_of_site": court_area / site_area if site_area else None,
        },
        "search_scope": "explicit_floorplate_only",
        "limitations": [
            "Opening candidates only establish a room-adjacent declared air wall with enough contiguous width.",
            "They do not establish sunlight duration, daylight factor, ventilation performance, privacy or code compliance.",
            "Court clear width is a configurable screening input, not a universal or legal minimum.",
            "Room geometry is schematic; furniture, access paths, structure, fire and services are not checked.",
        ],
    }


def pareto_floorplates(candidates):
    """Return nondominated, hard-feasible names without inventing weights."""
    candidates = tuple(candidates)
    feasible = [item for item in candidates if item.get("hard_feasible")]

    def metrics(item):
        counts = item["room_counts"]
        ratios = item["ratios"]
        return (
            counts["kitchens_with_candidate"] / counts["kitchens"] if counts["kitchens"] else 0.,
            counts["bathrooms_with_natural_vent_candidate"] / counts["bathrooms"] if counts["bathrooms"] else 0.,
            ratios["unit_share_of_occupied_floorplate"] or 0.,
            -ratios["circulation_share_of_occupied_floorplate"],
            -ratios["courtyard_share_of_site"],
        )

    frontier = []
    for item in feasible:
        score = metrics(item)
        dominated = False
        for other in feasible:
            if other is item:
                continue
            other_score = metrics(other)
            if all(a >= b for a, b in zip(other_score, score)) and any(
                    a > b for a, b in zip(other_score, score)):
                dominated = True
                break
        if not dominated:
            frontier.append(item["name"])
    return frontier
