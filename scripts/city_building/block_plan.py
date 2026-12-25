"""Review building, access and open-space allocations on a provisional block grid."""

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Tuple

from .site_program import _DIRECTIONS

Cell = Tuple[int, int]


@dataclass(frozen=True)
class AccessEdge:
    cell: Cell
    direction: Cell
    mode: str = "pedestrian"


@dataclass(frozen=True)
class BlockBuilding:
    name: str
    footprint: Iterable[Cell]
    entrances: tuple
    counted_floor_areas_m2: Optional[Iterable[float]] = None
    required_modes: tuple = ("pedestrian",)


@dataclass(frozen=True)
class MobilityAllocation:
    name: str
    kind: str
    cells: Iterable[Cell]
    entrances: tuple
    required_modes: tuple = ("vehicle",)


def _cells(values, name):
    result = set()
    for cell in values:
        if (not isinstance(cell, (tuple, list)) or len(cell) != 2 or
                any(not isinstance(n, int) or isinstance(n, bool) for n in cell)):
            raise ValueError(f"{name} must contain integer grid cells")
        result.add(tuple(cell))
    return result


def _edge(edge):
    if not isinstance(edge, AccessEdge) or edge.mode not in ("pedestrian", "vehicle"):
        raise ValueError("access edge needs a supported mode")
    cell = _cells((edge.cell,), "access edge").pop()
    direction = tuple(edge.direction)
    if direction not in _DIRECTIONS:
        raise ValueError("access direction must be a cardinal grid step")
    return cell, direction, edge.mode


def _reachable(walkable, roots):
    reached = set(roots)
    pending = list(roots)
    while pending:
        x, y = pending.pop()
        for dx, dy in _DIRECTIONS:
            cell = (x + dx, y + dy)
            if cell in walkable and cell not in reached:
                reached.add(cell)
                pending.append(cell)
    return reached


def review_block(block, buildings, *, cell_size, street_edges, roads=(), paths=(),
                 green=(), facilities=(), unclassified=(), max_far=None, max_coverage=None,
                 min_green_fraction=None, mobility=()):
    """Review allocations and topological access; area limits are caller supplied.

    The mask is the denominator of a *planning* ratio, not necessarily a legal
    development parcel. Counted floor areas must be supplied under a chosen
    accounting rule; unknown areas produce an unknown ratio.
    """
    block = _cells(block, "block")
    if not block:
        raise ValueError("block cannot be empty")
    if (isinstance(cell_size, bool) or not isinstance(cell_size, (int, float)) or
            not math.isfinite(cell_size) or cell_size <= 0):
        raise ValueError("cell size must be positive and finite")
    limits = {"max_far": max_far, "max_coverage": max_coverage,
              "min_green_fraction": min_green_fraction}
    for name, value in limits.items():
        if value is not None and (isinstance(value, bool) or
                not isinstance(value, (int, float)) or not math.isfinite(value) or
                value < 0 or (name != "max_far" and value > 1)):
            raise ValueError(f"invalid {name}")

    street = set()
    for edge in street_edges:
        cell, direction, mode = _edge(edge)
        outside = (cell[0] + direction[0], cell[1] + direction[1])
        if cell not in block or outside in block:
            raise ValueError("street edges must point outward from the block")
        street.add((cell, direction, mode))
    if not street:
        raise ValueError("block requires at least one public street edge")

    uses = {"roads": _cells(roads, "roads"), "paths": _cells(paths, "paths"),
            "green": _cells(green, "green"), "facilities": _cells(facilities, "facilities"),
            "unclassified": _cells(unclassified, "unclassified")}
    assigned = set()
    for name, cells in uses.items():
        if not cells <= block or cells & assigned:
            raise ValueError(f"{name} overlaps another allocation or leaves the block")
        assigned.update(cells)

    buildings = tuple(buildings)
    names = set()
    footprints = {}
    floor_area = 0.
    area_known = not uses["unclassified"]
    for building in buildings:
        if (not isinstance(building, BlockBuilding) or not isinstance(building.name, str) or
                not building.name or building.name in names):
            raise ValueError("buildings need unique nonempty names")
        names.add(building.name)
        footprint = _cells(building.footprint, building.name)
        if not footprint or not footprint <= block or footprint & assigned:
            raise ValueError(f"{building.name} overlaps another allocation or leaves the block")
        if len(_reachable(footprint, {next(iter(footprint))})) != len(footprint):
            raise ValueError(f"{building.name} footprint is disconnected")
        if (not building.required_modes or len(set(building.required_modes)) != len(building.required_modes) or
                any(mode not in ("pedestrian", "vehicle") for mode in building.required_modes)):
            raise ValueError(f"{building.name} needs valid required access modes")
        if building.counted_floor_areas_m2 is None:
            area_known = False
        else:
            areas = tuple(building.counted_floor_areas_m2)
            if not areas or any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                                not math.isfinite(v) or v < 0 for v in areas):
                raise ValueError(f"{building.name} has invalid counted floor areas")
            floor_area += sum(areas)
        footprints[building.name] = footprint
        assigned.update(footprint)

    mobility = tuple(mobility)
    mobility_cells = {}
    mobility_areas = {}
    for allocation in mobility:
        if (not isinstance(allocation, MobilityAllocation) or
                not isinstance(allocation.name, str) or not allocation.name or
                allocation.name in names):
            raise ValueError("mobility allocations need unique nonempty names")
        if allocation.kind not in ("surface_parking", "garage_entry", "loading"):
            raise ValueError(f"{allocation.name} has an invalid mobility kind")
        names.add(allocation.name)
        cells = _cells(allocation.cells, allocation.name)
        if not cells or not cells <= block or cells & assigned:
            raise ValueError(f"{allocation.name} overlaps another allocation or leaves the block")
        if len(_reachable(cells, {next(iter(cells))})) != len(cells):
            raise ValueError(f"{allocation.name} allocation is disconnected")
        if ("vehicle" not in allocation.required_modes or
                len(set(allocation.required_modes)) != len(allocation.required_modes) or
                any(mode not in ("pedestrian", "vehicle") for mode in allocation.required_modes)):
            raise ValueError(f"{allocation.name} needs valid required access modes")
        mobility_cells[allocation.name] = cells
        mobility_areas[allocation.kind] = mobility_areas.get(allocation.kind, 0) + len(cells)
        assigned.update(cells)

    networks = {"pedestrian": uses["roads"] | uses["paths"], "vehicle": uses["roads"]}
    reached = {}
    for mode, network in networks.items():
        roots = {cell for cell, _, kind in street if kind == mode and cell in network}
        reached[mode] = _reachable(network, roots)
    if uses["roads"] - reached["vehicle"] or uses["paths"] - reached["pedestrian"]:
        raise ValueError("internal access network is disconnected from a matching public street")
    for building in (*buildings, *mobility):
        served = set()
        footprint = (footprints[building.name] if isinstance(building, BlockBuilding)
                     else mobility_cells[building.name])
        for edge in building.entrances:
            cell, direction, mode = _edge(edge)
            neighbor = (cell[0] + direction[0], cell[1] + direction[1])
            if cell not in footprint or neighbor in footprint:
                raise ValueError(f"{building.name} entrance is not on its footprint edge")
            if ((cell, direction, mode) in street or neighbor in reached[mode]):
                served.add(mode)
        missing = set(building.required_modes) - served
        if missing:
            raise ValueError(f"{building.name} has no connected {', '.join(sorted(missing))} access")

    cell_area = cell_size * cell_size
    land_area = len(block) * cell_area
    built_area = sum(len(cells) for cells in footprints.values()) * cell_area
    green_area = len(uses["green"]) * cell_area
    far = floor_area / land_area if area_known else None
    known_coverage = built_area / land_area
    coverage = known_coverage if not uses["unclassified"] else None
    green_fraction = green_area / land_area
    result = {
        "scope": "provisional_block_mask",
        "land_area_m2": land_area,
        "footprint_area_m2": built_area if coverage is not None else None,
        "known_footprint_area_m2": built_area,
        "counted_floor_area_m2": floor_area if area_known else None,
        "planning_far": far,
        "coverage": coverage,
        "reserved_area_m2": {name: len(cells) * cell_area for name, cells in uses.items()},
        "unallocated_area_m2": (len(block) - len(assigned)) * cell_area,
        "limits": {
            "max_far": None if max_far is None or far is None else far <= max_far,
            "max_coverage": None if max_coverage is None or coverage is None else coverage <= max_coverage,
            "min_green_fraction": None if min_green_fraction is None else green_fraction >= min_green_fraction,
        },
    }
    if mobility:
        result["mobility_reserved_area_m2"] = {
            kind: count * cell_area for kind, count in mobility_areas.items()
        }
    return result
