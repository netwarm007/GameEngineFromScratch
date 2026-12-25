"""Explore functional-space arrangements inside a grid of buildable land."""

from dataclasses import dataclass
import math


_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Space:
    name: str
    widths: tuple
    depths: tuple
    target_cells: int
    exterior: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("space needs a nonempty name")
        for bounds in (self.widths, self.depths):
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or
                    not all(_integer(v) and v > 0 for v in bounds) or bounds[0] > bounds[1]):
                raise ValueError("space dimensions need increasing positive integer bounds")
        if not _integer(self.target_cells) or self.target_cells <= 0 or not isinstance(self.exterior, bool):
            raise ValueError("invalid target area or exterior requirement")


def _neighbors(cell):
    x, y = cell
    return ((x + dx, y + dy) for dx, dy in _DIRECTIONS)


def _adjacent(first, second):
    return any(neighbor in second for cell in first for neighbor in _neighbors(cell))


def plan_site(buildable, spaces, *, connections=(), entrance, street_edges, cell_size=1., max_states=100000):
    """Search rectangular functional spaces; footprint is their union, not an input.

    Site cells are caller-provided buildable cells. Street edges are
    (x, y, dx, dy), directed from a buildable cell to its outside neighbor.
    The objective first minimizes target-area deviation, then perimeter.
    """
    cells = tuple(buildable)
    if (not cells or any(not isinstance(p, (tuple, list)) or len(p) != 2 or
                         not all(_integer(v) for v in p) for p in cells)):
        raise ValueError("buildable site must contain integer grid cells")
    site = frozenset(tuple(p) for p in cells)
    spaces = tuple(spaces)
    if not spaces or not all(isinstance(s, Space) for s in spaces):
        raise ValueError("at least one functional space is required")
    names = {s.name for s in spaces}
    if len(names) != len(spaces) or entrance not in names:
        raise ValueError("space names must be distinct and include the entrance")
    if (isinstance(cell_size, bool) or not isinstance(cell_size, (int, float)) or
            not math.isfinite(cell_size) or cell_size <= 0):
        raise ValueError("cell size must be finite and positive")
    if not _integer(max_states) or max_states <= 0:
        raise ValueError("max_states must be a positive integer")
    edges = tuple(street_edges)
    if not edges:
        raise ValueError("at least one street edge is required")
    for edge in edges:
        if (not isinstance(edge, (tuple, list)) or len(edge) != 4 or
                not all(_integer(v) for v in edge) or tuple(edge[2:]) not in _DIRECTIONS or
                tuple(edge[:2]) not in site or (edge[0] + edge[2], edge[1] + edge[3]) in site):
            raise ValueError("street edges must point outward from the buildable site")
    street_cells = {tuple(edge[:2]) for edge in edges}
    links = []
    for link in connections:
        if (not isinstance(link, (tuple, list)) or len(link) != 2 or
                link[0] not in names or link[1] not in names or link[0] == link[1]):
            raise ValueError("connections must join two different named spaces")
        links.append(tuple(link))

    candidates = {}
    site_width = max(x for x, _ in site) - min(x for x, _ in site) + 1
    site_depth = max(y for _, y in site) - min(y for _, y in site) + 1
    for space in spaces:
        options = []
        for x, y in sorted(site):
            for width in range(space.widths[0], min(space.widths[1], site_width, len(site)) + 1):
                for depth in range(space.depths[0], min(space.depths[1], site_depth, len(site)) + 1):
                    if width * depth > len(site):
                        continue
                    area = frozenset((i, j) for i in range(x, x + width) for j in range(y, y + depth))
                    if area <= site and (space.name != entrance or area & street_cells):
                        options.append((x, y, width, depth, area))
        candidates[space.name] = options

    placed = {}
    best = None
    states = 0
    truncated = False

    def search(index, occupied, error):
        nonlocal best, states, truncated
        if states >= max_states:
            truncated = True
            return
        states += 1
        if best is not None and error > best[0][0]:
            return
        if index == len(spaces):
            if any(not _adjacent(placed[a][4], placed[b][4]) for a, b in links):
                return
            connected = {entrance}
            while True:
                more = {name for name in names - connected
                        if any(_adjacent(placed[name][4], placed[other][4]) for other in connected)}
                if not more:
                    break
                connected.update(more)
            if connected != names:
                return
            if any(space.exterior and not any(n not in occupied for p in placed[space.name][4]
                                              for n in _neighbors(p)) for space in spaces):
                return
            perimeter = sum(n not in occupied for p in occupied for n in _neighbors(p))
            score = (error, perimeter)
            if best is None or score < best[0]:
                best = (score, {name: option[:4] for name, option in placed.items()}, occupied)
            return
        space = spaces[index]
        for option in candidates[space.name]:
            region = option[4]
            if region & occupied:
                continue
            if any(other in placed and not _adjacent(region, placed[other][4])
                   for a, b in links for other in
                   ([b] if a == space.name else [a] if b == space.name else [])):
                continue
            placed[space.name] = option
            search(index + 1, occupied | region, error + abs(len(region) - space.target_cells))
            del placed[space.name]
            if truncated:
                break

    search(0, frozenset(), 0)
    return {
        "status": "feasible" if best else "unknown" if truncated else "infeasible",
        "search_complete": not truncated,
        "states_examined": states,
        "cell_size_m": cell_size,
        "spaces": best[1] if best else None,
        "footprint_cells": sorted(best[2]) if best else None,
        "score": best[0] if best else None,
    }


def footprint_outline(plan):
    """Derive outward-facing perimeter segments in metres from a feasible plan."""
    if plan.get("status") != "feasible" or not plan.get("footprint_cells"):
        raise ValueError("a feasible footprint is required")
    cells = {tuple(cell) for cell in plan["footprint_cells"]}
    size = plan["cell_size_m"]
    groups = {}
    for x, y in cells:
        for dx, dy in _DIRECTIONS:
            if (x + dx, y + dy) in cells:
                continue
            if dx:
                key, start = ("y", x + (dx > 0), (dx, dy)), y
            else:
                key, start = ("x", y + (dy > 0), (dx, dy)), x
            groups.setdefault(key, []).append(start)
    segments = []
    for (axis, line, normal), starts in sorted(groups.items()):
        starts.sort()
        start = previous = starts[0]
        for value in starts[1:] + [None]:
            if value is not None and value == previous + 1:
                previous = value
                continue
            segments.append(dict(axis=axis, line=line * size,
                                 span=(start * size, (previous + 1) * size), outward=normal))
            if value is not None:
                start = previous = value
    return segments
