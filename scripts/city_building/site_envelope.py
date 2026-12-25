"""Derive preliminary walls and doorway reservations from a site-first plan."""

import math

from .site_program import _DIRECTIONS, footprint_outline


def _runs(groups, scale):
    segments = []
    for (axis, line, normal), values in sorted(groups.items()):
        values = sorted(set(values))
        start = previous = values[0]
        for value in values[1:] + [None]:
            if value is not None and value == previous + 1:
                previous = value
                continue
            segments.append(dict(axis=axis, line=line * scale,
                                 span=(start * scale, (previous + 1) * scale), normal=normal))
            if value is not None:
                start = previous = value
    return segments


def _edge(cell, direction):
    x, y = cell
    dx, dy = direction
    if dx:
        return ("y", x + (dx > 0), direction), y
    return ("x", y + (dy > 0), direction), x


def derive_envelope(plan, *, entrance, street_edges, connections=(), door_width=1.2, corner_clearance=.3):
    """Reserve openings on shared room edges; no physical walls or paths are built."""
    walls = footprint_outline(plan)
    if (isinstance(door_width, bool) or isinstance(corner_clearance, bool) or
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (door_width, corner_clearance)) or
            door_width <= 0 or corner_clearance < 0):
        raise ValueError("door width must be positive and corner clearance nonnegative")
    scale = plan["cell_size_m"]
    rooms = plan["spaces"]
    if entrance not in rooms:
        raise ValueError("entrance space is missing")
    owners = {}
    for name, rect in rooms.items():
        if (len(rect) != 4 or any(not isinstance(n, int) or isinstance(n, bool) for n in rect) or
                rect[2] <= 0 or rect[3] <= 0):
            raise ValueError("spaces must be integer grid rectangles")
        x, y, width, depth = rect
        for i in range(x, x + width):
            for j in range(y, y + depth):
                if (i, j) in owners:
                    raise ValueError("spaces overlap")
                owners[(i, j)] = name
    if set(owners) != {tuple(cell) for cell in plan["footprint_cells"]}:
        raise ValueError("spaces must cover the footprint exactly")

    required = set()
    for pair in connections:
        if len(pair) != 2 or pair[0] == pair[1] or any(name not in rooms for name in pair):
            raise ValueError("connections must join named spaces")
        required.add(tuple(sorted(pair)))

    by_pair = {}
    for cell, name in owners.items():
        for direction in _DIRECTIONS:
            dx, dy = direction
            neighbor = owners.get((cell[0] + dx, cell[1] + dy))
            if neighbor is None or name >= neighbor:
                continue
            key, start = _edge(cell, direction)
            by_pair.setdefault((name, neighbor), {}).setdefault(key, []).append(start)
    shared = {pair: _runs(groups, scale) for pair, groups in by_pair.items()}

    def pick(segments):
        eligible = [s for s in segments
                    if s["span"][1] - s["span"][0] + 1e-9 >= door_width + 2 * corner_clearance]
        if not eligible:
            return None
        return min(eligible, key=lambda s: (-(s["span"][1] - s["span"][0]),
                                            s["axis"], s["line"], s["span"], s["normal"]))

    street = {}
    for edge in street_edges:
        if (len(edge) != 4 or tuple(edge[2:]) not in _DIRECTIONS or
                owners.get(tuple(edge[:2])) != entrance or
                (edge[0] + edge[2], edge[1] + edge[3]) in owners):
            continue
        key, start = _edge(tuple(edge[:2]), tuple(edge[2:]))
        street.setdefault(key, []).append(start)
    entry_segment = pick(_runs(street, scale))
    if entry_segment is None:
        raise ValueError("entrance has no street edge wide enough for a doorway")

    selected = {}
    parents = {name: name for name in rooms}

    def root(name):
        while parents[name] != name:
            name = parents[name]
        return name

    for pair in sorted(required):
        segment = pick(shared.get(pair, ()))
        if segment is None:
            raise ValueError("required connection has no edge wide enough for a doorway")
        selected[pair] = segment
        parents[root(pair[0])] = root(pair[1])
    for pair in sorted(shared):
        if root(pair[0]) == root(pair[1]):
            continue
        segment = pick(shared[pair])
        if segment is not None:
            selected[pair] = segment
            parents[root(pair[0])] = root(pair[1])
    if len({root(name) for name in rooms}) != 1:
        raise ValueError("no connected set of doorways fits the room boundaries")

    def opening(segment):
        middle = sum(segment["span"]) / 2
        return (middle - door_width / 2, middle + door_width / 2)

    return dict(
        exterior=walls,
        entrance=dict(space=entrance, **entry_segment, opening=opening(entry_segment)),
        partitions=[dict(spaces=pair, **segment,
                         opening=opening(segment) if selected.get(pair) == segment else None)
                    for pair in sorted(shared) for segment in shared[pair]],
    )
