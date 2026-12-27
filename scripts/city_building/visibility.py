"""Compile room cells and visibility apertures from the authored solids."""

from itertools import combinations
import math

from .layout import DEPTH


GLAZING = {"glass", "shop_glass", "smoked_glass"}
EPS = 1e-5


def subtract(rect, cover):
    a, b, c, d = rect
    x, y = max(a, cover[0]), max(b, cover[1])
    u, v = min(c, cover[2]), min(d, cover[3])
    if u - x < EPS or v - y < EPS:
        return [rect]
    return [r for r in ((a, b, x, d), (u, b, c, d), (x, b, u, y), (x, v, u, d))
            if r[2] - r[0] >= EPS and r[3] - r[1] >= EPS]


class Visibility:
    def __init__(self, building):
        self.cells = [("exterior", (), ())]
        self.portals = []
        self.batches = []
        self.size = (building.w, getattr(building, "depth", DEPTH), building.h * building.floors)
        for i in range(building.floors):
            common = tuple(building.common_bounds(i))
            matched = next((room for room in building.rooms
                            if room["floor"] == i and tuple(room["xy"]) == common), None)
            common_id = matched["id"] if matched else f"landing{i}"
            zones = [(common_id, common)]
            zones.extend((room["id"], room["xy"]) for room in building.rooms
                         if room["floor"] == i and room is not matched)
            for name, (x, y, u, v) in zones:
                self.cells.append((name, (x, y, i * building.h), (u, v, (i + 1) * building.h)))
        solids = [box for chunk, boxes in building.chunks.items() if not chunk.startswith("detail")
                  for box in boxes if not box.slope and box.material not in GLAZING]

        def aperture(src, dst, axis, plane, low, high, covers=()):
            u, v = [k for k in range(3) if k != axis]
            rect = (low[u], low[v], high[u], high[v])
            if rect[2] - rect[0] < EPS or rect[3] - rect[1] < EPS:
                return
            clear = [rect]
            for cover in covers:
                clear = [piece for area in clear for piece in subtract(area, cover)]
            for box in solids:
                if box.low[axis] - EPS <= plane <= box.high[axis] + EPS:
                    cover = (box.low[u], box.low[v], box.high[u], box.high[v])
                    clear = [piece for area in clear for piece in subtract(area, cover)]
                    if not clear:
                        return
            blockers = []
            if axis != 2:
                for leaf in building.leaves:
                    # Leaves can sit just in front of or behind their wall plane.
                    if abs(leaf.pivot[axis] - plane) > .36:
                        continue
                    for box in leaf.parts:
                        if box.material in GLAZING or not box.low[axis] < leaf.pivot[axis] < box.high[axis]:
                            continue
                        cover = (box.low[u], box.low[v], box.high[u], box.high[v])
                        if subtract(rect, cover) != [rect]:
                            blockers.append((leaf, box))
            for area in clear:
                self.portals.append((src, dst, axis, plane, area, blockers))

        for i, (_, low, high) in enumerate(self.cells[1:], 1):
            for axis in (0, 1):
                u, v = [k for k in range(3) if k != axis]
                for plane, side in ((low[axis], -1), (high[axis], 1)):
                    covers = []
                    for j, (_, other_low, other_high) in enumerate(self.cells[1:], 1):
                        if i == j:
                            continue
                        other_plane = other_high[axis] if side < 0 else other_low[axis]
                        if math.isclose(plane, other_plane, abs_tol=EPS):
                            covers.append((other_low[u], other_low[v], other_high[u], other_high[v]))
                    aperture(i, 0, axis, plane, low, high, covers)
        for (i, (_, a, b)), (j, (_, c, d)) in combinations(enumerate(self.cells[1:], 1), 2):
            low = [max(x, y) for x, y in zip(a, c)]
            high = [min(x, y) for x, y in zip(b, d)]
            for axis in range(3):
                if math.isclose(b[axis], c[axis], abs_tol=EPS) or math.isclose(d[axis], a[axis], abs_tol=EPS):
                    aperture(i, j, axis, low[axis], low, high)

    def owners(self, chunk, box):
        if chunk == "shell":
            return ()
        low, high = list(box.low), list(box.high)
        low[2] += min(box.slope, 0)
        high[2] += max(box.slope, 0)
        owners = [i for i, (_, a, b) in enumerate(self.cells[1:], 1)
                  if all(x <= v + EPS and u <= y + EPS for x, y, u, v in zip(low, high, a, b))]
        if any(low[k] < -EPS or high[k] > self.size[k] + EPS for k in (0, 1)):
            owners.insert(0, 0)
        return tuple(owners)

    def write(self, path):
        def numbers(values):
            return " ".join(f"{n:.8f}" for n in values)

        with path.open("w", encoding="ascii") as output:
            has_vertical = any(leaf.slide_z for portal in self.portals for leaf, _ in portal[5])
            output.write(f"GEFS_VISIBILITY {2 if has_vertical else 1}\n")
            for name, low, high in self.cells[1:]:
                output.write(f"cell {name} {numbers((*low, *high))}\n")
            for i, (src, dst, axis, plane, rect, blockers) in enumerate(self.portals):
                output.write(f"portal {src} {dst} {axis} {numbers((plane, *rect))}\n")
                for leaf, box in blockers:
                    data = (*leaf.pivot[:2], leaf.slide, leaf.turn,
                            *((leaf.slide_z,) if leaf.slide_z else ()), *box.low, *box.high)
                    output.write(f"{'blocker_z' if leaf.slide_z else 'blocker'} "
                                 f"{i} {leaf.interaction_id} {numbers(data)}\n")
            for chunk, name, cells in self.batches:
                ids = " ".join(map(str, cells))
                output.write(f"batch {chunk} {name} {len(cells)} {ids}\n")
