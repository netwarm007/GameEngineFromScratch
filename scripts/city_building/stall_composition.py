"""Combine functional sales units without prescribing a building type."""

import math

from .market_stall import Stall, generate_stall


def _intersects(a, b):
    epsilon = 1e-9
    return (a[0] < b[2] - epsilon and b[0] < a[2] - epsilon and
            a[1] < b[3] - epsilon and b[1] < a[3] - epsilon)


def _counter_bounds(stall):
    return (min(box.low[0] for box in stall.solids),
            min(box.low[1] for box in stall.solids),
            max(box.high[0] for box in stall.solids),
            max(box.high[1] for box in stall.solids))


def _rectangle(rect):
    if (len(rect) != 4 or not all(math.isfinite(value) for value in rect) or
            rect[0] >= rect[2] or rect[1] >= rect[3]):
        raise ValueError("site rectangles must have finite, increasing bounds")
    return tuple(rect)


def compose_stalls(stalls, *, bounds=None, obstacles=()):
    """Validate same-level placements against each other and optional site rectangles."""
    stalls = tuple(stalls)
    if not all(isinstance(stall, Stall) and stall.solids for stall in stalls):
        raise ValueError("composition requires generated stalls with counters")
    if stalls and any(abs(stall.center[2] - stalls[0].center[2]) > 1e-9 for stall in stalls):
        raise ValueError("compose one floor at a time")
    bounds = _rectangle(bounds) if bounds is not None else None
    obstacles = tuple(_rectangle(obstacle) for obstacle in obstacles)
    for stall in stalls:
        footprint = stall.footprint
        if bounds is not None and (footprint[0] < bounds[0] or footprint[1] < bounds[1] or
                                   footprint[2] > bounds[2] or footprint[3] > bounds[3]):
            raise ValueError("stall activity envelope extends outside site bounds")
        if any(_intersects(footprint, obstacle) for obstacle in obstacles):
            raise ValueError("stall activity envelope conflicts with a site obstacle")
    for index, first in enumerate(stalls):
        first_private = (_counter_bounds(first), first.operator_zone)
        for second in stalls[index + 1:]:
            second_private = (_counter_bounds(second), second.operator_zone)
            if (any(_intersects(a, b) for a in first_private for b in second_private) or
                    any(_intersects(a, second.customer_zone) for a in first_private) or
                    any(_intersects(first.customer_zone, b) for b in second_private)):
                raise ValueError("stall counters or activity zones conflict")
    return stalls


def place_stall_row(trades, *, first_center, pitch, axis="x", facing=1, span=1.7,
                    depth=.84, customer_depth=.55, operator_depth=.55):
    """Place a row in host coordinates; circulation and surroundings belong to the host."""
    trades = tuple(trades)
    if not trades or not math.isfinite(pitch) or not math.isfinite(span) or pitch < span:
        raise ValueError("a row needs trades and a pitch at least as large as its span")
    if axis not in ("x", "y") or len(first_center) != 3:
        raise ValueError("invalid row placement")
    x, y, z = first_center
    stalls = []
    for index, trade in enumerate(trades):
        offset = index * pitch
        center = (x, y + offset, z) if axis == "x" else (x + offset, y, z)
        stalls.append(generate_stall(trade, center=center, facing=facing, axis=axis, span=span,
                                     depth=depth, customer_depth=customer_depth, operator_depth=operator_depth))
    return compose_stalls(stalls)


def place_concourse_units(trades, *, center, offset, sides=None, span=1.7, depth=.84,
                          customer_depth=.55, operator_depth=.55):
    """Arrange up to four units facing a shared space; the host provides circulation."""
    trades = tuple(trades)
    if not 1 <= len(trades) <= 4 or len(center) != 3 or not all(math.isfinite(v) for v in center):
        raise ValueError("concourse needs one to four trades and a finite center")
    if not math.isfinite(offset) or not math.isfinite(depth) or not math.isfinite(customer_depth):
        raise ValueError("invalid concourse dimensions")
    if offset <= depth / 2 + customer_depth:
        raise ValueError("concourse center must remain outside each unit's customer zone")
    x, y, z = center
    positions = {"west": ((x - offset, y, z), "x", 1), "east": ((x + offset, y, z), "x", -1),
                 "south": ((x, y - offset, z), "y", 1), "north": ((x, y + offset, z), "y", -1)}
    sides = tuple(positions)[:len(trades)] if sides is None else tuple(sides)
    if len(sides) != len(trades) or len(set(sides)) != len(sides) or any(side not in positions for side in sides):
        raise ValueError("concourse sides must be distinct and match the trades")
    stalls = [generate_stall(trade, center=position, axis=axis, facing=facing, span=span, depth=depth,
                             customer_depth=customer_depth, operator_depth=operator_depth)
              for trade, (position, axis, facing) in zip(trades, (positions[side] for side in sides))]
    return compose_stalls(stalls)
