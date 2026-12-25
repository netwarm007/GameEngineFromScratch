"""Functional sales units, independent of the building or site that hosts them."""

from dataclasses import dataclass
import math

from .geometry import Box


LINEAR_MARKET_TRADES = ("produce", "dry_goods", "crafts", "books")


@dataclass(frozen=True)
class Stall:
    trade: str
    center: tuple
    facing: int
    axis: str
    footprint: tuple
    customer: tuple
    operator: tuple
    customer_zone: tuple
    operator_zone: tuple
    service_needs: tuple
    solids: tuple
    detail: tuple


def generate_stall(trade, *, center=(0, 0, 0), facing=1, span=1.7, depth=.84,
                   customer_depth=.55, operator_depth=.55, axis="x"):
    if trade not in (*LINEAR_MARKET_TRADES, "seafood"):
        raise ValueError(f"unknown stall trade: {trade}")
    if (facing not in (-1, 1) or axis not in ("x", "y") or len(center) != 3 or
            not all(math.isfinite(v) for v in center)):
        raise ValueError("invalid stall placement")
    if not math.isfinite(span) or not math.isfinite(depth) or span < 1.2 or depth < .7:
        raise ValueError("stall counter is too small")
    if not all(math.isfinite(value) and value > 0 for value in (customer_depth, operator_depth)):
        raise ValueError("stall activity depths must be positive")
    x, y, z = center
    solids, detail = [], []

    def point(u, v):
        return (x + facing * u, y + v) if axis == "x" else (x + v, y + facing * u)

    def bounds(u0, v0, u1, v1):
        first, second = point(u0, v0), point(u1, v1)
        return (min(first[0], second[0]), min(first[1], second[1]),
                max(first[0], second[0]), max(first[1], second[1]))

    def zone(u0, u1):
        return bounds(u0, -span / 2, u1, span / 2)

    def part(target, u0, v0, z0, u1, v1, z1, material):
        xa, ya, xb, yb = bounds(u0, v0, u1, v1)
        target.append(Box((xa, ya, z + z0), (xb, yb, z + z1), material))

    part(solids, -depth / 2 + .07, -span / 2 + .05, .04,
         depth / 2 - .07, span / 2 - .05, .86, "furniture")
    part(solids, -depth / 2, -span / 2, .86, depth / 2, span / 2, .94, "stone")
    if trade == "produce":
        for i in range(3):
            v = -span * .34 + i * span * .23
            part(detail, -.26, v, .94, .26, v + span * .19, 1.04, "timber")
            for j in range(2):
                part(detail, -.20 + j * .20, v + .035, 1.04, -.04 + j * .20,
                     v + span * .19 - .035, 1.18, ("produce_red", "produce_green", "produce_yellow")[i])
    elif trade == "dry_goods":
        part(detail, -.28, -span * .43, .94, -.20, span * .43, 1.58, "timber")
        for height in (1.20, 1.48):
            part(detail, -.20, -span * .43, height, .16, span * .43, height + .04, "timber")
        for i in range(5):
            v = -span * .38 + i * span * .16
            for height in (.94, 1.24):
                part(detail, -.14, v, height, .10, v + span * .12,
                     height + .20 + .03 * (i % 2),
                     ("shop_paint", "baseboard", "shop_sign")[i % 3])
    elif trade == "crafts":
        part(detail, -.12, -span * .38, .94, .08, span * .38, 1.28, "timber")
        for i in range(4):
            v = -span * .33 + i * span * .18
            part(detail, .08, v, 1.02, .16, v + span * .12, 1.20,
                 ("shop_joinery", "shop_sign", "shop_paint", "furniture")[i])
    elif trade == "books":
        for i in range(8):
            v = -span * .38 + i * span * .095
            part(detail, -.16, v, .94, .16, v + span * .075, 1.19 + .025 * (i % 3),
                 ("shop_joinery", "shop_sign", "shop_paint", "baseboard")[i % 4])
    else:
        for i in range(2):
            v = -span * .37 + i * span * .38
            part(detail, -.28, v, .94, .28, v + span * .32, 1.02, "steel")
            part(detail, -.24, v + .04, 1.02, .24, v + span * .32 - .04, 1.08, "ice")
            for j in range(2):
                part(detail, -.18 + j * .18, v + .07, 1.08, -.06 + j * .18,
                     v + span * .32 - .07, 1.14, "seafood")
    customer_reach = depth / 2 + customer_depth
    operator_reach = depth / 2 + operator_depth
    footprint = zone(-operator_reach, customer_reach)
    if trade == "seafood":
        service_needs = ("stock_storage", "cold_chain_review", "water_wastewater_review", "waste_handling_review")
    elif trade == "produce":
        service_needs = ("stock_storage", "perishability_review")
    else:
        service_needs = ("stock_storage",)
    return Stall(trade, tuple(center), facing, axis,
                 footprint,
                 (*point(customer_reach, 0), z), (*point(-operator_reach, 0), z),
                 zone(depth / 2, customer_reach), zone(-operator_reach, -depth / 2),
                 service_needs,
                 tuple(solids), tuple(detail))
