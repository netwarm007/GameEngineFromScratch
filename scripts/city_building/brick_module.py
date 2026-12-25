"""Advisory dimensional checks for an explicitly selected brick module."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BrickModule:
    length: float = .240
    width: float = .115
    height: float = .053
    joint: float = .010

    def __post_init__(self):
        if (not all(math.isfinite(value) and value > 0
                    for value in (self.length, self.width, self.height)) or
                not math.isfinite(self.joint) or self.joint < 0):
            raise ValueError("brick dimensions must be positive and joint must be nonnegative")


def assess_extent(extent, module, *, axis="length", tolerance=.001):
    """Compare an extent with brick runs having joints between, but not at, ends."""
    if not isinstance(module, BrickModule) or axis not in ("length", "width", "height"):
        raise ValueError("expected a brick module and a valid axis")
    if not math.isfinite(extent) or extent < 0 or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("extent and tolerance must be finite and nonnegative")
    if extent == 0:
        return dict(extent=extent, fitted=0.0, difference=0.0, whole=0, half=0, fits=True)
    size = getattr(module, axis)
    candidates = []
    for half in range(3 if axis == "length" else 1):
        ideal = (extent + module.joint - half * (size / 2 + module.joint)) / (size + module.joint)
        for whole in {max(0, math.floor(ideal)), max(0, math.ceil(ideal)), 1}:
            count = whole + half
            if not count:
                continue
            fitted = whole * size + half * size / 2 + (count - 1) * module.joint
            candidates.append((abs(fitted - extent), half, whole, fitted))
    difference, half, whole, fitted = min(candidates)
    return dict(extent=extent, fitted=fitted, difference=fitted - extent,
                whole=whole, half=half, fits=difference <= tolerance)


def review_brick_facade(building, module, *, tolerance=.001):
    """Review candidate dimensions without altering a masonry building's geometry."""
    if building.profile != "masonry" or building.rules["facade"] != "brick":
        raise ValueError("brick facade review requires a masonry profile")
    report = []
    for wall in building.walls:
        if wall["owner"] != "shell":
            continue
        start, end = wall["span"]
        checks = {
            "length": assess_extent(end - start, module, tolerance=tolerance),
            "thickness": assess_extent(wall["thickness"], module, axis="width", tolerance=tolerance),
            "height": assess_extent(building.h, module, axis="height", tolerance=tolerance),
        }
        openings = []
        for left, right, bottom, top, kind in wall["openings"]:
            openings.append(dict(kind=kind, checks={
                "left_offset": assess_extent(left - start, module, tolerance=tolerance),
                "width": assess_extent(right - left, module, tolerance=tolerance),
                "right_offset": assess_extent(end - right, module, tolerance=tolerance),
                "bottom": assess_extent(bottom, module, axis="height", tolerance=tolerance),
                "height": assess_extent(top - bottom, module, axis="height", tolerance=tolerance),
            }))
        report.append(dict(wall=wall["id"], checks=checks, openings=openings))
    return report
