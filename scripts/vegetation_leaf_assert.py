#!/usr/bin/env python3
"""Assert that a vegetation capture actually shows leaf cards.

Metal-only regressions (leaf submesh missing in color and shadow while the
bark draws) passed the "PNG exists" gate, so this adds a pixel-level check:
the fraction of green-dominant pixels in the centred region must reach a
minimum. Pure-Python PNG decode via compare_captures, no third-party deps.

Usage: vegetation_leaf_assert.py IMAGE [--min-green-fraction F]
       [--region-fraction R] [--label NAME]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compare_captures import decode_image  # noqa: E402


def green_fraction(pixels, channels, width, height, region_fraction):
    """Fraction of green-dominant pixels inside the centred region."""
    margin_x = int(width * (1.0 - region_fraction) / 2)
    margin_y = int(height * (1.0 - region_fraction) / 2)
    x0, x1 = margin_x, width - margin_x
    y0, y1 = margin_y, height - margin_y
    # Exclude the bottom strip (grass ground in the test scene) and top strip
    # (sky) so only the canopy box is sampled when region_fraction < 1.
    total = 0
    green = 0
    for y in range(y0, y1):
        row = pixels[y * width * channels:(y + 1) * width * channels]
        for x in range(x0, x1):
            o = x * channels
            r = row[o]
            g = row[o + 1]
            b = row[o + 2] if channels >= 3 else r
            total += 1
            # Green-dominant: channel green leads both others by a margin and
            # is bright enough to be lit foliage, not a dark shadow.
            if g > 40 and g >= r + 20 and g >= b + 20:
                green += 1
    return (green / total if total else 0.0), green, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--min-green-fraction", type=float, default=0.02)
    parser.add_argument("--region-fraction", type=float, default=0.5)
    parser.add_argument("--label", default="vegetation")
    parser.add_argument("--report-only", action="store_true",
                        help="print the fraction without pass/fail")
    args = parser.parse_args()

    width, height, channels, pixels = decode_image(args.image)
    if channels < 3:
        print(f"{args.label}: FAIL unexpected channel count {channels} "
              f"(indexed/color-type PNG not supported)")
        return 1
    fraction, green, total = green_fraction(
        pixels, channels, width, height, args.region_fraction)
    print(f"{args.label}: green {green}/{total} ({fraction * 100:.3f}%) "
          f"in centre {args.region_fraction:.0%} region "
          f"of {width}x{height}; threshold {args.min_green_fraction:.3f}")
    if args.report_only:
        return 0
    if fraction < args.min_green_fraction:
        print(f"{args.label}: FAIL leaf cards missing "
              f"(green fraction {fraction:.4f} < {args.min_green_fraction})")
        return 1
    print(f"{args.label}: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
