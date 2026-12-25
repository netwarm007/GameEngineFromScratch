"""Screen the Grand Tour pilot's land use and reserve illustrative access areas."""

import argparse
import hashlib
import json
from pathlib import Path

from city_building.block_plan import AccessEdge, BlockBuilding, MobilityAllocation, review_block
from city_building.land_use import assess_land_use
from city_building.mobility import parking_scenario, plan_surface_row, ramp_geometry


ORIGIN = [1158.0, 768.0]
SIZE = 4
NX, NY = 45, 43


def cells(values):
    return {tuple(value) for value in values}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagram(path, groups):
    colors = {
        "existing": "#92979b", "building": "#586c8f", "roads": "#4c4c4c",
        "paths": "#e9c965", "green": "#72ae72", "facilities": "#d99b69",
        "parking": "#6eb4d6", "garage_entry": "#ad78c7", "loading": "#db8965",
    }
    labels = {
        "existing": "Existing unclassified geometry", "building": "Pilot buildings",
        "roads": "Road reserve", "paths": "Path reserve", "green": "Green reserve",
        "facilities": "Facility reserve", "parking": "Surface parking reserve",
        "garage_entry": "Garage ramp envelope reserve", "loading": "Loading reserve",
    }
    scale, x0, y0 = 11, 24, 50
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="865" height="590" '
             'viewBox="0 0 865 590">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="24" y="25" font-family="sans-serif" font-size="17">'
             'Mobility reservations — provisional 4 m grid, north up</text>']
    for name, points in groups.items():
        for x, y in sorted(points):
            parts.append(f'<rect x="{x0 + x * scale}" y="{y0 + (NY - 1 - y) * scale}" '
                         f'width="{scale - 1}" height="{scale - 1}" fill="{colors[name]}"/>')
    for i, (name, label) in enumerate(labels.items()):
        y = 80 + 34 * i
        parts.append(f'<rect x="540" y="{y - 12}" width="15" height="15" fill="{colors[name]}"/>')
        parts.append(f'<text x="565" y="{y}" font-family="sans-serif" font-size="12">{label}</text>')
    parts.extend([
        '<text x="24" y="545" font-family="sans-serif" font-size="12">'
        'Reservations only: no parking stalls, garage, ramp or loading bay have been built.</text>',
        '<text x="24" y="565" font-family="sans-serif" font-size="12">'
        'Connectivity is topological; zoning, dimensions and vehicle turns remain unverified.</text>',
        '</svg>',
    ])
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def freight_templates():
    """Unplaced commercial and industrial layouts with separate vehicle approaches."""
    block = {(x, y) for x in range(12) for y in range(10)}
    streets = (AccessEdge((1, 0), (0, -1), "vehicle"),
               AccessEdge((1, 0), (0, -1)),
               AccessEdge((10, 0), (0, -1), "vehicle"))
    car_road = {(1, y) for y in range(4)}
    freight_road = {(10, y) for y in range(8)}
    paths = {(2, 3), (3, 3), (4, 3), (4, 4)}
    footprint = {(x, y) for x in range(4, 9) for y in range(5, 9)}
    entrances = (AccessEdge((4, 5), (0, -1)),)
    parking = MobilityAllocation("parking", "surface_parking", {(x, 2) for x in range(2, 5)},
                                 (AccessEdge((2, 2), (-1, 0), "vehicle"),
                                  AccessEdge((2, 2), (0, 1))), ("vehicle", "pedestrian"))
    loading = MobilityAllocation("loading", "loading", {(9, 5), (9, 6)},
                                 (AccessEdge((9, 5), (1, 0), "vehicle"),))
    result = {}
    for zone, use in (("commercial", "large_commercial"), ("industrial", "industrial")):
        building = BlockBuilding(use, footprint, entrances)
        review = review_block(block, (building,), cell_size=SIZE, street_edges=streets,
                              roads=car_road | freight_road, paths=paths,
                              mobility=(parking, loading))
        result[zone] = {
            "status": "unplaced_concept_not_a_real_parcel",
            "land_use": assess_land_use(zone, use),
            "review": review,
            "car_road_cells": sorted(car_road),
            "freight_road_cells": sorted(freight_road),
            "parking_cells": sorted(parking.cells),
            "loading_cells": sorted(loading.cells),
            "pedestrian_path_cells": sorted(paths),
            "building_cells": sorted(footprint),
            "limitations": [
                "The road masks are separate inside this grid; their public-road connections are hypothetical.",
                "Dock doors, truck dimensions, turning, backing, pedestrian conflicts and capacity are unverified.",
            ],
        }
    return result


def lane_frontage_connected(layout, allocation, bounds, roads):
    """Check that the modeled aisle meets road cells and its declared vehicle edge."""
    if layout["aisle"] is None:
        return None
    x0, y0, x1, y1 = bounds
    side = layout["entrance_side"]
    horizontal_frontage = side in ("north", "south")
    lane0, lane1 = ((layout["aisle"][0], layout["aisle"][2]) if horizontal_frontage
                    else (layout["aisle"][1], layout["aisle"][3]))
    direction = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}[side]
    covered = 0.
    anchor = False
    for index in range(x0, x1) if horizontal_frontage else range(y0, y1):
        if horizontal_frontage:
            cell = (index, y1 - 1 if side == "north" else y0)
            start = (index - x0) * SIZE
        else:
            cell = (x1 - 1 if side == "east" else x0, index)
            start = (index - y0) * SIZE
        overlap = max(0., min(start + SIZE, lane1) - max(start, lane0))
        if not overlap:
            continue
        neighbor = (cell[0] + direction[0], cell[1] + direction[1])
        if neighbor not in roads:
            return False
        covered += overlap
        anchor |= any(edge.cell == cell and edge.direction == direction and edge.mode == "vehicle"
                      for edge in allocation.entrances)
    return anchor and abs(covered - (lane1 - lane0)) < 1e-8


def study(pilot, scan, *, zone, rate, stall_width, stall_depth, aisle_width, min_aisle_length,
          garage_depth, ramp_slope, ramp_width, ramp_flat):
    if (pilot["origin_xy_m"] != ORIGIN or pilot["cell_size_m"] != SIZE or
            scan["grid"]["origin_world_xy_m"] != ORIGIN or
            scan["grid"]["cell_size_m"] != SIZE or scan["grid"]["cells_xy"] != [NX, NY]):
        raise ValueError("Expected the matching pilot and its height-aware block scan")
    roof = max(8.3 + item["floors"] * item["floor_height_m"] + .1
               for item in pilot["multifloor"].values())
    if scan["grid"]["scan_z_range_m"][1] < roof:
        raise ValueError("The scan must extend above the tallest proposed roof")
    footprints = {name: cells(points) for name, points in pilot["footprints"].items()}
    if set(footprints) != {"library", "low", "medium", "high", "ultra_a", "ultra_b", "commercial"}:
        raise ValueError("Unexpected pilot buildings")
    entrances = {
        "library": AccessEdge((0, 3), (-1, 0)),
        "low": AccessEdge((7, 4), (0, -1)),
        "medium": AccessEdge((1, 9), (0, -1)),
        "high": AccessEdge((6, 9), (0, -1)),
        "ultra_a": AccessEdge((30, 16), (0, -1)),
        "ultra_b": AccessEdge((40, 16), (0, -1)),
        "commercial": AccessEdge((11, 4), (0, -1)),
    }
    buildings = tuple(BlockBuilding(name, footprint, (entrances[name],))
                      for name, footprint in footprints.items())
    allocations = (
        MobilityAllocation("shared_local_surface", "surface_parking",
                           {(x, y) for x in range(5, 9) for y in range(2)},
                           (AccessEdge((6, 1), (0, 1), "vehicle"),
                            AccessEdge((5, 1), (0, 1))), ("vehicle", "pedestrian")),
        MobilityAllocation("medium_surface", "surface_parking",
                           {(x, y) for x in range(10, 15) for y in range(9, 13)},
                           (AccessEdge((11, 9), (0, -1), "vehicle"),
                            AccessEdge((10, 9), (0, -1))), ("vehicle", "pedestrian")),
        MobilityAllocation("shops_loading", "loading", {(9, y) for y in range(3, 6)},
                           (AccessEdge((9, 3), (0, -1), "vehicle"),)),
        MobilityAllocation("high_garage_ramp", "garage_entry", {(x, 13) for x in range(5, 12)},
                           (AccessEdge((5, 13), (-1, 0), "vehicle"),)),
        MobilityAllocation("ultra_garage_ramp", "garage_entry", {(43, y) for y in range(16, 23)},
                           (AccessEdge((43, 16), (0, -1), "vehicle"),)),
    )
    additional_roads = {(4, y) for y in range(9, 14)}
    roads = cells(pilot["roads"]) | additional_roads
    paths = cells(pilot["paths"])
    green = cells(pilot["green_reserve"])
    facilities = cells(pilot["facilities_reserve"])
    existing = cells(scan["groups_cells"]["existing_unclassified"])
    street = (AccessEdge((0, 3), (-1, 0)), AccessEdge((4, 0), (0, -1)),
              AccessEdge((4, 0), (0, -1), "vehicle"),
              AccessEdge((44, 15), (1, 0)), AccessEdge((44, 15), (1, 0), "vehicle"))
    review = review_block({(x, y) for x in range(NX) for y in range(NY)}, buildings,
                          cell_size=SIZE, street_edges=street, roads=roads, paths=paths,
                          green=green, facilities=facilities, unclassified=existing,
                          mobility=allocations)
    households = {"low": 1}
    households.update({name: pilot["multifloor"][name]["households"]
                       for name in ("medium", "high", "ultra_a", "ultra_b")})
    parking = {name: parking_scenario(activity_units=count, spaces_per_unit=rate, existing_spaces=0)
               for name, count in households.items()}
    surface_layouts = {}
    sides = {"shared_local_surface": "north", "medium_surface": "south"}
    for allocation in allocations:
        if allocation.name not in sides:
            continue
        x0 = min(x for x, _ in allocation.cells)
        x1 = max(x for x, _ in allocation.cells) + 1
        y0 = min(y for _, y in allocation.cells)
        y1 = max(y for _, y in allocation.cells) + 1
        if len(allocation.cells) != (x1 - x0) * (y1 - y0):
            raise ValueError("Surface parking study expects rectangular reservations")
        layout = plan_surface_row(width_m=(x1 - x0) * SIZE, depth_m=(y1 - y0) * SIZE,
                                  entrance_side=sides[allocation.name],
                                  stall_width_m=stall_width, stall_depth_m=stall_depth,
                                  aisle_width_m=aisle_width,
                                  min_aisle_length_m=min_aisle_length)
        layout["aisle_road_frontage_connected"] = lane_frontage_connected(
            layout, allocation, (x0, y0, x1, y1), roads)
        if layout["aisle_road_frontage_connected"] is False:
            raise ValueError(f"{allocation.name} aisle does not meet its reserved road frontage")
        layout["origin_world_xy_m"] = [ORIGIN[0] + x0 * SIZE, ORIGIN[1] + y0 * SIZE]
        layout["intended_users"] = (["low_dwelling", "neighborhood_shops"]
                                    if allocation.name == "shared_local_surface" else ["medium"])
        surface_layouts[allocation.name] = layout
    ramp_layouts = {}
    for allocation in allocations:
        if allocation.kind != "garage_entry":
            continue
        x0 = min(x for x, _ in allocation.cells)
        x1 = max(x for x, _ in allocation.cells) + 1
        y0 = min(y for _, y in allocation.cells)
        y1 = max(y for _, y in allocation.cells) + 1
        if len(allocation.cells) != (x1 - x0) * (y1 - y0):
            raise ValueError("Garage ramp study expects rectangular reservations")
        dx, dy = (x1 - x0) * SIZE, (y1 - y0) * SIZE
        ramp = ramp_geometry(drop_m=garage_depth, max_slope=ramp_slope,
                             flat_each_end_m=ramp_flat, width_m=ramp_width,
                             available_length_m=max(dx, dy), available_width_m=min(dx, dy))
        ramp["origin_world_xy_m"] = [ORIGIN[0] + x0 * SIZE, ORIGIN[1] + y0 * SIZE]
        ramp_layouts[allocation.name] = ramp
    groups = {
        "existing": existing, "building": set().union(*footprints.values()), "roads": roads,
        "paths": paths, "green": green, "facilities": facilities,
        "parking": set().union(*(cells(a.cells) for a in allocations if a.kind == "surface_parking")),
        "garage_entry": set().union(*(cells(a.cells) for a in allocations if a.kind == "garage_entry")),
        "loading": set().union(*(cells(a.cells) for a in allocations if a.kind == "loading")),
    }
    result = {
        "status": "conceptual_reservations_not_construction",
        "grid": {"origin_world_xy_m": ORIGIN, "cell_size_m": SIZE, "cells_xy": [NX, NY]},
        "zoning": {
            "category_supplied": zone,
            "source_status": ("unknown_no_parcel_zoning_in_source" if zone is None
                              else "caller_assumption_not_verified"),
            "housing": assess_land_use(zone, "housing"),
            "neighborhood_retail": assess_land_use(zone, "neighborhood_retail"),
            "large_commercial": assess_land_use(zone, "large_commercial"),
            "evidence": "Regional plan is a conceptual illustrated map; its labels are not parcel polygons.",
            "existing_generator_block_kind": "mixed",
            "generator_kind_status": "visual building archetype only, not a land-use designation",
        },
        "land_review": review,
        "additional_internal_road_cells": sorted(additional_roads),
        "mobility_reservations": [
            {"name": a.name, "kind": a.kind, "cells": sorted(a.cells),
             "vehicle_access": "grid_connected", "status": "proposal_only"} for a in allocations
        ],
        "residential_parking": parking,
        "surface_parking_module": {
            "dimensions_m": {"stall_width": stall_width, "stall_depth": stall_depth,
                             "aisle_width": aisle_width, "min_aisle_length": min_aisle_length},
            "dimensions_status": "illustrative_caller_inputs_not_a_standard",
            "layouts": surface_layouts,
            "status": "geometric_fit_only_no_vehicle_sweep_or_actual_stalls",
        },
        "commercial_parking": parking_scenario(activity_units=None, spaces_per_unit=None,
                                                 existing_spaces=0),
        "underground": {
            "high": "straight_ramp_envelope_reserved_only",
            "ultra_a_and_b": "one_ramp_envelope_reserved_shared_garage_link_unverified",
            "capacity": None,
            "ramp_parameters": {"drop_m": garage_depth, "max_slope": ramp_slope,
                                "width_m": ramp_width, "flat_each_end_m": ramp_flat},
            "ramp_parameters_status": "illustrative_caller_inputs_not_a_standard",
            "ramp_layouts": ramp_layouts,
            "ramp_and_subsurface": "no_ramp_built_or_subsurface_surveyed",
        },
        "trips": {"walking": "grid_connectivity_only", "bicycle": "not_assessed",
                  "transit": "not_assessed", "commercial_delivery": "loading_area_reserved_only"},
        "unplaced_freight_templates": freight_templates(),
        "limitations": [
            "The example residential parking rate is adjustable, not a standard or measured car ownership.",
            "Existing spaces refer only to new pilot buildings, not the surrounding city.",
            "Reserved areas do not establish parking bay counts, turning, road width, curb cuts or safe crossings.",
            "The shared residential and shop parking proposal has no allocated stalls or demonstrated accessible route.",
            "The surface module is one chosen geometry, not proof of capacity or of impossibility for other designs.",
            "Straight-ramp envelopes do not design grade transitions, headroom, drainage or underground connections.",
            "No accessibility, structural, fire, drainage, utility or statutory compliance assessment is made.",
            "The source occupancy scan excludes underground geometry, modifiers, instances and some heights.",
            "Industrial use and freight access have not been assigned to a real industrial parcel.",
        ],
    }
    return result, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_json", type=Path)
    parser.add_argument("scan_json", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--zone", help="Caller-supplied scenario category; not evidence of zoning")
    parser.add_argument("--spaces-per-dwelling", type=float, default=1.0,
                        help="Illustrative residential scenario; not a parking standard")
    parser.add_argument("--stall-width", type=float, default=2.5)
    parser.add_argument("--stall-depth", type=float, default=5.0)
    parser.add_argument("--aisle-width", type=float, default=6.0)
    parser.add_argument("--min-aisle-length", type=float, default=5.0)
    parser.add_argument("--garage-depth", type=float, default=3.2)
    parser.add_argument("--ramp-slope", type=float, default=.15)
    parser.add_argument("--ramp-width", type=float, default=4.0)
    parser.add_argument("--ramp-flat", type=float, default=3.0)
    args = parser.parse_args()
    pilot = json.loads(args.pilot_json.read_text(encoding="utf-8"))
    scan = json.loads(args.scan_json.read_text(encoding="utf-8"))
    report, groups = study(pilot, scan, zone=args.zone, rate=args.spaces_per_dwelling,
                           stall_width=args.stall_width, stall_depth=args.stall_depth,
                           aisle_width=args.aisle_width, min_aisle_length=args.min_aisle_length,
                           garage_depth=args.garage_depth, ramp_slope=args.ramp_slope,
                           ramp_width=args.ramp_width, ramp_flat=args.ramp_flat)
    report["inputs"] = {"pilot": str(args.pilot_json.resolve()), "pilot_sha256": digest(args.pilot_json),
                        "scan": str(args.scan_json.resolve()), "scan_sha256": digest(args.scan_json)}
    args.output_directory.mkdir(parents=True, exist_ok=False)
    (args.output_directory / "mobility_study.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    diagram(args.output_directory / "mobility_reservations.svg", groups)
    print("MOBILITY_STUDY", args.output_directory.resolve())


if __name__ == "__main__":
    main()
