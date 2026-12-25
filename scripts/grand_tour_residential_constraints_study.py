"""Compare apartment frontage patterns against provisional Grand Tour sites."""

import argparse
import json
from pathlib import Path
import xml.sax.saxutils as xml

from city_building.residential_facade import (
    AirEdge,
    RoomZone,
    assess_floorplate,
    pareto_floorplates,
)


CELL = .5
BLOCK_CELL = 4.
BLOCK_ORIGIN = (1158., 768.)


def rect(x0, x1, y0, y1):
    return {(x, y) for x in range(x0, x1) for y in range(y0, y1)}


def _rooms_for_row(name, x0, y0, *, depth_cells=24, bedroom_side="left",
                   bath_side="interior"):
    rooms = [
        RoomZone("living", name, "living", rect(x0, x0 + 4, y0, y0 + 8)),
        RoomZone("kitchen", name, "kitchen", rect(x0 + 4, x0 + 7, y0, y0 + 8)),
        RoomZone("bedroom_1", name, "bedroom", rect(x0 + 7, x0 + 10, y0, y0 + 8)),
    ]
    rear_start = y0 + depth_cells - 8
    if bedroom_side == "left":
        rooms.append(RoomZone("bedroom_2", name, "bedroom",
                              rect(x0, x0 + 6, rear_start, y0 + depth_cells)))
    else:
        rooms.append(RoomZone("bedroom_2", name, "bedroom",
                              rect(x0 + 4, x0 + 10, rear_start, y0 + depth_cells)))
    if bath_side == "left":
        bath_x0, bath_x1 = x0, x0 + 4
    else:
        bath_x0, bath_x1 = x0 + 6, x0 + 10
    bath_y0 = y0 + 10
    rooms.append(RoomZone("bath", name, "bath", rect(bath_x0, bath_x1, bath_y0, bath_y0 + 6)))
    entry_y0 = y0 + depth_cells - 8
    entry_x0, entry_x1 = (x0 + 6, x0 + 10) if bedroom_side == "left" else (x0, x0 + 4)
    rooms.append(RoomZone("entry", name, "entry", rect(entry_x0, entry_x1, entry_y0,
                                                         y0 + depth_cells)))
    used = set().union(*(set(room.cells) for room in rooms))
    unit = rect(x0, x0 + 10, y0, y0 + depth_cells)
    remaining = unit - used
    if remaining:
        rooms.append(RoomZone("service_storage", name, "storage", remaining))
    return rooms


def _edge_set(unit_name, cells, direction, source, *, clear_width_m=None):
    return [AirEdge(unit_name, cell, direction, source, clear_width_m)
            for cell in sorted(cells)]


def _evaluate_bar():
    units = {
        "left": rect(0, 10, 0, 24),
        "middle": rect(10, 20, 0, 24),
        "right": rect(20, 30, 0, 24),
    }
    rooms = []
    for name, x0, side in (("left", 0, "left"), ("middle", 10, "left"),
                           ("right", 20, "right")):
        rooms.extend(_rooms_for_row(name, x0, 0, bedroom_side=side))
    corridor = rect(0, 30, 24, 27)
    exterior_air = rect(-1, 30, -1, 0) | rect(-1, 0, 0, 24) | rect(30, 31, 0, 24)
    edges = []
    for name, x0 in (("left", 0), ("middle", 10), ("right", 20)):
        edges.extend(_edge_set(name, {(x, 0) for x in range(x0, x0 + 10)},
                               (0, -1), "exterior"))
    edges.extend(_edge_set("left", {(0, y) for y in range(24)}, (-1, 0), "exterior"))
    edges.extend(_edge_set("right", {(29, y) for y in range(24)}, (1, 0), "exterior"))
    report = assess_floorplate(
        units, rooms, air_edges=edges, exterior_air_cells=exterior_air,
        circulation_cells=corridor, site_cells=rect(0, 32, 0, 32), cell_size_m=CELL,
    )
    report["name"] = "linear_bar"
    report["geometry"] = {
        "site_reference": "medium residential pilot footprint",
        "site_origin_world_xy_m": [1158., 804.],
        "site_bounds_m": [16., 16.],
        "floorplate_bounds_m": [15., 13.5],
        "units": 3,
        "unit_area_each_m2": 60.,
        "circulation": "straight 1.5 m rear corridor",
        "party_wall_policy": "shared side walls are not candidate window walls",
    }
    return report


def _evaluate_sawtooth():
    units = {
        "left": rect(0, 10, 0, 24),
        "middle": rect(10, 20, 4, 28),
        "right": rect(20, 30, 0, 24),
    }
    rooms = []
    rooms.extend(_rooms_for_row("left", 0, 0, bedroom_side="left"))
    middle_rooms = _rooms_for_row("middle", 10, 4, bedroom_side="left")
    middle_rooms = [room for room in middle_rooms
                    if room.name not in ("bath", "entry", "service_storage")]
    middle_rooms.extend((
        RoomZone("bath", "middle", "bath", rect(16, 20, 20, 28)),
        RoomZone("entry", "middle", "entry", rect(16, 20, 12, 18)),
    ))
    assigned = set().union(*(set(room.cells) for room in middle_rooms))
    remaining = units["middle"] - assigned
    if remaining:
        middle_rooms.append(RoomZone("service_storage", "middle", "storage", remaining))
    rooms.extend(middle_rooms)
    rooms.extend(_rooms_for_row("right", 20, 0, bedroom_side="right"))

    side_slots = rect(9, 10, 24, 28) | rect(20, 21, 24, 28)
    corridor = rect(0, 30, 28, 31) | rect(0, 3, 24, 28) | rect(27, 30, 24, 28)
    exterior_air = (rect(-1, 30, -1, 0) | rect(-1, 0, 0, 24) |
                    rect(30, 31, 0, 24))
    exterior_air |= rect(10, 20, 3, 4)
    edges = []
    for name, x0, y0 in (("left", 0, 0), ("middle", 10, 4), ("right", 20, 0)):
        edges.extend(_edge_set(name, {(x, y0) for x in range(x0, x0 + 10)},
                               (0, -1), "exterior"))
    edges.extend(_edge_set("left", {(0, y) for y in range(24)}, (-1, 0), "exterior"))
    edges.extend(_edge_set("right", {(29, y) for y in range(24)}, (1, 0), "exterior"))
    edges.extend(_edge_set("middle", {(10, y) for y in range(24, 28)},
                           (-1, 0), "courtyard", clear_width_m=2.))
    edges.extend(_edge_set("middle", {(19, y) for y in range(24, 28)},
                           (1, 0), "courtyard", clear_width_m=2.))
    report = assess_floorplate(
        units, rooms, air_edges=edges, exterior_air_cells=exterior_air,
        courtyard_cells=side_slots, circulation_cells=corridor,
        site_cells=rect(0, 32, 0, 32), cell_size_m=CELL,
        min_court_clear_width_m=1.8,
    )
    report["name"] = "sawtooth_step"
    report["geometry"] = {
        "site_reference": "medium residential pilot footprint",
        "site_origin_world_xy_m": [1158., 804.],
        "site_bounds_m": [16., 16.],
        "floorplate_bounds_m": [15., 15.5],
        "units": 3,
        "unit_area_m2": 190.,
        "circulation": "rear corridor with two short access returns",
        "side_light_slots_clear_width_m": 2.,
        "party_wall_policy": "only the stepped, unoccupied side-wall segments count",
    }
    return report


def _evaluate_courtyard(site_cells):
    unit_names = ("west", "middle", "east")
    units = {name: rect(index * 14, (index + 1) * 14, 0, 20)
             for index, name in enumerate(unit_names)}
    rooms = []
    for name, x0 in zip(unit_names, (0, 14, 28)):
        rooms.extend((
            RoomZone("living", name, "living", rect(x0, x0 + 4, 0, 8)),
            RoomZone("kitchen", name, "kitchen", rect(x0 + 4, x0 + 7, 0, 8)),
            RoomZone("bedroom_1", name, "bedroom", rect(x0 + 7, x0 + 10, 0, 8)),
            RoomZone("entry", name, "entry", rect(x0 + 10, x0 + 14, 0, 8)),
            RoomZone("bedroom_2", name, "bedroom", rect(x0, x0 + 6, 12, 20)),
            RoomZone("bath", name, "bath", rect(x0 + 6, x0 + 10, 12, 20)),
            RoomZone("service_storage", name, "storage", rect(x0 + 10, x0 + 14, 8, 20)),
        ))
    courtyard = rect(0, 42, 20, 32)
    exterior_air = rect(-1, 42, -1, 0)
    edges = []
    for name, x0 in zip(unit_names, (0, 14, 28)):
        edges.extend(_edge_set(name, {(x, 0) for x in range(x0, x0 + 14)},
                               (0, -1), "exterior"))
        edges.extend(_edge_set(name, {(x, 19) for x in range(x0, x0 + 14)},
                               (0, 1), "courtyard", clear_width_m=6.))
    report = assess_floorplate(
        units, rooms, air_edges=edges, exterior_air_cells=exterior_air,
        courtyard_cells=courtyard, site_cells=site_cells, cell_size_m=CELL,
        min_court_clear_width_m=4.,
    )
    report["name"] = "courtyard_wing"
    report["geometry"] = {
        "site_reference": "notched site mask used by the site-library demonstration",
        "site_origin_world_xy_m": [1158., 780.],
        "site_bounds_m": [24., 24.],
        "site_mask_area_m2": len(site_cells) * CELL ** 2,
        "floorplate_bounds_m": [21., 16.],
        "units": 3,
        "unit_area_each_m2": 70.,
        "circulation": "direct-entry row; no shared enclosed corridor or core",
        "court_clear_width_m": 6.,
        "party_wall_policy": "middle bedrooms and baths face a shared open court, not side party walls",
    }
    return report


def _courtyard_footprint_cells():
    units = [rect(index * 14, (index + 1) * 14, 0, 20) for index in range(3)]
    courtyard = rect(0, 42, 20, 32)
    return set().union(*units, courtyard)


def _site_mask():
    coarse = {(x, y) for x in range(6) for y in range(6)
              if not (x >= 4 and y >= 4)}
    return {(8 * x + dx, 8 * y + dy)
            for x, y in coarse for dx in range(8) for dy in range(8)}


def _city_sites(pilot):
    origin = pilot["origin_xy_m"]
    cell_size = pilot["cell_size_m"]

    def bounds(name):
        cells = [tuple(cell) for cell in pilot["footprints"][name]]
        x0, x1 = min(x for x, _ in cells), max(x for x, _ in cells) + 1
        y0, y1 = min(y for _, y in cells), max(y for _, y in cells) + 1
        return {
            "sample": name,
            "world_origin_xy_m": [origin[0] + x0 * cell_size, origin[1] + y0 * cell_size],
            "bounding_size_m": [(x1 - x0) * cell_size, (y1 - y0) * cell_size],
            "mask_cells": len(cells),
            "status": "pilot design footprint, not a surveyed parcel",
        }

    return {
        "compact_control": bounds("low"),
        "regular_street_front": bounds("medium"),
        "larger_infill_context": {
            "sample": "site_library_demonstration_mask",
            "world_origin_xy_m": [1158., 780.],
            "bounding_size_m": [24., 24.],
            "mask_cells_at_4m": 32,
            "status": "notched study mask; the saved comparison copy contains a library proposal",
        },
    }


def render_svg(path, reports):
    width, height, scale = 1280, 900, 20
    colors = {"unit": "#e8dfca", "court": "#d8e8ee", "circulation": "#d8d8d8",
              "outer": "#32779a", "party": "#b2674d", "window": "#42a6c7"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="30" y="36" font-family="sans-serif" font-size="24">'
        '住宅整层采光编排筛选 — 示意，不是施工图</text>',
        '<text x="30" y="64" font-family="sans-serif" font-size="14">'
        '蓝色=候选外墙开口面；红色=不得当作外墙的相邻套间墙；紫蓝=采光天井/侧光缝候选面</text>',
    ]
    x_positions = (90, 475, 860)
    for index, report in enumerate(reports):
        name = report["name"]
        x0, y0 = x_positions[index], 140
        if name == "linear_bar":
            unit_width, unit_depth, gaps = 120, 120, 0
            for unit in range(3):
                x = x0 + unit * unit_width
                parts.append(f'<rect x="{x}" y="{y0}" width="{unit_width}" height="{unit_depth}" '
                             f'fill="{colors["unit"]}" stroke="{colors["party"]}" stroke-width="3"/>')
                parts.append(f'<text x="{x+15}" y="{y0+65}" font-family="sans-serif" font-size="14">'
                             f'住户{unit+1}</text>')
            parts.append(f'<rect x="{x0}" y="{y0+unit_depth}" width="{3*unit_width}" height="30" '
                         f'fill="{colors["circulation"]}" stroke="#777"/>')
            parts.append(f'<text x="{x0+90}" y="{y0+140}" font-family="sans-serif" font-size="13">'
                         '1.5 m 共用走廊</text>')
            parts.append(f'<path d="M{x0} {y0-4} H{x0+3*unit_width}" stroke="{colors["outer"]}" '
                         'stroke-width="7"/>')
            parts.append(f'<path d="M{x0} {y0+60} V{y0+120}" stroke="{colors["outer"]}" '
                         f'stroke-width="7"/>')
            parts.append(f'<path d="M{x0+3*unit_width} {y0+60} V{y0+120}" '
                         f'stroke="{colors["outer"]}" stroke-width="7"/>')
        elif name == "sawtooth_step":
            unit_width, unit_depth = 100, 120
            offsets = (0, 20, 0)
            for unit, offset in enumerate(offsets):
                x = x0 + unit * unit_width
                y = y0 + offset
                depth = 140 if unit == 1 else unit_depth
                parts.append(f'<rect x="{x}" y="{y}" width="{unit_width}" height="{depth}" '
                             f'fill="{colors["unit"]}" stroke="{colors["party"]}" stroke-width="3"/>')
                parts.append(f'<text x="{x+15}" y="{y+65}" font-family="sans-serif" font-size="14">'
                             f'住户{unit+1}</text>')
            parts.append(f'<path d="M{x0} {y0-4} H{x0+3*unit_width}" stroke="{colors["outer"]}" '
                         'stroke-width="7"/>')
            parts.append(f'<path d="M{x0+unit_width} {y0+100} V{y0+140}" '
                         f'stroke="{colors["window"]}" stroke-width="7"/>')
            parts.append(f'<path d="M{x0+2*unit_width} {y0+100} V{y0+140}" '
                         f'stroke="{colors["window"]}" stroke-width="7"/>')
            parts.append(f'<rect x="{x0+unit_width-20}" y="{y0+120}" width="20" height="20" '
                         f'fill="{colors["court"]}" stroke="#557"/>')
            parts.append(f'<rect x="{x0+2*unit_width}" y="{y0+120}" width="20" height="20" '
                         f'fill="{colors["court"]}" stroke="#557"/>')
        else:
            unit_width, unit_depth = 140, 100
            for unit in range(3):
                x = x0 + unit * unit_width
                parts.append(f'<rect x="{x}" y="{y0}" width="{unit_width}" height="{unit_depth}" '
                             f'fill="{colors["unit"]}" stroke="{colors["party"]}" stroke-width="3"/>')
                parts.append(f'<text x="{x+22}" y="{y0+55}" font-family="sans-serif" font-size="14">'
                             f'住户{unit+1}</text>')
            parts.append(f'<rect x="{x0}" y="{y0+unit_depth}" width="{3*unit_width}" height="120" '
                         f'fill="{colors["court"]}" stroke="#557"/>')
            parts.append(f'<text x="{x0+120}" y="{y0+unit_depth+65}" font-family="sans-serif" '
                         'font-size="15">6 m 候选共享采光院</text>')
            parts.append(f'<path d="M{x0} {y0-4} H{x0+3*unit_width}" stroke="{colors["outer"]}" '
                         'stroke-width="7"/>')
            parts.append(f'<path d="M{x0} {y0+unit_depth} H{x0+3*unit_width}" '
                         f'stroke="{colors["window"]}" stroke-width="7"/>')
        counts = report["room_counts"]
        parts.append(f'<text x="{x0}" y="120" font-family="sans-serif" font-size="17">'
                     f'{xml.escape(name)} — 必要房间候选窗 {counts["required_daylight_with_candidate"]}/'
                     f'{counts["required_daylight"]}</text>')
        parts.append(f'<text x="{x0}" y="470" font-family="sans-serif" font-size="13">'
                     f'可行性: {xml.escape(report["status"])} · 单元份额 '
                     f'{report["ratios"]["unit_share_of_occupied_floorplate"]:.1%}</text>')
    parts.extend((
        '<text x="30" y="850" font-family="sans-serif" font-size="13">'
        '窗位只表示房间邻接到可声明的露天边界；图不证明日照时长、采光系数、风量、隐私或法规合规。</text>',
        '</svg>',
    ))
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def run(pilot_path, block_path, output_directory):
    pilot = json.loads(Path(pilot_path).read_text(encoding="utf-8"))
    block = json.loads(Path(block_path).read_text(encoding="utf-8"))
    grid = block["grid"]
    pilot_grid = pilot.get("grid")
    if (pilot["origin_xy_m"] != grid["origin_world_xy_m"] or
            pilot["cell_size_m"] != grid["cell_size_m"] or
            (pilot_grid is not None and pilot_grid["cells_xy"] != grid["cells_xy"])):
        raise ValueError("the residential pilot and city block scan must share a grid")
    width, height = grid["cells_xy"]
    for name, cells in pilot["footprints"].items():
        if not cells or any(
                not isinstance(cell, (list, tuple)) or len(cell) != 2 or
                any(not isinstance(value, int) or isinstance(value, bool) for value in cell) or
                not (0 <= cell[0] < width and 0 <= cell[1] < height)
                for cell in cells):
            raise ValueError(f"pilot footprint {name!r} is empty or outside the city scan grid")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)

    reports = [_evaluate_bar(), _evaluate_sawtooth(), _evaluate_courtyard(_site_mask())]
    frontier = pareto_floorplates(reports)
    for report in reports:
        report["pareto_frontier"] = report["name"] in frontier

    small = _city_sites(pilot)["compact_control"]
    medium = _city_sites(pilot)["regular_street_front"]
    city_sites = _city_sites(pilot)
    city_sites["compact_control"]["fits_three_unit_2br_module"] = (
        city_sites["compact_control"]["bounding_size_m"][0] >= 15. and
        city_sites["compact_control"]["bounding_size_m"][1] >= 13.5)
    city_sites["regular_street_front"]["fits_linear_bar"] = (
        medium["bounding_size_m"][0] >= 15. and medium["bounding_size_m"][1] >= 13.5)
    city_sites["regular_street_front"]["fits_sawtooth"] = (
        medium["bounding_size_m"][0] >= 15. and medium["bounding_size_m"][1] >= 15.5)
    courtyard_site = _site_mask()
    courtyard_footprint = _courtyard_footprint_cells()
    city_sites["larger_infill_context"]["fits_courtyard_wing"] = (
        courtyard_footprint <= courtyard_site)
    city_sites["larger_infill_context"]["courtyard_wing_uncovered_cells"] = len(
        courtyard_footprint - courtyard_site)
    city_sites["limitations"] = [
        "The medium and low references are existing pilot design footprints, not surveyed vacant parcels.",
        "The larger notched mask is the library demonstration site and contains a library proposal in its saved city copy.",
        "The city plan is conceptual; parcel ownership, zoning, setbacks, true daylight and neighbor clearance are unknown.",
    ]
    result = {
        "status": "bounded_facade_exposure_study",
        "source_city_project": pilot["source_project"],
        "source_block_scan": block["source_scene"],
        "city_site_trials": city_sites,
        "prototypes": reports,
        "pareto_frontier": frontier,
        "decision_notes": [
            "The 12 m compact control cannot host the current 15 m-wide, three-home 2BR pattern; retain the detached-home alternative or change the unit mix.",
            "On the 16 m regular pilot footprint, the linear bar gives the middle bedroom no exposed side wall. The 2 m sawtooth slot supplies a candidate wall only under its explicit clear-air assumption.",
            "The larger notched study mask supports a 6 m courtyard-facing wing; this improves middle-room and bathroom opening opportunities but uses substantial open-site area and is not a complete courtyard ring.",
            "The current best choice is site-conditioned: sawtooth for the regular footprint if the side slot stays open; courtyard-facing for a deeper site where open space and cross-aspect windows are prioritized. Neither is universally optimal.",
        ],
        "method": {
            "cell_size_m": CELL,
            "city_grid_validation": (
                "shared origin and cell size; all pilot footprints are inside the scanned city grid"
            ),
            "hard_constraints": [
                "every living room and bedroom needs a contiguous candidate opening width",
                "shared party walls, closed corridors and cores do not count as exterior",
                "court openings are screened against a configurable clear-width assumption",
            ],
            "soft_metrics": [
                "kitchen opening candidates",
                "bathroom natural-ventilation candidates",
                "unit-area share of occupied floorplate",
                "circulation and courtyard area shares",
            ],
            "optimization": "finite comparison with an explicit Pareto frontier; no hidden universal weights",
        },
        "limitations": [
            "This is an exposure/frontage screen, not a complete floorplan optimizer or permit check.",
            "Rooms are schematic rectangles; doors, furniture, full circulation connectivity, structure, services, fire and accessibility are not validated.",
            "Window widths and court clear widths are adjustable study assumptions, not local standards.",
            "The city anchors are alternatives at previously modeled locations, not approved development sites.",
            "No 3D interior-design-tool render is produced by this script.",
        ],
    }
    report_path = output / "residential_constraints_study.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render_svg(output / "floorplate_facade_comparison.svg", reports)
    print("RESIDENTIAL_CONSTRAINTS_STUDY", output.resolve(), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_json", type=Path)
    parser.add_argument("block_study_json", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    run(args.pilot_json, args.block_study_json, args.output_directory)


if __name__ == "__main__":
    main()
