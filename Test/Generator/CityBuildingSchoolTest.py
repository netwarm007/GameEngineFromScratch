"""Stage 3 tests for the separate K-42 school prototype (structure + S-01 r2)."""

import copy
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from city_building import generate_building
from city_building.appearance import SURFACES
from city_building.door_sweep import (
    box_distance, envelope_for_leaf, overlap_extents, positive_overlap,
    swept_part_bounds, verify_school_motion,
)
from city_building.geometry import Box
from city_building.metadata import building_metadata
from city_building.school_data import (
    COLUMN_X, COLUMN_Y, CORE_BAND, CORRIDOR_BAND, E1_CLEARANCE_ZONE, E1_SPAN,
    ENTRY_SPAN, H0_CLEARANCE_ZONE, H0_SWING_CLEARANCE_ZONE, H0_SPAN, INTERIOR_DOORS,
    L0_CLEAR, OPENINGS, OPENINGS_BY_LABEL, REAR_PAD, REAR_PARALLEL, ROOMS,
    SCHOOL_STRUCTURE_VERSION, STAIR_HANDRAIL_CENTER_X, STAIR_HANDRAIL_REF_X,
    STAIR_HANDRAIL_V1_1_X, STAIR_NET_WIDTH, STAIR_POST_V1_1_X, STAIR_SCREEN_AXIS_X,
    STAIR_SCREEN_THICKNESS, STAIR_STEP_X, STAIR_VOID, STAIR_WALL_SOLID_X,
    STATIC_OPENINGS, WALL,
)
from city_building.school_export import export_school_package
from city_building.school_facade import school_faces
from city_building.visibility import Visibility


ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("school_facade_golden.json")


def _overlap(a_low, a_high, b_low, b_high, eps=1e-7):
    return all(min(a_high[i], b_high[i]) - max(a_low[i], b_low[i]) > eps for i in range(3))


def _box_distance2d(point, low, high):
    dx = max(low[0] - point[0], point[0] - high[0], 0.0)
    dy = max(low[1] - point[1], point[1] - high[1], 0.0)
    return math.hypot(dx, dy)


def _transform_point(point, leaf, opened):
    if not opened:
        return point
    x, y, z = point
    px, py, pz = leaf.pivot
    dx, dy = x - px, y - py
    c, s = math.cos(leaf.turn), math.sin(leaf.turn)
    return (px + dx * c - dy * s + leaf.slide, py + dx * s + dy * c, z + leaf.slide_z)


def _opened_leaf_boxes(building):
    boxes = []
    for leaf in building.leaves:
        opened = (not leaf.street) or building.street_doors == "open"
        for part in leaf.parts:
            points = [_transform_point((x, y, z), leaf, opened)
                      for x in (part.low[0], part.high[0])
                      for y in (part.low[1], part.high[1])
                      for z in (part.low[2], part.high[2])]
            low = tuple(min(p[i] for p in points) for i in range(3))
            high = tuple(max(p[i] for p in points) for i in range(3))
            boxes.append(Box(low, high, part.material))
    return boxes


def _supported_surfaces(building):
    surfaces = []
    # Front apron, ground floor slab, F1 slab panels, stair treads, rear platform/landing/pad.
    surfaces.append((0.0, (-2.0, -3.0, 32.0, 0.0)))
    surfaces.append((0.0, (0.0, 0.0, 30.0, 15.6)))
    for panel in building.deck_panels[1]:
        surfaces.append((panel.high[2], (panel.low[0], panel.low[1],
                                         panel.high[0], panel.high[1])))
    for box in building.chunks["stair0"]:
        if box.material == "concrete":
            surfaces.append((box.high[2], (box.low[0], box.low[1],
                                           box.high[0], box.high[1])))
    x0, y0, x1, y1, _, _ = REAR_PAD
    surfaces.append((0.0, (x0, y0, x1, y1)))
    surfaces.append((building.h, (14.35, 15.60, 15.60, 18.70)))
    surfaces.append((building.h / 2, (18.40, 15.60, 19.70, 18.70)))
    for box in building.chunks["shell"]:
        if box.material == "steel" and box.low[1] >= 15.60 - 1e-9 and \
                box.high[1] <= 18.70 + 1e-9 and box.high[2] <= 3.25 and \
                box.high[0] - box.low[0] >= .10:
            surfaces.append((box.high[2], (box.low[0], box.low[1],
                                           box.high[0], box.high[1])))
    return surfaces


def _is_supported(point, surfaces, tol=0.03):
    x, y, z = point
    for top, (x0, y0, x1, y1) in surfaces:
        if abs(top - z) <= tol and x0 - 1e-6 <= x <= x1 + 1e-6 and \
                y0 - 1e-6 <= y <= y1 + 1e-6:
            return True
    return False


def _parse_ogex(path):
    """Parse a GEFS OpenGEX chunk into node geometry dictionaries."""
    text = path.read_text(encoding="ascii")
    materials = {m.group(1): m.group(2) for m in re.finditer(
        r'GeometryNode \$node_(\S+)\s*\{.*?MaterialRef\s*\{ref\s*\{\$mat_(\S+)\}\}',
        text)}
    blocks = text.split("GeometryObject $mesh_")[1:]
    nodes = {}
    for block in blocks:
        name, _, body = block.partition(" ")
        positions = []
        match = re.search(
            r'VertexArray \(attrib = "position"\) \{float\[3\] \{(.*?)\}\}\n', body, re.S)
        if match:
            for item in re.finditer(r'\{([^{}]+)\}', match.group(1)):
                values = [float(v) for v in item.group(1).split(',')]
                if len(values) == 3:
                    positions.append(tuple(values))
        if not positions:
            continue
        index_part = body.split("IndexArray", 1)[1] if "IndexArray" in body else ""
        triangle_indices = [
            tuple(int(value) for value in match.groups())
            for match in re.finditer(r'\{(\d+),\s*(\d+),\s*(\d+)\}', index_part)
        ]
        nodes[name] = {
            "name": name,
            "material": materials.get(name),
            "positions": positions,
            "triangle_indices": triangle_indices,
            "triangle_count": len(triangle_indices),
            "bounds": [
                [min(point[i] for point in positions) for i in range(3)],
                [max(point[i] for point in positions) for i in range(3)],
            ],
            "collision": 'type = "collision"' in body,
        }
    return nodes


def _ogex_key(value, digits=3):
    return round(round(value, 6), digits)


def _point_set(positions, digits=3):
    return {tuple(_ogex_key(v, digits) for v in point) for point in positions}


def _has_box(points, low, high, digits=3):
    corners = _point_set(
        ((x, y, z) for x in (low[0], high[0])
         for y in (low[1], high[1]) for z in (low[2], high[2])), digits)
    return corners <= points


def _clip_polygon(poly, axis, boundary, keep_greater):
    if not poly:
        return []

    def inside(point):
        return point[axis] >= boundary - 1e-9 if keep_greater else \
            point[axis] <= boundary + 1e-9

    clipped = []
    previous = poly[-1]
    previous_inside = inside(previous)
    for current in poly:
        current_inside = inside(current)
        if current_inside != previous_inside:
            delta = current[axis] - previous[axis]
            if abs(delta) > 1e-12:
                fraction = (boundary - previous[axis]) / delta
                clipped.append((
                    previous[0] + fraction * (current[0] - previous[0]),
                    previous[1] + fraction * (current[1] - previous[1]),
                ))
        if current_inside:
            clipped.append(current)
        previous, previous_inside = current, current_inside
    return clipped


def _triangle_rect_area(points, projected_axes, rect):
    poly = [(point[projected_axes[0]], point[projected_axes[1]]) for point in points]
    poly = _clip_polygon(poly, 0, rect[0], True)
    poly = _clip_polygon(poly, 0, rect[2], False)
    poly = _clip_polygon(poly, 1, rect[1], True)
    poly = _clip_polygon(poly, 1, rect[3], False)
    if len(poly) < 3:
        return 0.0
    return abs(sum(
        poly[index][0] * poly[(index + 1) % len(poly)][1] -
        poly[(index + 1) % len(poly)][0] * poly[index][1]
        for index in range(len(poly))
    )) / 2


def _mesh_surface_area(nodes, material, axis, plane, rect, bounds=None):
    projected_axes = [index for index in range(3) if index != axis]
    area = 0.0
    for node in nodes:
        if material and node["material"] != material:
            continue
        positions = node["positions"]
        for indices in node["triangle_indices"]:
            points = [positions[index] for index in indices]
            if any(abs(point[axis] - plane) > 1e-5 for point in points):
                continue
            if bounds and any(
                point[i] < bounds[0][i] - 1e-5 or point[i] > bounds[1][i] + 1e-5
                for point in points for i in range(3)
            ):
                continue
            area += _triangle_rect_area(points, projected_axes, rect)
    return area


def _mesh_face_contact(first, second, nodes):
    first_low, first_high = first["bounds"]
    second_low, second_high = second["bounds"]
    for axis in (2, 0, 1):
        other_axes = [index for index in range(3) if index != axis]
        for plane_a, plane_b in ((first_high[axis], second_low[axis]),
                                 (second_high[axis], first_low[axis])):
            if abs(plane_a - plane_b) > 1e-5:
                continue
            rect = (
                max(first_low[other_axes[0]], second_low[other_axes[0]]),
                max(first_low[other_axes[1]], second_low[other_axes[1]]),
                min(first_high[other_axes[0]], second_high[other_axes[0]]),
                min(first_high[other_axes[1]], second_high[other_axes[1]]),
            )
            expected_area = (rect[2] - rect[0]) * (rect[3] - rect[1])
            if expected_area <= 1e-8:
                continue
            first_area = _mesh_surface_area(
                nodes, first["material"], axis, plane_a, rect, first["bounds"])
            second_area = _mesh_surface_area(
                nodes, second["material"], axis, plane_a, rect, second["bounds"])
            if min(first_area, second_area) >= expected_area * .99:
                return axis, plane_a, expected_area
    return None


def _stage4_support_errors(inventory, groups, chunks, rooms):
    errors = []
    group_map = {group["id"]: group for group in groups}
    members = {group_id: [] for group_id in group_map}
    for item in inventory:
        group_id = item.get("support_group")
        if group_id not in group_map:
            errors.append(f"unregistered support group for {item['room']}/{item['kind']}")
            continue
        if item["room"] != group_map[group_id]["room"] or not item.get("support_role"):
            errors.append(f"invalid support member {group_id}/{item['kind']}")
            continue
        members[group_id].append(item)

    for group_id, group in group_map.items():
        parts = members[group_id]
        if not parts:
            errors.append(f"empty support group {group_id}")
            continue
        room = rooms[group["room"]]
        nodes = chunks[f"floor{room['floor']}"]
        mode = group["support_mode"]
        if mode == "wall_mount":
            if group.get("wall_face") != "room_min_x" or \
                    any(part["support_role"] != "wall_mounted" for part in parts):
                errors.append(f"invalid wall mount declaration {group_id}")
                continue
            wall_x = room["xy"][0] + WALL / 2
            for part in parts:
                low, high = part["bounds"]
                rect = (low[1], low[2], high[1], high[2])
                board_area = _mesh_surface_area(
                    nodes, part["material"], 0, wall_x, rect, part["bounds"])
                wall_area = _mesh_surface_area(
                    nodes, "partition", 0, wall_x, rect)
                expected_area = (high[1] - low[1]) * (high[2] - low[2])
                if abs(low[0] - wall_x) > 1e-5 or \
                        min(board_area, wall_area) < expected_area * .99:
                    errors.append(f"no triangulated wall contact for {group_id}")
            continue
        if mode != "floor_chain":
            errors.append(f"unknown support mode {mode} for {group_id}")
            continue

        floor_z = room["floor"] * 3.2
        floor_nodes = [
            node for node in nodes
            if node["material"] in ("school_floor", "school_tile") and
            node["name"].startswith("finish_") and
            abs(node["bounds"][1][2] - (floor_z + .004)) <= 1e-5
        ]
        roots = set()
        for index, part in enumerate(parts):
            low, high = part["bounds"]
            if abs(low[2] - (floor_z + .004)) > 1e-5:
                continue
            if part["support_role"] not in ("floor_support", "floor_contact"):
                errors.append(f"undeclared floor anchor for {group_id}/{part['kind']}")
                continue
            rect = (low[0], low[1], high[0], high[1])
            expected_area = (high[0] - low[0]) * (high[1] - low[1])
            foot_area = _mesh_surface_area(
                nodes, part["material"], 2, low[2], rect, part["bounds"])
            floor_area = _mesh_surface_area(floor_nodes, None, 2, low[2], rect)
            if expected_area > 0 and \
                    min(foot_area, floor_area) >= expected_area * .99:
                roots.add(index)
        if not roots:
            errors.append(f"no triangulated floor contact for {group_id}")
            continue

        links = {index: set() for index in range(len(parts))}
        for first in range(len(parts)):
            for second in range(first + 1, len(parts)):
                if _mesh_face_contact(parts[first], parts[second], nodes):
                    links[first].add(second)
                    links[second].add(first)
        reached = set(roots)
        pending = list(roots)
        while pending:
            for neighbour in links[pending.pop()]:
                if neighbour not in reached:
                    reached.add(neighbour)
                    pending.append(neighbour)
        if len(reached) != len(parts):
            errors.append(f"disconnected support chain for {group_id}")
    return errors


class SchoolModelingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.building = generate_building(building_type="school")

    # ------------------------------------------------------------------
    # CLI / type / variant guards
    def test_school_is_a_real_separate_building_type_with_frozen_parameters(self):
        b = self.building
        self.assertEqual(b.building_type, "school")
        self.assertEqual((b.w, b.depth, b.h, b.floors, b.profile),
                         (30.0, 15.6, 3.2, 2, "concrete"))
        self.assertEqual((b.core_left, b.core_right, b.left, b.right, b.stair_x),
                         (0.0, 4.5, 1.5, 3.3, 2.4))
        self.assertEqual(b.primary_entry, 0)
        self.assertEqual(b.street_entries, [(13.9, 17.1, 0, 2.45, "door")])
        self.assertEqual(b.rear_parallel, REAR_PARALLEL)
        self.assertEqual(b.structure_validation["status"], "PASS_WITH_APPROVED_ERRATUM")
        self.assertEqual(b.structure_validation["failures"], [])
        self.assertEqual(b.structure_validation["structure_version"],
                         "v1.1+ERRATA-STAIR-01-A")
        self.assertTrue(b.facade_validation["status"] == "PASS")
        self.assertTrue(b.motion_report["clear"])
        # Determinism and no mutation of global truth tables.
        same = generate_building(building_type="school")
        for chunk in ("shell", "floor0", "floor1", "stair0"):
            self.assertEqual(b.chunks[chunk], same.chunks[chunk], chunk)
        self.assertEqual(b.routes, same.routes)
        self.assertEqual(b.facade["records"], same.facade["records"])
        self.assertEqual(len(b.rooms), len(ROOMS))
        self.assertNotIn("market", {r["use"] for r in b.rooms})
        self.assertNotIn("library", {r["use"] for r in b.rooms})

    def test_school_rejects_unimplemented_variants(self):
        with self.assertRaisesRegex(ValueError, "exactly 2 floors"):
            generate_building(building_type="school", floors=3)
        with self.assertRaisesRegex(ValueError, "not implemented for school"):
            generate_building(building_type="school", exhaust="roof-shafts")
        with self.assertRaisesRegex(ValueError, "frozen to the concrete profile"):
            generate_building(building_type="school", profile="masonry")
        with self.assertRaisesRegex(ValueError, "only supported for library-hall"):
            generate_building(building_type="school", library_form="compact")
        with self.assertRaisesRegex(ValueError, "only supported for market-hall"):
            generate_building(building_type="school", market_form="linear")
        with self.assertRaisesRegex(ValueError, "only supported for library-hall"):
            generate_building(building_type="school", library_width=24)
        with self.assertRaisesRegex(ValueError, "at least 30.00"):
            generate_building(building_type="school", lot_width=29.9)
        with self.assertRaisesRegex(ValueError, "at least 30.00"):
            generate_building(building_type="school", lot_width=float("nan"))
        with self.assertRaisesRegex(ValueError, "market trades"):
            generate_building(building_type="school", market_trades=("books",) * 4)

    def test_stage4_furniture_signage_and_school_materials(self):
        b = self.building
        report = b.stage4_report
        self.assertEqual(report["status"], "stage4_interior_and_furniture_modeled")
        self.assertGreater(report["boxes"], 500)
        rooms = {room["id"]: room for room in ROOMS}
        for item in report["inventory"]:
            room = rooms[item["room"]]
            x0, y0, x1, y1 = room["xy"]
            low, high = item["bounds"]
            self.assertGreaterEqual(low[0], x0 - 1e-9, item)
            self.assertLessEqual(high[0], x1 + 1e-9, item)
            self.assertGreaterEqual(low[1], y0 - 1e-9, item)
            self.assertLessEqual(high[1], y1 + 1e-9, item)
            floor_z = room["floor"] * 3.2
            self.assertGreaterEqual(low[2], floor_z - 1e-9, item)
            self.assertLessEqual(high[2], floor_z + 2.2 + 1e-9, item)

        self.assertEqual(
            {item["text"] for item in report["signage"]},
            {"COMMUNITY SCHOOL", "ACTIVITY COURT"})
        self.assertTrue(all(item["glyph_boxes"] > 0 and
                            item["max_projection_m"] <= .055
                            for item in report["signage"]))
        rear_sign = next(item for item in report["signage"] if item["id"] == "SIGN04")
        u0, u1, z0, z1 = rear_sign["panel_bounds"]
        cell_z = rear_sign["letter_height_m"] / 7
        cell_u = cell_z * .88
        gap = cell_z * .18
        advance = 5 * cell_u + gap
        total = len(rear_sign["text"]) * advance - gap
        cursor = (u0 + u1 - total) / 2
        baseline = (z0 + z1 - rear_sign["letter_height_m"]) / 2
        first_a_top_pixel_u = u0 + u1 - (cursor + cell_u + cell_u * .82)
        first_a_top_pixel_z = baseline + 6 * cell_z
        expected_rear_letter = school_faces(b)["rear"].box(
            first_a_top_pixel_u, first_a_top_pixel_u + cell_u * .82,
            first_a_top_pixel_z, first_a_top_pixel_z + cell_z * .82,
            .041, .055, "school_sign_text")
        self.assertIn(expected_rear_letter, b.chunks["shell"])
        h0 = H0_SWING_CLEARANCE_ZONE
        for low, high in (((h0[0], h0[1], h0[4]), (h0[2], h0[3], h0[5])),
                          ((14.40, 14.30, 3.20), (15.61, 15.50, 5.40))):
            for item in report["inventory"]:
                self.assertFalse(_overlap(item["bounds"][0], item["bounds"][1], low, high),
                                 item)

        colors = b.modeling_report["school_material_colors"]
        self.assertEqual(colors["infill"], [0.929412, 0.917647, 0.886275])
        self.assertEqual(colors["shop_joinery"], [0.172549, 0.396078, 0.568627])
        self.assertEqual(colors["school_sign_text"], [0.956863, 0.937255, 0.894118])
        self.assertEqual(b.modeling_report["stage4_interior_status"], report["status"])

    def test_stage4_support_chains_have_exported_triangle_witnesses(self):
        b = self.building
        rooms = {room["id"]: room for room in ROOMS}
        with tempfile.TemporaryDirectory(prefix="k42-school-support-") as tmp:
            out = Path(tmp)
            export_school_package(b, out)
            chunks = {
                name: list(_parse_ogex(out / f"{name}.ogex").values())
                for name in ("floor0", "floor1")
            }
            report = json.loads((out / "model_report.json").read_text(encoding="ascii"))
            interior = report["stage4_interior"]
            inventory = interior["inventory"]
            groups = interior["support_groups"]
            self.assertEqual(
                _stage4_support_errors(inventory, groups, chunks, rooms), [])
            self.assertTrue(any(group["support_mode"] == "wall_mount" for group in groups))
            self.assertTrue(any(group["support_mode"] == "floor_chain" for group in groups))

            lobby_bench = next(group for group in groups if group["kind"] == "lobby_bench")
            broken_inventory = [
                item for item in inventory
                if not (item["support_group"] == lobby_bench["id"] and
                        item["support_role"] == "floor_support")
            ]
            errors = _stage4_support_errors(broken_inventory, groups, chunks, rooms)
            self.assertTrue(any(lobby_bench["id"] in error for error in errors), errors)

    def test_real_cli_accepts_school_type_headless(self):
        with tempfile.TemporaryDirectory(prefix="k42-school-cli-") as tmp:
            out = Path(tmp) / "package"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "generate_city_building.py"),
                 "--building-type", "school", "--out", str(out)],
                cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("school", result.stdout.lower())
            manifest = (out / "building.stream").read_text(encoding="ascii")
            self.assertTrue(manifest.startswith("GEFS_BUILDING 3\n"))
            self.assertIn("building 30.000000 15.600000 3.200000 2\n", manifest)
            self.assertIn("rear_parallel 14.350000 15.600000 19.700000\n", manifest)
            for name in ("shell.ogex", "floor0.ogex", "floor1.ogex", "stair0.ogex",
                         "building.json", "building.visibility", "walks.txt",
                         "model_report.json", "artifact_sha256.json"):
                self.assertTrue((out / name).is_file(), name)

    # ------------------------------------------------------------------
    # Frozen structure, core, stair, columns, openings
    def test_school_structure_matches_frozen_v11(self):
        b = self.building
        report = b.structure_validation
        self.assertEqual(report["status"], "PASS_WITH_APPROVED_ERRATUM", report["failures"])
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["structure_version"], SCHOOL_STRUCTURE_VERSION)
        self.assertEqual(report["floor_area_m2"], 468.0)
        self.assertEqual(report["columns"], 12)
        self.assertEqual(report["exterior_windows"], 32)
        self.assertEqual(report["exterior_doors"], 3)
        self.assertEqual(report["interior_doors"], 11)
        self.assertEqual(report["stair_void"], list(STAIR_VOID))
        self.assertEqual(report["L0_effective_clear"], list(L0_CLEAR))
        self.assertEqual(report["rear_parallel"], list(REAR_PARALLEL))
        # Rooms cover each floor without overlap, with the exact frozen areas.
        for floor in range(2):
            rooms = [r for r in b.rooms if r["floor"] == floor]
            self.assertEqual(len(rooms), 9)
            area = sum((r["xy"][2] - r["xy"][0]) * (r["xy"][3] - r["xy"][1]) for r in rooms)
            self.assertAlmostEqual(area, 468.0, places=6)
        areas = {r["id"]: round((r["xy"][2] - r["xy"][0]) * (r["xy"][3] - r["xy"][1]), 2)
                 for r in b.rooms}
        self.assertEqual(areas["school_core_f0"], 40.95)
        self.assertEqual(areas["school_corridor_f0"], 61.20)
        self.assertEqual(areas["school_hall_f0"], 113.90)
        self.assertEqual(areas["school_library_f1"], 113.90)
        self.assertEqual(areas["school_toilets_f0"], 29.25)
        self.assertEqual(areas["school_admin_f0"], 22.75)
        self.assertEqual(areas["school_quiet_f1"], 32.50)
        self.assertEqual(areas["school_staff_f1"], 22.75)
        self.assertEqual(areas["school_classroom_c1"], 55.25)
        self.assertEqual(areas["school_classroom_c3"], 56.95)

        # Slabs: F0 full, F1 cut at the stair void, roof full 6.22..6.50.
        f0_area = sum((p.high[0] - p.low[0]) * (p.high[1] - p.low[1]) for p in b.deck_panels[0])
        f1_area = sum((p.high[0] - p.low[0]) * (p.high[1] - p.low[1]) for p in b.deck_panels[1])
        self.assertAlmostEqual(f0_area, 468.0, places=6)
        self.assertAlmostEqual(f1_area, 468.0 - 1.8 * 5.6, places=6)
        self.assertTrue(all(abs(p.low[2] - 2.92) < 1e-9 and abs(p.high[2] - 3.20) < 1e-9
                            for p in b.deck_panels[1]))
        roofs = [box for box in b.chunks["shell"] if box.material == "roof"]
        self.assertEqual(len(roofs), 1)
        self.assertTrue(all(abs(a - c) < 1e-9 for a, c in
                            zip((*roofs[0].low, *roofs[0].high),
                                (0.0, 0.0, 6.22, 30.0, 15.6, 6.50))))
        aprons = [box for box in b.chunks["shell"] if box.material == "walkway"
                  and box.high[1] <= 1e-9]
        self.assertTrue(any(box.low == (-2.0, -3.0, -0.20) and box.high == (32.0, 0.0, 0.0)
                            for box in aprons))

        # 12 columns at the frozen grid, 0.32 square, full storey height.
        for floor in range(2):
            z = floor * 3.2
            columns = [box for box in b.chunks[f"floor{floor}"]
                       if abs(box.high[0] - box.low[0] - .32) < 1e-9 and
                       abs(box.high[1] - box.low[1] - .32) < 1e-9 and
                       abs(box.high[2] - box.low[2] - 3.2) < 1e-9 and
                       abs(box.low[2] - z) < 1e-9]
            self.assertEqual(len(columns), 6)
            positions = {(round((box.low[0] + box.high[0]) / 2, 3),
                          round((box.low[1] + box.high[1]) / 2, 3)) for box in columns}
            self.assertEqual(positions, {(x, y) for x in COLUMN_X for y in COLUMN_Y})

        # L0 has no wall between x13..18 on y=6.5; visible column at (13,6.5).
        self.assertFalse(any(wall["owner"] == "floor0" and wall["axis"] == "x" and
                             abs(wall["line"] - 6.5) < 1e-9 and
                             min(wall["span"][1], 18.0) - max(wall["span"][0], 13.0) > 1e-7
                             for wall in b.walls))
        col13 = [box for box in b.chunks["floor0"]
                 if box.low == (12.84, 6.34, 0.0) and box.high == (13.16, 6.66, 3.2)]
        self.assertEqual(len(col13), 1)
        self.assertAlmostEqual(L0_CLEAR[1] - L0_CLEAR[0], 4.74)

        # Static openings P-hall/P-lib exist as unglazed wall openings with no leaf.
        for opening in STATIC_OPENINGS:
            level = opening["floor"]
            wall = next(w for w in b.walls if w["id"] == f"corridor_south{level}")
            self.assertIn((15.8, 18.2, 0.0, 2.4, "opening"), wall["openings"])
            self.assertFalse(any(box.low[0] < 18.2 and box.high[0] > 15.8 and
                                 box.low[1] > 8.7 and box.high[1] < 9.1 and
                                 box.high[2] > b.h * level + 2.4
                                 for box in b.chunks[f"floor{level}"]
                                 if box.material == "glass"))
            self.assertFalse(any(leaf.interaction_id.startswith("school_door_P")
                                 for leaf in b.leaves))
        self.assertEqual(len([o for o in OPENINGS if o["kind"] in ("window", "window_high")]), 32)
        self.assertEqual(len([o for o in OPENINGS if o["kind"] == "door"]), 3)
        self.assertEqual(len(INTERIOR_DOORS), 11)

    def test_main_stair_core_is_independent_and_has_f1_void(self):
        b = self.building
        steps = [box for box in b.chunks["stair0"] if box.material == "concrete"]
        self.assertEqual(len(steps), 18)
        for box in steps:
            self.assertAlmostEqual(box.low[0], 1.5, places=9)
            self.assertAlmostEqual(box.high[0], 3.3, places=9)
        self.assertAlmostEqual(min(b.low[1] for b in steps), 8.0, places=9)
        self.assertAlmostEqual(max(b.high[1] for b in steps), 13.6, places=6)
        self.assertAlmostEqual(max(b.high[2] for b in steps), 3.2, places=6)
        rise = 3.2 / 18
        going = 5.6 / 18
        self.assertTrue(all(abs((box.high[2]) - (i + 1) * rise) < 1e-9
                            for i, box in enumerate(steps)))
        steel = [box for box in b.chunks["stair0"] if box.material == "steel"]
        self.assertTrue(steel)
        self.assertTrue(all(STAIR_HANDRAIL_REF_X[0] - 1e-9 <= box.low[0] <=
                            box.high[0] <= STAIR_HANDRAIL_REF_X[1] + 1e-9 for box in steel))
        # Erratum STAIR-FREEZE-01-A: stair screen wall axis x=1.40 on both floors.
        for level in range(2):
            screen = next(w for w in b.walls if w["id"] == f"stair_screen{level}")
            self.assertEqual((screen["axis"], screen["line"], screen["span"]),
                             ("y", 1.40, (8.0, 13.6)))
        stair = b.stairs[0]
        self.assertEqual(stair["id"], "stair0")
        self.assertEqual((stair["steps"], round(stair["width_m"], 6)), (18, 1.8))
        self.assertAlmostEqual(stair["rise_m"], 3.2 / 18)
        self.assertAlmostEqual(stair["going_m"], 5.6 / 18)
        self.assertEqual(stair["screen_wall_x"], 1.40)
        self.assertEqual(stair["handrail_x"], list(STAIR_HANDRAIL_REF_X))
        # F1 slab does not cover the void; west/east core strips remain supported.
        self.assertFalse(any(p.low[0] < 2.4 < p.high[0] and p.low[1] < 10.0 < p.high[1]
                             for p in b.deck_panels[1]))
        for point in ((1.0, 10.0), (4.0, 10.0), (1.0, 14.0), (4.0, 14.0)):
            self.assertTrue(any(p.low[0] < point[0] < p.high[0] and
                                p.low[1] < point[1] < p.high[1]
                                for p in b.deck_panels[1]), point)

    def test_stair_erratum_option_a_applied_with_record_and_geometry(self):
        b = self.building
        sv = b.structure_validation
        self.assertEqual(sv["status"], "PASS_WITH_APPROVED_ERRATUM")
        self.assertEqual(sv["failures"], [])
        self.assertEqual(sv["open_freeze_issues"], [])
        self.assertEqual(sv["structure_version"], SCHOOL_STRUCTURE_VERSION)
        self.assertEqual(sv["structure_version"], "v1.1+ERRATA-STAIR-01-A")
        record = sv["structure_change_record"]
        self.assertEqual(record["id"], "STAIR-FREEZE-01-A")
        self.assertEqual(record["status"], "applied_approved_prototype_structure_erratum")
        self.assertIn("aa78bd10-86ca-4b0c-b6b2-ccd8e2d0409c", record["approval"])
        self.assertTrue(record["not_identical_to_v1_1"])
        self.assertEqual(record["old_v1_1"]["screen_wall_axis_x"], 1.50)
        self.assertEqual(record["old_v1_1"]["screen_wall_solid_x"], [1.40, 1.60])
        self.assertEqual(record["old_v1_1"]["handrail_x"], list(STAIR_HANDRAIL_V1_1_X))
        self.assertEqual(record["old_v1_1"]["handrail_post_x"], list(STAIR_POST_V1_1_X))
        self.assertEqual(record["old_v1_1"]["wall_step_overlap_m"], 0.10)
        self.assertEqual(record["new_erratum"]["screen_wall_axis_x"], 1.40)
        self.assertEqual(record["new_erratum"]["screen_wall_solid_x"], [1.30, 1.50])
        self.assertEqual(record["new_erratum"]["handrail_x"], [3.30, 3.35])
        self.assertEqual(record["new_erratum"]["handrail_inner_face_x"], 3.30)
        self.assertEqual(record["new_erratum"]["handrail_center_x"],
                         STAIR_HANDRAIL_CENTER_X)
        self.assertAlmostEqual(record["new_erratum"]["east_strip_nominal_clear_m"],
                               1.05, places=6)
        self.assertAlmostEqual(record["new_erratum"]["east_strip_column_local_clear_m"],
                               0.99, places=6)
        self.assertAlmostEqual(record["new_erratum"]["east_strip_min_clear_m"],
                               0.99, places=6)
        self.assertEqual(record["unchanged_frozen"]["steps_x"], [1.50, 3.30])
        self.assertEqual(record["unchanged_frozen"]["stair_void"], [1.5, 8.0, 3.3, 13.6])
        self.assertTrue(record["downstream_checks"])
        audit = sv["stair_freeze_audit"]
        self.assertEqual(audit["erratum_id"], "STAIR-FREEZE-01-A")
        self.assertEqual(audit["status"], "applied_approved_prototype_structure_erratum")
        measured = audit["measured"]
        expected_measured = {
            "wall_step_overlap_m": 0.0,
            "wall_step_touch_gap_m": 0.0,
            "wall_face_to_step_edge_m": 1.80,
            "wall_face_to_handrail_inner_m": 1.80,
            "handrail_intrusion_into_steps_m": 0.0,
            "step_edge_to_handrail_inner_m": 0.0,
            "handrail_outer_beyond_step_edge_m": 0.05,
            "nominal_minus_wall_only_m": 0.0,
            "nominal_minus_clear_to_handrail_m": 0.0,
            "west_passage_clear_m": 1.20,
            "east_strip_nominal_clear_m": 1.05,
            "east_strip_column_local_clear_m": 0.99,
            "east_strip_min_clear_m": 0.99,
            "east_strip_clear_m": 0.99,
        }
        for key, value in expected_measured.items():
            self.assertAlmostEqual(measured[key], value, places=6, msg=key)
        authored = audit["authored_geometry"]
        self.assertEqual(authored["screen_wall_axis_x"], STAIR_SCREEN_AXIS_X)
        self.assertEqual(authored["screen_wall_thickness_m"], STAIR_SCREEN_THICKNESS)
        self.assertEqual(authored["screen_wall_boxes_per_floor"], 1)
        self.assertEqual(authored["wall_solid_x"], list(STAIR_WALL_SOLID_X))
        self.assertEqual(authored["step_x"], list(STAIR_STEP_X))
        self.assertEqual(authored["handrail_reference_x"], list(STAIR_HANDRAIL_REF_X))
        self.assertEqual(authored["handrail_x"], list(STAIR_HANDRAIL_REF_X))
        self.assertEqual(authored["handrail_post_x"], [3.30, 3.35])
        self.assertEqual(authored["nominal_brief_net_width_m"], STAIR_NET_WIDTH)
        self.assertEqual(authored["handrail_boxes"], 82)
        self.assertEqual(authored["handrail_posts"], 80)
        self.assertEqual(authored["stair_void"], list(STAIR_VOID))
        # Regression recomputes overlap/clear width directly from authored chunks.
        wall_boxes = [box for chunk in ("floor0", "floor1")
                      for box in b.structural_chunks[chunk]
                      if box.low[0] >= 1.0 and box.high[0] <= 2.0 and
                      box.low[1] >= 8.0 - 1e-9 and box.high[1] <= 13.6 + 1e-9 and
                      box.high[2] - box.low[2] > 3.0]
        steps = [box for box in b.structural_chunks["stair0"]
                 if box.material == "concrete"]
        self.assertEqual(len(wall_boxes), 2)
        wall_low = min(box.low[0] for box in wall_boxes)
        wall_high = max(box.high[0] for box in wall_boxes)
        step_low = min(box.low[0] for box in steps)
        step_high = max(box.high[0] for box in steps)
        overlap = max(0.0, min(wall_high, step_high) - max(wall_low, step_low))
        self.assertAlmostEqual(overlap, 0.0, places=9)
        self.assertAlmostEqual(wall_low, 1.30, places=9)
        self.assertAlmostEqual(wall_high, 1.50, places=9)
        self.assertAlmostEqual(step_low, 1.50, places=9)
        self.assertAlmostEqual(step_high, 3.30, places=9)
        self.assertAlmostEqual(step_high - wall_high, 1.80, places=9)
        for level in range(2):
            screen = next(w for w in b.walls if w["id"] == f"stair_screen{level}")
            self.assertEqual((screen["axis"], screen["line"], screen["span"],
                              screen["thickness"]), ("y", 1.40, (8.0, 13.6), 0.2))
        self.assertTrue(all(abs(box.low[0] - 1.50) < 1e-9 and
                            abs(box.high[0] - 3.30) < 1e-9 for box in steps))
        steel_x_low = [box.low[0] for chunk in ("stair0", "floor1")
                       for box in b.structural_chunks[chunk]
                       if box.material == "steel" and 2.9 <= box.low[0] <= 3.6 and
                       8.0 - 1e-9 <= box.low[1] and box.high[1] <= 13.6 + 1e-9]
        steel_x_high = [box.high[0] for chunk in ("stair0", "floor1")
                        for box in b.structural_chunks[chunk]
                        if box.material == "steel" and 2.9 <= box.low[0] <= 3.6 and
                        8.0 - 1e-9 <= box.low[1] and box.high[1] <= 13.6 + 1e-9]
        self.assertAlmostEqual(min(steel_x_low), 3.30, places=9)
        self.assertAlmostEqual(max(steel_x_high), 3.35, places=9)
        self.assertAlmostEqual(min(steel_x_low) - wall_high, 1.80, places=9)
        # Column pinch regression: measure generated x=4.5 column boxes against
        # generated handrail boxes; only the y=8.9 columns actually share y/z.
        column_boxes = [box for chunk in ("floor0", "floor1")
                        for box in b.structural_chunks[chunk]
                        if box.material == "concrete" and
                        abs(box.low[0] - 4.34) < 1e-9 and
                        abs(box.high[0] - 4.66) < 1e-9 and
                        abs((box.high[1] - box.low[1]) - .32) < 1e-9 and
                        abs((box.high[2] - box.low[2]) - b.h) < 1e-9]
        self.assertEqual(len(column_boxes), 4)
        handrail_boxes = [box for chunk in ("stair0", "floor1")
                          for box in b.structural_chunks[chunk]
                          if box.material == "steel" and
                          3.29 <= box.low[0] and box.high[0] <= 3.36 and
                          8.0 - 1e-9 <= box.low[1] and box.high[1] <= 13.6 + 1e-9]
        rail_outer = max(box.high[0] for box in handrail_boxes)
        self.assertAlmostEqual(rail_outer, 3.35, places=9)
        col_checks = audit["east_strip_column_checks"]
        self.assertEqual(len(col_checks), 4)
        self.assertEqual(len([c for c in col_checks if c["yz_intersects_handrail"]]), 2)
        for col in column_boxes:
            yz = any(
                min(col.high[1], rail.high[1]) - max(col.low[1], rail.low[1]) > 1e-9 and
                min(col.high[2], rail.high[2]) - max(col.low[2], rail.low[2]) > 1e-9
                for rail in handrail_boxes)
            is_y89 = abs(col.low[1] - 8.74) < 1e-9
            self.assertEqual(yz, is_y89, (col.low, col.high))
            if is_y89:
                self.assertAlmostEqual(col.low[0] - rail_outer, 0.99, places=6)
                y_overlap = max(min(col.high[1], rail.high[1]) -
                                max(col.low[1], rail.low[1]) for rail in handrail_boxes)
                self.assertAlmostEqual(y_overlap, 0.32, places=6)
            else:
                self.assertAlmostEqual(max(col.low[1] - 13.6, 8.0 - col.high[1]),
                                       1.34, places=6)
        # Formal stage-3 status, nominal-only flags and deferred visual acceptance.
        visual = sv["concept_art_visual_consistency"]
        self.assertEqual(record["visual_review_required"], True)
        self.assertFalse(record["exploration_only"])
        self.assertTrue(record["nominal_geometric_only"])
        self.assertFalse(record["code_compliance_claimed"])
        self.assertEqual(visual, record["concept_art_visual_consistency"])
        self.assertEqual(visual["status"],
                         "interior_components_reserved_for_stage4_5_strict_acceptance")
        self.assertTrue(visual["strict_acceptance_out_of_scope_stage3"])
        self.assertEqual(visual["affected_opening"], "RP-SW1")
        self.assertEqual(visual["floor"], 1)
        self.assertEqual(visual["u_span"], [1.35, 3.15])
        self.assertEqual(visual["z_span"], [1.40, 2.40])
        self.assertEqual(visual["target_room"], "school_core_f1")
        self.assertFalse(b.modeling_report["exploration_only"])
        self.assertEqual(b.modeling_report["stage3_modeling_status"],
                         "formal_stage3_modeling_complete_with_documented_limitations")
        self.assertIn("direction_approved_stage2_owner_decision",
                      b.modeling_report["concept_art_gate"])
        decision = b.modeling_report["concept_art_direction_decision"]
        self.assertEqual(decision["sha256"],
                         "bd4af6e23c5821d3dc599bd6741b699fb276449d32a2f0b3ef3b2c452e087dac")
        self.assertEqual(decision["reviewer"],
                         "aa78bd10-86ca-4b0c-b6b2-ccd8e2d0409c")
        freeze = b.modeling_report["input_freeze"]
        self.assertEqual(freeze["structure_brief"]["sha256"],
                         "58ad925a216605aa4715cec07a704cf3e0d206d563c9bb2682d612da629b6e51")
        self.assertEqual(freeze["facade_spec"]["sha256"],
                         "6dddc205304d04d9e300fb1c13c8ffd31abf34d21c2bb5897142aaa473c1fea8")
        self.assertEqual(b.modeling_report["school_structure_version"],
                         "v1.1+ERRATA-STAIR-01-A")
        self.assertEqual(b.modeling_report["structure_change_record"], record)
        self.assertEqual(b.modeling_report["concept_art_visual_consistency"], visual)
        self.assertTrue(sv["nominal_geometric_only"])
        self.assertFalse(sv["code_compliance_claimed"])
        self.assertTrue(audit["nominal_geometric_only"])
        self.assertFalse(audit["code_compliance_claimed"])
        self.assertTrue(audit["measured"]["nominal_geometric_only"])
        self.assertFalse(audit["measured"]["code_compliance_claimed"])
        self.assertIn("NOT a compliance", audit["measured"]
                      ["east_strip_column_local_note"])
        self.assertTrue(b.modeling_report["nominal_geometric_only"])
        self.assertFalse(b.modeling_report["code_compliance_claimed"])
        self.assertFalse(sv["beams_modeled"])
        self.assertIn("not modeled", sv["beams_note"])
        self.assertEqual(sv["exterior_opening_counts"],
                         {"front": {"windows": 13, "doors": 1},
                          "left": {"windows": 2, "doors": 0},
                          "right": {"windows": 6, "doors": 0},
                          "rear": {"windows": 11, "doors": 2}})
        self.assertEqual(sv["right_elevation_windows"], 6)
        limitations = " ".join(sv["limitations"])
        unverified = " ".join(b.modeling_report["unverified"])
        self.assertIn("STAIR-FREEZE-01-A", limitations)
        self.assertIn("not identical to v1.1", limitations)
        self.assertIn("RP-SW1", limitations)
        self.assertIn("NOT a compliance", limitations)
        self.assertIn("stage 4/5", limitations)
        self.assertIn("real-world structural, fire or accessibility", limitations)
        self.assertIn("STAIR-FREEZE-01-A", unverified)
        self.assertIn("RP-SW1", unverified)
        self.assertIn("nominal 1 mm", unverified)
        self.assertIn("NOT a compliance", unverified)
        self.assertIn("not modeled", unverified)
        self.assertIn("final_visual_acceptance_deferred", b.modeling_report["concept_art_gate"])

    def test_stair_f1_void_post_anchorage_and_both_side_routes(self):
        b = self.building
        # F1 slab void stays exactly (1.5, 8.0, 3.3, 13.6), z=2.92..3.20.
        self.assertEqual(STAIR_VOID, (1.5, 8.0, 3.3, 13.6))
        panels = b.deck_panels[1]
        self.assertTrue(panels)
        self.assertTrue(all(abs(p.low[2] - 2.92) < 1e-9 and abs(p.high[2] - 3.20) < 1e-9
                            for p in panels))
        area = sum((p.high[0] - p.low[0]) * (p.high[1] - p.low[1]) for p in panels)
        self.assertAlmostEqual(area, 30.0 * 15.6 - 1.8 * 5.6, places=6)
        for p in panels:
            overlap_x = min(p.high[0], 3.3) - max(p.low[0], 1.5)
            overlap_y = min(p.high[1], 13.6) - max(p.low[1], 8.0)
            self.assertFalse(overlap_x > 1e-7 and overlap_y > 1e-7, p)
        for point in ((1.4, 10.0), (3.4, 10.0), (2.4, 7.9), (2.4, 13.7)):
            self.assertTrue(any(p.low[0] < point[0] < p.high[0] and
                                p.low[1] < point[1] < p.high[1]
                                for p in panels), point)
        self.assertFalse(any(p.low[0] < 2.4 < p.high[0] and p.low[1] < 10.0 < p.high[1]
                             for p in panels))
        f0_area = sum((p.high[0] - p.low[0]) * (p.high[1] - p.low[1])
                      for p in b.deck_panels[0])
        self.assertAlmostEqual(f0_area, 30.0 * 15.6, places=6)
        # Handrail posts stay in approved footprint x=3.30..3.35 and are anchored:
        # F1 posts sit on east F1 slab panels; stair posts contact a step side face.
        steps = [box for box in b.structural_chunks["stair0"]
                 if box.material == "concrete"]
        upper_posts = [box for box in b.structural_chunks["floor1"]
                       if box.material == "steel" and
                       3.29 <= box.low[0] and box.high[0] <= 3.36 and
                       8.0 - 1e-9 <= box.low[1] and box.high[1] <= 13.6 + 1e-9 and
                       box.high[2] - box.low[2] > .5]
        stair_posts = [box for box in b.structural_chunks["stair0"]
                       if box.material == "steel" and
                       3.29 <= box.low[0] and box.high[0] <= 3.36 and
                       8.0 - 1e-9 <= box.low[1] and box.high[1] <= 13.6 + 1e-9 and
                       box.high[2] - box.low[2] > .5]
        self.assertEqual(len(upper_posts), 40)
        self.assertEqual(len(stair_posts), 40)
        for post in upper_posts + stair_posts:
            self.assertAlmostEqual(post.low[0], 3.30, places=9)
            self.assertAlmostEqual(post.high[0], 3.35, places=9)
        for post in upper_posts:
            self.assertAlmostEqual(post.low[2], b.h, places=9)
            anchored = any(
                min(post.high[0], p.high[0]) - max(post.low[0], p.low[0]) > 1e-7 and
                min(post.high[1], p.high[1]) - max(post.low[1], p.low[1]) > 1e-7 and
                abs(post.low[2] - p.high[2]) < 1e-9
                for p in panels)
            self.assertTrue(anchored, post.low)
        for post in stair_posts:
            anchored = any(
                abs(post.low[0] - step.high[0]) < 1e-9 and
                min(post.high[1], step.high[1]) - max(post.low[1], step.low[1]) > 1e-7 and
                min(post.high[2], step.high[2]) - max(post.low[2], step.low[2]) > 1e-7
                for step in steps)
            self.assertTrue(anchored, post.low)
        # Both west-passage and east-strip routes exist and stay clear of the
        # relocated wall/handrail; the global route test checks supported/capsule.
        routes = dict(b.routes)
        self.assertIn("school_stair_to_f1", routes)
        self.assertIn("school_stair_east_strip_to_f1", routes)
        west = routes["school_stair_to_f1"]
        east = routes["school_stair_east_strip_to_f1"]
        for point in ((1.0, 14.25, b.h), (1.0, 7.5, b.h)):
            self.assertIn(point, west)
        for point in ((3.9, 14.25, b.h), (3.9, 8.5, b.h), (3.9, 7.7, b.h)):
            self.assertIn(point, east)
        audit = b.structure_validation["stair_freeze_audit"]
        measured = audit["measured"]
        self.assertGreater(measured["west_passage_clear_m"], 2 * .11)
        self.assertAlmostEqual(measured["east_strip_nominal_clear_m"], 1.05)
        self.assertAlmostEqual(measured["east_strip_column_local_clear_m"], 0.99)
        self.assertAlmostEqual(measured["east_strip_min_clear_m"], 0.99)
        self.assertAlmostEqual(measured["east_strip_clear_m"], 0.99)
        self.assertGreater(measured["east_strip_min_clear_m"], 2 * .11)
        self.assertAlmostEqual(1.30 - 1.0, 0.30, places=9)
        self.assertAlmostEqual(3.9 - 3.35, 0.55, places=9)
        self.assertAlmostEqual(4.40 - 3.9, 0.50, places=9)
        adjacent = [c for c in audit["east_strip_column_checks"]
                    if c["yz_intersects_handrail"]]
        self.assertEqual(len(adjacent), 2)
        for column in adjacent:
            self.assertAlmostEqual(column["west_face_x"] - 3.9, 0.44, places=6)
            self.assertAlmostEqual(column["west_face_x"] - 3.35, 0.99, places=6)

    def test_connections_model_street_d0_lobby_l0_corridor_chain(self):
        b = self.building
        rooms = {room["id"]: room for room in b.rooms}
        self.assertEqual(rooms["school_corridor_f0"]["connects"], "school_lobby_f0")
        self.assertNotEqual(rooms["school_corridor_f0"]["connects"], "street")
        self.assertEqual(rooms["school_lobby_f0"]["connects"],
                         "street/school_corridor_f0")
        edges = b.connection_edges
        self.assertTrue(edges)
        self.assertEqual(len(edges), 20)

        def find(source, target):
            return [edge for edge in edges
                    if edge["source"] == source and edge["target"] == target]

        d0 = find("street", "school_lobby_f0")
        self.assertEqual(len(d0), 1)
        self.assertEqual((d0[0]["kind"], d0[0]["via"], d0[0]["floor"]),
                         ("entry", "D0", 0))
        l0 = find("school_lobby_f0", "school_corridor_f0")
        self.assertEqual(len(l0), 1)
        self.assertEqual((l0[0]["kind"], l0[0]["via"], l0[0]["floor"]),
                         ("open_unwalled_segment", "L0", 0))
        self.assertTrue(d0[0]["bidirectional"])
        self.assertTrue(l0[0]["bidirectional"])
        self.assertFalse(find("street", "school_corridor_f0"))
        self.assertFalse(find("school_corridor_f0", "street"))
        # Explicit street -> D0 -> lobby -> L0 -> corridor chain exists, and the
        # bidirectional connection graph reaches all key spaces from the street.
        reachable = {"street"}
        changed = True
        while changed:
            changed = False
            for edge in edges:
                source, target = edge["source"], edge["target"]
                if edge["bidirectional"]:
                    if target in reachable and source not in reachable:
                        reachable.add(source)
                        changed = True
                if source in reachable and target not in reachable:
                    reachable.add(target)
                    changed = True
        self.assertIn("school_lobby_f0", reachable)
        self.assertIn("school_corridor_f0", reachable)
        self.assertIn("school_hall_f0", reachable)
        self.assertIn("school_library_f1", reachable)
        self.assertIn("school_core_f1", reachable)
        self.assertIn("rear_field", reachable)
        self.assertIn("rear_platform", reachable)
        self.assertEqual(len(reachable), 21)
        h0 = find("school_hall_f0", "rear_field")
        self.assertEqual((len(h0), h0[0]["via"], h0[0]["kind"]),
                         (1, "H0", "exterior_door"))
        self.assertEqual(h0[0]["site_support"], "unmodeled_beyond_bounded_pad")
        e1 = find("school_library_f1", "rear_platform")
        self.assertEqual((len(e1), e1[0]["via"], e1[0]["kind"]),
                         (1, "E1", "exterior_door"))
        for edge in edges:
            self.assertTrue(edge["source"] and edge["target"] and edge["kind"] and
                            edge["via"], edge)
        # Every interior door/static opening is represented by a connection edge.
        for spec in INTERIOR_DOORS:
            source, target = spec["connects"]
            matches = [edge for edge in edges if edge["via"] == spec["id"]]
            self.assertEqual(len(matches), 1, spec["id"])
            self.assertEqual((matches[0]["source"], matches[0]["target"],
                              matches[0]["kind"], matches[0]["floor"]),
                             (source, target, "door", spec["floor"]))
        for spec in STATIC_OPENINGS:
            source, target = spec["connects"]
            match = next(edge for edge in edges if edge["via"] == spec["id"])
            self.assertEqual((match["source"], match["target"], match["kind"]),
                             (source, target, "static_opening"))

    def test_h0_inward_swing_zone_and_through_door_route_to_rear_edge(self):
        b = self.building
        sv = b.structure_validation
        self.assertEqual(sv["h0_swing_clearance_zone"],
                         list(H0_SWING_CLEARANCE_ZONE))
        self.assertIn("inward", sv["h0_swing_assumption"])
        self.assertIn("school_hall_f0", sv["h0_swing_assumption"])
        self.assertEqual(tuple(H0_SWING_CLEARANCE_ZONE[:4]), H0_CLEARANCE_ZONE)
        self.assertEqual(b.modeling_report["structure_validation"]
                         ["h0_swing_clearance_zone"],
                         list(H0_SWING_CLEARANCE_ZONE))
        self.assertEqual(b.motion_report["h0"]["clearance_zone_xy"],
                         list(H0_CLEARANCE_ZONE))
        self.assertTrue(b.motion_report["h0"]["sweeps_inside_zone"])
        zone_low = H0_SWING_CLEARANCE_ZONE[:3]
        zone_high = H0_SWING_CLEARANCE_ZONE[3:]
        for chunk, boxes in b.structural_chunks.items():
            for box in boxes:
                self.assertFalse(_overlap(box.low, box.high, zone_low, zone_high),
                                 f"{chunk}:{box.low}")
        for record in b.facade["records"]:
            self.assertFalse(_overlap(record["box"]["low"], record["box"]["high"],
                                      zone_low, zone_high), record["group"])
        routes = dict(b.routes)
        self.assertIn("school_hall_h0_through", routes)
        through = routes["school_hall_h0_through"]
        self.assertEqual(through[-1], (25.2, 16.8, 0.0))
        self.assertIn((25.2, 15.35, 0.0), through)
        self.assertIn((15.5, 7.7, 0.0), through)
        self.assertIn((17.0, 11.5, 0.0), through)
        # Geometric capsule clearance through the H0 doorway from y=15.2 to y=16.8
        # against structure, facade records and opened door leaves.
        obstacles = [box for boxes in b.structural_chunks.values() for box in boxes]
        obstacles.extend(Box(r["box"]["low"], r["box"]["high"], r["material"])
                         for r in b.facade["records"])
        obstacles.extend(_opened_leaf_boxes(b))
        radius, head, base = .11, 1.69, .04
        start, end = (25.2, 15.2, 0.0), (25.2, 16.8, 0.0)
        steps = int(math.ceil((end[1] - start[1]) / .05))
        for s in range(steps + 1):
            y = start[1] + (end[1] - start[1]) * s / steps
            for box in obstacles:
                if box.high[2] <= base + 1e-6 or box.low[2] >= head - 1e-6:
                    continue
                distance = _box_distance2d((start[0], y), box.low, box.high)
                self.assertGreater(distance, radius - 1e-6,
                                   f"H0 through capsule hits {box.low} at y={y}")
        self.assertIn("rear-field support", " ".join(sv["limitations"]))
        self.assertIn("unmodeled site blocker", " ".join(sv["limitations"]))

    def test_rear_escape_stair_is_split_bounded_and_aligned_with_e1(self):
        b = self.building
        structural_shell = b.structural_chunks["shell"]
        pad = [box for box in structural_shell
               if (box.low, box.high) == ((14.35, 15.60, -0.20), (19.70, 18.70, 0.0))]
        self.assertEqual(len(pad), 1)
        self.assertAlmostEqual(b.escape[0]["pad_area_m2"], 16.585, places=3)
        self.assertEqual(tuple(b.escape[0]["pad"]), REAR_PAD)
        # No full-width rear board anything near the old 30 x 4.65 m walkway.
        self.assertFalse(any(box.low[0] <= 1e-6 and box.high[0] >= 30.0 - 1e-6 and
                             box.low[1] <= 15.6 + 1e-6 and box.high[1] >= 18.7 - 1e-6
                             for box in structural_shell))
        # Every exterior stair/pad component stays inside the frozen projection.
        for box in structural_shell:
            if box.low[1] >= 15.60 - 1e-9 and box.high[1] > 15.70 + 1e-9:
                self.assertGreaterEqual(box.low[0], 14.35 - 1e-9, box.low)
                self.assertLessEqual(box.high[0], 19.70 + 1e-9, box.high)
                self.assertLessEqual(box.high[1], 18.70 + 1e-9, box.high)
        # Reference upper platform and guards.
        def has_box(low, high, tol=1e-9):
            return any(all(abs(a - c) <= tol and abs(bb - d) <= tol
                           for a, c, bb, d in zip(box.low, low, box.high, high))
                       for box in structural_shell)
        self.assertTrue(has_box((14.35, 15.60, 3.10), (15.60, 18.70, 3.20)))
        self.assertTrue(has_box((18.40, 15.60, 1.50), (19.70, 18.70, 1.60)))
        self.assertTrue(has_box((14.35, 15.60, 4.22), (14.41, 18.70, 4.28)))
        self.assertTrue(has_box((14.35, 18.64, 4.22), (15.60, 18.70, 4.28)))
        self.assertTrue(has_box((15.54, 17.15, 4.22), (15.60, 18.70, 4.28)))
        self.assertAlmostEqual(14.505 - 14.41, .095, places=9)
        self.assertAlmostEqual(15.60 - 15.505, .095, places=9)
        self.assertAlmostEqual(15.60 - 14.41, 1.19, places=9)
        self.assertGreater(REAR_PARALLEL[0], 0)
        self.assertLess(REAR_PARALLEL[0], REAR_PARALLEL[1])
        self.assertLess(REAR_PARALLEL[1], REAR_PARALLEL[2])
        self.assertLess(REAR_PARALLEL[2], 30.0)
        # Escape route link points stay on the platform/flights/pad and discharge at rear edge.
        points = b.escape[0]["points"]
        self.assertEqual(points[0], (15.005, 15.45, 3.2))
        self.assertEqual(points[-1], (15.0, 18.65, 0.0))
        for x, y, z in points:
            self.assertTrue(14.35 - 1e-6 <= x <= 19.70 + 1e-6)
            self.assertTrue(15.45 - 1e-6 <= y <= 18.70 + 1e-6)
            self.assertTrue(-1e-6 <= z <= 3.2 + 1e-6)

    # ------------------------------------------------------------------
    # Facade S-01 r2 exact frozen 581 records + static checks
    def test_facade_matches_frozen_581_record_spec(self):
        b = self.building
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        spec = golden["records"]
        gen = b.facade["records"]
        self.assertEqual(golden["source_sha256"],
                         "6dddc205304d04d9e300fb1c13c8ffd31abf34d21c2bb5897142aaa473c1fea8")
        self.assertEqual(len(spec), 581)
        self.assertEqual(len(gen), 581)
        self.assertEqual(b.facade["system"], "S-01 Chalk Court")
        self.assertEqual(list(gen[0].keys()), list(spec[0].keys()))
        mismatches = []
        for index, (g, s) in enumerate(zip(gen, spec)):
            for key in ("id", "group", "kind", "token", "material", "label", "face",
                        "floor", "notes", "modeled"):
                if g[key] != s[key]:
                    mismatches.append((index, key, g[key], s[key]))
            for key in ("u", "z", "s"):
                if not all(abs(a - c) <= 1e-6 for a, c in zip(g[key], s[key])):
                    mismatches.append((index, key, g[key], s[key]))
            if abs(g["projection"] - s["projection"]) > 1e-6:
                mismatches.append((index, "projection", g["projection"], s["projection"]))
            for key in ("low", "high"):
                if not all(abs(a - c) <= 1e-6
                           for a, c in zip(g["box"][key], s["box"][key])):
                    mismatches.append((index, f"box.{key}", g["box"][key], s["box"][key]))
            if len(mismatches) > 10:
                break
        self.assertEqual(mismatches, [])
        self.assertEqual(b.facade_validation["status"], "PASS", b.facade_validation["failures"])
        summary = b.facade_summary
        self.assertEqual(summary["boxes_by_face"],
                         {"front": 219, "left": 62, "right": 96, "rear": 204})
        self.assertEqual(summary["boxes_by_token"],
                         {"sch_blue": 270, "sch_cornice": 5, "sch_panel": 2, "sch_plaque": 2,
                          "sch_plinth": 7, "sch_render": 106, "sch_sign_panel": 2,
                          "sch_stone": 167, "sch_timber": 20})
        self.assertAlmostEqual(summary["max_applied_projection_m"], .09, places=9)
        self.assertAlmostEqual(summary["max_applied_z_m"], 6.22, places=9)
        for record in gen:
            self.assertIn(record["material"], SURFACES)
            self.assertLessEqual(record["projection"], .09 + 1e-9)
            self.assertLessEqual(record["z"][1], 6.22 + 1e-9)
        # Counts and key decorative groups.
        kinds = {}
        for r in gen:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        self.assertEqual(kinds["plinth"], 7)
        self.assertEqual(kinds["cornice"], 5)
        self.assertEqual(kinds["corner_board"], 8)
        self.assertEqual(kinds["pilaster_applied"], 10)
        self.assertEqual(kinds["stringcourse"], 15)
        self.assertEqual(kinds["window_surround"], 128)
        self.assertEqual(kinds["window_joinery"], 270)
        self.assertEqual(kinds["door_trim"], 6)
        self.assertEqual(kinds["sign_panel"], 2)
        self.assertEqual(kinds["plaque"], 2)
        self.assertEqual(kinds["blind_backing"], 2)
        self.assertEqual(kinds["blind_fin"], 20)

    def test_facade_keep_clear_e1_plaque_and_minimum_gaps(self):
        b = self.building
        records = b.facade["records"]
        # Rear stair keep-clear zone u14.35..19.70, z0..6.22 has zero facade geometry.
        for r in records:
            if r["face"] != "rear":
                continue
            lo, hi = r["box"]["low"], r["box"]["high"]
            self.assertFalse(_overlap(lo, hi, (14.35, 15.70, 0.0), (19.70, 15.79, 6.22)),
                             r["group"])
        # E1 opening remains untouched and its interior swing clearance zone is empty.
        for r in records:
            lo, hi = r["box"]["low"], r["box"]["high"]
            self.assertFalse(_overlap(lo, hi, (14.505, 15.5, 3.2), (15.505, 15.7, 5.4)),
                             r["group"])
            self.assertFalse(_overlap(lo, hi, (14.40, 14.30, 3.2), (15.61, 15.50, 5.4)),
                             r["group"])
        # Entrance plaques are 3 mm thin plates on the pilaster face, 1 mm behind leaves.
        plaques = [r for r in records if r["kind"] == "plaque"]
        self.assertEqual(len(plaques), 2)
        for r in plaques:
            self.assertEqual(r["s"], [0.07, 0.073])
            self.assertEqual(r["label"], "S-SIGN-03")
        # D0 fixed frame and leaf sweep clearances/abutments from r2.
        d0 = b.motion_report["d0"]
        self.assertTrue(d0["assumed_door_matches_r2"])
        self.assertAlmostEqual(d0["leaf_swept_s"][0], .074)
        self.assertAlmostEqual(d0["leaf_swept_s"][1], .089)
        self.assertAlmostEqual(d0["leaf_vs_fixed_frame_gap_m"], .002, places=6)
        self.assertAlmostEqual(d0["leaf_vs_plaque_gap_m"], .001, places=6)
        self.assertAlmostEqual(d0["leaf_vs_pilaster_gap_m"], .004, places=6)
        self.assertAlmostEqual(d0["leaf_vs_portal_jamb_gap_m"], .024, places=6)
        self.assertAlmostEqual(d0["leaf_top_z_vs_head_plate_bottom_z_abut_m"], 0.0, places=6)
        self.assertAlmostEqual(d0["leaf_sweep_vs_A1_surround_u_gap_m"], .01, places=6)
        self.assertAlmostEqual(d0["leaf_sweep_vs_C1b_surround_u_gap_m"], .16, places=6)
        # Key minimum facade gaps from the frozen static self-check.
        def rec_by(group_start, notes=None):
            return next(r for r in records if r["group"].startswith(group_start) and
                        (notes is None or r["notes"] == notes))
        sign04 = rec_by("school.sign.SIGN04")
        string_rear3 = rec_by("school.stringcourse.rear.3")
        self.assertAlmostEqual(string_rear3["z"][0] - sign04["z"][1], .05, places=6)
        h0_head = rec_by("school.portal.H0", "head")
        self.assertAlmostEqual(sign04["z"][0] - h0_head["z"][1], .06, places=6)
        sign01 = rec_by("school.sign.SIGN01")
        string_front2 = rec_by("school.stringcourse.front.2")
        self.assertAlmostEqual(sign01["z"][0] - string_front2["z"][1], .08, places=6)
        # Sign01 top is 3.68; Q1 floor-1 surround outer top is 5.70 and bottom is 3.90.
        q1_top = max(r["z"][1] for r in records
                     if r["group"].startswith("school.surround.FP-Q1.1"))
        q1_bottom = min(r["z"][0] for r in records
                        if r["group"].startswith("school.surround.FP-Q1.1"))
        self.assertAlmostEqual(q1_top, 5.70, places=6)
        self.assertAlmostEqual(q1_bottom, 3.90, places=6)
        self.assertAlmostEqual(q1_bottom - sign01["z"][1], .22, places=6)

    # ------------------------------------------------------------------
    # Doors: components, continuous sweep proof, mid-interval regression
    def test_school_door_components_match_frozen_openings_and_r2_d0(self):
        b = self.building
        # D0 fixed frame exactly matches the r2 assumed concrete sliding assembly.
        shell = b.structural_chunks["shell"]

        def has_box(low, high, material="steel", tol=1e-9):
            return any(all(abs(a - c) <= tol for a, c in zip(box.low, low)) and
                       all(abs(a - c) <= tol for a, c in zip(box.high, high)) and
                       box.material == material for box in shell)

        self.assertTrue(has_box((13.9, -0.172, 2.45), (17.1, -0.10, 2.57)))
        self.assertTrue(has_box((13.9, -0.172, 0.0), (13.955, -0.10, 2.45)))
        self.assertTrue(has_box((17.045, -0.172, 0.0), (17.1, -0.10, 2.45)))
        d0 = [leaf for leaf in b.leaves if leaf.interaction_id == "school_entry"]
        self.assertEqual([leaf.id for leaf in d0],
                         ["school_entry_leaf_0", "school_entry_leaf_1"])
        self.assertEqual([round(leaf.slide, 9) for leaf in d0], [-1.64, 1.64])
        self.assertTrue(all(leaf.street and leaf.turn == 0 and leaf.slide_z == 0 for leaf in d0))
        for index, leaf in enumerate(d0):
            low_x = min(p.low[0] for p in leaf.parts)
            high_x = max(p.high[0] for p in leaf.parts)
            self.assertAlmostEqual(low_x, 13.9 + index * 1.6)
            self.assertAlmostEqual(high_x, 15.5 + index * 1.6)
            self.assertTrue(all(-0.189 - 1e-9 <= p.low[1] and p.high[1] <= -0.174 + 1e-9
                                for p in leaf.parts))
            self.assertTrue(all(0.0 - 1e-9 <= p.low[2] and p.high[2] <= 2.45 + 1e-9
                                for p in leaf.parts))
        # H0 double inward swing, E1 single inward swing.
        h0 = [leaf for leaf in b.leaves if leaf.interaction_id == "school_rear_door"]
        self.assertEqual([leaf.id for leaf in h0],
                         ["school_rear_door_leaf_0", "school_rear_door_leaf_1"])
        self.assertEqual([round(math.degrees(leaf.turn), 6) for leaf in h0], [-90.0, 90.0])
        self.assertTrue(all(not leaf.street and not leaf.slide and not leaf.slide_z for leaf in h0))
        e1 = [leaf for leaf in b.leaves if leaf.interaction_id == "school_egress_door"]
        self.assertEqual(len(e1), 1)
        self.assertEqual(e1[0].id, "school_egress_door_leaf_0")
        self.assertAlmostEqual(e1[0].pivot[2], 3.2)
        self.assertAlmostEqual(math.degrees(e1[0].turn), -90.0)
        self.assertTrue(has_box((14.535, 15.50, 3.20), (15.475, 15.70, 3.21), "metal"),
                        "E1 threshold missing")
        self.assertTrue(has_box((24.06, 15.50, 0.0), (26.34, 15.70, 0.01), "metal"),
                        "H0 threshold missing")
        # 11 interior doors are real leaves on the floor chunks.
        interiors = [leaf for leaf in b.leaves
                     if leaf.interaction_id.startswith("school_door_")]
        self.assertEqual(len(interiors), 11)
        self.assertTrue(all(leaf.chunk in ("floor0", "floor1") for leaf in interiors))

    def test_continuous_sweep_proves_every_school_door_motion(self):
        b = self.building
        report = b.motion_report
        self.assertTrue(report["continuous_envelope"])
        self.assertFalse(report["sampled_poses_used"])
        self.assertTrue(report["clear"])
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(report["pairwise_leaf_overlaps"], [])
        self.assertEqual(len(report["leaves"]), 16)
        self.assertEqual(report["furniture_obstacle_count"], len(b.school_interior_boxes))
        for leaf in b.leaves:
            self.assertIn(leaf.id, report["leaves"])
        # H0 / E1 stay inside their recorded interior clearance zones for the full sweep.
        self.assertTrue(report["h0"]["sweeps_inside_zone"])
        self.assertEqual(report["h0"]["clearance_zone_xy"], list(H0_CLEARANCE_ZONE))
        for margins in report["h0"]["zone_margins_m"]:
            self.assertGreaterEqual(margins["left"], 0.0)
            self.assertGreaterEqual(margins["right"], 0.0)
            self.assertGreaterEqual(margins["bottom"], 0.0)
            self.assertGreaterEqual(margins["top"], -1e-9)
        self.assertTrue(report["e1"]["sweep_inside_zone"])
        self.assertEqual(report["e1"]["clearance_zone_xy"], list(E1_CLEARANCE_ZONE))
        for key, value in report["e1"]["zone_margins_m"].items():
            self.assertGreaterEqual(value, -1e-9, key)
        e1_env = report["e1"]["swept_envelope"]
        self.assertEqual(e1_env["low"][2], 3.2)
        self.assertEqual(e1_env["high"][2], 5.4)
        # Check every leaf's conservative swept boxes against every obstacle directly.
        obstacles = []
        for chunk, boxes in b.structural_chunks.items():
            obstacles.extend(boxes)
        obstacles.extend(Box(r["box"]["low"], r["box"]["high"], r["material"])
                         for r in b.facade["records"])
        obstacles.extend(b.school_interior_boxes)
        for leaf in b.leaves:
            for part in leaf.parts:
                low, high = swept_part_bounds(leaf, part)
                for obstacle in obstacles:
                    self.assertFalse(_overlap(low, high, obstacle.low, obstacle.high),
                                     f"{leaf.id} {part.material} hits {obstacle.low}")
        a0 = next(leaf for leaf in b.leaves if leaf.id == "school_door_A0")
        for part in a0.parts:
            points = [_transform_point((x, y, z), a0, True)
                      for x in (part.low[0], part.high[0])
                      for y in (part.low[1], part.high[1])
                      for z in (part.low[2], part.high[2])]
            low = tuple(min(point[i] for point in points) for i in range(3))
            high = tuple(max(point[i] for point in points) for i in range(3))
            for furniture in b.school_interior_boxes:
                self.assertFalse(_overlap(low, high, furniture.low, furniture.high),
                                 f"A0 open pose hits furniture {furniture.low}")
        # H0/E1 full motion includes every angle 0..90; the report records the interval.
        for leaf in [l for l in b.leaves if l.turn]:
            env = envelope_for_leaf(leaf)
            self.assertEqual(env["motion"], "turn")
            self.assertIn("conservative_annular_sector", env)
            low, high = env["conservative_annular_sector"]["angle_interval_rad"]
            self.assertAlmostEqual(low, min(0.0, leaf.turn))
            self.assertAlmostEqual(high, max(0.0, leaf.turn))

    def test_continuous_sweep_detects_mid_interval_collisions_missed_by_five_samples(self):
        # Sliding leaf: obstacle only at 12.5% travel; five coarse poses miss it.
        part = Box((0.0, -0.20, 0.0), (0.10, -0.15, 1.0), "steel")
        obstacle = Box((0.14, -0.20, 0.0), (0.18, -0.15, 1.0), "stone")
        leaf = SimpleNamespace(parts=(part,), slide=1.0, slide_z=0.0, turn=0.0, pivot=(0, 0, 0))
        samples = []
        for fraction in (0, .25, .5, .75, 1):
            lo = (part.low[0] + fraction * leaf.slide, *part.low[1:])
            hi = (part.high[0] + fraction * leaf.slide, *part.high[1:])
            samples.append(_overlap(lo, hi, obstacle.low, obstacle.high))
        self.assertFalse(any(samples))
        low, high = swept_part_bounds(leaf, part)
        self.assertTrue(_overlap(low, high, obstacle.low, obstacle.high))

        # Hinged leaf: obstacle only at 11.25 degrees of a 90-degree swing.
        arm = Box((0.9, -0.01, 0.0), (1.0, 0.01, 1.0), "steel")
        angle = math.radians(90 * .125)
        cx, cy = .95 * math.cos(angle), .95 * math.sin(angle)
        obstacle = Box((cx - .02, cy - .02, 0.0), (cx + .02, cy + .02, 1.0), "stone")
        leaf = SimpleNamespace(parts=(arm,), slide=0.0, slide_z=0.0,
                               turn=math.pi / 2, pivot=(0, 0, 0))
        samples = []
        for fraction in (0, .25, .5, .75, 1):
            a = fraction * leaf.turn
            c, s = math.cos(a), math.sin(a)
            corners = [(x * c - y * s, x * s + y * c) for x in (arm.low[0], arm.high[0])
                       for y in (arm.low[1], arm.high[1])]
            lo = (min(p[0] for p in corners), min(p[1] for p in corners), arm.low[2])
            hi = (max(p[0] for p in corners), max(p[1] for p in corners), arm.high[2])
            samples.append(_overlap(lo, hi, obstacle.low, obstacle.high))
        self.assertFalse(any(samples))
        low, high = swept_part_bounds(leaf, arm)
        self.assertTrue(_overlap(low, high, obstacle.low, obstacle.high))

        # Injecting a real obstacle into the H0 and E1 sweep paths must fail the
        # continuous report (not just a sampled endpoint check).
        for interaction, blocker in (
                ("school_rear_door", Box((24.9, 14.60, 0.9), (25.0, 14.70, 1.1), "steel")),
                ("school_egress_door", Box((14.55, 14.65, 3.9), (14.65, 14.75, 4.1), "steel"))):
            leaves = [leaf for leaf in self.building.leaves if leaf.interaction_id == interaction]
            fake = SimpleNamespace(leaves=leaves, structural_chunks={"blocker": [blocker]},
                                   facade={"records": []}, school_interior_boxes=())
            report = verify_school_motion(fake)
            self.assertFalse(report["clear"], interaction)
            self.assertTrue(report["overlaps"], interaction)

    # ------------------------------------------------------------------
    # Navigation / collision (Python geometric surrogate; stage 6 remains separate)
    def test_school_routes_are_supported_and_clear_of_structure_and_open_leaves(self):
        b = self.building
        surfaces = _supported_surfaces(b)
        obstacles = [box for boxes in b.structural_chunks.values() for box in boxes]
        obstacles.extend(_opened_leaf_boxes(b))
        routes = dict(b.routes)
        self.assertGreaterEqual(len(routes), 16)
        unmodeled_support_points = {("school_hall_h0_through", (25.2, 16.8, 0.0))}
        for name, points in b.routes:
            for point in points:
                if (name, point) in unmodeled_support_points:
                    # Explicit rear-field site blocker: beyond the bounded pad no
                    # paving/support geometry is frozen or modeled.
                    self.assertFalse(_is_supported(point, surfaces))
                    continue
                self.assertTrue(_is_supported(point, surfaces),
                                f"{name}: unsupported route point {point}")
        radius = .11
        head = 1.69
        base = .04
        samples = 0
        for name, points in b.routes:
            from_point = points[0]

            def check_segment(a, c):
                nonlocal samples
                dx, dy, dz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                steps = max(1, int(math.ceil(max(abs(dx), abs(dy), abs(dz)) / .05)))
                for s in range(steps + 1):
                    t = s / steps
                    x, y, z = a[0] + dx * t, a[1] + dy * t, a[2] + dz * t
                    samples += 1
                    for box in obstacles:
                        if box.high[2] <= z + base + 1e-6 or box.low[2] >= z + head - 1e-6:
                            continue
                        distance = _box_distance2d((x, y), box.low, box.high)
                        self.assertGreater(distance, radius - 1e-6,
                                           f"{name}: capsule hits {box.low} at {(x, y, z)}")

            for target in points[1:]:
                if target[2] > from_point[2]:
                    # Step up: vertical first, then horizontal at the new height.
                    check_segment(from_point, (from_point[0], from_point[1], target[2]))
                    check_segment((from_point[0], from_point[1], target[2]),
                                  (target[0], target[1], target[2]))
                else:
                    # Level or step down: horizontal at the old height first, then vertical.
                    check_segment((from_point[0], from_point[1], from_point[2]),
                                  (target[0], target[1], from_point[2]))
                    if target[2] < from_point[2]:
                        check_segment((target[0], target[1], from_point[2]), target)
                from_point = target
        self.assertGreater(samples, 1000)

    # ------------------------------------------------------------------
    # Package export / manifest / metadata / visibility / evidence
    def test_headless_package_matches_runtime_manifest_contract(self):
        b = self.building
        with tempfile.TemporaryDirectory(prefix="k42-school-package-") as tmp:
            out = Path(tmp)
            result = export_school_package(b, out)
            for name in ("shell.ogex", "floor0.ogex", "floor1.ogex", "stair0.ogex",
                         "building.stream", "building.visibility", "building.json",
                         "walks.txt", "model_report.json", "artifact_sha256.json"):
                self.assertTrue((out / name).is_file(), name)
            manifest_lines = (out / "building.stream").read_text(encoding="ascii").splitlines()
            self.assertEqual(manifest_lines[:8], [
                "GEFS_BUILDING 3",
                "building 30.000000 15.600000 3.200000 2",
                "core 1.500000 3.300000 8.000000 13.600000",
                "entries 1 15.500000",
                "entry_spans 13.900000 17.100000",
                "primary_entry 0",
                "footprint_rect 0.000000 0.000000 30.000000 15.600000",
                "rear_parallel 14.350000 15.600000 19.700000",
            ])
            chunks = {}
            doors = {}
            for line in manifest_lines[8:]:
                parts = line.split()
                if parts[0] == "chunk":
                    self.assertEqual(parts[3], "1")
                    chunks[parts[1]] = parts[2]
                elif parts[0] == "door":
                    interaction, chunk, opened = parts[1], parts[2], int(parts[3])
                    pivot = tuple(float(v) for v in parts[4:7])
                    slide, turn = float(parts[7]), float(parts[8])
                    self.assertEqual((slide != 0) + (turn != 0), 1, line)
                    count = int(parts[9])
                    names = parts[10:]
                    self.assertEqual(count, len(names))
                    doors.setdefault(interaction, []).append(
                        (chunk, opened, pivot, slide, turn, names))
            self.assertEqual(set(chunks), {"shell", "floor0", "floor1", "stair0"})
            self.assertEqual(set(doors), {
                "school_entry", "school_rear_door", "school_egress_door",
                "school_door_T0", "school_door_C1_0", "school_door_A0",
                "school_door_C2_0", "school_door_C3_0", "school_door_T1",
                "school_door_C4_1", "school_door_Q1", "school_door_S1",
                "school_door_C5_1", "school_door_C6_1"})
            self.assertEqual(len(doors["school_entry"]), 2)
            self.assertEqual(len(doors["school_rear_door"]), 2)
            self.assertEqual(len(doors["school_egress_door"]), 1)
            for interaction, records in doors.items():
                for chunk, opened, pivot, slide, turn, names in records:
                    self.assertIn(chunk, chunks)
                    self.assertEqual(opened, 1)
            # Every door node exists in its OpenGEX chunk text.
            ogex_text = {chunk: (out / file).read_text(encoding="ascii")
                         for chunk, file in chunks.items()}
            for records in doors.values():
                for chunk, _, _, _, _, names in records:
                    for name in names:
                        self.assertIn(f"GeometryNode $node_{name} ", ogex_text[chunk])
            # Every chunk geometry node has a BVH collision extension.
            for chunk, text in ogex_text.items():
                nodes = len(re.findall(
                    r'GeometryNode \$node_(?!finish_)\S+\s*\{', text))
                self.assertEqual(text.count('type = "collision"'), nodes, chunk)
                self.assertGreater(nodes, 0)
            # D0 closed export flips only the street entry authored pose.
            out_closed = out / "closed"
            export_school_package(b, out_closed, street_doors="closed")
            closed_lines = (out_closed / "building.stream").read_text(encoding="ascii").splitlines()
            for line in closed_lines:
                if line.startswith("door school_entry "):
                    self.assertEqual(line.split()[3], "0")
            # Metadata is truthful about school type, areas, rooms, facade and limitations.
            meta = json.loads((out / "building.json").read_text(encoding="ascii"))
            self.assertEqual((meta["version"], meta["id"], meta["building_type"], meta["profile"]),
                             (3, "school_sample", "school", "concrete"))
            self.assertEqual(meta["footprint"], [30.0, 15.6])
            self.assertEqual(meta["footprint_rects"], [[0.0, 0.0, 30.0, 15.6]])
            self.assertEqual(meta["entries"][0]["use"], "school_primary")
            self.assertEqual([f["elevation"] for f in meta["floors"]], [0.0, 3.2])
            self.assertEqual([f["gross_area_m2"] for f in meta["floors"]], [468.0, 468.0])
            self.assertEqual([f["common_area_m2"] for f in meta["floors"]], [102.15, 102.15])
            self.assertEqual([f["circulation"] for f in meta["floors"]],
                             ["school_core_f0", "school_core_f1"])
            self.assertEqual(meta["rear_parallel"], list(REAR_PARALLEL))
            room_ids = {room["id"] for room in meta["rooms"]}
            for required in ("school_core_f0", "school_corridor_f0", "school_hall_f0",
                             "school_library_f1", "school_toilets_f1", "school_quiet_f1",
                             "school_staff_f1", "school_classroom_c6"):
                self.assertIn(required, room_ids)
            self.assertEqual(meta["facade"]["system"], "S-01 Chalk Court")
            self.assertEqual(meta["facade"]["max_applied_projection_m"], .09)
            self.assertEqual(meta["facade"]["records_total"], 581)
            self.assertFalse(meta["package_export"]["blender_required"])
            self.assertFalse(meta["package_export"]["blend_included"])
            self.assertNotIn("stage 4 interior/furniture",
                             meta["package_export"]["stages_not_included"])
            self.assertEqual(meta["package_export"]["stage4_interior_status"],
                             "stage4_interior_and_furniture_modeled")
            self.assertEqual(meta["school_material_colors"]["infill"],
                             [0.929412, 0.917647, 0.886275])
            self.assertTrue(meta["school_modeling"]["door_motion"]["clear"])
            self.assertFalse(meta["school_modeling"]["door_motion"]["sampled_poses_used"])
            # Visibility cells/portals/batches.
            vis_lines = (out / "building.visibility").read_text(encoding="ascii").splitlines()
            self.assertEqual(vis_lines[0], "GEFS_VISIBILITY 1")
            cells = {line.split()[1] for line in vis_lines if line.startswith("cell ")}
            self.assertEqual(len(cells), 18)  # 9 interior cells per floor; exterior is implicit
            for required in ("school_core_f0", "school_corridor_f0", "school_lobby_f0",
                             "school_hall_f0", "school_library_f1", "school_core_f1"):
                self.assertIn(required, cells)
            self.assertTrue(any(line.startswith("portal ") for line in vis_lines))
            batches = [line.split() for line in vis_lines if line.startswith("batch ")]
            self.assertTrue(batches)
            for parts in batches:
                chunk, node = parts[1], parts[2]
                self.assertIn(chunk, ogex_text)
                self.assertIn(f"GeometryNode ${node} ", ogex_text[chunk])
            # walks.txt and report artifacts.
            walks = (out / "walks.txt").read_text(encoding="ascii").splitlines()
            route_names = {walks[i].split()[0] for i in range(0, len(walks), 1)
                           if walks[i] and not walks[i][0].isdigit() and
                           len(walks[i].split()) == 2}
            self.assertIn("school_rear_escape", route_names)
            self.assertIn("school_stair_to_f1", route_names)
            self.assertIn("school_room_hall_f0", route_names)
            report = json.loads((out / "model_report.json").read_text(encoding="ascii"))
            self.assertEqual(report["structure_validation"]["status"],
                             "PASS_WITH_APPROVED_ERRATUM")
            self.assertEqual(report["structure_validation"]["failures"], [])
            self.assertEqual(report["structure_validation"]["h0_swing_clearance_zone"],
                             list(H0_SWING_CLEARANCE_ZONE))
            self.assertEqual(report["structure_validation"]["stair_freeze_audit"]
                             ["measured"]["wall_step_overlap_m"], 0.0)
            self.assertEqual(report["structure_validation"]["stair_freeze_audit"]
                             ["measured"]["wall_face_to_handrail_inner_m"], 1.8)
            self.assertEqual(report["structure_validation"]["stair_freeze_audit"]
                             ["measured"]["east_strip_nominal_clear_m"], 1.05)
            self.assertEqual(report["structure_validation"]["stair_freeze_audit"]
                             ["measured"]["east_strip_column_local_clear_m"], 0.99)
            self.assertEqual(report["structure_validation"]["stair_freeze_audit"]
                             ["measured"]["east_strip_min_clear_m"], 0.99)
            self.assertEqual(len(report["structure_validation"]["stair_freeze_audit"]
                                 ["east_strip_column_checks"]), 4)
            self.assertEqual(report["school_structure_version"],
                             "v1.1+ERRATA-STAIR-01-A")
            self.assertFalse(report["exploration_only"])
            self.assertIn("direction_approved_stage2_owner_decision",
                          report["concept_art_gate"])
            self.assertEqual(report["structure_change_record"]["id"], "STAIR-FREEZE-01-A")
            self.assertEqual(report["concept_art_visual_consistency"]["status"],
                             "interior_components_reserved_for_stage4_5_strict_acceptance")
            self.assertEqual(meta["school_modeling"]["structure_validation"]["status"],
                             "PASS_WITH_APPROVED_ERRATUM")
            self.assertEqual(meta["school_modeling"]["structure_validation"]
                             ["h0_swing_clearance_zone"], list(H0_SWING_CLEARANCE_ZONE))
            self.assertEqual(meta["school_modeling"]["school_structure_version"],
                             "v1.1+ERRATA-STAIR-01-A")
            self.assertEqual(meta["school_modeling"]["structure_validation"]
                             ["structure_version"], "v1.1+ERRATA-STAIR-01-A")
            self.assertFalse(meta["school_modeling"]["exploration_only"])
            self.assertIn("direction_approved_stage2_owner_decision",
                          meta["school_modeling"]["concept_art_gate"])
            self.assertEqual(meta["school_modeling"]["concept_art_visual_consistency"]
                             ["affected_opening"], "RP-SW1")
            self.assertEqual(meta["school_modeling"]["stage3_modeling_status"],
                             "formal_stage3_modeling_complete_with_documented_limitations")
            self.assertTrue(meta["school_modeling"]["nominal_geometric_only"])
            self.assertFalse(meta["school_modeling"]["code_compliance_claimed"])
            self.assertIn("headless", meta["package_export"]["stage3_modeling_status"])
            self.assertEqual(meta["connections"], b.connection_edges)
            corridor_meta = next(room for room in meta["rooms"]
                                 if room["id"] == "school_corridor_f0")
            self.assertEqual(corridor_meta["connects"], "school_lobby_f0")
            self.assertEqual(report["facade_validation"]["status"], "PASS")
            self.assertTrue(report["door_motion"]["clear"])
            self.assertTrue(report["unverified"])
            hashes = json.loads((out / "artifact_sha256.json").read_text(encoding="ascii"))
            import hashlib
            for name, info in hashes.items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(),
                                 info["sha256"], name)
            self.assertEqual(result["out"], str(out))

    def test_exported_package_geometry_matches_frozen_structure_and_facade(self):
        """Audit the generated OpenGEX artifacts themselves, not only source boxes."""
        b = self.building
        with tempfile.TemporaryDirectory(prefix="k42-school-artifact-") as tmp:
            out = Path(tmp)
            export_school_package(b, out)
            chunks = {name: _parse_ogex(out / f"{name}.ogex")
                      for name in ("shell", "floor0", "floor1", "stair0")}
            package_report = json.loads((out / "model_report.json").read_text(encoding="ascii"))
            package_sweep = package_report["door_motion"]
            self.assertTrue(package_sweep["clear"])
            self.assertEqual(package_sweep["furniture_obstacle_count"],
                             len(b.school_interior_boxes))
            floor0_positions = _point_set(
                point for node in chunks["floor0"].values() for point in node["positions"])
            for item in b.stage4_report["inventory"]:
                if item["room"] == "school_admin_f0":
                    self.assertTrue(_has_box(floor0_positions, *item["bounds"]),
                                    f"admin furniture missing from floor0 OGEX: {item}")
            a0_positions = [
                point for name, node in chunks["floor0"].items()
                if name.startswith("school_door_A0_") for point in node["positions"]
            ]
            self.assertTrue(a0_positions, "A0 open leaf missing from floor0 OGEX")
            a0_low = tuple(min(point[i] for point in a0_positions) for i in range(3))
            a0_high = tuple(max(point[i] for point in a0_positions) for i in range(3))
            for item in b.stage4_report["inventory"]:
                if item["room"] == "school_admin_f0":
                    self.assertFalse(_overlap(a0_low, a0_high, *item["bounds"]),
                                     f"exported A0 open pose hits admin furniture: {item}")
            for chunk, nodes in chunks.items():
                self.assertTrue(nodes, chunk)
                for name, node in nodes.items():
                    self.assertGreater(node["triangle_count"], 0, f"{chunk}:{name}")
                    if not name.startswith("finish_"):
                        self.assertTrue(node["collision"], f"{chunk}:{name}")
            shell_by_material = {}
            for node in chunks["shell"].values():
                shell_by_material.setdefault(node["material"], set()).update(
                    _point_set(node["positions"], 3))
            # Shell roof, apron and bounded rear pad exist in exported geometry.
            self.assertTrue(_has_box(shell_by_material["roof"],
                                     (0.0, 0.0, 6.22), (30.0, 15.6, 6.50)))
            self.assertTrue(_has_box(shell_by_material["walkway"],
                                     (-2.0, -3.0, -0.20), (32.0, 0.0, 0.0)))
            self.assertTrue(_has_box(shell_by_material["walkway"],
                                     (14.35, 15.60, -0.20), (19.70, 18.70, 0.0)))
            # No full-width rear walkway board in exported shell geometry.
            for point in shell_by_material["walkway"]:
                if point[1] > 0.0 and point[0] >= -0.001:
                    self.assertGreaterEqual(point[0], 14.35 - 1e-3, point)
                    self.assertLessEqual(point[0], 19.70 + 1e-3, point)
                    self.assertLessEqual(point[1], 18.70 + 1e-3, point)
            # D0 r2 fixed frame and H0/E1 thresholds exist in exported vertices.
            for low, high in (((13.9, -0.172, 2.45), (17.1, -0.10, 2.57)),
                              ((13.9, -0.172, 0.0), (13.955, -0.10, 2.45)),
                              ((17.045, -0.172, 0.0), (17.1, -0.10, 2.45))):
                self.assertTrue(_has_box(shell_by_material["steel"], low, high), low)
            self.assertTrue(_has_box(shell_by_material["metal"],
                                     (24.06, 15.50, 0.0), (26.34, 15.70, 0.01)))
            self.assertTrue(_has_box(shell_by_material["metal"],
                                     (14.535, 15.50, 3.20), (15.475, 15.70, 3.21)))
            # All 581 applied S-01 r2 facade boxes are real exported shell geometry.
            facade = b.facade["records"]
            self.assertEqual(len(facade), 581)
            for record in facade:
                points = shell_by_material[record["material"]]
                self.assertTrue(_has_box(points, record["box"]["low"],
                                         record["box"]["high"]),
                                f"facade box missing in export: {record['group']}")
            # Right elevation carries six windows with frozen labels/cadence.
            right_windows = sorted({r["label"] for r in facade
                                    if r["face"] == "right" and
                                    r["kind"] == "window_joinery"})
            self.assertEqual(right_windows,
                             ["RP-C2c", "RP-C5c", "RP-HaR", "RP-HbR", "RP-LaR", "RP-LbR"])
            # F0/F1 concrete: slabs, 12 columns, F1 void cut at exact bounds.
            def concrete_points(chunk):
                points = set()
                for node in chunks[chunk].values():
                    if node["material"] == "concrete":
                        points |= _point_set(node["positions"], 3)
                return points
            f0 = concrete_points("floor0")
            self.assertTrue(_has_box(f0, (0.0, 0.0, -0.28), (30.0, 15.6, 0.0)))
            for floor in range(2):
                fpoints = concrete_points(f"floor{floor}")
                z = floor * 3.2
                for x in COLUMN_X:
                    for y in COLUMN_Y:
                        self.assertTrue(_has_box(fpoints, (x - .16, y - .16, z),
                                                 (x + .16, y + .16, z + 3.2)),
                                        (floor, x, y))
            f1 = concrete_points("floor1")
            for panel in b.deck_panels[1]:
                self.assertTrue(_has_box(f1, panel.low, panel.high), panel.low)
            for point in f1:
                inside_void = (1.5 + 1e-3 < point[0] < 3.3 - 1e-3 and
                               8.0 + 1e-3 < point[1] < 13.6 - 1e-3 and
                               2.92 + 1e-3 < point[2] < 3.2 - 1e-3)
                self.assertFalse(inside_void, point)
            # Stair0: 18 concrete step boxes, steel posts/rails in x=3.30..3.35.
            stair_concrete = concrete_points("stair0")
            rise, going = 3.2 / 18, 5.6 / 18
            for k in range(18):
                self.assertTrue(_has_box(
                    stair_concrete,
                    (1.5, 8.0 + k * going, (k + 1) * rise - .23),
                    (3.3, 8.0 + (k + 1) * going, (k + 1) * rise)), k)
            self.assertEqual(sum(len(n["positions"]) for n in chunks["stair0"].values()
                                 if n["material"] == "concrete"), 18 * 36)
            for chunk in ("stair0", "floor1"):
                for node in chunks[chunk].values():
                    if node["material"] != "steel":
                        continue
                    for x, y, z in node["positions"]:
                        self.assertGreaterEqual(x, 3.30 - 1e-4, node)
                        self.assertLessEqual(x, 3.35 + 1e-4, node)
                        self.assertGreaterEqual(y, 8.0 - 1e-4, node)
                        self.assertLessEqual(y, 13.6 + 1e-4, node)
            # Door node records exist in the manifest chunks and open leaves stay
            # inside the recorded swept clearance zones / authored open positions.
            manifest = (out / "building.stream").read_text(encoding="ascii").splitlines()
            door_nodes = {}
            for line in manifest:
                if not line.startswith("door "):
                    continue
                parts = line.split()
                door_nodes.setdefault(parts[1], []).append((parts[2], parts[10:]))
            for interaction, records in door_nodes.items():
                for chunk, names in records:
                    for name in names:
                        self.assertIn(name, chunks[chunk], f"{interaction}:{name}")
            def node_points(chunk, name):
                return chunks[chunk][name]["positions"]
            leaf0 = node_points("shell", "school_entry_leaf_0_steel_static")
            leaf1 = node_points("shell", "school_entry_leaf_1_steel_static")
            self.assertAlmostEqual(min(p[0] for p in leaf0), 12.26, places=4)
            self.assertAlmostEqual(max(p[0] for p in leaf0), 13.86, places=4)
            self.assertAlmostEqual(min(p[0] for p in leaf1), 17.14, places=4)
            self.assertAlmostEqual(max(p[0] for p in leaf1), 18.74, places=4)
            for name, node in chunks["shell"].items():
                if name.startswith("school_rear_door_leaf_"):
                    for x, y, z in node["positions"]:
                        self.assertGreaterEqual(x, 23.90 - 1e-4, name)
                        self.assertLessEqual(x, 26.50 + 1e-4, name)
                        self.assertGreaterEqual(y, 14.30 - 1e-4, name)
                        self.assertLessEqual(y, 15.50 + 1e-4, name)
                        self.assertGreaterEqual(z, -1e-4, name)
                        self.assertLessEqual(z, 2.45 + 1e-4, name)
                if name.startswith("school_egress_door_leaf_"):
                    for x, y, z in node["positions"]:
                        self.assertGreaterEqual(x, 14.40 - 1e-4, name)
                        self.assertLessEqual(x, 15.61 + 1e-4, name)
                        self.assertGreaterEqual(y, 14.30 - 1e-4, name)
                        self.assertLessEqual(y, 15.50 + 1e-4, name)
                        self.assertGreaterEqual(z, 3.20 - 1e-4, name)
                        self.assertLessEqual(z, 5.40 + 1e-4, name)
            for interaction in ("school_door_T0", "school_door_C1_0", "school_door_A0",
                                "school_door_C2_0", "school_door_C3_0", "school_door_T1",
                                "school_door_C4_1", "school_door_Q1", "school_door_S1",
                                "school_door_C5_1", "school_door_C6_1"):
                self.assertIn(interaction, door_nodes)
            # Report artifact and walks keep floor switching/route evidence.
            report = json.loads((out / "model_report.json").read_text(encoding="ascii"))
            self.assertEqual(report["facade_record_count"], 581)
            self.assertEqual(report["artifact_format"], "headless_python_opgex")
            self.assertTrue(report["structure_validation"]["nominal_geometric_only"])
            self.assertFalse(report["structure_validation"]["code_compliance_claimed"])
            self.assertEqual(report["structure_validation"]["right_elevation_windows"], 6)
            self.assertFalse(report["structure_validation"]["beams_modeled"])
            self.assertTrue(report["door_motion"]["clear"])
            self.assertTrue(report["door_motion"]["continuous_envelope"])
            self.assertFalse(report["door_motion"]["sampled_poses_used"])
            self.assertTrue(report["door_motion"]["d0"]["plaque_gap_is_nominal_only"])
            self.assertEqual(report["door_motion"]["d0"]["nominal_plaque_plane_gap_m"], 0.001)
            self.assertTrue(report["door_motion"]
                            ["transparent_glass_panes_are_visual_markers_only"])
            self.assertFalse(report["exploration_only"])
            walks_lines = (out / "walks.txt").read_text(encoding="ascii").splitlines()
            routes, index = {}, 0
            while index < len(walks_lines):
                name, count = walks_lines[index].split()
                points = [tuple(float(v) for v in line.split())
                          for line in walks_lines[index + 1:index + 1 + int(count)]]
                routes[name] = points
                index += 1 + int(count)
            self.assertEqual(len(routes), 20)
            self.assertEqual(routes["school_lobby"][0], (15.5, -2.0, 0.0))
            self.assertEqual(routes["school_hall_h0_through"][-1], (25.2, 16.8, 0.0))
            self.assertEqual(routes["school_stair_to_f1"][0][2], 0.0)
            self.assertEqual(routes["school_stair_to_f1"][-1][2], 3.2)
            self.assertTrue(any(p == (3.9, 8.5, 3.2)
                                for p in routes["school_stair_east_strip_to_f1"]))
            self.assertTrue(any(p == (15.0, 18.65, 0.0)
                                for p in routes["school_rear_escape"]))
            self.assertTrue(any(p[2] == 3.2 for p in routes["school_rear_escape"]))

    def test_visibility_distinguishes_school_core_stair_and_openings(self):
        b = self.building
        graph = Visibility(b)
        cells = {cell[0]: index for index, cell in enumerate(graph.cells)}
        pairs = {frozenset((p[0], p[1])) for p in graph.portals}
        for source, target in (
                ("exterior", "school_lobby_f0"),
                ("school_lobby_f0", "school_corridor_f0"),
                ("school_corridor_f0", "school_core_f0"),
                ("school_corridor_f0", "school_hall_f0"),
                ("school_corridor_f0", "school_classroom_c1"),
                ("school_lobby_f0", "school_admin_f0"),
                ("school_core_f0", "school_core_f1"),
                ("school_corridor_f1", "school_library_f1"),
                ("school_library_f1", "school_corridor_f1")):
            self.assertIn(frozenset((cells[source], cells[target])), pairs, (source, target))
        self.assertIn("school_core_f0", cells)
        self.assertIn("school_corridor_f1", cells)
        self.assertNotIn("landing0", cells)
        # Hall has no internal columns and is a single large cell.
        self.assertIn("school_hall_f0", cells)
        self.assertIn("school_library_f1", cells)


if __name__ == "__main__":
    unittest.main()
