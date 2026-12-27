"""Continuous swept-envelope door motion proof for the school prototype.

Sliding leaves are axis-aligned translations, so the union of every part over
the whole travel is exactly an axis-aligned swept box. Hinged leaves rotate
about a vertical axis: the swept AABB of each part is computed analytically
from all four corners over the closed angle interval, including every
derivative-zero angle (not from a finite pose sampling). If these conservative
swept boxes have no positive-volume intersection with any static structure or
facade box, the full continuous motion is proved clear. All reported
clearances are idealized model distances, not installation safety margins.
"""

import math

from .geometry import Box


EPS = 1e-9


def _rotation_angles(part, pivot, angle_low, angle_high):
    angles = {angle_low, angle_high}
    for x in (part.low[0], part.high[0]):
        for y in (part.low[1], part.high[1]):
            dx, dy = x - pivot[0], y - pivot[1]
            candidates = []
            if abs(dx) > 1e-15 or abs(dy) > 1e-15:
                candidates.append(math.atan2(-dy, dx))
                candidates.append(math.atan2(dx, dy))
            for base in candidates:
                for shift in range(-3, 4):
                    candidate = base + shift * math.pi
                    if angle_low + 1e-12 < candidate < angle_high - 1e-12:
                        angles.add(candidate)
    return angles


def swept_part_bounds(leaf, part):
    """Exact conservative swept AABB of one authored box over the leaf motion."""
    if leaf.slide:
        delta = leaf.slide
        return ((min(part.low[0], part.low[0] + delta), part.low[1], part.low[2]),
                (max(part.high[0], part.high[0] + delta), part.high[1], part.high[2]))
    if leaf.slide_z:
        delta = leaf.slide_z
        return ((part.low[0], part.low[1], min(part.low[2], part.low[2] + delta)),
                (part.high[0], part.high[1], max(part.high[2], part.high[2] + delta)))
    if leaf.turn:
        angle_low, angle_high = sorted((0.0, float(leaf.turn)))
        angles = _rotation_angles(part, leaf.pivot, angle_low, angle_high)
        xs, ys = [], []
        for angle in angles:
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            for x in (part.low[0], part.high[0]):
                for y in (part.low[1], part.high[1]):
                    dx, dy = x - leaf.pivot[0], y - leaf.pivot[1]
                    xs.append(leaf.pivot[0] + dx * cos_a - dy * sin_a)
                    ys.append(leaf.pivot[1] + dx * sin_a + dy * cos_a)
        return ((min(xs), min(ys), part.low[2]),
                (max(xs), max(ys), part.high[2]))
    return (tuple(part.low), tuple(part.high))


def envelope_for_leaf(leaf):
    parts = []
    lows, highs = [], []
    for part in leaf.parts:
        low, high = swept_part_bounds(leaf, part)
        lows.append(low)
        highs.append(high)
        parts.append({
            "material": part.material,
            "closed_low": list(part.low),
            "closed_high": list(part.high),
            "swept_low": list(low),
            "swept_high": list(high),
        })
    low = tuple(min(v[i] for v in lows) for i in range(3))
    high = tuple(max(v[i] for v in highs) for i in range(3))
    if leaf.slide:
        motion = "slide"
    elif leaf.slide_z:
        motion = "slide_z"
    elif leaf.turn:
        motion = "turn"
    else:
        motion = "static"
    data = {
        "id": leaf.id,
        "interaction": leaf.interaction_id,
        "chunk": leaf.chunk,
        "pivot": list(leaf.pivot),
        "slide": leaf.slide,
        "slide_z": leaf.slide_z,
        "turn": leaf.turn,
        "turn_deg": math.degrees(leaf.turn),
        "motion": motion,
        "swept_envelope": {"low": list(low), "high": list(high)},
        "parts": parts,
    }
    if leaf.turn:
        radii = []
        for part in leaf.parts:
            for x in (part.low[0], part.high[0]):
                for y in (part.low[1], part.high[1]):
                    radii.append(math.hypot(x - leaf.pivot[0], y - leaf.pivot[1]))
        data["conservative_annular_sector"] = {
            "pivot": [leaf.pivot[0], leaf.pivot[1]],
            "angle_interval_rad": sorted((0.0, float(leaf.turn))),
            "radius_min_m": min(radii),
            "radius_max_m": max(radii),
            "z_min_m": min(p.low[2] for p in leaf.parts),
            "z_max_m": max(p.high[2] for p in leaf.parts),
        }
    return data


def overlap_extents(a_low, a_high, b_low, b_high):
    return tuple(min(a_high[i], b_high[i]) - max(a_low[i], b_low[i]) for i in range(3))


def positive_overlap(a_low, a_high, b_low, b_high, eps=1e-8):
    return all(min(a_high[i], b_high[i]) - max(a_low[i], b_low[i]) > eps for i in range(3))


def box_distance(a_low, a_high, b_low, b_high):
    squared = 0.0
    for i in range(3):
        gap = max(b_low[i] - a_high[i], a_low[i] - b_high[i], 0.0)
        squared += gap * gap
    return math.sqrt(squared)


def _obstacles(building):
    obstacles = []
    for chunk, boxes in building.structural_chunks.items():
        for box in boxes:
            obstacles.append({
                "category": "structure",
                "chunk": chunk,
                "material": box.material,
                "low": tuple(box.low),
                "high": tuple(box.high),
                "id": f"{chunk}:{box.material}:{tuple(round(v, 4) for v in box.low)}",
            })
    for record in building.facade.get("records", ()):
        low = tuple(record["box"]["low"])
        high = tuple(record["box"]["high"])
        obstacles.append({
            "category": "facade",
            "chunk": "shell",
            "material": record["material"],
            "low": low,
            "high": high,
            "id": record["group"],
            "kind": record["kind"],
            "face": record["face"],
            "u": record["u"],
            "z": record["z"],
            "s": record["s"],
        })
    for index, box in enumerate(building.school_interior_boxes):
        obstacles.append({
            "category": "furniture",
            "chunk": "interior",
            "material": box.material,
            "low": tuple(box.low),
            "high": tuple(box.high),
            "id": f"interior:{index}:{box.material}",
        })
    return obstacles


def _leaf_clearance(leaf, obstacles):
    envelopes = []
    for part in leaf.parts:
        low, high = swept_part_bounds(leaf, part)
        envelopes.append((part.material, low, high))
    overlaps = []
    touching = []
    min_positive = float("inf")
    closest = None
    for material, low, high in envelopes:
        for obstacle in obstacles:
            ov = overlap_extents(low, high, obstacle["low"], obstacle["high"])
            if all(v > 1e-8 for v in ov):
                overlaps.append({"part_material": material, "obstacle": obstacle["id"],
                                 "overlap": list(ov)})
                continue
            distance = box_distance(low, high, obstacle["low"], obstacle["high"])
            if distance <= 1e-8:
                if len(touching) < 12:
                    touching.append(obstacle["id"])
                continue
            if distance < min_positive:
                min_positive = distance
                closest = obstacle["id"]
    return {
        "overlaps": overlaps,
        "touching_ids": touching,
        "min_positive_clearance_m": None if min_positive == float("inf") else min_positive,
        "closest_positive_obstacle": closest,
    }


def _zone_containment(leaf, zone):
    """Return whether all swept parts lie inside the 2D zone and their margins."""
    x0, y0, x1, y1 = zone
    margins = {"left": float("inf"), "bottom": float("inf"),
               "right": float("inf"), "top": float("inf")}
    inside = True
    for part in leaf.parts:
        low, high = swept_part_bounds(leaf, part)
        margins["left"] = min(margins["left"], low[0] - x0)
        margins["bottom"] = min(margins["bottom"], low[1] - y0)
        margins["right"] = min(margins["right"], x1 - high[0])
        margins["top"] = min(margins["top"], y1 - high[1])
        if low[0] < x0 - 1e-9 or low[1] < y0 - 1e-9 or high[0] > x1 + 1e-9 or high[1] > y1 + 1e-9:
            inside = False
    return inside, margins


def _d0_detail(building, leaves, obstacles):
    records = building.facade["records"]
    left = next(l for l in leaves if l.id == "school_entry_leaf_0")
    right = next(l for l in leaves if l.id == "school_entry_leaf_1")
    left_env = envelope_for_leaf(left)["swept_envelope"]
    right_env = envelope_for_leaf(right)["swept_envelope"]
    union_low = [min(left_env["low"][i], right_env["low"][i]) for i in range(3)]
    union_high = [max(left_env["high"][i], right_env["high"][i]) for i in range(3)]

    def find(group_prefix, kind=None):
        return [r for r in records if r["group"].startswith(group_prefix)
                and (kind is None or r["kind"] == kind)]

    def min_distance_to(group_prefix, kind=None):
        best = float("inf")
        for r in find(group_prefix, kind):
            d = box_distance(union_low, union_high, r["box"]["low"], r["box"]["high"])
            best = min(best, d)
        return best

    fixed_header = Box((13.90, -0.172, 2.45), (17.10, -0.10, 2.57), "steel")
    fixed_jambs = [
        Box((13.90, -0.172, 0.0), (13.955, -0.10, 2.45), "steel"),
        Box((17.045, -0.172, 0.0), (17.10, -0.10, 2.45), "steel"),
    ]
    frame_boxes = [fixed_header, *fixed_jambs]
    frame_gap = min(box_distance(union_low, union_high, b.low, b.high) for b in frame_boxes)
    head_plate = find("school.portal.D0", "door_trim")
    head_plate = next(r for r in head_plate if r["notes"] == "head_plate_over_fixed_header")
    head_plate_bottom = head_plate["box"]["low"][2]
    a1 = find("school.surround.FP-A1.0")
    c1b = find("school.surround.FP-C1b.0")
    a1_u = min(r["u"][0] for r in a1) if a1 else None
    c1b_u = max(r["u"][1] for r in c1b) if c1b else None
    skin = -building.t / 2
    swept_s = [skin - union_high[1], skin - union_low[1]]
    r2_leaf_s = [0.074, 0.089]
    r2_frame = [
        ((13.90, -0.172, 2.45), (17.10, -0.10, 2.57)),
        ((13.90, -0.172, 0.0), (13.955, -0.10, 2.45)),
        ((17.045, -0.172, 0.0), (17.10, -0.10, 2.45)),
    ]

    def frame_present(low, high):
        return any(all(abs(a - c) <= 1e-9 for a, c in zip(box.low, low)) and
                   all(abs(a - c) <= 1e-9 for a, c in zip(box.high, high))
                   for box in building.structural_chunks.get("shell", ()))

    r2_match = (all(frame_present(low, high) for low, high in r2_frame) and
                abs(swept_s[0] - r2_leaf_s[0]) <= 1e-9 and
                abs(swept_s[1] - r2_leaf_s[1]) <= 1e-9 and
                abs(left.slide - (-1.64)) <= 1e-9 and abs(right.slide - 1.64) <= 1e-9)
    return {
        "assumed_door_matches_r2": r2_match,
        "r2_assumed_leaf_s": r2_leaf_s,
        "leaf_swept_s": swept_s,
        "leaf_swept_u_total": [union_low[0], union_high[0]],
        "leaf_swept_z": [union_low[2], union_high[2]],
        "leaf_vs_fixed_frame_gap_m": frame_gap,
        "leaf_vs_plaque_gap_m": min_distance_to("school.plaque.SIGN03"),
        "leaf_vs_pilaster_gap_m": min_distance_to("school.pilaster.front"),
        "leaf_vs_portal_jamb_gap_m": min(
            (box_distance(union_low, union_high, r["box"]["low"], r["box"]["high"])
             for r in find("school.portal.D0", "door_trim")
             if r["notes"].startswith("jamb_")), default=float("inf")),
        "leaf_top_z_vs_head_plate_bottom_z_abut_m": abs(union_high[2] - head_plate_bottom),
        "leaf_sweep_vs_A1_surround_u_gap_m": None if a1_u is None else a1_u - union_high[0],
        "leaf_sweep_vs_C1b_surround_u_gap_m": None if c1b_u is None else union_low[0] - c1b_u,
        "leaf_swept_u_open": [[12.26, 13.86], [17.14, 18.74]],
        "slide_delta_m": [-1.64, 1.64],
        "limits": ("Idealized geometric clearances only. In particular the 0.001 m "
                   "plaque-to-leaf plane gap is NOT installation safety clearance."),
        "nominal_geometric_only": True,
        "code_compliance_claimed": False,
        "plaque_gap_is_nominal_only": True,
        "nominal_plaque_plane_gap_m": 0.001,
    }


def verify_school_motion(building):
    leaves = list(building.leaves)
    obstacles = _obstacles(building)
    report = {
        "method": ("continuous swept AABB envelope: exact axis-aligned translation sweep "
                   "for sliding leaves; analytical corner/derivative-zero angle extrema "
                   "over the closed rotation interval for hinged leaves"),
        "continuous_envelope": True,
        "sampled_poses_used": False,
        "obstacle_count": len(obstacles),
        "structural_obstacle_count": sum(1 for o in obstacles if o["category"] == "structure"),
        "facade_obstacle_count": sum(1 for o in obstacles if o["category"] == "facade"),
        "furniture_obstacle_count": sum(1 for o in obstacles if o["category"] == "furniture"),
        "nominal_geometric_only": True,
        "code_compliance_claimed": False,
        "transparent_glass_panes_are_visual_markers_only": True,
        "leaves": {},
        "overlaps": [],
        "pairwise_leaf_overlaps": [],
        "limitations": [
            "Idealized model geometry only; no installation tolerance, hardware product, "
            "fire, egress, accessibility or code compliance is established.",
            "Conservative swept AABB envelopes can be larger than the true swept volume; "
            "passing this proof is sufficient for no positive-volume intersection, not a "
            "claim of aesthetic/hardware clearance.",
            "Door thresholds are 0.01 m high plates inside the openings; the capsule check "
            "in stage 6 must confirm navigation, which is not proved here.",
            "Transparent glass panes (alpha < 1) are rendering/visibility markers only; "
            "the nominal 1 mm plaque-to-leaf plane gap is idealized spacing, not a compliance margin.",
        ],
    }
    for leaf in leaves:
        data = envelope_for_leaf(leaf)
        clearance = _leaf_clearance(leaf, obstacles)
        data.update(clearance)
        report["leaves"][leaf.id] = data
        for overlap in clearance["overlaps"]:
            report["overlaps"].append({"leaf": leaf.id, **overlap})

    # Pairwise leaf envelopes (simultaneous operation cannot interpenetrate).
    for i, a in enumerate(leaves):
        for b in leaves[i + 1:]:
            for pa in a.parts:
                alow, ahigh = swept_part_bounds(a, pa)
                for pb in b.parts:
                    blow, bhigh = swept_part_bounds(b, pb)
                    if positive_overlap(alow, ahigh, blow, bhigh):
                        report["pairwise_leaf_overlaps"].append({
                            "a": a.id, "b": b.id,
                            "a_material": pa.material, "b_material": pb.material,
                        })

    d0_leaves = [l for l in leaves if l.interaction_id == "school_entry"]
    h0_leaves = [l for l in leaves if l.interaction_id == "school_rear_door"]
    e1_leaves = [l for l in leaves if l.interaction_id == "school_egress_door"]
    report["d0"] = _d0_detail(building, d0_leaves, obstacles) if d0_leaves else None
    if h0_leaves:
        h0_inside = []
        h0_margins = []
        for leaf in h0_leaves:
            inside, margins = _zone_containment(leaf, (23.90, 14.30, 26.50, 15.50))
            h0_inside.append(inside)
            h0_margins.append(margins)
        report["h0"] = {
            "clearance_zone_xy": [23.90, 14.30, 26.50, 15.50],
            "sweeps_inside_zone": all(h0_inside),
            "zone_margins_m": h0_margins,
            "inward_swing": True,
            "limits": ("Assumed inward swing into hall_f0 because stage 1 did not freeze H0 "
                       "swing direction/hinge side/frame; stage 4 furniture must keep the zone empty."),
        }
    if e1_leaves:
        e1 = e1_leaves[0]
        inside, margins = _zone_containment(e1, (14.40, 14.30, 15.61, 15.50))
        env = envelope_for_leaf(e1)["swept_envelope"]
        report["e1"] = {
            "clearance_zone_xy": [14.40, 14.30, 15.61, 15.50],
            "sweep_inside_zone": inside,
            "zone_margins_m": margins,
            "swept_envelope": env,
            "inward_swing": True,
            "exterior_projection_m": 0.0,
            "limits": ("Inward swing avoids platform/railing sweep; outside platform/railings "
                       "and stage-6 navigation/egress compliance are not verified here."),
        }
    report["d0_door_count"] = len(d0_leaves)
    report["h0_leaf_count"] = len(h0_leaves)
    report["e1_leaf_count"] = len(e1_leaves)
    report["clear"] = not report["overlaps"] and not report["pairwise_leaf_overlaps"]
    return report
