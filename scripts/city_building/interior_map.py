"""P1 shader ray-box interior mapping records, portal quads and face atlases.

This module builds an opt-in, export-time description for every exterior
window and verified exterior entrance of the concrete public halls
(library-hall and market-hall).  Each opening is resolved to its adjacent
room(s) on the matching floor; windows crossing a room boundary are segmented
exactly and registered per segment.  Each room/floor gets one stable
``interior_map_<room>_f<floor>`` material, one 3x2 six-face atlas rendered
offline with Blender EEVEE, and one or more opaque non-colliding portal quads.
Opaque, non-movable or unbacked shell openings are recorded as excluded instead
of receiving arbitrary placeholder geometry.

The pure ``build_interior_map_spec`` helper is importable without Blender; the
atlas rendering helper imports Blender only when called during ``export``.
The ``-Z`` floor cell is captured from an isolated floor-surface layer so
furniture and ceiling fixtures are never orthographically projected onto the
floor atlas face; wall and ceiling cells keep the full-scene capture.
"""

from array import array
import json
import math
import struct
import zlib

from .geometry import Box


INTERIOR_MAP_VERSION = 2
ATLAS_COLUMNS = 3
ATLAS_ROWS = 2
ATLAS_CELL = 256
# Inward-hinged street doors (market service entry) close just inside the
# wall inner face (leaf rear around y=0.203 m for 0.2 m walls).  Place the
# opaque portal behind that leaf so a closed wooden door still occludes the
# mapping, while its glass panel and the open doorway reveal it.
PORTAL_DEPTH_BEHIND_WALL_M = .11
PORTAL_THICKNESS_M = .004
PORTAL_JAMB_EXTENSION_M = .01
TARGET_BUILDINGS = {"library-hall", "market-hall"}
RESIDENTIAL_BUILDINGS = {"mixed-use", "walkup"}
PUBLIC_HALL_BUILDINGS = {"library-hall", "market-hall"}
DISPLAY_WINDOW_POLICY = "transparent-display-window"
BALCONY_DOOR_POLICY = "transparent-glazed-balcony-door"
CIRCULATION_ROOM_ID = "landing"
FACE_ORDER = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
# The -Z atlas cell must show only the room's floor surface.  Floor finishes
# top out near +0.004 m, rugs at +0.012 m and floor mats at +0.014 m above the
# floor plane, so floor capture isolates upward-facing geometry inside this
# thin slab and leaves all lights active for the baked floor shading.  Ceiling
# fixtures, furniture and wall linings above the slab cannot project onto the
# floor cell.  Infinigen mesh assets participate only when they are floor
# coverings (rugs); furniture assets such as tables/chairs are excluded.
FLOOR_CAPTURE_BELOW_TOL_M = .02
FLOOR_CAPTURE_MAX_RELIEF_M = .02
FLOOR_CAPTURE_MIN_UP_Z = .5
FLOOR_CAPTURE_ASSET_MATERIALS = frozenset({"infinigen_rug"})


def floor_capture_polygon_selected(world_vertices, world_normal, floor_z,
                                   *, below_tol=FLOOR_CAPTURE_BELOW_TOL_M,
                                   max_relief=FLOOR_CAPTURE_MAX_RELIEF_M,
                                   min_up_z=FLOOR_CAPTURE_MIN_UP_Z):
    """Return whether a world-space polygon belongs to the floor surface layer."""
    if float(world_normal[2]) <= min_up_z:
        return False
    low, high = floor_z - below_tol, floor_z + max_relief
    return all(low <= float(vertex[2]) <= high for vertex in world_vertices)


def floor_capture_object_allowed(materials):
    """Allow floor-covering mesh assets (rugs), excluding furniture assets."""
    assets = [name for name in materials if name.startswith("infinigen_")]
    return not assets or all(name in FLOOR_CAPTURE_ASSET_MATERIALS for name in assets)


def floor_capture_polygon_indices(world_vertices, polygons, floor_z):
    """Return indices of polygons in the floor layer for one mesh.

    ``polygons`` yields ``(vertex_indices, world_normal)`` pairs.
    """
    return [index for index, (indices, normal) in enumerate(polygons)
            if floor_capture_polygon_selected(
                [world_vertices[vertex] for vertex in indices], normal, floor_z)]


def material_name(room, floor=0):
    return f"interior_map_{room}_f{floor}"


def atlas_name(room, floor=0):
    return f"city_im_{room}_f{floor}.png"


def _has_wall(building, axis, line, span, floor):
    z = floor * building.h
    for wall in building.walls:
        if wall.get("axis") != axis or abs(float(wall.get("line", 0.0)) - line) > 1e-6:
            continue
        if abs(float(wall.get("z", 0.0)) - z) > .05:
            continue
        lo, hi = wall.get("span", (0.0, 0.0))
        if min(hi, span[1]) - max(lo, span[0]) > 1e-6:
            return True
    return False


def _room_box(building, room):
    floor = int(room["floor"])
    t = building.t
    x0, y0, x1, y1 = (float(v) for v in room["xy"])
    raw_x0, raw_y0, raw_x1, raw_y1 = x0, y0, x1, y1
    if _has_wall(building, "y", raw_x0, (raw_y0, raw_y1), floor):
        x0 += t / 2
    if _has_wall(building, "y", raw_x1, (raw_y0, raw_y1), floor):
        x1 -= t / 2
    if _has_wall(building, "x", raw_y0, (raw_x0, raw_x1), floor):
        y0 += t / 2
    if _has_wall(building, "x", raw_y1, (raw_x0, raw_x1), floor):
        y1 -= t / 2
    z0 = floor * building.h
    z1 = z0 + building.h - building.rules["slab"]
    return [x0, y0, z0], [x1, y1, z1]


def _door_occlusion(building, wall, a, b, z_low, z_high):
    axis, line = wall["axis"], float(wall["line"])
    matched = []
    glass = False
    movable = False
    street = False
    for leaf in building.leaves:
        if leaf.chunk != "shell":
            continue
        # Shell door leaves whose opening lies on an exterior wall are the
        # verified occluders.  Street entrances and glazed balcony doors share
        # the shell chunk; interior doors live in their floor chunks and stay
        # excluded from exterior opening occlusion.
        hit = False
        for part in leaf.parts:
            pl, ph = part.low, part.high
            if axis == "x":
                along, cross = (pl[0], ph[0]), (pl[1], ph[1])
            else:
                along, cross = (pl[1], ph[1]), (pl[0], ph[0])
            if min(along[1], b) - max(along[0], a) <= 1e-6:
                continue
            if min(cross[1], line + .35) - max(cross[0], line - .35) <= 1e-6:
                continue
            if min(ph[2], z_high) - max(pl[2], z_low) <= 1e-6:
                continue
            hit = True
            if part.material in ("shop_glass", "glass"):
                glass = True
        if hit:
            matched.append(leaf.id)
            street |= bool(leaf.street)
            movable |= bool(leaf.slide or leaf.turn or leaf.slide_z)
    allowed = bool(matched) and (glass or movable)
    if not matched:
        policy = "no-verified-door-occluder"
    elif glass and movable and not street:
        policy = BALCONY_DOOR_POLICY
    elif glass:
        policy = "transparent-glazed-entrance"
    elif movable:
        policy = "opaque-movable-occluding-entrance"
    else:
        policy = "opaque-fixed-door"
    return dict(leaves=sorted(set(matched)), transparent=glass, movable=movable,
                allowed=allowed, policy=policy)


def _circulation_rooms(building):
    """Derive the residential core/stair zone from the generator floor plan.

    ``Building.common_bounds`` is the same circulation rectangle used by
    ``check_zoning``, the visibility cells (``landing{i}``) and the lighting
    schedule.  Adding it as a mapping room lets exterior windows/entrances
    that open into the real stair/lobby geometry use a rendered proxy instead
    of an arbitrary or missing interior.  Public halls keep their original
    room list unchanged.
    """
    if getattr(building, "building_type", None) not in RESIDENTIAL_BUILDINGS:
        return []
    common_bounds = getattr(building, "common_bounds", None)
    if common_bounds is None:
        raise ValueError("residential interior map requires circulation common_bounds")
    existing = {(room["id"], int(room["floor"])) for room in building.rooms}
    if (CIRCULATION_ROOM_ID, 0) in existing:
        raise ValueError("circulation room id collides with an authored room")
    rooms = []
    for floor in range(int(building.floors)):
        xy = tuple(float(v) for v in common_bounds(floor))
        if len(xy) != 4 or not all(math.isfinite(v) for v in xy):
            raise ValueError(f"floor {floor}: invalid circulation bounds")
        x0, y0, x1, y1 = xy
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError(f"floor {floor}: empty circulation bounds")
        for room in building.rooms:
            if int(room["floor"]) != floor:
                continue
            rx0, ry0, rx1, ry1 = (float(v) for v in room["xy"])
            if min(x1, rx1) - max(x0, rx0) > 1e-6 and min(y1, ry1) - max(y0, ry0) > 1e-6:
                raise ValueError(f"floor {floor}: circulation zone overlaps {room['id']}")
        rooms.append(dict(
            id=CIRCULATION_ROOM_ID, use="circulation", floor=floor, xy=xy,
            connects="street" if floor == 0 else f"stair{floor - 1}",
            zone_provenance=dict(zone="circulation", source="Building.common_bounds")))
    return rooms


def _opening_segments(building, wall, opening, rooms_by_floor):
    a, b, low, high, kind = opening
    axis, line = wall["axis"], float(wall["line"])
    floor = int(round(float(wall["z"]) / building.h))
    candidates = []
    for room in rooms_by_floor.get(floor, ()):
        x0, y0, x1, y1 = (float(v) for v in room["xy"])
        if axis == "x":
            if abs(y0 - line) <= 1e-6:
                inward = 1
            elif abs(y1 - line) <= 1e-6:
                inward = -1
            else:
                continue
            along = (x0, x1)
        else:
            if abs(x0 - line) <= 1e-6:
                inward = 1
            elif abs(x1 - line) <= 1e-6:
                inward = -1
            else:
                continue
            along = (y0, y1)
        lo, hi = max(a, along[0]), min(b, along[1])
        if hi - lo <= 1e-6:
            continue
        candidates.append((lo, hi, inward, room))
    if not candidates:
        return [], "no-adjacent-room"
    if len({item[2] for item in candidates}) != 1:
        return [], "ambiguous-room-side"
    candidates.sort(key=lambda item: (item[0], item[1], item[3]["id"]))
    for (_, s1, _, _), (t0, _, _, _) in zip(candidates, candidates[1:]):
        if abs(t0 - s1) <= 1e-6:
            continue
        if t0 < s1:
            return [], "overlapping-room-segments"
        return [], "gap-between-room-segments"
    if candidates[0][0] > a + 1e-6 or candidates[-1][1] < b - 1e-6:
        return [], "opening-not-covered-by-rooms"
    return candidates, None


def interior_map_scope_error(building):
    """Return why a building is outside the documented mapping scope, else None.

    Supported forms: concrete library-hall wing, concrete market-hall linear
    (P1) and concrete sidewall-exhaust mixed-use / walk-up residential
    buildings (P1R).  Legacy/compact public forms and roof-shafts residential
    variants are rejected explicitly instead of emitting a partial portal set.
    """
    building_type = getattr(building, "building_type", None)
    profile = getattr(building, "profile", None)
    form = getattr(building, "form", None)
    if building_type not in TARGET_BUILDINGS | RESIDENTIAL_BUILDINGS:
        return ("--interior-map requires a concrete library-hall wing, concrete "
                "market-hall linear, concrete mixed-use or concrete walkup package")
    if profile != "concrete":
        return (f"--interior-map requires the concrete profile for {building_type} "
                f"(got {profile})")
    if building_type == "library-hall" and form != "wing":
        return ("--interior-map supports only the P1 concrete library-hall wing "
                f"(got library form {form or 'unknown'})")
    if building_type == "market-hall" and form != "linear":
        return ("--interior-map supports only the P1 concrete market-hall linear "
                f"(got market form {form or 'legacy'})")
    if building_type in RESIDENTIAL_BUILDINGS:
        if getattr(building, "use_shafts", False):
            return ("--interior-map supports only the residential sidewall exhaust "
                    f"form (got roof-shafts for {building_type})")
        if getattr(building, "passenger_lift", None) is not None:
            return ("--interior-map does not support the passenger-lift residential "
                    f"variant ({building_type})")
    return None


def build_interior_map_spec(building):
    """Return deterministic mapping data, or None when out of scope."""
    if interior_map_scope_error(building) is not None:
        return None
    residential = getattr(building, "building_type", None) in RESIDENTIAL_BUILDINGS
    rooms_by_floor = {}
    for room in [*building.rooms, *_circulation_rooms(building)]:
        rooms_by_floor.setdefault(int(room["floor"]), []).append(room)
    room_data = {}
    excluded = []
    doors = []
    order = 0
    for wall in building.walls:
        if wall.get("owner") != "shell":
            continue
        floor = int(round(float(wall["z"]) / building.h))
        if floor not in rooms_by_floor:
            continue
        thickness = float(wall.get("thickness", building.t))
        for opening_index, (a, b, low, high, kind) in enumerate(wall.get("openings", ())):
            opening_id = f"{wall['id']}:{kind}:{opening_index}"
            z_low = float(wall["z"]) + float(low)
            z_high = float(wall["z"]) + float(high)
            if kind not in ("window", "door", "display_window"):
                excluded_entry = dict(opening=opening_id, wall=wall["id"], kind=kind,
                                      reason="unsupported-opening-kind")
                if residential:
                    excluded_entry["visible_effect"] = (
                        "opaque-louvered-vent-keeps-real-slats-no-interior-visible"
                        if kind == "vent" else "shell-opening-remains-unmapped")
                excluded.append(excluded_entry)
                continue
            occlusion = None
            display_policy = None
            if kind == "door":
                occlusion = _door_occlusion(building, wall, float(a), float(b), z_low, z_high)
                if not occlusion["allowed"]:
                    excluded_entry = dict(opening=opening_id, wall=wall["id"], kind=kind,
                                          reason=occlusion["policy"])
                    if residential:
                        excluded_entry["visible_effect"] = (
                            "shell-door-remains-unmapped-no-placeholder")
                    excluded.append(excluded_entry)
                    continue
                doors.append(dict(
                    opening=opening_id, wall=wall["id"], floor=floor,
                    rect=[round(float(a), 6), round(z_low, 6),
                          round(float(b), 6), round(z_high, 6)],
                    **occlusion))
            elif kind == "display_window":
                # Shop display glass is a transparent shell pane: keep it and
                # the walking/collision geometry unchanged, and place the room
                # proxy behind the pane like a wide window.
                display_policy = DISPLAY_WINDOW_POLICY
            segments, reason = _opening_segments(
                building, wall, (float(a), float(b), float(low), float(high), kind),
                rooms_by_floor)
            if not segments:
                excluded_entry = dict(opening=opening_id, wall=wall["id"], kind=kind,
                                      reason=reason)
                if residential:
                    excluded_entry["visible_effect"] = (
                        "shell-opening-remains-unmapped-no-placeholder")
                excluded.append(excluded_entry)
                continue
            total = len(segments)
            for seg_index, (seg_a, seg_b, inward, room) in enumerate(segments):
                room_floor = int(room["floor"])
                key = (room_floor, room["id"])
                box_min, box_max = _room_box(building, room)
                mat = material_name(room["id"], room_floor)
                atlas = atlas_name(room["id"], room_floor)
                along_min, along_max = ((box_min[0], box_max[0])
                                        if wall["axis"] == "x"
                                        else (box_min[1], box_max[1]))
                lo = seg_a - (PORTAL_JAMB_EXTENSION_M if abs(seg_a - float(a)) <= 1e-6 else 0.0)
                hi = seg_b + (PORTAL_JAMB_EXTENSION_M if abs(seg_b - float(b)) <= 1e-6 else 0.0)
                lo, hi = max(along_min, lo), min(along_max, hi)
                bottom = max(box_min[2], z_low - PORTAL_JAMB_EXTENSION_M)
                top = min(box_max[2], z_high + PORTAL_JAMB_EXTENSION_M)
                if hi - lo <= .02 or top - bottom <= .02:
                    excluded.append(dict(opening=opening_id, wall=wall["id"], kind=kind,
                                         reason="degenerate-portal"))
                    continue
                plane = (float(wall["line"]) +
                         inward * (thickness / 2 + PORTAL_DEPTH_BEHIND_WALL_M))
                cross_lo, cross_hi = sorted((plane, plane + inward * PORTAL_THICKNESS_M))
                if wall["axis"] == "x":
                    box = Box((lo, cross_lo, bottom), (hi, cross_hi, top), mat)
                else:
                    box = Box((cross_lo, lo, bottom), (cross_hi, hi, top), mat)
                if not (box.high[0] > box.low[0] and box.high[1] > box.low[1]
                        and box.high[2] > box.low[2]):
                    excluded.append(dict(opening=opening_id, wall=wall["id"], kind=kind,
                                         reason="degenerate-portal"))
                    continue
                entry = room_data.get(key)
                if entry is None:
                    provenance = dict(building_type=building.building_type,
                                      profile=building.profile, seed=building.seed)
                    if room.get("zone_provenance"):
                        provenance.update(room["zone_provenance"])
                    entry = dict(
                        room=room["id"], floor=room_floor, use=room.get("use"),
                        material=mat, atlas=atlas,
                        box_min=[round(v, 6) for v in box_min],
                        box_max=[round(v, 6) for v in box_max],
                        openings=[], portals=[],
                        provenance=provenance,
                        _portals=[])
                    room_data[key] = entry
                opening_meta = dict(
                    id=opening_id, kind=kind, wall=wall["id"],
                    segment=seg_index, segment_count=total,
                    span=[round(seg_a, 6), round(seg_b, 6)],
                    rect=[round(seg_a, 6), round(z_low, 6),
                          round(seg_b, 6), round(z_high, 6)])
                portal_meta = dict(
                    opening=opening_id, segment=seg_index, segment_count=total,
                    kind=kind, wall=wall["id"], axis=wall["axis"], inward=inward,
                    span=[round(seg_a, 6), round(seg_b, 6)],
                    low=[round(v, 6) for v in box.low],
                    high=[round(v, 6) for v in box.high])
                policy = occlusion["policy"] if occlusion is not None else display_policy
                if policy is not None:
                    opening_meta["occlusion"] = policy
                    portal_meta["occlusion"] = policy
                entry["openings"].append(opening_meta)
                entry["portals"].append(portal_meta)
                entry["_portals"].append((order, box))
                order += 1
    if not room_data:
        return None
    rooms = []
    boxes = []
    for key in sorted(room_data):
        entry = room_data[key]
        portals = sorted(entry.pop("_portals"), key=lambda item: item[0])
        boxes.extend(box for _, box in portals)
        rooms.append(entry)
    if residential:
        feature = "p1r-residential-windows-entrances-display-and-balcony"
        limitations = [
            "P1R covers resolved exterior windows, transparent display windows, verified glazed entrance/balcony doors and the generator common_bounds circulation core of concrete mixed-use and walk-up buildings; opaque vents and unbacked/occluded holes are excluded.",
            "The circulation landing proxy renders the real stair/lobby geometry from Building.common_bounds; rooms without exterior openings get no atlas.",
            "The atlas is an offline Blender EEVEE render of the authored room faces; details omitted by that capture are not represented.",
            "Single-sided wall geometry, collision, door motion and baked lightmaps are unchanged.",
        ]
    else:
        feature = "p1-all-exterior-windows-and-verified-entrances"
        limitations = [
            "P1 covers all resolved exterior windows and verified exterior entrances of the concrete library-hall and market-hall; interior doors and unbacked/occluded holes are excluded.",
            "The atlas is an offline Blender EEVEE render of the authored room faces; details omitted by that capture are not represented.",
            "Single-sided wall geometry, collision, door motion and baked lightmaps are unchanged.",
        ]
    return dict(
        schema=INTERIOR_MAP_VERSION,
        kind="shader-ray-box-interior-map",
        feature=feature,
        atlas_layout=dict(columns=ATLAS_COLUMNS, rows=ATLAS_ROWS, cell_size=ATLAS_CELL,
                          face_order=list(FACE_ORDER)),
        rooms=rooms,
        boxes=boxes,
        doors=doors,
        excluded=excluded,
        limitations=limitations,
    )


def public_spec(spec):
    """Return the JSON-safe portion of a spec (without geometry boxes)."""
    return {key: value for key, value in spec.items() if key != "boxes"}


def runtime_text(spec):
    lines = [
        f"GEFS_INTERIOR_MAP {INTERIOR_MAP_VERSION}",
        f"atlas {ATLAS_COLUMNS} {ATLAS_ROWS} {ATLAS_CELL}",
    ]
    for room in spec["rooms"]:
        box_min = " ".join(f"{v:.6f}" for v in room["box_min"])
        box_max = " ".join(f"{v:.6f}" for v in room["box_max"])
        lines.append(f"room {room['material']} {int(room['floor'])} "
                     f"{box_min} {box_max} {room['atlas']}")
    return "\n".join(lines) + "\n"


def write_json(spec, path):
    path.write_text(json.dumps(public_spec(spec), indent=2) + "\n", encoding="ascii")


def _write_png(path, width, height, rgba):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    stride = width * 4
    rows = b"".join(b"\0" + rgba[i:i + stride] for i in range(0, len(rgba), stride))
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    path.write_bytes(png)


def _face_camera(room, face):
    (mn, mx) = room["box_min"], room["box_max"]
    cx, cy, cz = ((mn[i] + mx[i]) / 2 for i in range(3))
    eps = .02
    dx, dy, dz = mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]
    if face == "+X":
        loc, fwd, up, width, height = (mn[0] + eps, cy, cz), (1, 0, 0), (0, 0, 1), dy, dz
    elif face == "-X":
        loc, fwd, up, width, height = (mx[0] - eps, cy, cz), (-1, 0, 0), (0, 0, 1), dy, dz
    elif face == "+Y":
        loc, fwd, up, width, height = (cx, mn[1] + eps, cz), (0, 1, 0), (0, 0, 1), dx, dz
    elif face == "-Y":
        loc, fwd, up, width, height = (cx, mx[1] - eps, cz), (0, -1, 0), (0, 0, 1), dx, dz
    elif face == "+Z":
        loc, fwd, up, width, height = (cx, cy, mn[2] + eps), (0, 0, 1), (0, 1, 0), dx, dy
    else:
        loc, fwd, up, width, height = (cx, cy, mx[2] - eps), (0, 0, -1), (0, 1, 0), dx, dy
    return loc, fwd, up, width, height


def _ortho_camera(scene, room, face, cell):
    import bpy
    from mathutils import Matrix, Vector
    loc, fwd, up, width, height = _face_camera(room, face)
    loc, fwd, up = Vector(loc), Vector(fwd), Vector(up)
    right = fwd.cross(up)
    mat = Matrix(((right.x, up.x, -fwd.x, loc.x),
                  (right.y, up.y, -fwd.y, loc.y),
                  (right.z, up.z, -fwd.z, loc.z),
                  (0.0, 0.0, 0.0, 1.0)))
    camera_data = bpy.data.cameras.new(f"IMCam{face}")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = max(width, height)
    camera_data.clip_start = .01
    camera_data.clip_end = 50.0
    camera = bpy.data.objects.new(f"IMCam{face}", camera_data)
    scene.collection.objects.link(camera)
    camera.matrix_world = mat
    scene.camera = camera
    # Match the rendered aspect to the face so scaling to the square cell
    # maps every face coordinate to the full cell without empty margins.
    if width >= height:
        scene.render.resolution_x = cell
        scene.render.resolution_y = max(1, round(cell * height / width))
    else:
        scene.render.resolution_y = cell
        scene.render.resolution_x = max(1, round(cell * width / height))
    return camera


def _floor_capture_selection(obj, floor_z):
    """Return selected polygon indices for an object's floor-surface layer."""
    from mathutils import Vector
    materials = [material.name for material in obj.data.materials
                 if material is not None]
    if not floor_capture_object_allowed(materials):
        return []
    matrix = obj.matrix_world
    corners = [matrix @ Vector(corner) for corner in obj.bound_box]
    if not corners:
        return []
    low = floor_z - FLOOR_CAPTURE_BELOW_TOL_M
    high = floor_z + FLOOR_CAPTURE_MAX_RELIEF_M
    corner_z = [corner.z for corner in corners]
    if max(corner_z) < low or min(corner_z) > high:
        return []
    rotation = matrix.to_3x3()
    world_vertices = [matrix @ vertex.co for vertex in obj.data.vertices]
    polygons = [(tuple(polygon.vertices), rotation @ polygon.normal)
                for polygon in obj.data.polygons]
    return floor_capture_polygon_indices(world_vertices, polygons, floor_z)


def _activate_floor_capture(bpy, scene, floor_z):
    """Isolate floor-layer geometry for one floor; lights stay active.

    Activation is transactional: any failure restores every previously hidden
    source object and removes only the temporary objects/meshes created for
    this capture before re-raising the original exception.
    """
    import bmesh
    restore = []
    temporary = []
    created_meshes = []
    try:
        for obj in list(bpy.data.objects):
            if obj.type != "MESH":
                continue
            selected = _floor_capture_selection(obj, floor_z)
            if not selected:
                restore.append((obj, obj.hide_render))
                obj.hide_render = True
                continue
            if len(selected) == len(obj.data.polygons):
                continue
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                chosen = set(selected)
                unwanted = [bm.faces[index] for index in range(len(bm.faces))
                            if index not in chosen]
                bmesh.ops.delete(bm, geom=unwanted, context="FACES")
                mesh = bpy.data.meshes.new(f"{obj.data.name}_floor_capture")
                created_meshes.append(mesh)
                bm.to_mesh(mesh)
            finally:
                bm.free()
            for material in obj.data.materials:
                mesh.materials.append(material)
            temp = bpy.data.objects.new(mesh.name, mesh)
            temporary.append(temp)
            temp.matrix_world = obj.matrix_world.copy()
            scene.collection.objects.link(temp)
            restore.append((obj, obj.hide_render))
            obj.hide_render = True
    except BaseException as error:
        try:
            _restore_floor_capture(bpy, restore, temporary, created_meshes)
        except Exception as cleanup_error:  # noqa: BLE001 - keep original error
            if hasattr(error, "add_note"):
                error.add_note(f"floor capture cleanup failed: {cleanup_error!r}")
        raise
    return restore, temporary


def _restore_floor_capture(bpy, restore, temporary, meshes=None):
    """Restore hidden flags and delete the capture's temporary data only.

    Cleanup is idempotent: re-running it after success does not touch source
    objects or source meshes, and already-removed temporary datablocks are
    ignored.  ``meshes`` lists temporary mesh datablocks that may exist before
    their temporary object was created.
    """
    errors = []
    for obj, hidden in restore:
        try:
            obj.hide_render = hidden
        except ReferenceError:
            continue
        except Exception as exc:  # noqa: BLE001 - finish cleanup before raising
            errors.append(exc)
    temp_meshes = list(meshes) if meshes is not None else []
    if meshes is None:
        for obj in temporary:
            try:
                temp_meshes.append(obj.data)
            except ReferenceError:
                continue
    for obj in temporary:
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except ReferenceError:
            continue
        except Exception as exc:  # noqa: BLE001 - finish cleanup before raising
            errors.append(exc)
    for mesh in temp_meshes:
        try:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        except ReferenceError:
            continue
        except Exception as exc:  # noqa: BLE001 - finish cleanup before raising
            errors.append(exc)
    if errors:
        raise errors[0]
    restore.clear()
    temporary.clear()


def render_interior_map_atlases(spec, out, scene):
    """Render six faces per mapped room/floor with Blender EEVEE into 3x2 PNG atlases."""
    if not spec:
        return
    import bpy
    if scene.world is None:
        scene.world = bpy.data.worlds.new("InteriorMapWorld")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    if background:
        background.inputs[0].default_value = (0.08, 0.09, 0.11, 1.0)
        background.inputs[1].default_value = 1.0
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    cell = spec["atlas_layout"]["cell_size"]
    width = cell * spec["atlas_layout"]["columns"]
    height = cell * spec["atlas_layout"]["rows"]
    floor_capture = None
    try:
        for room in spec["rooms"]:
            atlas = bytearray(width * height * 4)
            floor_z = float(room["box_min"][2])
            for index, face in enumerate(FACE_ORDER):
                floor_face = face == "-Z"
                if floor_face:
                    if floor_capture is None or floor_capture[0] != floor_z:
                        if floor_capture is not None:
                            previous = floor_capture
                            floor_capture = None
                            _restore_floor_capture(bpy, previous[1], previous[2])
                        floor_capture = (floor_z,
                                         *_activate_floor_capture(bpy, scene, floor_z))
                elif floor_capture is not None:
                    previous = floor_capture
                    floor_capture = None
                    _restore_floor_capture(bpy, previous[1], previous[2])
                camera = _ortho_camera(scene, room, face, cell)
                tmp = out / f"_interior_map_tmp_{room['material']}_{index}.png"
                try:
                    scene.render.filepath = str(tmp)
                    bpy.ops.render.render(write_still=True)
                    image = bpy.data.images.load(str(tmp), check_existing=False)
                    try:
                        image.scale(cell, cell)
                        pixels = array("f", [0.]) * (cell * cell * 4)
                        image.pixels.foreach_get(pixels)
                    finally:
                        bpy.data.images.remove(image)
                    col, row = index % spec["atlas_layout"]["columns"], index // spec["atlas_layout"]["columns"]
                    # Blender pixel rows are bottom-up; the atlas PNG and shader
                    # use top-down rows within each cell.
                    for y in range(cell):
                        src = (cell - 1 - y) * cell * 4
                        dst = ((row * cell + y) * width + col * cell) * 4
                        for x in range(cell * 4):
                            value = pixels[src + x]
                            atlas[dst + x] = max(0, min(255, round(value * 255.0)))
                finally:
                    bpy.data.objects.remove(camera, do_unlink=True)
                    tmp.unlink(missing_ok=True)
            _write_png(out / room["atlas"], width, height, atlas)
    finally:
        if floor_capture is not None:
            active = floor_capture
            floor_capture = None
            _restore_floor_capture(bpy, active[1], active[2])
