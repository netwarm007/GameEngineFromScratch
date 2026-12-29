"""Offline room/window/furniture mapping for later static interior capture.

This module only derives a deterministic JSON description from an already
generated building. It does not add or modify any GEFS runtime resource,
capture, lighting-bake or update pipeline: the baseline runtime has no
interior mapping/cubemap resource contract, so the mapping is an offline,
future-input artifact only.
"""

MAPPING_VERSION = 1
EYE_HEIGHT_M = 1.6


def _span_overlap(a, b, c, d, eps=1e-6):
    return min(b, d) - max(a, c) > eps


def _room_opening_links(room, wall, opening, wall_t):
    axis, line = wall["axis"], wall["line"]
    a, b = opening[0], opening[1]
    x0, y0, x1, y1 = room["xy"]
    tol = wall_t * 1.5 + 1e-6
    if axis == "x":
        edge = abs(line - y0) <= tol or abs(line - y1) <= tol
        return edge and _span_overlap(a, b, x0, x1)
    edge = abs(line - x0) <= tol or abs(line - x1) <= tol
    return edge and _span_overlap(a, b, y0, y1)


def build_interior_mapping(building):
    interior = getattr(building, "interior", None)
    if interior is None:
        return None
    h = building.h
    slab = building.rules["slab"]
    wall_t = building.t
    rooms_by_key = {(r["id"], r["floor"]): r for r in building.rooms}
    items_by_room = {}
    for item in interior["items"]:
        items_by_room.setdefault((item["room"], item["floor"]), []).append(item)
    summary_by_room = {(r["room"], r["floor"]): r for r in interior["rooms"]}

    opening_map = {"windows": [], "doors": []}
    for wall in building.walls:
        level = int(round(wall["z"] / h))
        for a, b, low, high, kind in wall["openings"]:
            if kind not in ("window", "door"):
                continue
            linked = []
            for key, room in rooms_by_key.items():
                if room["floor"] != level:
                    continue
                if _room_opening_links(room, wall, (a, b, low, high, kind), wall_t):
                    linked.append(key[0])
            record = dict(
                id=f"{wall['id']}:{kind}:{len(opening_map['windows' if kind == 'window' else 'doors'])}",
                kind=kind, wall=wall["id"], floor=level,
                axis=wall["axis"], line=round(wall["line"], 6),
                span=[round(a, 6), round(b, 6)],
                z_rel=[round(low, 6), round(high, 6)],
                z_abs=[round(wall["z"] + low, 6), round(wall["z"] + high, 6)],
                rooms=sorted(linked),
            )
            opening_map["windows" if kind == "window" else "doors"].append(record)

    room_records = []
    for (room_id, floor), summary in sorted(summary_by_room.items(),
                                              key=lambda kv: (kv[0][1], kv[0][0])):
        room = rooms_by_key.get((room_id, floor))
        if room is None:
            continue
        x0, y0, x1, y1 = tuple(room["xy"])
        z_floor = floor * h
        z_ceiling = z_floor + h - slab
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        anchors = [dict(id=f"{room_id}:f{floor}:center",
                        position=[round(cx, 4), round(cy, 4),
                                  round(z_floor + EYE_HEIGHT_M, 4)],
                        look_at=[round(cx, 4), round(cy + 1.0, 4),
                                 round(z_floor + 1.2, 4)])]
        if x1 - x0 >= 3.0:
            inset = min(1.6, (x1 - x0) / 3)
            for side, ax in (("west", x0 + inset), ("east", x1 - inset)):
                anchors.append(dict(
                    id=f"{room_id}:f{floor}:{side}",
                    position=[round(ax, 4), round(cy, 4),
                              round(z_floor + EYE_HEIGHT_M, 4)],
                    look_at=[round(cx, 4), round(cy, 4), round(z_floor + 1.2, 4)]))
        elif y1 - y0 >= 3.0:
            inset = min(1.6, (y1 - y0) / 3)
            for side, ay in (("south", y0 + inset), ("north", y1 - inset)):
                anchors.append(dict(
                    id=f"{room_id}:f{floor}:{side}",
                    position=[round(cx, 4), round(ay, 4),
                              round(z_floor + EYE_HEIGHT_M, 4)],
                    look_at=[round(cx, 4), round(cy, 4), round(z_floor + 1.2, 4)]))
        room_items = items_by_room.get((room_id, floor), [])
        room_records.append(dict(
            id=room_id, floor=floor, use=room.get("use", room_id),
            rect=[round(v, 6) for v in (x0, y0, x1, y1)],
            inner=[round(x0 + wall_t / 2, 6), round(y0 + wall_t / 2, 6),
                   round(x1 - wall_t / 2, 6), round(y1 - wall_t / 2, 6)],
            z_floor=round(z_floor, 6), z_ceiling=round(z_ceiling, 6),
            pieces=summary["pieces"], collision_pieces=summary["collision_pieces"],
            kinds=list(summary["kinds"]),
            asset_instances=sorted({item["asset"] for item in room_items
                                    if item.get("asset")}),
            windows=[w["id"] for w in opening_map["windows"]
                     if room_id in w["rooms"] and w["floor"] == floor],
            doors=[d["id"] for d in opening_map["doors"]
                   if room_id in d["rooms"] and d["floor"] == floor],
            capture_anchors=anchors,
        ))

    return dict(
        schema=MAPPING_VERSION,
        status="offline-prototype-input",
        design=interior["design"],
        units="m",
        axes="building-local XYZ, Z up",
        building=dict(
            building_type=getattr(building, "building_type", None),
            form=getattr(building, "form", None),
            profile=getattr(building, "profile", None),
            seed=getattr(building, "seed", None),
            floors=building.floors, storey_height=round(h, 6),
            slab=round(slab, 6), wall=round(wall_t, 6),
            extent=[round(building.w, 6),
                    round(getattr(building, "depth", 0.0), 6)],
        ),
        eye_height_m=EYE_HEIGHT_M,
        rooms=room_records,
        windows=opening_map["windows"],
        doors=opening_map["doors"],
        capture_contract=dict(
            consumption="offline future input for static indoor capture only",
            runtime_changes=False,
            runtime_reader=None,
            required_resources=[
                "exported building.blend / OpenGEX chunks + baked textures",
                "this room/window/furniture mapping",
                "a future generalized room-aware static capture pipeline",
            ],
        ),
        gaps=[
            "Baseline GEFS runtime has no interior mapping/cubemap resource or capture pipeline; no runtime capture, update or streaming contract is implemented or claimed here.",
            "Room/window mapping is derived geometrically for the library and linear market prototypes only and must be generalized/validated before reuse for other building types, L-shape wings or re-authored layouts.",
            "Capture anchors are suggested eye-level positions from room bounds, not a final composition, lighting, exposure or occlusion study.",
            "Offline Blender renders are local evidence only and are not native Viewer/streaming acceptance.",
        ],
    )
