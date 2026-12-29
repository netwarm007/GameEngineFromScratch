"""Blender-independent building package metadata."""

from .layout import DEPTH


DOOR_FRAMES = (1, 13, 37, 61, 85)


def building_metadata(building, chunks):
    """Return the JSON data written by the Blender package exporter."""
    b = building
    depth = getattr(b, "depth", DEPTH)
    footprint_rects = getattr(b, "footprint_rects", [(0, 0, b.w, depth)])
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in footprint_rects)
    floor_packages = [
        dict(level=i, elevation=i * b.h, base=f"floor{i}",
             detail=f"detail{i}" if b.chunks.get(f"detail{i}") else None,
             use=("civic_assembly" if b.building_type == "market-hall" and i == 1 else
                  "public_market" if b.building_type == "market-hall" else
                  "library_study" if b.building_type == "library-hall" and i == 1 else
                  "library_reading" if b.building_type == "library-hall" else
                  "residential" if b.building_type == "walkup" or i else "shops_and_lobby"),
             circulation=f"landing{i}", gross_area_m2=round(area, 2),
             common_area_m2=round((b.common_bounds(i)[2] - b.common_bounds(i)[0]) *
                                  (b.common_bounds(i)[3] - b.common_bounds(i)[1]), 2))
        for i in range(b.floors)
    ]
    return dict(
        version=3 if hasattr(b, "primary_entry") else 2 if b.building_type == "walkup" else 1,
        id=("walkup_sample" if b.building_type == "walkup" else
            "market_hall_sample" if b.building_type == "market-hall" else
            "library_hall_sample" if b.building_type == "library-hall" else "mixed_use_sample"),
        **({"building_type": b.building_type} if b.building_type != "mixed-use" else {}),
        **({"exterior_design": b.exterior_design} if hasattr(b, "exterior_design") else {}),
        **({"roof": b.roof_profile} if hasattr(b, "roof_profile") else {}),
        profile=b.profile, construction=b.rules,
        **({"stalls": b.stalls} if hasattr(b, "stalls") else {}),
        seed=b.seed, units="m", axes="XYZ_Z_up", footprint=(b.w, depth),
        **({"footprint_rects": footprint_rects, "form": b.form} if hasattr(b, "form") else {}),
        street_doors=b.street_doors,
        door_animation=dict(frames=DOOR_FRAMES, fps=24,
                            leaves=[dict(id=l.id, interaction=l.interaction_id, owner=l.chunk, pivot=l.pivot,
                                         slide=l.slide, turn=l.turn,
                                         **({"slide_z": l.slide_z} if l.slide_z else {})) for l in b.leaves]),
        entries=[dict(x=(a + c) / 2, y=0, floor=0, span=(a, c), height=top,
                      use=(("market_primary" if i == b.primary_entry else "market_service")
                           if b.building_type == "market-hall" and hasattr(b, "primary_entry") else
                           "market" if b.building_type == "market-hall" else
                           ("library_primary" if i == b.primary_entry else "library_secondary")
                           if b.building_type == "library-hall" else
                           "residential" if b.building_type == "walkup" or i == 1 else "shop"))
                 for i, (a, c, _, top, _) in enumerate(b.street_entries)],
        chunks=chunks, floors=floor_packages, stairs=b.stairs, walls=b.walls,
        balconies=b.balconies, vents=b.vents, shafts=b.shafts, rear_escape=b.escape,
        **({"vegetation": [placement.record()
                           for placement in getattr(b, "vegetation", ())]}
           if getattr(b, "vegetation", None) else {}),
        circulation=[dict(id=f"landing{i}", floor=i, xy=b.common_bounds(i),
                          connects=(["street"] if i == 0 else [f"stair{i - 1}"]) +
                          ([f"stair{i}"] if i + 1 < b.floors else []))
                     for i in range(b.floors)],
        rooms=b.rooms,
        **({"facade": b.facade_summary}
           if getattr(b, "facade_summary", None) is not None else {}),
        **({"interior": b.interior_summary}
           if getattr(b, "interior_summary", None) is not None else {}),
        **({"interior_mapping": b.interior_mapping}
           if getattr(b, "interior_mapping", None) is not None else {}))
