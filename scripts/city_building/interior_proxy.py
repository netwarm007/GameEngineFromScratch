"""Low-detail geometry interior proxy for two-layer public-hall streaming.

The proxy is a reduced set of existing interior boxes (structural walls,
floor/ceiling finishes, room wall finishes, large furniture boxes) embedded in
the always-resident ``shell`` chunk as ``proxy_*`` nodes. The Viewer draws it
only while no real interior floor chunk is resident and omits it as soon as
the real interior is attached, so it never overlaps or hides the real floor.

This is a geometry fallback proxy, NOT shader/ray-box interior mapping and
not a claim that omitted geometry exists at runtime. Infinigen mesh assets,
small details and the interior doors are intentionally not replicated; no
collision, lights, baked lightmaps or visibility cells are emitted for it.
"""

from collections import Counter

from .appearance import SURFACES
from .geometry import Box


PROXY_VERSION = 1
PROXY_MIN_EXTENT_M = 0.45


def _extent(box):
    return max(hi - lo for lo, hi in zip(box.low, box.high))


def _is_opaque(box):
    surface = SURFACES.get(box.material)
    if surface is None:
        return False
    return surface[4] >= 1


def build_interior_proxy(building, min_extent=PROXY_MIN_EXTENT_M):
    """Return deterministic reduced-detail boxes derived from real interior data."""
    boxes = []
    for floor in range(building.floors):
        for source in (f"floor{floor}", f"detail{floor}"):
            for box in building.chunks.get(source, ()):
                if not isinstance(box, Box) or not _is_opaque(box):
                    continue
                if _extent(box) < min_extent:
                    continue
                boxes.append(box)
        for box in building.finishes.get(f"floor{floor}", ()):
            if not isinstance(box, Box) or not _is_opaque(box):
                continue
            if _extent(box) < min_extent:
                continue
            boxes.append(box)
    return boxes


def interior_proxy_summary(building, boxes, min_extent=PROXY_MIN_EXTENT_M):
    """Describe the proxy contents and its explicit non-claims for metadata."""
    material_counts = Counter(box.material for box in boxes)
    assets = sum(
        1
        for floor in range(building.floors)
        for source in (f"floor{floor}", f"detail{floor}")
        for item in building.chunks.get(source, ())
        if not isinstance(item, Box)
    )
    return dict(
        schema=PROXY_VERSION,
        kind="geometry-interior-proxy",
        runtime_nodes="shell chunk GeometryNode names prefixed node_proxy_",
        runtime_switch=(
            "Viewer draws proxy nodes only while Level()<0 and neither floor0 nor "
            "floor1 is resident; real interior residency omits the proxy nodes from "
            "the published scene"
        ),
        min_extent_m=min_extent,
        box_count=len(boxes),
        material_counts=dict(sorted(material_counts.items())),
        source_chunks={f"floor{i}": f"floor{i}, detail{i}, finishes floor{i}"
                       for i in range(building.floors)},
        omitted_mesh_assets=assets,
        collision=False,
        lights="same floor fixture list exported to shell as proxy_lamp_* nodes; "
               "Viewer binds them only while the proxy is shown",
        collisions=False,
        limitations=[
            "Geometry proxy reduced by a maximum-extent filter; it is not shader or "
            "ray-box interior mapping.",
            "Infinigen mesh assets, small details and interior door leaves are omitted; "
            "this is not the complete authored interior.",
            "Proxy has no collision bodies, baked lightmaps or visibility cells; "
            "it is only a distant/unloaded presentation fallback.",
        ],
    )
