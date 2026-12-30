"""Pure-Python package export for the school prototype (no Blender required).

Writes the same runtime package contracts consumed by BuildingStream:
building.stream (v3 with rear_parallel), OpenGEX chunk files, building.json,
building.visibility and walks.txt. It intentionally does not generate a
.blend file, baked texture maps, lightmaps or rendered images; those remain
later-stage/optional Blender artifacts. A separate model_report.json carries
the full frozen-conformance and continuous door-sweep evidence.
"""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from .appearance import COLORS, SURFACES, texture_repeats
from .geometry import Box, mesh_data_for_boxes
from .metadata import DOOR_FRAMES, building_metadata
from .school_data import SCHOOL_MATERIAL_COLORS
from .visibility import Visibility, subtract


def _normalize(v):
    length = math.sqrt(sum(c * c for c in v))
    if length <= 1e-15:
        return (0.0, 0.0, 1.0)
    return tuple(c / length for c in v)


def _sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _transform_point(point, leaf, opened):
    x, y, z = point
    if not opened:
        return point
    px, py, pz = leaf.pivot
    dx, dy = x - px, y - py
    angle = leaf.turn
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rx = px + dx * cos_a - dy * sin_a
    ry = py + dx * sin_a + dy * cos_a
    return (rx + leaf.slide, ry, z + leaf.slide_z)


def _mesh_triangles(vertices, polygons):
    triangles = []
    for polygon in polygons:
        if len(polygon) == 3:
            triangles.append(tuple(polygon))
        elif len(polygon) == 4:
            a, b, c, d = polygon
            triangles.extend([(a, b, c), (a, c, d)])
        else:
            for i in range(1, len(polygon) - 1):
                triangles.append((polygon[0], polygon[i], polygon[i + 1]))
    return triangles


def _triangle_mesh_data(vertices, polygons, material, repeats, transform=None):
    """Return flat per-triangle arrays for an OGEX geometry node."""
    if transform is not None:
        vertices = [transform(v) for v in vertices]
    positions, normals, texcoords, tangents, indices = [], [], [], [], []
    repeat = repeats[material]
    for tri in _mesh_triangles(vertices, polygons):
        a, b, c = (vertices[i] for i in tri)
        normal = _normalize(_cross(_sub(b, a), _sub(c, a)))
        if material in ("door_wood", "frame", "wainscot") and abs(normal[2]) < .9:
            axis = (0.0, 0.0, 1.0)
        else:
            axis = (1.0, 0.0, 0.0) if abs(normal[0]) < .9 else (0.0, 1.0, 0.0)
        tangent = _normalize(tuple(axis[i] - normal[i] * _dot(axis, normal) for i in range(3)))
        bitangent = _cross(normal, tangent)
        first = len(positions)
        for point in (a, b, c):
            positions.append(point)
            normals.append(normal)
            texcoords.append((_dot(point, tangent) / repeat[0],
                              _dot(point, bitangent) / repeat[1]))
            tangents.append(tangent)
        indices.append((first, first + 1, first + 2))
    return positions, normals, texcoords, tangents, indices


def _material_definition(name):
    rgb = SCHOOL_MATERIAL_COLORS.get(name, COLORS[name])
    _, _, metal, rough, alpha = SURFACES[name]
    color = ", ".join(f"{n:.6f}" for n in rgb)
    return (f'Material $mat_{name} {{ Name {{string {{"{name}"}}}} '
            f'Color (attrib = "diffuse") {{float[3] {{{{{color}}}}}}} '
            f'Param (attrib = "metallic") {{float {{{metal:.6f}}}}} '
            f'Param (attrib = "roughness") {{float {{{rough:.6f}}}}} '
            f'Color (attrib = "opacity") {{float[3] {{{{{alpha:.6f}, {alpha:.6f}, {alpha:.6f}}}}}}} }}\n')


def _ogex_text(meshes, collision):
    """Render a list of mesh dicts to the GEFS OpenGEX subset used by chunks."""
    lines = ['Metric (key = "up") {string {"z"}}\n']
    materials = set()
    for mesh in meshes:
        name = mesh["name"]
        material = mesh["material"]
        if material not in materials:
            materials.add(material)
            lines.append(_material_definition(material))
        lines.append(f'GeometryNode $node_{name} {{ Name {{string {{"{name}"}}}} '
                     f'ObjectRef {{ref {{$mesh_{name}}}}} MaterialRef {{ref {{$mat_{material}}}}} }}\n')
        lines.append(f'GeometryObject $mesh_{name} {{ Mesh (primitive = "triangles") {{\n')
        for attr, count, vectors in (
                ("position", 3, mesh["positions"]),
                ("normal", 3, mesh["normals"]),
                ("texcoord", 2, mesh["texcoords"]),
                ("tangent", 3, mesh["tangents"])):
            rows = ",\n".join("{" + ", ".join(f"{n:.6f}" for n in vector) + "}" for vector in vectors)
            lines.append(f'VertexArray (attrib = "{attr}") {{float[{count}] {{{rows}}}}}\n')
        rows = ",\n".join("{" + ", ".join(map(str, tri)) + "}" for tri in mesh["indices"])
        lines.append(f'IndexArray {{unsigned_int32[3] {{{rows}}}}}\n}}\n')
        if collision and not name.startswith("finish_"):
            lines.append('Extension (applic = "MyGameEngine", type = "collision") {string {"bvhmesh"}}\n')
        lines.append("}\n")
    return "".join(lines)


def _bounds_from_meshes(meshes, extra=()):
    xs, ys, zs = [], [], []
    for mesh in meshes:
        for point in mesh["positions"]:
            xs.append(point[0])
            ys.append(point[1])
            zs.append(point[2])
    for low, high in extra:
        xs.extend([low[0], high[0]])
        ys.extend([low[1], high[1]])
        zs.extend([low[2], high[2]])
    if not xs:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _school_floor_finishes(building, level):
    zones = [
        (room["xy"], "school_tile" if room["use"] == "school_toilets"
         else "school_floor")
        for room in building.rooms if room["floor"] == level
    ]
    zones.append((building.common_bounds(level), "school_floor"))
    finishes = []
    for panel in building.deck_panels[level]:
        x0, y0, _ = panel.low
        x1, y1, z = panel.high
        remaining = [(x0, y0, x1, y1)]
        for (a, b, c, d), material in zones:
            for left, front, right, rear in remaining:
                low = (max(a, left), max(b, front), z - .001)
                high = (min(c, right), min(d, rear), z + .004)
                if high[0] - low[0] > 1e-5 and high[1] - low[1] > 1e-5:
                    finishes.append(Box(low, high, material))
            remaining = [
                piece for area in remaining for piece in subtract(area, (a, b, c, d))
            ]
        for left, front, right, rear in remaining:
            finishes.append(Box((left, front, z - .001),
                                (right, rear, z + .004), "vinyl"))
    return finishes


def export_school_package(building, out, *, street_doors=None):
    """Export the runtime package without Blender; return artifact path data."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    street_doors = building.street_doors if street_doors is None else street_doors
    repeats = texture_repeats()
    visibility = Visibility(building)

    # Group static boxes exactly like the Blender exporter so visibility batches
    # follow the same node naming convention.
    chunk_files = []
    chunk_records = []
    door_records = []
    for chunk, boxes in building.chunks.items():
        if chunk.startswith("detail"):
            continue
        grouped = defaultdict(list)
        for index, box in enumerate(boxes):
            pane = index if SURFACES[box.material][4] < 1 else None
            grouped[(box.material, visibility.owners(chunk, box), pane)].append(box)
        meshes = []
        for index, ((material, cells, pane), group) in enumerate(grouped.items()):
            base_name = f"{chunk}_b{index}" if cells or pane is not None else None
            name = f"{base_name or chunk}_{material}"
            vertices, polygons = mesh_data_for_boxes(group)
            positions, normals, texcoords, tangents, indices = _triangle_mesh_data(
                vertices, polygons, material, repeats)
            meshes.append(dict(name=name, material=material, positions=positions,
                               normals=normals, texcoords=texcoords, tangents=tangents,
                               indices=indices))
            if cells:
                visibility.batches.append((chunk, f"node_{name}", cells))
        grouped_finishes = defaultdict(list)
        finishes = list(building.finishes.get(chunk, ()))
        if building.building_type == "school" and chunk.startswith("floor"):
            level = int(chunk.removeprefix("floor"))
            finishes.extend(_school_floor_finishes(building, level))
        for box in finishes:
            grouped_finishes[(box.material, visibility.owners(chunk, box))].append(box)
        for index, ((material, cells), group) in enumerate(grouped_finishes.items()):
            name = f"finish_{chunk}_{index}"
            vertices, polygons = mesh_data_for_boxes(group)
            positions, normals, texcoords, tangents, indices = _triangle_mesh_data(
                vertices, polygons, material, repeats)
            meshes.append(dict(name=name, material=material, positions=positions,
                               normals=normals, texcoords=texcoords, tangents=tangents,
                               indices=indices))
            if cells:
                visibility.batches.append((chunk, f"node_{name}", cells))
        leaf_extra = []
        for leaf in building.leaves:
            if leaf.chunk != chunk:
                continue
            opened = (not leaf.street) or street_doors == "open"
            by_material = defaultdict(list)
            for part in leaf.parts:
                by_material[part.material].append(part)
            names = []
            for material, parts in by_material.items():
                name = f"{leaf.id}_{material}_static"
                vertices, polygons = mesh_data_for_boxes(parts)
                positions, normals, texcoords, tangents, indices = _triangle_mesh_data(
                    vertices, polygons, material, repeats,
                    transform=lambda point: _transform_point(point, leaf, opened))
                meshes.append(dict(name=name, material=material, positions=positions,
                                   normals=normals, texcoords=texcoords, tangents=tangents,
                                   indices=indices))
                names.append(name)
                xs = [p[0] for p in positions]
                ys = [p[1] for p in positions]
                zs = [p[2] for p in positions]
                leaf_extra.append(((min(xs), min(ys), min(zs)),
                                   (max(xs), max(ys), max(zs))))
            door_records.append((leaf, opened, names))
        collide = not chunk.startswith("detail")
        file_name = f"{chunk}.ogex"
        (out / file_name).write_text(_ogex_text(meshes, collide), encoding="ascii")
        chunk_files.append(file_name)
        aabb = _bounds_from_meshes(meshes, leaf_extra)
        chunk_records.append(dict(id=chunk, uri=file_name, aabb=aabb, collision=collide))

    b = building
    manifest = [
        "GEFS_BUILDING 3",
        f"building {b.w:.6f} {b.depth:.6f} {b.h:.6f} {b.floors}",
        f"core {b.left:.6f} {b.right:.6f} 8.000000 13.600000",
        f"entries {len(b.street_entries)} " +
        " ".join(f"{sum(entry[:2]) / 2:.6f}" for entry in b.street_entries),
        "entry_spans " + " ".join(f"{x:.6f}" for o in b.street_entries for x in o[:2]),
        f"primary_entry {b.primary_entry}",
        "footprint_rect " + " ".join(f"{n:.6f}" for n in b.footprint_rects[0]),
        "rear_parallel " + " ".join(f"{n:.6f}" for n in b.rear_parallel),
    ]
    for chunk in chunk_records:
        manifest.append(f"chunk {chunk['id']} {chunk['uri']} {int(chunk['collision'])}")
    for leaf, opened, names in door_records:
        motion = " ".join(f"{n:.8f}" for n in (*leaf.pivot, leaf.slide, leaf.turn))
        manifest.append(f"door {leaf.interaction_id} {leaf.chunk} {int(opened)} "
                        f"{motion} {len(names)} {' '.join(names)}")
    (out / "building.stream").write_text("\n".join(manifest) + "\n", encoding="ascii")
    visibility.write(out / "building.visibility")

    metadata = building_metadata(b, chunk_records)
    metadata["material_uv_repeat_m"] = repeats
    metadata["school_material_colors"] = {
        name: list(color) for name, color in SCHOOL_MATERIAL_COLORS.items()
    }
    metadata["package_export"] = {
        "mode": "headless_python_opgex",
        "blender_required": False,
        "blend_included": False,
        "texture_maps_included": False,
        "lightmaps_included": False,
        "stage3_modeling_status": (
            "formal_stage3_headless_exit_package; use Blender for full .blend/texture export"),
        "stage4_interior_status": b.modeling_report["stage4_interior_status"],
        "stage5_render_status": "blender_render_and_viewer_review_not_included",
        "stages_not_included": ["stage 5 Blender render/Viewer visual acceptance",
                                "stage 6 modular streaming acceptance"],
        "door_animation_frames": list(DOOR_FRAMES),
    }
    (out / "building.json").write_text(json.dumps(metadata, indent=2, default=list) + "\n",
                                       encoding="ascii")
    with (out / "walks.txt").open("w", encoding="ascii") as stream:
        for name, points in b.routes:
            stream.write(f"{name} {len(points)}\n")
            for point in points:
                stream.write(" ".join(f"{n:.6f}" for n in point) + "\n")

    report = dict(b.modeling_report)
    report["artifact_format"] = "headless_python_opgex"
    report["door_animation_frames"] = list(DOOR_FRAMES)
    report["facade_record_count"] = len(b.facade["records"])
    report["chunks"] = chunk_records
    report_bytes = json.dumps(report, indent=2, default=list) + "\n"
    (out / "model_report.json").write_text(report_bytes, encoding="ascii")

    artifacts = {}
    for name in sorted(path.name for path in out.iterdir()
                       if path.is_file() and path.name != "artifact_sha256.json"):
        artifacts[name] = {"sha256": _sha256(out / name), "bytes": (out / name).stat().st_size}
    (out / "artifact_sha256.json").write_text(json.dumps(artifacts, indent=2) + "\n",
                                              encoding="ascii")
    return {"out": str(out), "artifacts": artifacts}
