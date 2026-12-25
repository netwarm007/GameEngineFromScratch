"""Deterministic procedural vegetation generator (K-41 structure-first).

Consumes two locked, versioned specifications:

* ``vegetation_structure_spec.json`` (growth-structure brief) locks species
  morphology, trunk/branch hierarchy, proportions, canopy bounds, LOD policy,
  placement bounds, wind response and collision boundary.
* ``vegetation_appearance_spec.json`` (appearance brief) consumes the locked
  structure and only supplies canopy form wording, leaf/petal density, leaf
  sizes, seasonal palettes and bark/leaf roughness.

The generator never derives or edits structure from appearance fields: every
morphology decision below reads from the structure spec, while appearance only
chooses how many cards/blooms/leaves populate the already locked topology.
"""

import argparse
import bisect
import json
import math
import os
import random
import sys

import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_spec(name):
    with open(os.path.join(SCRIPT_DIR, name), "r", encoding="utf-8") as stream:
        return json.load(stream)


STRUCTURE_SPEC = _load_spec("vegetation_structure_spec.json")
APPEARANCE_SPEC = _load_spec("vegetation_appearance_spec.json")


def structure_for(species):
    return STRUCTURE_SPEC["species"][species]


def appearance_for(species):
    return APPEARANCE_SPEC["species"][species]


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    # Purge materials too: without this every LOD re-creates "Foliage.001"-style
    # duplicates and the OGEX material names drift between runs.
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material)


def make_material(name, color, roughness):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.roughness = roughness
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = (*color, 1.0)
        principled.inputs["Roughness"].default_value = roughness
    return material


def create_tapered_branch(start, end, r_start, r_end, vertices, material,
                          cap=False):
    start = Vector(start)
    end = Vector(end)
    delta = end - start
    length = delta.length
    if length <= 1e-6:
        return None
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=max(float(r_start), 1e-4),
        radius2=max(float(r_end), 1e-4),
        depth=length,
        end_fill_type="NGON" if cap else "NOTHING",
        location=(start + end) * 0.5,
    )
    obj = bpy.context.active_object
    obj.name = "Branch"
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = delta.to_track_quat("Z", "Y")
    if material:
        obj.data.materials.append(material)
    return obj


# Atlas layout shared with scripts/generate_material_textures.py: both
# atlases are NxN grids of cutout shapes; each card picks one cell.
ATLAS_CELLS = 4


def atlas_cell_uv(rng, cells=ATLAS_CELLS):
    inset = 1.0 / 256.0
    cell_x = rng.randrange(cells)
    cell_y = rng.randrange(cells)
    u0 = cell_x / cells + inset
    u1 = (cell_x + 1) / cells - inset
    v0 = 1.0 - (cell_y + 1) / cells + inset
    v1 = 1.0 - cell_y / cells - inset
    return u0, u1, v0, v1


def create_leaf_card(location, size, seed, material, atlas_cells=ATLAS_CELLS,
                     rotation_euler=None):
    """Double-sided leaf card: one quad whose UVs address one atlas cell.

    The card is built from two separate vertex sheets with opposite winding
    so exactly one face survives back-face culling from any view direction
    and the two sheets never share averaged normals.
    """
    rng = random.Random(seed)
    half_width = size * rng.uniform(0.45, 0.65)
    half_height = size * rng.uniform(0.85, 1.15)
    u0, u1, v0, v1 = atlas_cell_uv(rng, atlas_cells)

    vertices = [
        (-half_width, -half_height, 0.0),
        (half_width, -half_height, 0.0),
        (half_width, half_height, 0.0),
        (-half_width, half_height, 0.0),
        (-half_width, -half_height, 0.0),
        (half_width, -half_height, 0.0),
        (half_width, half_height, 0.0),
        (-half_width, half_height, 0.0),
    ]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5)]
    mesh = bpy.data.meshes.new("LeafCardMesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)] * 2
    for loop in mesh.loops:
        uv_layer.data[loop.index].uv = uvs[loop.vertex_index]

    card = bpy.data.objects.new("LeafCard", mesh)
    bpy.context.collection.objects.link(card)
    card.location = location
    card.rotation_euler = (
        rotation_euler
        if rotation_euler is not None
        else (
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
        )
    )
    if material:
        card.data.materials.append(material)
    return card


def create_ribbon(points, half_widths, material, u_range, v_range, side_axis,
                  name="Ribbon"):
    """Double-sided tapered ribbon along a polyline (grass blade, frond).

    Each point contributes a left/right pair on a front sheet and a separate
    left/right pair on a back sheet, so the two sides own independent normals
    and one always faces the camera after back-face culling.
    """
    points = [Vector(point) for point in points]
    count = len(points)
    side_hint = Vector(side_axis)
    sides = []
    for index in range(count):
        if index == 0:
            tangent = points[1] - points[0]
        elif index == count - 1:
            tangent = points[-1] - points[-2]
        else:
            tangent = points[index + 1] - points[index - 1]
        if tangent.length_squared < 1e-10:
            tangent = Vector((0.0, 0.0, 1.0))
        tangent.normalize()
        side = side_hint - tangent * side_hint.dot(tangent)
        if side.length_squared < 1e-8:
            side = tangent.cross(Vector((0.0, 1.0, 0.0)))
        if side.length_squared < 1e-8:
            side = tangent.cross(Vector((1.0, 0.0, 0.0)))
        side.normalize()
        sides.append(side)

    u0, u1 = u_range
    v0, v1 = v_range
    vertices = []
    uvs = []
    for index, point in enumerate(points):
        width = max(float(half_widths[index]), 0.0008)
        left = point + sides[index] * width
        right = point - sides[index] * width
        fraction = index / (count - 1) if count > 1 else 0.0
        v = v0 + (v1 - v0) * fraction
        vertices.extend(
            [tuple(left), tuple(right), tuple(left), tuple(right)]
        )
        uvs.extend([(u0, v), (u1, v), (u0, v), (u1, v)])

    faces = []
    for index in range(count - 1):
        fl, fr = 4 * index, 4 * index + 1
        nl, nr = 4 * (index + 1), 4 * (index + 1) + 1
        faces.append((fl, fr, nr, nl))
        bl, br = 4 * index + 2, 4 * index + 3
        bnl, bnr = 4 * (index + 1) + 2, 4 * (index + 1) + 3
        faces.append((bnl, bnr, br, bl))

    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv_layer.data[loop.index].uv = uvs[loop.vertex_index]
    ribbon = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ribbon)
    if material:
        ribbon.data.materials.append(material)
    return ribbon


def join_objects(objects, name):
    objects = [obj for obj in objects if obj is not None]
    if not objects:
        raise RuntimeError(f"no geometry generated for {name}")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    joined = bpy.context.active_object
    joined.name = name
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    bpy.context.view_layer.objects.active = joined
    joined.select_set(True)
    bpy.ops.object.shade_smooth()
    return joined


def clamp(value, low, high):
    return max(low, min(high, value))


def sample_polyline(points, t):
    """Position and tangent at normalised arc-length parameter t on a polyline."""
    lengths = []
    total = 0.0
    for index in range(len(points) - 1):
        segment = (points[index + 1] - points[index]).length
        lengths.append(segment)
        total += segment
    target = clamp(t, 0.0, 1.0) * total
    travelled = 0.0
    for index, segment in enumerate(lengths):
        if travelled + segment >= target or index == len(lengths) - 1:
            local = 0.0 if segment <= 1e-9 else (target - travelled) / segment
            local = clamp(local, 0.0, 1.0)
            position = points[index].lerp(points[index + 1], local)
            tangent = points[index + 1] - points[index]
            return position, tangent
        travelled += segment
    return points[-1].copy(), points[-1] - points[-2]


def weighted_choice(rng, anchors, cumulative, total):
    pick = rng.random() * total
    index = bisect.bisect_left(cumulative, pick)
    index = min(index, len(anchors) - 1)
    return anchors[index]


def build_cumulative(anchors):
    cumulative = []
    total = 0.0
    for anchor in anchors:
        total += anchor[2]
        cumulative.append(total)
    return cumulative, total


def ellipsoid_shapes():
    return {
        "ellipsoid",
        "wide-ellipsoid",
        "upright-ovoid",
        "ovoid",
        "broad-dome",
        "wind-swept-dome",
    }


def clamp_to_canopy(point, height, radius, canopy, center_x=0.0, margin=0.0):
    """Project a point into the structure-locked canopy envelope.

    ``margin`` reserves room for the extent of a leaf card or ribbon around
    its centre so the rendered geometry stays inside the locked bounds.
    """
    bottom = canopy["bottom_ratio"] * height + margin * 0.8
    top = canopy["top_ratio"] * height - margin * 0.8
    if top <= bottom:
        middle = (bottom + top) * 0.5
        bottom = top = middle
    shape = canopy["shape"]
    if shape in ellipsoid_shapes():
        rx = max(radius * canopy["spread_ratio"] - margin, 0.02 * radius)
        center_z = (bottom + top) * 0.5
        rz = max((top - bottom) * 0.5, 1e-4)
        x = point.x - center_x
        y = point.y
        z = point.z - center_z
        distance_sq = (x / rx) ** 2 + (y / rx) ** 2 + (z / rz) ** 2
        if distance_sq > 1.0:
            distance = math.sqrt(distance_sq)
            x /= distance
            y /= distance
            z /= distance
        return Vector((center_x + x, y, center_z + z))
    z = clamp(point.z, bottom, top)
    max_r = max(radius * canopy["spread_ratio"] * 0.98 - margin, 0.02 * radius)
    dx = point.x - center_x
    horizontal = math.hypot(dx, point.y)
    if horizontal > max_r and horizontal > 1e-9:
        scale = max_r / horizontal
        return Vector((center_x + dx * scale, point.y * scale, z))
    return Vector((point.x, point.y, z))


def ground_clamped_leaf(location, size, minimum_z):
    location = Vector(location)
    location.z = max(location.z, minimum_z)
    return location


# ---------------------------------------------------------------------------
# Family builders. Morphology, counts and proportions come from the structure
# spec; density, sizes and material parameters come from the appearance spec.
# ---------------------------------------------------------------------------

def build_shrub(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    canopy = spec["canopy"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    bark = make_material("Bark", look["bark_palette"], look["bark_roughness"])
    foliage = make_material(
        "Foliage", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []
    anchors = []

    density = spec["lod"]["branch_density"][lod_index]
    stem_count = max(1, spec["trunk"]["count"])
    primary_total = max(1, int(round(hierarchy["primary_count"] * density)))
    secondary_count = max(
        0, int(round(hierarchy["secondary_per_primary"] * max(density, 0.6)))
    )
    stem_base_radius = height * spec["trunk"]["radius_ratio"]
    taper = spec["trunk"]["taper_ratio"]
    stem_paths = []

    for stem_index in range(stem_count):
        azimuth = 2.0 * math.pi * stem_index / stem_count + rng.uniform(-0.3, 0.3)
        base_radius = radius * 0.08
        start = Vector(
            (math.cos(azimuth) * base_radius, math.sin(azimuth) * base_radius, 0.0)
        )
        reach = radius * rng.uniform(0.5, 0.78)
        end = Vector(
            (
                math.cos(azimuth) * reach,
                math.sin(azimuth) * reach,
                height * rng.uniform(0.42, 0.56),
            )
        )
        end = clamp_to_canopy(end, height, radius, canopy)
        mid = start.lerp(end, 0.5) + Vector((0.0, 0.0, height * 0.04))
        r0 = stem_base_radius * rng.uniform(0.85, 1.1)
        r1 = r0 * 0.62
        r2 = r0 * taper
        objects.append(
            create_tapered_branch(start, mid, r0, r1, 6, bark)
        )
        objects.append(
            create_tapered_branch(mid, end, r1, r2, 6, bark)
        )
        stem_paths.append((start, mid, end))

    for index in range(primary_total):
        stem_path = stem_paths[index % stem_count]
        t = rng.uniform(0.35, 0.95)
        if t < 0.5:
            start = stem_path[0].lerp(stem_path[1], t / 0.5)
        else:
            start = stem_path[1].lerp(stem_path[2], (t - 0.5) / 0.5)
        azimuth = index * 2.399963229728653 + rng.uniform(-0.35, 0.35)
        angle = math.radians(
            rng.uniform(*hierarchy["primary_angle_deg"])
        )
        length = radius * rng.uniform(*hierarchy["primary_length_ratio"])
        direction = Vector(
            (
                math.sin(angle) * math.cos(azimuth),
                math.sin(angle) * math.sin(azimuth),
                math.cos(angle),
            )
        )
        end = clamp_to_canopy(
            start + direction * length, height, radius, canopy
        )
        mid = start.lerp(end, 0.55) + Vector((0.0, 0.0, height * 0.03))
        mid = clamp_to_canopy(mid, height, radius, canopy)
        branch_radius = stem_base_radius * 0.42 * rng.uniform(0.85, 1.15)
        objects.append(
            create_tapered_branch(start, mid, branch_radius, branch_radius * 0.7,
                                  5, bark)
        )
        objects.append(
            create_tapered_branch(mid, end, branch_radius * 0.7,
                                  branch_radius * 0.32, 5, bark)
        )
        anchors.append((start, mid, (mid - start).length))
        anchors.append((mid, end, (end - mid).length))

        for secondary_index in range(secondary_count):
            t2 = rng.uniform(0.35, 0.92)
            secondary_start = (
                start.lerp(mid, t2 / 0.55)
                if t2 < 0.55
                else mid.lerp(end, (t2 - 0.55) / 0.45)
            )
            side = 1.0 if secondary_index % 2 == 0 else -1.0
            secondary_azimuth = azimuth + side * rng.uniform(0.7, 1.5)
            secondary_angle = math.radians(
                rng.uniform(*hierarchy["secondary_angle_deg"])
            )
            secondary_length = radius * rng.uniform(
                *hierarchy["secondary_length_ratio"]
            ) * (1.05 - 0.25 * t2)
            secondary_direction = Vector(
                (
                    math.sin(secondary_angle) * math.cos(secondary_azimuth),
                    math.sin(secondary_angle) * math.sin(secondary_azimuth),
                    math.cos(secondary_angle),
                )
            )
            secondary_end = clamp_to_canopy(
                secondary_start + secondary_direction * secondary_length,
                height,
                radius,
                canopy,
            )
            secondary_radius = branch_radius * 0.42
            objects.append(
                create_tapered_branch(
                    secondary_start,
                    secondary_end,
                    secondary_radius,
                    secondary_radius * 0.3,
                    4,
                    bark,
                )
            )
            anchors.append(
                (
                    secondary_start,
                    secondary_end,
                    (secondary_end - secondary_start).length * 1.5,
                )
            )

    cumulative, total = build_cumulative(anchors)
    card_count = look["leaf_cards"][lod_index]
    size_range = look["leaf_size_ratio"]
    for card_index in range(card_count):
        anchor = weighted_choice(rng, anchors, cumulative, total)
        t = rng.uniform(0.1, 1.0)
        location = anchor[0].lerp(anchor[1], t) + Vector(
            (
                rng.uniform(-1.0, 1.0) * radius * 0.07,
                rng.uniform(-1.0, 1.0) * radius * 0.07,
                rng.uniform(-1.0, 1.0) * height * 0.05,
            )
        )
        size = height * rng.uniform(*size_range)
        location = clamp_to_canopy(
            location, height, radius, canopy, margin=size * 1.15
        )
        location = ground_clamped_leaf(location, size, size * 1.15)
        objects.append(
            create_leaf_card(
                location,
                size,
                seed + 10000 * (lod_index + 1) + card_index * 13,
                foliage,
            )
        )

    return join_objects(objects, "VegetationShrub")


def build_broadleaf(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    canopy = spec["canopy"]
    hierarchy = spec["hierarchy"]
    trunk_spec = spec["trunk"]
    rng = random.Random(seed)

    bark = make_material(
        "TreeBark", look["bark_palette"], look["bark_roughness"]
    )
    foliage = make_material(
        "TreeFoliage", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []
    anchors = []

    lean = trunk_spec.get("lean_ratio", 0.0)
    center_x = lean * height * 0.6
    trunk_height = height * trunk_spec["height_ratio"]
    base_radius = height * trunk_spec["radius_ratio"]
    top_radius = base_radius * trunk_spec["taper_ratio"]

    def axis(z):
        fraction = z / height
        return Vector((lean * height * (fraction ** 1.8), 0.0, z))

    def trunk_radius_at(z_fraction):
        return base_radius + (top_radius - base_radius) * clamp(
            z_fraction / trunk_spec["height_ratio"], 0.0, 1.0
        )

    segments = 4
    previous_point = Vector((0.0, 0.0, 0.0))
    previous_radius = base_radius
    for segment in range(1, segments + 1):
        fraction = segment / segments
        z = trunk_height * fraction
        point = axis(z)
        point_radius = trunk_radius_at(z / height)
        objects.append(
            create_tapered_branch(
                previous_point, point, previous_radius, point_radius, 8, bark
            )
        )
        previous_point = point
        previous_radius = point_radius
    # Tapered leader spire closing the open top.
    objects.append(
        create_tapered_branch(
            previous_point,
            axis(height * 0.97),
            previous_radius,
            max(previous_radius * 0.15, 0.002),
            6,
            bark,
            cap=True,
        )
    )

    density = spec["lod"]["branch_density"][lod_index]
    primary_count = max(
        1, int(round(hierarchy["primary_count"] * density))
    )
    secondary_per_primary = max(
        1, int(round(hierarchy["secondary_per_primary"] * max(density, 0.55)))
    )
    tertiary_per_secondary = max(
        0, int(round(hierarchy.get("tertiary_per_secondary", 0) * max(density, 0.55)))
    )
    primary_low, primary_high = hierarchy["primary_height_ratio"]

    for index in range(primary_count):
        z_fraction = primary_low + (primary_high - primary_low) * (
            (index + 0.5) / primary_count
        ) + rng.uniform(-0.03, 0.03)
        z_fraction = clamp(z_fraction, primary_low, primary_high)
        start = axis(height * z_fraction)
        azimuth = index * 2.399963229728653 + rng.uniform(-0.3, 0.3)
        angle = math.radians(rng.uniform(*hierarchy["primary_angle_deg"]))
        length = radius * rng.uniform(*hierarchy["primary_length_ratio"])
        direction = Vector(
            (
                math.sin(angle) * math.cos(azimuth),
                math.sin(angle) * math.sin(azimuth),
                math.cos(angle),
            )
        )
        end = clamp_to_canopy(
            start + direction * length, height, radius, canopy, center_x
        )
        mid = start.lerp(end, 0.55) + Vector((0.0, 0.0, height * 0.025))
        mid = clamp_to_canopy(mid, height, radius, canopy, center_x)
        branch_radius = trunk_radius_at(z_fraction) * 0.55 * rng.uniform(0.85, 1.1)
        objects.append(
            create_tapered_branch(start, mid, branch_radius, branch_radius * 0.62,
                                  6, bark)
        )
        objects.append(
            create_tapered_branch(mid, end, branch_radius * 0.62,
                                  branch_radius * 0.3, 6, bark)
        )
        anchors.append((start, mid, (mid - start).length))
        anchors.append((mid, end, (end - mid).length))

        for secondary_index in range(secondary_per_primary):
            t2 = rng.uniform(0.35, 0.92)
            secondary_start = (
                start.lerp(mid, t2 / 0.55)
                if t2 < 0.55
                else mid.lerp(end, (t2 - 0.55) / 0.45)
            )
            side = 1.0 if secondary_index % 2 == 0 else -1.0
            secondary_azimuth = azimuth + side * rng.uniform(0.7, 1.5)
            secondary_angle = math.radians(
                rng.uniform(*hierarchy["secondary_angle_deg"])
            )
            secondary_length = radius * rng.uniform(
                *hierarchy["secondary_length_ratio"]
            ) * (1.1 - 0.35 * t2)
            secondary_direction = Vector(
                (
                    math.sin(secondary_angle) * math.cos(secondary_azimuth),
                    math.sin(secondary_angle) * math.sin(secondary_azimuth),
                    math.cos(secondary_angle),
                )
            )
            secondary_end = clamp_to_canopy(
                secondary_start + secondary_direction * secondary_length,
                height,
                radius,
                canopy,
                center_x,
            )
            secondary_radius = branch_radius * 0.42
            objects.append(
                create_tapered_branch(
                    secondary_start,
                    secondary_end,
                    secondary_radius,
                    secondary_radius * 0.32,
                    5,
                    bark,
                )
            )
            anchors.append(
                (
                    secondary_start,
                    secondary_end,
                    (secondary_end - secondary_start).length * 1.4,
                )
            )

            for tertiary_index in range(tertiary_per_secondary):
                t3 = rng.uniform(0.35, 0.95)
                tertiary_start = secondary_start.lerp(
                    secondary_end, t3
                )
                side3 = 1.0 if tertiary_index % 2 == 0 else -1.0
                tertiary_azimuth = secondary_azimuth + side3 * rng.uniform(0.6, 1.2)
                tertiary_angle = math.radians(rng.uniform(35.0, 62.0))
                tertiary_length = radius * rng.uniform(
                    *hierarchy["tertiary_length_ratio"]
                ) * (1.1 - 0.3 * t3)
                tertiary_direction = Vector(
                    (
                        math.sin(tertiary_angle) * math.cos(tertiary_azimuth),
                        math.sin(tertiary_angle) * math.sin(tertiary_azimuth),
                        math.cos(tertiary_angle),
                    )
                )
                tertiary_end = clamp_to_canopy(
                    tertiary_start + tertiary_direction * tertiary_length,
                    height,
                    radius,
                    canopy,
                    center_x,
                )
                tertiary_radius = max(secondary_radius * 0.45, 0.004)
                objects.append(
                    create_tapered_branch(
                        tertiary_start,
                        tertiary_end,
                        tertiary_radius,
                        tertiary_radius * 0.3,
                        4,
                        bark,
                    )
                )
                anchors.append(
                    (
                        tertiary_start,
                        tertiary_end,
                        (tertiary_end - tertiary_start).length * 1.9,
                    )
                )

    cumulative, total = build_cumulative(anchors)
    card_count = look["leaf_cards"][lod_index]
    size_range = look["leaf_size_ratio"]
    jitter = radius * 0.075
    for card_index in range(card_count):
        anchor = weighted_choice(rng, anchors, cumulative, total)
        t = rng.uniform(0.1, 1.0)
        location = anchor[0].lerp(anchor[1], t) + Vector(
            (
                rng.uniform(-1.0, 1.0) * jitter,
                rng.uniform(-1.0, 1.0) * jitter,
                rng.uniform(-1.0, 1.0) * jitter * 0.7,
            )
        )
        size = height * rng.uniform(*size_range)
        location = clamp_to_canopy(
            location, height, radius, canopy, center_x, margin=size * 1.15
        )
        location = ground_clamped_leaf(location, size, size * 1.15)
        objects.append(
            create_leaf_card(
                location,
                size,
                seed + 10000 * (lod_index + 1) + card_index * 17,
                foliage,
            )
        )

    return join_objects(objects, "VegetationBroadleafTree")


def build_conifer(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    canopy = spec["canopy"]
    hierarchy = spec["hierarchy"]
    trunk_spec = spec["trunk"]
    rng = random.Random(seed)

    bark = make_material(
        "ConiferBark", look["bark_palette"], look["bark_roughness"]
    )
    needles = make_material(
        "ConiferNeedles", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []

    trunk_height = height * trunk_spec["height_ratio"]
    base_radius = height * trunk_spec["radius_ratio"]
    top_radius = base_radius * trunk_spec["taper_ratio"]

    def trunk_radius_at(z):
        fraction = clamp(z / trunk_height, 0.0, 1.0)
        return base_radius + (top_radius - base_radius) * fraction

    segments = 4
    previous = Vector((0.0, 0.0, 0.0))
    previous_radius = base_radius
    for segment in range(1, segments + 1):
        fraction = segment / segments
        point = Vector((0.0, 0.0, trunk_height * fraction))
        point_radius = trunk_radius_at(point.z)
        objects.append(
            create_tapered_branch(
                previous, point, previous_radius, point_radius, 8, bark
            )
        )
        previous = point
        previous_radius = point_radius
    objects.append(
        create_tapered_branch(
            previous,
            Vector((0.0, 0.0, height)),
            previous_radius,
            0.002,
            6,
            bark,
            cap=True,
        )
    )

    density = spec["lod"]["branch_density"][lod_index]
    tiers = max(3, int(round(hierarchy["tiers"] * density)))
    branches_per_tier = max(3, int(round(hierarchy["primary_count"] * density)))
    frond_segments = int(hierarchy["frond_segments"])
    droop = hierarchy["frond_droop_ratio"]
    length_taper = hierarchy["length_taper"]
    spray_count = look["spray_counts"][lod_index]
    width_factor = look["frond_width_ratio"]

    bottom = canopy["bottom_ratio"]
    top_tier = 0.92
    width_profile = [0.25, 0.72, 0.85, 0.72, 0.16]

    for tier_index in range(tiers):
        tier_fraction = tier_index / (tiers - 1) if tiers > 1 else 0.0
        z_fraction = bottom + (top_tier - bottom) * tier_fraction + rng.uniform(
            -0.012, 0.012
        )
        z = height * clamp(z_fraction, bottom, 0.94)
        profile = max(0.06, (1.0 - tier_fraction) ** length_taper)
        tier_length = radius * profile * rng.uniform(0.88, 1.0)
        azimuth_offset = tier_index * 0.7 + rng.uniform(-0.2, 0.2)
        for branch_index in range(branches_per_tier):
            azimuth = (
                azimuth_offset
                + 2.0 * math.pi * branch_index / branches_per_tier
                + rng.uniform(-0.18, 0.18)
            )
            frond_length = tier_length * rng.uniform(0.82, 1.0)
            start = Vector(
                (
                    math.cos(azimuth) * trunk_radius_at(z) * 0.6,
                    math.sin(azimuth) * trunk_radius_at(z) * 0.6,
                    z,
                )
            )
            points = [start]
            for step in range(1, frond_segments + 1):
                fraction = step / frond_segments
                radial = frond_length * fraction
                point_z = z - frond_length * droop * (fraction ** 1.7)
                points.append(
                    clamp_to_canopy(
                        Vector(
                            (
                                math.cos(azimuth) * radial,
                                math.sin(azimuth) * radial,
                                point_z,
                            )
                        ),
                        height,
                        radius,
                        canopy,
                    )
                )
            half_widths = []
            for step in range(frond_segments + 1):
                fraction = step / frond_segments
                profile_index = fraction * (len(width_profile) - 1)
                low_index = int(math.floor(profile_index))
                high_index = min(low_index + 1, len(width_profile) - 1)
                blend = profile_index - low_index
                ratio = (
                    width_profile[low_index] * (1.0 - blend)
                    + width_profile[high_index] * blend
                )
                half_widths.append(
                    max(0.004, frond_length * width_factor * ratio)
                )
            side_axis = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
            objects.append(
                create_ribbon(
                    points,
                    half_widths,
                    needles,
                    (0.0, 1.0),
                    (0.0, 1.0),
                    side_axis,
                    name="ConiferFrond",
                )
            )
            for spray_index in range(spray_count):
                ts = rng.uniform(0.32, 0.95)
                anchor_point, _ = sample_polyline(points, ts)
                side_sign = 1.0 if spray_index % 2 == 0 else -1.0
                spray_azimuth = azimuth + side_sign * math.radians(
                    rng.uniform(*hierarchy["secondary_angle_deg"])
                )
                spray_length = frond_length * rng.uniform(
                    *hierarchy["secondary_length_ratio"]
                ) * (1.15 - 0.35 * ts)
                spray_points = [anchor_point]
                for step in range(1, 3):
                    fraction = step / 2.0
                    spray_points.append(
                        clamp_to_canopy(
                            Vector(
                                (
                                    anchor_point.x
                                    + math.cos(spray_azimuth)
                                    * spray_length
                                    * fraction,
                                    anchor_point.y
                                    + math.sin(spray_azimuth)
                                    * spray_length
                                    * fraction,
                                    anchor_point.z
                                    - frond_length * droop * 0.2 * fraction ** 1.5,
                                )
                            ),
                            height,
                            radius,
                            canopy,
                            margin=max(
                                0.004, spray_length * width_factor * 0.95
                            ),
                        )
                    )
                spray_widths = [
                    max(0.004, spray_length * width_factor * 0.18),
                    max(0.004, spray_length * width_factor * 0.95),
                    max(0.003, spray_length * width_factor * 0.14),
                ]
                spray_side = Vector(
                    (-math.sin(spray_azimuth), math.cos(spray_azimuth), 0.0)
                )
                objects.append(
                    create_ribbon(
                        spray_points,
                        spray_widths,
                        needles,
                        (0.0, 1.0),
                        (0.0, 1.0),
                        spray_side,
                        name="ConiferSpray",
                    )
                )

    return join_objects(objects, "VegetationConifer")


def build_grass(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    canopy = spec["canopy"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    blade_material = make_material(
        "GrassBlade", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []
    tillers = max(1, int(hierarchy["tillers"]))
    tiller_centers = []
    for index in range(tillers):
        azimuth = index * 2.399963229728653
        distance = radius * 0.42 * math.sqrt((index + 0.5) / tillers)
        tiller_centers.append(
            Vector(
                (
                    math.cos(azimuth) * distance,
                    math.sin(azimuth) * distance,
                    0.0,
                )
            )
        )

    blade_count = look["blade_counts"][lod_index]
    for blade_index in range(blade_count):
        center = tiller_centers[blade_index % tillers]
        base = center + Vector(
            (
                rng.uniform(-1.0, 1.0) * radius * 0.06,
                rng.uniform(-1.0, 1.0) * radius * 0.06,
                0.0,
            )
        )
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        blade_height = height * rng.uniform(*look["leaf_size_ratio"])
        lean = height * rng.uniform(*look["blade_lean_ratio"])
        lean = min(lean, max(0.0, radius * 0.95 - math.hypot(base.x, base.y)))
        half_width = height * rng.uniform(*look["blade_width_ratio"])
        lean_direction = Vector((math.cos(azimuth), math.sin(azimuth), 0.0))
        p0 = Vector((base.x, base.y, 0.0))
        p1 = p0 + lean_direction * (lean * 0.38) + Vector(
            (0.0, 0.0, blade_height * 0.62)
        )
        p2 = p0 + lean_direction * lean + Vector(
            (0.0, 0.0, blade_height * 0.88)
        )
        p1 = clamp_to_canopy(p1, height, radius, canopy)
        p2 = clamp_to_canopy(p2, height, radius, canopy)
        u0, u1, v0, v1 = atlas_cell_uv(rng)
        side_axis = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
        objects.append(
            create_ribbon(
                [p0, p1, p2],
                [half_width, half_width * 0.72, half_width * 0.14],
                blade_material,
                (u0, u1),
                (v0, v1),
                side_axis,
                name="GrassBlade",
            )
        )

    return join_objects(objects, "VegetationGrass")


def build_flower(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    stem_material = make_material(
        "FlowerStem", look["bark_palette"], look["bark_roughness"]
    )
    petal_material = make_material(
        "FlowerPetal", look["petal_palette"]["summer"], look["leaf_roughness"]
    )
    leaf_material = make_material(
        "GroundcoverLeaf", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []

    if hierarchy.get("basal_rosette"):
        rosette_count = look["rosette_cards"][lod_index]
        for leaf_index in range(rosette_count):
            azimuth = (
                2.0 * math.pi * leaf_index / max(1, rosette_count)
                + rng.uniform(-0.3, 0.3)
            )
            distance = radius * rng.uniform(0.12, 0.5)
            size = height * rng.uniform(*look["rosette_size_ratio"])
            location = Vector(
                (
                    math.cos(azimuth) * distance,
                    math.sin(azimuth) * distance,
                    max(height * 0.06, size * 0.55),
                )
            )
            location = clamp_to_canopy(
                location, height, radius, spec["canopy"], margin=size * 0.85
            )
            location = ground_clamped_leaf(location, size, size * 1.15)
            objects.append(
                create_leaf_card(
                    location,
                    size,
                    seed + 7000 + lod_index * 1000 + leaf_index * 19,
                    leaf_material,
                    rotation_euler=(
                        rng.uniform(0.55, 1.05),
                        rng.uniform(-0.25, 0.25),
                        azimuth,
                    ),
                )
            )

    bloom_count = look["bloom_counts"][lod_index]
    petal_count = look["petal_counts"][lod_index]
    stem_radius = max(0.007, height * 0.020)
    drooping = hierarchy.get("bloom_attachment") == "terminal-drooping"
    for bloom_index in range(bloom_count):
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        radial = radius * 0.62 * math.sqrt(rng.random())
        base = Vector((math.cos(azimuth) * radial, math.sin(azimuth) * radial, 0.0))
        stem_height = height * rng.uniform(*hierarchy["primary_length_ratio"])
        arch = math.radians(rng.uniform(*hierarchy["primary_angle_deg"]))
        arch_azimuth = rng.uniform(0.0, 2.0 * math.pi)
        top = Vector(
            (
                base.x + math.cos(arch_azimuth) * math.sin(arch) * stem_height,
                base.y + math.sin(arch_azimuth) * math.sin(arch) * stem_height,
                stem_height * math.cos(arch),
            )
        )
        head_margin = height * max(look["leaf_size_ratio"]) * 1.1
        top = clamp_to_canopy(
            top, height, radius, spec["canopy"], margin=head_margin
        )
        segments = 2 if (hierarchy.get("stem_segments", 1) >= 2 and arch > 0.03) else 1
        if segments == 2:
            mid = Vector(
                (
                    base.x
                    + math.cos(arch_azimuth) * math.sin(arch) * stem_height * 0.18,
                    base.y
                    + math.sin(arch_azimuth) * math.sin(arch) * stem_height * 0.18,
                    stem_height * 0.62,
                )
            )
            objects.append(
                create_tapered_branch(
                    base, mid, stem_radius, stem_radius * 0.72, 5, stem_material
                )
            )
            objects.append(
                create_tapered_branch(
                    mid, top, stem_radius * 0.72, stem_radius * 0.45, 5,
                    stem_material
                )
            )
        else:
            objects.append(
                create_tapered_branch(
                    base, top, stem_radius, stem_radius * 0.5, 5, stem_material
                )
            )

        for petal_index in range(petal_count):
            petal_angle = (
                2.0 * math.pi * petal_index / petal_count
                + rng.uniform(-0.08, 0.08)
            )
            size = height * rng.uniform(*look["leaf_size_ratio"])
            petal_location = Vector(
                (
                    top.x + math.cos(petal_angle) * size * 0.9,
                    top.y + math.sin(petal_angle) * size * 0.9,
                    top.z,
                )
            )
            if drooping:
                petal_location.z = top.z - size * 0.25
                tilt = rng.uniform(-1.35, -0.75)
            else:
                tilt = rng.uniform(-0.2, 0.45)
            petal_location.z = max(petal_location.z, size * 1.15)
            petal_location = clamp_to_canopy(
                petal_location,
                height,
                radius,
                spec["canopy"],
                margin=size * 1.15,
            )
            objects.append(
                create_leaf_card(
                    petal_location,
                    size,
                    seed + 9000 + lod_index * 10000 + bloom_index * 37 + petal_index,
                    petal_material,
                    rotation_euler=(tilt, 0.0, petal_angle - math.pi / 2.0),
                )
            )

    return join_objects(objects, "VegetationFlowers")


def build_fern(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    stem_material = make_material(
        "GroundcoverStem", look["bark_palette"], look["bark_roughness"]
    )
    leaf_material = make_material(
        "GroundcoverLeaf", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []

    density = spec["lod"]["branch_density"][lod_index]
    frond_count = max(1, int(round(hierarchy["fronds"] * density)))
    pinnae_pairs = look["pinnae_pairs_per_frond"][lod_index]
    rachis_radius = max(0.004, height * spec["trunk"]["radius_ratio"])

    for frond_index in range(frond_count):
        azimuth = (
            2.0 * math.pi * frond_index / frond_count + rng.uniform(-0.2, 0.2)
        )
        length = radius * rng.uniform(*hierarchy["primary_length_ratio"]) * 0.9
        start = Vector(
            (math.cos(azimuth) * radius * 0.06, math.sin(azimuth) * radius * 0.06,
             0.02)
        )
        peak = height * rng.uniform(0.82, 1.0)
        p1 = start + Vector(
            (math.cos(azimuth) * length * 0.40, math.sin(azimuth) * length * 0.40,
             peak)
        )
        p2 = start + Vector(
            (math.cos(azimuth) * length * 0.78, math.sin(azimuth) * length * 0.78,
             peak * rng.uniform(0.80, 0.94))
        )
        p3 = start + Vector(
            (math.cos(azimuth) * length, math.sin(azimuth) * length,
             height * rng.uniform(0.20, 0.34))
        )
        rachis_margin = rachis_radius * 2.0
        p1 = clamp_to_canopy(
            p1, height, radius, spec["canopy"], margin=rachis_margin
        )
        p2 = clamp_to_canopy(
            p2, height, radius, spec["canopy"], margin=rachis_margin
        )
        p3 = clamp_to_canopy(
            p3, height, radius, spec["canopy"], margin=rachis_margin
        )
        spine = [start, p1, p2, p3]
        objects.append(
            create_tapered_branch(
                start, p1, rachis_radius, rachis_radius * 0.7, 5, stem_material
            )
        )
        objects.append(
            create_tapered_branch(
                p1, p2, rachis_radius * 0.7, rachis_radius * 0.45, 5,
                stem_material
            )
        )
        objects.append(
            create_tapered_branch(
                p2, p3, rachis_radius * 0.45, rachis_radius * 0.2, 4,
                stem_material
            )
        )
        side = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
        for pair_index in range(pinnae_pairs):
            t = 0.16 + 0.80 * ((pair_index + 0.5) / pinnae_pairs)
            point, _ = sample_polyline(spine, t)
            for sign in (-1.0, 1.0):
                size = height * rng.uniform(*look["leaf_size_ratio"])
                location = point + side * sign * (size * 0.42) + Vector(
                    (0.0, 0.0, 0.004)
                )
                location = clamp_to_canopy(
                    location,
                    height,
                    radius,
                    spec["canopy"],
                    margin=size * 1.15,
                )
                location = ground_clamped_leaf(location, size, size * 1.15)
                direction_angle = math.atan2(side.y * sign, side.x * sign)
                objects.append(
                    create_leaf_card(
                        location,
                        size,
                        seed + 11000 + lod_index * 10000 + frond_index * 211
                        + pair_index * 2 + (0 if sign < 0 else 1),
                        leaf_material,
                        rotation_euler=(
                            rng.uniform(-0.55, 0.55),
                            rng.uniform(-0.45, 0.45),
                            direction_angle - math.pi / 2.0,
                        ),
                    )
                )

    return join_objects(objects, "VegetationFern")


def build_moss(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    stem_material = make_material(
        "GroundcoverStem", look["bark_palette"], look["bark_roughness"]
    )
    leaf_material = make_material(
        "GroundcoverLeaf", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []
    shoots = []

    density = spec["lod"]["branch_density"][lod_index]
    mound_count = max(1, int(round(hierarchy["mounds"] * max(density, 0.6))))
    shoots_per_mound = max(
        2, int(round(hierarchy["shoots_per_mound"] * max(density, 0.5)))
    )
    mound_radius = radius * 0.34
    for mound_index in range(mound_count):
        azimuth = mound_index * 2.399963229728653
        distance = radius * 0.58 * math.sqrt((mound_index + 0.5) / mound_count)
        center = Vector(
            (
                math.cos(azimuth) * distance,
                math.sin(azimuth) * distance,
                0.0,
            )
        )
        for shoot_index in range(shoots_per_mound):
            shoot_azimuth = rng.uniform(0.0, 2.0 * math.pi)
            shoot_radius = mound_radius * 0.82 * math.sqrt(rng.random())
            dome = max(
                0.0, 1.0 - (shoot_radius / mound_radius) ** 2
            ) ** 0.5
            shoot_height = height * dome * rng.uniform(0.72, 1.0)
            base = center + Vector(
                (
                    math.cos(shoot_azimuth) * shoot_radius,
                    math.sin(shoot_azimuth) * shoot_radius,
                    0.0,
                )
            )
            top = base + Vector(
                (
                    math.cos(shoot_azimuth) * shoot_height * 0.18,
                    math.sin(shoot_azimuth) * shoot_height * 0.18,
                    shoot_height,
                )
            )
            top = clamp_to_canopy(top, height, radius, spec["canopy"])
            shoot_radius_base = max(0.002, height * 0.035)
            objects.append(
                create_tapered_branch(
                    base, top, shoot_radius_base, shoot_radius_base * 0.5, 4,
                    stem_material
                )
            )
            shoots.append((base, top))

    card_count = look["leaf_cards"][lod_index]
    size_range = look["leaf_size_ratio"]
    for card_index in range(card_count):
        base, top = shoots[card_index % len(shoots)]
        t = rng.uniform(0.45, 1.05)
        location = base.lerp(top, min(1.0, t)) + Vector(
            (
                rng.uniform(-1.0, 1.0) * mound_radius * 0.28,
                rng.uniform(-1.0, 1.0) * mound_radius * 0.28,
                rng.uniform(-0.01, 0.02) * max(height, 0.05),
            )
        )
        size = height * rng.uniform(*size_range)
        location = clamp_to_canopy(
            location, height, radius, spec["canopy"], margin=size * 1.15
        )
        location = ground_clamped_leaf(location, size, size * 1.15)
        objects.append(
            create_leaf_card(
                location,
                size,
                seed + 13000 + lod_index * 10000 + card_index * 23,
                leaf_material,
            )
        )

    return join_objects(objects, "VegetationMoss")


def build_vine(species, seed, lod_index):
    spec = structure_for(species)
    look = appearance_for(species)
    height = spec["height"]
    radius = spec["radius"]
    hierarchy = spec["hierarchy"]
    rng = random.Random(seed)

    stem_material = make_material(
        "GroundcoverStem", look["bark_palette"], look["bark_roughness"]
    )
    leaf_material = make_material(
        "GroundcoverLeaf", look["palette"]["summer"], look["leaf_roughness"]
    )
    objects = []
    runner_paths = []

    density = spec["lod"]["branch_density"][lod_index]
    runner_count = max(1, int(round(hierarchy["runners"] * density)))
    stem_radius = max(0.003, height * spec["trunk"]["radius_ratio"])
    for runner_index in range(runner_count):
        azimuth = (
            2.0 * math.pi * runner_index / runner_count + rng.uniform(-0.22, 0.22)
        )
        length = radius * rng.uniform(*hierarchy["primary_length_ratio"]) * 0.9
        start = Vector(
            (math.cos(azimuth) * radius * 0.05, math.sin(azimuth) * radius * 0.05,
             0.02)
        )
        meander_phase = rng.uniform(0.0, 2.0 * math.pi)
        points = [start]
        steps = 4
        for step in range(1, steps + 1):
            fraction = step / steps
            radial = length * fraction
            lateral = math.sin(fraction * math.pi * 1.6 + meander_phase) * radius * 0.07 * fraction
            z = 0.02 + height * 0.5 * (fraction ** 1.8)
            point = Vector(
                (
                    math.cos(azimuth) * radial - math.sin(azimuth) * lateral,
                    math.sin(azimuth) * radial + math.cos(azimuth) * lateral,
                    z,
                )
            )
            point = clamp_to_canopy(point, height, radius, spec["canopy"])
            points.append(point)
        runner_paths.append(points)
        for step in range(steps):
            r_start = stem_radius * (1.0 - 0.55 * step / steps)
            r_end = stem_radius * (1.0 - 0.55 * (step + 1) / steps)
            objects.append(
                create_tapered_branch(
                    points[step], points[step + 1], r_start, r_end, 4,
                    stem_material
                )
            )

    card_count = look["leaf_cards"][lod_index]
    size_range = look["leaf_size_ratio"]
    for card_index in range(card_count):
        points = runner_paths[card_index % len(runner_paths)]
        t = rng.uniform(0.06, 1.0)
        point, _ = sample_polyline(points, t)
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        offset = rng.uniform(0.01, 0.07)
        location = point + Vector(
            (math.cos(azimuth) * offset, math.sin(azimuth) * offset,
             rng.uniform(0.02, 0.09))
        )
        size = height * rng.uniform(*size_range)
        location = clamp_to_canopy(
            location, height, radius, spec["canopy"], margin=size * 1.15
        )
        location = ground_clamped_leaf(location, size, size * 1.15)
        objects.append(
            create_leaf_card(
                location,
                size,
                seed + 15000 + lod_index * 10000 + card_index * 29,
                leaf_material,
            )
        )

    return join_objects(objects, "VegetationVine")


def generate_representative(species, seed, lod_index):
    family = structure_for(species)["family"]
    if family == "grass":
        return build_grass(species, seed, lod_index)
    if family == "shrub":
        return build_shrub(species, seed, lod_index)
    if family == "flower":
        return build_flower(species, seed, lod_index)
    if family == "broadleaf":
        return build_broadleaf(species, seed, lod_index)
    if family == "conifer":
        return build_conifer(species, seed, lod_index)
    if family == "groundcover":
        if species == "groundcover-fern":
            return build_fern(species, seed, lod_index)
        if species == "groundcover-moss":
            return build_moss(species, seed, lod_index)
        return build_vine(species, seed, lod_index)
    raise RuntimeError(f"unknown species family: {species}")


# ---------------------------------------------------------------------------
# Export helpers (unchanged OGEX/GLB contract)
# ---------------------------------------------------------------------------

def ogex_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise RuntimeError("vegetation mesh contains a non-finite value")
    return format(value, ".7g")


def export_ogex_mesh(obj, lod_index):
    mesh = obj.data
    mesh.calc_loop_triangles()
    world = obj.matrix_world
    normal_matrix = world.to_3x3().inverted().transposed()
    positions = [world @ vertex.co for vertex in mesh.vertices]
    normals = []
    for vertex in mesh.vertices:
        normal = normal_matrix @ vertex.normal
        if normal.length_squared > 0.0:
            normal.normalize()
        else:
            normal = Vector((0.0, 0.0, 1.0))
        normals.append(normal)

    material_count = max(1, len(mesh.materials))
    triangles_by_material = [[] for _ in range(material_count)]

    # Per-vertex UVs with seam splitting: a vertex whose loops disagree on
    # its UV is duplicated so every corner keeps its atlas address.
    uv_layer = mesh.uv_layers.active
    uvs = [(0.0, 0.0)] * len(mesh.vertices)
    if uv_layer is not None:
        corner_uv = {}
        resolved_uv = [None] * len(mesh.vertices)

        def resolve_corner(vertex_index, loop_index):
            uv = uv_layer.data[loop_index].uv
            key = (vertex_index, round(uv[0], 6), round(uv[1], 6))
            if key in corner_uv:
                return corner_uv[key]
            previous = resolved_uv[vertex_index]
            if previous is None:
                resolved_uv[vertex_index] = key
                uvs[vertex_index] = (uv[0], uv[1])
                corner_uv[key] = vertex_index
                return vertex_index
            if previous == key:
                corner_uv[key] = vertex_index
                return vertex_index
            duplicate = len(positions)
            positions.append(positions[vertex_index])
            normals.append(normals[vertex_index])
            uvs.append((uv[0], uv[1]))
            corner_uv[key] = duplicate
            return duplicate

    for triangle in mesh.loop_triangles:
        if triangle.material_index >= material_count:
            raise RuntimeError("vegetation triangle has an invalid material index")
        if uv_layer is None:
            corners = triangle.vertices
        else:
            corners = tuple(
                resolve_corner(triangle.vertices[corner],
                               triangle.loops[corner])
                for corner in range(3)
            )
        triangles_by_material[triangle.material_index].append(corners)

    lines = [
        f'Mesh (lod = {lod_index}, primitive = "triangles")',
        "{",
        '    VertexArray (attrib = "position")',
        "    {",
        "        float[3] {",
    ]
    lines.extend(
        "            {"
        + ", ".join(ogex_float(value) for value in position)
        + "}"
        + ("," if index + 1 < len(positions) else "")
        for index, position in enumerate(positions)
    )
    lines.extend(
        [
            "        }",
            "    }",
            '    VertexArray (attrib = "normal")',
            "    {",
            "        float[3] {",
        ]
    )
    lines.extend(
        "            {"
        + ", ".join(ogex_float(value) for value in normal)
        + "}"
        + ("," if index + 1 < len(normals) else "")
        for index, normal in enumerate(normals)
    )
    lines.extend(["        }", "    }"])

    if uv_layer is not None:
        lines.extend(
            [
                '    VertexArray (attrib = "texcoord")',
                "    {",
                "        float[2] {",
            ]
        )
        lines.extend(
            "            {"
            + ", ".join(ogex_float(value) for value in uv)
            + "}"
            + ("," if index + 1 < len(uvs) else "")
            for index, uv in enumerate(uvs)
        )
        lines.extend(["        }", "    }"])

    for material_index, triangles in enumerate(triangles_by_material):
        if not triangles:
            continue
        lines.extend(
            [
                f"    IndexArray (material = {material_index})",
                "    {",
                "        unsigned_int32[3] {",
            ]
        )
        lines.extend(
            "            {"
            + ", ".join(str(index) for index in triangle)
            + "}"
            + ("," if index + 1 < len(triangles) else "")
            for index, triangle in enumerate(triangles)
        )
        lines.extend(["        }", "    }"])
    lines.append("}")
    return "\n".join(lines)


def _material_base_name(material):
    if not material:
        return None
    name = material.name
    base, dot, suffix = name.rpartition(".")
    if dot and suffix.isdigit():
        return base
    return name


def write_ogex_scene(path, species, mesh_sources, materials):
    diffuse_textures = {
        "Foliage": "Vegetation/Materials/leaf-atlas.png",
        "TreeFoliage": "Vegetation/Materials/leaf-atlas.png",
        "GroundcoverLeaf": "Vegetation/Materials/groundcover-atlas.png",
        "GrassBlade": "Vegetation/Materials/grass-atlas.png",
        "ConiferNeedles": "Vegetation/Materials/conifer-needle-atlas.png",
    }
    lines = ['Metric (key = "up") {string {"z"}}']
    for index, material in enumerate(materials):
        if material:
            color = material.diffuse_color
            roughness = material.roughness
        else:
            color = (0.25, 0.4, 0.15, 1.0)
            roughness = 0.8
        lines.extend(
            [
                f"Material $veg_material_{index}",
                "{",
                f'    Name {{string {{"VegetationMaterial{index}"}}}}',
                '    Color (attrib = "diffuse") {float[4] {{'
                + ", ".join(ogex_float(value) for value in color)
                + "}}}",
                f'    Param (attrib = "roughness") {{float {{{ogex_float(roughness)}}}}}',
            ]
        )
        base_name = _material_base_name(material)
        texture = diffuse_textures.get(base_name)
        if base_name == "FlowerPetal" and species.startswith("flower-"):
            texture = (
                f"Vegetation/Materials/flower-petal-atlas-{species}.png"
            )
        if texture:
            lines.append(f'    Texture (attrib = "diffuse") {{string {{"{texture}"}}}}')
        lines.append("}")
    lines.extend(
        [
            "GeometryObject $veg_geometry",
            "{",
            *mesh_sources,
            "}",
            "GeometryNode $veg_node",
            "{",
            f'    Name {{string {{"{species}"}}}}',
            "    ObjectRef {ref {$veg_geometry}}",
        ]
    )
    lines.extend(
        f"    MaterialRef (index = {index}) {{ref {{$veg_material_{index}}}}}"
        for index in range(len(materials))
    )
    lines.append("}")
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")


def export_lod(output_dir, species, seed, lod_index):
    spec = structure_for(species)
    generate_representative(species, seed, lod_index)
    plant = bpy.context.active_object

    decimate_ratio = spec["lod"]["decimate_ratio"][lod_index]
    if lod_index > 0 and decimate_ratio < 1.0:
        bpy.ops.object.modifier_add(type="DECIMATE")
        modifier = plant.modifiers[-1]
        modifier.ratio = decimate_ratio
        modifier.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = plant
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        plant = bpy.context.active_object

    bpy.ops.object.select_all(action="DESELECT")
    plant.select_set(True)
    bpy.context.view_layer.objects.active = plant

    filename = f"{species}_lod{lod_index}.glb"
    filepath = os.path.join(output_dir, filename)
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
    )

    mesh = plant.data
    mesh.calc_loop_triangles()
    return (
        {
            "lod": lod_index,
            "file": filename,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.loop_triangles),
            "distance": spec["lod"]["distances"][lod_index],
        },
        export_ogex_mesh(plant, lod_index),
    )


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="build/vegetation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--species",
        default="all",
        choices=["all"] + sorted(STRUCTURE_SPEC["species"].keys()),
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    species_spec = STRUCTURE_SPEC["species"]
    catalog = (
        list(species_spec.keys())
        if args.species == "all"
        else [args.species]
    )
    catalog_manifest = {
        "schema": "gefs.vegetation-catalog.v1",
        "seed": args.seed,
        "generator": "scripts/generate_vegetation.py",
        "structure_revision": STRUCTURE_SPEC["revision"],
        "appearance_revision": APPEARANCE_SPEC["revision"],
        "species": [],
    }

    for species in catalog:
        structure = structure_for(species)
        appearance = appearance_for(species)
        species_dir = os.path.join(output_dir, species)
        os.makedirs(species_dir, exist_ok=True)
        lods = []
        ogex_meshes = []
        for lod_index in range(3):
            lod, ogex_mesh = export_lod(
                species_dir, species, args.seed, lod_index
            )
            lods.append(lod)
            ogex_meshes.append(ogex_mesh)

        engine_scene = f"{species}_scene.ogex"
        plant = bpy.context.active_object
        materials = list(plant.data.materials)
        if not materials:
            materials = [None]
        write_ogex_scene(
            os.path.join(species_dir, engine_scene),
            species,
            ogex_meshes,
            materials,
        )

        manifest = {
            "schema": "gefs.vegetation.v1",
            "species": species,
            "seed": args.seed,
            "height": structure["height"],
            "radius": structure["radius"],
            "wind": structure["wind"]["mode"],
            "engine_scene": engine_scene,
            "lods": lods,
            "structure_revision": STRUCTURE_SPEC["revision"],
            "appearance_revision": APPEARANCE_SPEC["revision"],
            "structure": structure,
            "appearance": appearance,
            "generator": "scripts/generate_vegetation.py",
        }
        manifest_path = os.path.join(
            species_dir, f"{species}_manifest.json"
        )
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        catalog_manifest["species"].append(
            {
                "id": species,
                # Full Asset-root-relative path: the engine resolves species
                # manifests through its Asset search roots (exe side first,
                # then the repository checkout), so CI and clean checkouts
                # find them without an exe-adjacent flat copy.
                "manifest": (
                    "Vegetation/ProceduralCatalog/"
                    f"{species}/{species}_manifest.json"
                ),
            }
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))

    catalog_path = os.path.join(output_dir, "vegetation_catalog_manifest.json")
    with open(catalog_path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(catalog_manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
