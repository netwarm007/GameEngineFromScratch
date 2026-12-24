import argparse
import json
import math
import os
import random
import sys

import bpy
from mathutils import Vector


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    # Purge materials too: without this every LOD re-creates "Foliage.001"-style
    # duplicates and the OGEX material names drift between runs.
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material)


def create_cylinder_between(start, end, radius, vertices, material):
    start = Vector(start)
    end = Vector(end)
    midpoint = (start + end) * 0.5
    length = (end - start).length
    if length <= 0:
        return None

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=length,
        location=midpoint,
    )
    obj = bpy.context.active_object
    obj.name = "Branch"
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (end - start).to_track_quat("Z", "Y")
    if material:
        obj.data.materials.append(material)
    return obj


# Atlas layout shared with scripts/generate_material_textures.py: both
# atlases are NxN grids of cutout shapes; each card picks one cell.
ATLAS_CELLS = 4


def create_leaf_card(location, size, seed, material, atlas_cells=ATLAS_CELLS,
                     rotation_euler=None):
    """Double-sided leaf card: one quad whose UVs address one atlas cell.

    Replaces the flattened ico-sphere leaf so the silhouette comes from the
    atlas alpha cutout instead of geometry. The card is centred on
    `location`, randomly oriented, and sized around `size` metres.
    `rotation_euler` overrides the random orientation; petal cards pass a
    radial orientation so their tips face outward from the flower centre.
    """
    rng = random.Random(seed)
    half_width = size * rng.uniform(0.45, 0.65)
    half_height = size * rng.uniform(0.85, 1.15)

    cell_x = rng.randrange(atlas_cells)
    cell_y = rng.randrange(atlas_cells)
    inset = 1.0 / 256.0
    u0 = cell_x / atlas_cells + inset
    u1 = (cell_x + 1) / atlas_cells - inset
    # Card top samples the cell's top row after pbr.vert's v flip, and the
    # atlas stores the leaf tip at the top of every cell.
    v0 = 1.0 - (cell_y + 1) / atlas_cells + inset
    v1 = 1.0 - cell_y / atlas_cells - inset

    vertices = [
        (-half_width, -half_height, 0.0),
        (half_width, -half_height, 0.0),
        (half_width, half_height, 0.0),
        (-half_width, half_height, 0.0),
        # Second sheet with reversed winding so exactly one face survives
        # back-face culling from any view direction (the PBR pass keeps
        # cull=BACK for the planar-shadow contract).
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


def generate_bush(seed, height, radius, branch_count, leaf_count):
    clear_scene()
    rng = random.Random(seed)
    bark = make_material("Bark", (0.24, 0.13, 0.06), 0.85)
    foliage = make_material("Foliage", (0.18, 0.38, 0.12), 0.72)

    branches = []
    trunk = create_cylinder_between(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, height * 0.62),
        height * 0.045,
        8,
        bark,
    )
    branches.append(trunk)

    for i in range(branch_count):
        angle = 2.0 * math.pi * i / branch_count + rng.uniform(-0.28, 0.28)
        z = height * rng.uniform(0.20, 0.58)
        reach = radius * rng.uniform(0.65, 1.0)
        end = (
            math.cos(angle) * reach,
            math.sin(angle) * reach,
            z + height * rng.uniform(0.08, 0.20),
        )
        branch = create_cylinder_between(
            (0.0, 0.0, z),
            end,
            height * rng.uniform(0.018, 0.032),
            6,
            bark,
        )
        branches.append(branch)

    for i in range(leaf_count):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radial = radius * math.sqrt(rng.random()) * rng.uniform(0.55, 1.0)
        z = height * rng.uniform(0.28, 0.92)
        location = (
            math.cos(angle) * radial,
            math.sin(angle) * radial,
            z,
        )
        branches.append(
            create_leaf_card(
                location,
                height * rng.uniform(0.055, 0.095),
                seed + i,
                foliage,
            )
        )

    bpy.ops.object.select_all(action="DESELECT")
    for obj in branches:
        if obj:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = branches[0]
    bpy.ops.object.join()
    bush = bpy.context.active_object
    bush.name = "VegetationBush"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    bpy.context.view_layer.objects.active = bush
    bush.select_set(True)
    bpy.ops.object.shade_smooth()
    return bush


def generate_grass(seed, height, radius, blade_count):
    clear_scene()
    rng = random.Random(seed)
    blade_material = make_material("GrassBlade", (0.24, 0.42, 0.10), 0.68)
    objects = []

    for i in range(blade_count):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radial = radius * math.sqrt(rng.random())
        x = math.cos(angle) * radial
        y = math.sin(angle) * radial
        blade_height = height * rng.uniform(0.55, 1.0)
        blade_width = height * rng.uniform(0.018, 0.045)
        lean_x = rng.uniform(-0.22, 0.22)
        lean_y = rng.uniform(-0.22, 0.22)

        vertices = [
            (x - blade_width, y, 0.0),
            (x + blade_width, y, 0.0),
            (x + blade_width + lean_x, y + lean_y, blade_height),
            (x - blade_width + lean_x, y + lean_y, blade_height),
        ]
        faces = [(0, 1, 2, 3)]
        mesh = bpy.data.meshes.new("GrassBladeMesh")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        # One random atlas cell per blade: the vertical stripes become
        # lengthwise veins once the narrow quad stretches the cell.
        uv_layer = mesh.uv_layers.new(name="UVMap")
        inset = 1.0 / 256.0
        cell_x = rng.randrange(ATLAS_CELLS)
        cell_y = rng.randrange(ATLAS_CELLS)
        u0 = cell_x / ATLAS_CELLS + inset
        u1 = (cell_x + 1) / ATLAS_CELLS - inset
        v0 = 1.0 - (cell_y + 1) / ATLAS_CELLS + inset
        v1 = 1.0 - cell_y / ATLAS_CELLS - inset
        # Vertex order BL, BR, TR, TL: bottom edge samples the cell's
        # darker root row, top edge the tip row.
        uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        for loop in mesh.loops:
            uv_layer.data[loop.index].uv = uvs[loop.vertex_index]
        blade = bpy.data.objects.new(f"GrassBlade_{i}", mesh)
        bpy.context.collection.objects.link(blade)
        blade.data.materials.append(blade_material)
        objects.append(blade)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    grass = bpy.context.active_object
    grass.name = "VegetationGrass"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    bpy.context.view_layer.objects.active = grass
    grass.select_set(True)
    bpy.ops.object.shade_smooth()
    return grass


def generate_flower_cluster(species, seed, lod_index):
    clear_scene()
    rng = random.Random(seed)

    stem_material = make_material("FlowerStem", (0.18, 0.36, 0.09), 0.75)
    petal_colors = {
        "flower-daisy": (0.90, 0.86, 0.62),
        "flower-bell": (0.48, 0.30, 0.72),
        "flower-broad": (0.82, 0.20, 0.24),
    }
    petal_material = make_material(
        "FlowerPetal",
        petal_colors[species],
        0.64,
    )
    objects = []

    flower_count = (18, 10, 4)[lod_index]
    if species == "flower-bell":
        # LOD2 keeps five blooms so the decimated mesh stays inside the
        # 40-120 triangle flower budget (three blooms decimate to ~30).
        flower_count = (12, 7, 5)[lod_index]

    for i in range(floor_max := flower_count):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radial = 1.25 * math.sqrt(rng.random())
        x = math.cos(angle) * radial
        y = math.sin(angle) * radial
        height = rng.uniform(0.45, 1.05)
        if species == "flower-bell":
            height = rng.uniform(0.75, 1.35)

        stem = create_cylinder_between(
            (x, y, 0.0),
            (x, y, height),
            0.018,
            5,
            stem_material,
        )
        objects.append(stem)

        petal_count = (8, 5, 4)[lod_index] if lod_index < 2 else 4
        if species == "flower-broad":
            petal_count = (10, 6, 4)[lod_index] if lod_index < 2 else 4

        for petal_index in range(petal_count):
            petal_angle = 2.0 * math.pi * petal_index / petal_count
            size = rng.uniform(0.07, 0.12)
            if species == "flower-bell":
                size = rng.uniform(0.09, 0.15)
            petal_location = (
                x + math.cos(petal_angle) * size * 0.9,
                y + math.sin(petal_angle) * size * 0.9,
                height,
            )
            tilt = rng.uniform(-0.2, 0.45)
            if species == "flower-bell":
                # Bell petals droop from the rim instead of opening flat.
                tilt = rng.uniform(-1.35, -0.75)
            petal = create_leaf_card(
                petal_location,
                size,
                seed + i * 37 + petal_index,
                petal_material,
                rotation_euler=(tilt, 0.0, petal_angle - math.pi / 2.0),
            )
            objects.append(petal)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = next(obj for obj in objects if obj)
    bpy.ops.object.join()
    flowers = bpy.context.active_object
    flowers.name = "VegetationFlowers"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    bpy.context.view_layer.objects.active = flowers
    flowers.select_set(True)
    bpy.ops.object.shade_smooth()
    return flowers


def generate_broadleaf_tree(seed, lod_index, mature):
    clear_scene()
    rng = random.Random(seed)
    bark = make_material("TreeBark", (0.24, 0.14, 0.07), 0.88)
    foliage = make_material("TreeFoliage", (0.12, 0.34, 0.10), 0.70)
    objects = []

    height = 8.0 if mature else 5.0
    trunk = create_cylinder_between(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, height * 0.58),
        height * 0.045,
        10,
        bark,
    )
    objects.append(trunk)

    crown_count = (14, 8, 4)[lod_index]
    cards_per_crown = (160, 40, 40)[lod_index]
    for i in range(crown_count):
        angle = 2.0 * math.pi * i / crown_count + rng.uniform(-0.25, 0.25)
        radial = height * rng.uniform(0.10, 0.24)
        z = height * rng.uniform(0.48, 0.82)
        centre = Vector(
            (
                math.cos(angle) * radial,
                math.sin(angle) * radial,
                z,
            )
        )
        cluster_radius = height * rng.uniform(0.12, 0.20)
        extent = Vector(
            (
                cluster_radius * rng.uniform(0.85, 1.25),
                cluster_radius * rng.uniform(0.85, 1.25),
                cluster_radius * rng.uniform(0.55, 0.82),
            )
        )
        for card_index in range(cards_per_crown):
            # Uniform-ish point inside the cluster ellipsoid.
            direction = Vector(
                (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
            )
            while direction.length_squared > 1.0:
                direction = Vector(
                    (
                        rng.uniform(-1.0, 1.0),
                        rng.uniform(-1.0, 1.0),
                        rng.uniform(-1.0, 1.0),
                    )
                )
            location = centre + Vector(
                (
                    direction.x * extent.x,
                    direction.y * extent.y,
                    direction.z * extent.z,
                )
            )
            objects.append(
                create_leaf_card(
                    location,
                    height * rng.uniform(0.045, 0.075),
                    seed + i * 131 + card_index,
                    foliage,
                )
            )

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    tree = bpy.context.active_object
    tree.name = "VegetationBroadleafTree"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    return tree


def generate_conifer(seed, lod_index, mature):
    clear_scene()
    rng = random.Random(seed)
    bark = make_material("ConiferBark", (0.24, 0.16, 0.08), 0.90)
    needles = make_material("ConiferNeedles", (0.08, 0.24, 0.10), 0.72)
    objects = []

    height = 9.0 if mature else 5.5
    trunk = create_cylinder_between(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, height),
        height * 0.035,
        8,
        bark,
    )
    objects.append(trunk)

    tier_count = (10, 6, 3)[lod_index]
    for i in range(tier_count):
        z = height * (0.20 + 0.68 * i / max(1, tier_count - 1))
        radius = height * (0.30 * (1.0 - i / max(1, tier_count + 1)))
        bpy.ops.mesh.primitive_cone_add(
            vertices=8 if lod_index == 0 else 6,
            radius1=radius,
            radius2=radius * 0.12,
            depth=height * rng.uniform(0.24, 0.34),
            location=(0.0, 0.0, z),
        )
        cone = bpy.context.active_object
        cone.name = "ConiferTier"
        cone.data.materials.append(needles)
        objects.append(cone)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    tree = bpy.context.active_object
    tree.name = "VegetationConifer"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    return tree


def generate_groundcover(species, seed, lod_index):
    clear_scene()
    rng = random.Random(seed)
    stem_material = make_material("GroundcoverStem", (0.12, 0.28, 0.08), 0.78)
    leaf_material = make_material("GroundcoverLeaf", (0.20, 0.42, 0.12), 0.66)
    objects = []

    cluster_count = (30, 16, 6)[lod_index]
    if species == "groundcover-vine":
        cluster_count = (24, 12, 5)[lod_index]
    if species == "groundcover-moss":
        cluster_count = (48, 24, 8)[lod_index]

    for i in range(cluster_count):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radial = 1.25 * math.sqrt(rng.random())
        x = math.cos(angle) * radial
        y = math.sin(angle) * radial
        height = rng.uniform(0.12, 0.55)
        if species == "groundcover-moss":
            height = rng.uniform(0.05, 0.18)

        if species == "groundcover-vine":
            start = (x, y, rng.uniform(0.05, 0.25))
            end = (
                x + rng.uniform(-0.35, 0.35),
                y + rng.uniform(-0.35, 0.35),
                height,
            )
            stem = create_cylinder_between(start, end, 0.012, 5, stem_material)
        else:
            stem = create_cylinder_between(
                (x, y, 0.0),
                (x, y + rng.uniform(-0.08, 0.08), height),
                0.012,
                5,
                stem_material,
            )
        objects.append(stem)

        leaf_count = (14, 8, 12)[lod_index]
        for leaf_index in range(leaf_count):
            leaf_angle = rng.uniform(0.0, 2.0 * math.pi)
            leaf_radius = rng.uniform(0.04, 0.16)
            leaf_location = (
                x + math.cos(leaf_angle) * leaf_radius,
                y + math.sin(leaf_angle) * leaf_radius,
                height * rng.uniform(0.30, 1.0),
            )
            objects.append(
                create_leaf_card(
                    leaf_location,
                    rng.uniform(0.055, 0.10),
                    seed + i * 53 + leaf_index,
                    leaf_material,
                )
            )

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        if obj:
            obj.select_set(True)
    bpy.context.view_layer.objects.active = next(obj for obj in objects if obj)
    bpy.ops.object.join()
    groundcover = bpy.context.active_object
    groundcover.name = "VegetationGroundcover"
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=False)
    return groundcover


def generate_representative(species, seed, lod_index):
    if species == "grass-meadow":
        blade_count = int((140, 72, 28)[lod_index])
        return generate_grass(seed, 0.75, 1.2, blade_count)
    if species == "shrub-rounded":
        return generate_bush(seed, 1.8, 1.5, (10, 7, 4)[lod_index], (1200, 480, 260)[lod_index])
    if species == "shrub-thorny":
        return generate_bush(seed, 2.2, 1.2, (15, 9, 5)[lod_index], (900, 420, 200)[lod_index])
    if species == "shrub-broad":
        return generate_bush(seed, 2.7, 2.1, (18, 11, 6)[lod_index], (1600, 600, 240)[lod_index])
    if species.startswith("flower-"):
        return generate_flower_cluster(species, seed, lod_index)
    if species == "broadleaf-young":
        return generate_broadleaf_tree(seed, lod_index, mature=False)
    if species == "broadleaf-mature":
        return generate_broadleaf_tree(seed, lod_index, mature=True)
    if species == "broadleaf-wind":
        tree = generate_broadleaf_tree(seed + 17, lod_index, mature=True)
        tree.rotation_euler[1] = 0.12
        return tree
    if species == "conifer-pine":
        return generate_conifer(seed, lod_index, mature=False)
    if species == "conifer-spruce":
        return generate_conifer(seed + 31, lod_index, mature=True)
    if species == "conifer-alpine":
        tree = generate_conifer(seed + 73, lod_index, mature=False)
        tree.scale = (0.72, 0.72, 0.92)
        return tree
    if species.startswith("groundcover-"):
        return generate_groundcover(species, seed, lod_index)
    raise RuntimeError(f"unknown species: {species}")


def ogex_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise RuntimeError("vegetation mesh contains a non-finite value")
    return format(value, ".9g")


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
    # its UV is duplicated so every corner keeps its atlas address. Meshes
    # without a UV layer (colour-only grass blades) skip the texcoord array.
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
                resolve_corner(triangle.vertices[corner], triangle.loops[corner])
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
    # Every family samples a texture atlas; pbr.frag reads albedo from the
    # texture alone, so the atlas carries the final colour. Cutout families
    # (foliage, petals) encode their silhouette in alpha, while grass blades
    # and conifer cones are solid geometry and use fully opaque atlases.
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


def export_lod(output_dir, species, seed, lod_index, height, radius, branch_count, leaf_count):
    generate_representative(species, seed, lod_index)

    if lod_index > 0:
        bush = bpy.context.active_object
        bpy.ops.object.modifier_add(type="DECIMATE")
        modifier = bush.modifiers[-1]
        modifier.ratio = (0.65, 0.35)[lod_index - 1]
        modifier.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = bush
        bpy.ops.object.modifier_apply(modifier=modifier.name)

    bush = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    bush.select_set(True)
    bpy.context.view_layer.objects.active = bush

    filename = f"{species}_lod{lod_index}.glb"
    filepath = os.path.join(output_dir, filename)
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
    )

    mesh = bush.data
    mesh.calc_loop_triangles()
    return (
        {
            "lod": lod_index,
            "file": filename,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.loop_triangles),
            "distance": (0.0, 25.0, 60.0)[lod_index],
        },
        export_ogex_mesh(bush, lod_index),
    )


def wind_mode_for_species(species):
    if species == "groundcover-moss":
        return "none"
    if species.startswith(("shrub-", "broadleaf-", "conifer-")):
        return "branch"
    return "leaf"


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="build/vegetation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--height", type=float, default=3.0)
    parser.add_argument("--radius", type=float, default=1.8)
    parser.add_argument("--branches", type=int, default=12)
    parser.add_argument("--leaves", type=int, default=96)
    parser.add_argument(
        "--species",
        default="all",
        choices=[
            "all",
            "grass-meadow",
            "shrub-rounded",
            "shrub-thorny",
            "shrub-broad",
            "flower-daisy",
            "flower-bell",
            "flower-broad",
            "broadleaf-young",
            "broadleaf-mature",
            "broadleaf-wind",
            "conifer-pine",
            "conifer-spruce",
            "conifer-alpine",
            "groundcover-fern",
            "groundcover-vine",
            "groundcover-moss",
        ],
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    catalog = (
        [
            "grass-meadow",
            "shrub-rounded",
            "shrub-thorny",
            "shrub-broad",
            "flower-daisy",
            "flower-bell",
            "flower-broad",
            "broadleaf-young",
            "broadleaf-mature",
            "broadleaf-wind",
            "conifer-pine",
            "conifer-spruce",
            "conifer-alpine",
            "groundcover-fern",
            "groundcover-vine",
            "groundcover-moss",
        ]
        if args.species == "all"
        else [args.species]
    )
    catalog_manifest = {
        "schema": "gefs.vegetation-catalog.v1",
        "seed": args.seed,
        "generator": "scripts/generate_vegetation.py",
        "species": [],
    }

    for species in catalog:
        species_dir = os.path.join(output_dir, species)
        os.makedirs(species_dir, exist_ok=True)
        lods = []
        ogex_meshes = []
        for lod_index in range(3):
            lod, ogex_mesh = export_lod(
                species_dir,
                species,
                args.seed,
                lod_index,
                args.height,
                args.radius,
                args.branches,
                args.leaves,
            )
            lods.append(lod)
            ogex_meshes.append(ogex_mesh)

        engine_scene = f"{species}_scene.ogex"
        materials = list(bpy.context.active_object.data.materials)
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
            "height": args.height,
            "radius": args.radius,
            "wind": wind_mode_for_species(species),
            "engine_scene": engine_scene,
            "lods": lods,
            "generator": "scripts/generate_vegetation.py",
        }
        manifest_path = os.path.join(
            species_dir, f"{species}_manifest.json"
        )
        with open(manifest_path, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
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
    with open(catalog_path, "w", encoding="utf-8") as stream:
        json.dump(catalog_manifest, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
