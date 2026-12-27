"""Blender and GEFS package export for generated buildings."""

from array import array
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from .appearance import (COLORS, SURFACES, interior_lights, register_interior_map_material,
                         texture_repeats, write_maps)
from .geometry import Box, fixture_spot_parts, mesh_data_for_boxes
from . import infinigen_library
from .interior_map import (build_interior_map_spec, interior_map_scope_error, public_spec,
                           render_interior_map_atlases, runtime_text, write_json)
from .interior_proxy import build_interior_proxy, interior_proxy_summary
from .layout import DEPTH, ESCAPE_END, ESCAPE_START, STAIR_END, STAIR_START
from .lightmap import ATLAS_UV, bake
from .metadata import DOOR_FRAMES, building_metadata
from .visibility import Visibility, subtract
from .vegetation import placement_geometry


PANEL_SIZE = (.50, .96)
# Match the legacy on-axis floor level at the nominal panel mounting height.
PANEL_RADIANCE_SCALE = 2.67**2 / (PANEL_SIZE[0] * PANEL_SIZE[1])
TEXTURES = Path(__file__).resolve().parents[2] / "Asset" / "Textures"


@lru_cache(maxsize=15)
def read_asset(file, size):
    path = TEXTURES / file
    with path.open("rb") as source:
        if source.read(8) != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError(f"Missing PNG content for {path}; restore the texture with Git LFS")
    image = bpy.data.images.load(str(path))
    try:
        image.colorspace_settings.name = "Non-Color"
        image.scale(size, size)
        stride = size * 4
        pixels = array("f", [0.]) * (stride * size)
        image.pixels.foreach_get(pixels)
        output = bytearray(round(min(1., max(0., v)) * 255) for v in pixels)
        output[3::4] = b"\xff" * (size * size)
        return b"".join(output[i:i + stride] for i in range(len(output) - stride, -1, -stride))
    finally:
        bpy.data.images.remove(image)


def floor_finishes(building, level, roofs):
    designs = getattr(building, "interior_room_designs", {}) or {}
    zones = []
    for room in building.rooms:
        if room["floor"] != level:
            continue
        design = designs.get((room["id"], room["floor"]))
        material = (design["floor"]["material"] if design else
                    "epoxy" if room["use"] in
                    ("shop", "stock", "market_stall", "market_storage") else
                    "vinyl" if room["use"] in ("kitchen", "bath", "utility") else "timber")
        zones.append((room["xy"], material))
    zones.append((building.common_bounds(level), "vinyl"))
    for slab in building.deck_panels[level]:
        a, b, _ = slab.low
        c, d, z = slab.high
        areas = [(a, b, c, d)]
        for (x, y, u, v), material in zones:
            for l, f, r, k in areas:
                lo, hi = (max(x, l), max(y, f), z - .001), (min(u, r), min(v, k), z + .004)
                if hi[0] - lo[0] > 1e-5 and hi[1] - lo[1] > 1e-5:
                    yield Box(lo, hi, material)
            areas = [piece for area in areas for piece in subtract(area, (x, y, u, v))]
        for l, f, r, k in areas:
            yield Box((l, f, z - .001), (r, k, z + .004), "vinyl")
    ceiling_zones = []
    for room in building.rooms:
        if room["floor"] != level:
            continue
        design = designs.get((room["id"], room["floor"]))
        material = design["ceiling"]["material"] if design else "ceiling_paint"
        if material != "ceiling_paint":
            ceiling_zones.append((room["xy"], material))
    for panel in building.deck_panels.get(level + 1, roofs):
        x, y, z = panel.low
        u, v, _ = panel.high
        areas = [(x, y, u, v)]
        for (cx, cy, cu, cv), material in ceiling_zones:
            for l, f, r, k in areas:
                lo, hi = (max(cx, l), max(cy, f), z - .012), (min(cu, r), min(cv, k), z + .001)
                if hi[0] - lo[0] > 1e-5 and hi[1] - lo[1] > 1e-5:
                    yield Box(lo, hi, material)
            areas = [piece for area in areas for piece in subtract(area, (cx, cy, cu, cv))]
        for l, f, r, k in areas:
            yield Box((l, f, z - .012), (r, k, z + .001), "ceiling_paint")


def fixture_boxes(position, kind):
    x, y, z = position
    if kind == "track":
        yield from fixture_spot_parts(position)
        return
    half_x, half_y = (dim / 2 for dim in {"panel": PANEL_SIZE,
                                        "flush": (.30, .30)}[kind])
    yield Box((x - half_x, y - half_y, z + .025), (x + half_x, y + half_y, z + .09),
              "fixture_body")
    yield Box((x - half_x * .85, y - half_y * .85, z + .012),
              (x + half_x * .85, y + half_y * .85, z + .031), "fixture_diffuser")


def new_collection(name):
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    return collection


def mesh_for_asset(collection, material, asset, name=None):
    mesh = bpy.data.meshes.new(name or f"{collection.name}_{asset.asset_id}")
    mesh.from_pydata(asset.vertices, [], asset.faces)
    mesh.update()
    mesh.materials.append(material)
    for polygon in mesh.polygons:
        polygon.use_smooth = bool(asset.smooth)
    uv = mesh.uv_layers.new(name="UVMap").data
    for index, polygon in enumerate(mesh.polygons):
        corners = asset.uvs[index]
        for corner, loop_index in enumerate(polygon.loop_indices):
            uv[loop_index].uv = (corners[corner * 2], corners[corner * 2 + 1])
    mesh["gefs_smooth_normals"] = bool(asset.smooth)
    mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh)
    collection.objects.link(obj)
    return obj


def mesh_for_boxes(collection, material, boxes, name=None, *, repeats):
    vertices, polygons = mesh_data_for_boxes(boxes)
    mesh = bpy.data.meshes.new(f"{name or collection.name}_{material.name}")
    mesh.from_pydata(vertices, [], polygons)
    mesh.update()
    mesh.materials.append(material)
    repeat = repeats[material.name]
    uv = mesh.uv_layers.new(name="UVMap").data
    for polygon in mesh.polygons:
        normal = polygon.normal
        if material.name in ("door_wood", "frame", "wainscot") and abs(normal.z) < .9:
            axis = Vector((0, 0, 1))
        else:
            axis = Vector((1, 0, 0)) if abs(normal.x) < .9 else Vector((0, 1, 0))
        tangent = (axis - normal * axis.dot(normal)).normalized()
        bitangent = normal.cross(tangent)
        for i in polygon.loop_indices:
            pos = mesh.vertices[mesh.loops[i].vertex_index].co
            uv[i].uv = (pos.dot(tangent) / repeat[0], pos.dot(bitangent) / repeat[1])
    obj = bpy.data.objects.new(mesh.name, mesh)
    collection.objects.link(obj)
    return obj


def open_door_transform(leaf):
    pivot = Vector(leaf.pivot)
    return (Matrix.Translation((leaf.slide, 0, leaf.slide_z)) @ Matrix.Translation(pivot) @
            Matrix.Rotation(leaf.turn, 4, "Z") @ Matrix.Translation(-pivot))


def build_door(collection, leaf, materials, opened, repeats):
    pivot = Vector(leaf.pivot)
    control = bpy.data.objects.new(leaf.id, None)
    collection.objects.link(control)
    control.empty_display_type = "PLAIN_AXES"
    control.empty_display_size = .12
    inverse = Matrix.Translation(-pivot)
    grouped = defaultdict(list)
    for box in leaf.parts:
        grouped[box.material].append(box)
    static_meshes = []
    static_transform = open_door_transform(leaf) if opened else Matrix.Identity(4)
    for material, parts in grouped.items():
        obj = mesh_for_boxes(collection, materials[material], parts, leaf.id, repeats=repeats)
        static = obj.data.copy()
        static.name = f"{obj.data.name}_static"
        static.transform(static_transform)
        static_meshes.append(static)
        obj.data.transform(inverse)
        obj.parent = control
    for frame, amount in zip(DOOR_FRAMES, (0, 0, 1, 1, 0)):
        control.location = (pivot.x + amount * leaf.slide, pivot.y, pivot.z + amount * leaf.slide_z)
        control.rotation_euler.z = amount * leaf.turn
        channel = "location" if leaf.slide or leaf.slide_z else "rotation_euler"
        control.keyframe_insert(data_path=channel, frame=frame)
    control.animation_data.action.name = f"{leaf.id}_open_close"
    return static_meshes, static_transform


def ogex(meshes, collide, lights):
    """Write the Blender mesh triangles, including GEFS's static-mesh extension."""
    yield 'Metric (key = "up") {string {"z"}}\n'
    materials = set()
    for mesh in meshes:
        name = mesh.name
        mesh.calc_loop_triangles()
        mesh.calc_tangents(uvmap="UVMap")
        uv = mesh.uv_layers["UVMap"].data
        atlas = mesh.uv_layers[ATLAS_UV].data if ATLAS_UV in mesh.uv_layers else None
        positions, normals, coords, tangents, triangles = [], [], [], [], []
        smooth = bool(mesh.get("gefs_smooth_normals", False))
        corner_normals = list(mesh.corner_normals) if smooth else None
        for tri in mesh.loop_triangles:
            first = len(positions)
            positions.extend(mesh.vertices[j].co for j in tri.vertices)
            if smooth:
                normals.extend(corner_normals[j].vector for j in tri.loops)
            else:
                normals.extend([tri.normal] * 3)
            coords.extend((*uv[j].uv, *atlas[j].uv) if atlas is not None else uv[j].uv for j in tri.loops)
            tangents.extend(mesh.loops[j].tangent for j in tri.loops)
            triangles.append((first, first + 1, first + 2))
        surface = mesh.materials[0]
        if surface.name not in materials:
            materials.add(surface.name)
            color = ", ".join(f"{n:.6f}" for n in surface.diffuse_color[:3])
            _, _, metal, rough, alpha = SURFACES[surface.name]
            yield (f'Material $mat_{surface.name} {{ Name {{string {{"{surface.name}"}}}} '
                   f'Color (attrib = "diffuse") {{float[3] {{{{{color}}}}}}} '
                   f'Param (attrib = "metallic") {{float {{{metal:.6f}}}}} '
                   f'Param (attrib = "roughness") {{float {{{rough:.6f}}}}} '
                   f'Color (attrib = "opacity") {{float[3] {{{{{alpha:.6f}, {alpha:.6f}, {alpha:.6f}}}}}}} }}\n')
        yield (f'GeometryNode $node_{name} {{ Name {{string {{"{name}"}}}} '
               f'ObjectRef {{ref {{$mesh_{name}}}}} MaterialRef {{ref {{$mat_{surface.name}}}}} }}\n'
               f'GeometryObject $mesh_{name} {{ Mesh (primitive = "triangles") {{\n')
        for attr, count, vectors in (("position", 3, positions), ("normal", 3, normals),
                                     ("texcoord", 4 if atlas is not None else 2, coords),
                                     ("tangent", 3, tangents)):
            rows = ",\n".join("{" + ", ".join(f"{n:.6f}" for n in v) + "}" for v in vectors)
            yield f'VertexArray (attrib = "{attr}") {{float[{count}] {{{rows}}}}}\n'
        rows = ",\n".join("{" + ", ".join(map(str, tri)) + "}" for tri in triangles)
        yield f'IndexArray {{unsigned_int32[3] {{{rows}}}}}\n}}\n'
        if collide and not name.startswith(("finish_", "proxy_", "interior_map_")):
            yield 'Extension (applic = "MyGameEngine", type = "collision") {string {"bvhmesh"}}\n'
        yield "}\n"
    for name, position, tint, intensity, radius, kind, form in lights:
        xyz = ", ".join(f"{value:.6f}" for value in position)
        rgb = ", ".join(f"{value:.6f}" for value in tint)
        cone = ('Atten (kind = "angle", curve = "smooth") { '
                'Param (attrib = "begin") {float {0.55}} Param (attrib = "end") {float {0.94}} } '
                if kind == "spot" else "")
        area = ('Extension (applic = "MyGameEngine", type = "area_light") '
                f'{{float[3] {{{{{PANEL_SIZE[0]}, {PANEL_SIZE[1]}, {PANEL_RADIANCE_SCALE:.6f}}}}}}} '
                if form == "panel" else "")
        runtime_kind = "area" if area else kind
        yield (f'LightObject $light_{name} (type = "{runtime_kind}", shadow = false) {{ '
               f'Color (attrib = "light") {{float[3] {{{{{rgb}}}}}}} '
               f'Param (attrib = "intensity") {{float {{{intensity:.6f}}}}} '
               f'Atten (curve = "smooth") {{ Param (attrib = "begin") {{float {{0.45}}}} '
               f'Param (attrib = "end") {{float {{{radius:.6f}}}}} }} {cone}{area}}}\n')
        yield (f'LightNode $lamp_{name} (shadow = false) {{ObjectRef {{ref {{$light_{name}}}}} '
               f'Translation {{float[3] {{{{{xyz}}}}}}} }}\n')


def vegetation_ogex(placements):
    """Emit K-41 species triangles as non-colliding finish meshes."""
    streams = placement_geometry(placements)
    if not streams:
        return ""
    parts = []
    for name in ("vegetation_bark", "vegetation_leaf"):
        if name not in streams:
            continue
        color = ", ".join(f"{n:.6f}" for n in COLORS[name][:3])
        _, _, metal, rough, alpha = SURFACES[name]
        parts.append(
            f'Material $mat_{name} {{ Name {{string {{"{name}"}}}} '
            f'Color (attrib = "diffuse") {{float[3] {{{{{color}}}}}}} '
            f'Param (attrib = "metallic") {{float {{{metal:.6f}}}}} '
            f'Param (attrib = "roughness") {{float {{{rough:.6f}}}}} '
            f'Color (attrib = "opacity") {{float[3] {{{{{alpha:.6f}, {alpha:.6f}, {alpha:.6f}}}}}}} }}\n')
    for name, stream in streams.items():
        geometry_name = f"finish_shell_{name}"
        positions = stream["positions"]
        normals = stream["normals"]
        texcoords = stream["texcoords"]
        tangents = []
        for nx, ny, nz in normals:
            if abs(nz) < .9:
                tx, ty, tz = -ny, nx, 0.0
            else:
                tx, ty, tz = 0.0, -nz, ny
            length = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
            tangents.append((tx / length, ty / length, tz / length))
        parts.append(
            f'GeometryNode $node_{geometry_name} {{ Name {{string {{"{geometry_name}"}}}} '
            f'ObjectRef {{ref {{$mesh_{geometry_name}}}}} '
            f'MaterialRef {{ref {{$mat_{name}}}}} }}\n'
            f'GeometryObject $mesh_{geometry_name} {{ Mesh (primitive = "triangles") {{\n')
        for attr, count, vectors in (("position", 3, positions),
                                     ("normal", 3, normals),
                                     ("texcoord", 2, texcoords),
                                     ("tangent", 3, tangents)):
            rows = ",\n".join("{" + ", ".join(f"{n:.6f}" for n in v) + "}"
                              for v in vectors)
            parts.append(
                f'VertexArray (attrib = "{attr}") {{float[{count}] {{{rows}}}}}\n')
        rows = ",\n".join("{" + ", ".join(map(str, tri)) + "}"
                          for tri in stream["triangles"])
        parts.append(
            f'IndexArray {{unsigned_int32[3] {{{rows}}}}}\n}}\n}}\n')
    return "".join(parts)


def build_material(out, name, rgb):
    if infinigen_library.is_asset_material(name):
        maps = infinigen_library.copy_textures(out, name)
    else:
        maps = write_maps(out, name, read_asset)
    material = bpy.data.materials.new(name)
    alpha = SURFACES[name][4]
    material.diffuse_color = (*rgb, alpha)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    surface = nodes.get("Principled BSDF")
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    textures = {}
    for tag, path in maps.items():
        texture = nodes.new("ShaderNodeTexImage")
        texture.label = {"base": "Base color / opacity", "normal": "Tangent normal", "mra": "Metal / roughness / AO"}[tag]
        texture.image = bpy.data.images.load(str(path.resolve()), check_existing=True)
        if tag != "base":
            texture.image.colorspace_settings.name = "Non-Color"
        texture.image.pack()
        links.new(uv.outputs["UV"], texture.inputs["Vector"])
        textures[tag] = texture
    links.new(textures["base"].outputs["Color"], surface.inputs["Base Color"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(textures["mra"].outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Red"], surface.inputs["Metallic"])
    links.new(split.outputs["Green"], surface.inputs["Roughness"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.uv_map = "UVMap"
    links.new(textures["normal"].outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], surface.inputs["Normal"])
    if alpha < 1:
        material.surface_render_method = "BLENDED"
        links.new(textures["base"].outputs["Alpha"], surface.inputs["Alpha"])
    if name == "vegetation_leaf":
        material.surface_render_method = "DITHERED"
        links.new(textures["base"].outputs["Alpha"], surface.inputs["Alpha"])
    if name == "fixture_diffuser":
        surface.inputs["Emission Color"].default_value = (*rgb, 1)
        surface.inputs["Emission Strength"].default_value = .7
    return material


def add_vegetation_visual(collection, materials, streams):
    for name, stream in streams.items():
        mesh = bpy.data.meshes.new(f"finish_shell_{name}")
        mesh.from_pydata(stream["positions"], [],
                         [tuple(tri) for tri in stream["triangles"]])
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap")
        texcoords = stream["texcoords"]
        for polygon in mesh.polygons:
            polygon.use_smooth = True
            for loop in polygon.loop_indices:
                uv.data[loop].uv = texcoords[mesh.loops[loop].vertex_index]
        mesh.materials.append(materials[name])
        collection.objects.link(bpy.data.objects.new(mesh.name, mesh))


def export(building, out, bake_options=None, *, bake_door_window=False, texture_repeat_m=None,
           interior_map=False):
    interior_map_spec = None
    if interior_map:
        scope_error = interior_map_scope_error(building)
        if scope_error is not None:
            raise ValueError(scope_error)
        interior_map_spec = build_interior_map_spec(building)
        if interior_map_spec is None:
            raise ValueError("--interior-map resolved no interior-map openings for this package")
    if interior_map_spec:
        for room in interior_map_spec["rooms"]:
            register_interior_map_material(room["material"])

    repeats = texture_repeats() if texture_repeat_m is None else texture_repeat_m
    if interior_map_spec:
        for room in interior_map_spec["rooms"]:
            repeats.setdefault(room["material"], SURFACES[room["material"]][1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials = {name: build_material(out, name, rgb) for name, rgb in COLORS.items()}
    chunks = []
    exports = []
    open_door_meshes = {}
    visibility = Visibility(building)
    lighting = defaultdict(list)
    roofs = [box for box in building.chunks["shell"] if box.material == "roof"]
    for name, position, tint, power, radius, kind, form in interior_lights(visibility.cells, building):
        x, y, z = position
        level = int(z / building.h)
        ceiling = next((p.low[2] for p in building.deck_panels.get(level + 1, roofs)
                        if p.low[0] <= x <= p.high[0] and p.low[1] <= y <= p.high[1]), None)
        if ceiling is None:
            continue
        position = (x, y, ceiling - .09)
        owner = f"floor{level}"
        lighting[owner].append((name, position, tint, power, radius, kind, form))
        building.finishes[owner].extend(fixture_boxes(position, form))
    for level in range(building.floors):
        building.finishes[f"floor{level}"].extend(floor_finishes(building, level, roofs))
    proxy_boxes = [] if interior_map_spec else (build_interior_proxy(building) if building.building_type in (
        "library-hall", "market-hall") else [])
    proxy_lights = []
    if proxy_boxes:
        for level in range(building.floors):
            for fixture, position, tint, intensity, radius, kind, form in lighting.get(f"floor{level}", ()):
                proxy_lights.append((f"proxy_{fixture}", position, tint, intensity, radius, kind, form))
    door_records = []
    vegetation_by_file = {}
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = DOOR_FRAMES[0], DOOR_FRAMES[-1]
    for name, frame in zip(("Closed", "Opening", "Open", "Closing", "Closed again"), DOOR_FRAMES):
        scene.timeline_markers.new(name, frame=frame)
    for name, boxes in building.chunks.items():
        collection = new_collection(name)
        grouped = defaultdict(list)
        assets = []
        for index, box in enumerate(boxes):
            if isinstance(box, infinigen_library.MeshAsset):
                assets.append(box)
                continue
            pane = index if SURFACES[box.material][4] < 1 else None
            grouped[box.material, visibility.owners(name, box), pane].append(box)
        meshes = []
        for index, ((material, cells, pane), group) in enumerate(grouped.items()):
            mesh = mesh_for_boxes(collection, materials[material], group,
                                  f"{name}_b{index}" if cells or pane is not None else None,
                                  repeats=repeats).data
            meshes.append(mesh)
            if cells:
                visibility.batches.append((name, f"node_{mesh.name}", cells))
        for index, asset in enumerate(assets):
            cells = visibility.owners(name, asset)
            mesh = mesh_for_asset(collection, materials[asset.material], asset,
                                  f"{name}_asset{index}_{asset.asset_id}").data
            meshes.append(mesh)
            if cells:
                visibility.batches.append((name, f"node_{mesh.name}", cells))
        finishes = building.finishes.get(name, ())
        grouped_finishes = defaultdict(list)
        for box in finishes:
            grouped_finishes[box.material, visibility.owners(name, box)].append(box)
        for index, ((material, cells), group) in enumerate(grouped_finishes.items()):
            mesh = mesh_for_boxes(collection, materials[material], group,
                                  f"finish_{name}_{index}", repeats=repeats).data
            meshes.append(mesh)
            if cells:
                visibility.batches.append((name, f"node_{mesh.name}", cells))
        if name == "shell" and proxy_boxes:
            grouped_proxy = defaultdict(list)
            for box in proxy_boxes:
                grouped_proxy[box.material].append(box)
            for index, (material, group) in enumerate(sorted(grouped_proxy.items())):
                mesh = mesh_for_boxes(collection, materials[material], group,
                                      f"proxy_{name}_{index}_{material}", repeats=repeats).data
                meshes.append(mesh)
        if name == "shell" and interior_map_spec:
            for index, box in enumerate(interior_map_spec["boxes"]):
                portal = mesh_for_boxes(
                    collection, materials[box.material], [box],
                    f"interior_map_portal_{box.material}_{index}", repeats=repeats)
                # Never capture the portal material into the room atlases.
                portal.hide_render = True
                meshes.append(portal.data)
        door_meshes = []
        all_boxes = [*boxes, *finishes]
        for leaf in building.leaves:
            if leaf.chunk != name:
                continue
            opened = not leaf.street or building.street_doors == "open"
            static, transform = build_door(collection, leaf, materials, opened, repeats)
            door_meshes.extend(static)
            if bake_door_window and leaf.interaction_id == "shopfront_0":
                opening = open_door_transform(leaf)
                open_door_meshes.update((mesh, opening) for mesh in static)
            door_records.append((leaf, opened, [mesh.name for mesh in static]))
            for box in leaf.parts:
                vertices = [transform @ Vector((x, y, z))
                            for x in (box.low[0], box.high[0])
                            for y in (box.low[1], box.high[1])
                            for z in (box.low[2], box.high[2])]
                all_boxes.append(Box(tuple(min(v[i] for v in vertices) for i in range(3)),
                                     tuple(max(v[i] for v in vertices) for i in range(3)),
                                     box.material))
        collide = not name.startswith("detail")
        lights = lighting.get(name, ())
        if name == "shell" and proxy_lights:
            lights = [*lights, *proxy_lights]
        for fixture, position, tint, intensity, radius, kind, form in lights:
            if fixture.startswith("proxy_"):
                continue
            light = bpy.data.lights.new(f"lamp_{fixture}", "AREA" if form == "panel" else kind.upper())
            light.color = tint
            light.energy = intensity * 35
            if form == "panel":
                light.shape, light.size, light.size_y = "RECTANGLE", *PANEL_SIZE
            else:
                light.shadow_soft_size = .08
            if kind == "spot":
                light.spot_size, light.spot_blend = 1.88, 1 - .55 / .94
            light.use_custom_distance = True
            light.cutoff_distance = radius
            node = bpy.data.objects.new(light.name, light)
            collection.objects.link(node)
            node.location = position
        file = f"{name}.ogex"
        exports.append((name, file, meshes, door_meshes, collide, lights))
        bounds = [fn(getattr(box, attr)[axis] + (fn(0, box.slope) if axis == 2 else 0)
                     for box in all_boxes)
                  for fn, attr in ((min, "low"), (max, "high")) for axis in range(3)]
        vegetation = getattr(building, "vegetation", ()) if name == "shell" else ()
        if vegetation:
            add_vegetation_visual(collection, materials,
                                  placement_geometry(vegetation))
            vegetation_by_file[file] = vegetation
            for placement in vegetation:
                low, high = placement.bounds()
                for axis in range(3):
                    bounds[axis] = min(bounds[axis], low[axis])
                    bounds[axis + 3] = max(bounds[axis + 3], high[axis])
        chunks.append(dict(id=name, uri=file, aabb=bounds, collision=collide))
    if interior_map_spec:
        render_interior_map_atlases(interior_map_spec, out, scene)
    if bake_options is not None:
        receivers = [mesh for name, _, meshes, _, _, _ in exports if name != "shell"
                     for mesh in meshes if SURFACES[mesh.materials[0].name][4] == 1
                     and mesh.materials[0].name not in ("fixture_diffuser", "fixture_body")]
        door_patch = None
        if bake_door_window:
            shop = next(room["xy"] for room in building.rooms if room["id"] == "shop0")
            door_patch = (open_door_meshes, shop, building.h)
        bake(out, receivers, [mesh for _, _, _, doors, _, _ in exports for mesh in doors],
             *bake_options, cells=visibility.cells[1:], door_patch=door_patch)
    if not bake_door_window:
        (out / "city_lm_door_window.txt").unlink(missing_ok=True)
    for _, file, meshes, door_meshes, collide, lights in exports:
        content = "".join(ogex(meshes + door_meshes, collide, lights))
        if file in vegetation_by_file:
            content += vegetation_ogex(vegetation_by_file[file])
        (out / file).write_text(content, encoding="ascii")
        for mesh in door_meshes:
            bpy.data.meshes.remove(mesh)
    b = building
    depth = getattr(b, "depth", DEPTH)
    manifest = [
        f"GEFS_BUILDING {4 if any(leaf.slide_z for leaf in b.leaves) else 3 if hasattr(b, 'primary_entry') else 2 if b.building_type == 'walkup' else 1}",
        f"building {b.w:.6f} {depth:.6f} {b.h:.6f} {b.floors}",
        f"core {b.left:.6f} {b.right:.6f} {STAIR_START:.6f} {STAIR_END:.6f}",
        (f"entries {len(b.street_entries)} " +
         " ".join(f"{sum(entry[:2]) / 2:.6f}" for entry in b.street_entries)
         if b.building_type == "walkup" or hasattr(b, "primary_entry") else
         "entries " + " ".join(f"{x:.6f}" for x in (b.c / 2, b.c, b.c * 1.5))),
        "entry_spans " + " ".join(f"{x:.6f}" for o in b.street_entries for x in o[:2]),
    ]
    if hasattr(b, "primary_entry"):
        manifest.append(f"primary_entry {b.primary_entry}")
        for rect in b.footprint_rects:
            manifest.append("footprint_rect " + " ".join(f"{n:.6f}" for n in rect))
    for balcony in b.balconies:
        left, front, right, _ = balcony["xy"]
        manifest.append(f"balcony {balcony['floor']} {left:.6f} {right:.6f} {front:.6f}")
    if b.use_shafts:
        left, _, _ = b.escape_point(b.c, DEPTH, 0)
        start, _, _ = b.escape_point(b.c, ESCAPE_START, 0)
        end, _, _ = b.escape_point(b.c, ESCAPE_END, 0)
        manifest.append(f"rear_parallel {left:.6f} {start:.6f} {end:.6f}")
    for chunk in chunks:
        manifest.append(f"chunk {chunk['id']} {chunk['uri']} {int(chunk['collision'])}")
    for leaf, opened, names in door_records:
        motion = " ".join(f"{n:.8f}" for n in (*leaf.pivot, leaf.slide, leaf.turn,
                                                  *((leaf.slide_z,) if leaf.slide_z else ())))
        manifest.append(f"{'door_z' if leaf.slide_z else 'door'} {leaf.interaction_id} {leaf.chunk} {int(opened)} "
                        f"{motion} {len(names)} {' '.join(names)}")
    (out / "building.stream").write_text("\n".join(manifest) + "\n", encoding="ascii")
    visibility.write(out / "building.visibility")
    metadata = building_metadata(b, chunks)
    metadata["material_uv_repeat_m"] = repeats
    if interior_map_spec:
        metadata["interior_map"] = public_spec(interior_map_spec)
    (out / "building.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="ascii")
    mapping = getattr(b, "interior_mapping", None)
    if mapping is not None:
        (out / "interior_mapping.json").write_text(
            json.dumps(mapping, indent=2) + "\n", encoding="ascii")
    else:
        (out / "interior_mapping.json").unlink(missing_ok=True)
    surfaces = getattr(b, "interior_surfaces", None)
    if surfaces is not None:
        (out / "interior_surfaces.json").write_text(
            json.dumps(surfaces, indent=2) + "\n", encoding="ascii")
    else:
        (out / "interior_surfaces.json").unlink(missing_ok=True)
    if proxy_boxes:
        summary = interior_proxy_summary(b, proxy_boxes)
        summary["proxy_lights"] = len(proxy_lights)
        (out / "interior_proxy.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="ascii")
    else:
        (out / "interior_proxy.json").unlink(missing_ok=True)
    if interior_map_spec:
        write_json(interior_map_spec, out / "interior_map.json")
        (out / "interior_map.txt").write_text(runtime_text(interior_map_spec), encoding="ascii")
    else:
        (out / "interior_map.json").unlink(missing_ok=True)
        (out / "interior_map.txt").unlink(missing_ok=True)
    # Route expectations are test data, not inputs to runtime residency.
    with (out / "walks.txt").open("w", encoding="ascii") as stream:
        for name, points in b.routes:
            stream.write(f"{name} {len(points)}\n")
            for point in points:
                stream.write(" ".join(f"{n:.6f}" for n in point) + "\n")
    scene.frame_set(DOOR_FRAMES[2] if b.street_doors == "open" else DOOR_FRAMES[0])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "building.blend"))
