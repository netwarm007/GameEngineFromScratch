"""Bake static window daylight and indirect illumination into a shared Cycles atlas."""

from array import array
import math
import os

import bpy
from bpy_extras.mesh_utils import mesh_linked_uv_islands
import numpy as np

from .appearance import _write_png


ATLAS_UV = "CityLightmap"
LIGHTMAP_RANGE = 4.0
LAYERS = ("window", "sky_bounce", "fixture_bounce", "sun_bounce")
WALL_FINISHES = {"shop_paint", "partition"}


def _receivers(meshes, cells=()):
    vertices, faces, surfaces, coords = [], [], [], []
    corners = {}
    for batch, mesh in enumerate(meshes):
        if len(mesh.materials) == 1 and mesh.materials[0].name in WALL_FINISHES:
            # Box panels around an opening share positions, but not vertex IDs.
            # Join the coplanar surface even if visibility put it in different batches.
            surface = mesh.materials[0].name
            for polygon in mesh.polygons:
                normal = tuple(round(v, 6) for v in polygon.normal)
                sample = polygon.center + .005 * polygon.normal
                room = next((name for name, low, high in cells
                             if all(a <= p <= b for p, a, b in zip(sample, low, high))), batch)
                face = []
                for index in polygon.vertices:
                    pos = mesh.vertices[index].co[:]
                    key = (room, surface, normal, pos)
                    if key not in corners:
                        corners[key] = len(vertices)
                        vertices.append(pos)
                    face.append(corners[key])
                faces.append(tuple(face))
        else:
            start = len(vertices)
            vertices.extend(vertex.co[:] for vertex in mesh.vertices)
            faces.extend(tuple(start + i for i in polygon.vertices) for polygon in mesh.polygons)
        surfaces.extend(mesh.materials[polygon.material_index] for polygon in mesh.polygons)
        coords.extend(loop.uv[:] for loop in mesh.uv_layers["UVMap"].data)
    target = bpy.data.meshes.new("City Lightmap Receiver")
    target.from_pydata(vertices, [], faces)
    target.update()
    indices = {}
    for polygon, surface in zip(target.polygons, surfaces):
        if surface.name not in indices:
            indices[surface.name] = len(target.materials)
            target.materials.append(surface)
        polygon.material_index = indices[surface.name]
    original = target.uv_layers.new(name="UVMap")
    for loop, uv in zip(original.data, coords):
        loop.uv = uv
    target.uv_layers.new(name=ATLAS_UV, do_init=False)
    target.uv_layers["UVMap"].active_render = True
    target.uv_layers.active = target.uv_layers[ATLAS_UV]
    return target


def _chart_pixels(mesh, size, footprint=0., *, surfaces=False):
    face_charts = np.empty(len(mesh.polygons), dtype=np.int32)
    for chart, faces in enumerate(mesh_linked_uv_islands(mesh)):
        face_charts[faces] = chart
    mesh.calc_loop_triangles()
    uvs = np.array([loop.uv[:] for loop in mesh.uv_layers[ATLAS_UV].data])
    # Integer coordinates below refer to texel centers in Blender's bake buffer.
    uvs = uvs * size - .5
    labels = np.full((size, size), -1, dtype=np.int32)
    if surfaces:
        groups = np.full_like(labels, -1)
        positions = np.zeros((size, size, 3), dtype=np.float32)
        group_ids = {}
        face_groups = []
        for face, chart in zip(mesh.polygons, face_charts):
            normal = face.normal
            plane = (*normal, normal.dot(mesh.vertices[face.vertices[0]].co))
            key = (chart, face.material_index, *(round(value, 4) for value in plane))
            face_groups.append(group_ids.setdefault(key, len(group_ids)))
    for tri in mesh.loop_triangles:
        p = uvs[list(tri.loops)]
        x0, y0 = np.maximum(0, np.ceil(p.min(axis=0) - footprint).astype(int))
        x1, y1 = np.minimum(size, np.floor(p.max(axis=0) + footprint).astype(int) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        deltas = np.roll(p, -1, axis=0) - p
        edges = [dx * (y - a[1]) - dy * (x - a[0]) for a, (dx, dy) in zip(p, deltas)]
        # A bilinear tap can reach a chart up to one mip texel away.
        padding = np.abs(deltas).sum(axis=1) * footprint
        inside = np.logical_and.reduce([edge >= -pad for edge, pad in zip(edges, padding)])
        inside |= np.logical_and.reduce([edge <= pad for edge, pad in zip(edges, padding)])
        chart = face_charts[tri.polygon_index]
        tile = labels[y0:y1, x0:x1]
        tile[inside] = np.where((tile[inside] == -1) | (tile[inside] == chart), chart, -2)
        if surfaces:
            area = deltas[0, 1] * deltas[2, 0] - deltas[0, 0] * deltas[2, 1]
            if area == 0:
                continue
            group = face_groups[tri.polygon_index]
            tile = groups[y0:y1, x0:x1]
            tile[inside] = np.where((tile[inside] == -1) | (tile[inside] == group), group, -2)
            a, b, c = (np.array(mesh.vertices[i].co) for i in tri.vertices)
            positions[y0:y1, x0:x1][inside] = (
                a + (edges[2][inside, None] * (b - a) + edges[0][inside, None] * (c - a)) / area)
    if surfaces:
        groups[labels < 0] = -1
        return labels, groups, positions
    return labels


def _limit_fixture_bounce(rgb, groups, positions):
    # Opposite taps predict a linear gradient without smoothing it. Require both
    # endpoints to disagree with the center before treating it as an outlier.
    luma_weights = np.array((.2126, .7152, .0722), dtype=np.float32)
    luma = rgb @ luma_weights
    padded_groups = np.pad(groups, 3, constant_values=-1)
    padded_pos = np.pad(positions, ((3, 3), (3, 3), (0, 0)))
    padded_luma = np.pad(luma, 3)
    padded_rgb = np.pad(rgb, ((3, 3), (3, 3), (0, 0)))
    height, width = groups.shape

    def tap(data, dy, dx):
        return data[3 + dy:3 + dy + height, 3 + dx:3 + dx + width]

    pairs = []
    count = np.zeros_like(groups, dtype=np.uint8)
    high = np.zeros_like(count)
    low = np.zeros_like(count)
    color = np.zeros_like(rgb)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        same = groups >= 0
        for radius in (1, 2, 3):
            y, x = dy * radius, dx * radius
            same &= (tap(padded_groups, y, x) == groups) & (tap(padded_groups, -y, -x) == groups)
            da = tap(padded_pos, y, x) - positions
            db = tap(padded_pos, -y, -x) - positions
            valid = (same & ((da ** 2).sum(axis=-1) <= .55 ** 2) &
                     ((db ** 2).sum(axis=-1) <= .55 ** 2) & (((da + db) ** 2).sum(axis=-1) < .02 ** 2))
            a, b = tap(padded_luma, y, x), tap(padded_luma, -y, -x)
            pairs.append(np.where(valid, (a + b) * .5, np.nan))
            count += valid
            high += valid & (luma > np.maximum(a, b))
            low += valid & (luma < np.minimum(a, b))
            color += np.where(valid[..., None], tap(padded_rgb, y, x) + tap(padded_rgb, -y, -x), 0.)

    limit = (count >= 4) & ((high * 4 >= count * 3) | (low * 4 >= count * 3))
    if not limit.any():
        return rgb
    samples = np.stack([pair[limit] for pair in pairs])
    prior = np.nanmedian(samples, axis=0)
    spread = np.nanmedian(np.abs(samples - prior), axis=0)
    tolerance = np.maximum(.012 + .12 * prior, 2.5 * spread)
    observed = luma[limit]
    target = np.clip(observed, np.maximum(0., prior - tolerance), prior + tolerance)
    base = np.where(observed[:, None] > 1e-5, rgb[limit], color[limit])
    base_y = base @ luma_weights
    filtered = rgb.copy()
    filtered[limit] = base * (target / np.maximum(base_y, 1e-8))[:, None]
    return filtered


def _denoise_lighting(rgb, charts, *, contiguous=False):
    valid = charts >= 0
    for axis in (0, 1):
        lights = np.swapaxes(rgb, 0, axis)
        groups = np.swapaxes(charts, 0, axis)
        covered = np.swapaxes(valid, 0, axis)
        accum = lights * 20
        weights = np.full(groups.shape, 20, dtype=np.float32)
        connected = covered
        for offset, weight in enumerate((15, 6, 1), start=1):
            same = (groups[:-offset] == groups[offset:]) & covered[:-offset]
            if contiguous:
                connected = connected[:-1] & same
                same = connected
            weight_map = (same * weight).astype(np.float32)
            accum[:-offset] += lights[offset:] * weight_map[..., None]
            accum[offset:] += lights[:-offset] * weight_map[..., None]
            weights[:-offset] += weight_map
            weights[offset:] += weight_map
        rgb = np.swapaxes(accum / weights[..., None], 0, axis)
    return rgb


def _baked_mip(rgb, charts, taps):
    size = taps.shape[0]
    step = rgb.shape[0] // size
    src_charts = charts.reshape(size, step, size, step)
    owned = (src_charts == taps[:, None, :, None]) & (taps[:, None, :, None] >= 0)
    samples = rgb.reshape(size, step, size, step, 3)
    sums = (samples * owned[..., None]).sum(axis=(1, 3))
    count = owned.sum(axis=(1, 3))
    return sums / np.maximum(count[..., None], 1), count > 0


def _encode_atlas(path, rgb, valid):
    size = rgb.shape[0]
    pixels = np.empty((size, size, 4), dtype=np.uint8)
    pixels[..., :3] = np.rint(np.sqrt(np.clip(rgb / LIGHTMAP_RANGE, 0, 1)) * 255)
    pixels[..., 3] = valid * 255
    _write_png(path, size, pixels[::-1].tobytes())


def _read_atlas(image, size):
    values = array("f", [0.]) * (4 * size * size)
    image.pixels.foreach_get(values)
    return np.frombuffer(values, dtype=np.float32).reshape(size, size, 4)[..., :3]


def _write_atlas(rgb, path, charts, mip_taps, written, fixture_surface=None):
    if fixture_surface is None:
        rgb = _denoise_lighting(rgb, charts)
    else:
        groups, positions = fixture_surface
        rgb = _denoise_lighting(_limit_fixture_bounce(rgb, groups, positions), groups, contiguous=True)
    temp = path.with_suffix(".tmp")
    written.append((temp, path))
    _encode_atlas(temp, rgb, True)
    for level, taps in enumerate(mip_taps, 1):
        output = path.with_stem(f"{path.stem}_mip{level}")
        temp = output.with_suffix(".tmp")
        written.append((temp, output))
        lower, valid = _baked_mip(rgb, charts, taps)
        _encode_atlas(temp, lower, valid)
    return rgb


def _door_window_delta(closed, opened, charts, positions, shop, height):
    left, front, right, back = shop
    x, y, z = np.moveaxis(positions, -1, 0)
    receiver = (charts >= 0) & (x > left) & (x < right) & (y > front) & (y < back) & (z >= 0) & (z < height)
    # Keep the pilot inside the first shop, with a soft end to its four metre reach.
    taper = np.clip((front + 4. - y), 0., 1.)
    delta = (np.clip(opened, 0., LIGHTMAP_RANGE) - np.clip(closed, 0., LIGHTMAP_RANGE))
    return np.where(receiver[..., None], delta * taper[..., None], 0.)


def _pad_window_delta(delta, charts, owners):
    filled = charts >= 0
    result = delta.copy()
    size = charts.shape[0]
    for _ in range(2):
        labels = np.pad(np.where(filled, owners, -1), 1, constant_values=-1)
        values = np.pad(result, ((1, 1), (1, 1), (0, 0)))
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            iy, ix = 1 + dy, 1 + dx
            valid = ((owners >= 0) & ~filled & (labels[iy:iy + size, ix:ix + size] == owners))
            result[valid] = values[iy:iy + size, ix:ix + size][valid]
            filled |= valid
    return result


def _write_door_window(out, delta, charts, owners, mip_taps, written):
    scale = float(np.abs(delta).max())
    if scale <= 0.0001:
        raise RuntimeError("The first shop door did not change any supported window receivers")
    delta[np.abs(delta) < scale / 254] = 0.
    padded = _pad_window_delta(delta, charts, owners)
    size = charts.shape[0]
    tile, gutter = 32, 4
    stride, count = tile + 2 * gutter, size // tile
    support = np.pad(np.any(padded != 0, axis=-1)[::-1], gutter)
    active = [(y, x) for y in range(count) for x in range(count)
              if support[y * tile:y * tile + stride, x * tile:x * tile + stride].any()]
    cols = max(int(np.ceil(np.sqrt(len(active)))), (count + stride - 1) // stride)
    rows = (len(active) + cols - 1) // cols
    levels = [(padded, np.ones_like(charts, dtype=bool))]
    levels.extend(_baked_mip(delta, charts, taps) for taps in mip_taps)
    for level, (values, valid) in enumerate(levels):
        edge, pitch, step, header = gutter >> level, stride >> level, tile >> level, count >> level
        source = np.pad(values[::-1], ((edge, edge), (edge, edge), (0, 0)))
        mask = np.pad(valid[::-1], edge, constant_values=level == 0)
        pixels = np.zeros((header + rows * pitch, cols * pitch, 4), dtype=np.uint8)
        for i, (y, x) in enumerate(active):
            packed_y, packed_x = divmod(i, cols)
            src = np.s_[y * step:y * step + pitch, x * step:x * step + pitch]
            dst_y, dst_x = header + packed_y * pitch, packed_x * pitch
            dst = pixels[dst_y:dst_y + pitch, dst_x:dst_x + pitch]
            dst[..., :3][mask[src]] = (128 + np.rint(127 * source[src][mask[src]] / scale)).astype(np.uint8)
            dst[..., 3] = 255 * mask[src]
            if level == 0:
                # The top rows of mip zero are the byte-addressed tile directory.
                pixels[y, x] = packed_x, packed_y, 0, 255
        suffix = f"_mip{level}" if level else ""
        path = out / f"city_lm_door_window{suffix}.png"
        temp = path.with_suffix(".tmp")
        written.append((temp, path))
        _write_png(temp, pixels.shape[1], pixels.tobytes(), height=pixels.shape[0])
    path = out / "city_lm_door_window.txt"
    temp = path.with_suffix(".txt.tmp")
    written.append((temp, path))
    temp.write_text(f"GEFS_DOOR_WINDOW 1 {size} {cols} {rows} {scale:.9g}\n", encoding="ascii")


def bake(out, receivers, door_meshes, size, samples, *, cells=(), door_patch=None):
    scene = bpy.context.scene
    old_world, old_engine = scene.world, scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.diffuse_bounces = 3
    scene.cycles.transparent_max_bounces = 8
    scene.render.threads_mode = "FIXED"
    scene.render.threads = min(8, os.cpu_count() or 1)

    world = bpy.data.worlds.new("City Bake World")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.73, .84, 1., 1.)
    scene.world = world
    sun = bpy.data.lights.new("City Bake Sun", "SUN")
    sun.energy = 3.0
    sun.angle = .0093
    sun_obj = bpy.data.objects.new(sun.name, sun)
    sun_obj.rotation_euler = (.65, 0., -.4)
    scene.collection.objects.link(sun_obj)

    meshes = set(receivers)
    local_lights, hidden, static_doors = [], [], []
    for obj in list(scene.objects):
        if obj.type == "LIGHT" and obj != sun_obj:
            local_lights.append(obj)
        if obj.type == "MESH" and (obj.data in meshes or obj.parent is not None):
            hidden.append((obj, obj.hide_render))
            obj.hide_render = True
    for mesh in door_meshes:
        door = bpy.data.objects.new("City Bake " + mesh.name, mesh)
        scene.collection.objects.link(door)
        static_doors.append(door)

    merged = _receivers(receivers, cells)
    receiver = bpy.data.objects.new(merged.name, merged)
    scene.collection.objects.link(receiver)
    bpy.ops.object.select_all(action="DESELECT")
    receiver.select_set(True)
    bpy.context.view_layer.objects.active = receiver
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=2. / size, margin_method="FRACTION")
    bpy.ops.object.mode_set(mode="OBJECT")
    if not all(-.001 <= u <= 1.001 and -.001 <= v <= 1.001
               for u, v in (d.uv[:] for d in merged.uv_layers[ATLAS_UV].data)):
        # With very high island counts the packer leaves islands outside 0..1 and
        # the bake silently writes zeros. A wider angle limit cuts the island count.
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(89.0), island_margin=2. / size,
                                 margin_method="FRACTION")
        bpy.ops.object.mode_set(mode="OBJECT")
    atlas_data = merged.uv_layers[ATLAS_UV].data
    charts, groups, positions = _chart_pixels(merged, size, surfaces=True)
    mip_taps = [_chart_pixels(merged, size >> level, footprint=1.) for level in (1, 2)]
    i = 0
    for mesh in receivers:
        layer = mesh.uv_layers.new(name=ATLAS_UV, do_init=False)
        for loop in layer.data:
            loop.uv = atlas_data[i].uv
            i += 1
        mesh.uv_layers.active = mesh.uv_layers["UVMap"]

    image = bpy.data.images.new("City Bake Target", width=size, height=size, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    nodes = []
    for material in merged.materials:
        image_node = material.node_tree.nodes.new("ShaderNodeTexImage")
        image_node.image = image
        material.node_tree.nodes.active = image_node
        nodes.append((material.node_tree.nodes, image_node))
    diffuser = bpy.data.materials["fixture_diffuser"].node_tree.nodes.get("Principled BSDF")
    emission = diffuser.inputs["Emission Strength"]
    old_emission = emission.default_value
    written = []

    def run_pass(name, kind):
        print(f"CITY_LIGHTMAP pass={name} atlas={size} samples={samples}", flush=True)
        result = bpy.ops.object.bake(type="DIFFUSE", pass_filter={kind}, use_clear=True,
                                     uv_layer=ATLAS_UV, margin=2, margin_type="EXTEND")
        if "FINISHED" not in result:
            raise RuntimeError(f"Cycles did not finish baking {name}: {result}")
        return _read_atlas(image, size)

    try:
        # DIFFUSE without COLOR stores lighting rather than rebaking material albedo.
        for name, kind in zip(LAYERS, ("DIRECT", "INDIRECT", "INDIRECT", "INDIRECT")):
            sky = name in ("window", "sky_bounce")
            local = name == "fixture_bounce"
            background.inputs["Strength"].default_value = .7 if sky else 0.
            sun_obj.hide_render = name != "sun_bounce"
            for lamp in local_lights:
                lamp.hide_render = not local
            emission.default_value = old_emission if local else 0.
            rgb = _write_atlas(run_pass(name, kind), out / f"city_lm_{name}.png", charts, mip_taps,
                               written, (groups, positions) if local else None)
            if name == "window" and door_patch:
                open_meshes, shop, height = door_patch
                moved = [(door, door.matrix_world.copy()) for door in static_doors if door.data in open_meshes]
                if not moved:
                    raise RuntimeError("The first shop door is missing from the bake")
                for door, _ in moved:
                    door.matrix_world = open_meshes[door.data]
                bpy.context.view_layer.update()
                try:
                    opened = _denoise_lighting(run_pass("door_window_open", kind), charts)
                finally:
                    for door, original in moved:
                        door.matrix_world = original
                    bpy.context.view_layer.update()
                delta = _door_window_delta(rgb, opened, charts, positions, shop, height)
                owners = _chart_pixels(merged, size, footprint=2.)
                _write_door_window(out, delta, charts, owners, mip_taps, written)
        for temp, path in written:
            temp.replace(path)
    finally:
        for temp, _ in written:
            temp.unlink(missing_ok=True)
        emission.default_value = old_emission
        for material_nodes, node in nodes:
            material_nodes.remove(node)
        bpy.data.images.remove(image)
        for obj, flag in hidden:
            obj.hide_render = flag
        for lamp in local_lights:
            lamp.hide_render = False
        for obj in [receiver, sun_obj, *static_doors]:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(merged)
        bpy.data.lights.remove(sun)
        scene.world = old_world
        bpy.data.worlds.remove(world)
        scene.render.engine = old_engine
