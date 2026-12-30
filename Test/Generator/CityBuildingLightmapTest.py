from pathlib import Path
import re
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from city_building.lightmap import (ATLAS_UV, _baked_mip, _chart_pixels, _denoise_lighting,
                                   _door_window_delta, _limit_fixture_bounce, _receivers)
from city_building.appearance import texture_repeats
from city_building.export import mesh_for_boxes, ogex
from city_building.geometry import Box


def check_chart_mask():
    mesh = bpy.data.meshes.new("Two Lightmap Charts")
    mesh.from_pydata([(x, y, 0) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1),
                                            (2, 0), (3, 0), (3, 1), (2, 1))],
                     [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    layer = mesh.uv_layers.new(name=ATLAS_UV)
    for loop, uv in zip(layer.data, ((0, 0), (.375, 0), (.375, 1), (0, 1),
                                     (.625, 0), (1, 0), (1, 1), (.625, 1))):
        loop.uv = uv

    labels, groups, positions = _chart_pixels(mesh, 8, surfaces=True)
    left, right = labels[0, 0], labels[0, 7]
    if left < 0 or right < 0 or left == right:
        raise AssertionError("Disconnected UV charts must have different labels")
    if (np.any(labels[:, :3] != left) or np.any(labels[:, 3:5] != -1) or
            np.any(labels[:, 5:] != right)):
        raise AssertionError("Only texels covered by UV triangles should be labeled")
    taps = _chart_pixels(mesh, 4, footprint=1.)
    light = np.repeat((labels == left)[..., None], 3, axis=2).astype(np.float32)
    mip, valid = _baked_mip(light, labels, taps)
    if not valid[:, 0].all() or not valid[:, 3].all() or valid[:, 1:3].any():
        raise AssertionError("Mip taps that reach more than one chart must be invalid")
    if np.any(mip[:, 0] != 1) or np.any(mip[:, 1:]):
        raise AssertionError("A bright chart must not contribute to adjacent dark or invalid texels")
    np.testing.assert_allclose(positions[4, 1], (.5, .5625, 0), atol=1e-6)
    if groups[4, 1] == groups[4, 6] or groups[4, 3] >= 0:
        raise AssertionError("Physical filtering must respect UV chart boundaries")


def check_denoise():
    charts = np.zeros((15, 15), dtype=np.int32)
    charts[:, 8:] = 1
    charts[12:, :8] = -1
    light = np.zeros((*charts.shape, 3), dtype=np.float32)
    light[:, :8] = .25
    light[5, 5] = 4
    light[13, 3] = 1

    filtered = _denoise_lighting(light, charts)
    if not .25 < filtered[5, 5, 0] < 1:
        raise AssertionError("An isolated firefly should be reduced, not dropped")
    if not .25 < filtered[5, 6, 0] < filtered[5, 5, 0]:
        raise AssertionError("Nearby texels on the same chart should share irradiance")
    if np.any(filtered[:, 8:]) or np.any(filtered[11, :5] != .25):
        raise AssertionError("Filtering must not borrow from other charts or padding")
    if np.any(filtered[12:, :8] != light[12:, :8]):
        raise AssertionError("Filtering must preserve the bake's chart padding")


def check_fixture_prior():
    y, x = np.indices((19, 19), dtype=np.float32)
    positions = np.stack((x * .08, y * .08, x * 0), axis=-1)
    groups = np.zeros(x.shape, dtype=np.int32)
    groups[:, 10:] = 1
    color = np.array((1., .8, .6), dtype=np.float32)
    ramp = (.4 + .02 * x + .01 * y + .5 * (x >= 10))[..., None] * color
    samples = ramp.copy()
    samples[5, 4] *= 5
    samples[12, 4] = 0
    filtered = _limit_fixture_bounce(samples, groups, positions)
    if not ramp[5, 4, 0] <= filtered[5, 4, 0] < ramp[5, 4, 0] * 1.2:
        raise AssertionError("A hot fixture-bounce outlier should move toward the physical prior")
    if not ramp[12, 4, 0] * .8 < filtered[12, 4, 0] <= ramp[12, 4, 0]:
        raise AssertionError("A dark fixture-bounce outlier should move toward the physical prior")
    np.testing.assert_allclose(filtered[12, 4] / filtered[12, 4, 0], color, atol=1e-6)
    filtered[5, 4] = ramp[5, 4]
    filtered[12, 4] = ramp[12, 4]
    np.testing.assert_allclose(filtered, ramp, atol=1e-6)
    np.testing.assert_array_equal(_limit_fixture_bounce(samples, groups, positions * 10), samples)

    groups[:, 10:] = 0
    np.testing.assert_allclose(_limit_fixture_bounce(ramp, groups, positions), ramp, atol=1e-6)
    groups[:, 9] = -1
    constant = np.where(x < 9, .25, 1.).astype(np.float32)[..., None] * color
    np.testing.assert_allclose(_denoise_lighting(constant, groups, contiguous=True), constant, atol=1e-6)


def check_wall_receiver():
    material = bpy.data.materials.new("shop_paint")
    other = bpy.data.materials.new("partition")
    panels = [
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        [(1, 0, 0), (2, 0, 0), (2, 0, 1), (1, 0, 1)],
        [(2, 0, 0), (2, 1, 0), (2, 1, 1), (2, 0, 1)],
        [(2, 0, 0), (3, 0, 0), (3, 0, 1), (2, 0, 1)],
        [(-1, 0, 0), (0, 0, 0), (0, 0, 1), (-1, 0, 1)],
    ]

    def mesh_for(panels, finish=material):
        mesh = bpy.data.meshes.new("Wall Test Render Batch")
        mesh.from_pydata([p for panel in panels for p in panel], [],
                         [tuple(range(i * 4, i * 4 + 4)) for i in range(len(panels))])
        mesh.update()
        mesh.materials.append(finish)
        mesh.uv_layers.new(name="UVMap")
        return mesh

    cells = [("south", (0, -1, 0), (3, 0, 1)), ("west", (-1, -1, 0), (0, 0, 1))]
    merged = _receivers([mesh_for(panels[:1]), mesh_for(panels[1:3]),
                         mesh_for(panels[3:4], other), mesh_for(panels[4:])], cells)
    vertices = [set(face.vertices) for face in merged.polygons]
    if (len(vertices[0] & vertices[1]) != 2 or vertices[1] & (vertices[2] | vertices[3]) or
            vertices[0] & vertices[4]):
        raise AssertionError("Coplanar walls should join across batches but not creases, materials, or rooms")
    obj = bpy.data.objects.new(merged.name, merged)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=2. / 512, margin_method="FRACTION")
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = merged.uv_layers[ATLAS_UV].data
    shared = vertices[0] & vertices[1]
    edge = [{mesh_loop.vertex_index: uv[i].uv[:] for i in face.loop_indices
             if (mesh_loop := merged.loops[i]).vertex_index in shared} for face in merged.polygons[:2]]
    if edge[0] != edge[1]:
        raise AssertionError("Unwrapping must assign matching UVs on both edges of the joined wall")


check_chart_mask()
check_denoise()
check_fixture_prior()
check_wall_receiver()


def check_door_window_support():
    positions = np.array([[(1, 1, 0), (1, 3.5, 0), (1, 4, 0), (1, -1, 0),
                           (1, 1, 3), (3, 1, 0), (1, 1, 0)]], dtype=np.float32)
    charts = np.array([[0, 0, 0, 0, 0, 0, -1]])
    closed = np.broadcast_to(np.array((.25, .5, .25)), positions.shape)
    opened = np.broadcast_to(np.array((.5, .25, .25)), positions.shape)
    delta = _door_window_delta(closed, opened, charts, positions, (0, 0, 2, 6), 3)
    np.testing.assert_array_equal(delta[0, :2], ((.25, -.25, 0), (.125, -.125, 0)))
    np.testing.assert_array_equal(delta[0, 2:], np.zeros((5, 3)))


check_door_window_support()


def check_texture_repeat_keeps_lightmap_uv_independent():
    material = bpy.data.materials.new("brick")
    outputs = []
    for repeat in (2., 1.):
        collection = bpy.data.collections.new("Texture Repeat Test")
        obj = mesh_for_boxes(collection, material, [Box((1, 2, 0), (3, 4, 1), "brick")],
                             repeats=texture_repeats((("brick", repeat, repeat),)))
        receiver = _receivers([obj.data])
        atlas = receiver.uv_layers[ATLAS_UV].data
        for i, loop in enumerate(atlas):
            loop.uv = ((i % 5) / 5, (i % 7) / 7)
        text = "".join(ogex([receiver], False, []))
        match = re.search(r'VertexArray \(attrib = "texcoord"\) \{float\[4\] \{(.*?)\}\}', text, re.S)
        if not match:
            raise AssertionError("Lightmap export must retain four-component UVs")
        values = np.array([float(v) for v in re.findall(r"-?\d+\.\d+", match.group(1))]).reshape(-1, 4)
        outputs.append(values)
    np.testing.assert_allclose(outputs[1][:, :2], outputs[0][:, :2] * 2, atol=1e-6)
    np.testing.assert_allclose(outputs[1][:, 2:], outputs[0][:, 2:], atol=1e-6)


check_texture_repeat_keeps_lightmap_uv_independent()
