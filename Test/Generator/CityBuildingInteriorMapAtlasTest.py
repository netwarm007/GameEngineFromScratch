"""EEVEE regression for interior-map floor-face capture.

Run inside Blender:

    blender --background --factory-startup --python-exit-code 1 \
        --python Test/Generator/CityBuildingInteriorMapAtlasTest.py -- <out-dir>

Builds a synthetic room with a lit floor finish, a floor mat decal, a rug
asset, a furniture asset with a low cross-bar, a desk and a ceiling light
fixture.  It renders the atlas through ``render_interior_map_atlases`` and
verifies the floor cell contains only floor surface/decals while the wall and
ceiling cells still capture furniture and the ceiling fixture.  It also
verifies the scene (objects, lights, hide states) is restored unchanged.
"""

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import bpy


def read_png(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    offset = 8
    width = height = None
    rows = []
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        tag = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if tag == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert (depth, color, interlace) == (8, 6, 0), (depth, color, interlace)
        elif tag == b"IDAT":
            raw = zlib.decompress(body)
        elif tag == b"IEND":
            break
    stride = width * 4
    for y in range(height):
        row = raw[y * (stride + 1):(y + 1) * (stride + 1)]
        assert row[0] == 0, "only unfiltered PNG rows are expected"
        rows.append([tuple(row[1 + x * 4:1 + x * 4 + 4]) for x in range(width)])
    return width, height, rows


def material(name, color, *, emission=0.0, roughness=.55, bump=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    if bump:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        bump_node = nodes.new("ShaderNodeBump")
        bump_node.inputs["Strength"].default_value = .35
        links.new(noise.outputs["Fac"], bump_node.inputs["Height"])
        links.new(bump_node.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def box_geometry(low, high):
    x0, y0, z0 = low
    x1, y1, z1 = high
    vertices = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (1, 2, 6, 5),  # +X
        (2, 3, 7, 6),  # +Y
        (3, 0, 4, 7),  # -X
    ]
    return vertices, faces


def add_mesh(name, boxes, materials, *, face_materials=None):
    vertices = []
    faces = []
    material_indices = []
    for index, (low, high) in enumerate(boxes):
        box_vertices, box_faces = box_geometry(low, high)
        base = len(vertices)
        vertices.extend(box_vertices)
        faces.extend(tuple(base + corner for corner in face) for face in box_faces)
        material_index = 0 if face_materials is None else face_materials[index]
        material_indices.extend([material_index] * len(box_faces))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    if face_materials is not None:
        for polygon, material_index in zip(mesh.polygons, material_indices):
            polygon.material_index = material_index
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def classify(pixels):
    counts = {"green": 0, "blue": 0, "yellow": 0, "magenta": 0,
              "red": 0, "orange": 0, "tan": 0, "gray": 0, "dark": 0}
    for r, g, b, _ in pixels:
        if r > 90 and b > 90 and g < min(r, b) * .5:
            counts["magenta"] += 1
        elif b > 70 and b > r * 1.5 and b > g * 1.3:
            counts["blue"] += 1
        elif g > 40 and g > r * 1.35 and g > b * 1.35:
            counts["green"] += 1
        elif r > 70 and g > 60 and b < g * .65 and g > r * .78:
            counts["yellow"] += 1
        elif r > 70 and g > 25 and b < g * .6 and g <= r * .78 and r > g * 1.35:
            counts["orange"] += 1
        elif r > 45 and r > g * 1.7 and r > b * 1.7:
            counts["red"] += 1
        elif r > 80 and g > 60 and b < g * .85 and r > b * 1.15:
            counts["tan"] += 1
        elif max(r, g, b) < 45:
            counts["dark"] += 1
        else:
            counts["gray"] += 1
    return counts


def cell_pixels(rows, cell, col, row):
    return [pixel for y in range(row * cell, (row + 1) * cell)
            for pixel in rows[y][col * cell:(col + 1) * cell]]


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = Path(args[0] if args else "interior-map-atlas-test").resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "scripts"))
    from city_building.interior_map import FACE_ORDER, render_interior_map_atlases

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    floor_mat = material("test_floor_green", (.04, .42, .06), roughness=.45, bump=True)
    decal_mat = material("test_floor_decal_blue", (.02, .04, .85))
    rug_mat = material("infinigen_rug", (.85, .75, .02))
    wall_mat = material("test_wall_tan", (.45, .34, .20))
    ceiling_mat = material("test_ceiling_gray", (.22, .22, .24))
    fixture_mat = material("fixture_diffuser", (.90, .0, .90), emission=4.0)
    fixture_body_mat = material("fixture_body", (.05, .05, .06))
    furniture_mat = material("test_furniture_red", (.65, .01, .01))
    asset_mat = material("infinigen_dining_table", (.55, .01, .01))
    blocker_mat = material("test_composite_blocker_orange", (.85, .25, .0))

    # Room shell [0, 4] x [0, 3] x [0, 2.92]; walls 0.2 m thick.
    add_mesh("shell_wall_test", [
        ((4.0, 0.0, 0.0), (4.2, 3.0, 2.92)),
        ((-.2, 0.0, 0.0), (0.0, 3.0, 2.92)),
        ((0.0, 3.0, 0.0), (4.0, 3.2, 2.92)),
        ((0.0, -.2, 0.0), (4.0, 0.0, 2.92)),
        ((0.0, 0.0, 2.908), (4.0, 3.0, 2.921)),
    ], [wall_mat])
    add_mesh("finish_floor0_test_ceiling", [
        ((0.0, 0.0, 2.908), (4.0, 3.0, 2.921)),
    ], [ceiling_mat])
    # Composite floor finish object also contains a blocker box above the slab
    # (the real exporter groups floor and ceiling boxes of one material/object).
    add_mesh("finish_floor0_test_composite", [
        ((0.0, 0.0, -.001), (4.0, 3.0, .004)),
        ((.15, .15, .90), (1.15, 1.15, 1.0)),
    ], [floor_mat, blocker_mat], face_materials=[0, 1])
    add_mesh("detail0_floor_mat", [
        ((.45, .45, .006), (1.45, 1.15, .014)),
    ], [decal_mat])
    add_mesh("detail0_asset0_rug", [
        ((2.05, .30, .006), (3.25, 1.20, .012)),
    ], [rug_mat])
    # Furniture asset with a low upward cross-bar inside the floor slab and a
    # tall body: the whole asset must be excluded from floor capture.
    add_mesh("floor0_asset0_dining_table", [
        ((2.35, 1.55, .005), (3.35, 2.35, .018)),
        ((2.35, 1.55, .40), (3.35, 2.35, .80)),
    ], [asset_mat])
    add_mesh("floor0_desk_box", [
        ((3.15, 1.75, .40), (3.85, 2.45, .82)),
    ], [furniture_mat])
    add_mesh("finish_floor0_fixture", [
        ((1.35, 1.05, 2.855), (2.25, 1.75, 2.92)),
        ((1.40, 1.10, 2.837), (2.20, 1.70, 2.861)),
    ], [fixture_body_mat, fixture_mat], face_materials=[0, 1])

    light_data = bpy.data.lights.new("lamp_test_floor", "AREA")
    light_data.energy = 120.0
    light_data.shape = "RECTANGLE"
    light_data.size = .5
    light_data.size_y = .96
    light_data.color = (1.0, .96, .88)
    light = bpy.data.objects.new("lamp_test_floor", light_data)
    scene.collection.objects.link(light)
    light.location = (2.0, 1.5, 2.82)

    before_objects = {obj.name: (obj.type, obj.hide_render)
                      for obj in bpy.data.objects}
    before_lights = len([obj for obj in bpy.data.objects if obj.type == "LIGHT"])
    before_meshes = len(bpy.data.meshes)

    cell = 64
    spec = {
        "atlas_layout": {"columns": 3, "rows": 2, "cell_size": cell,
                         "face_order": list(FACE_ORDER)},
        "rooms": [{
            "material": "interior_map_floor_capture_test_f0",
            "atlas": "floor_capture_atlas.png",
            "box_min": [0.0, 0.0, 0.0],
            "box_max": [4.0, 3.0, 2.92],
        }],
    }
    render_interior_map_atlases(spec, out, scene)

    after_objects = {obj.name: (obj.type, obj.hide_render)
                     for obj in bpy.data.objects}
    assert after_objects == before_objects, (
        set(before_objects) ^ set(after_objects),
        {name: (before_objects.get(name), after_objects.get(name))
         for name in before_objects if before_objects[name] != after_objects.get(name)})
    assert len(bpy.data.meshes) == before_meshes, (
        before_meshes, len(bpy.data.meshes))
    after_lights = len([obj for obj in bpy.data.objects if obj.type == "LIGHT"])
    assert after_lights == before_lights == 1, (before_lights, after_lights)
    assert any(obj.name == "floor0_asset0_dining_table" for obj in bpy.data.objects)
    assert any(obj.name == "floor0_desk_box" for obj in bpy.data.objects)
    assert any(obj.name == "finish_floor0_fixture" for obj in bpy.data.objects)

    atlas_path = out / "floor_capture_atlas.png"
    width, height, rows = read_png(atlas_path)
    assert (width, height) == (cell * 3, cell * 2), (width, height)
    cells = {FACE_ORDER[index]: cell_pixels(
        rows, cell, index % 3, index // 3) for index in range(6)}
    counts = {face: classify(pixels) for face, pixels in cells.items()}
    floor = counts["-Z"]
    ceiling = counts["+Z"]
    side = counts["+X"]
    lit = [sum(pixel[:3]) / 3.0 for pixel in cells["-Z"]]
    mean_floor = sum(lit) / len(lit)
    variance = sum((value - mean_floor) ** 2 for value in lit) / len(lit)

    assert floor["green"] > 900, floor
    assert floor["blue"] > 40, floor       # floor mat decal preserved
    assert floor["yellow"] > 100, floor    # rug asset preserved
    assert floor["magenta"] == 0, floor    # ceiling fixture did not project
    assert floor["red"] == 0, floor        # desk and furniture asset absent
    assert floor["orange"] == 0, floor     # composite blocker box clipped
    assert mean_floor > 45.0, mean_floor   # real lights still illuminate floor
    assert variance > 2.0, variance        # bump/light shading retained
    assert side["red"] > 30, side          # wall cells still capture furniture
    assert side["tan"] > 300, side
    assert ceiling["magenta"] > 30, ceiling  # ceiling cell still captures fixture
    assert ceiling["gray"] > 300, ceiling

    report = {
        "all_passed": True,
        "atlas": str(atlas_path),
        "atlas_sha256": hashlib.sha256(atlas_path.read_bytes()).hexdigest(),
        "size": [width, height],
        "cell_size": cell,
        "floor_counts": floor,
        "ceiling_counts": ceiling,
        "side_counts": side,
        "floor_mean_luminance": round(mean_floor, 3),
        "floor_luminance_variance": round(variance, 3),
        "objects_restored": len(after_objects),
        "lights_preserved": after_lights,
    }
    (out / "floor_capture_atlas_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("FLOOR_CAPTURE_ATLAS_PASS", json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        print("FLOOR_CAPTURE_ATLAS_FAIL", repr(error), flush=True)
        raise
