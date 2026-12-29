"""Preprocess Infinigen Indoors individual asset exports for GEFS.

Run with the Infinigen environment (which provides bpy + PIL):

    D:\\tools\\infinigen-env\\Scripts\\python.exe scripts\\city_building\\infinigen_preprocess.py \
        --raw build\\k42-library-market-modeling\\infinigen-assets\\raw \
        --out Asset\\CityBuilding\\Infinigen

Each input folder contains the raw OBJ/MTL/baked PNG export produced by
``python -m infinigen_examples.generate_individual_assets ... --export obj``.
This script joins the single asset object, grounds it at z=0 and centers its
XY footprint, optionally decimates it to a GEFS-friendly triangle budget,
stores a compact triangle mesh JSON (vertices/triangles/UVs) and converts the
baked PBR maps to GEFS-compatible RGBA PNGs named
``city_<material>_{base,normal,mra}.png`` (max 512x512, RGBA8).
"""

import argparse
import hashlib
import json
from pathlib import Path

import bpy
import numpy as np
from PIL import Image


RAW_EXPORT_ROOT_NOTE = "build/k42-library-market-modeling/infinigen-assets/raw"
UPSTREAM = "D:/tools/infinigen @ 3a33ea7 (Infinigen Indoors individual assets + Blender OBJ export/bake)"

ASSETS = [
    dict(id="desk", raw="desk_s0", export="export_000",
         factory="infinigen.assets.objects.shelves.SimpleDeskFactory", seed=0,
         max_tris=900, smooth=False),
    dict(id="bookcase", raw="bookcase_s1", export="export_001",
         factory="infinigen.assets.objects.shelves.SimpleBookcaseFactory", seed=1,
         max_tris=320, smooth=False),
    dict(id="large_shelf", raw="large_shelf_s1", export="export_001",
         factory="infinigen.assets.objects.shelves.LargeShelfFactory", seed=1,
         max_tris=450, smooth=False),
    dict(id="cell_shelf", raw="cell_shelf_s1", export="export_001",
         factory="infinigen.assets.objects.shelves.CellShelfFactory", seed=1,
         max_tris=480, smooth=False),
    dict(id="dining_table", raw="dining_table_s1", export="export_001",
         factory="infinigen.assets.objects.tables.TableDiningFactory", seed=1,
         max_tris=520, smooth=False),
    dict(id="chair", raw="chair_s1", export="export_001",
         factory="infinigen.assets.objects.seating.chairs.ChairFactory", seed=1,
         max_tris=140, smooth=True),
    dict(id="office_chair", raw="office_chair_s1", export="export_001",
         factory="infinigen.assets.objects.seating.chairs.OfficeChairFactory", seed=1,
         max_tris=260, smooth=True),
    dict(id="bar_chair", raw="bar_chair_s1", export="export_003",
         factory="infinigen.assets.objects.seating.chairs.BarChairFactory", seed=3,
         max_tris=700, smooth=True),
    dict(id="desk_lamp", raw="desk_lamp_s1", export="export_001",
         factory="infinigen.assets.objects.lamp.DeskLampFactory", seed=1,
         max_tris=520, smooth=True),
    dict(id="book_stack", raw="book_stack_s1", export="export_001",
         factory="infinigen.assets.objects.table_decorations.BookStackFactory", seed=1,
         max_tris=220, smooth=False),
    dict(id="rug", raw="rug_s1", export="export_001",
         factory="infinigen.assets.objects.elements.RugFactory", seed=1,
         max_tris=508, smooth=False),
    dict(id="pallet", raw="pallet_s1", export="export_001",
         factory="infinigen.assets.objects.elements.warehouses.PalletFactory", seed=1,
         max_tris=450, smooth=False),
    dict(id="bowl", raw="bowl_s1", export="export_001",
         factory="infinigen.assets.objects.tableware.BowlFactory", seed=1,
         max_tris=160, smooth=True),
    dict(id="jar", raw="jar_s1", export="export_001",
         factory="infinigen.assets.objects.tableware.JarFactory", seed=1,
         max_tris=220, smooth=True),
]

REJECTED = [
    dict(id="rack_s1", factory="infinigen.assets.objects.elements.warehouses.RackFactory",
         seed=1, reason="multi-object pallet rack; full export is 6.40 m tall (exceeds 3.2 m storey) "
                        "and includes 8 pallet texture sets; large_shelf/pallet used instead"),
    dict(id="fruit_container_s1", factory="infinigen.assets.objects.tableware.FruitContainerFactory",
         seed=1, reason="4,053,184 triangles / 452 MB raw OBJ / 17 baked texture sets; "
                        "empty container only 0.17 m; basket/jar used instead"),
    dict(id="monitor_s1", factory="infinigen.assets.objects.appliances.MonitorFactory",
         seed=1, reason="not required by the current library/market program; kiosk/terminal "
                        "placeholders remain architectural joinery + detail boxes"),
    dict(id="kitchen_island_s1", factory="infinigen.assets.objects.shelves.KitchenIslandFactory",
         seed=1, reason="4.25 m long domestic kitchen island with 11 material sets and 169k triangles; "
                        "market stall counters remain the frozen stall generator"),
    dict(id="arm_chair_s1", factory="infinigen.assets.objects.seating.ArmChairFactory",
         seed=1, reason="many disconnected soft-upholstery shells; collapse decimation is only intact at "
                        "~8000 triangles (602 KiB mesh) while lower targets shatter the mesh; "
                        "triangle budget too high for repeated indoor placement, so excluded from catalog"),
    dict(id="basket_s1", factory="infinigen.assets.objects.organizer.basket.BasketBaseFactory",
         seed=1, reason="woven basket has many separate strand sheets; after welding collapse decimation "
                        "saturates at 44,555 triangles (target 160 tri) and planar/unsubdivide do not "
                        "reduce it further; bowl/jar assets used instead"),
]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _material_name(asset_id):
    return f"infinigen_{asset_id}"


def _import_and_normalize(obj_path, max_tris, smooth):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(obj_path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"no mesh objects imported from {obj_path}")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # OBJ import splits vertices at UV/normal seams; weld them so collapse
    # decimation can continue past seam boundaries while keeping loop UVs.
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh = obj.data
    mesh.calc_loop_triangles()
    src_tris = len(mesh.loop_triangles)
    if src_tris > max_tris:
        modifier = obj.modifiers.new("gefs_decimate", "DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = max(1e-5, max_tris / src_tris)
        modifier.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        mesh = obj.data
        mesh.calc_loop_triangles()
    # Triangulate any remaining polygons.
    if any(len(p.vertices) != 3 for p in mesh.polygons):
        modifier = obj.modifiers.new("gefs_tri", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        mesh = obj.data
        mesh.calc_loop_triangles()
    for polygon in mesh.polygons:
        polygon.use_smooth = bool(smooth)
    mesh.update()
    mesh.calc_loop_triangles()
    uv_data = mesh.uv_layers.active.data if mesh.uv_layers.active else None
    vertices = [tuple(v.co) for v in mesh.vertices]
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    cx, cy, minz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, min(zs)
    normalized = [(round(x - cx, 5), round(y - cy, 5), round(z - minz, 5)) for x, y, z in vertices]
    triangles, uvs = [], []
    for tri in mesh.loop_triangles:
        triangles.append([int(tri.vertices[0]), int(tri.vertices[1]), int(tri.vertices[2])])
        if uv_data is not None:
            tri_uv = []
            for loop_index in tri.loops:
                u, v = uv_data[loop_index].uv
                tri_uv.extend((round(float(u), 5), round(float(v), 5)))
            uvs.append(tri_uv)
        else:
            uvs.append([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    dims = (round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4))
    return normalized, triangles, uvs, dims, src_tris


def _convert_textures(export_dir, out_textures, material):
    mtl = next(export_dir.glob("*.mtl"))
    maps = {}
    for line in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        tag, value = parts[0], parts[1].strip()
        filename = value.split()[-1]
        if tag in ("map_Kd", "map_Bump", "map_Pr", "map_Pm") and tag not in maps:
            maps[tag] = filename
    tex_dir = export_dir / "textures"
    if not tex_dir.exists():
        tex_dir = export_dir

    def locate(name):
        for base in (tex_dir, export_dir):
            candidate = base / name
            if candidate.exists():
                return candidate
        return None

    def load_rgb(name, fallback):
        path = locate(name) if name else None
        if path is None:
            return Image.new("RGB", (512, 512), fallback)
        image = Image.open(path).convert("RGB")
        if image.size != (512, 512):
            image = image.resize((512, 512), Image.LANCZOS)
        return image

    diffuse = load_rgb(maps.get("map_Kd"), (180, 180, 180))
    normal = load_rgb(maps.get("map_Bump"), (128, 128, 255))
    rough_name = maps.get("map_Pr")
    metal_name = maps.get("map_Pm")
    roughness = load_rgb(rough_name, (153, 153, 153)) if rough_name else Image.new("RGB", (512, 512), (153, 153, 153))
    metal = load_rgb(metal_name, (0, 0, 0)) if metal_name else Image.new("RGB", (512, 512), (0, 0, 0))

    base_rgba = diffuse.convert("RGBA")
    base_rgba.putalpha(255)
    normal_rgba = normal.convert("RGBA")
    normal_rgba.putalpha(255)
    metal_gray = metal.convert("L")
    rough_gray = roughness.convert("L")
    mra = Image.merge("RGBA", (metal_gray, rough_gray, Image.new("L", (512, 512), 255),
                               Image.new("L", (512, 512), 255)))
    out = {}
    for tag, image in (("base", base_rgba), ("normal", normal_rgba), ("mra", mra)):
        path = out_textures / f"city_{material}_{tag}.png"
        image.save(path, optimize=True)
        if path.stat().st_size > 1024 * 1024:
            raise RuntimeError(f"texture too large for GEFS: {path}")
        out[tag] = path.name
    pixels = np.asarray(diffuse, dtype=np.float64) / 255.0
    average = [round(float(v), 4) for v in pixels.reshape(-1, 3).mean(axis=0)]
    return out, average, maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    meshes_dir = args.out / "meshes"
    textures_dir = args.out / "textures"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    textures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest_assets = manifest.get("assets", {})
    for spec in ASSETS:
        if args.only and spec["id"] not in args.only:
            continue
        export_dir = args.raw / spec["raw"] / spec["export"]
        obj_path = export_dir / f"{spec['export']}.obj"
        if not obj_path.exists():
            raise FileNotFoundError(obj_path)
        print(f"[infinigen-preprocess] {spec['id']} <- {obj_path.name} ({export_dir.name})")
        vertices, triangles, uvs, dims, src_tris = _import_and_normalize(
            obj_path, spec["max_tris"], spec["smooth"])
        material = _material_name(spec["id"])
        textures, average, source_maps = _convert_textures(export_dir, textures_dir, material)
        mesh_path = meshes_dir / f"{spec['id']}.json"
        payload = dict(
            asset_id=spec["id"], material=material, smooth=spec["smooth"],
            units="m", axes="building-local Z-up, bottom-center origin",
            dimensions=dims,
            vertices=[list(v) for v in vertices],
            triangles=triangles,
            uvs=uvs,
            source=dict(factory=spec["factory"], seed=spec["seed"],
                        raw_export=f"{RAW_EXPORT_ROOT_NOTE}/{spec['raw']}/{spec['export']}",
                        upstream=UPSTREAM),
        )
        mesh_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        manifest_assets[spec["id"]] = dict(
            material=material,
            mesh=f"meshes/{spec['id']}.json",
            mesh_sha256=_sha256(mesh_path),
            mesh_bytes=mesh_path.stat().st_size,
            dimensions_m=list(dims),
            vertices=len(vertices), triangles=len(triangles),
            source_triangles=src_tris, decimated=len(triangles) < src_tris,
            smooth=spec["smooth"],
            average_color=average,
            textures={tag: dict(file=f"textures/{name}",
                                sha256=_sha256(textures_dir / name),
                                bytes=(textures_dir / name).stat().st_size)
                      for tag, name in textures.items()},
            raw_baked_maps=source_maps,
            source=payload["source"],
        )
        print(f"  tris {len(triangles)} (src {src_tris}), verts {len(vertices)}, dims {dims}, "
              f"mesh {mesh_path.stat().st_size // 1024} KiB")
    manifest["schema"] = 1
    manifest["assets"] = manifest_assets
    manifest["upstream"] = UPSTREAM
    manifest["rejected_evaluations"] = REJECTED
    manifest["notes"] = [
        "Generated with Infinigen Indoors individual asset pipeline and baked OBJ export.",
        "Meshes are decimated/grounded/centered for GEFS placement; UVs and baked PBR maps preserved.",
        "Textures are converted to GEFS RGBA PNGs (max 512x512) and copied by export.build_material.",
        "No runtime procedural material system is implemented in this task.",
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[infinigen-preprocess] wrote", manifest_path)


if __name__ == "__main__":
    main()
