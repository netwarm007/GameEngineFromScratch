import argparse
import hashlib
import json
import math
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STRUCTURE_SPEC = os.path.join(SCRIPT_DIR, "vegetation_structure_spec.json")
DEFAULT_APPEARANCE_SPEC = os.path.join(SCRIPT_DIR, "vegetation_appearance_spec.json")

# Design-doc mesh budgets: LOD0/LOD1/LOD2 triangle ranges per family.
FAMILY_TRIANGLE_BUDGETS = {
    "shrub": [(2000, 6000), (600, 1800), (160, 500)],
    "broadleaf": [(15000, 35000), (4000, 10000), (800, 2000)],
    "conifer": [(8000, 20000), (2000, 6000), (400, 1200)],
    "grass": [(300, 1500), (80, 400), (20, 120)],
    "groundcover": [(1000, 4000), (300, 1200), (80, 300)],
    "flower": [(400, 1200), (120, 400), (40, 120)],
}

REQUIRED_STRUCTURE_KEYS = {
    "family",
    "morphology",
    "height",
    "radius",
    "trunk",
    "hierarchy",
    "canopy",
    "lod",
    "placement",
    "wind",
    "collision_boundary",
}

REQUIRED_APPEARANCE_KEYS = {
    "canopy_form",
    "palette",
    "bark_palette",
    "bark_roughness",
    "leaf_roughness",
    "alpha_cutout",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]

    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--reference", default="")
    parser.add_argument("--structure-spec", default=DEFAULT_STRUCTURE_SPEC)
    parser.add_argument("--appearance-spec", default=DEFAULT_APPEARANCE_SPEC)
    return parser.parse_args(argv)


def validate_structure(species_id, structure):
    missing = REQUIRED_STRUCTURE_KEYS - set(structure.keys())
    if missing:
        raise RuntimeError(
            f"{species_id}: structure block missing keys: {sorted(missing)}"
        )
    if not str(structure["morphology"]).strip():
        raise RuntimeError(f"{species_id}: empty morphology description")
    height = float(structure["height"])
    radius = float(structure["radius"])
    if not (math.isfinite(height) and height > 0.0):
        raise RuntimeError(f"{species_id}: invalid structure height")
    if not (math.isfinite(radius) and radius > 0.0):
        raise RuntimeError(f"{species_id}: invalid structure radius")
    canopy = structure["canopy"]
    bottom = float(canopy["bottom_ratio"])
    top = float(canopy["top_ratio"])
    spread = float(canopy["spread_ratio"])
    if not (0.0 <= bottom < top <= 1.0):
        raise RuntimeError(
            f"{species_id}: invalid canopy bounds [{bottom}, {top}]"
        )
    if not (math.isfinite(spread) and spread > 0.0):
        raise RuntimeError(f"{species_id}: invalid canopy spread")
    lod = structure["lod"]
    distances = [float(value) for value in lod["distances"]]
    if distances[0] != 0.0 or not (distances[0] < distances[1] < distances[2]):
        raise RuntimeError(
            f"{species_id}: structure LOD distances are invalid: {distances}"
        )
    decimate = [float(value) for value in lod["decimate_ratio"]]
    if len(decimate) != 3 or decimate[0] != 1.0 or not all(
        0.0 < value <= 1.0 for value in decimate
    ):
        raise RuntimeError(
            f"{species_id}: structure decimate ratios are invalid: {decimate}"
        )
    density = [float(value) for value in lod["branch_density"]]
    if len(density) != 3 or not all(value > 0.0 for value in density):
        raise RuntimeError(
            f"{species_id}: structure branch density is invalid: {density}"
        )
    placement = structure["placement"]
    if placement["anchor"] != "base":
        raise RuntimeError(f"{species_id}: placement anchor must be base")
    if abs(float(placement["bounds_radius_m"]) - radius) > 1e-6:
        raise RuntimeError(
            f"{species_id}: placement bounds radius does not match species radius"
        )
    wind = structure["wind"]
    if wind["mode"] not in {"none", "trunk", "branch", "leaf"}:
        raise RuntimeError(f"{species_id}: invalid structure wind mode")
    strength = [float(value) for value in wind["strength_range"]]
    if len(strength) != 2 or strength[0] > strength[1]:
        raise RuntimeError(f"{species_id}: invalid wind strength range")
    collision = structure["collision_boundary"]
    if collision["proxy"] is not False:
        raise RuntimeError(
            f"{species_id}: collision proxy is not authorized by the brief"
        )
    if not collision["visual_envelope"]:
        raise RuntimeError(
            f"{species_id}: visual envelope boundary must stay enabled"
        )
    hierarchy = structure["hierarchy"]
    if int(hierarchy.get("levels", 0)) < 1:
        raise RuntimeError(f"{species_id}: branch hierarchy needs >= 1 level")
    if structure["family"] not in FAMILY_TRIANGLE_BUDGETS:
        raise RuntimeError(
            f"{species_id}: unknown vegetation family {structure['family']}"
        )


def validate_appearance(species_id, appearance):
    missing = REQUIRED_APPEARANCE_KEYS - set(appearance.keys())
    if missing:
        raise RuntimeError(
            f"{species_id}: appearance block missing keys: {sorted(missing)}"
        )
    if not str(appearance["canopy_form"]).strip():
        raise RuntimeError(f"{species_id}: empty canopy form")
    palette = appearance["palette"]
    for season in ("spring", "summer", "autumn", "winter"):
        color = palette.get(season)
        if not isinstance(color, list) or len(color) != 3 or not all(
            0.0 <= float(channel) <= 1.0 for channel in color
        ):
            raise RuntimeError(
                f"{species_id}: invalid {season} palette entry"
            )
    for key in ("bark_roughness", "leaf_roughness"):
        value = float(appearance[key])
        if not (math.isfinite(value) and 0.0 < value <= 1.0):
            raise RuntimeError(f"{species_id}: invalid {key}")
    # pbr.frag.hlsl discards alpha below 0.5; appearance may not drift from it.
    if abs(float(appearance["alpha_cutout"]) - 0.5) > 1e-6:
        raise RuntimeError(
            f"{species_id}: alpha cutout must match the 0.5 shader threshold"
        )
    for key in ("leaf_size_ratio", "leaf_cards", "bloom_counts", "blade_counts"):
        if key in appearance:
            values = appearance[key]
            if key == "leaf_size_ratio":
                if len(values) != 2 or not (0.0 < values[0] <= values[1]):
                    raise RuntimeError(f"{species_id}: invalid {key}")
            elif len(values) != 3 or not all(
                int(v) >= 0 for v in values
            ) or not (values[0] > values[1] > values[2]):
                raise RuntimeError(f"{species_id}: invalid {key}")


def parse_ogex_lod_bounds(text):
    """Return per-LOD geometry bounds from OGEX position arrays."""
    blocks = re.findall(
        r'VertexArray \(attrib = "position"\)\s*\{\s*float\[3\] \{(.*?)\n\s*\}\s*\}',
        text,
        re.S,
    )
    bounds = []
    for block in blocks:
        positions = []
        for entry in re.findall(r"\{([^}]*)\}", block):
            values = [float(part) for part in entry.split(",")]
            if len(values) != 3:
                raise RuntimeError("OGEX position array has a malformed entry")
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError("OGEX position array contains NaN/inf")
            positions.append(values)
        if not positions:
            raise RuntimeError("OGEX position array is empty")
        xs = [position[0] for position in positions]
        ys = [position[1] for position in positions]
        zs = [position[2] for position in positions]
        bounds.append(
            {
                "positions": len(positions),
                "min_z": min(zs),
                "max_z": max(zs),
                "min_x": min(xs),
                "max_x": max(xs),
                "min_y": min(ys),
                "max_y": max(ys),
                "max_radius": max(
                    math.hypot(x, y) for x, y in zip(xs, ys)
                ),
            }
        )
    return bounds


def validate_geometry_bounds(species_id, structure, bounds):
    height = float(structure["height"])
    radius = float(structure["radius"])
    if len(bounds) != 3:
        raise RuntimeError(
            f"{species_id}: expected three LOD position arrays, got {len(bounds)}"
        )
    for lod_index, lod_bounds in enumerate(bounds):
        min_z = lod_bounds["min_z"]
        max_z = lod_bounds["max_z"]
        max_radius = lod_bounds["max_radius"]
        # Grounded: no meaningful geometry below grade and roots touch grade.
        if min_z < -0.05 * height - 0.01:
            raise RuntimeError(
                f"{species_id}: LOD{lod_index} geometry sinks below ground: "
                f"{min_z:.4f}m"
            )
        if min_z > 0.15 * height + 0.02:
            raise RuntimeError(
                f"{species_id}: LOD{lod_index} is not grounded at z=0: "
                f"min_z={min_z:.4f}m"
            )
        if max_z > height * 1.05 + 0.02:
            raise RuntimeError(
                f"{species_id}: LOD{lod_index} exceeds structure height: "
                f"{max_z:.4f}m > {height:.4f}m"
            )
        if max_radius > radius * 1.05 + 0.02:
            raise RuntimeError(
                f"{species_id}: LOD{lod_index} exceeds canopy/placement "
                f"radius: {max_radius:.4f}m > {radius:.4f}m"
            )


def main():
    args = parse_args()
    directory = os.path.abspath(args.directory)
    catalog_path = os.path.join(directory, "vegetation_catalog_manifest.json")
    if os.path.isfile(catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as stream:
            catalog = json.load(stream)
        with open(args.structure_spec, "r", encoding="utf-8") as stream:
            structure_spec = json.load(stream)
        with open(args.appearance_spec, "r", encoding="utf-8") as stream:
            appearance_spec = json.load(stream)
        if structure_spec.get("schema") != "gefs.vegetation-structure.v1":
            raise RuntimeError("unexpected structure spec schema")
        if appearance_spec.get("schema") != "gefs.vegetation-appearance.v1":
            raise RuntimeError("unexpected appearance spec schema")
        if structure_spec.get("locked") is not True:
            raise RuntimeError("structure spec must declare locked=true")
        if appearance_spec.get("consumes") != "gefs.vegetation-structure.v1":
            raise RuntimeError("appearance spec must consume the structure spec")

        validated = []
        for species_entry in catalog["species"]:
            species_id = species_entry["id"]
            species_dir = os.path.join(directory, species_id)
            manifest_path = os.path.join(
                species_dir, f"{species_id}_manifest.json"
            )
            with open(manifest_path, "r", encoding="utf-8") as stream:
                manifest = json.load(stream)

            if species_id not in structure_spec["species"]:
                raise RuntimeError(
                    f"{species_id}: missing from locked structure spec"
                )
            if species_id not in appearance_spec["species"]:
                raise RuntimeError(
                    f"{species_id}: missing from appearance spec"
                )
            expected_structure = structure_spec["species"][species_id]
            expected_appearance = appearance_spec["species"][species_id]
            if manifest.get("structure") != expected_structure:
                raise RuntimeError(
                    f"{species_id}: manifest structure block does not match "
                    "the locked growth-structure brief"
                )
            if manifest.get("appearance") != expected_appearance:
                raise RuntimeError(
                    f"{species_id}: manifest appearance block does not match "
                    "the appearance brief"
                )
            validate_structure(species_id, expected_structure)
            validate_appearance(species_id, expected_appearance)
            if manifest.get("wind") != expected_structure["wind"]["mode"]:
                raise RuntimeError(
                    f"{species_id}: manifest wind mode drifts from structure"
                )
            if float(manifest.get("height", 0.0)) != float(
                expected_structure["height"]
            ):
                raise RuntimeError(
                    f"{species_id}: manifest height drifts from structure"
                )
            if float(manifest.get("radius", 0.0)) != float(
                expected_structure["radius"]
            ):
                raise RuntimeError(
                    f"{species_id}: manifest radius drifts from structure"
                )

            engine_scene = manifest.get("engine_scene")
            if not engine_scene:
                raise RuntimeError(
                    f"{species_id}: missing engine-native OGEX scene"
                )
            engine_scene_path = os.path.join(species_dir, engine_scene)
            if not os.path.isfile(engine_scene_path) or os.path.getsize(
                engine_scene_path
            ) < 1:
                raise RuntimeError(
                    f"{species_id}: missing or empty OGEX scene: {engine_scene}"
                )
            with open(engine_scene_path, "r", encoding="utf-8") as stream:
                engine_scene_text = stream.read()
            mesh_lods = [
                int(lod)
                for lod in re.findall(
                    r'Mesh \(lod = (\d+), primitive = "triangles"\)',
                    engine_scene_text,
                )
            ]
            if mesh_lods != [0, 1, 2]:
                raise RuntimeError(
                    f"{species_id}: OGEX scene must contain LOD0, LOD1 and LOD2"
                )
            mesh_count = len(mesh_lods)
            bounds = parse_ogex_lod_bounds(engine_scene_text)
            validate_geometry_bounds(species_id, expected_structure, bounds)

            lods = manifest["lods"]
            if [lod["lod"] for lod in lods] != [0, 1, 2]:
                raise RuntimeError(
                    f"{species_id}: manifest must contain LOD0, LOD1 and LOD2"
                )
            vertex_counts = [lod["vertices"] for lod in lods]
            if not vertex_counts[0] > vertex_counts[1] > vertex_counts[2]:
                raise RuntimeError(
                    f"{species_id}: LOD vertex counts do not decrease: "
                    f"{vertex_counts}"
                )
            triangle_counts = [lod["triangles"] for lod in lods]
            if not triangle_counts[0] > triangle_counts[1] > triangle_counts[2]:
                raise RuntimeError(
                    f"{species_id}: LOD triangle counts do not decrease: "
                    f"{triangle_counts}"
                )
            family_budgets = FAMILY_TRIANGLE_BUDGETS[
                expected_structure["family"]
            ]
            for lod_index, (low, high) in enumerate(family_budgets):
                triangles = int(triangle_counts[lod_index])
                if not (low <= triangles <= high):
                    raise RuntimeError(
                        f"{species_id}: LOD{lod_index} triangles {triangles} "
                        f"outside {expected_structure['family']} budget "
                        f"{low}-{high}"
                    )
            distances = [lod["distance"] for lod in lods]
            if distances[0] != 0.0 or not (
                distances[0] < distances[1] < distances[2]
            ):
                raise RuntimeError(
                    f"{species_id}: LOD distance thresholds are invalid: "
                    f"{distances}"
                )
            expected_distances = [
                float(value) for value in expected_structure["lod"]["distances"]
            ]
            if [float(value) for value in distances] != expected_distances:
                raise RuntimeError(
                    f"{species_id}: LOD distances drift from structure brief"
                )
            glb_hashes = {}
            for lod in lods:
                glb_path = os.path.join(species_dir, lod["file"])
                if not os.path.isfile(glb_path):
                    raise RuntimeError(
                        f"{species_id}: missing GLB: {lod['file']}"
                    )
                if os.path.getsize(glb_path) < 12:
                    raise RuntimeError(
                        f"{species_id}: invalid GLB: {lod['file']}"
                    )
                glb_hashes[lod["file"]] = sha256(glb_path)
            validated.append({
                "species": species_id,
                "manifest_sha256": sha256(manifest_path),
                "engine_scene_sha256": sha256(engine_scene_path),
                "engine_scene_mesh_count": mesh_count,
                "glb_sha256": glb_hashes,
                "lods": lods,
                "structure_morphology": expected_structure["morphology"],
                "grounded_min_z": bounds[0]["min_z"],
                "canopy_bounds_lod0": {
                    "max_z": bounds[0]["max_z"],
                    "max_radius": bounds[0]["max_radius"],
                    "height": expected_structure["height"],
                    "radius": expected_structure["radius"],
                },
            })
        print(json.dumps({"catalog": validated}, indent=2))
        print("structure=PASS")
        print("appearance=PASS")
        print("grounding=PASS")
        print("canopy_bounds=PASS")
        print("lod_budgets=PASS")

        if args.reference:
            reference = os.path.abspath(args.reference)
            reference_catalog_path = os.path.join(
                reference, "vegetation_catalog_manifest.json"
            )
            if sha256(catalog_path) != sha256(reference_catalog_path):
                raise RuntimeError("catalog manifest is not deterministic")
            for species_entry in catalog["species"]:
                species_id = species_entry["id"]
                species_dir = os.path.join(directory, species_id)
                reference_dir = os.path.join(reference, species_id)
                manifest_name = f"{species_id}_manifest.json"
                if sha256(os.path.join(species_dir, manifest_name)) != sha256(
                    os.path.join(reference_dir, manifest_name)
                ):
                    raise RuntimeError(
                        f"{species_id}: manifest is not deterministic"
                    )
                with open(
                    os.path.join(species_dir, manifest_name),
                    "r",
                    encoding="utf-8",
                ) as stream:
                    manifest = json.load(stream)
                engine_scene_file = manifest["engine_scene"]
                if sha256(os.path.join(species_dir, engine_scene_file)) != sha256(
                    os.path.join(reference_dir, engine_scene_file)
                ):
                    raise RuntimeError(
                        f"{species_id}: OGEX scene is not deterministic"
                    )
                for lod in next(
                    item["lods"]
                    for item in validated
                    if item["species"] == species_id
                ):
                    if sha256(os.path.join(species_dir, lod["file"])) != sha256(
                        os.path.join(reference_dir, lod["file"])
                    ):
                        raise RuntimeError(
                            f"{species_id}: GLB is not deterministic: {lod['file']}"
                        )
            print("deterministic_repeat=PASS")
        return

    manifest_path = os.path.join(directory, "vegetation_bush_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    lods = manifest["lods"]
    if [lod["lod"] for lod in lods] != [0, 1, 2]:
        raise RuntimeError("manifest must contain LOD0, LOD1 and LOD2")

    for lod in lods:
        glb_path = os.path.join(directory, lod["file"])
        if not os.path.isfile(glb_path):
            raise RuntimeError(f"missing GLB: {lod['file']}")
        if os.path.getsize(glb_path) < 12:
            raise RuntimeError(f"invalid GLB: {lod['file']}")

    triangle_counts = [lod["triangles"] for lod in lods]
    if not triangle_counts[0] > triangle_counts[1] > triangle_counts[2]:
        raise RuntimeError(
            f"LOD triangle counts do not decrease: {triangle_counts}"
        )

    print(json.dumps({
        "manifest_sha256": sha256(manifest_path),
        "glb_sha256": {
            lod["file"]: sha256(os.path.join(directory, lod["file"]))
            for lod in lods
        },
        "lods": lods,
    }, indent=2))

    if args.reference:
        reference = os.path.abspath(args.reference)
        reference_manifest = os.path.join(
            reference, "vegetation_bush_manifest.json"
        )
        if sha256(manifest_path) != sha256(reference_manifest):
            raise RuntimeError("manifest is not deterministic")
        for lod in lods:
            glb_path = os.path.join(directory, lod["file"])
            reference_glb = os.path.join(reference, lod["file"])
            if sha256(glb_path) != sha256(reference_glb):
                raise RuntimeError(
                    f"GLB is not deterministic: {lod['file']}"
                )
        print("deterministic_repeat=PASS")


if __name__ == "__main__":
    main()
