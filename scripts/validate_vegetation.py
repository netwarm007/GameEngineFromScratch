import argparse
import hashlib
import json
import os
import re
import sys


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
    return parser.parse_args(argv)


def main():
    args = parse_args()
    directory = os.path.abspath(args.directory)
    catalog_path = os.path.join(directory, "vegetation_catalog_manifest.json")
    if os.path.isfile(catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as stream:
            catalog = json.load(stream)

        validated = []
        for species_entry in catalog["species"]:
            species_id = species_entry["id"]
            species_dir = os.path.join(directory, species_id)
            manifest_path = os.path.join(
                species_dir, f"{species_id}_manifest.json"
            )
            with open(manifest_path, "r", encoding="utf-8") as stream:
                manifest = json.load(stream)

            if manifest.get("wind") not in {"none", "trunk", "branch", "leaf"}:
                raise RuntimeError(f"{species_id}: invalid wind response mode")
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
            distances = [lod["distance"] for lod in lods]
            if distances[0] != 0.0 or not (
                distances[0] < distances[1] < distances[2]
            ):
                raise RuntimeError(
                    f"{species_id}: LOD distance thresholds are invalid: "
                    f"{distances}"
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
            })
        print(json.dumps({"catalog": validated}, indent=2))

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
