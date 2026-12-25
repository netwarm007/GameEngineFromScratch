"""Import four pinned ambientCG 1K-PNG materials into existing city packages.

Recipe: read the official ZIP members in memory; resize 1024x1024 source maps
to 512x512 with Pillow LANCZOS; preserve Color and OpenGL Normal channels;
pack MRA as R=metallic, G=roughness, B=ambient occlusion. Missing metallic
maps use 0 (dielectric); missing AO uses 255 (unoccluded). Output alpha is
255 because these four generator materials are opaque. PNGs are RGBA8 with
Pillow compression level 9. The pinned archives are checked before any writes.

Run from the repository root, for example:
  python scripts/city_building/import_ambientcg_starter.py \
    --source-dir build/city-material-starter/source-archives \
    --package build/transition-perf/mixed \
    --package build/transition-perf/walkup \
    --manifest build/city-material-starter/provenance.json --overwrite
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import zipfile

from PIL import Image

if __package__:
    from .appearance import link_shared_file, package_texture_scale, shared_material_root
else:
    from appearance import link_shared_file, package_texture_scale, shared_material_root


ROOT = Path(__file__).resolve().parents[2]
SIZE = 512
LIMIT = 1024 * 1024
LICENSE_URL = "https://docs.ambientcg.com/license/"

ASSETS = (
    {
        "id": "Bricks060",
        "target": "brick",
        "archive_sha256": "88bc735adf0faac9a188c8dd3747e123a0a453112353a44bd059e10016a666a6",
        "physical_extent_m": [1.05, 1.05],
        "official_dimensions": "ca. 1.05 m x 1.05 m",
        "uv_repeat_m": [2.05, 2.05],
    },
    {
        "id": "Plaster001",
        "target": "infill",
        "archive_sha256": "080f62f6a8b052e4963dfbdaed8b6da86c002d5b1aeea7f82dc27a9a11400aba",
        "physical_extent_m": None,
        "official_dimensions": None,
        "uv_repeat_m": [1.0, 1.0],
    },
    {
        "id": "Concrete031",
        "target": "concrete",
        "archive_sha256": "a95c918ab00f5c53df2d7901798fbf99564fdfa6432511d6d6d5f8c8dc2159ac",
        "physical_extent_m": None,
        "official_dimensions": None,
        "uv_repeat_m": [1.15, 1.15],
    },
    {
        "id": "Asphalt033",
        "target": "walkway",
        "archive_sha256": "60b04801cd1c747306967a57b31e797d851192c667208d12940b2243b26f3445",
        "physical_extent_m": [2.5, 2.5],
        "official_dimensions": "ca. 2.5 m x 2.5 m",
        "uv_repeat_m": [1.2, 1.2],
    },
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_member(archive, asset_id, channel, required=True):
    suffix = f"_{channel}.png".lower()
    matches = [name for name in archive.namelist()
               if Path(name).name.lower().startswith(asset_id.lower() + "_1k-png")
               and Path(name).name.lower().endswith(suffix)]
    if len(matches) > 1:
        raise ValueError(f"{asset_id}: multiple {channel} maps: {matches}")
    if not matches:
        if required:
            raise ValueError(f"{asset_id}: required {channel} map is missing")
        return None
    return matches[0]


def load_source(archive, member, expected_size=(1024, 1024)):
    with archive.open(member) as stream:
        image = Image.open(stream)
        if image.format != "PNG" or image.size != expected_size:
            raise ValueError(f"unexpected source PNG {member}: {image.format} {image.size}")
        image.load()
        return image.copy()


def describe_source(archive, member):
    if member is None:
        return None
    with archive.open(member) as stream:
        image = Image.open(stream)
        image.load()
        return {"filename": member, "format": image.format, "mode": image.mode,
                "dimensions": list(image.size)}


def to_opaque_rgba(image, name):
    if "A" in image.getbands() and image.getchannel("A").getextrema() != (255, 255):
        raise ValueError(f"{name}: transparent source not suitable for opaque target material")
    rgb = image.convert("RGB")
    rgba = Image.new("RGBA", rgb.size, (0, 0, 0, 255))
    rgba.paste(rgb, (0, 0))
    return rgba


def resize(image):
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def pack_material(asset, archive):
    asset_id = asset["id"]
    members = {
        "base": source_member(archive, asset_id, "Color"),
        "normal": source_member(archive, asset_id, "NormalGL"),
        "roughness": source_member(archive, asset_id, "Roughness"),
        "metallic": source_member(archive, asset_id, "Metalness", required=False),
        "ao": source_member(archive, asset_id, "AmbientOcclusion", required=False),
    }
    source_info = {channel: describe_source(archive, member)
                   for channel, member in members.items()}

    color = to_opaque_rgba(load_source(archive, members["base"]), members["base"])
    normal = to_opaque_rgba(load_source(archive, members["normal"]), members["normal"])
    rough = load_source(archive, members["roughness"]).convert("L")
    metallic = (load_source(archive, members["metallic"]).convert("L")
                if members["metallic"] else Image.new("L", (1024, 1024), 0))
    ao = (load_source(archive, members["ao"]).convert("L")
          if members["ao"] else Image.new("L", (1024, 1024), 255))

    color = resize(color)
    normal = resize(normal)
    channels = [resize(channel) for channel in (metallic, rough, ao)]
    mra = Image.merge("RGBA", (*channels, Image.new("L", (SIZE, SIZE), 255)))
    maps = {"base": color, "normal": normal, "mra": mra}
    return maps, members, source_info


def save_shared_image(path, image, *, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        image.save(temporary, format="PNG", optimize=False, compress_level=9)
        if path.exists():
            if path.read_bytes() == temporary.read_bytes():
                return
            if not overwrite:
                raise FileExistsError(f"shared material differs; pass --overwrite: {path}")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def inspect_output(path):
    data = path.read_bytes()
    if len(data) >= LIMIT or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"invalid or oversized output PNG: {path}")
    width, height, depth, color_type = struct.unpack(">IIBB", data[16:26])[:4]
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "RGBA" or image.size != (SIZE, SIZE):
            raise ValueError(f"output must be {SIZE}x{SIZE} RGBA PNG: {path}")
    if width > SIZE or height > SIZE or depth != 8 or color_type != 6:
        raise ValueError(f"output must be <=512px RGBA8: {path}")
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "format": "PNG",
        "mode": "RGBA",
        "bit_depth": 8,
        "dimensions": [width, height],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--package", type=Path, action="append", required=True,
                        help="Existing generated city package; repeat for each package.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--shared-material-root", type=Path, default=shared_material_root(),
                        help="Shared material cache used by generated packages.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing only the 12 named city maps per package.")
    args = parser.parse_args()
    source_dir = (ROOT / args.source_dir).resolve() if not args.source_dir.is_absolute() else args.source_dir
    packages = [(ROOT / item).resolve() if not item.is_absolute() else item.resolve()
                for item in args.package]
    manifest_path = (ROOT / args.manifest).resolve() if not args.manifest.is_absolute() else args.manifest
    shared_root = ((ROOT / args.shared_material_root).resolve()
                   if not args.shared_material_root.is_absolute()
                   else args.shared_material_root.resolve())

    for package in packages:
        if not (package / "building.stream").is_file():
            raise FileNotFoundError(f"not an existing city package: {package}")
    if not packages:
        raise ValueError("at least one city package is required")

    scale_reports = {}
    for package in packages:
        metadata_path = package / "building.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else None
        scale_reports[package] = {
            asset["target"]: package_texture_scale(metadata, asset["target"], asset["physical_extent_m"])
            for asset in ASSETS
        }
        for material, report in scale_reports[package].items():
            if report["status"] != "matched" or report.get("repeat_origin") == "legacy_default_assumed":
                print(f'WARNING: {package.name}/{material}: texture scale {report["status"]} '
                      f'({report.get("repeat_origin", report.get("reason"))})')

    loaded = []
    for asset in ASSETS:
        archive_path = source_dir / f'{asset["id"]}_1K-PNG.zip'
        if not archive_path.is_file():
            raise FileNotFoundError(f"missing official archive: {archive_path}")
        actual_hash = sha256(archive_path)
        if actual_hash != asset["archive_sha256"]:
            raise ValueError(f'{asset["id"]}: archive SHA-256 mismatch: {actual_hash}')
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise ValueError(f'{asset["id"]}: corrupt archive member {bad_member}')
            maps, members, source_info = pack_material(asset, archive)
        loaded.append((asset, archive_path, actual_hash, maps, members, source_info))

    written = []
    for asset, archive_path, archive_hash, maps, members, source_info in loaded:
        for tag, image in maps.items():
            filename = f'city_{asset["target"]}_{tag}.png'
            shared_path = shared_root / "ambientcg" / filename
            save_shared_image(shared_path, image, overwrite=args.overwrite)
            for package in packages:
                path = package / filename
                link_shared_file(shared_path, path, overwrite=args.overwrite)
                output = inspect_output(path)
                with Image.open(path) as actual:
                    if actual.tobytes() != image.tobytes():
                        raise ValueError(f"encoded output pixel mismatch: {path}")
                written.append(output)

    asset_records = []
    for asset, archive_path, archive_hash, _maps, members, source_info in loaded:
        files = [item for item in written if any(
            item["path"].endswith(f'city_{asset["target"]}_{tag}.png')
            for tag in ("base", "normal", "mra"))]
        asset_records.append({
            "id": asset["id"],
            "source_page": f'https://ambientcg.com/view?id={asset["id"]}',
            "archive_url": f'https://ambientcg.com/get?file={asset["id"]}_1K-PNG.zip',
            "archive_path": archive_path.relative_to(ROOT).as_posix(),
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": archive_hash,
            "license": "CC0 1.0 Universal",
            "license_url": LICENSE_URL,
            "credit_required": False,
            "optional_credit": (f'Created using {asset["id"]} from ambientCG.com, '
                                'licensed under the Creative Commons CC0 1.0 Universal License.'),
            "target_material": asset["target"],
            "official_dimensions": asset["official_dimensions"],
            "official_physical_extent_m": asset["physical_extent_m"],
            "generator_uv_repeat_m": asset["uv_repeat_m"],
            "package_scale_assessment": [
                {"package": package.relative_to(ROOT).as_posix(), **scale_reports[package][asset["target"]]}
                for package in packages
            ],
            "source_maps": {channel: info if info else
                            {"constant": 0 if channel == "metallic" else 255}
                            for channel, info in source_info.items()},
            "conversion": {
                "resample": "Pillow Image.Resampling.LANCZOS, 1024x1024 to 512x512",
                "base": "Color RGB(A) to RGBA8; source alpha validated opaque, output alpha 255",
                "normal": "NormalGL RGB(A) to RGBA8; preserve OpenGL tangent-space channels, output alpha 255",
                "mra_rgb": ["metallic", "roughness", "ambient_occlusion"],
                "mra_constants": {
                    "metallic": 0 if members["metallic"] is None else None,
                    "ambient_occlusion": 255 if members["ao"] is None else None,
                    "alpha": 255,
                },
                "png": "RGBA8, no metadata, Pillow compression level 9",
            },
            "outputs": files,
        })

    manifest = {
        "schema_version": 1,
        "purpose": "Local four-family ambientCG starter import for city preview packages.",
        "script": Path(__file__).relative_to(ROOT).as_posix(),
        "packages": [package.relative_to(ROOT).as_posix() for package in packages],
        "shared_material_root": str(shared_root),
        "package_reference": "symbolic link with hard-link fallback; never copy maps",
        "loader_constraints": {"rgba8_png": True, "max_dimension": 512, "max_bytes_exclusive": LIMIT},
        "recipe_note": ("UV repeats are retained, not changed by this import. Per-package assessments "
                        "compare metadata or assumed legacy defaults with official source extents; "
                        "missing source extents remain unknown."),
        "assets": asset_records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Imported {len(loaded)} assets into {len(packages)} package(s); "
          f"verified {len(written)} shared RGBA8 references under {shared_root}. "
          f"Manifest: {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
