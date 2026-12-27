"""GEFS adapter for preprocessed Infinigen Indoors furniture assets.

The baked/decimated mesh data and GEFS-compatible textures live in
``Asset/CityBuilding/Infinigen`` and are described by ``manifest.json``.
This module registers their placeholder materials in the existing appearance
tables, provides deterministic instance transforms and exposes triangle mesh
placements to the exporter. It does not implement any runtime procedural
material generation.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from . import appearance


ASSET_ROOT = Path(__file__).resolve().parents[2] / "Asset" / "CityBuilding" / "Infinigen"
MANIFEST_PATH = ASSET_ROOT / "manifest.json"

_manifest = None
_meshes = {}


class AssetError(RuntimeError):
    pass


@dataclass(frozen=True)
class AssetDef:
    id: str
    material: str
    dimensions: tuple
    triangles: int
    mesh_path: Path
    smooth: bool
    average_color: tuple
    textures: dict
    source: dict


@dataclass
class MeshAsset:
    """A placed triangle-mesh instance in building-local coordinates."""

    asset_id: str
    material: str
    low: tuple
    high: tuple
    vertices: list
    faces: list
    uvs: list
    smooth: bool = False
    slope: int = 0
    instance_id: str = ""
    meta: dict = field(default_factory=dict)


def load_manifest(refresh=False):
    global _manifest
    if _manifest is None or refresh:
        if not MANIFEST_PATH.exists():
            raise AssetError(
                f"missing Infinigen asset manifest {MANIFEST_PATH}; run "
                "scripts/city_building/infinigen_preprocess.py after generating assets")
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        assets = {}
        for asset_id, entry in data.get("assets", {}).items():
            assets[asset_id] = AssetDef(
                id=asset_id, material=entry["material"],
                dimensions=tuple(entry["dimensions_m"]),
                triangles=int(entry["triangles"]),
                mesh_path=ASSET_ROOT / entry["mesh"],
                smooth=bool(entry.get("smooth", False)),
                average_color=tuple(entry.get("average_color", (0.5, 0.5, 0.5))),
                textures={tag: ASSET_ROOT / info["file"]
                          for tag, info in entry.get("textures", {}).items()},
                source=dict(entry.get("source", {})),
            )
        data["assets"] = assets
        _manifest = data
    return _manifest


def asset_defs():
    return load_manifest()["assets"]


def asset_def(asset_id):
    try:
        return asset_defs()[asset_id]
    except KeyError as error:
        known = ", ".join(sorted(asset_defs()))
        raise AssetError(f"unknown Infinigen asset {asset_id!r}; known: {known}") from error


def is_asset_material(name):
    return any(entry.material == name for entry in asset_defs().values())


def material_asset(name):
    for entry in asset_defs().values():
        if entry.material == name:
            return entry
    return None


def _register_materials():
    for entry in asset_defs().values():
        if entry.material not in appearance.COLORS:
            appearance.COLORS[entry.material] = tuple(entry.average_color)
        if entry.material not in appearance.SURFACES:
            # Texture maps are provided by the baked Infinigen texture files;
            # the kind value is only used for repeat lookup and metadata.
            appearance.SURFACES[entry.material] = ("solid", (1.0, 1.0), 0.0, 0.6, 1.0)


def asset_mesh(asset_id):
    data = _meshes.get(asset_id)
    if data is None:
        path = asset_def(asset_id).mesh_path
        if not path.exists():
            raise AssetError(f"missing Infinigen mesh {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        _meshes[asset_id] = data
    return data


def copy_textures(out, material_name):
    """Copy pre-baked GEFS texture maps for an asset material into an output package."""
    entry = material_asset(material_name)
    if entry is None:
        raise AssetError(f"unknown Infinigen material {material_name}")
    written = {}
    for tag in ("base", "normal", "mra"):
        source = entry.textures.get(tag)
        if source is None or not source.exists():
            raise AssetError(f"missing Infinigen {tag} texture for {material_name}")
        destination = Path(out) / f"city_{material_name}_{tag}.png"
        destination.write_bytes(source.read_bytes())
        written[tag] = destination
    return written


def transformed_mesh(asset_id, cx, cy, z_base, *, yaw_deg=0.0, scale=1.0):
    """Return transformed vertices/faces/uvs and AABB for one placed instance."""
    if not all(math.isfinite(v) for v in (cx, cy, z_base, yaw_deg, scale)):
        raise ValueError("asset transform must be finite")
    if scale <= 0:
        raise ValueError("asset scale must be positive")
    data = asset_mesh(asset_id)
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    vertices = []
    for x, y, z in data["vertices"]:
        rx = (x * c - y * s) * scale + cx
        ry = (x * s + y * c) * scale + cy
        rz = z * scale + z_base
        vertices.append((round(rx, 5), round(ry, 5), round(rz, 5)))
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    bounds = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
    defn = asset_def(asset_id)
    return dict(
        asset_id=asset_id, material=defn.material, vertices=vertices,
        faces=[tuple(face) for face in data["triangles"]],
        uvs=[tuple(row) for row in data["uvs"]],
        bounds=bounds, smooth=defn.smooth, scale=scale, yaw_deg=yaw_deg,
        source=dict(defn.source), triangles=defn.triangles)


def make_mesh_asset(asset_id, cx, cy, z_base, *, yaw_deg=0.0, scale=1.0, instance_id=""):
    mesh = transformed_mesh(asset_id, cx, cy, z_base, yaw_deg=yaw_deg, scale=scale)
    low = mesh["bounds"][:3]
    high = mesh["bounds"][3:]
    return MeshAsset(
        asset_id=asset_id, material=mesh["material"], low=low, high=high,
        vertices=mesh["vertices"], faces=mesh["faces"], uvs=mesh["uvs"],
        smooth=mesh["smooth"], slope=0, instance_id=instance_id,
        meta=dict(scale=scale, yaw_deg=yaw_deg, bounds=mesh["bounds"],
                  source=mesh["source"], triangles=mesh["triangles"]))


def catalog_summary():
    manifest = load_manifest()
    return [
        dict(id=asset_id, material=entry.material,
             dimensions_m=list(entry.dimensions), triangles=entry.triangles,
             mesh=str(entry.mesh_path.relative_to(ASSET_ROOT)).replace("\\", "/"),
             smooth=entry.smooth, source=entry.source,
             textures={tag: str(path.relative_to(ASSET_ROOT)).replace("\\", "/")
                       for tag, path in entry.textures.items()})
        for asset_id, entry in sorted(asset_defs().items())
    ]


_register_materials()
