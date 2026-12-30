"""K-41 procedural vegetation catalogue reader shared by the city exporter.

The K-41 vegetation generator owns the species geometry and atlases.  This
module only reads the generated, deterministic OGEX LOD0 output and material
atlas shipped under ``Asset/Vegetation``; it never recreates the generator.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re

VEGETATION_ROOT = Path(__file__).resolve().parents[2] / "Asset" / "Vegetation"
LEAF_ATLAS = VEGETATION_ROOT / "Materials" / "leaf-atlas.png"
LEAF_ATLAS_ID = "Vegetation/Materials/leaf-atlas.png"
SUPPORTED_SPECIES = ("broadleaf-young", "shrub-rounded")


@dataclass(frozen=True)
class VegetationPlacement:
    species: str
    origin: tuple
    scale: float = 1.0
    yaw: float = 0.0

    def __post_init__(self):
        if self.species not in SUPPORTED_SPECIES:
            raise ValueError(f"unsupported K-41 vegetation species: {self.species}")
        if (len(self.origin) != 3 or
                not all(math.isfinite(float(value)) for value in self.origin)):
            raise ValueError("vegetation origin must be finite XYZ")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("vegetation scale must be finite and positive")
        if not math.isfinite(self.yaw):
            raise ValueError("vegetation yaw must be finite")
        object.__setattr__(self, "origin", tuple(float(value) for value in self.origin))
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "yaw", float(self.yaw))

    def bounds(self):
        return placement_bounds(self)

    def record(self):
        low, high = self.bounds()
        return dict(species=self.species, origin=self.origin, scale=self.scale,
                    yaw=self.yaw, bounds=[*low, *high],
                    source=f"Asset/Vegetation/ProceduralCatalog/{self.species}/"
                           f"{self.species}_scene.ogex")


@dataclass(frozen=True)
class SpeciesMaterial:
    name: str
    color: tuple
    texture: str | None = None


@dataclass(frozen=True)
class SpeciesMesh:
    species: str
    source: str
    positions: tuple
    normals: tuple
    texcoords: tuple
    groups: tuple  # (material index, tuple of triangle index triples)
    materials: tuple
    bounds: tuple


def _matched_block(text, open_brace):
    depth = 1
    index = open_brace + 1
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1:index]
        index += 1
    raise ValueError("unbalanced OGEX brace block")


def _vertex_array(text, attrib, dimensions):
    marker = f'VertexArray (attrib = "{attrib}")'
    position = text.index(marker)
    start = text.index(f"float[{dimensions}]", position)
    brace = text.index("{", start)
    rows = re.findall(r"\{([^{}]+)\}", _matched_block(text, brace))
    values = tuple(tuple(float(item) for item in row.split(",")) for row in rows)
    if not values or any(len(row) != dimensions for row in values):
        raise ValueError(f"invalid OGEX {attrib} array")
    if not all(math.isfinite(value) for row in values for value in row):
        raise ValueError(f"non-finite OGEX {attrib} array")
    return values


@lru_cache(maxsize=None)
def _load_species(species):
    if species not in SUPPORTED_SPECIES:
        raise ValueError(f"unsupported K-41 vegetation species: {species}")
    source = (VEGETATION_ROOT / "ProceduralCatalog" / species /
              f"{species}_scene.ogex")
    if not source.is_file():
        raise FileNotFoundError(f"K-41 vegetation scene missing: {source}")
    text = source.read_text(encoding="utf-8")
    lod_marker = 'Mesh (lod = 1, primitive = "triangles")'
    if 'Mesh (lod = 0, primitive = "triangles")' not in text or lod_marker not in text:
        raise ValueError(f"{species}: K-41 scene must contain LOD0 and LOD1")
    lod0 = text.split(lod_marker, 1)[0]

    materials = []
    head = text[:text.index("GeometryObject")] if "GeometryObject" in text else text
    for match in re.finditer(r"Material \$(\w+)\s*\{(.*?)\n\}", head, re.S):
        body = match.group(2)
        name = re.search(r'Name \{string \{"([^"]+)"\}\}', body)
        color = re.search(
            r'Color \(attrib = "diffuse"\) \{float\[4\] \{\{([^}]+)\}\}\}', body)
        texture = re.search(
            r'Texture \(attrib = "diffuse"\) \{string \{"([^"]+)"\}\}', body)
        if not name or not color:
            raise ValueError(f"{species}: invalid material {match.group(1)}")
        channels = tuple(float(item) for item in color.group(1).split(","))
        if len(channels) != 4 or not all(math.isfinite(value) for value in channels):
            raise ValueError(f"{species}: invalid material color")
        materials.append(SpeciesMaterial(name.group(1), channels[:3],
                                         texture.group(1) if texture else None))
    if not materials:
        raise ValueError(f"{species}: K-41 scene has no materials")

    positions = _vertex_array(lod0, "position", 3)
    normals = _vertex_array(lod0, "normal", 3)
    texcoords = _vertex_array(lod0, "texcoord", 2)
    if not len(positions) == len(normals) == len(texcoords):
        raise ValueError(f"{species}: K-41 vertex array length mismatch")
    groups = []
    for match in re.finditer(
            r'IndexArray \(material = (\d+)\)\s*\{\s*unsigned_int32\[3\]\s*\{', lod0):
        brace = lod0.index("{", match.end() - 1)
        rows = re.findall(r"\{([^{}]+)\}",
                          _matched_block(lod0, brace))
        triangles = tuple(tuple(int(item) for item in row.split(","))
                          for row in rows)
        material_index = int(match.group(1))
        if material_index >= len(materials):
            raise ValueError(f"{species}: index references missing material")
        if not triangles or any(len(tri) != 3 or
                                any(index < 0 or index >= len(positions) for index in tri)
                                for tri in triangles):
            raise ValueError(f"{species}: invalid K-41 triangle indices")
        groups.append((material_index, triangles))
    if not groups:
        raise ValueError(f"{species}: K-41 scene has no triangle indices")

    xs = [value[0] for value in positions]
    ys = [value[1] for value in positions]
    zs = [value[2] for value in positions]
    bounds = ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))
    return SpeciesMesh(species, str(source.relative_to(VEGETATION_ROOT.parents[1])).replace("\\", "/"),
                       positions, normals, texcoords, tuple(groups),
                       tuple(materials), bounds)


def load_species(species):
    return _load_species(species)


def species_bounds(species):
    return load_species(species).bounds


def city_material_name(species, material_index):
    material = load_species(species).materials[material_index]
    if material.texture is None:
        return "vegetation_bark"
    if material.texture == LEAF_ATLAS_ID:
        return "vegetation_leaf"
    raise ValueError(f"{species}: unsupported K-41 material texture {material.texture}")


def _transform_point(point, placement):
    x, y, z = point
    cosine, sine = math.cos(placement.yaw), math.sin(placement.yaw)
    ox, oy, oz = placement.origin
    scale = placement.scale
    return (ox + scale * (cosine * x - sine * y),
            oy + scale * (sine * x + cosine * y),
            oz + scale * z)


def _rotate_normal(normal, yaw):
    x, y, z = normal
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rx, ry, rz = cosine * x - sine * y, sine * x + cosine * y, z
    length = math.hypot(rx, ry, rz)
    if length <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (rx / length, ry / length, rz / length)


def placement_bounds(placement):
    species = load_species(placement.species)
    (x0, y0, z0), (x1, y1, z1) = species.bounds
    points = [_transform_point((x, y, z), placement)
              for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    low = tuple(min(point[axis] for point in points) for axis in range(3))
    high = tuple(max(point[axis] for point in points) for axis in range(3))
    return low, high


def placement_geometry(placements):
    """Aggregate transformed K-41 triangles per package material.

    Each material keeps only its referenced vertices, so bark and leaf cards
    become two draw meshes instead of duplicating the whole species vertex
    buffer for every material.
    """
    streams = {}
    for placement in placements:
        species = load_species(placement.species)
        for material_index, triangles in species.groups:
            name = city_material_name(placement.species, material_index)
            used = sorted({index for tri in triangles for index in tri})
            remap = {source: target for target, source in enumerate(used)}
            stream = streams.setdefault(name, dict(positions=[], normals=[],
                                                   texcoords=[], triangles=[]))
            base = len(stream["positions"])
            for index in used:
                stream["positions"].append(
                    _transform_point(species.positions[index], placement))
                stream["normals"].append(
                    _rotate_normal(species.normals[index], placement.yaw))
                stream["texcoords"].append(species.texcoords[index])
            stream["triangles"].extend(
                tuple(base + remap[index] for index in tri) for tri in triangles)
    return streams
