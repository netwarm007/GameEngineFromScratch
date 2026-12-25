"""Building-local geometry and movable door descriptors."""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Box:
    low: tuple
    high: tuple
    material: str
    slope: float = 0
    slope_axis: int = 0


@dataclass(frozen=True)
class Revolved:
    low: tuple
    high: tuple
    material: str
    profile: tuple
    slope: float = 0


@dataclass(frozen=True)
class PolygonMesh:
    vertices: tuple
    polygons: tuple
    material: str
    low: tuple = field(init=False)
    high: tuple = field(init=False)
    slope: float = field(default=0, init=False)

    def __post_init__(self):
        if len(self.vertices) < 3 or not self.polygons:
            raise ValueError("polygon mesh needs vertices and faces")
        if any(len(vertex) != 3 or not all(math.isfinite(value) for value in vertex)
               for vertex in self.vertices):
            raise ValueError("polygon mesh vertices must be finite XYZ coordinates")
        if any(len(face) < 3 or any(index < 0 or index >= len(self.vertices) for index in face)
               for face in self.polygons):
            raise ValueError("polygon mesh faces must reference valid vertices")
        object.__setattr__(self, "low", tuple(min(v[i] for v in self.vertices) for i in range(3)))
        object.__setattr__(self, "high", tuple(max(v[i] for v in self.vertices) for i in range(3)))


def fixture_spot_parts(position):
    x, y, z = position
    body = Revolved((x - .075, y - .075, z + .012), (x + .075, y + .075, z + .09),
                    "fixture_body", ((.075, .012), (.069, .035), (.053, .065), (.032, .09)))
    diffuser = Revolved((x - .065, y - .065, z + .007), (x + .065, y + .065, z + .014),
                        "fixture_diffuser", ((.065, .007), (.065, .014)))
    return (body, diffuser)


@dataclass
class DoorLeaf:
    id: str
    chunk: str
    pivot: tuple
    slide: float = 0
    turn: float = 0
    parts: tuple = ()
    street: bool = False
    slide_z: float = 0
    interaction: str = ""

    @property
    def interaction_id(self):
        return (self.interaction or
                (self.id.rsplit("_", 1)[0] if self.id.startswith("shopfront_") else self.id))


def mesh_data_for_boxes(boxes):
    corners = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7))
    vertices, polygons = [], []
    for box in boxes:
        start = len(vertices)
        if isinstance(box, PolygonMesh):
            vertices.extend(box.vertices)
            polygons.extend(tuple(start + i for i in face) for face in box.polygons)
            continue
        if isinstance(box, Revolved):
            sides = 16
            x = (box.low[0] + box.high[0]) / 2
            y = (box.low[1] + box.high[1]) / 2
            origin_z = box.low[2] - box.profile[0][1]
            for radius, z in box.profile:
                vertices.extend((x + radius * math.cos(math.tau * j / sides),
                                 y + radius * math.sin(math.tau * j / sides),
                                 origin_z + z) for j in range(sides))
            polygons.extend((start, start + j + 1, start + j) for j in range(1, sides - 1))
            for ring in range(len(box.profile) - 1):
                for j in range(sides):
                    a, b = start + ring * sides + j, start + ring * sides + (j + 1) % sides
                    polygons.append((a, b, b + sides, a + sides))
            top = start + (len(box.profile) - 1) * sides
            polygons.extend((top, top + j, top + j + 1) for j in range(1, sides - 1))
            continue
        vertices.extend(tuple((box.low, box.high)[flag][axis] +
                              (c[box.slope_axis] * box.slope if axis == 2 else 0)
                              for axis, flag in enumerate(c)) for c in corners)
        polygons.extend(tuple(start + i for i in face) for face in faces)
    return vertices, polygons
