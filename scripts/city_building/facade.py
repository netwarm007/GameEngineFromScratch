"""Approved applied facade models for the frozen library and market prototypes.

The frozen design documents use token names and colours that are not present in
the current GEFS material vocabulary.  This module keeps the approved geometry
and records the token/colour metadata, while assigning existing GEFS materials
as documented placeholders.  It does not create or extend a material system.
"""

from dataclasses import dataclass
import math

from .geometry import Box


PROJECTION_LIMIT = .09
WINDOW_FRAME_DEPTH = (-.18, -.10)  # metres from the wall skin; negative is inward
WINDOW_FRAME_WIDTH = .06
WINDOW_MULLION_WIDTH = .05
WINDOW_TRANSOM_HEIGHT = .05

LIBRARY_PALETTE = {
    "lib_render": {"hex": "#E7DFCD", "material": "infill", "projection": .02,
                   "finish": "fine-float mineral render (placeholder)"},
    "lib_base_stone": {"hex": "#A79E8E", "material": "stone", "projection": .05,
                       "finish": "honed grey-beige limestone (placeholder)"},
    "lib_cast_trim": {"hex": "#D6CBB6", "material": "baseboard", "projection": .07,
                      "finish": "buff cast stone / mineral composite (placeholder)"},
    "lib_cornice": {"hex": "#7A6A54", "material": "metal", "projection": .09,
                    "finish": "patinated bronze-taupe metal (placeholder)"},
    "lib_frame": {"hex": "#24565A", "material": "shop_joinery", "projection": 0,
                  "finish": "deep blue-green painted/anodised frame (placeholder)"},
    "lib_batten": {"hex": "#B08955", "material": "timber", "projection": .045,
                   "finish": "oak-toned composite battens (placeholder)"},
    "lib_sign_panel": {"hex": "#4E4636", "material": "shop_sign", "projection": .04,
                       "finish": "dark bronze-coated panel (placeholder)"},
    "lib_sign_text": {"hex": "#EFE8D8", "material": "baseboard", "projection": .055,
                      "finish": "cream applied lettering (placeholder, glyphs not modeled)"},
    "lib_plaque": {"hex": "#5B5142", "material": "metal", "projection": .073,
                   "finish": "engraved bronze plate, 3 mm applied sheet (placeholder)"},
}

MARKET_PALETTE = {
    "mkt_brick": {"hex": "#8E4B3A", "material": "brick", "projection": .03,
                  "finish": "fired red-brown brick veneer (placeholder; joint relief at material level)"},
    "mkt_base_stone": {"hex": "#4A4642", "material": "stone", "projection": .05,
                       "finish": "dark charcoal honed stone (placeholder)"},
    "mkt_render": {"hex": "#E3D2AE", "material": "infill", "projection": .02,
                   "finish": "fine-float mineral render (placeholder)"},
    "mkt_sandstone": {"hex": "#D2C5A8", "material": "baseboard", "projection": .06,
                      "finish": "pale sandstone / cast stone (placeholder)"},
    "mkt_pier_brick": {"hex": "#8E4B3A", "material": "brick", "projection": .07,
                       "finish": "brick pier lower portion (placeholder)"},
    "mkt_green": {"hex": "#1F4D3A", "material": "shop_joinery", "projection": .09,
                  "finish": "deep bottle-green painted timber/metal (placeholder)"},
    "mkt_ochre": {"hex": "#C58B2A", "material": "shop_sign", "projection": .06,
                  "finish": "ochre accent band (placeholder paint layer)"},
    "mkt_sign_text": {"hex": "#F1E7CF", "material": "baseboard", "projection": .055,
                      "finish": "cream lettering (placeholder, glyphs not modeled)"},
}

TRADE_PLATES = {
    "produce": {"hex": "#3F7D4E", "material": "produce_green"},
    "dry_goods": {"hex": "#C58B2A", "material": "produce_yellow"},
    "crafts": {"hex": "#A34F2E", "material": "shop_sign"},
    "books": {"hex": "#2F4C7A", "material": "bed_cover"},
}

PLACEHOLDER_NOTES = (
    "Approved facade palette tokens use existing GEFS materials as placeholders; "
    "no new material system is implemented.",
    "Sign and plaque lettering glyphs, blind-frame ochre paint stripes on the market "
    "side/rear faces, and the optional library STACKS frieze are not dimensioned in "
    "the freeze document and remain material/typography placeholders.",
    "Door hardware was tightened to clear the applied facade without changing the "
    "frozen openings or leaf interaction descriptors: library D0 uses 0.015 m slim "
    "steel-framed sliding leaves at 0.089 m projection with 0.072 m jambs/header "
    "inside the opening width, the market D1 shutter header is a 0.04 m deep head "
    "box behind the applied trim and stops at the sign soffit, and the market S0 "
    "frame is recessed behind the wall skin. All exterior door hardware and applied "
    "finishes stay within 0.09 m and do not overlap each other in any leaf pose.",
)


@dataclass(frozen=True)
class Face:
    id: str
    axis: str
    line: float
    outward: int
    span: tuple
    thickness: float

    @property
    def skin(self):
        return self.line + self.outward * self.thickness / 2

    def box(self, u0, u1, z0, z1, s0, s1, material):
        if not all(math.isfinite(value) for value in (u0, u1, z0, z1, s0, s1)):
            raise ValueError("non-finite facade box")
        if not (u1 > u0 and z1 > z0 and s1 > s0):
            raise ValueError(f"empty or inverted facade box on {self.id}")
        if u0 < min(self.span) - 1e-9 or u1 > max(self.span) + 1e-9:
            raise ValueError(f"facade box outside {self.id} span")
        if z0 < -1e-9 or z1 > 6.22 + 1e-9:
            raise ValueError(f"facade box outside wall height on {self.id}")
        a, b = sorted((self.skin + self.outward * s0, self.skin + self.outward * s1))
        if self.axis == "x":
            return Box((u0, a, z0), (u1, b, z1), material)
        return Box((a, u0, z0), (b, u1, z1), material)


def interval_gaps(span, cuts):
    """Return the remaining sub-spans after removing the given u intervals."""
    low, high = sorted(span)
    pieces = [(low, high)]
    for start, end in cuts:
        start, end = max(low, start), min(high, end)
        if end <= start:
            continue
        updated = []
        for a, b in pieces:
            if end <= a or start >= b:
                updated.append((a, b))
            else:
                if start > a:
                    updated.append((a, start))
                if end < b:
                    updated.append((end, b))
        pieces = updated
    return [(a, b) for a, b in pieces if b - a > 1e-9]


class FacadeBuilder:
    def __init__(self, building, system, palette):
        self.building = building
        self.system = system
        self.palette = palette
        self.records = []

    def box(self, face, group, kind, token, u0, u1, z0, z1, s0, s1, *,
            material=None, label="", placeholder=None):
        material = material or self.palette[token]["material"]
        box = face.box(u0, u1, z0, z1, s0, s1, material)
        self.building.chunks["shell"].append(box)
        self.records.append({
            "group": group, "kind": kind, "token": token, "face": face.id,
            "material": material, "label": label,
            "u": (u0, u1), "z": (z0, z1), "s": (s0, s1),
            "projection": max(0.0, s1),
            "placeholder": self.palette.get(token, {}).get("finish", "") if placeholder is None else placeholder,
            "low": box.low, "high": box.high,
        })
        return box

    def field(self, face, group_prefix, kind, token, u_span, z_span, exclusions,
              s0, s1, *, label=""):
        """Apply a rectangular finish layer with rectangular openings removed."""
        u_low, u_high = sorted(u_span)
        z_low, z_high = sorted(z_span)
        us, zs = {u_low, u_high}, {z_low, z_high}
        holes = []
        for a, b, c, d in exclusions:
            a, b = max(u_low, min(a, b)), min(u_high, max(a, b))
            c, d = max(z_low, min(c, d)), min(z_high, max(c, d))
            if b - a > 1e-9 and d - c > 1e-9:
                holes.append((a, b, c, d))
                us.update((a, b))
                zs.update((c, d))
        us, zs = sorted(us), sorted(zs)
        index = 0
        for za, zb in zip(zs, zs[1:]):
            if zb - za <= 1e-9:
                continue
            runs, start = [], None
            for ua, ub in zip(us, us[1:]):
                if ub - ua <= 1e-9:
                    continue
                mid_u, mid_z = (ua + ub) / 2, (za + zb) / 2
                blocked = any(a - 1e-12 <= mid_u <= b + 1e-12 and
                              c - 1e-12 <= mid_z <= d + 1e-12
                              for a, b, c, d in holes)
                if blocked:
                    if start is not None:
                        runs.append((start, ua))
                        start = None
                elif start is None:
                    start = ua
            if start is not None:
                runs.append((start, u_high))
            for ua, ub in runs:
                self.box(face, f"{group_prefix}.{index}", kind, token,
                         ua, ub, za, zb, s0, s1, label=label)
                index += 1


def _faces(building, library):
    t = building.t
    w, d = building.w, building.depth
    if library:
        faces = {
            "front": Face("front", "x", 0.0, -1, (0.0, w), t),
            "left": Face("left", "y", 0.0, -1, (0.0, d), t),
            "right": Face("right", "y", w, 1, (0.0, 10.4), t),
            "rear": Face("rear", "x", d, 1, (0.0, building.wing_width), t),
        }
        if building.form == "wing":
            faces["recess"] = Face("recess", "x", 10.4, 1,
                                   (building.wing_width, w), t)
            faces["wing_side"] = Face("wing_side", "y", building.wing_width, 1,
                                      (10.4, d), t)
        else:
            faces["right_rear"] = Face("right_rear", "y", w, 1, (10.4, d), t)
        return faces
    return {
        "front": Face("front", "x", 0.0, -1, (0.0, w), t),
        "left": Face("left", "y", 0.0, -1, (0.0, d), t),
        "right": Face("right", "y", w, 1, (0.0, d), t),
        "rear": Face("rear", "x", d, 1, (0.0, w), t),
    }


def library_openings(building):
    """Return frozen opening tables: face -> floor -> (label, a, b, low, high, kind)."""
    w, ww, d = building.w, building.wing_width, building.depth
    limit = w - .8

    def right_windows(base):
        return [(label, a, b, low, high, "window")
                for label, a, b, low, high in base if b <= limit + 1e-9]

    front0 = [("W1", 1.0, 4.0, .65, 2.4, "window"),
              ("D0", *building.street_entries[0]),
              *right_windows((("W2", 9.8, 12.4, .65, 2.4),
                              ("W3", 14.3, 16.9, .65, 2.4),
                              ("W4", 18.6, 20.8, .65, 2.4)))]
    front1 = [("W5", 1.0, 4.0, .65, 2.4, "window"),
              ("W6", 5.5, 8.5, .65, 2.4, "window"),
              *right_windows((("W7", 10.5, 13.0, .65, 2.4),
                              ("W8", 14.3, 16.9, .65, 2.4),
                              ("W9", 18.6, 20.8, .65, 2.4)))]
    right = [("R1", .8, 3.4, .65, 2.4, "window"),
             ("R2", 3.9, 6.2, .65, 2.4, "window"),
             ("R3", 7.0, 9.7, .65, 2.4, "window")]
    rear = [("B1", 5.0, min(7.9, ww - .5), .65, 2.4, "window")]
    side = [("S1", 11.0, 14.0, .65, 2.4, "window")]
    tables = {
        "front": {0: front0, 1: front1},
        "left": {0: [], 1: []},
        "right": {0: right, 1: list(right)},
        "rear": {0: rear, 1: list(rear)},
    }
    if building.form == "wing":
        recess = right_windows((("C1", 9.8, 12.4, .65, 2.4),
                                ("C2", 14.3, 16.9, .65, 2.4),
                                ("C3", 18.6, 20.8, .65, 2.4)))
        tables["recess"] = {0: recess, 1: list(recess)}
        tables["wing_side"] = {0: side, 1: list(side)}
    else:
        tables["right_rear"] = {0: side, 1: list(side)}
    return tables


def market_openings(building):
    """Return frozen opening tables for the linear market: face -> floor -> openings."""
    front0 = [("S0", *building.street_entries[0]),
              ("M1", 4.9, 6.7, .65, 2.4, "window"),
              ("D1", *building.street_entries[1]),
              ("M2", 11.5, 14.5, .65, 2.4, "window"),
              ("M3", 15.0, 17.2, .65, 2.4, "window")]
    front1 = [("M4", 1.0, 4.0, .65, 2.4, "window"),
              ("M5", 4.9, 6.5, .65, 2.4, "window"),
              ("M6", 7.5, 10.5, .65, 2.4, "window"),
              ("M7", 11.5, 14.5, .65, 2.4, "window"),
              ("M8", 15.0, 17.2, .65, 2.4, "window")]
    return {
        "front": {0: front0, 1: front1},
        "left": {0: [], 1: []},
        "right": {0: [], 1: []},
        "rear": {0: [], 1: []},
    }


def wall_holes(openings):
    return [(a, b, low, high, kind) for _, a, b, low, high, kind in openings]


def _absolute_z(building, floor, low, high):
    return floor * building.h + low, floor * building.h + high


def _opening_exclusions(building, tables, face_id, kinds=("window", "door")):
    result = []
    for floor, holes in tables[face_id].items():
        for _, a, b, low, high, kind in holes:
            if kind in kinds:
                z0, z1 = _absolute_z(building, floor, low, high)
                result.append((a, b, z0, z1))
    return result


def _library_pilasters(face_id, building):
    w, ww = building.w, building.wing_width
    if face_id == "front":
        return [4.5 * n for n in range(1, int((w - .5) / 4.5) + 1) if 4.5 * n < w - .5]
    if face_id == "left":
        return [2.6, 5.2, 7.8, 10.4, 13.0]
    if face_id == "rear":
        return [1.5] + [4.5 * n for n in range(1, int((ww - .5) / 4.5) + 1)
                        if 4.5 * n < ww - .5]
    if face_id in ("wing_side", "right_rear"):
        return [14.75]
    if face_id == "recess":
        return [4.5 * n for n in range(2, int((w - .5) / 4.5) + 1)
                if 4.5 * n < w - .5]
    if face_id == "right":
        return [6.6]
    return []


def _library_corner_legs(building):
    w, ww, d = building.w, building.wing_width, building.depth
    if building.form == "wing":
        return [
            ("front", 0.0, .25), ("left", 0.0, .25),
            ("front", w - .25, w), ("right", 0.0, .25),
            ("right", 10.15, 10.4), ("recess", w - .25, w),
            ("rear", ww - .25, ww), ("wing_side", d - .25, d),
            ("rear", 0.0, .25), ("left", d - .25, d),
        ]
    return [
        ("front", 0.0, .25), ("left", 0.0, .25),
        ("front", w - .25, w), ("right", 0.0, .25),
        ("right_rear", d - .25, d), ("rear", w - .25, w),
        ("rear", 0.0, .25), ("left", d - .25, d),
    ]


def _market_piers(building):
    return {
        "front": [(4.45, .40), (7.00, .20), (11.05, .40), (14.75, .20)],
        "left": [(3.0, .50), (6.0, .50), (9.0, .50), (12.0, .50)],
        "right": [(3.0, .50), (6.0, .50), (9.0, .50), (12.0, .50)],
        "rear": [(3.0, .50), (6.0, .50), (9.0, .50), (12.0, .50), (15.0, .50)],
    }


def _market_corner_legs(building):
    w, d = building.w, building.depth
    return [
        ("front", 0.0, .25), ("left", 0.0, .25),
        ("front", w - .25, w), ("right", 0.0, .25),
        ("right", d - .25, d), ("rear", w - .25, w),
        ("rear", 0.0, .25), ("left", d - .25, d),
    ]


def _add_surround(builder, face, label, floor, opening, token, projection,
                  group_prefix, *, band=.10):
    _, a, b, low, high, _ = opening
    h = builder.building.h
    z0, z1 = floor * h + low, floor * h + high
    group = f"{group_prefix}.{label}.{floor}"
    # Four non-overlapping applied bands around the unchanged opening.
    builder.box(face, group, "window_surround", token,
                a - band, a, z0 - band, z1 + band, 0.0, projection, label=label)
    builder.box(face, group, "window_surround", token,
                b, b + band, z0 - band, z1 + band, 0.0, projection, label=label)
    builder.box(face, group, "window_surround", token,
                a, b, z0 - band, z0, 0.0, projection, label=label)
    builder.box(face, group, "window_surround", token,
                a, b, z1, z1 + band, 0.0, projection, label=label)


def _mullion_count_library(width):
    return max(0, math.ceil(width / .90 - 1e-9) - 1)


def _mullion_count_market(width):
    return max(0, math.floor(width / 1.10 + 1e-9))


def _add_joinery(builder, face, label, floor, opening, *, mullions, transom_rel,
                 frame_token, accent_token=None, accent_height=.02,
                 group_prefix="joinery", frame_width=WINDOW_FRAME_WIDTH,
                 mullion_width=WINDOW_MULLION_WIDTH, transom_height=WINDOW_TRANSOM_HEIGHT):
    _, a, b, low, high, _ = opening
    h = builder.building.h
    z0, z1 = floor * h + low, floor * h + high
    s0, s1 = WINDOW_FRAME_DEPTH
    group = f"{group_prefix}.{label}.{floor}"
    # Perimeter frame strictly inside the frozen opening bounds.
    builder.box(face, group, "window_joinery", frame_token,
                a, a + frame_width, z0, z1, s0, s1, label=label)
    builder.box(face, group, "window_joinery", frame_token,
                b - frame_width, b, z0, z1, s0, s1, label=label)
    builder.box(face, group, "window_joinery", frame_token,
                a + frame_width, b - frame_width, z0, z0 + frame_width, s0, s1, label=label)
    builder.box(face, group, "window_joinery", frame_token,
                a + frame_width, b - frame_width, z1 - frame_width, z1, s0, s1, label=label)
    inner_a, inner_b = a + frame_width, b - frame_width
    inner_w = inner_b - inner_a
    tz0, tz1 = floor * h + transom_rel[0], floor * h + transom_rel[1]
    if not (z0 + frame_width < tz0 < tz1 < z1 - frame_width):
        raise ValueError(f"transom outside window {label} on floor {floor}")
    for index in range(mullions):
        center = inner_a + inner_w * (index + 1) / (mullions + 1)
        u0, u1 = center - mullion_width / 2, center + mullion_width / 2
        builder.box(face, group, "window_joinery", frame_token,
                    u0, u1, z0 + frame_width, tz0, s0, s1, label=label)
        builder.box(face, group, "window_joinery", frame_token,
                    u0, u1, tz1, z1 - frame_width, s0, s1, label=label)
    builder.box(face, group, "window_joinery", frame_token,
                inner_a, inner_b, tz0, tz1, s0, s1, label=label)
    if accent_token is not None:
        mid = (tz0 + tz1) / 2
        # 2 mm painted layer flush on the street face of the transom; still
        # recessed 0.10 m inside the wall skin and inside the opening bounds.
        builder.box(face, group, "window_transom_accent", accent_token,
                    inner_a, inner_b, mid - accent_height / 2, mid + accent_height / 2,
                    s1, s1 + .002, label=label)


def _finish(building, builder, system, palette, extra_notes=()):
    by_kind = {}
    groups = {}
    for record in builder.records:
        by_kind[record["kind"]] = by_kind.get(record["kind"], 0) + 1
        groups.setdefault(record["kind"], set()).add(record["group"])
    summary = {
        "system": system,
        "status": "geometry modeled from the frozen approval; existing GEFS materials are placeholders",
        "projection_limit_m": PROJECTION_LIMIT,
        "max_applied_projection_m": max((r["projection"] for r in builder.records), default=0.0),
        "palette": palette,
        "counts": {kind: {"boxes": count, "groups": len(groups[kind])}
                   for kind, count in sorted(by_kind.items())},
        "notes": [*PLACEHOLDER_NOTES, *extra_notes],
    }
    building.facade = {"system": system, "summary": summary,
                       "records": builder.records}
    building.facade_summary = summary


def apply_library_facade(building):
    """Add the frozen L-01 Reading Court applied facade to a concrete library."""
    if building.profile != "concrete":
        return None
    faces = _faces(building, library=True)
    tables = library_openings(building)
    builder = FacadeBuilder(building, "L-01 Reading Court", LIBRARY_PALETTE)
    w, d = building.w, building.depth

    for face in faces.values():
        if face.id == "front":
            for index, (u0, u1) in enumerate(interval_gaps(face.span, [(5.28, 8.72)])):
                builder.box(face, f"library.plinth.front.{index}", "plinth",
                            "lib_base_stone", u0, u1, 0.0, .45, 0.0, .05,
                            label="plinth")
        else:
            builder.box(face, f"library.plinth.{face.id}", "plinth",
                        "lib_base_stone", *face.span, 0.0, .45, 0.0, .05,
                        label="plinth")

    for face in faces.values():
        exclusions = _opening_exclusions(building, tables, face.id)
        if face.id == "front":
            # Keep the render layer clear of the D0 applied header/track.
            exclusions.append((5.40, 8.60, 2.45, 2.57))
        builder.field(face, f"library.render.{face.id}", "render", "lib_render",
                      face.span, (.45, 5.95), exclusions, 0.0, .02, label="render")

    for face in faces.values():
        builder.box(face, f"library.cornice.{face.id}", "cornice", "lib_cornice",
                    *face.span, 5.95, 6.22, 0.0, .09, label="cornice")

    corner_legs = _library_corner_legs(building)
    for index, (face_id, u0, u1) in enumerate(corner_legs):
        builder.box(faces[face_id], f"library.corner_board.{index}", "corner_board",
                    "lib_cast_trim", u0, u1, .45, 5.95, 0.0, .06,
                    label="corner_board")

    pilasters = {face_id: _library_pilasters(face_id, building) for face_id in faces}
    for face_id, centers in pilasters.items():
        face = faces[face_id]
        for center in centers:
            builder.box(face, f"library.pilaster.{face_id}.{center:g}", "pilaster",
                        "lib_cast_trim", center - .20, center + .20,
                        .45, 5.95, 0.0, .07, label="pilaster")

    for face_id, face in faces.items():
        cuts = [(u0, u1) for fid, u0, u1 in corner_legs if fid == face_id]
        cuts.extend((center - .20, center + .20) for center in pilasters[face_id])
        if face_id == "front":
            cuts.append((5.25, 8.75))
        for index, (u0, u1) in enumerate(interval_gaps(face.span, cuts)):
            builder.box(face, f"library.stringcourse.{face_id}.{index}", "stringcourse",
                        "lib_cast_trim", u0, u1, 2.62, 2.86, 0.0, .05,
                        label="stringcourse")

    for face_id, face in faces.items():
        for floor, holes in tables[face_id].items():
            for opening in holes:
                label, a, b, low, high, kind = opening
                if kind != "window":
                    continue
                _add_surround(builder, face, label, floor, opening, "lib_cast_trim",
                              .045, "library.surround")
                mullions = _mullion_count_library(b - a)
                _add_joinery(builder, face, label, floor, opening, mullions=mullions,
                             transom_rel=(1.90, 1.95), frame_token="lib_frame",
                             group_prefix="library.joinery")

    front = faces["front"]
    # D0 portal trim: 0.12 m applied band around the unchanged opening, outer
    # bounds x5.28-8.72, z0-2.57. The head is an 11 mm applied plate over the
    # 0.072 m header front, so it abuts rather than intersects the track.
    builder.box(front, "library.door_trim.D0.0", "door_trim", "lib_cast_trim",
                5.28, 5.40, 0.0, 2.57, 0.0, .05, label="D0_left")
    builder.box(front, "library.door_trim.D0.0", "door_trim", "lib_cast_trim",
                8.60, 8.72, 0.0, 2.57, 0.0, .05, label="D0_right")
    builder.box(front, "library.door_trim.D0.0", "door_trim", "lib_cast_trim",
                5.40, 8.60, 2.45, 2.57, .072, .083, label="D0_head")
    builder.box(front, "library.sign_panel", "sign_panel", "lib_sign_panel",
                5.30, 8.70, 2.60, 2.90, 0.0, .04, label="LIBRARY")
    # Right-pilaster plaque kept at the concept-art eye-level position
    # (aligned with the lower window); 3 mm applied plate clears the open leaf.
    builder.box(front, "library.plaque", "plaque", "lib_plaque",
                8.82, 9.18, 1.25, 1.75, .07, .073, label="hours/directory")
    for index, center in enumerate((1.325, 3.900, 6.500, 9.100, 11.700, 14.275)):
        u0, u1 = center - .90, center + .90
        group = f"library.batten.{index}"
        builder.box(faces["left"], group, "batten_panel", "lib_batten",
                    u0, u1, 3.85, 5.60, 0.0, .025, label=f"batten_backing_{index}")
        pitch = (u1 - u0) / 12
        for fin in range(12):
            mid = u0 + (fin + .5) * pitch
            builder.box(faces["left"], group, "batten_panel", "lib_batten",
                        mid - .02, mid + .02, 3.85, 5.60, .025, .045,
                        label=f"batten_fin_{index}_{fin}")
    _finish(building, builder, "L-01 Reading Court", LIBRARY_PALETTE,
            ("Optional wing-side STACKS frieze is omitted as an undimensioned optional item.",))
    return builder


def apply_market_facade(building):
    """Add the frozen M-01 Stall Arcade applied facade to a concrete linear market."""
    if building.profile != "concrete":
        return None
    faces = _faces(building, library=False)
    tables = market_openings(building)
    builder = FacadeBuilder(building, "M-01 Stall Arcade", MARKET_PALETTE)
    w, d = building.w, building.depth

    for face in faces.values():
        if face.id == "front":
            for index, (u0, u1) in enumerate(interval_gaps(face.span, [(1.50, 3.00), (7.25, 10.75)])):
                builder.box(face, f"market.plinth.front.{index}", "plinth",
                            "mkt_base_stone", u0, u1, 0.0, .45, 0.0, .05,
                            label="plinth")
        else:
            builder.box(face, f"market.plinth.{face.id}", "plinth",
                        "mkt_base_stone", *face.span, 0.0, .45, 0.0, .05,
                        label="plinth")

    for face in faces.values():
        exclusions = _opening_exclusions(building, tables, face.id)
        if face.id == "front":
            # Keep the veneer clear of the D1 shutter head box.
            exclusions.append((7.25, 10.75, 2.45, 2.60))
        builder.field(face, f"market.brick.{face.id}", "brick_veneer", "mkt_brick",
                      face.span, (.45, 2.95), exclusions, 0.0, .03, label="brick")
        builder.field(face, f"market.render.{face.id}", "render", "mkt_render",
                      face.span, (3.35, 5.95), exclusions, 0.0, .02, label="render")

    for face in faces.values():
        builder.box(face, f"market.cornice.{face.id}", "cornice", "mkt_green",
                    *face.span, 5.95, 6.22, 0.0, .09, label="cornice")

    corner_legs = _market_corner_legs(building)
    for index, (face_id, u0, u1) in enumerate(corner_legs):
        builder.box(faces[face_id], f"market.corner_board.{index}", "corner_board",
                    "mkt_sandstone", u0, u1, .45, 5.95, 0.0, .06,
                    label="corner_board")

    piers = _market_piers(building)
    for face_id, items in piers.items():
        face = faces[face_id]
        for center, width in items:
            u0, u1 = center - width / 2, center + width / 2
            group = f"market.pier.{face_id}.{center:g}"
            builder.box(face, group, "pier", "mkt_pier_brick",
                        u0, u1, .45, 2.95, 0.0, .07, label="pier_lower")
            builder.box(face, group, "pier", "mkt_green",
                        u0, u1, 2.95, 5.95, 0.0, .07, label="pier_upper")

    for face_id, face in faces.items():
        cuts = [(u0, u1) for fid, u0, u1 in corner_legs if fid == face_id]
        cuts.extend((center - width / 2, center + width / 2)
                    for center, width in piers[face_id])
        for index, (u0, u1) in enumerate(interval_gaps(face.span, cuts)):
            group = f"market.stringcourse.{face_id}.{index}"
            builder.box(face, group, "stringcourse", "mkt_sandstone",
                        u0, u1, 2.95, 3.35, 0.0, .059, label="stringcourse")
            builder.box(face, group, "stringcourse_stripe", "mkt_ochre",
                        u0, u1, 3.05, 3.13, .059, .060, label="stringcourse_stripe")

    for face_id, face in faces.items():
        for floor, holes in tables[face_id].items():
            for opening in holes:
                label, a, b, low, high, kind = opening
                if kind != "window":
                    continue
                _add_surround(builder, face, label, floor, opening, "mkt_sandstone",
                              .045, "market.surround")
                mullions = _mullion_count_market(b - a)
                _add_joinery(builder, face, label, floor, opening, mullions=mullions,
                             transom_rel=(2.05, 2.10), frame_token="mkt_green",
                             accent_token="mkt_ochre", group_prefix="market.joinery")
                if face_id != "front":
                    raise ValueError("market facade windows are front-only")

    front = faces["front"]
    # Door trims are applied bands around the unchanged S0 and D1 openings.
    builder.box(front, "market.door_trim.D1.0", "door_trim", "mkt_sandstone",
                7.25, 7.40, 0.0, 2.45, 0.0, .06, label="D1_left")
    builder.box(front, "market.door_trim.D1.0", "door_trim", "mkt_sandstone",
                10.60, 10.75, 0.0, 2.45, 0.0, .06, label="D1_right")
    # Flat 20 mm applied plate over the shallow shutter header front.
    builder.box(front, "market.door_trim.D1.0", "door_trim", "mkt_sandstone",
                7.25, 10.75, 2.45, 2.55, .04, .06, label="D1_head")
    builder.box(front, "market.door_trim.S0.0", "door_trim", "mkt_sandstone",
                1.50, 1.60, 0.0, 2.30, 0.0, .045, label="S0_left")
    builder.box(front, "market.door_trim.S0.0", "door_trim", "mkt_sandstone",
                2.90, 3.00, 0.0, 2.30, 0.0, .045, label="S0_right")
    builder.box(front, "market.door_trim.S0.0", "door_trim", "mkt_sandstone",
                1.60, 2.90, 2.20, 2.30, 0.0, .045, label="S0_head")

    builder.box(front, "market.sign_panel", "sign_panel", "mkt_green",
                7.30, 10.70, 2.60, 2.90, 0.0, .04, label="MARKET HALL")
    builder.box(front, "market.service_plate", "service_plate", "mkt_green",
                1.65, 2.85, 2.35, 2.65, 0.0, .06, label="RECEIVING / SERVICE")

    trade_index = {"P1": 0, "P2": 2}
    for name, center in (("P1", 4.45), ("P2", 11.05)):
        trade = building.market_trades[trade_index[name]]
        plate = TRADE_PLATES[trade]
        builder.box(front, f"market.trade_plate.{name}", "trade_plate", "mkt_green",
                    center - .15, center + .15, 1.25, 1.65, .07, .085,
                    material=plate["material"],
                    label=f"{name}:{trade}",
                    placeholder=f"replaceable enamel plate colour {plate['hex']} ({trade}) placeholder")

    for face_id in ("left", "right"):
        centers = (1.5, 4.5, 7.5, 10.5, 13.8)
        for index, center in enumerate(centers):
            _add_blind_frame(builder, faces[face_id], face_id, center, index)
    for index, center in enumerate((1.5, 4.5, 7.5, 10.5, 13.5, 16.5)):
        _add_blind_frame(builder, faces["rear"], "rear", center, index)
    _finish(building, builder, "M-01 Stall Arcade", MARKET_PALETTE,
            ("Market interior remains column-free; applied piers are non-structural facade relief only.",
             "Market brick mortar joint relief is deferred to material/finish work; veneer geometry is a 0.03 m field.",
             "Two undimensioned ochre paint stripes inside each blind relief frame are deferred as a finish placeholder."))
    return builder


def _add_blind_frame(builder, face, face_id, center, index):
    u0, u1 = center - 1.0, center + 1.0
    z0, z1 = 3.75, 5.50
    group = f"market.blind_frame.{face_id}.{index}"
    builder.box(face, group, "blind_frame", "mkt_sandstone",
                u0, u0 + .10, z0, z1, 0.0, .045, label="blind_frame_border")
    builder.box(face, group, "blind_frame", "mkt_sandstone",
                u1 - .10, u1, z0, z1, 0.0, .045, label="blind_frame_border")
    builder.box(face, group, "blind_frame", "mkt_sandstone",
                u0 + .10, u1 - .10, z0, z0 + .10, 0.0, .045, label="blind_frame_border")
    builder.box(face, group, "blind_frame", "mkt_sandstone",
                u0 + .10, u1 - .10, z1 - .10, z1, 0.0, .045, label="blind_frame_border")
