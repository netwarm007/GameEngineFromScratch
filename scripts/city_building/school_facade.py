"""S-01 "Chalk Court" applied facade for the frozen school prototype."""

from dataclasses import dataclass
import math

from .appearance import SURFACES
from .geometry import Box
from .school_data import (
    BLIND_PANELS, BLIND_PANELS as _BLIND, E1_CLEARANCE_ZONE, E1_SPAN, ENTRY_SPAN,
    FACADE_PALETTE, H0_SPAN, OPENINGS, OPENINGS_BY_LABEL, STOREY_HEIGHT, WIDTH, DEPTH,
)

PROJECTION_LIMIT = .09
ROOF_UNDERSIDE = 6.22
SYSTEM = "S-01 Chalk Court"
MAX_LIGHT_WIDTH = .90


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
        if z0 < -1e-9 or z1 > ROOF_UNDERSIDE + 1e-9:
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
                continue
            if start > a:
                updated.append((a, start))
            if end < b:
                updated.append((end, b))
        pieces = updated
    return [(a, b) for a, b in pieces if b - a > 1e-9]


def school_faces(building):
    t = building.t
    return {
        "front": Face("front", "x", 0.0, -1, (0.0, WIDTH), t),
        "left": Face("left", "y", 0.0, -1, (0.0, DEPTH), t),
        "right": Face("right", "y", WIDTH, 1, (0.0, DEPTH), t),
        "rear": Face("rear", "x", DEPTH, 1, (0.0, WIDTH), t),
    }


class SchoolFacadeBuilder:
    def __init__(self, building, system=SYSTEM, palette=FACADE_PALETTE):
        self.building = building
        self.system = system
        self.palette = palette
        self.records = []
        self.boxes = []

    def box(self, face, group, kind, token, u0, u1, z0, z1, s0, s1, *,
            label="", floor=None, notes=""):
        material = self.palette[token]["material"]
        box = face.box(u0, u1, z0, z1, s0, s1, material)
        self.building.chunks["shell"].append(box)
        self.boxes.append(box)
        record = {
            "id": len(self.records) + 1,
            "group": group,
            "kind": kind,
            "token": token,
            "material": material,
            "label": label,
            "face": face.id,
            "floor": floor,
            "u": [float(u0), float(u1)],
            "z": [float(z0), float(z1)],
            "s": [float(s0), float(s1)],
            "projection": max(0.0, float(s1)),
            "box": {"low": [float(v) for v in box.low],
                    "high": [float(v) for v in box.high]},
            "modeled": True,
            "notes": notes,
        }
        self.records.append(record)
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


def _opening_exclusions(face_id, z_lo, z_hi):
    result = []
    for opening in OPENINGS:
        if opening["face"] != face_id:
            continue
        a, b = opening["u"]
        z0, z1 = opening["z"]
        if z1 > z_lo + 1e-9 and z0 < z_hi - 1e-9:
            result.append((a, b, z0, z1))
    return result


def _corner_legs():
    w, d = WIDTH, DEPTH
    return [
        ("front", 0.0, .25), ("left", 0.0, .25),
        ("front", w - .25, w), ("right", 0.0, .25),
        ("right", d - .25, d), ("rear", w - .25, w),
        ("rear", 0.0, .25), ("left", d - .25, d),
    ]


PILASTER_CENTRES = {
    "front": [4.50, 13.00, 18.00, 21.50],
    "left": [4.50, 9.00, 13.50],
    "right": [7.40],
    "rear": [4.50, 13.00],
}


def mullion_count(width):
    return max(0, math.ceil(width / MAX_LIGHT_WIDTH - 1e-9) - 1)


def _add_surround(builder, face, opening):
    label, floor = opening["label"], opening["floor"]
    a, b = opening["u"]
    z0, z1 = opening["z"]
    band = .10
    group = f"school.surround.{label}.{floor}"
    builder.box(face, group, "window_surround", "sch_stone",
                a - band, a, z0 - band, z1 + band, 0.0, .045,
                label=label, floor=floor, notes="L")
    builder.box(face, group, "window_surround", "sch_stone",
                b, b + band, z0 - band, z1 + band, 0.0, .045,
                label=label, floor=floor, notes="R")
    builder.box(face, group, "window_surround", "sch_stone",
                a, b, z0 - band, z0, 0.0, .045,
                label=label, floor=floor, notes="B")
    builder.box(face, group, "window_surround", "sch_stone",
                a, b, z1, z1 + band, 0.0, .045,
                label=label, floor=floor, notes="T")


def _add_joinery(builder, face, opening):
    label, floor = opening["label"], opening["floor"]
    a, b = opening["u"]
    z0, z1 = opening["z"]
    s0, s1 = -.18, -.10
    fw, mw, th = .06, .05, .05
    transom_rel = (1.90, 1.95)
    group = f"school.joinery.{label}.{floor}"
    kwargs = dict(label=label, floor=floor)

    def part(u0, u1, zz0, zz1, note):
        builder.box(face, group, "window_joinery", "sch_blue",
                    u0, u1, zz0, zz1, s0, s1, notes=note, **kwargs)

    part(a, a + fw, z0, z1, "frame_L")
    part(b - fw, b, z0, z1, "frame_R")
    part(a + fw, b - fw, z0, z0 + fw, "frame_B")
    part(a + fw, b - fw, z1 - fw, z1, "frame_T")
    inner_a, inner_b = a + fw, b - fw
    inner_w = inner_b - inner_a
    tz0 = floor * STOREY_HEIGHT + transom_rel[0]
    tz1 = floor * STOREY_HEIGHT + transom_rel[1]
    if not (z0 + fw < tz0 < tz1 < z1 - fw):
        raise ValueError(f"transom outside window {label} on floor {floor}")
    for index in range(mullion_count(b - a)):
        center = inner_a + inner_w * (index + 1) / (mullion_count(b - a) + 1)
        u0, u1 = center - mw / 2, center + mw / 2
        part(u0, u1, z0 + fw, tz0, f"mullion_{index}_lower")
        part(u0, u1, tz1, z1 - fw, f"mullion_{index}_upper")
    part(inner_a, inner_b, tz0, tz1, "transom")


def build_school_facade(building):
    """Generate the frozen S-01 applied facade and return the builder."""
    if building.profile != "concrete" or building.building_type != "school":
        return None
    faces = school_faces(building)
    builder = SchoolFacadeBuilder(building)

    # 1. Plinth: clipped at D0/H0 portals and the rear stair keep-clear zone.
    portal_cuts = {
        "front": [(13.78, 17.22)],
        "left": [],
        "right": [],
        "rear": [(14.35, 19.70), (23.88, 26.52)],
    }
    for face_id in ("front", "left", "right", "rear"):
        face = faces[face_id]
        for index, (u0, u1) in enumerate(interval_gaps(face.span, portal_cuts[face_id])):
            builder.box(face, f"school.plinth.{face_id}.{index}", "plinth",
                        "sch_plinth", u0, u1, 0.0, .45, 0.0, .05, label="plinth")

    # 2. Base render coat: openings removed, rear stair KC cleared, D0 header cleared.
    for face_id in ("front", "left", "right", "rear"):
        face = faces[face_id]
        exclusions = _opening_exclusions(face_id, .45, 5.95)
        if face_id == "front":
            exclusions.append((13.90, 17.10, 2.45, 2.57))
        if face_id == "rear":
            exclusions.append((14.35, 19.70, 0.0, ROOF_UNDERSIDE))
        builder.field(face, f"school.render.{face_id}", "render", "sch_render",
                      face.span, (.45, 5.95), exclusions, 0.0, .02, label="render")

    # 3. Cornice: rear clipped at KC.
    for face_id in ("front", "left", "right", "rear"):
        face = faces[face_id]
        cuts = [(14.35, 19.70)] if face_id == "rear" else []
        for index, (u0, u1) in enumerate(interval_gaps(face.span, cuts)):
            builder.box(face, f"school.cornice.{face_id}.{index}", "cornice",
                        "sch_cornice", u0, u1, 5.95, 6.22, 0.0, .09,
                        label="cornice")

    # 4. Corner boards: two legs per convex corner.
    corners = _corner_legs()
    for index, (face_id, u0, u1) in enumerate(corners):
        builder.box(faces[face_id], f"school.corner.{index}", "corner_board",
                    "sch_stone", u0, u1, .45, 5.95, 0.0, .06,
                    label="corner_board")

    # 5. Applied relief pilasters (not columns).
    for face_id in ("front", "left", "right", "rear"):
        face = faces[face_id]
        for center in PILASTER_CENTRES[face_id]:
            builder.box(face, f"school.pilaster.{face_id}.{center:g}",
                        "pilaster_applied", "sch_stone",
                        center - .20, center + .20, .45, 5.95, 0.0, .07,
                        label="pilaster_applied")

    # 6. Stringcourse: gaps at corners, pilasters and rear KC.
    for face_id in ("front", "left", "right", "rear"):
        face = faces[face_id]
        cuts = [(u0, u1) for fid, u0, u1 in corners if fid == face_id]
        cuts.extend((center - .20, center + .20) for center in PILASTER_CENTRES[face_id])
        if face_id == "rear":
            cuts.append((14.35, 19.70))
        for index, (u0, u1) in enumerate(interval_gaps(face.span, cuts)):
            builder.box(face, f"school.stringcourse.{face_id}.{index}",
                        "stringcourse", "sch_stone", u0, u1, 2.92, 3.16,
                        0.0, .05, label="stringcourse")

    # 7. Window surrounds and recessed joinery in frozen table order.
    for opening in OPENINGS:
        if opening["kind"] not in ("window", "window_high"):
            continue
        face = faces[opening["face"]]
        _add_surround(builder, face, opening)
        _add_joinery(builder, face, opening)

    # 8. D0 and H0 applied stone portals (E1 is left untouched in KC).
    front, rear = faces["front"], faces["rear"]
    builder.box(front, "school.portal.D0", "door_trim", "sch_stone",
                13.78, 13.90, 0.0, 2.57, 0.0, .05,
                label="D0_portal", floor=0, notes="jamb_L")
    builder.box(front, "school.portal.D0", "door_trim", "sch_stone",
                17.10, 17.22, 0.0, 2.57, 0.0, .05,
                label="D0_portal", floor=0, notes="jamb_R")
    builder.box(front, "school.portal.D0", "door_trim", "sch_stone",
                13.90, 17.10, 2.45, 2.57, .072, .083,
                label="D0_portal", floor=0, notes="head_plate_over_fixed_header")
    builder.box(rear, "school.portal.H0", "door_trim", "sch_stone",
                23.88, 24.00, 0.0, 2.55, 0.0, .05,
                label="H0_portal", floor=0, notes="jamb_L")
    builder.box(rear, "school.portal.H0", "door_trim", "sch_stone",
                26.40, 26.52, 0.0, 2.55, 0.0, .05,
                label="H0_portal", floor=0, notes="jamb_R")
    builder.box(rear, "school.portal.H0", "door_trim", "sch_stone",
                24.00, 26.40, 2.45, 2.55, 0.0, .05,
                label="H0_portal", floor=0, notes="head")

    # 9. Signage panels and thin entrance plaques.
    builder.box(front, "school.sign.SIGN01", "sign_panel", "sch_sign_panel",
                13.70, 17.30, 3.24, 3.68, 0.0, .04, label="S-SIGN-01")
    plaque_note = ("0.003 m thin plate on 0.07 m pilaster; "
                   "0.001 m behind sliding leaf plane")
    builder.box(front, "school.plaque.SIGN03.L", "plaque", "sch_plaque",
                12.85, 13.15, 1.35, 1.75, .070, .073,
                label="S-SIGN-03", floor=0, notes=plaque_note)
    builder.box(front, "school.plaque.SIGN03.R", "plaque", "sch_plaque",
                17.85, 18.15, 1.35, 1.75, .070, .073,
                label="S-SIGN-03", floor=0, notes=plaque_note)
    builder.box(rear, "school.sign.SIGN04", "sign_panel", "sch_sign_panel",
                24.40, 26.00, 2.61, 2.87, 0.0, .04, label="S-SIGN-04")

    # 10. Left elevation blind relief panels (two backing boards + 20 fins).
    left = faces["left"]
    for panel_index, panel in enumerate(BLIND_PANELS):
        u0 = panel["centre"] - panel["width"] / 2
        u1 = panel["centre"] + panel["width"] / 2
        z0, z1 = panel["z"]
        label = panel["label"]
        builder.box(left, f"school.blind.{panel_index}.backing", "blind_backing",
                    "sch_panel", u0, u1, z0, z1, 0.0, .025, label=label)
        pitch = panel["pitch"]
        for fin in range(panel["fins"]):
            center = u0 + (fin + .5) * pitch
            builder.box(left, f"school.blind.{panel_index}.fins", "blind_fin",
                        "sch_timber", center - .0225, center + .0225, z0, z1,
                        .025, .045, label=label, notes=f"fin_{fin}")

    _finish(building, builder)
    return builder


def _finish(building, builder):
    by_kind = {}
    groups = {}
    for record in builder.records:
        by_kind[record["kind"]] = by_kind.get(record["kind"], 0) + 1
        groups.setdefault(record["kind"], set()).add(record["group"])
    boxes_by_face = {}
    boxes_by_token = {}
    for record in builder.records:
        boxes_by_face[record["face"]] = boxes_by_face.get(record["face"], 0) + 1
        boxes_by_token[record["token"]] = boxes_by_token.get(record["token"], 0) + 1
    summary = {
        "system": SYSTEM,
        "revision": "r2",
        "status": ("geometry modeled from the frozen S-01 r2 facade specification; "
                   "existing GEFS materials are placeholders; glyphs, textures and final "
                   "visual/rendering acceptance are not included in stage 3"),
        "projection_limit_m": PROJECTION_LIMIT,
        "max_applied_projection_m": max((r["projection"] for r in builder.records), default=0.0),
        "max_applied_z_m": max((r["z"][1] for r in builder.records), default=0.0),
        "records_total": len(builder.records),
        "palette": FACADE_PALETTE,
        "counts": {kind: {"boxes": count, "groups": len(groups[kind])}
                   for kind, count in sorted(by_kind.items())},
        "boxes_by_face": boxes_by_face,
        "boxes_by_token": boxes_by_token,
        "notes": [
            "Existing GEFS placeholder materials are used; no runtime procedural material system is implemented.",
            "Sign and plaque glyphs/typography are unmodeled metadata placeholders.",
            "D0 fixed frame/leaves match the r2 assumed concrete sliding assembly; full continuous sweep is proved in the modeling report.",
            "H0 and E1 leaf/frame/hardware continuous sweeps are proved by the stage-3 conservative swept-envelope proof, not by the stage-2 facade artifact alone.",
            "No structural, fire, egress, accessibility or other code compliance is claimed.",
        ],
    }
    building.facade = {"system": SYSTEM, "summary": summary, "records": builder.records}
    building.facade_summary = summary
    building.facade_boxes = list(builder.boxes)


def apply_school_facade(building):
    return build_school_facade(building)


def validate_school_facade(building):
    """Static geometric checks for the generated S-01 facade records."""
    records = building.facade["records"]
    failures = []

    def fail(name, detail):
        failures.append({"check": name, "detail": detail})

    if len(records) != 581:
        fail("record_count", f"expected 581 got {len(records)}")

    for r in records:
        if r["projection"] > PROJECTION_LIMIT + 1e-9:
            fail("projection_limit", r["group"])
        if r["z"][1] > ROOF_UNDERSIDE + 1e-9 or r["z"][0] < -1e-9:
            fail("wall_height", r["group"])
        if r["material"] not in SURFACES:
            fail("material_known", r["token"])

    records_by_face = {}
    for r in records:
        records_by_face.setdefault(r["face"], []).append(r)

    # Overlap test: ignore allowed render base-coat overlaps and documented depth stacks.
    def overlap(a, b, eps=1e-7):
        return all(min(a["high"][i], b["high"][i]) - max(a["low"][i], b["low"][i]) > eps
                   for i in range(3))

    def allowed(a, b):
        pair = {a["kind"], b["kind"]}
        if "render" in pair and a["face"] == b["face"]:
            return True
        # Backing vs fins and pilaster vs thin plaque are depth stacks.
        if a["group"].rsplit(".", 1)[0] == b["group"].rsplit(".", 1)[0] and \
                {a["kind"], b["kind"]} & {"blind_backing", "blind_fin"}:
            return True
        if {a["kind"], b["kind"]} == {"pilaster_applied", "plaque"}:
            return True
        return False

    for face_id, items in records_by_face.items():
        for i, a in enumerate(items):
            abox = Box(a["box"]["low"], a["box"]["high"], a["material"])
            for b in items[i + 1:]:
                if not overlap(a["box"], b["box"]):
                    continue
                if allowed(a, b):
                    continue
                fail("positive_volume_overlap", f"{face_id}: {a['group']} / {b['group']}")

    # Applied trim must stay clear of frozen opening prisms; joinery stays inside its own opening.
    for r in records:
        low, high = r["box"]["low"], r["box"]["high"]
        if r["kind"] == "window_joinery":
            opening = next(o for o in OPENINGS
                           if o["label"] == r["label"] and o["floor"] == r["floor"]
                           and o["face"] == r["face"])
            a, b = opening["u"]
            z0, z1 = opening["z"]
            u0, u1 = r["u"]
            zz0, zz1 = r["z"]
            if u0 < a - 1e-9 or u1 > b + 1e-9 or zz0 < z0 - 1e-9 or zz1 > z1 + 1e-9:
                fail("joinery_outside_opening", f"{r['group']} / {opening['label']}")
            if r["s"][0] < -.18 - 1e-9 or r["s"][1] > -.10 + 1e-9:
                fail("joinery_projection", f"{r['group']}")
            continue
        for opening in OPENINGS:
            if opening["face"] != r["face"]:
                continue
            a, b = opening["u"]
            z0, z1 = opening["z"]
            if r["kind"] in ("window_surround", "door_trim", "plinth", "render",
                             "stringcourse", "pilaster_applied", "corner_board",
                             "cornice", "sign_panel", "plaque", "blind_backing", "blind_fin"):
                u0, u1 = r["u"]
                zz0, zz1 = r["z"]
                if min(u1, b) - max(u0, a) > 1e-7 and min(zz1, z1) - max(zz0, z0) > 1e-7:
                    fail("applied_trim_inside_opening", f"{r['group']} / {opening['label']}")

    # Rear stair keep-clear zone: zero applied geometry in u 14.35..19.70, z 0..6.22.
    for r in records:
        if r["face"] != "rear":
            continue
        u0, u1 = r["u"]
        z0, z1 = r["z"]
        if min(u1, 19.70) - max(u0, 14.35) > 1e-7 and min(z1, ROOF_UNDERSIDE) - max(z0, 0.0) > 1e-7:
            fail("rear_keep_clear_not_empty", r["group"])

    # E1 opening and interior swing clearance zone untouched by facade geometry.
    e1 = OPENINGS_BY_LABEL["E1"]
    e1a, e1b = E1_SPAN
    for r in records:
        low, high = r["box"]["low"], r["box"]["high"]
        if r["face"] == "rear":
            u0, u1 = r["u"]
            z0, z1 = r["z"]
            if min(u1, e1b) - max(u0, e1a) > 1e-7 and min(z1, e1["z"][1]) - max(z0, e1["z"][0]) > 1e-7:
                fail("E1_untouched", r["group"])
        # Interior clearance zone x14.40..15.61, y14.30..15.50, z3.2..5.4.
        x0, y0, zz0 = low
        x1, y1, zz1 = high
        if min(x1, 15.61) - max(x0, 14.40) > 1e-7 and min(y1, 15.50) - max(y0, 14.30) > 1e-7 \
                and min(zz1, 5.40) - max(zz0, 3.20) > 1e-7:
            fail("E1_clearance_zone_not_empty", r["group"])

    # D0 fixed frame (r2 assumption) and complete sliding-leaf sweeps vs facade.
    fixed_frame = [
        ((13.90, -0.172, 2.45), (17.10, -0.10, 2.57)),   # header s0..0.072 z2.45..2.57
        ((13.90, -0.172, 0.0), (13.955, -0.10, 2.45)),   # left jamb
        ((17.045, -0.172, 0.0), (17.10, -0.10, 2.45)),   # right jamb
    ]
    d0_sweeps = [
        ((12.26, -0.189, 0.0), (15.50, -0.174, 2.45)),   # left leaf closed..open sweep
        ((15.50, -0.189, 0.0), (18.74, -0.174, 2.45)),   # right leaf closed..open sweep
    ]
    for frame in fixed_frame:
        for r in records:
            lo, hi = r["box"]["low"], r["box"]["high"]
            if all(min(frame[1][i], hi[i]) - max(frame[0][i], lo[i]) > 1e-7 for i in range(3)):
                fail("D0_fixed_frame_overlaps_facade", r["group"])
    for sweep in d0_sweeps:
        for frame in fixed_frame:
            if all(min(sweep[1][i], frame[1][i]) - max(sweep[0][i], frame[0][i]) > 1e-7
                   for i in range(3)):
                fail("D0_leaf_sweep_hits_fixed_frame", "sweep/frame")
        for r in records:
            lo, hi = r["box"]["low"], r["box"]["high"]
            if all(min(sweep[1][i], hi[i]) - max(sweep[0][i], lo[i]) > 1e-7 for i in range(3)):
                fail("D0_leaf_sweep_hits_facade", r["group"])

    # Frozen opening counts.
    win = sum(1 for o in OPENINGS if o["kind"] in ("window", "window_high"))
    doors = sum(1 for o in OPENINGS if o["kind"] == "door")
    if win != 32 or doors != 3:
        fail("opening_counts", f"windows={win} doors={doors}")

    # Every window has 4 surround + joinery group.
    surround_groups = {r["group"] for r in records if r["kind"] == "window_surround"}
    joinery_groups = {r["group"] for r in records if r["kind"] == "window_joinery"}
    if len(surround_groups) != win or len(joinery_groups) != win:
        fail("window_groups", f"surround={len(surround_groups)} joinery={len(joinery_groups)}")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "records_total": len(records),
        "max_projection_m": max((r["projection"] for r in records), default=0.0),
        "max_applied_z_m": max((r["z"][1] for r in records), default=0.0),
        "records": records,
    }
    building.facade_validation = report
    return report
