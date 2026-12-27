"""School (K-42 Stage 1 v1.1 + approved erratum STAIR-FREEZE-01-A) structure tables.

Not identical to v1.1 text; see docs/architecture/procedural-city-building.md.

All values are metres in building-local coordinates: x=0 left to 30.0 right,
y=0 street/front to 15.6 rear, z up with F0 finished floor at z=0.
"""

WIDTH = 30.0
DEPTH = 15.6
STOREY_HEIGHT = 3.2
SLAB = 0.28
WALL = 0.20
ROOF_TOP = 6.50
ROOF_UNDERSIDE = 6.22
CORE_FRONT = 6.5
CORRIDOR_REAR = 8.9

ENTRY_SPAN = (13.90, 17.10)
ENTRY_HEIGHT = 2.45
E1_SPAN = (14.505, 15.505)
H0_SPAN = (24.0, 26.4)
L0_CLEAR = (13.16, 17.90)
STAIR_VOID = (1.5, 8.0, 3.3, 13.6)
CORE_BAND = (0.0, 6.5, 4.5, 15.6)
CORRIDOR_BAND = (4.5, 6.5, 30.0, 8.9)
REAR_PARALLEL = (14.35, 15.60, 19.70)
REAR_PAD = (14.35, 15.60, 19.70, 18.70, -0.20, 0.0)
E1_CLEARANCE_ZONE = (14.40, 14.30, 15.61, 15.50)
H0_CLEARANCE_ZONE = (23.90, 14.30, 26.50, 15.50)
# Full 3D hall-side H0 inward-swing clearance zone (stage 4 furniture/collision must keep clear).
H0_SWING_CLEARANCE_ZONE = (23.90, 14.30, 26.50, 15.50, 0.0, 2.45)
# K-42 Stage 1 v1.1 prototype structure plus parent-approved erratum
# STAIR-FREEZE-01-A (2026-12-26).  This is NOT identical to v1.1 text:
# steps/void stay x=1.50..3.30, screen wall axis moves x=1.50 -> x=1.40
# (solid x=1.30..1.50), east handrail moves x=3.215..3.265 -> x=3.30..3.35.
# See docs/architecture/procedural-city-building.md and SchoolBuilding._stair_freeze_audit().
SCHOOL_STRUCTURE_VERSION = "v1.1+ERRATA-STAIR-01-A"
STAGE2_DECISION = dict(
    path="build/k42-school/concept-art-20261226/owner-stage2-decision.md",
    sha256="bd4af6e23c5821d3dc599bd6741b699fb276449d32a2f0b3ef3b2c452e087dac",
    reviewer="aa78bd10-86ca-4b0c-b6b2-ccd8e2d0409c",
    date="2026-12-26",
    scope=("APPROVE exterior concept direction only (chalk-white walls, school-blue "
           "doors/windows, warm-beige trim, rear escape stair); not final product, "
           "structural or visual acceptance."),
)
FROZEN_STRUCTURE_BRIEF = dict(
    version="v1.1",
    path=(r"C:\Users\wenli\.copilot\session-state\081a1c3d-6296-40b7-b388-74832be5f433"
          r"\files\05-school-structure-brief.md"),
    sha256="58ad925a216605aa4715cec07a704cf3e0d206d563c9bb2682d612da629b6e51",
)
FROZEN_FACADE_SPEC = dict(
    id="S-01 Chalk Court r2",
    path=(r"C:\Users\wenli\.copilot\session-state\3276ad66-528c-444e-85d1-9a44338bdec8"
          r"\files\06-school-facade-spec.json"),
    sha256="6dddc205304d04d9e300fb1c13c8ffd31abf34d21c2bb5897142aaa473c1fea8",
)
STAIR_NET_WIDTH = 1.80
STAIR_STEP_X = (1.50, 3.30)
STAIR_SCREEN_AXIS_X = 1.40
STAIR_SCREEN_THICKNESS = 0.20
STAIR_WALL_SOLID_X = (1.30, 1.50)
STAIR_HANDRAIL_REF_X = (3.30, 3.35)
STAIR_HANDRAIL_V1_1_X = (3.215, 3.265)
STAIR_HANDRAIL_CENTER_X = 3.325
STAIR_POST_V1_1_X = (3.222, 3.258)
COLUMN_SECTION = 0.32
COLUMN_X = (4.5, 13.0, 21.5)
COLUMN_Y = (6.5, 8.9)


def _opening(label, face, floor, kind, u, rel_z, room):
    abs_z = (rel_z[0] + floor * STOREY_HEIGHT, rel_z[1] + floor * STOREY_HEIGHT)
    return dict(label=label, face=face, floor=floor, kind=kind,
                type=("WH" if kind == "window_high" else "W" if kind == "window" else "door"),
                u=tuple(u), rel_z=tuple(rel_z), z=abs_z, room=room)


# Exact frozen external opening order from the structure brief §8.1.
OPENINGS = (
    # front wall y=0, F0
    _opening("FP-HL1", "front", 0, "window_high", (1.20, 3.00), (1.40, 2.40), "school_toilets_f0"),
    _opening("FP-C1a", "front", 0, "window", (5.50, 7.90), (0.80, 2.40), "school_classroom_c1"),
    _opening("FP-C1b", "front", 0, "window", (9.60, 12.00), (0.80, 2.40), "school_classroom_c1"),
    _opening("D0", "front", 0, "door", ENTRY_SPAN, (0.0, ENTRY_HEIGHT), "school_lobby_f0"),
    _opening("FP-A1", "front", 0, "window", (18.85, 20.65), (0.80, 2.40), "school_admin_f0"),
    _opening("FP-C2a", "front", 0, "window", (22.60, 25.00), (0.80, 2.40), "school_classroom_c2"),
    _opening("FP-C2b", "front", 0, "window", (26.60, 29.00), (0.80, 2.40), "school_classroom_c2"),
    # front wall F1
    _opening("FP-HL1u", "front", 1, "window_high", (1.20, 3.00), (1.40, 2.40), "school_toilets_f1"),
    _opening("FP-C4a", "front", 1, "window", (5.50, 7.90), (0.80, 2.40), "school_classroom_c4"),
    _opening("FP-C4b", "front", 1, "window", (9.60, 12.00), (0.80, 2.40), "school_classroom_c4"),
    _opening("FP-Q1", "front", 1, "window", (14.30, 16.70), (0.80, 2.40), "school_quiet_f1"),
    _opening("FP-S1", "front", 1, "window", (18.85, 20.65), (0.80, 2.40), "school_staff_f1"),
    _opening("FP-C5a", "front", 1, "window", (22.60, 25.00), (0.80, 2.40), "school_classroom_c5"),
    _opening("FP-C5b", "front", 1, "window", (26.60, 29.00), (0.80, 2.40), "school_classroom_c5"),
    # left wall x=0
    _opening("LP-HL2", "left", 0, "window_high", (2.10, 3.90), (1.40, 2.40), "school_toilets_f0"),
    _opening("LP-HL2u", "left", 1, "window_high", (2.10, 3.90), (1.40, 2.40), "school_toilets_f1"),
    # right wall x=30
    _opening("RP-C2c", "right", 0, "window", (2.00, 4.40), (0.80, 2.40), "school_classroom_c2"),
    _opening("RP-C5c", "right", 1, "window", (2.00, 4.40), (0.80, 2.40), "school_classroom_c5"),
    _opening("RP-HaR", "right", 0, "window", (10.40, 12.40), (0.80, 2.40), "school_hall_f0"),
    _opening("RP-HbR", "right", 0, "window", (13.00, 15.00), (0.80, 2.40), "school_hall_f0"),
    _opening("RP-LaR", "right", 1, "window", (10.40, 12.40), (0.80, 2.40), "school_library_f1"),
    _opening("RP-LbR", "right", 1, "window", (13.00, 15.00), (0.80, 2.40), "school_library_f1"),
    # rear wall y=15.6
    _opening("RP-SW0", "rear", 0, "window_high", (1.35, 3.15), (1.40, 2.40), "school_core_f0"),
    _opening("RP-C3a", "rear", 0, "window", (5.50, 7.90), (0.80, 2.40), "school_classroom_c3"),
    _opening("RP-C3b", "rear", 0, "window", (9.60, 12.00), (0.80, 2.40), "school_classroom_c3"),
    _opening("RP-Ha", "rear", 0, "window", (20.40, 22.80), (0.80, 2.40), "school_hall_f0"),
    _opening("H0", "rear", 0, "door", H0_SPAN, (0.0, 2.45), "school_hall_f0"),
    _opening("RP-Hb", "rear", 0, "window", (27.20, 29.00), (0.80, 2.40), "school_hall_f0"),
    _opening("RP-SW1", "rear", 1, "window_high", (1.35, 3.15), (1.40, 2.40), "school_core_f1"),
    _opening("RP-C6a", "rear", 1, "window", (5.50, 7.90), (0.80, 2.40), "school_classroom_c6"),
    _opening("RP-C6b", "rear", 1, "window", (9.60, 12.00), (0.80, 2.40), "school_classroom_c6"),
    _opening("E1", "rear", 1, "door", E1_SPAN, (0.0, 2.20), "school_library_f1"),
    _opening("RP-La", "rear", 1, "window", (20.40, 22.80), (0.80, 2.40), "school_library_f1"),
    _opening("RP-Lb", "rear", 1, "window", (24.00, 26.40), (0.80, 2.40), "school_library_f1"),
    _opening("RP-Lc", "rear", 1, "window", (27.00, 29.00), (0.80, 2.40), "school_library_f1"),
)

OPENINGS_BY_LABEL = {o["label"]: o for o in OPENINGS}

# Interior doors (frozen 1.30 x 2.20 swing doors) and static openings.
INTERIOR_DOORS = (
    dict(id="T0", floor=0, face="x", line=6.5, span=(1.35, 2.65), swing=-1,
         connects=("school_toilets_f0", "school_core_f0")),
    dict(id="C1-0", floor=0, face="x", line=6.5, span=(8.10, 9.40), swing=-1,
         connects=("school_classroom_c1", "school_corridor_f0")),
    dict(id="A0", floor=0, face="y", line=18.0, span=(2.35, 3.65), swing=-1,
         connects=("school_lobby_f0", "school_admin_f0")),
    dict(id="C2-0", floor=0, face="x", line=6.5, span=(25.10, 26.40), swing=-1,
         connects=("school_classroom_c2", "school_corridor_f0")),
    dict(id="C3-0", floor=0, face="x", line=8.9, span=(8.10, 9.40), swing=1,
         connects=("school_classroom_c3", "school_corridor_f0")),
    dict(id="T1", floor=1, face="x", line=6.5, span=(1.35, 2.65), swing=-1,
         connects=("school_toilets_f1", "school_core_f1")),
    dict(id="C4-1", floor=1, face="x", line=6.5, span=(8.10, 9.40), swing=-1,
         connects=("school_classroom_c4", "school_corridor_f1")),
    dict(id="Q1", floor=1, face="x", line=6.5, span=(14.85, 16.15), swing=-1,
         connects=("school_quiet_f1", "school_corridor_f1")),
    dict(id="S1", floor=1, face="x", line=6.5, span=(19.10, 20.40), swing=-1,
         connects=("school_staff_f1", "school_corridor_f1")),
    dict(id="C5-1", floor=1, face="x", line=6.5, span=(25.10, 26.40), swing=-1,
         connects=("school_classroom_c5", "school_corridor_f1")),
    dict(id="C6-1", floor=1, face="x", line=8.9, span=(8.10, 9.40), swing=1,
         connects=("school_classroom_c6", "school_corridor_f1")),
)
INTERIOR_DOOR_SIZE = (1.30, 2.20)

STATIC_OPENINGS = (
    dict(id="P-hall", floor=0, face="x", line=8.9, span=(15.80, 18.20),
         low=0.0, high=2.40, connects=("school_hall_f0", "school_corridor_f0")),
    dict(id="P-lib", floor=1, face="x", line=8.9, span=(15.80, 18.20),
         low=0.0, high=2.40, connects=("school_library_f1", "school_corridor_f1")),
)


def _room(rid, use, floor, xy, connects):
    return dict(id=rid, use=use, floor=floor, xy=tuple(xy), connects=connects)


ROOMS = (
    # F0
    _room("school_toilets_f0", "school_toilets", 0, (0, 0, 4.5, 6.5), "school_core_f0"),
    _room("school_classroom_c1", "school_classroom", 0, (4.5, 0, 13.0, 6.5), "school_corridor_f0"),
    _room("school_lobby_f0", "school_lobby", 0, (13.0, 0, 18.0, 6.5), "street/school_corridor_f0"),
    _room("school_admin_f0", "school_admin", 0, (18.0, 0, 21.5, 6.5), "school_lobby_f0"),
    _room("school_classroom_c2", "school_classroom", 0, (21.5, 0, 30.0, 6.5), "school_corridor_f0"),
    _room("school_classroom_c3", "school_classroom", 0, (4.5, 8.9, 13.0, 15.6), "school_corridor_f0"),
    _room("school_hall_f0", "school_hall", 0, (13.0, 8.9, 30.0, 15.6), "school_corridor_f0"),
    _room("school_core_f0", "school_core", 0, CORE_BAND, "school_corridor_f0/stair0"),
    _room("school_corridor_f0", "school_corridor", 0, CORRIDOR_BAND, "school_lobby_f0"),
    # F1
    _room("school_toilets_f1", "school_toilets", 1, (0, 0, 4.5, 6.5), "school_core_f1"),
    _room("school_classroom_c4", "school_classroom", 1, (4.5, 0, 13.0, 6.5), "school_corridor_f1"),
    _room("school_quiet_f1", "school_quiet_study", 1, (13.0, 0, 18.0, 6.5), "school_corridor_f1"),
    _room("school_staff_f1", "school_staff", 1, (18.0, 0, 21.5, 6.5), "school_corridor_f1"),
    _room("school_classroom_c5", "school_classroom", 1, (21.5, 0, 30.0, 6.5), "school_corridor_f1"),
    _room("school_classroom_c6", "school_classroom", 1, (4.5, 8.9, 13.0, 15.6), "school_corridor_f1"),
    _room("school_library_f1", "school_library", 1, (13.0, 8.9, 30.0, 15.6), "school_corridor_f1"),
    _room("school_core_f1", "school_core", 1, CORE_BAND, "school_corridor_f1/stair0"),
    _room("school_corridor_f1", "school_corridor", 1, CORRIDOR_BAND, "stair0"),
)

# Blind relief panels on the left elevation.
BLIND_PANELS = (
    dict(label="blind_panel_0", centre=6.75, width=2.40, z=(4.00, 5.55), fins=10, pitch=0.24),
    dict(label="blind_panel_1", centre=11.25, width=2.40, z=(4.00, 5.55), fins=10, pitch=0.24),
)

FACADE_PALETTE = {
    "sch_render": {"hex": "#EDEAE2", "material": "infill", "max_projection": 0.02,
                   "finish": "chalk-white fine-float mineral render (placeholder)"},
    "sch_plinth": {"hex": "#4A4E54", "material": "stone", "max_projection": 0.05,
                   "finish": "graphite honed slate/stone plinth (placeholder)"},
    "sch_stone": {"hex": "#D8CBAE", "material": "baseboard", "max_projection": 0.083,
                  "finish": "buff cast stone / mineral composite trim (placeholder; D0 head plate 0.072-0.083 over fixed header)"},
    "sch_cornice": {"hex": "#2F4F6B", "material": "metal", "max_projection": 0.09,
                    "finish": "deep slate-blue coated metal cornice (placeholder)"},
    "sch_blue": {"hex": "#2C6591", "material": "shop_joinery", "max_projection": 0.0,
                 "finish": "school-blue painted/anodised steel-aluminium frame and cosmetic door finish (placeholder)"},
    "sch_panel": {"hex": "#25455E", "material": "shop_sign", "max_projection": 0.025,
                  "finish": "deep blue-grey painted relief backing panel (placeholder)"},
    "sch_timber": {"hex": "#C39A63", "material": "timber", "max_projection": 0.045,
                   "finish": "maple/oak-toned composite battens, 0.02 m proud of panel (placeholder)"},
    "sch_sign_panel": {"hex": "#21405A", "material": "shop_sign", "max_projection": 0.04,
                       "finish": "deep blue coated sign panel (placeholder)"},
    "sch_sign_text": {"hex": "#F4EFE4", "material": "baseboard", "max_projection": 0.055,
                      "finish": "cream applied lettering/enamel (placeholder; glyphs not modeled)"},
    "sch_plaque": {"hex": "#2A465E", "material": "metal", "max_projection": 0.073,
                   "finish": "dark blue engraved thin plate, 0.003 m applied on 0.07 m pilaster (placeholder; clears sliding leaf by 0.001 m)"},
}

# School-only output colors. Generic material identifiers remain unchanged so
# the frozen S-01 facade records continue to match their approved source.
SCHOOL_MATERIAL_COLORS = {
    "infill": (0.929412, 0.917647, 0.886275),
    "stone": (0.290196, 0.305882, 0.329412),
    "baseboard": (0.847059, 0.796078, 0.682353),
    "metal": (0.184314, 0.309804, 0.419608),
    "shop_joinery": (0.172549, 0.396078, 0.568627),
    "shop_sign": (0.129412, 0.250980, 0.352941),
    "timber": (0.764706, 0.603922, 0.388235),
    "school_furniture": (0.478431, 0.564706, 0.627451),
    "school_floor": (0.835294, 0.815686, 0.768627),
    "school_tile": (0.780392, 0.843137, 0.850980),
    "school_wall": (0.952941, 0.941176, 0.909804),
    "school_board": (0.145098, 0.270588, 0.368627),
    "school_sign_text": (0.956863, 0.937255, 0.894118),
    "school_wood": (0.764706, 0.603922, 0.388235),
}
