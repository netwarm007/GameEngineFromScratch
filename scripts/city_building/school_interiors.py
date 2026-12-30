"""Stage-4 school furnishings and modeled S-01 sign lettering."""

from .geometry import Box
from .school_data import ROOMS, WALL
from .school_facade import school_faces


FLOOR_FINISH_TOP_OFFSET = .004


GLYPHS = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
}


class SchoolInteriors:
    def __init__(self, building):
        self.building = building
        self.boxes = []
        self.inventory = []
        self.support_groups = []
        self.group_counts = {}

    def support_group(self, room, kind, mode="floor_chain", wall_face=None):
        key = (room, kind)
        index = self.group_counts.get(key, 0)
        self.group_counts[key] = index + 1
        group_id = f"{room}:{kind}:{index:02d}"
        group = {
            "id": group_id, "room": room, "kind": kind,
            "support_mode": mode,
        }
        if wall_face:
            group["wall_face"] = wall_face
        self.support_groups.append(group)
        return group_id

    def box(self, chunk, low, high, material, room, kind, group, role):
        item = Box(tuple(low), tuple(high), material)
        self.building.chunks[chunk].append(item)
        self.boxes.append(item)
        self.inventory.append({
            "room": room, "kind": kind, "material": material,
            "bounds": [list(item.low), list(item.high)],
            "support_group": group, "support_role": role,
        })
        return item

    def desk(self, chunk, room, x, y, z, width=1.0, depth=.56):
        group = self.support_group(room, "desk")
        self.box(chunk, (x - width / 2, y - depth / 2, z + .68),
                 (x + width / 2, y + depth / 2, z + .73),
                 "school_wood", room, "desk_top", group, "surface")
        for dx in (-1, 1):
            for dy in (-1, 1):
                self.box(chunk, (x + dx * (width / 2 - .06) - .035,
                                 y + dy * (depth / 2 - .06) - .035,
                                 z + FLOOR_FINISH_TOP_OFFSET),
                         (x + dx * (width / 2 - .06) + .035,
                          y + dy * (depth / 2 - .06) + .035, z + .68),
                         "school_furniture", room, "desk_leg",
                         group, "floor_support")

    def chair(self, chunk, room, x, y, z):
        group = self.support_group(room, "chair")
        self.box(chunk, (x - .21, y - .21, z + .43), (x + .21, y + .21, z + .48),
                 "school_wood", room, "chair_seat", group, "seat")
        for dx in (-1, 1):
            for dy in (-1, 1):
                self.box(chunk, (x + dx * .16 - .025, y + dy * .16 - .025,
                                 z + FLOOR_FINISH_TOP_OFFSET),
                         (x + dx * .16 + .025, y + dy * .16 + .025, z + .43),
                         "school_furniture", room, "chair_leg",
                         group, "floor_support")
        self.box(chunk, (x - .21, y + .16, z + .48), (x + .21, y + .21, z + .90),
                 "school_furniture", room, "chair_back", group, "backrest")

    def table(self, chunk, room, x, y, z, width=1.4, depth=.8):
        group = self.support_group(room, "table")
        self.box(chunk, (x - width / 2, y - depth / 2, z + .70),
                 (x + width / 2, y + depth / 2, z + .76),
                 "school_wood", room, "table_top", group, "surface")
        for dx in (-1, 1):
            for dy in (-1, 1):
                self.box(chunk, (x + dx * (width / 2 - .07) - .035,
                                 y + dy * (depth / 2 - .07) - .035,
                                 z + FLOOR_FINISH_TOP_OFFSET),
                         (x + dx * (width / 2 - .07) + .035,
                          y + dy * (depth / 2 - .07) + .035, z + .70),
                         "school_furniture", room, "table_leg",
                         group, "floor_support")

    def classroom(self, room):
        rid = room["id"]
        floor = room["floor"]
        x0, y0, x1, y1 = room["xy"]
        z = floor * 3.2
        xs = (x0 + 1.2, x0 + 3.1, x1 - 3.0, x1 - 1.2)
        ys = (y0 + 1.75, y0 + 3.8)
        for y in ys:
            for x in xs:
                self.desk(f"floor{floor}", rid, x, y, z)
                self.chair(f"floor{floor}", rid, x, y + .62, z)
        board = self.support_group(rid, "teaching_board", mode="wall_mount",
                                   wall_face="room_min_x")
        wall_face_x = x0 + WALL / 2
        self.box(f"floor{floor}", (wall_face_x, (y0 + y1) / 2 - 1.05, z + 1.05),
                 (wall_face_x + .04, (y0 + y1) / 2 + 1.05, z + 2.15),
                 "school_board", rid, "teaching_board", board, "wall_mounted")

    def office(self, room, x, y):
        rid, floor = room["id"], room["floor"]
        z = floor * 3.2
        self.table(f"floor{floor}", rid, x, y, z, width=1.5, depth=.75)
        self.chair(f"floor{floor}", rid, x, y + .68, z)

    def washroom(self, room):
        rid, floor = room["id"], room["floor"]
        z = floor * 3.2
        chunk = f"floor{floor}"
        for x in (.85, 2.25):
            partition = self.support_group(rid, "cubicle_partition")
            self.box(chunk, (x - .45, 1.0, z + FLOOR_FINISH_TOP_OFFSET),
                     (x + .45, 1.08, z + 1.35),
                     "school_furniture", rid, "cubicle_partition",
                     partition, "floor_contact")
            fixture = self.support_group(rid, "washroom_fixture")
            self.box(chunk, (x - .15, 1.45, z + FLOOR_FINISH_TOP_OFFSET),
                     (x + .15, 1.75, z + .42),
                     "school_tile", rid, "fixture_support", fixture, "floor_support")
            self.box(chunk, (x - .32, 1.28, z + .42), (x + .32, 1.95, z + .47),
                     "school_tile", rid, "fixture_block", fixture, "fixture_base")
            self.box(chunk, (x - .32, 1.28, z + .47), (x + .32, 1.95, z + .78),
                     "school_tile", rid, "fixture_block", fixture, "fixture_body")

        basin_counter = self.support_group(rid, "basin_counter")
        self.box(chunk, (2.75, 4.35, z + .70), (4.0, 4.95, z + .76),
                 "school_tile", rid, "basin_counter", basin_counter, "surface")
        for x in (2.83, 3.92):
            for y in (4.43, 4.87):
                self.box(chunk, (x - .04, y - .04, z + FLOOR_FINISH_TOP_OFFSET),
                         (x + .04, y + .04, z + .70),
                         "school_furniture", rid, "basin_counter_leg",
                         basin_counter, "floor_support")
        for x in (3.05, 3.65):
            self.box(chunk, (x - .12, 4.52, z + .76), (x + .12, 4.78, z + .90),
                     "school_furniture", rid, "basin", basin_counter, "supported_fixture")

    def library(self, room):
        rid, floor = room["id"], room["floor"]
        z = floor * 3.2
        chunk = f"floor{floor}"
        for x in (19.2, 23.0, 26.8):
            bookcase = self.support_group(rid, "bookcase")
            self.box(chunk, (x - .20, 9.65, z + FLOOR_FINISH_TOP_OFFSET),
                     (x - .16, 13.65, z + 1.85),
                     "school_wood", rid, "bookcase_side",
                     bookcase, "floor_support")
            self.box(chunk, (x + .16, 9.65, z + FLOOR_FINISH_TOP_OFFSET),
                     (x + .20, 13.65, z + 1.85),
                     "school_wood", rid, "bookcase_side",
                     bookcase, "floor_support")
            for level in (.18, .62, 1.06, 1.50, 1.82):
                self.box(chunk, (x - .16, 9.65, z + level - .025),
                         (x + .16, 13.65, z + level + .025),
                         "school_wood", rid, "bookcase_shelf", bookcase, "shelf")
        for x, y in ((21.2, 11.2), (25.2, 11.2), (21.2, 13.3), (25.2, 13.3)):
            self.table(chunk, rid, x, y, z, width=1.35, depth=.72)
            self.chair(chunk, rid, x, y + .62, z)

    def assembly_hall(self, room):
        rid, floor = room["id"], room["floor"]
        z = floor * 3.2
        chunk = f"floor{floor}"
        for row, y in enumerate((10.6, 11.75, 12.9)):
            for column, x in enumerate((18.1, 20.1, 22.1)):
                bench = self.support_group(rid, "hall_bench")
                self.box(chunk, (x - .26, y - .25, z + .43),
                         (x + .26, y + .25, z + .48),
                         "school_wood", rid, "hall_bench_seat", bench, "seat")
                self.box(chunk, (x - .26, y + .20, z + .48),
                         (x + .26, y + .25, z + .90),
                         "school_furniture", rid, "hall_bench_back", bench, "backrest")
                for dx in (-1, 1):
                    for dy in (-1, 1):
                        self.box(chunk, (x + dx * .20 - .03, y + dy * .19 - .03,
                                         z + FLOOR_FINISH_TOP_OFFSET),
                                 (x + dx * .20 + .03, y + dy * .19 + .03, z + .43),
                                 "school_furniture", rid, "hall_bench_leg",
                                 bench, "floor_support")

    def signage(self):
        panels = (
            ("SIGN01", "front", (13.70, 17.30, 3.24, 3.68), "COMMUNITY SCHOOL", .22),
            ("SIGN04", "rear", (24.40, 26.00, 2.61, 2.87), "ACTIVITY COURT", .14),
        )
        records = []
        faces = school_faces(self.building)
        for name, face_id, bounds, text, height in panels:
            u0, u1, z0, z1 = bounds
            cell_z = height / 7
            cell_u = cell_z * .88
            gap = cell_z * .18
            char_advance = 5 * cell_u + gap
            total = len(text) * char_advance - gap
            cursor = (u0 + u1 - total) / 2
            baseline = (z0 + z1 - height) / 2
            count = 0
            for character in text:
                pattern = GLYPHS.get(character)
                if pattern:
                    for row, bits in enumerate(pattern):
                        for column, bit in enumerate(bits):
                            if bit != "1":
                                continue
                            lo_u = cursor + column * cell_u
                            if face_id == "rear":
                                lo_u = u0 + u1 - lo_u - cell_u * .82
                            lo_z = baseline + (6 - row) * cell_z
                            box = faces[face_id].box(lo_u, lo_u + cell_u * .82,
                                                     lo_z, lo_z + cell_z * .82,
                                                     .041, .055, "school_sign_text")
                            self.building.chunks["shell"].append(box)
                            count += 1
                cursor += char_advance
            records.append({
                "id": name, "text": text, "letter_height_m": height,
                "glyph_boxes": count, "max_projection_m": .055,
                "face": face_id, "panel_bounds": list(bounds),
            })
        return records

    def build(self):
        for room in ROOMS:
            use = room["use"]
            if use == "school_classroom":
                self.classroom(room)
            elif use == "school_toilets":
                self.washroom(room)
            elif use == "school_library":
                self.library(room)
            elif use == "school_hall":
                self.assembly_hall(room)
            elif use == "school_admin":
                self.office(room, 19.55, 4.25)
            elif use == "school_staff":
                self.office(room, 19.75, 2.7)
            elif use == "school_quiet_study":
                self.table(f"floor{room['floor']}", room["id"], 15.5, 2.7,
                           room["floor"] * 3.2, width=2.2, depth=1.0)

        rid = "school_lobby_f0"
        counter = self.support_group(rid, "reception_counter")
        self.box("floor0", (13.35, 3.0, .70), (14.95, 3.72, .76),
                 "school_wood", rid, "reception_counter", counter, "surface")
        for x0, x1 in ((13.42, 13.52), (14.78, 14.88)):
            self.box("floor0", (x0, 3.08, FLOOR_FINISH_TOP_OFFSET),
                     (x1, 3.64, .70), "school_wood", rid,
                     "reception_counter_support", counter, "floor_support")
        self.box("floor0", (13.42, 3.08, .76), (14.88, 3.65, 1.02),
                 "school_furniture", rid, "reception_front",
                 counter, "supported_front")
        bench = self.support_group(rid, "lobby_bench")
        self.box("floor0", (16.0, 4.45, .43), (17.5, 4.85, .48),
                 "school_wood", rid, "lobby_bench", bench, "seat")
        self.box("floor0", (16.0, 4.8, .48), (17.5, 4.85, .90),
                 "school_furniture", rid, "lobby_bench_back", bench, "backrest")
        for x in (16.08, 17.42):
            for y in (4.51, 4.79):
                self.box("floor0", (x - .035, y - .035, FLOOR_FINISH_TOP_OFFSET),
                         (x + .035, y + .035, .43),
                         "school_wood", rid, "lobby_bench_leg",
                         bench, "floor_support")
        return {
            "status": "stage4_interior_and_furniture_modeled",
            "boxes": len(self.boxes),
            "inventory": self.inventory,
            "support_groups": self.support_groups,
            "signage": self.signage(),
            "limitations": [
                "Furniture and sanitary fixtures are schematic render/collision proxies, not a detailed equipment, plumbing, accessibility or code design.",
                "No beams, structural engineering, fire protection, egress or accessibility compliance is claimed.",
            ],
        }


def apply_school_stage4(building):
    """Add stage-4 furniture and letters without changing frozen facade records."""
    builder = SchoolInteriors(building)
    report = builder.build()
    building.school_interior_boxes = list(builder.boxes)
    building.stage4_report = report
    return report
