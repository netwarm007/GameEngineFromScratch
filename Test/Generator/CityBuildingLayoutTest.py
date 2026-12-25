import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from city_building import generate_building
from city_building.metadata import building_metadata
from city_building.layout import CORE_ENTRY_Y, DEPTH, Building
from city_building.appearance import (BRICK_FAMILY, BRICK_RECIPES, COLORS, SURFACES,
    _apply_brick_recipe, _tint_asset_map, brick_recipe, interior_lights,
    link_shared_file, write_maps)
from city_building.geometry import Box, PolygonMesh, Revolved, fixture_spot_parts, mesh_data_for_boxes
from city_building.vegetation import LEAF_ATLAS, load_species, species_bounds
from city_building.market_stall import generate_stall
from city_building.stall_composition import compose_stalls, place_concourse_units, place_stall_row
from city_building.brick_module import BrickModule, assess_extent, review_brick_facade
from city_building.appearance import package_texture_scale, texture_repeats, texture_scale_assessment
from city_building.site_program import Space, footprint_outline, plan_site
from city_building.site_envelope import derive_envelope
from city_building.block_plan import AccessEdge, BlockBuilding, MobilityAllocation, review_block
from city_building.land_use import assess_land_use
from city_building.mobility import parking_scenario, plan_surface_row, ramp_geometry
from city_building.population_demand import city_population_target, estimate_demand
from city_building.housing_demand import estimate_households, review_housing
from city_building.housing_program import plan_dwelling
from city_building.residential_pilot import build_residential_pilot
from city_building.residential_facade import AirEdge, RoomZone, assess_floorplate, pareto_floorplates
from grand_tour_residential_constraints_study import (
    _courtyard_footprint_cells,
    _evaluate_bar,
    _evaluate_courtyard,
    _evaluate_sawtooth,
    _site_mask,
)
from city_building.elevator import MIN_LIFT_FLOORS, passenger_lift_boxes, plan_passenger_lift
from city_building.housing_typology import ACCESS_PATTERNS, UNIT_TYPES, assess_floor_mixes
from city_building.city_evolution import BuildingVersion, assess_scenario, preview_revision
from city_building.visibility import Visibility
from grand_tour_mobility_study import freight_templates, lane_frontage_connected


def _stub_brick_sources(file, size):
    """Deterministic in-memory redbricks2b source maps for family tests."""
    if "albedo" in file:
        pixels = bytearray()
        for y in range(size):
            for x in range(size):
                mortar = x % 32 < 3 or y % 16 < 2
                tone = 205 if mortar else (155 if (x // 32 + y // 16) % 2 == 0 else 92)
                pixels.extend((tone, tone * 2 // 3, tone // 2, 255))
        return bytes(pixels)
    if "normal" in file:
        pixels = bytearray()
        for y in range(size):
            for x in range(size):
                pixels.extend((126 + (x + y) % 9, 128 + y % 5, 248, 255))
        return bytes(pixels)
    if "metalness" in file:
        return bytes((0, 0, 0, 255)) * (size * size)
    if "rough" in file:
        return bytes(value for y in range(size) for x in range(size)
                     for value in (188 + (x + y) % 11, 0, 0, 255))
    return bytes(value for y in range(size) for x in range(size)
                 for value in (230 + (x + y) % 7, 0, 0, 255))


class CityBuildingLayoutTest(unittest.TestCase):
    def test_land_use_screen_requires_a_known_zone_and_keeps_policy_configurable(self):
        self.assertEqual(assess_land_use(None, "large_commercial")["decision"], "unknown")
        self.assertEqual(assess_land_use("residential", "large_commercial")["decision"], "excluded")
        self.assertEqual(assess_land_use("residential", "neighborhood_retail")["decision"],
                         "conditional")
        self.assertEqual(assess_land_use("commercial", "large_commercial")["decision"], "allowed")
        self.assertEqual(assess_land_use("mixed", "housing")["decision"], "unknown")
        policy = {"residential": {"neighborhood_retail": "excluded"}}
        self.assertEqual(assess_land_use("residential", "neighborhood_retail", policy=policy)
                         ["decision"], "excluded")
        with self.assertRaises(ValueError):
            assess_land_use("residential", "housing", policy={"residential": {"housing": "maybe"}})

    def test_parking_scenario_does_not_conflate_unknown_with_zero(self):
        self.assertEqual(parking_scenario(activity_units=7, spaces_per_unit=.5, existing_spaces=1)
                         ["shortfall"], 3)
        self.assertIsNone(parking_scenario(activity_units=7, spaces_per_unit=.5, existing_spaces=None)
                          ["shortfall"])
        self.assertIsNone(parking_scenario(activity_units=7, spaces_per_unit=None, existing_spaces=0)
                          ["target_spaces"])
        self.assertEqual(parking_scenario(activity_units=0, spaces_per_unit=1, existing_spaces=0)
                         ["shortfall"], 0)
        for bad in (True, -1, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parking_scenario(activity_units=7, spaces_per_unit=bad, existing_spaces=0)
        with self.assertRaises(ValueError):
            parking_scenario(activity_units=100, spaces_per_unit=1e308, existing_spaces=0)

    def test_surface_parking_module_respects_frontage_and_separates_aisle_from_stalls(self):
        options = dict(stall_width_m=2.5, stall_depth_m=5, aisle_width_m=6, min_aisle_length_m=5)
        plan = plan_surface_row(width_m=16, depth_m=8, entrance_side="south", **options)
        self.assertEqual(plan["spaces"], 6)
        self.assertEqual(plan["aisle"], [5, 0, 11, 8])
        for x0, y0, x1, y1 in plan["stalls"]:
            self.assertTrue(0 <= x0 < x1 <= 16 and 0 <= y0 < y1 <= 8)
            self.assertTrue(x1 <= 5 or x0 >= 11)
        self.assertEqual(plan_surface_row(width_m=4, depth_m=16, entrance_side="north",
                                          **options)["status"], "no_fit_for_this_module")
        self.assertEqual(plan_surface_row(width_m=4, depth_m=16, entrance_side="west",
                                          **options)["status"], "no_fit_for_this_module")
        self.assertEqual(plan_surface_row(width_m=8, depth_m=16, entrance_side="west",
                                          **options)["spaces"], 6)
        lot = MobilityAllocation("parking", "surface_parking",
                                 {(x, y) for x in range(4) for y in range(2)},
                                 (AccessEdge((1, 0), (0, -1), "vehicle"),))
        roads = {(1, -1), (2, -1)}
        self.assertTrue(lane_frontage_connected(plan, lot, (0, 0, 4, 2), roads))
        self.assertFalse(lane_frontage_connected(plan, lot, (0, 0, 4, 2), {(1, -1)}))
        wrong = MobilityAllocation("parking", "surface_parking", lot.cells,
                                   (AccessEdge((0, 0), (0, -1), "vehicle"),))
        self.assertFalse(lane_frontage_connected(plan, wrong, (0, 0, 4, 2), roads))

    def test_ramp_envelope_checks_slope_length_and_width_without_claiming_feasibility(self):
        options = dict(drop_m=3.2, max_slope=.16, flat_each_end_m=3, width_m=4)
        fit = ramp_geometry(available_length_m=28, available_width_m=4, **options)
        self.assertAlmostEqual(fit["minimum_length_m"], 26)
        self.assertTrue(fit["envelope_fits"])
        self.assertEqual(fit["status"], "dimension_envelope_only")
        self.assertFalse(ramp_geometry(available_length_m=25, available_width_m=4, **options)
                         ["envelope_fits"])
        self.assertFalse(ramp_geometry(available_length_m=28, available_width_m=3, **options)
                         ["envelope_fits"])
        with self.assertRaises(ValueError):
            ramp_geometry(available_length_m=28, available_width_m=4, **dict(options, max_slope=0))

    def test_mobility_reservations_need_connected_vehicle_access_and_do_not_count_as_buildings(self):
        block = {(x, y) for x in range(6) for y in range(5)}
        street = (AccessEdge((0, 1), (-1, 0), "vehicle"),
                  AccessEdge((0, 1), (-1, 0)))
        building = BlockBuilding("shop", {(4, 3)}, (AccessEdge((4, 3), (0, -1)),), (16,))
        parking = MobilityAllocation(
            "parking", "surface_parking", {(1, 2), (2, 2)},
            (AccessEdge((1, 2), (0, -1), "vehicle"),
             AccessEdge((1, 2), (0, -1))), ("vehicle", "pedestrian"))
        loading = MobilityAllocation("loading", "loading", {(5, 1)},
                                     (AccessEdge((5, 1), (-1, 0), "vehicle"),))
        roads = {(x, 1) for x in range(5)}
        result = review_block(block, (building,), cell_size=4, street_edges=street,
                              roads=roads, paths={(4, 2)}, mobility=(parking, loading))
        self.assertEqual(result["known_footprint_area_m2"], 16)
        self.assertEqual(result["mobility_reserved_area_m2"], {"surface_parking": 32, "loading": 16})
        self.assertEqual(result["unallocated_area_m2"], (30 - 5 - 1 - 1 - 3) * 16)
        disconnected = MobilityAllocation("parking", "surface_parking", {(2, 4)},
                                         (AccessEdge((2, 4), (0, -1), "vehicle"),))
        with self.assertRaisesRegex(ValueError, "no connected vehicle access"):
            review_block(block, (building,), cell_size=4, street_edges=street,
                         roads=roads, paths={(4, 2)}, mobility=(disconnected,))
        overlap = MobilityAllocation("parking", "surface_parking", {(4, 3)},
                                     (AccessEdge((4, 3), (0, -1), "vehicle"),))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            review_block(block, (building,), cell_size=4, street_edges=street,
                         roads=roads, paths={(4, 2)}, mobility=(overlap,))

    def test_commercial_and_industrial_templates_separate_freight_and_car_approaches(self):
        examples = freight_templates()
        self.assertEqual(set(examples), {"commercial", "industrial"})
        for example in examples.values():
            self.assertEqual(example["land_use"]["decision"], "allowed")
            self.assertEqual(example["status"], "unplaced_concept_not_a_real_parcel")
            self.assertFalse(set(map(tuple, example["car_road_cells"])) &
                             set(map(tuple, example["freight_road_cells"])))
            self.assertGreater(example["review"]["mobility_reserved_area_m2"]["loading"], 0)

    def test_population_growth_and_asset_evolution_are_preview_only(self):
        old = BuildingVersion("housing-a", "plot-a", 1, 8, 16, shops=1,
                              occupied_households=6, residents=12)
        new = BuildingVersion("housing-a", "plot-a", 2, 24, 48, shops=2)
        before = assess_scenario((old,), target_households=15, target_residents=30, target_shops=2)
        self.assertEqual(before["shortfall"], {"dwellings": 7, "bed_places": 14, "shops": 1})
        preview = preview_revision(old, new, vacant_relocation_dwellings=5,
                                   vacant_relocation_bed_places=20)
        self.assertFalse(preview["aggregate_relocation_sufficient"])
        self.assertEqual(preview["capacity_change"], {"dwellings": 16, "bed_places": 32, "shops": 1})
        self.assertEqual(preview["status"], "preview_only")
        self.assertEqual(old.revision, 1)
        self.assertEqual(preview_revision(old, new, vacant_relocation_dwellings=6,
                                          vacant_relocation_bed_places=12)
                         ["aggregate_relocation_sufficient"], True)
        unknown = BuildingVersion("housing-a", "plot-a", 1, 8, 16)
        self.assertIsNone(preview_revision(unknown, new, vacant_relocation_dwellings=99,
                                           vacant_relocation_bed_places=99)
                          ["aggregate_relocation_sufficient"])
        with self.assertRaises(ValueError):
            assess_scenario((old, new), target_households=0, target_residents=0, target_shops=0)
        with self.assertRaises(ValueError):
            preview_revision(old, BuildingVersion("housing-a", "plot-a", 3, 24, 48),
                             vacant_relocation_dwellings=0, vacant_relocation_bed_places=0)

    def test_residential_pilot_supplies_two_bed_places_per_dwelling_per_floor(self):
        for floors, profile, width in ((4, "masonry", 14.4), (6, "concrete", 15.6),
                                       (12, "concrete", 15.6),
                                       (24, "concrete", 15.6)):
            with self.subTest(floors=floors):
                building, beds = build_residential_pilot(floors=floors, profile=profile, width=width)
                materials = {box.material for boxes in building.chunks.values() for box in boxes}
                self.assertFalse(materials - COLORS.keys())
                self.assertFalse(materials - SURFACES.keys())
                self.assertEqual(len(building.stairs), floors - 1)
                self.assertEqual(building.passenger_lift is not None, floors >= MIN_LIFT_FLOORS)
                if building.passenger_lift:
                    self.assertTrue(building.passenger_lift["stair_required_independently"])
                    self.assertFalse(building.passenger_lift["ordinary_lift_is_fire_exit"])
                    self.assertFalse(building.passenger_lift["accessible_evacuation_lift"])
                    self.assertEqual(len(building.passenger_lift_routes), floors * 2)
                    lift = building.passenger_lift["shaft_xy_m"]
                    self.assertLess(lift[2], building.left)
                    self.assertEqual(len(passenger_lift_boxes(
                        building.passenger_lift, floors=floors,
                        floor_height_m=building.h)), 4 * floors + 6)
                    center_x = (lift[0] + lift[2]) / 2
                    center_y = (lift[1] + lift[3]) / 2
                    for floor in range(floors):
                        z = floor * building.h
                        slab = [box for box in building.chunks[f"floor{floor}"]
                                if box.low[2] <= z and box.high[2] >= z]
                        self.assertFalse(any(box.low[0] < center_x < box.high[0] and
                                             box.low[1] < center_y < box.high[1]
                                             for box in slab))
                    bypass_x = building.core_left + building.t / 2 + .35
                    self.assertLess(bypass_x, lift[0])
                self.assertEqual(len(beds), floors * 4)
                self.assertEqual(len([room for room in building.rooms if room["use"] == "bedroom"]),
                                 floors * 2)
                for bed in beds:
                    left, bottom, right, top = bed["bounds"]
                    x0, y0, x1, y1 = bed["bedroom"]
                    self.assertTrue(x0 <= left < right <= x1 and y0 <= bottom < top <= y1)
                for floor in range(floors):
                    for unit in (0, 1):
                        pair = [bed["bounds"] for bed in beds
                                if bed["floor"] == floor and bed["unit"] == unit]
                        self.assertEqual(len(pair), 2)
                        self.assertGreaterEqual(pair[1][0] - pair[0][2], .3)

    def test_passenger_lift_is_opt_in_for_six_or_more_floors_and_preserves_stairs(self):
        base = dict(floor_height_m=3.2, core_left=6.05, stair_left=8.35)
        self.assertIsNone(plan_passenger_lift(5, **base))
        for floors in (6, 12, 24):
            with self.subTest(floors=floors):
                plan = plan_passenger_lift(floors, **base)
                self.assertEqual(plan["kind"], "ordinary_passenger_lift")
                self.assertEqual(plan["floors_served"], list(range(floors)))
                self.assertFalse(plan["ordinary_lift_is_fire_exit"])
                self.assertTrue(plan["stair_required_independently"])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            plan_passenger_lift(12, floor_height_m=3.2, core_left=6.05, stair_left=8.20)

    def test_residential_unit_mix_patterns_reserve_common_area_and_reject_oversized_mix(self):
        spacious = assess_floor_mixes(400)
        self.assertEqual([item["units_per_floor"] for item in spacious["scenarios"]],
                         [1, 2, 4, 8])
        self.assertTrue(all(item["status"] == "fits_area_budget_only"
                            for item in spacious["scenarios"]))
        pilot = assess_floor_mixes(15.6 * 15.6)
        self.assertTrue(all(item["status"] == "does_not_fit_area_budget"
                            for item in pilot["scenarios"]))
        self.assertEqual(UNIT_TYPES["studio"]["net_area_range_m2"], [24.0, 29.9])
        self.assertEqual(UNIT_TYPES["two_bed_one_living"]["net_area_range_m2"], [60.0, 80.0])
        with self.assertRaises(ValueError):
            assess_floor_mixes(400, shared_core_ratio=1)
        self.assertIn("entry_hall", ACCESS_PATTERNS["single_loaded_open_gallery"]["unit_example"])
        self.assertEqual(ACCESS_PATTERNS["double_loaded_internal_corridor"]["unit_sides"], 2)
        self.assertEqual(ACCESS_PATTERNS["point_core_cluster"]["example_units_per_floor"], [4, 8])

    def test_city_population_target_keeps_density_and_household_units_distinct(self):
        target = city_population_target(residents=20_000, area_km2=9)
        self.assertAlmostEqual(target["gross_density_per_km2"], 20_000 / 9)
        self.assertEqual(target["estimated_households"], 8000)
        self.assertEqual(target["estimated_required_dwellings"], 8000)
        self.assertEqual(target["minimum_bed_places"], 20_000)
        self.assertEqual(city_population_target(residents=20_000, area_km2=20 / 3)
                         ["gross_density_per_km2"], 3000)
        with self.assertRaises(ValueError):
            city_population_target(residents=20_000, area_km2=0)

    def test_dwelling_program_places_one_bed_per_person_in_bedrooms(self):
        site = {(x, y) for x in range(3) for y in range(3)}
        for size in (1, 3, 4):
            with self.subTest(household_size=size):
                result = plan_dwelling(site, size, street_edges=((1, 0, 0, -1),))
                self.assertEqual(result["plan"]["status"], "feasible")
                self.assertEqual(result["furnishing_status"], "feasible")
                self.assertEqual(len(result["bed_places"]), size)
                self.assertIn(("entry", "bathroom"), result["connections"])
                for bed in result["bed_places"]:
                    x, y, w, h = result["plan"]["spaces"][bed["bedroom"]]
                    left, bottom, right, top = bed["bounds_m"]
                    self.assertLessEqual(x * 4, left)
                    self.assertLessEqual(right, (x + w) * 4)
                    self.assertLessEqual(y * 4, bottom)
                    self.assertLessEqual(top, (y + h) * 4)
                    for door in result["envelope"]["partitions"]:
                        if bed["bedroom"] not in door["spaces"] or door["opening"] is None:
                            continue
                        lo, hi = door["opening"]
                        line = door["line"]
                        buffer = ((lo - .25, line - .9, hi + .25, line + .9)
                                  if door["axis"] == "x"
                                  else (line - .9, lo - .25, line + .9, hi + .25))
                        self.assertTrue(right <= buffer[0] or left >= buffer[2] or
                                        top <= buffer[1] or bottom >= buffer[3])
                for a, first in enumerate(result["bed_places"]):
                    for second in result["bed_places"][a + 1:]:
                        l1, b1, r1, t1 = first["bounds_m"]
                        l2, b2, r2, t2 = second["bounds_m"]
                        self.assertTrue(r1 <= l2 or r2 <= l1 or t1 <= b2 or t2 <= b1)
        with self.assertRaises(ValueError):
            plan_dwelling(site, 5, street_edges=((1, 0, 0, -1),))

    def test_households_and_bed_places_are_distinct_requirements(self):
        self.assertEqual(estimate_households(100), 40)
        households = {1: 6, 2: 17, 3: 8, 4: 9}
        result = review_housing(households, {1: 6, 2: 17, 3: 8, 4: 9})
        self.assertEqual((result["residents"], result["households"], result["bed_places"]),
                         (100, 40, 100))
        self.assertTrue(result["fully_housed"])
        insufficient_units = review_housing({1: 2}, {2: 1})
        self.assertEqual(insufficient_units["bed_places"], 2)
        self.assertFalse(insufficient_units["fully_housed"])
        insufficient_capacity = review_housing({4: 1}, {2: 2})
        self.assertEqual(insufficient_capacity["bed_places"], 4)
        self.assertEqual(insufficient_capacity["unmatched_households_by_size"], {4: 1})

    def test_housing_uses_larger_units_when_needed_and_rejects_bad_counts(self):
        result = review_housing({1: 1, 3: 1}, {2: 1, 4: 1})
        self.assertTrue(result["fully_housed"])
        with self.assertRaises(ValueError):
            review_housing({1: -1}, {2: 1})
        with self.assertRaises(ValueError):
            review_housing({True: 1}, {2: 1})
        with self.assertRaises(ValueError):
            estimate_households(100, mean_household_size=0)

    def test_population_demand_assigns_residents_before_floor_area(self):
        inputs = dict(district_density_per_km2=1000, district_area_m2=2_000_000,
                      block_resident_share=.01, residential_area_per_person_m2=40,
                      other_counted_floor_area_m2=200, block_land_area_m2=1000)
        result = estimate_demand(**inputs)
        self.assertEqual(result["district_residents"], 2000)
        self.assertEqual(result["block_residents"], 20)
        self.assertEqual(result["residential_counted_floor_m2"], 800)
        self.assertEqual(result["illustrative_far"], 1)
        inputs["block_resident_share"] = 0
        self.assertEqual(estimate_demand(**inputs)["illustrative_far"], .2)

    def test_population_demand_rejects_invalid_scenario(self):
        inputs = dict(district_density_per_km2=1000, district_area_m2=1_000_000,
                      block_resident_share=.1, residential_area_per_person_m2=30,
                      other_counted_floor_area_m2=100, block_land_area_m2=1000)
        for key, value in (("block_resident_share", 1.1), ("district_area_m2", 0),
                           ("other_counted_floor_area_m2", float("nan")),
                           ("district_density_per_km2", True)):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    estimate_demand(**dict(inputs, **{key: value}))

    def test_block_reserves_open_space_and_connects_interior_buildings(self):
        block = {(x, y) for x in range(8) for y in range(6)}
        street = (AccessEdge((0, 2), (-1, 0), "pedestrian"),
                  AccessEdge((0, 2), (-1, 0), "vehicle"))
        first = BlockBuilding("library", {(2, 5), (3, 5)},
                              (AccessEdge((2, 5), (0, -1)),), (32, 32))
        second = BlockBuilding("shops", {(6, 4), (7, 4)},
                               (AccessEdge((6, 4), (0, -1)),), (32,))
        result = review_block(
            block, (first, second), cell_size=4, street_edges=street,
            roads={(x, 2) for x in range(8)}, paths={(2, 3), (2, 4), (6, 3)},
            green={(x, 0) for x in range(4)}, facilities={(5, 0), (6, 0)},
            max_far=.12, max_coverage=.10, min_green_fraction=.10)
        self.assertEqual(result["land_area_m2"], 768)
        self.assertEqual(result["footprint_area_m2"], 64)
        self.assertEqual(result["counted_floor_area_m2"], 96)
        self.assertEqual(result["planning_far"], .125)
        self.assertAlmostEqual(result["coverage"], 1 / 12)
        self.assertEqual(result["reserved_area_m2"],
                         {"roads": 128, "paths": 48, "green": 64, "facilities": 32,
                          "unclassified": 0})
        self.assertEqual(result["unallocated_area_m2"], 432)
        self.assertEqual(result["limits"],
                         {"max_far": False, "max_coverage": True, "min_green_fraction": False})

    def test_block_allows_direct_frontage_and_does_not_invent_unknown_floor_area(self):
        block = {(x, y) for x in range(3) for y in range(3)}
        frontage = AccessEdge((0, 1), (-1, 0))
        building = BlockBuilding("public facility", {(0, 1), (1, 1)}, (frontage,))
        result = review_block(block, (building,), cell_size=5, street_edges=(frontage,), max_far=1)
        self.assertEqual(result["footprint_area_m2"], 50)
        self.assertIsNone(result["counted_floor_area_m2"])
        self.assertIsNone(result["planning_far"])
        self.assertIsNone(result["limits"]["max_far"])

    def test_block_accepts_one_full_block_building_and_unknown_existing_land(self):
        block = {(x, y) for x in range(3) for y in range(3)}
        street = (AccessEdge((0, 1), (-1, 0)),)
        public = BlockBuilding("public facility", block, street, (225, 225))
        result = review_block(block, (public,), cell_size=5, street_edges=street)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["planning_far"], 2)
        small = BlockBuilding("public facility", {(0, 1)}, street, (25,))
        partial = review_block(block, (small,), cell_size=5, street_edges=street,
                               unclassified={(2, 2)}, max_far=1, max_coverage=.5)
        self.assertEqual(partial["known_footprint_area_m2"], 25)
        self.assertIsNone(partial["coverage"])
        self.assertIsNone(partial["planning_far"])
        self.assertIsNone(partial["limits"]["max_coverage"])

    def test_block_rejects_disconnected_routes_and_vehicle_access_over_a_path(self):
        block = {(x, y) for x in range(5) for y in range(5)}
        street = (AccessEdge((0, 1), (-1, 0)),
                  AccessEdge((0, 1), (-1, 0), "vehicle"))
        building = BlockBuilding("inner", {(2, 4)}, (AccessEdge((2, 4), (0, -1)),), (16,))
        with self.assertRaisesRegex(ValueError, "disconnected"):
            review_block(block, (building,), cell_size=4, street_edges=street,
                         roads={(0, 1), (2, 1)}, paths={(2, 2), (2, 3)})
        vehicle = BlockBuilding("inner", {(2, 4)},
                                (AccessEdge((2, 4), (0, -1), "vehicle"),), (16,),
                                required_modes=("vehicle",))
        with self.assertRaisesRegex(ValueError, "no connected vehicle access"):
            review_block(block, (vehicle,), cell_size=4, street_edges=street,
                         roads={(0, 1), (1, 1), (2, 1)}, paths={(2, 2), (2, 3)})

    def test_block_rejects_overlaps_and_invalid_density_inputs(self):
        block = {(x, y) for x in range(3) for y in range(3)}
        street = (AccessEdge((0, 1), (-1, 0)),)
        building = BlockBuilding("one", {(0, 1)}, street, (25,))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            review_block(block, (building,), cell_size=5, street_edges=street, green={(0, 1)})
        with self.assertRaisesRegex(ValueError, "max_coverage"):
            review_block(block, (building,), cell_size=5, street_edges=street, max_coverage=1.1)
        bad_area = BlockBuilding("one", {(0, 1)}, street, (float("nan"),))
        with self.assertRaisesRegex(ValueError, "counted floor areas"):
            review_block(block, (bad_area,), cell_size=5, street_edges=street)

    def test_site_first_plan_derives_different_footprints_from_program(self):
        site = {(x, y) for x in range(4) for y in range(3)} - {(3, 2)}
        street = [(x, 0, 0, -1) for x in range(4)]
        lobby = Space("lobby", (2, 2), (1, 1), 2)

        def plan(width):
            return plan_site(site, (lobby, Space("reading", (width, width), (2, 2),
                                                width * 2, exterior=True)),
                             connections=(("lobby", "reading"),), entrance="lobby",
                             street_edges=street, cell_size=2.)

        small, large = plan(2), plan(3)
        for result, area in ((small, 6), (large, 8)):
            self.assertEqual(result["status"], "feasible")
            self.assertTrue(result["search_complete"])
            self.assertEqual(result["score"][0], 0)
            self.assertEqual(len(result["footprint_cells"]), area)
            self.assertTrue(set(result["footprint_cells"]) <= site)
            self.assertEqual(sum(edge["span"][1] - edge["span"][0]
                                 for edge in footprint_outline(result)), result["score"][1] * 2)
        self.assertNotEqual(small["footprint_cells"], large["footprint_cells"])
        self.assertEqual(small, plan(2))

    def test_site_first_search_reports_constraints_and_incomplete_search_honestly(self):
        site = {(x, y) for x in range(3) for y in range(2)}
        street = [(0, 0, 0, -1)]
        spaces = (Space("entry", (1, 1), (1, 1), 1),
                  Space("room", (3, 3), (2, 2), 6))
        impossible = plan_site(site, spaces, entrance="entry", street_edges=street)
        self.assertEqual(impossible["status"], "infeasible")
        incomplete = plan_site(site, spaces, entrance="entry", street_edges=street, max_states=1)
        self.assertEqual(incomplete["status"], "unknown")
        self.assertFalse(incomplete["search_complete"])
        with self.assertRaises(ValueError):
            plan_site(site, spaces, entrance="entry", street_edges=[(0, 0, 1, 0)])
        with self.assertRaises(ValueError):
            plan_site(site, spaces, entrance="entry", street_edges=street,
                      connections=(("entry", "missing"),))

    def test_site_first_search_optimizes_target_and_reports_limited_best(self):
        site = {(x, y) for x in range(4) for y in range(2)}
        spaces = (Space("hall", (1, 4), (1, 2), 7),)
        params = dict(entrance="hall", street_edges=[(0, 0, 0, -1)])
        result = plan_site(site, spaces, **params)
        self.assertEqual(result["score"], (1, 10))
        self.assertEqual(len(result["footprint_cells"]), 6)
        self.assertTrue(result["search_complete"])
        limited = plan_site(site, spaces, max_states=2, **params)
        self.assertEqual(limited["status"], "feasible")
        self.assertFalse(limited["search_complete"])
        disconnected = {(0, 0), (2, 0)}
        separate = (Space("entry", (1, 1), (1, 1), 1),
                    Space("other", (1, 1), (1, 1), 1))
        self.assertEqual(plan_site(disconnected, separate, entrance="entry",
                                   street_edges=[(0, 0, 0, -1)])["status"], "infeasible")

    def test_site_first_outline_follows_concave_footprint_and_courtyard(self):
        footprint = [(0, 0), (1, 0), (0, 1)]
        plan = {"status": "feasible", "footprint_cells": footprint, "cell_size_m": 2.}
        outline = footprint_outline(plan)
        self.assertEqual(len(outline), 6)
        self.assertEqual(sum(end - start for edge in outline for start, end in [edge["span"]]), 16)
        self.assertIn({"axis": "x", "line": 2., "span": (2., 4.), "outward": (0, 1)}, outline)
        self.assertIn({"axis": "y", "line": 2., "span": (2., 4.), "outward": (1, 0)}, outline)
        ring = [(x, y) for x in range(3) for y in range(3) if (x, y) != (1, 1)]
        courtyard = footprint_outline({"status": "feasible", "footprint_cells": ring, "cell_size_m": 1.})
        self.assertEqual(len(courtyard), 8)
        self.assertEqual(sum(end - start for edge in courtyard for start, end in [edge["span"]]), 16)
        with self.assertRaises(ValueError):
            footprint_outline({"status": "unknown", "footprint_cells": None})

    def test_site_first_envelope_reserves_connected_doors_and_street_entry(self):
        site = {(x, y) for x in range(4) for y in range(3)} - {(3, 2)}
        street = [(x, 0, 0, -1) for x in range(4)]
        plan = plan_site(site, (Space("entry", (2, 2), (1, 1), 2),
                                Space("reading", (3, 3), (2, 2), 6)),
                         connections=(("entry", "reading"),), entrance="entry",
                         street_edges=street, cell_size=2)
        envelope = derive_envelope(plan, entrance="entry", street_edges=street,
                                   connections=(("entry", "reading"),))
        self.assertEqual(envelope["entrance"]["normal"], (0, -1))
        self.assertAlmostEqual(envelope["entrance"]["opening"][1] -
                               envelope["entrance"]["opening"][0], 1.2)
        self.assertEqual(len(envelope["partitions"]), 1)
        partition = envelope["partitions"][0]
        self.assertEqual(partition["spaces"], ("entry", "reading"))
        self.assertAlmostEqual(partition["opening"][1] - partition["opening"][0], 1.2)
        self.assertGreaterEqual(partition["opening"][0] - partition["span"][0], .3)
        self.assertGreaterEqual(partition["span"][1] - partition["opening"][1], .3)
        self.assertEqual(envelope["exterior"], footprint_outline(plan))

    def test_site_first_envelope_requires_sufficient_shared_and_street_edge(self):
        plan = {"status": "feasible", "cell_size_m": 2.,
                "spaces": {"entry": (0, 0, 2, 1), "room": (0, 1, 1, 1)},
                "footprint_cells": [(0, 0), (1, 0), (0, 1)]}
        street = [(0, 0, 0, -1), (1, 0, 0, -1)]
        with self.assertRaisesRegex(ValueError, "connected set"):
            derive_envelope(plan, entrance="entry", street_edges=street,
                            door_width=1.9, corner_clearance=.1)
        with self.assertRaisesRegex(ValueError, "street edge"):
            derive_envelope(plan, entrance="entry", street_edges=[],
                            door_width=1.)
        with self.assertRaisesRegex(ValueError, "required connection"):
            derive_envelope(plan, entrance="entry", street_edges=street,
                            connections=(("entry", "room"),), door_width=1.9, corner_clearance=.1)

    def test_texture_repeat_dimensions_are_explicit_and_unverified_sources_stay_unknown(self):
        legacy = texture_repeats()
        custom = texture_repeats((("brick", "1.05", "1.5"),))
        self.assertEqual(custom["brick"], (1.05, 1.5))
        self.assertEqual(custom["concrete"], legacy["concrete"])
        self.assertEqual(texture_scale_assessment(custom["brick"], None)["status"], "unknown")
        matched = texture_scale_assessment(custom["brick"], (1.05, 1.5))
        self.assertEqual(matched["status"], "matched")
        mismatch = texture_scale_assessment((2.1, 1.5), (1.05, .75))
        self.assertEqual(mismatch["status"], "mismatch")
        self.assertEqual(mismatch["uv_multiplier_to_match_source"], [2, 2])
        for overrides in ((("brick", 0, 1),), (("brick", float("nan"), 1),),
                          (("missing", 1, 1),), (("brick", 1, 1), ("brick", 2, 2))):
            with self.assertRaises(ValueError):
                texture_repeats(overrides)

    def test_import_scale_assessment_uses_package_metadata_or_labels_legacy_assumption(self):
        source = (1.05, 1.05)
        custom = {"material_uv_repeat_m": {"brick": [1.05, 1.05]}}
        self.assertEqual(package_texture_scale(custom, "brick", source)["status"], "matched")
        self.assertEqual(package_texture_scale(custom, "brick", None)["status"], "unknown")
        self.assertEqual(package_texture_scale(custom, "walkway", source)["status"], "unknown")
        legacy = package_texture_scale({}, "brick", source)
        self.assertEqual(legacy["status"], "mismatch")
        self.assertEqual(legacy["repeat_origin"], "legacy_default_assumed")
        self.assertEqual(package_texture_scale(None, "brick", source)["status"], "unknown")

    def test_brick_course_uses_actual_dimensions_and_intervening_joints(self):
        module = BrickModule()
        full = assess_extent(.74, module)
        self.assertTrue(full["fits"])
        self.assertEqual((full["whole"], full["half"]), (3, 0))
        half = assess_extent(.37, module)
        self.assertTrue(half["fits"])
        self.assertEqual((half["whole"], half["half"]), (1, 1))
        self.assertTrue(assess_extent(.24, module, axis="width")["fits"])
        self.assertTrue(assess_extent(.179, module, axis="height")["fits"])
        self.assertFalse(assess_extent(.30, module, axis="width")["fits"])
        self.assertTrue(assess_extent(0, module)["fits"])
        with self.assertRaises(ValueError):
            BrickModule(joint=-.01)
        with self.assertRaises(ValueError):
            assess_extent(float("nan"), module)

    def test_brick_facade_review_reports_existing_misalignment_without_mutation(self):
        building = generate_building(building_type="library-hall", profile="masonry")
        before = tuple(tuple(wall["span"]) for wall in building.walls)
        review = review_brick_facade(building, BrickModule())
        self.assertTrue(review)
        self.assertTrue(any(not wall["checks"]["thickness"]["fits"] for wall in review))
        self.assertTrue(any(wall["openings"] for wall in review))
        self.assertEqual(before, tuple(tuple(wall["span"]) for wall in building.walls))
        with self.assertRaises(ValueError):
            review_brick_facade(generate_building(building_type="library-hall", profile="concrete"),
                                BrickModule())

    def test_stall_function_units_are_independent_varied_and_oriented(self):
        signatures = set()
        for trade in ("produce", "dry_goods", "crafts", "books", "seafood"):
            unit = generate_stall(trade, center=(6.35, 2.8, 0), facing=1)
            self.assertEqual(unit, generate_stall(trade, center=(6.35, 2.8, 0), facing=1))
            self.assertGreater(unit.customer[0], unit.operator[0])
            self.assertTrue(unit.solids and unit.detail)
            signatures.add(tuple((box.material, tuple(round(v, 3) for v in box.low),
                                  tuple(round(v, 3) for v in box.high)) for box in unit.detail))
            mirrored = generate_stall(trade, center=(11.65, 2.8, 0), facing=-1)
            self.assertLess(mirrored.customer[0], mirrored.operator[0])
            self.assertEqual(len(unit.detail), len(mirrored.detail))
            for part in unit.solids + unit.detail:
                self.assertGreaterEqual(part.low[0], unit.footprint[0])
                self.assertLessEqual(part.high[0], unit.footprint[2])
                self.assertGreaterEqual(part.low[1], unit.footprint[1])
                self.assertLessEqual(part.high[1], unit.footprint[3])
        self.assertEqual(len(signatures), 5)
        with self.assertRaises(ValueError):
            generate_stall("unknown")

    def test_stall_activity_zones_mirror_and_can_be_sized_independently(self):
        for axis, index in (("x", 0), ("y", 1)):
            for facing in (-1, 1):
                unit = generate_stall("produce", center=(5, 3, 0), facing=facing, axis=axis,
                                      customer_depth=.8, operator_depth=.6)
                self.assertAlmostEqual(unit.customer_zone[index + 2] - unit.customer_zone[index], .8)
                self.assertAlmostEqual(unit.operator_zone[index + 2] - unit.operator_zone[index], .6)
                self.assertGreater(facing * (unit.customer[index] - unit.center[index]), 0)
                self.assertLess(facing * (unit.operator[index] - unit.center[index]), 0)
                self.assertIn("perishability_review", unit.service_needs)
                for part in unit.solids + unit.detail:
                    self.assertGreaterEqual(part.low[0], unit.footprint[0])
                    self.assertLessEqual(part.high[0], unit.footprint[2])
                    self.assertGreaterEqual(part.low[1], unit.footprint[1])
                    self.assertLessEqual(part.high[1], unit.footprint[3])
        self.assertNotIn("perishability_review", generate_stall("books").service_needs)
        seafood = generate_stall("seafood")
        self.assertTrue({"cold_chain_review", "water_wastewater_review", "waste_handling_review"}
                        .issubset(seafood.service_needs))
        with self.assertRaises(ValueError):
            generate_stall("books", axis="z")
        for depth in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                generate_stall("books", customer_depth=depth)
            with self.assertRaises(ValueError):
                generate_stall("books", operator_depth=depth)

    def test_composition_allows_shared_customer_space_but_rejects_conflicts(self):
        first = generate_stall("produce", center=(-.9, 0, 0), facing=1)
        second = generate_stall("books", center=(.9, 0, 0), facing=-1)
        self.assertGreater(first.customer_zone[2], second.customer_zone[0])
        self.assertEqual(compose_stalls((first, second)), (first, second))
        crossing = generate_stall("crafts", center=(0, 0, 0), axis="y")
        with self.assertRaisesRegex(ValueError, "conflict"):
            compose_stalls((first, crossing))
        far = generate_stall("crafts", center=(0, 4, 0), axis="y")
        self.assertEqual(compose_stalls((first, second, far)), (first, second, far))
        with self.assertRaises(ValueError):
            compose_stalls((first, None))
        with self.assertRaisesRegex(ValueError, "one floor"):
            compose_stalls((first, generate_stall("books", center=(5, 0, 3.2))))

    def test_composition_checks_optional_site_bounds_and_obstacles(self):
        stalls = place_concourse_units(("books", "crafts"), center=(0, 0, 0), offset=3,
                                      sides=("west", "east"))
        self.assertEqual(compose_stalls(stalls, bounds=(-5, -2, 5, 2),
                                        obstacles=((-1, 1, 1, 2),)), stalls)
        with self.assertRaisesRegex(ValueError, "outside"):
            compose_stalls(stalls, bounds=(-3, -2, 5, 2))
        with self.assertRaisesRegex(ValueError, "obstacle"):
            compose_stalls(stalls, bounds=(-5, -2, 5, 2), obstacles=((-2.5, -.2, -2, .2),))
        with self.assertRaisesRegex(ValueError, "obstacle"):
            compose_stalls(stalls, obstacles=((-4, -.2, -3.8, .2),))
        for invalid in ((0, 0, 0, 1), (0, 0, float("nan"), 1)):
            with self.assertRaisesRegex(ValueError, "rectangles"):
                compose_stalls(stalls, bounds=invalid)
            with self.assertRaisesRegex(ValueError, "rectangles"):
                compose_stalls(stalls, obstacles=(invalid,))

    def test_row_placement_varies_trades_and_supports_perpendicular_axes(self):
        trades = ("produce", "books", "crafts")
        for axis in ("x", "y"):
            row = place_stall_row(trades, first_center=(2, 4, 0), pitch=2.2, axis=axis, facing=-1)
            self.assertEqual(tuple(stall.trade for stall in row), trades)
            self.assertEqual(row, place_stall_row(trades, first_center=(2, 4, 0), pitch=2.2,
                                                  axis=axis, facing=-1))
            along = 1 if axis == "x" else 0
            self.assertAlmostEqual(row[2].center[along] - row[0].center[along], 4.4)
        with self.assertRaises(ValueError):
            place_stall_row(trades, first_center=(0, 0, 0), pitch=1)
        with self.assertRaises(ValueError):
            place_stall_row((), first_center=(0, 0, 0), pitch=2)

    def test_concourse_units_face_shared_space_and_reject_invalid_placements(self):
        trades = ("produce", "books", "crafts", "dry_goods")
        center = (10, 20, 0)
        stalls = place_concourse_units(trades, center=center, offset=3)
        self.assertEqual(tuple(stall.trade for stall in stalls), trades)
        for stall in stalls:
            axis = 0 if stall.axis == "x" else 1
            self.assertLess(abs(stall.customer[axis] - center[axis]),
                            abs(stall.center[axis] - center[axis]))
            self.assertGreater(abs(stall.operator[axis] - center[axis]),
                               abs(stall.center[axis] - center[axis]))
        pair = place_concourse_units(("books", "crafts"), center=center, offset=3, sides=("north", "west"))
        self.assertEqual((pair[0].axis, pair[0].facing), ("y", -1))
        self.assertEqual((pair[1].axis, pair[1].facing), ("x", 1))
        for invalid in ((), trades + ("books",)):
            with self.assertRaises(ValueError):
                place_concourse_units(invalid, center=center, offset=3)
        with self.assertRaises(ValueError):
            place_concourse_units(trades, center=center, offset=.5)
        with self.assertRaises(ValueError):
            place_concourse_units(trades, center=center, offset=1.0)
        with self.assertRaises(ValueError):
            place_concourse_units(("books", "crafts"), center=center, offset=3, sides=("west", "west"))

    def test_library_primary_entry_is_wide_and_style_appropriate(self):
        for profile in ("concrete", "masonry"):
            building = generate_building(building_type="library-hall", profile=profile)
            entry = building.street_entries[0]
            self.assertGreaterEqual(entry[1] - entry[0], 3.0)
            leaves = [leaf for leaf in building.leaves if leaf.interaction_id == "library_entry"]
            self.assertEqual(len(leaves), 2)
            if profile == "concrete":
                self.assertTrue(all(leaf.slide and not leaf.turn for leaf in leaves))
                self.assertLess(leaves[0].slide * leaves[1].slide, 0)
                self.assertTrue(all(any(box.material == "shop_glass" for box in leaf.parts)
                                    for leaf in leaves))
            else:
                self.assertTrue(all(leaf.turn and not leaf.slide for leaf in leaves))
                self.assertLess(leaves[0].turn * leaves[1].turn, 0)

    def test_library_sliding_entry_has_jambs_connecting_leaves_to_wall(self):
        building = generate_building(building_type="library-hall", profile="concrete")
        a, b, _, head, _ = building.street_entries[0]
        leaves = [leaf for leaf in building.leaves if leaf.interaction_id == "library_entry"]
        rear_of_leaf = max(part.high[1] for part in leaves[0].parts)
        front_of_wall = -building.t / 2
        for edge in (a, b):
            jambs = [box for box in building.chunks["shell"]
                     if box.material == "steel" and box.low[0] <= edge <= box.high[0]
                     and 0.0019 <= box.low[1] - rear_of_leaf <= 0.0021
                     and box.high[1] >= front_of_wall and box.low[2] <= 0 and box.high[2] >= head]
            self.assertTrue(jambs)
            self.assert_sliding_jamb_clearance(leaves, jambs)

    def assert_sliding_jamb_clearance(self, leaves, jambs):
        for leaf in leaves:
            for part in leaf.parts:
                for jamb in jambs:
                    self.assertLessEqual(part.high[1] + .0019, jamb.low[1])
                    for amount in (0, .25, .5, .75, 1):
                        low = (part.low[0] + amount * leaf.slide, *part.low[1:])
                        high = (part.high[0] + amount * leaf.slide, *part.high[1:])
                        self.assertFalse(all(low[i] < jamb.high[i] and jamb.low[i] < high[i]
                                             for i in range(3)))

    def test_shop_sliding_entries_have_jambs_connecting_leaves_to_wall(self):
        for profile in ("concrete", "masonry"):
            building = generate_building(profile=profile)
            for index in (0, 2):
                a, b, _, head, _ = building.street_entries[index]
                leaves = [leaf for leaf in building.leaves if leaf.interaction_id == f"shopfront_{index}"]
                self.assertEqual(len(leaves), 2)
                rear_of_leaf = max(part.high[1] for part in leaves[0].parts)
                for edge in (a, b):
                    jambs = [box for box in building.chunks["shell"]
                             if box.material == ("steel" if profile == "concrete" else "shop_joinery")
                             and box.low[0] <= edge <= box.high[0]
                             and 0.0019 <= box.low[1] - rear_of_leaf <= 0.0021
                             and box.high[1] >= -building.t / 2 and box.low[2] <= 0 and box.high[2] >= head]
                    self.assertTrue(jambs)
                    self.assert_sliding_jamb_clearance(leaves, jambs)

    def test_linear_market_primary_entry_is_openable_vertical_shutter(self):
        building = generate_building(building_type="market-hall", market_form="linear")
        entry = building.street_entries[building.primary_entry]
        self.assertGreaterEqual(entry[1] - entry[0], 3.0)
        slats = [leaf for leaf in building.leaves if leaf.interaction_id == "market_entry"]
        self.assertGreater(len(slats), 1)
        self.assertTrue(all(leaf.slide_z > 0 and not leaf.slide and not leaf.turn for leaf in slats))
        self.assertEqual(building.street_doors, "open")
        self.assertTrue(any(leaf.id == "market_service_entry" and leaf.turn for leaf in building.leaves))

    def test_public_lighting_separates_panels_and_round_accent_fixtures(self):
        building = generate_building(building_type="library-hall")
        lights = list(interior_lights(Visibility(building).cells, building))
        library = [light for light in lights if light[0].startswith("library_reading")]
        self.assertTrue(library)
        self.assertTrue(all(light[-1] == "panel" for light in library))
        market = generate_building(building_type="market-hall", market_form="linear")
        lights = [light for light in interior_lights(Visibility(market).cells)
                  if light[0].startswith("market_stall_left_front")]
        self.assertTrue(any(light[-1] == "panel" for light in lights))
        accents = [light for light in lights if light[-2:] == ("spot", "track")]
        self.assertEqual(len(accents), 1)
        self.assertEqual(accents[0][1][:2], (6.35, 2.8))
        parts = fixture_spot_parts((0, 0, 0))
        vertices, faces = mesh_data_for_boxes(parts)
        self.assertGreater(len(vertices), 16)
        self.assertTrue(faces)
        self.assertTrue(all(len(face) <= 4 for face in faces))
        self.assertGreater(len({round(point[0], 4) for point in vertices}), 4)

    def test_library_stack_panels_are_positioned_between_shelf_rows(self):
        for width in (14.4, 28.8):
            building = generate_building(building_type="library-hall", library_width=width)
            lights = list(interior_lights(Visibility(building).cells, building))
            for floor in range(2):
                shelves = [box for box in building.chunks[f"floor{floor}"]
                           if box.material == "timber" and box.low[1] == 7.65 and box.high[1] == 9.35]
                panels = [light for light in lights if light[0].startswith(f"library_reading{floor}__panel_")]
                self.assertGreaterEqual(len(panels), len(shelves) - 1)
                for light in panels:
                    x = light[1][0]
                    self.assertTrue(all(x + .25 <= shelf.low[0] or x - .25 >= shelf.high[0]
                                        for shelf in shelves))

    def test_independent_public_buildings_default_to_concrete_with_explicit_masonry_available(self):
        for kind, options in (("library-hall", {}), ("market-hall", {"market_form": "linear"})):
            self.assertEqual(generate_building(building_type=kind, **options).profile, "concrete")
            self.assertEqual(generate_building(building_type=kind, profile="masonry", **options).profile,
                             "masonry")
        self.assertEqual(generate_building().profile, "masonry")

    def test_library_has_glazed_side_and_rear_openings(self):
        for form in ("wing", "compact"):
            building = generate_building(building_type="library-hall", library_form=form)
            for floor in range(2):
                walls = {wall["id"]: wall for wall in building.walls}
                for name in (f"right{floor}", f"rear{floor}",
                             f"{'wing_side' if form == 'wing' else 'right_rear'}{floor}"):
                    wall = walls[name]
                    self.assertTrue(any(hole[4] == "window" for hole in wall["openings"]), name)
                    axis = 0 if wall["axis"] == "y" else 1
                    self.assertTrue(any(box.material == "glass"
                                        and box.low[axis] < wall["line"] < box.high[axis]
                                        and floor * building.h < box.low[2] < (floor + 1) * building.h
                                        for box in building.chunks["shell"]), name)

    def test_open_public_stairs_have_sloped_and_upper_edge_guards(self):
        for kind, options in (("library-hall", {}), ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, **options)
                rail = next(box for box in building.chunks["stair0"]
                            if box.material == "steel" and box.slope)
                self.assertEqual(rail.slope_axis, 1)
                self.assertAlmostEqual(rail.slope, building.h)
                vertices, _ = mesh_data_for_boxes([rail])
                self.assertAlmostEqual(vertices[3][2] - vertices[0][2], building.h)
                self.assertAlmostEqual(vertices[1][2], vertices[0][2])
                self.assertGreater(rail.low[0], building.stair_x + .5)
                posts = [box for box in building.chunks["floor1"]
                         if box.material == "steel" and box.low[0] >= building.right - .1
                         and box.high[0] <= building.right + .1
                         and box.low[1] >= 8 and box.high[1] <= 13.6]
                self.assertGreater(len(posts), 20)
        vertices, _ = mesh_data_for_boxes([Box((0, 0, 0), (1, 1, 1), "steel", 2)])
        self.assertEqual(vertices[1][2] - vertices[0][2], 2)

    def test_buildings_have_reproducible_independent_geometry(self):
        first = generate_building(seed=17)
        same = generate_building(seed=17)
        different = generate_building(seed=18)

        self.assertEqual(first.chunks, same.chunks)
        self.assertEqual(first.routes, same.routes)
        self.assertNotEqual(first.chunks["shell"], different.chunks["shell"])
        facade = same.rules["facade"]
        first.chunks["shell"].clear()
        first.rules["facade"] = "custom"
        self.assertTrue(same.chunks["shell"])
        self.assertEqual(same.rules["facade"], facade)
        self.assertEqual(generate_building().rules["facade"], facade)

    def test_roof_exhaust_produces_a_headless_layout_with_bound_doors(self):
        building = generate_building(profile="concrete", floors=6, exhaust="roof-shafts")

        self.assertEqual(len(building.shafts), 4)
        self.assertEqual(len(building.escape), 5)
        self.assertIn("rear_escape", dict(building.routes))
        leaves = [leaf for leaf in building.leaves if leaf.interaction_id == "shopfront_0"]
        self.assertEqual(len(leaves), 2)
        self.assertAlmostEqual(leaves[0].slide, -leaves[1].slide)
        self.assertTrue(all(building.chunks.get(leaf.chunk) for leaf in building.leaves))

    def test_invalid_plot_frontage_is_rejected_without_exporting(self):
        with self.assertRaisesRegex(ValueError, "requires at least 15.60 m of frontage"):
            generate_building(profile="concrete", lot_width=15)

    def test_market_hall_places_public_stalls_below_one_accessible_assembly_room(self):
        building = generate_building(building_type="market-hall", seed=17)

        self.assertEqual(building.floors, 2)
        stalls = [room for room in building.rooms
                  if room["floor"] == 0 and room["use"] == "market_stall"]
        self.assertEqual(len(stalls), 2)
        self.assertTrue(all(room["connects"] == "street" for room in stalls))
        assembly = [room for room in building.rooms if room["use"] == "assembly"]
        self.assertEqual(len(assembly), 1)
        self.assertEqual(assembly[0]["id"], "civic_assembly")
        self.assertEqual(assembly[0]["floor"], 1)

        assembly_route = dict(building.routes)["civic_assembly"]
        market_x = sum(building.street_entries[0][:2]) / 2
        self.assertEqual(assembly_route[0], (market_x, -2, 0))
        self.assertIn((market_x, 3.2, 0), assembly_route)
        self.assertIn((market_x, 6.9, 0), assembly_route)
        self.assertIn((building.core_left + .25, CORE_ENTRY_Y, 0), assembly_route)
        self.assertTrue(all(point in assembly_route for point in building.stairs[0]["points"]))
        self.assertEqual(assembly_route[-1], (building.c, 3.2, building.h))
        self.assertTrue(any(leaf.id == "market_entry" for leaf in building.leaves))
        self.assertTrue(any(leaf.id == "lobby_front1_door_0" for leaf in building.leaves))
        visibility = Visibility(building)
        cells = {cell[0]: index for index, cell in enumerate(visibility.cells)}
        assembly_cell, landing_cell = cells["civic_assembly"], cells["landing1"]
        portal = next((portal for portal in visibility.portals
                       if {portal[0], portal[1]} == {assembly_cell, landing_cell}), None)
        self.assertIsNotNone(portal)
        self.assertTrue(any(leaf.id == "lobby_front1_door_0" for leaf, _ in portal[5]))

        def has_portal(source, target, door_id=None):
            source_cell, target_cell = cells[source], cells[target]
            return any({portal[0], portal[1]} == {source_cell, target_cell} and
                       (door_id is None or any(leaf.interaction_id == door_id
                                               for leaf, _ in portal[5]))
                       for portal in visibility.portals)

        self.assertTrue(has_portal("exterior", "market_stall0", "shopfront_0"))
        self.assertTrue(has_portal("market_stall0", "market_storage0", "shop_back0_door_0"))
        self.assertTrue(has_portal("market_storage0", "landing0", "core0_0_door_0"))
        self.assertTrue(has_portal("landing0", "landing1"))
        self.assertTrue(has_portal("landing1", "civic_assembly", "lobby_front1_door_0"))
        counter_bases = [box for box in building.chunks["floor0"]
                         if box.material == "furniture" and box.low[2] > 0 and
                         abs(box.high[2] - .78) < .001 and
                         round((box.low[1] + box.high[1]) / 2, 2) in (2.0, 4.35)]
        self.assertEqual(len(counter_bases), 4)
        goods = [box for box in building.chunks["detail0"]
                 if box.material in ("shop_paint", "shop_sign", "baseboard") and
                 abs(box.low[2] - .87) < .001]
        self.assertEqual(len(goods), 24)
        self.assertEqual(len({round(box.high[2] - box.low[2], 2) for box in goods}), 3)
        self.assertTrue(all(any(counter.low[0] - .10 <= box.low[0] and
                                box.high[0] <= counter.high[0] + .10 and
                                counter.low[1] - .08 <= box.low[1] and
                                box.high[1] <= counter.high[1] + .08
                                for counter in counter_bases) for box in goods))
        assembly_furnishings = [box for box in building.chunks["floor1"]
                                if box.material in ("furniture", "stone")]
        self.assertGreaterEqual(len(assembly_furnishings), 60)
        room_left, room_front, room_right, room_back = assembly[0]["xy"]
        self.assertTrue(all(room_left <= box.low[0] < box.high[0] <= room_right and
                            room_front <= box.low[1] < box.high[1] <= room_back and
                            box.low[2] >= building.h
                            for box in assembly_furnishings))
        aisle = (building.c - 1.0, 2.8, building.c + 1.0, room_back + .8)
        self.assertTrue(all(box.high[0] <= aisle[0] or box.low[0] >= aisle[2] or
                            box.high[1] <= aisle[1] or box.low[1] >= aisle[3]
                            for box in assembly_furnishings),
                        "assembly furnishings must leave the stair-to-room route and door swing clear")

    def test_market_hall_rejects_unimplemented_floor_and_exhaust_variants(self):
        with self.assertRaisesRegex(ValueError, "exactly 2 floors"):
            generate_building(building_type="market-hall", floors=3)
        with self.assertRaisesRegex(ValueError, "not implemented for market-hall"):
            generate_building(building_type="market-hall", exhaust="roof-shafts")

    def test_linear_market_can_select_supported_trades_without_silent_fallback(self):
        trades = ("books", "books", "produce", "crafts")
        building = generate_building(building_type="market-hall", market_form="linear",
                                     market_trades=trades)
        self.assertEqual(tuple(stall["trade"] for stall in building.stalls), trades)
        for invalid in (("books",), ("books", "books", "books", "seafood"), "books"):
            with self.assertRaises(ValueError):
                generate_building(building_type="market-hall", market_form="linear",
                                  market_trades=invalid)
        with self.assertRaises(ValueError):
            generate_building(building_type="market-hall", market_trades=trades)
        with self.assertRaises(ValueError):
            generate_building(market_trades=trades)

    def test_street_shops_opt_into_independent_sales_units(self):
        self.assertFalse(hasattr(generate_building(), "stalls"))
        for profile in ("masonry", "concrete"):
            building = generate_building(profile=profile, shop_trades=("produce", "books"))
            self.assertEqual([unit["trade"] for unit in building.stalls], ["produce", "books"])
            self.assertTrue(all(unit["axis"] == "y" and unit["facing"] == -1 for unit in building.stalls))
            rooms = {room["id"]: room for room in building.rooms}
            for index, unit in enumerate(building.stalls):
                self.assertEqual(unit["room"], f"shop{index}")
                self.assertEqual(unit["storage"], f"stock{index}")
                room = rooms[unit["room"]]["xy"]
                bounds = unit["footprint"]
                self.assertTrue(room[0] <= bounds[0] < bounds[2] <= room[2] and
                                room[1] <= bounds[1] < bounds[3] <= room[3])
                route = dict(building.routes)[f"shop_counter{index}"]
                self.assertEqual(route[0], route[-1])
                service = dict(building.routes)[f"shop_operator{index}"]
                self.assertEqual(service[0], service[-1])
                self.assertIn(unit["operator"], service)
        for invalid in (("books",), ("seafood", "books"), "books"):
            with self.assertRaises(ValueError):
                generate_building(shop_trades=invalid)
        with self.assertRaises(ValueError):
            generate_building(building_type="walkup", shop_trades=("books", "crafts"))

    def test_linear_market_has_a_shared_aisle_and_independent_stalls(self):
        for profile in ("masonry", "concrete"):
            with self.subTest(profile=profile):
                building = generate_building(building_type="market-hall", market_form="linear",
                                             profile=profile, seed=17)
                self.assertEqual(len(building.street_entries), 2)
                self.assertEqual(building.form, "linear")
                self.assertEqual(building.w, 18)
                self.assertEqual(sum(r["use"] == "market_stall" for r in building.rooms), 4)
                self.assertEqual(sum(r["use"] == "market_storage" for r in building.rooms), 2)
                self.assertEqual({r["trade"] for r in building.rooms if r["use"] == "market_stall"},
                                 {"produce", "dry_goods", "crafts", "books"})
                self.assertNotIn("shop", {r["use"] for r in building.rooms})
                self.assertEqual({name for name, _ in building.routes},
                                 {"market_counter_left_front", "market_counter_left_rear",
                                  "market_counter_right_front", "market_counter_right_rear",
                                  "market_receiving", "market_storage_left", "market_storage_right",
                                  "civic_assembly", "market_office", "market_delivery"})
                metadata = building_metadata(building, [])
                self.assertEqual((metadata["version"], metadata["form"]), (3, "linear"))
                self.assertEqual(len(metadata["stalls"]), 4)
                self.assertEqual({stall["trade"] for stall in metadata["stalls"]},
                                 {"produce", "dry_goods", "crafts", "books"})
                self.assertTrue(all(any(room["id"] == stall["room"] and room["use"] == "market_stall"
                                        for room in building.rooms) for stall in metadata["stalls"]))
                rooms = {room["id"]: room for room in building.rooms}
                aisle = rooms["market_aisle"]["xy"]
                for stall in metadata["stalls"]:
                    room = rooms[stall["room"]]["xy"]
                    self.assertEqual(rooms[stall["shared_storage"]]["use"], "market_storage")
                    operator = stall["operator_zone"]
                    customer = stall["customer_zone"]
                    self.assertTrue(room[0] <= operator[0] < operator[2] <= room[2] and
                                    room[1] <= operator[1] < operator[3] <= room[3])
                    self.assertTrue(customer[0] < aisle[2] and customer[2] > aisle[0] and
                                    customer[1] < aisle[3] and customer[3] > aisle[1])
                    self.assertIn("stock_storage", stall["service_needs"])
                self.assertEqual([entry["use"] for entry in metadata["entries"]],
                                 ["market_service", "market_primary"])
                graph = Visibility(building)
                cells = {cell[0]: index for index, cell in enumerate(graph.cells)}
                for source, target in (("exterior", "market_aisle"),
                                       ("exterior", "market_receiving"),
                                       ("market_receiving", "landing0"),
                                       ("landing0", "market_storage_left"),
                                       ("market_aisle", "market_stall_left_front"),
                                       ("market_aisle", "market_stall_right_rear"),
                                       ("landing0", "landing1"),
                                       ("landing1", "civic_assembly"),
                                       ("civic_assembly", "market_office")):
                    self.assertTrue(any({p[0], p[1]} == {cells[source], cells[target]}
                                        for p in graph.portals), (source, target))
                for source, target, door in (("exterior", "market_receiving", "market_service_entry"),
                                             ("market_receiving", "landing0", "market_office_rear0_door_0"),
                                             ("landing0", "market_storage_left", "market_stair_partition0_door_1")):
                    self.assertTrue(any({p[0], p[1]} == {cells[source], cells[target]} and
                                        any(leaf.interaction_id == door for leaf, _ in p[5])
                                        for p in graph.portals), (source, target, door))
        with self.assertRaisesRegex(ValueError, "only supported for market-hall"):
            generate_building(market_form="linear")
        with self.assertRaisesRegex(ValueError, "requires at least 18.00 m"):
            generate_building(building_type="market-hall", market_form="linear", lot_width=17)

    def test_market_hall_export_metadata_identifies_its_public_and_assembly_zones(self):
        building = generate_building(building_type="market-hall")
        metadata = json.loads(json.dumps(building_metadata(building, [])))

        self.assertEqual((metadata["id"], metadata["building_type"]),
                         ("market_hall_sample", "market-hall"))
        self.assertEqual([floor["use"] for floor in metadata["floors"]],
                         ["public_market", "civic_assembly"])
        self.assertEqual([floor["detail"] for floor in metadata["floors"]], ["detail0", None])
        self.assertEqual([entry["use"] for entry in metadata["entries"]],
                         ["market", "market", "market"])
        rooms = metadata["rooms"]
        self.assertEqual(sum(room["use"] == "assembly" and room["floor"] == 1
                             for room in rooms), 1)
        self.assertEqual(sum(room["use"] == "market_stall" and room["floor"] == 0
                             for room in rooms), 2)

    def test_libraries_have_independent_programs_and_different_footprints(self):
        sizes = {}
        for form in ("wing", "compact"):
            for profile in ("masonry", "concrete"):
                with self.subTest(form=form, profile=profile):
                    building = generate_building(building_type="library-hall", profile=profile,
                                                 library_form=form, seed=17)
                    same = generate_building(building_type="library-hall", profile=profile,
                                             library_form=form, seed=17)
                    self.assertEqual(building.chunks, same.chunks)
                    self.assertEqual(building.routes, same.routes)
                    self.assertEqual(len(building.street_entries), 1)
                    self.assertTrue(any(leaf.interaction_id == "library_entry" for leaf in building.leaves))
                    uses = {room["use"] for room in building.rooms}
                    self.assertTrue({"library_lobby", "library_children", "library_staff",
                                     "library_reading", "library_stacks",
                                     "library_group_study", "library_quiet"} <= uses)
                    self.assertNotIn("market_stall", uses)
                    self.assertLess(building.stair_x, building.entry_x)
                    meta = json.loads(json.dumps(building_metadata(building, [])))
                    self.assertEqual(meta["entries"][0]["use"], "library_primary")
                    sizes[form] = meta["floors"][0]["gross_area_m2"]
                    self.assertEqual(meta["form"], form)
                    self.assertEqual(len(meta["footprint_rects"]), 2)
                    graph = Visibility(building)
                    cells = {cell[0]: index for index, cell in enumerate(graph.cells)}
                    for source, target in (("exterior", "library_lobby"),
                                           ("library_lobby", "library_children"),
                                           ("library_reading0", "landing0"),
                                           ("landing0", "landing1"),
                                           ("landing1", "library_reading1"),
                                           ("library_upper_hall", "library_quiet"),
                                           ("library_reading1", "library_wing1")):
                        self.assertTrue(any({p[0], p[1]} == {cells[source], cells[target]}
                                            for p in graph.portals), (source, target))
                    self.assertTrue(any({p[0], p[1]} == {cells["exterior"], cells["library_reading1"]}
                                        and p[2] == 0 and abs(p[3] - building.w) < 1e-5
                                        for p in graph.portals))
                    for source, target in (("landing0", "library_staff"),
                                           ("library_reading1", "library_quiet")):
                        self.assertFalse(any({p[0], p[1]} == {cells[source], cells[target]}
                                             for p in graph.portals), (source, target))
                    self.assertTrue(any(box.material == "timber" and box.low[1] >= 10.4
                                        for box in building.chunks["floor0"]))
                    if form == "wing":
                        point = (building.w - 1, 13)
                        self.assertFalse(any(b.low[0] < point[0] < b.high[0] and
                                             b.low[1] < point[1] < b.high[1]
                                             for b in building.deck_panels[0]))
        self.assertNotEqual(sizes["wing"], sizes["compact"])

    def test_library_hall_rejects_unimplemented_variants(self):
        with self.assertRaisesRegex(ValueError, "exactly 2 floors"):
            generate_building(building_type="library-hall", floors=3)
        with self.assertRaisesRegex(ValueError, "not implemented for library-hall"):
            generate_building(building_type="library-hall", exhaust="roof-shafts")

    def test_library_reading_room_has_books_and_usable_furniture(self):
        for form in ("wing", "compact"):
            for width in (14.4, 28.8):
                with self.subTest(form=form, width=width):
                    building = generate_building(building_type="library-hall",
                                                 library_form=form, library_width=width)
                    for floor in range(2):
                        z = floor * building.h
                        books = [box for box in building.chunks[f"detail{floor}"]
                                 if 8.5 < box.low[0] and box.high[0] < width
                                 and 6.5 < box.low[1] < box.high[1] < 10.4
                                 and z < box.low[2] < box.high[2] < z + 2.0]
                        self.assertGreaterEqual(len(books), 12)
                        self.assertGreaterEqual(len({box.material for box in books}), 3)
                        tables = [box for box in building.chunks[f"floor{floor}"]
                                  if 10.0 < box.low[0] < box.high[0] < width
                                  and 1.0 < box.low[1] < box.high[1] < 3.5
                                  and z + .6 <= box.low[2] < box.high[2] <= z + .9
                                  and box.high[0] - box.low[0] >= .8]
                        self.assertTrue(tables, "reading room lacks a table")

    def test_library_width_changes_footprint_and_respects_plot(self):
        for form in ("wing", "compact"):
            for width in (14.4, 21.6, 28.8):
                with self.subTest(form=form, width=width):
                    building = generate_building(building_type="library-hall", library_form=form,
                                                 library_width=width, lot_width=width)
                    metadata = building_metadata(building, [])
                    rear_width = 8.4 if form == "wing" else width
                    self.assertEqual(metadata["footprint"], (width, building.depth))
                    self.assertAlmostEqual(metadata["floors"][0]["gross_area_m2"],
                                           width * 10.4 + rear_width * 5.2, places=2)
                    self.assertEqual(building.footprint_rects[-1][2], rear_width)
                    self.assertTrue(all(box.high[0] <= width + .5
                                        for box in building.chunks["floor0"]))
        for width in (14.39, 28.81, float("nan"), float("inf")):
            with self.subTest(invalid_width=width):
                with self.assertRaisesRegex(ValueError, "library width must be"):
                    generate_building(building_type="library-hall", library_width=width)
        with self.assertRaisesRegex(ValueError, "requires at least 24.00 m"):
            generate_building(building_type="library-hall", library_width=24, lot_width=23)
        with self.assertRaisesRegex(ValueError, "only supported for library-hall"):
            generate_building(library_width=20)

    def test_auto_library_variants_are_reproducible_and_fit_the_plot(self):
        variants = set()
        for seed in range(20):
            first = generate_building(building_type="library-hall", library_form="auto",
                                      lot_width=20, seed=seed)
            same = generate_building(building_type="library-hall", library_form="auto",
                                     lot_width=20, seed=seed)
            self.assertEqual((first.form, first.w, first.chunks),
                             (same.form, same.w, same.chunks))
            self.assertLessEqual(first.w, 20)
            variants.add((first.form, first.w))
        self.assertEqual({form for form, _ in variants}, {"wing", "compact"})
        self.assertGreater(len({width for _, width in variants}), 1)
        exact = generate_building(building_type="library-hall", library_form="auto",
                                  lot_width=14.4, seed=3)
        self.assertEqual(exact.w, 14.4)
        explicit = generate_building(building_type="library-hall", library_form="auto",
                                     library_width=19.3, lot_width=20, seed=3)
        self.assertEqual(explicit.w, 19.3)
        for lot in (14.3, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "requires at least 14.40 m"):
                generate_building(building_type="library-hall", library_form="auto", lot_width=lot)
        with self.assertRaisesRegex(ValueError, "requires at least 20.00 m"):
            generate_building(building_type="library-hall", library_form="auto",
                              library_width=20, lot_width=19)
        with self.assertRaisesRegex(ValueError, "only supported for library-hall"):
            generate_building(library_form="auto")

    def test_visibility_distinguishes_exposed_recess_from_shared_cell_boundary(self):
        building = SimpleNamespace(
            w=8, depth=8, h=3, floors=1, chunks={}, leaves=[],
            common_bounds=lambda _: (0, 0, 4, 8),
            rooms=[dict(id="room", floor=0, xy=(4, 0, 8, 4))])
        graph = Visibility(building)
        cells = {cell[0]: index for index, cell in enumerate(graph.cells)}
        exposed = [p for p in graph.portals if p[0] == cells["landing0"] and p[1] == 0
                   and p[2] == 0 and p[3] == 4]
        self.assertEqual(len(exposed), 1)
        self.assertEqual(exposed[0][4], (4, 0, 8, 3))
        shared = [p for p in graph.portals
                  if {p[0], p[1]} == {cells["landing0"], cells["room"]}]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0][4], (0, 0, 4, 3))

    def test_walkup_is_four_residential_floors_with_a_central_public_entry(self):
        building = generate_building(building_type="walkup", floors=4, seed=17)
        same = generate_building(building_type="walkup", seed=17)

        self.assertEqual(building.chunks, same.chunks)
        self.assertEqual(building.routes, same.routes)
        self.assertEqual(building.floors, 4)
        self.assertEqual(building.street_entries, [building.door(building.c, .95, 2.5)])
        self.assertEqual(building.exterior_design, "warm_sandstone_pine")
        self.assertEqual(building.facade_style["name"], "warm_sandstone_pine")
        front_windows = [opening for opening in building.walls[0]["openings"]
                         if opening[4] == "window"]
        self.assertEqual([round((a + b) / 2, 2) for a, b, *_ in front_windows],
                         [1.60, 5.05, 9.10, 12.55])
        self.assertTrue(all(abs((high - low) - 1.65) < 1e-6
                            for _, _, low, high, _ in front_windows))
        self.assertEqual(building.roof_profile["type"], "shallow_hip_standing_seam")
        self.assertAlmostEqual(building.roof_profile["ridge_z_m"], 14.24)
        self.assertAlmostEqual(building.roof_profile["pitch_degrees"], 16.0, places=1)
        roof_mesh = next(box for box in building.chunks["shell"]
                         if isinstance(box, PolygonMesh) and box.material == "pine_metal")
        self.assertEqual(len(roof_mesh.polygons), 4)
        self.assertAlmostEqual(roof_mesh.vertices[0][2],
                               building.roof_profile["eave_z_m"] -
                               building.roof_profile["rise_m"] *
                               building.roof_profile["overhang_m"] / (DEPTH / 2))
        self.assertTrue(all(math.isfinite(value) for vertex in roof_mesh.vertices for value in vertex))
        mesh_vertices, mesh_faces = mesh_data_for_boxes(
            [Box((0, 0, 0), (1, 1, 1), "stone"), roof_mesh])
        self.assertEqual(mesh_vertices[8:], list(roof_mesh.vertices))
        self.assertEqual(mesh_faces[6:],
                         [tuple(8 + index for index in face) for face in roof_mesh.polygons])
        self.assertEqual(building_metadata(building, [])["exterior_design"], "warm_sandstone_pine")
        self.assertEqual(building.street_doors, "open")
        self.assertTrue(any(leaf.id == "residential_entrance" and leaf.street and leaf.turn
                            for leaf in building.leaves))
        self.assertEqual([name for name, _ in building.routes if name == "outside"], ["outside"])
        self.assertNotIn("balcony", [room["use"] for room in building.rooms])
        self.assertFalse(any(room["use"] in ("shop", "stock") for room in building.rooms))
        self.assertFalse(any(leaf.id.startswith("shopfront_") for leaf in building.leaves))
        self.assertFalse(any(box.material.startswith("shop_")
                             for boxes in building.chunks.values() for box in boxes))

        for floor in range(4):
            flats = [room for room in building.rooms if room["floor"] == floor]
            self.assertEqual(len(flats), 12)
            self.assertEqual({room["unit"] for room in flats}, {0, 1})
            self.assertIn(f"detail{floor}", building.chunks)
            for unit in range(2):
                route = dict(building.routes)[f"walkup_flat{floor}_{unit}"]
                self.assertEqual(route[0], (building.c, -2, 0))
                self.assertEqual(route[-1], (building.c, -2, 0))
                self.assertEqual({level * building.h for level in range(floor + 1)} -
                                 {point[2] for point in route}, set())
                for kind in ("living", "kitchen", "gallery", "bath", "utility", "bedroom"):
                    room = next(room for room in flats
                                if room["id"] == f"home{floor}_{unit}_{kind}")
                    self.assertTrue(any(room["xy"][0] <= point[0] <= room["xy"][2] and
                                        room["xy"][1] <= point[1] <= room["xy"][3] and
                                        abs(point[2] - floor * building.h) < .01
                                        for point in route),
                                    f"walkup route misses {room['id']}")

        self.assertEqual(len(building.routes), 10)
        self.assertEqual([name for name, _ in building.routes][-2:],
                         ["all_stairs_and_homes", "outside"])
        self.assertEqual(building.routes[-2][1][0], (building.c, -2, 0))
        self.assertEqual(building.routes[-2][1][-1], (building.c, -2, 0))
        self.assertTrue(all(points[0][1] < -.75 and points[-1][1] < -.75
                            for _, points in building.routes))
        for floor in range(4):
            core_walls = [wall for wall in building.walls
                          if wall["id"] in (f"core{floor}_0", f"core{floor}_1")]
            self.assertEqual(len(core_walls), 2)
            self.assertTrue(all(any(opening[4] == "door" for opening in wall["openings"])
                                for wall in core_walls))
        building.check_zoning()

    def test_masonry_walkup_upper_front_windows_have_approved_french_guards(self):
        building = generate_building(building_type="walkup", profile="masonry",
                                     floors=4, seed=17)
        self.assertEqual(building.exterior_design, "warm_sandstone_pine")
        self.assertEqual(building.balconies, [])
        wall_face = -building.t / 2
        front_windows = [(a, b, low, high)
                         for a, b, low, high, kind in building.walls[0]["openings"]
                         if kind == "window"]
        self.assertEqual(len(front_windows), 4)
        shell = [box for box in building.chunks["shell"]
                 if isinstance(box, Box) and box.material == "roof_seam"]

        def guard_boxes(a, b, z1, z2):
            return [box for box in shell
                    if box.high[1] <= wall_face - 1e-6
                    and box.low[1] >= wall_face - .14
                    and box.high[0] > a - .02 and box.low[0] < b + .02
                    and box.high[2] > z1 - .002 and box.low[2] < z2 + .002
                    and not (box.high[2] <= z1 + 1e-6 or box.low[2] >= z2 - 1e-6)]

        for floor in range(4):
            z = floor * building.h
            for a, b, low, _ in front_windows:
                z1, z2 = z + low + .015, z + low + .015 + .95
                boxes = guard_boxes(a, b, z1, z2)
                if floor == 0:
                    self.assertEqual(boxes, [], "ground-floor window must have no guard")
                    continue
                self.assertTrue(boxes, f"missing guard on floor {floor} window {a}-{b}")
                self.assertAlmostEqual(min(box.low[2] for box in boxes), z1)
                self.assertAlmostEqual(max(box.high[2] for box in boxes), z2)
                self.assertAlmostEqual(max(box.high[2] for box in boxes)
                                       - min(box.low[2] for box in boxes), .95)
                # Outward projection from the exterior wall face is ~0.12 m.
                projection = wall_face - min(box.low[1] for box in boxes)
                self.assertAlmostEqual(projection, .12, delta=.005)
                self.assertTrue(all(box.low[1] <= wall_face - .10 for box in boxes))
                rails = [box for box in boxes
                         if box.high[0] - box.low[0] >= b - a
                         and box.high[2] - box.low[2] <= .02]
                self.assertGreaterEqual(len(rails), 2)
                bars = [box for box in boxes
                        if box.high[0] - box.low[0] <= .02
                        and box.high[1] - box.low[1] <= .02
                        and box.high[2] - box.low[2] > .5]
                self.assertGreaterEqual(len(bars), 11)
                for bar in bars:
                    # Style card exact 0.012 m vertical bars (line-like,
                    # not the withdrawn 0.026 m square sections).
                    self.assertAlmostEqual(bar.high[0] - bar.low[0], .012)
                    self.assertAlmostEqual(bar.high[1] - bar.low[1], .012)
                # Slim rails, never a thick square frame around the guard.
                self.assertTrue(all(rail.high[2] - rail.low[2] <= .019 for rail in rails))
                self.assertTrue(all(rail.high[2] - rail.low[2] >= .016 for rail in rails))
                self.assertTrue(all(rail.high[1] - rail.low[1] <= .019 for rail in rails))
                # Only the two thin terminal side returns per rail anchor it
                # back to the wall face; no thick wall brackets.
                anchored = [box for box in boxes if box.high[1] >= wall_face - .005]
                self.assertEqual(len([box for box in anchored
                                      if abs(box.low[2] - z1) < .001]), 2)
                self.assertEqual(len([box for box in anchored
                                      if abs(box.high[2] - z2) < .001]), 2)
                self.assertTrue(all(box.high[0] - box.low[0] <= .013
                                    for box in anchored))
                # Thin full-height side blades at both ends give the shallow
                # 0.12 m projecting Juliet cage real depth without a platform
                # slab; they stay behind the 0.012 m front face plane.
                side_blades = [box for box in boxes
                               if box.high[1] >= wall_face - .005
                               and box.high[2] - box.low[2] > .5
                               and box.high[0] - box.low[0] <= .013
                               and box.high[1] - box.low[1] > .09]
                self.assertEqual(len(side_blades), 2)
                self.assertTrue(all(blade.low[1] >= wall_face - .12
                                    for blade in side_blades))
                self.assertTrue(all(box.high[0] <= b + .007 and box.low[0] >= a - .007
                                    for box in boxes))
                centres = sorted((bar.low[0] + bar.high[0]) / 2 for bar in bars)
                gaps = [right - left for left, right in zip(centres, centres[1:])]
                self.assertTrue(all(abs(gap - .11) <= .01 for gap in gaps), gaps)
                self.assertAlmostEqual(centres[0], a, delta=.001)
                self.assertAlmostEqual(centres[-1], b, delta=.001)
                # Guards sit outside the wall and clear the street entry and routes.
                entrance = building.street_entries[0]
                self.assertTrue(all(box.high[0] <= entrance[0] or box.low[0] >= entrance[1]
                                    for box in boxes))
        for name, points in building.routes:
            if name == "outside":
                self.assertGreater((wall_face - .12) - min(p[1] for p in points), .5)

        concrete = generate_building(building_type="walkup", profile="concrete",
                                     floors=4, seed=17)
        concrete_shell = [box for box in concrete.chunks["shell"]
                          if isinstance(box, Box) and box.material == "pine_metal"]
        self.assertFalse(any(box.low[1] <= -concrete.t / 2 - .10 for box in concrete_shell))

    def test_masonry_walkup_basalt_plinth_is_continuous_front_and_sides(self):
        building = generate_building(building_type="walkup", profile="masonry",
                                     floors=4, seed=17)
        t, w, depth = building.t, building.w, getattr(building, "depth", DEPTH)
        plinth = [item["box"] for item in building.facade_relief
                  if item["kind"] == "plinth" and item["material"] == "basalt"]
        self.assertTrue(plinth)
        # One uniform base band meets the ground (no sidewalk penetration) and
        # tucks under the ground-floor limestone sills below the 0.90 m window
        # openings, so it no longer breaks under windows.
        self.assertTrue(all(abs(box.low[2]) < 1e-9 for box in plinth))
        self.assertTrue(all(abs(box.high[2] - .82) < 1e-9 for box in plinth))
        front_wall = next(wall for wall in building.walls
                          if wall["id"] == "front0")
        ground_windows = [(a, b) for a, b, low, high, kind in front_wall["openings"]
                          if kind == "window" and low < building.h]
        self.assertEqual(len(ground_windows), 4)
        self.assertTrue(all(low >= .89 for _, _, low, high, kind in front_wall["openings"]
                            if kind == "window" and low < building.h))
        # Front base runs the full width and stops only at the entrance opening
        # edges, where the door frame divides it without a gap.
        front = sorted((box for box in plinth if box.high[1] <= 0),
                       key=lambda box: box.low[0])
        self.assertEqual(len(front), 2)
        outer_left, outer_right = -t / 2 - .04, w + t / 2 + .04
        self.assertAlmostEqual(front[0].low[0], outer_left)
        self.assertAlmostEqual(front[-1].high[0], outer_right)
        entrance = building.street_entries[0]
        self.assertAlmostEqual(front[0].high[0], entrance[0])
        self.assertAlmostEqual(front[1].low[0], entrance[1])
        for a, b in ground_windows:
            self.assertTrue(any(box.low[0] < a and box.high[0] > b for box in front),
                            f"plinth gap under ground window {a}-{b}")
        # Left/right side base runs the full depth and meets the front and rear
        # bands at the corners, wrapping the building perimeter continuously.
        left = [box for box in plinth if box.high[0] <= 0]
        right = [box for box in plinth if box.low[0] >= w]
        rear = [box for box in plinth if box.low[1] >= depth]
        self.assertEqual(len(left), 1)
        self.assertEqual(len(right), 1)
        self.assertEqual(len(rear), 1)
        inner_front, inner_rear = -t / 2 + .015, depth + t / 2 - .015
        self.assertAlmostEqual(left[0].low[0], outer_left)
        self.assertAlmostEqual(right[0].high[0], outer_right)
        self.assertAlmostEqual(left[0].low[1], inner_front)
        self.assertAlmostEqual(left[0].high[1], inner_rear)
        self.assertAlmostEqual(right[0].low[1], inner_front)
        self.assertAlmostEqual(right[0].high[1], inner_rear)
        self.assertAlmostEqual(front[0].high[1], inner_front)
        self.assertAlmostEqual(rear[0].low[1], inner_rear)
        self.assertAlmostEqual(rear[0].high[1], depth + t / 2 + .04)
        # The 2.2 m sidewalk band and outside route stay clear; the base sits
        # on the sidewalk top (z=0) and does not cut through it.
        outside = dict(building.routes)["outside"]
        self.assertEqual(outside, [(.5, -2, 0), (w - .5, -2, 0)])
        self.assertGreater(min(box.low[1] for box in front)
                           - min(p[1] for p in outside), 1.5)
        self.assert_facade_relief_clear(building)

    def test_masonry_walkup_windows_are_tall_portrait_casements(self):
        building = generate_building(building_type="walkup", profile="masonry",
                                     floors=4, seed=17)
        wall_face = -building.t / 2
        shell = [box for box in building.chunks["shell"] if isinstance(box, Box)]
        for floor in range(building.floors):
            z = floor * building.h
            front = next(wall for wall in building.walls if wall["id"] == f"front{floor}")
            windows = [opening for opening in front["openings"]
                       if opening[4] == "window"]
            self.assertEqual(len(windows), 4)
            for a, b, low, high, _ in windows:
                # Concept-A portrait casement: 1.25 m wide x 1.65 m high
                # (1:1.32), sill 0.90 m, head 2.55 m; never square/wide.
                self.assertAlmostEqual(b - a, 1.25)
                self.assertAlmostEqual(low, .90)
                self.assertAlmostEqual(high, 2.55)
                self.assertAlmostEqual((high - low) / (b - a), 1.32)
                # Full-height smoked glass covers the whole opening without a
                # gap (the wall grid may split it at another opening's height).
                glass = [box for box in shell if box.material == "smoked_glass"
                         and abs(box.low[0] - a) < 1e-6 and abs(box.high[0] - b) < 1e-6
                         and box.low[2] >= z + low - 1e-6
                         and box.high[2] <= z + high + 1e-6]
                self.assertTrue(glass, f"missing glass at floor {floor} {a}-{b}")
                pieces = sorted((box.low[2], box.high[2]) for box in glass)
                self.assertAlmostEqual(pieces[0][0], z + low)
                self.assertAlmostEqual(pieces[-1][1], z + high)
                for (_, high_z), (low_z, _) in zip(pieces, pieces[1:]):
                    self.assertAlmostEqual(high_z, low_z, delta=1e-6)
                # Dark pine frame: 0.05 m stiles/rails, centered 0.04 m mullion,
                # and no horizontal crossbar splitting the tall panes.
                frame = [box for box in shell if box.material == "pine_metal"
                         and box.low[1] >= wall_face - .02
                         and box.high[1] <= wall_face + .06
                         and box.high[0] > a - .001 and box.low[0] < b + .001
                         and box.high[2] > z + low - .001 and box.low[2] < z + high + .001
                         and not (box.high[2] <= z + low + 1e-5
                                  or box.low[2] >= z + high - 1e-5
                                  or box.high[0] <= a + 1e-5
                                  or box.low[0] >= b - 1e-5)]
                stiles = [box for box in frame
                          if box.high[2] - box.low[2] > 1.5
                          and box.high[0] - box.low[0] <= .051]
                self.assertGreaterEqual(len(stiles), 3)
                self.assertTrue(all(abs(box.high[0] - box.low[0] - .05) < .001
                                    for box in stiles
                                    if abs((box.low[0] + box.high[0]) / 2
                                           - (a + b) / 2) > .1))
                mullion = [box for box in stiles
                           if abs(box.high[0] - box.low[0] - .04) < .001]
                self.assertEqual(len(mullion), 1)
                self.assertAlmostEqual((mullion[0].low[0] + mullion[0].high[0]) / 2,
                                       (a + b) / 2)
                crossbars = [box for box in frame
                             if box.high[0] - box.low[0] > .8
                             and box.high[2] - box.low[2] <= .06
                             and box.low[2] > z + low + .2
                             and box.high[2] < z + high - .2]
                self.assertEqual(crossbars, [])

    def test_masonry_walkup_street_planter_clears_outside_sidewalk_sweep(self):
        building = generate_building(building_type="walkup", profile="masonry", floors=4, seed=17)
        route = dict(building.routes)["outside"]
        self.assertEqual(route, [(.5, -2, 0), (building.w - .5, -2, 0)])
        low, high = building.walkup_street_planter
        self.assertLess(low[0], high[0])
        self.assertLess(low[1], high[1])
        self.assertLess(low[2], high[2])
        boxes = [box for box in building.chunks["shell"]
                 if isinstance(box, Box) and box.low == low and box.high == high]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].material, "basalt")
        soil = [box for box in building.chunks["shell"]
                if isinstance(box, Box) and box.material == "soil"
                and low[0] <= box.low[0] and box.high[0] <= high[0]
                and low[1] <= box.low[1] and box.high[1] <= high[1]
                and box.low[2] == high[2]]
        self.assertEqual(len(soil), 1)
        # The K-41 programmatic shrub replaces the placeholder foliage box,
        # sits grounded on the planter soil and stays inside the planter.
        shrub = next(placement for placement in building.vegetation
                     if placement.species == "shrub-rounded")
        shrub_low, shrub_high = shrub.bounds()
        self.assertAlmostEqual(shrub_low[2], soil[0].high[2], delta=1e-6)
        self.assertGreaterEqual(shrub_low[0], low[0])
        self.assertLessEqual(shrub_high[0], high[0])
        self.assertGreaterEqual(shrub_low[1], low[1])
        self.assertLessEqual(shrub_high[1], high[1])
        self.assertGreater(shrub_high[2], high[2] + .2)
        self.assertFalse(any(isinstance(item, Revolved) and item.material == "foliage"
                             for item in building.chunks["shell"]))
        # The planter remains visible on the sidewalk but stays out of the building
        # and out of the outside route's 0.11 m capsule sweep along y = -2.
        sidewalk_y = (-2.20, -.15)
        self.assertGreaterEqual(low[1], sidewalk_y[0])
        self.assertLessEqual(high[1], sidewalk_y[1])
        radius = .11
        self.assertFalse(low[1] < -2 + radius and high[1] > -2 - radius,
                         "planter overlaps the outside sweep's y interval")
        for start, end in zip(route, route[1:]):
            for index in range(101):
                t = index / 100
                x = start[0] + (end[0] - start[0]) * t
                y = start[1] + (end[1] - start[1]) * t
                dx = max(low[0] - x, 0, x - high[0])
                dy = max(low[1] - y, 0, y - high[1])
                self.assertGreater(math.hypot(dx, dy), radius,
                                   f"outside route sweep touches the planter at {(x, y)}")
                shrub_dx = max(shrub_low[0] - x, 0, x - shrub_high[0])
                shrub_dy = max(shrub_low[1] - y, 0, y - shrub_high[1])
                self.assertGreater(math.hypot(shrub_dx, shrub_dy), radius,
                                   f"outside route sweep touches the shrub at {(x, y)}")
        tree = next(placement for placement in building.vegetation
                    if placement.species == "broadleaf-young")
        tree_low, tree_high = tree.bounds()
        self.assertGreater(tree_low[1], sidewalk_y[0])
        self.assertLessEqual(tree_high[1], -.19)
        self.assertGreaterEqual(tree_low[2], .02)
        self.assertFalse(any(isinstance(item, Revolved) and item.material == "oak_door"
                             for item in building.chunks["shell"]))
        for placement in building.vegetation:
            loaded = load_species(placement.species)
            self.assertEqual(loaded.bounds, species_bounds(placement.species))
            self.assertTrue(any(group[0] == 1 and len(group[1]) > 100
                                for group in loaded.groups))
            self.assertTrue(LEAF_ATLAS.is_file())
            self.assertTrue(any(material.texture ==
                                "Vegetation/Materials/leaf-atlas.png"
                                for material in loaded.materials))
        self.assertEqual([placement.species for placement in building.vegetation],
                         ["broadleaf-young", "shrub-rounded"])
        records = building_metadata(building, [])["vegetation"]
        self.assertEqual([record["species"] for record in records],
                         ["broadleaf-young", "shrub-rounded"])
        self.assertTrue(all(record["source"].startswith(
            "Asset/Vegetation/ProceduralCatalog/") for record in records))

    def test_walkup_entrance_keeps_one_centered_interactive_leaf_and_clear_glazing(self):
        building = generate_building(building_type="walkup", floors=4, seed=17)
        entry = building.street_entries[0]
        center = (entry[0] + entry[1]) / 2
        street_leaves = [leaf for leaf in building.leaves if leaf.street]
        self.assertEqual([leaf.id for leaf in street_leaves], ["residential_entrance"])
        self.assertEqual([leaf.id for leaf in building.leaves].count("residential_entrance"), 1)
        self.assertEqual(len({leaf.id for leaf in building.leaves}), len(building.leaves))
        self.assertEqual(len(building.leaves),
                         sum(opening[4] == "door"
                             for wall in building.walls for opening in wall["openings"]))
        leaf = street_leaves[0]
        slab = next(part for part in leaf.parts if part.material == "oak_door")
        self.assertAlmostEqual((slab.low[0] + slab.high[0]) / 2, building.c)
        self.assertAlmostEqual((slab.low[0] + slab.high[0]) / 2, center)
        self.assertAlmostEqual(slab.high[0] - slab.low[0], 1.10)
        self.assertAlmostEqual(leaf.turn, math.pi / 2)
        # The "two extra doors" were static full-height opaque smoked-glass
        # sidelights.  The entrance must now use clear glazing framed by
        # mullions, with exactly one animated door record for the entrance.
        entrance_glass = [box for box in building.chunks["shell"]
                          if box.material == "glass"
                          and entry[0] <= box.low[0] and box.high[0] <= entry[1]
                          and box.low[2] < 2.5]
        self.assertGreaterEqual(len(entrance_glass), 3)
        opaque_panels = [box for box in building.chunks["shell"]
                         if box.material == "smoked_glass"
                         and box.low[1] < -.2 and box.high[1] > -.1
                         and box.low[0] < entry[1] and box.high[0] > entry[0]
                         and box.high[2] - box.low[2] > 1.8]
        self.assertEqual(opaque_panels, [])
        metadata = building_metadata(building, [])
        records = [record for record in metadata["door_animation"]["leaves"]
                   if record["id"] == "residential_entrance"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["interaction"], "residential_entrance")
        self.assertEqual(len(metadata["door_animation"]["leaves"]), len(building.leaves))

    def test_masonry_walkup_interior_is_furnished_without_blocking_routes_or_doors(self):
        expected = {
            "living": {"rug", "sofa", "coffee_table", "floor_lamp", "console", "wall_art"},
            "kitchen": {"fridge", "kitchen_counter", "sink", "hob", "hood", "upper_cabinet",
                        "dining_table", "dining_chair", "pendant"},
            "bath": {"bathtub", "toilet", "vanity", "basin", "mirror", "towel_rail", "towel",
                     "bath_mat"},
            "utility": {"laundry", "utility_sink", "utility_shelf", "storage"},
            "bedroom": {"bed", "nightstand", "dresser", "mirror", "wardrobe", "plant", "rug",
                        "wall_art"},
            "gallery": {"runner", "console", "plant", "wall_art"},
        }
        floor_decor = {"rug", "runner", "bath_mat", "wall_art", "mirror", "notice_board", "hooks",
                       "mailbox", "utility_shelf", "pendant", "wall_handrail", "hood",
                       "upper_cabinet", "towel_rail"}

        def rect_segment_distance(rect, start, end, samples=41):
            best = float("inf")
            for index in range(samples):
                t = index / (samples - 1)
                x = start[0] + (end[0] - start[0]) * t
                y = start[1] + (end[1] - start[1]) * t
                dx = max(rect[0] - x, 0, x - rect[2])
                dy = max(rect[1] - y, 0, y - rect[3])
                best = min(best, math.hypot(dx, dy))
            return best

        for seed in (17, 1):
            building = generate_building(building_type="walkup", floors=4, seed=seed)
            records = building.walkup_furniture
            self.assertGreater(len(records), 500)
            self.assertEqual(len(building.walkup_beds), 16)
            self.assertFalse({record["material"] for record in records} -
                             (set(COLORS) | set(SURFACES)))
            for floor in range(4):
                for unit in (0, 1):
                    for use, kinds in expected.items():
                        room = f"home{floor}_{unit}_{use}"
                        placed = {record["kind"] for record in records if record["room"] == room}
                        self.assertTrue(kinds <= placed, f"{room}: missing {kinds - placed}")
                landing = f"landing{floor}"
                common = {record["kind"] for record in records if record["room"] == landing}
                self.assertTrue({"wall_art", "console", "plant"} <= common)
                if floor == 0:
                    self.assertTrue({"runner", "bench", "hooks", "mailbox", "notice_board",
                                     "mirror"} <= common)
                else:
                    self.assertFalse({"bench", "mailbox", "notice_board"} & common)
            self.assertEqual(
                {(record["floor"], record["kind"]) for record in records
                 if record["room"].startswith("stair")},
                {(floor, "wall_handrail") for floor in range(3)})

            # Bed placements stay inside their bedrooms and separated for the pilot reuse.
            for floor in range(4):
                for unit in (0, 1):
                    pair = [bed for bed in building.walkup_beds
                            if bed["floor"] == floor and bed["unit"] == unit]
                    self.assertEqual(len(pair), 2)
                    self.assertGreaterEqual(pair[1]["bounds"][0] - pair[0]["bounds"][2], .3)
                    x0, y0, x1, y1 = pair[0]["bedroom"]
                    for bed in pair:
                        left, bottom, right, top = bed["bounds"]
                        self.assertTrue(x0 <= left < right <= x1 and y0 <= bottom < top <= y1)

        building = generate_building(building_type="walkup", floors=4, seed=17)
        rooms = {room["id"]: room["xy"] for room in building.rooms}
        walls = building.walls
        door_bounds = []
        for leaf in building.leaves:
            pivot = leaf.pivot
            for angle in (0.0, leaf.turn):
                ca, sa = math.cos(angle), math.sin(angle)
                xs, ys, zs = [], [], []
                for part in leaf.parts:
                    for x in (part.low[0], part.high[0]):
                        for y in (part.low[1], part.high[1]):
                            for z in (part.low[2], part.high[2]):
                                dx, dy = x - pivot[0], y - pivot[1]
                                xs.append(pivot[0] + dx * ca - dy * sa)
                                ys.append(pivot[1] + dx * sa + dy * ca)
                                zs.append(z)
                door_bounds.append((leaf.id, min(xs), min(ys), min(zs),
                                    max(xs), max(ys), max(zs)))
        for record in building.walkup_furniture:
            x0, y0, z0, x1, y1, z1 = record["bounds"]
            floor = record["floor"]
            zf = floor * building.h
            self.assertGreaterEqual(z0, zf - 1e-6, record)
            self.assertLessEqual(z1, zf + building.h + .3, record)
            if record["room"] in rooms:
                rx0, ry0, rx1, ry1 = rooms[record["room"]]
                self.assertTrue(rx0 + .05 <= x0 and ry0 + .05 <= y0 and
                                x1 <= rx1 - .05 and y1 <= ry1 - .05, record)
            for wall in walls:
                if abs(wall["z"] - zf) > 1e-6:
                    continue
                half = wall["thickness"] / 2
                if wall["axis"] == "x":
                    wx0, wx1 = wall["span"]
                    wy0, wy1 = wall["line"] - half, wall["line"] + half
                else:
                    wx0, wx1 = wall["line"] - half, wall["line"] + half
                    wy0, wy1 = wall["span"]
                self.assertFalse(
                    min(x1, wx1) - max(x0, wx0) > 1e-4 and
                    min(y1, wy1) - max(y0, wy0) > 1e-4 and
                    min(z1, zf + building.h) - max(z0, zf) > 1e-4,
                    f"{record['room']}/{record['kind']} intersects wall {wall['id']}")
                for oa, ob, low, high, opening in wall["openings"]:
                    if opening != "window":
                        continue
                    oz0, oz1 = zf + low, zf + high
                    if wall["axis"] == "x":
                        ox0, ox1 = oa, ob
                        oy0, oy1 = wall["line"] - .06, wall["line"] + .06
                    else:
                        ox0, ox1 = wall["line"] - .06, wall["line"] + .06
                        oy0, oy1 = oa, ob
                    self.assertFalse(
                        min(x1, ox1) - max(x0, ox0) > 1e-4 and
                        min(y1, oy1) - max(y0, oy0) > 1e-4 and
                        min(z1, oz1) - max(z0, oz0) > 1e-4,
                        f"{record['room']}/{record['kind']} blocks window on {wall['id']}")
            for door_id, dx0, dy0, dz0, dx1, dy1, dz1 in door_bounds:
                self.assertFalse(
                    min(x1, dx1) - max(x0, dx0) > 1e-4 and
                    min(y1, dy1) - max(y0, dy0) > 1e-4 and
                    min(z1, dz1) - max(z0, dz0) > 1e-4,
                    f"{record['room']}/{record['kind']} blocks {door_id}")
            if record["kind"] in floor_decor or z1 < zf + .20 or z0 > zf + 1.9:
                continue
            for name, points in building.routes:
                if not name.startswith(("walkup_flat", "all_stairs")):
                    continue
                for start, end in zip(points, points[1:]):
                    if abs(start[2] - zf) > 1e-6 or abs(end[2] - zf) > 1e-6:
                        continue
                    self.assertGreaterEqual(
                        rect_segment_distance((x0, y0, x1, y1), start, end), .18,
                        f"{record['room']}/{record['kind']} crowds {name}")

    def test_interior_fitout_is_limited_to_the_approved_masonry_walkup(self):
        concrete = generate_building(building_type="walkup", profile="concrete",
                                     floors=4, seed=17)
        self.assertFalse(hasattr(concrete, "walkup_furniture"))
        self.assertFalse(hasattr(concrete, "walkup_beds"))
        self.assertEqual(len(concrete.chunks["detail0"]), 1)
        self.assertEqual(len(concrete.chunks["detail1"]), 5)
        mixed = generate_building(building_type="mixed-use", profile="masonry",
                                  floors=5, seed=1)
        self.assertFalse(hasattr(mixed, "walkup_furniture"))
        market = generate_building(building_type="market-hall", profile="concrete",
                                   floors=2, seed=1, market_form="linear")
        self.assertFalse(hasattr(market, "walkup_furniture"))
        library = generate_building(building_type="library-hall", profile="concrete",
                                    floors=2, seed=1)
        self.assertFalse(hasattr(library, "walkup_furniture"))

    def test_walkup_rejects_unimplemented_variants(self):
        with self.assertRaisesRegex(ValueError, "exactly 4 floors"):
            generate_building(building_type="walkup", floors=5)
        with self.assertRaisesRegex(ValueError, "not implemented for walkup"):
            generate_building(building_type="walkup", floors=4, exhaust="roof-shafts")

    def test_party_walls_do_not_count_as_exterior_room_openings(self):
        units = {
            "edge": {(x, y) for x in range(6) for y in range(8)},
            "middle": {(x, y) for x in range(6, 12) for y in range(8)},
            "far_edge": {(x, y) for x in range(12, 18) for y in range(8)},
        }
        rooms = []
        for name, x0 in (("edge", 0), ("middle", 6), ("far_edge", 12)):
            rooms.extend((
                RoomZone("living", name, "living",
                         {(x, y) for x in range(x0, x0 + 3) for y in range(3)}),
                RoomZone("kitchen", name, "kitchen",
                         {(x, y) for x in range(x0 + 3, x0 + 4) for y in range(3)}),
                RoomZone("bedroom_1", name, "bedroom",
                         {(x, y) for x in range(x0 + 4, x0 + 6) for y in range(3)}),
                RoomZone("bedroom_2", name, "bedroom",
                         {(x, y) for x in range(x0, x0 + 2) for y in range(3, 8)}),
            ))
        exterior_air = {(x, -1) for x in range(18)} | {(-1, y) for y in range(8)}
        air_edges = [AirEdge(name, (x, 0), (0, -1), "exterior")
                     for name, x0 in (("edge", 0), ("middle", 6), ("far_edge", 12))
                     for x in range(x0, x0 + 6)]
        air_edges.extend(AirEdge("edge", (0, y), (-1, 0), "exterior")
                         for y in range(8))
        site = set().union(*units.values())
        report = assess_floorplate(
            units, rooms, air_edges=air_edges, exterior_air_cells=exterior_air,
            circulation_cells={(x, y) for x in range(18) for y in range(8, 10)},
            site_cells=site | {(x, y) for x in range(18) for y in range(8, 10)})
        middle_bedroom = next(room for room in report["rooms"]
                              if room["unit"] == "middle" and room["room"] == "bedroom_2")
        edge_bedroom = next(room for room in report["rooms"]
                            if room["unit"] == "edge" and room["room"] == "bedroom_2")
        self.assertFalse(middle_bedroom["opening_candidate"])
        self.assertTrue(edge_bedroom["opening_candidate"])
        self.assertIn("middle/bedroom_2", report["required_rooms_missing_opening_candidate"])

        false_party_window = AirEdge("middle", (6, 4), (-1, 0), "exterior")
        with self.assertRaisesRegex(ValueError, "cannot pass through"):
            assess_floorplate(units, rooms, air_edges=air_edges + [false_party_window],
                              exterior_air_cells=exterior_air,
                              site_cells=site | {(x, y) for x in range(18) for y in range(8, 10)})

    def test_sawtooth_side_slot_and_courtyard_can_supply_candidate_room_frontage(self):
        units = {
            "left": {(x, y) for x in range(6) for y in range(8)},
            "middle": {(x, y) for x in range(6, 12) for y in range(2, 10)},
            "right": {(x, y) for x in range(12, 18) for y in range(8)},
        }
        rooms = []
        for name, x0, y0 in (("left", 0, 0), ("middle", 6, 2), ("right", 12, 0)):
            rooms.extend((
                RoomZone("living", name, "living",
                         {(x, y) for x in range(x0, x0 + 3) for y in range(y0, y0 + 3)}),
                RoomZone("kitchen", name, "kitchen",
                         {(x, y) for x in range(x0 + 3, x0 + 4) for y in range(y0, y0 + 3)}),
                RoomZone("bedroom_1", name, "bedroom",
                         {(x, y) for x in range(x0 + 4, x0 + 6) for y in range(y0, y0 + 3)}),
                RoomZone("bedroom_2", name, "bedroom",
                         {(x, y) for x in range(x0, x0 + 2) for y in range(y0 + 3, y0 + 8)}),
            ))
        courtyard = {(5, y) for y in (8, 9)} | {(12, y) for y in (8, 9)}
        exterior_air = {(x, y0 - 1) for x0, y0 in ((0, 0), (6, 2), (12, 0))
                        for x in range(x0, x0 + 6)}
        air_edges = [AirEdge(name, (x, y0), (0, -1), "exterior")
                     for name, x0, y0 in (("left", 0, 0), ("middle", 6, 2), ("right", 12, 0))
                     for x in range(x0, x0 + 6)]
        air_edges.extend(AirEdge("middle", (6, y), (-1, 0), "courtyard", 2.)
                         for y in (8, 9))
        site = set().union(*units.values()) | courtyard
        report = assess_floorplate(
            units, rooms, air_edges=air_edges, exterior_air_cells=exterior_air,
            courtyard_cells=courtyard, site_cells=site,
            min_court_clear_width_m=1.8)
        middle_bedroom = next(room for room in report["rooms"]
                              if room["unit"] == "middle" and room["room"] == "bedroom_2")
        self.assertTrue(middle_bedroom["opening_candidate"])
        self.assertEqual(middle_bedroom["exposed_wall_m"]["courtyard"], 2.)

        rejected = assess_floorplate(
            units, rooms, air_edges=air_edges, exterior_air_cells=exterior_air,
            courtyard_cells=courtyard, site_cells=site,
            min_court_clear_width_m=2.5)
        rejected_bedroom = next(room for room in rejected["rooms"]
                                if room["unit"] == "middle" and room["room"] == "bedroom_2")
        self.assertFalse(rejected_bedroom["opening_candidate"])
        self.assertEqual(rejected_bedroom["rejected_narrow_courtyard_widths_m"], [2.])

    def test_courtyard_floorplate_opens_middle_room_and_reports_area_tradeoff(self):
        units = {"home": {(x, y) for x in range(6) for y in range(8)}}
        rooms = (
            RoomZone("living", "home", "living",
                     {(x, y) for x in range(3) for y in range(3)}),
            RoomZone("kitchen", "home", "kitchen",
                     {(x, y) for x in range(3, 4) for y in range(3)}),
            RoomZone("bedroom", "home", "bedroom",
                     {(x, y) for x in range(4, 6) for y in range(5, 8)}),
            RoomZone("bath", "home", "bath",
                     {(x, y) for x in range(2, 4) for y in range(5, 8)}),
        )
        courtyard = {(x, y) for x in range(6) for y in range(8, 14)}
        exterior_air = {(x, -1) for x in range(6)}
        air_edges = [AirEdge("home", (x, 0), (0, -1), "exterior") for x in range(6)]
        air_edges.extend(AirEdge("home", (x, 7), (0, 1), "courtyard", 6.)
                         for x in range(2, 6))
        report = assess_floorplate(
            units, rooms, air_edges=air_edges, exterior_air_cells=exterior_air,
            courtyard_cells=courtyard,
            circulation_cells={(x, y) for x in (-2, -1) for y in range(8)},
            site_cells=units["home"] | courtyard |
            {(x, y) for x in (-2, -1) for y in range(8)})
        bedroom = next(room for room in report["rooms"] if room["room"] == "bedroom")
        self.assertTrue(report["hard_feasible"])
        self.assertTrue(bedroom["opening_candidate"])
        self.assertTrue(next(room for room in report["rooms"] if room["room"] == "bath")
                        ["natural_vent_candidate"])
        self.assertAlmostEqual(report["areas_m2"]["courtyard"], 36.)
        self.assertAlmostEqual(report["ratios"]["unit_share_of_occupied_floorplate"], .75)

    def test_floorplate_pareto_front_keeps_tradeoffs_without_hidden_weights(self):
        def candidate(name, kitchen, bath, unit_share, circulation, court, feasible=True):
            return {
                "name": name,
                "hard_feasible": feasible,
                "room_counts": {
                    "kitchens": 1, "kitchens_with_candidate": kitchen,
                    "bathrooms": 1, "bathrooms_with_natural_vent_candidate": bath,
                },
                "ratios": {
                    "unit_share_of_occupied_floorplate": unit_share,
                    "circulation_share_of_occupied_floorplate": circulation,
                    "courtyard_share_of_site": court,
                },
            }
        reports = (candidate("efficient", 1, 0, .9, .1, 0),
                   candidate("bright", 1, 1, .8, .1, .2),
                   candidate("blocked", 1, 1, 1., 0., 0., feasible=False))
        self.assertEqual(pareto_floorplates(reports), ["efficient", "bright"])

    def test_residential_study_prototypes_check_room_exposure_and_site_fit(self):
        bar = _evaluate_bar()
        sawtooth = _evaluate_sawtooth()
        courtyard = _evaluate_courtyard(_site_mask())
        self.assertIn("middle/bedroom_2",
                      bar["required_rooms_missing_opening_candidate"])
        self.assertTrue(sawtooth["hard_feasible"])
        self.assertTrue(courtyard["hard_feasible"])

        footprint = _courtyard_footprint_cells()
        self.assertTrue(footprint <= _site_mask())
        self.assertFalse(footprint <= {(x, y) for x in range(40) for y in range(32)})

    def assert_facade_relief_clear(self, building):
        walls = {wall["id"]: wall for wall in building.walls if wall["owner"] == "shell"}
        prefixes = {
            "front": [wall for wall in walls.values() if wall["id"].startswith("front")],
            "rear": [wall for wall in walls.values() if wall["id"].startswith("rear")],
            "side0": [wall for wall in walls.values()
                      if wall["id"].startswith("side") and wall["id"].endswith("_0")],
            "side1": [wall for wall in walls.values()
                      if wall["id"].startswith("side") and wall["id"].endswith("_1")],
        }
        depth = getattr(building, "depth", DEPTH)
        epsilon = 1e-5
        roof_overhang = .05 if getattr(building, "exterior_design", None) == \
            "warm_sandstone_pine" else 0
        kinds = set()
        for item in building.facade_relief:
            box = item["box"]
            kinds.add(item["kind"])
            self.assertTrue(all(high - low > epsilon for low, high in zip(box.low, box.high)),
                            f"degenerate facade box: {item}")
            self.assertGreaterEqual(box.low[2], -epsilon)
            self.assertLessEqual(box.high[2],
                                 building.floors * building.h + roof_overhang + epsilon)
            self.assertTrue(box.high[0] <= epsilon or box.low[0] >= building.w - epsilon or
                            box.high[1] <= epsilon or box.low[1] >= depth - epsilon,
                            f"{item['kind']} intrudes into the interior: {box}")
            label = item["wall"]
            targets = [walls[label]] if label in walls else prefixes.get(label, [])
            for wall in targets:
                along = ((box.low[0], box.high[0]) if wall["axis"] == "x"
                         else (box.low[1], box.high[1]))
                height = (box.low[2], box.high[2])
                for a, b, low, high, opening in wall["openings"]:
                    z = (wall["z"] + low, wall["z"] + high)
                    self.assertFalse(
                        along[0] < b - epsilon and a < along[1] - epsilon and
                        height[0] < z[1] - epsilon and z[0] < height[1] - epsilon,
                        f"{item['kind']} overlaps {wall['id']} {opening} {(a, b, low, high)}")
        return kinds

    def test_facade_grammar_adds_modular_relief_clear_of_openings(self):
        for building_type, options in (("mixed-use", {}), ("walkup", {"floors": 4}),
                                       ("market-hall", {"floors": 2})):
            for profile in ("masonry", "concrete"):
                with self.subTest(building_type=building_type, profile=profile):
                    building = generate_building(building_type=building_type,
                                                 profile=profile, seed=17, **options)
                    kinds = self.assert_facade_relief_clear(building)
                    if building_type == "walkup" and profile == "masonry":
                        self.assertTrue({"cornice", "belt_course", "plinth"} <= kinds)
                        self.assertFalse(kinds & {"corner_pier", "pilaster", "window_header",
                                                  "window_keystone"})
                    else:
                        self.assertTrue({"corner_pier", "cornice", "belt_course", "plinth",
                                         "pilaster", "window_header"} <= kinds)
                    relief = {item["box"] for item in building.facade_relief}
                    self.assertTrue(relief <= set(building.chunks["shell"]))
                    front_projection = min(
                        box.low[1] for item in building.facade_relief
                        if item["wall"] in ("front", "front0")
                        for box in [item["box"]])
                    self.assertLess(front_projection, -building.t / 2 - .04)

    def test_facade_grammar_is_seeded_and_varies_by_seed(self):
        first = generate_building(seed=17, profile="masonry")
        same = generate_building(seed=17, profile="masonry")
        other = generate_building(seed=18, profile="masonry")
        self.assertEqual(first.facade_relief, same.facade_relief)
        self.assertEqual(first.facade_style, same.facade_style)
        self.assertNotEqual(first.facade_relief, other.facade_relief)
        self.assertNotEqual(first.chunks["shell"], other.chunks["shell"])
        walkup = generate_building(building_type="walkup", seed=9)
        other_walkup_seed = generate_building(building_type="walkup", seed=10)
        self.assertEqual(walkup.facade_relief, other_walkup_seed.facade_relief)
        self.assertEqual(walkup.facade_style, other_walkup_seed.facade_style)
        styles = {tuple(sorted(generate_building(seed=seed).facade_style.items()))
                  for seed in range(8)}
        self.assertGreater(len(styles), 1)

    def test_facade_grammar_handles_narrow_and_edge_walls(self):
        for width, depth in ((.05, .20), (.30, 1.20), (.90, 1.50), (2.40, 3.00)):
            with self.subTest(width=width, depth=depth):
                building = Building(2, "masonry", width, seed=5)
                building.depth = depth
                for floor in range(building.floors):
                    z = floor * building.h
                    openings = ([(width * .35, width * .65, .5, 1.5, "window")]
                                if width >= .20 else [])
                    for wall_id, wall_axis, line, span in (
                        (f"front{floor}", "x", 0, (0, width)),
                        (f"rear{floor}", "x", depth, (0, width)),
                        (f"side{floor}_0", "y", 0, (0, depth)),
                        (f"side{floor}_1", "y", width, (0, depth)),
                    ):
                        building.walls.append(dict(
                            id=wall_id, axis=wall_axis, line=line, span=span, z=z,
                            thickness=building.t, openings=openings, owner="shell"))
                building.facade_grammar()
                kinds = self.assert_facade_relief_clear(building)
                self.assertIn("cornice", kinds)
                count = len(building.facade_relief)
                building.facade_grammar()
                self.assertEqual(len(building.facade_relief), count)

    def test_material_maps_share_cache_storage_across_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared = root / "shared"
            packages = (root / "first", root / "second")
            maps = [write_maps(package, "infill", None, shared_root=shared)
                    for package in packages]

            for tag in ("base", "normal", "mra"):
                shared_map = shared / "procedural" / f"city_infill_{tag}.png"
                self.assertTrue(os.path.samefile(maps[0][tag], shared_map))
                self.assertTrue(os.path.samefile(maps[1][tag], shared_map))
                self.assertEqual(maps[0][tag].read_bytes(), maps[1][tag].read_bytes())

            shared_map = shared / "procedural" / "city_infill_base.png"
            package_map = maps[1]["base"]
            package_map.unlink()
            package_map.write_bytes(b"stale")
            with self.assertRaises(FileExistsError):
                link_shared_file(shared_map, package_map, overwrite=False)
            self.assertEqual(package_map.read_bytes(), b"stale")
            link_shared_file(shared_map, package_map, overwrite=True)
            self.assertTrue(os.path.samefile(package_map, shared_map))

    def test_warm_material_tint_reuses_source_luminance_and_alpha(self):
        source = bytes((70, 45, 30, 255, 170, 110, 70, 255))
        tinted = _tint_asset_map(source, COLORS["warm_brick"])
        self.assertEqual(len(tinted), len(source))
        self.assertEqual(tinted[3::4], source[3::4])
        self.assertNotEqual(tinted, source)
        self.assertTrue(all(tinted[index] > tinted[index + 1] > tinted[index + 2]
                            for index in (0, 4)))

    def test_brick_family_shares_structure_normal_and_mra_backing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared = root / "shared"
            packages = (root / "first", root / "second")
            names = ("brick", "masonry", "warm_brick", "grey_brick")
            maps = [{name: write_maps(package, name, _stub_brick_sources,
                                      shared_root=shared)
                     for name in names} for package in packages]
            procedural = shared / "procedural"
            shared_normal = procedural / "brick_family_normal.png"
            shared_mra = procedural / "brick_family_mra.png"
            shared_structure = procedural / "brick_family_structure.png"
            self.assertTrue(shared_structure.is_file())

            for package_maps in maps:
                for name in names:
                    self.assertTrue(os.path.samefile(
                        package_maps[name]["normal"], shared_normal))
                    self.assertTrue(os.path.samefile(
                        package_maps[name]["mra"], shared_mra))
                    self.assertTrue(os.path.samefile(
                        package_maps[name]["base"],
                        procedural / f"brick_{BRICK_FAMILY[name]}_base.png"))
            # One shared normal, MRA, structure map and three recipe bases; no
            # per-material duplicate 512 textures in the shared cache.
            self.assertEqual(len(list(procedural.glob("*.png"))), 6)
            base_bytes = {name: maps[0][name]["base"].read_bytes() for name in names}
            self.assertEqual(base_bytes["brick"], base_bytes["masonry"])
            self.assertNotEqual(base_bytes["warm_brick"], base_bytes["grey_brick"])
            self.assertNotEqual(base_bytes["warm_brick"], base_bytes["brick"])
            self.assertNotEqual(base_bytes["grey_brick"], base_bytes["brick"])
            for name in names:
                self.assertEqual(maps[0][name]["base"].read_bytes(),
                                 maps[1][name]["base"].read_bytes())
                self.assertEqual(maps[0][name]["normal"].read_bytes(),
                                 maps[1][name]["normal"].read_bytes())
                self.assertEqual(maps[0][name]["mra"].read_bytes(),
                                 maps[1][name]["mra"].read_bytes())

    def test_brick_family_recipes_parameterize_base_without_color_mixing(self):
        size = 8
        structure = bytearray()
        for y in range(size):
            for x in range(size):
                tone = 210 if x % 4 == 0 else (95 if y < 4 else 150)
                structure.extend((tone, tone, tone, 255))
        structure = bytes(structure)
        warm, grey = (_apply_brick_recipe(structure, BRICK_RECIPES[name], size=size)
                      for name in ("warm_brick", "grey_brick"))

        def mean(rgba, channel):
            return sum(rgba[channel::4]) / (len(rgba) // 4)

        self.assertEqual(warm[3::4], structure[3::4])
        self.assertEqual(grey[3::4], structure[3::4])
        self.assertGreater(mean(warm, 0), mean(warm, 1))
        self.assertGreater(mean(warm, 1), mean(warm, 2))
        self.assertLess(abs(mean(grey, 0) - mean(grey, 1)), 16)
        self.assertGreater(mean(grey, 2), mean(grey, 0))
        self.assertLess(mean(grey, 0), mean(warm, 0) * .75)
        self.assertIsNone(brick_recipe("infill"))
        for name in ("brick", "masonry", "warm_brick", "grey_brick"):
            self.assertEqual(brick_recipe(name), BRICK_RECIPES[BRICK_FAMILY[name]])
            self.assertIn(name, SURFACES)
            self.assertIn(name, COLORS)

        flat_contrast = dict(BRICK_RECIPES["grey_brick"], contrast=1.0)
        strong_contrast = dict(BRICK_RECIPES["grey_brick"], contrast=2.4)
        flat = _apply_brick_recipe(structure, flat_contrast, size=size)
        strong = _apply_brick_recipe(structure, strong_contrast, size=size)
        self.assertNotEqual(flat, strong)
        self.assertGreater(max(strong[0::4]) - min(strong[0::4]),
                           max(flat[0::4]) - min(flat[0::4]))
        no_mortar = _apply_brick_recipe(
            structure, dict(BRICK_RECIPES["grey_brick"], mortar=None), size=size)
        no_wear = _apply_brick_recipe(
            structure, dict(BRICK_RECIPES["grey_brick"], wear=None), size=size)
        self.assertNotEqual(grey, no_mortar)
        self.assertNotEqual(grey, no_wear)
        self.assertEqual(_apply_brick_recipe(
            structure, BRICK_RECIPES["grey_brick"], size=size), grey)
