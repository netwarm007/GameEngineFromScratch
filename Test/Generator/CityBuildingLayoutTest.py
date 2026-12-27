import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
                                  and z + .6 <= box.high[2] <= z + .95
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
    @staticmethod
    def _wall_openings_by_face(building, wall_faces):
        result = {}
        for wall in building.walls:
            face = wall_faces.get(wall["id"])
            if face is None:
                continue
            floor = int(round(wall["z"] / building.h))
            result.setdefault(face, {})[floor] = [
                (a, b, wall["z"] + low, wall["z"] + high, kind)
                for a, b, low, high, kind in wall["openings"]]
        return result

    def _assert_facade_avoids_openings(self, building, wall_faces):
        openings = self._wall_openings_by_face(building, wall_faces)
        for record in building.facade["records"]:
            if record["kind"] in ("window_joinery", "window_transom_accent"):
                continue
            for floor, holes in openings.get(record["face"], {}).items():
                for a, b, c, d, kind in holes:
                    overlap_u = min(record["u"][1], b) - max(record["u"][0], a)
                    overlap_z = min(record["z"][1], d) - max(record["z"][0], c)
                    self.assertFalse(overlap_u > 1e-7 and overlap_z > 1e-7,
                                     f"{record['group']} covers {kind} on {record['face']} floor {floor}")

    def _assert_joinery_inside_openings(self, building, wall_faces):
        openings = self._wall_openings_by_face(building, wall_faces)
        for record in building.facade["records"]:
            if record["kind"] not in ("window_joinery", "window_transom_accent"):
                continue
            floor = int(record["group"].rsplit(".", 1)[1])
            holes = openings[record["face"]][floor]
            matches = [hole for hole in holes
                       if hole[0] - 1e-9 <= record["u"][0] and record["u"][1] <= hole[1] + 1e-9
                       and hole[2] - 1e-9 <= record["z"][0] and record["z"][1] <= hole[3] + 1e-9]
            self.assertTrue(matches, f"{record['group']} leaves its frozen opening")
            self.assertLessEqual(record["s"][1], -0.098 + 1e-9,
                                 f"{record['group']} projects out of the wall skin")
            self.assertGreaterEqual(record["s"][0], -.18 - 1e-9,
                                    f"{record['group']} leaves the wall thickness")
            if record["kind"] == "window_joinery":
                self.assertEqual(record["s"], (-.18, -.10))

    def test_frozen_public_hall_openings_follow_approved_tables(self):
        library = generate_building(building_type="library-hall", library_form="wing",
                                    profile="concrete", seed=17)
        wings = {f"{face}{floor}": face for face in
                 ("front", "left", "right", "rear", "wing_side", "recess") for floor in (0, 1)}
        tables = self._wall_openings_by_face(library, wings)

        def spans(face, floor):
            return [(round(a, 3), round(b, 3), round(c, 3), round(d, 3), kind)
                    for a, b, c, d, kind in sorted(tables[face][floor])]

        self.assertEqual(spans("front", 0), [
            (1.0, 4.0, .65, 2.4, "window"), (5.4, 8.6, 0.0, 2.45, "door"),
            (9.8, 12.4, .65, 2.4, "window"), (14.3, 16.9, .65, 2.4, "window"),
            (18.6, 20.8, .65, 2.4, "window")])
        self.assertEqual(spans("front", 1), [
            (1.0, 4.0, 3.85, 5.6, "window"), (5.5, 8.5, 3.85, 5.6, "window"),
            (10.5, 13.0, 3.85, 5.6, "window"), (14.3, 16.9, 3.85, 5.6, "window"),
            (18.6, 20.8, 3.85, 5.6, "window")])
        for floor in (0, 1):
            self.assertEqual([(a, b) for a, b, _, _, _ in sorted(tables["right"][floor])],
                             [(.8, 3.4), (3.9, 6.2), (7.0, 9.7)])
            self.assertEqual([(a, b) for a, b, _, _, _ in sorted(tables["rear"][floor])],
                             [(5.0, 7.9)])
            self.assertEqual([(a, b) for a, b, _, _, _ in sorted(tables["wing_side"][floor])],
                             [(11.0, 14.0)])
            self.assertEqual([(a, b) for a, b, _, _, _ in sorted(tables["recess"][floor])],
                             [(9.8, 12.4), (14.3, 16.9), (18.6, 20.8)])
            self.assertEqual(tables["left"][floor], [])
        for face in tables:
            for floor, holes in tables[face].items():
                for a, b, c, d, kind in holes:
                    self.assertTrue(c == 0 or abs(c - (floor * 3.2 + .65)) < 1e-9)
                    self.assertTrue(d == 2.2 or d == 2.45 or abs(d - (floor * 3.2 + 2.4)) < 1e-9)
                    # Revised front openings clear the x=4.5 partition wall (0.20 thick)
                    # and the F1 x=10 quiet-room partition by at least 0.2 m.
                    if face == "front" and a < 4.6 and b > 4.4:
                        self.fail("front opening crosses x=4.5 partition")
                    if face == "front":
                        self.assertTrue(b <= 4.2 + 1e-9 or a >= 4.8 - 1e-9)
                    if face == "front" and floor == 1:
                        self.assertTrue(b <= 9.7 + 1e-9 or a >= 10.3 - 1e-9)

        def spans_market(table, face, floor):
            return [(round(a, 3), round(b, 3), round(c, 3), round(d, 3), kind)
                    for a, b, c, d, kind in sorted(table[face][floor])]

        market = generate_building(building_type="market-hall", market_form="linear",
                                   profile="concrete", seed=17)
        walls = {f"{face}{floor}": face for face in ("front", "left", "right", "rear")
                 for floor in (0, 1)}
        tables = self._wall_openings_by_face(market, walls)
        self.assertEqual(spans_market(tables, "front", 0), [
            (1.6, 2.9, 0.0, 2.2, "door"), (4.9, 6.7, .65, 2.4, "window"),
            (7.4, 10.6, 0.0, 2.45, "door"), (11.5, 14.5, .65, 2.4, "window"),
            (15.0, 17.2, .65, 2.4, "window")])
        self.assertEqual(spans_market(tables, "front", 1), [
            (1.0, 4.0, 3.85, 5.6, "window"), (4.9, 6.5, 3.85, 5.6, "window"),
            (7.5, 10.5, 3.85, 5.6, "window"), (11.5, 14.5, 3.85, 5.6, "window"),
            (15.0, 17.2, 3.85, 5.6, "window")])
        for floor in (0, 1):
            for face in ("left", "right", "rear"):
                self.assertEqual(tables[face][floor], [])
        for face in ("front",):
            for floor, holes in tables[face].items():
                for a, b, c, d, kind in holes:
                    if floor == 0:
                        self.assertTrue(b <= 4.2 + 1e-9 or a >= 4.8 - 1e-9)

    def test_frozen_public_structure_keeps_library_columns_and_market_column_free(self):
        library = generate_building(building_type="library-hall", profile="concrete", seed=17)
        self.assertEqual((library.floors, library.profile, library.h, library.t), (2, "concrete", 3.2, .20))
        self.assertEqual(library.rules["slab"], .28)
        self.assertEqual(library.footprint_rects, [(0, 0, 21.6, 10.4), (0, 10.4, 8.4, 15.6)])
        for floor in (0, 1):
            z = floor * library.h
            columns = [box for box in library.chunks[f"floor{floor}"]
                       if abs(box.high[0] - box.low[0] - .32) < 1e-9
                       and abs(box.high[1] - box.low[1] - .32) < 1e-9
                       and abs(box.high[2] - box.low[2] - 3.2) < 1e-9
                       and abs(box.low[2] - z) < 1e-9]
            self.assertEqual(len(columns), 8)
            self.assertEqual({(round((b.low[0] + b.high[0]) / 2, 3),
                               round((b.low[1] + b.high[1]) / 2, 3)) for b in columns},
                             {(x, y) for x in (4.5, 9.0, 13.5, 18.0) for y in (3.0, 9.8)})
        self.assertEqual(len(library.stairs), 1)
        self.assertTrue(all(b["kind"] != "column" for b in library.facade["records"]))

        market = generate_building(building_type="market-hall", market_form="linear",
                                   profile="concrete", seed=17)
        self.assertEqual((market.floors, market.profile, market.h, market.t), (2, "concrete", 3.2, .20))
        self.assertEqual(market.footprint_rects, [(0, 0, 18.0, 15.6)])
        for chunk, boxes in market.chunks.items():
            columns = [box for box in boxes
                       if abs(box.high[0] - box.low[0] - .32) < 1e-9
                       and abs(box.high[1] - box.low[1] - .32) < 1e-9
                       and abs(box.high[2] - box.low[2] - 3.2) < 1e-9]
            self.assertEqual(columns, [], f"unexpected column in {chunk}")
        self.assertEqual(len(market.stairs), 1)
        self.assertTrue(all(record["kind"] == "pier" and record["face"] in ("front", "left", "right", "rear")
                            for record in market.facade["records"]
                            if record["kind"] in ("pier", "pilaster")))

    def test_library_facade_matches_frozen_reading_court(self):
        building = generate_building(building_type="library-hall", library_form="wing",
                                     profile="concrete", seed=17)
        facade = building.facade
        self.assertEqual(facade["system"], "L-01 Reading Court")
        self.assertEqual(facade["summary"]["max_applied_projection_m"], .09)
        records = facade["records"]
        self.assertTrue(all(r["projection"] <= .09 + 1e-9 for r in records))
        self.assertTrue(all(r["material"] in SURFACES for r in records))
        counts = facade["summary"]["counts"]
        self.assertEqual(counts["window_surround"]["groups"], 25)
        self.assertEqual(counts["window_joinery"]["groups"], 25)
        self.assertEqual(counts["pilaster"]["groups"], 16)
        self.assertEqual(counts["batten_panel"]["groups"], 6)
        self.assertEqual(sum(1 for r in records if r["kind"] == "corner_board"), 10)
        self.assertEqual(sum(1 for r in records if r["kind"] == "batten_panel"), 78)
        pilasters = [r for r in records if r["kind"] == "pilaster"]
        by_face = {}
        for record in pilasters:
            by_face.setdefault(record["face"], set()).add(round((record["u"][0] + record["u"][1]) / 2, 3))
            self.assertEqual((round(record["z"][0], 3), round(record["z"][1], 3)), (.45, 5.95))
            self.assertEqual((round(record["u"][1] - record["u"][0], 3), round(record["s"][1], 3)), (.4, .07))
        self.assertEqual(by_face, {
            "front": {4.5, 9.0, 13.5, 18.0}, "left": {2.6, 5.2, 7.8, 10.4, 13.0},
            "rear": {1.5, 4.5}, "wing_side": {14.75}, "recess": {9.0, 13.5, 18.0},
            "right": {6.6}})
        trims = [r for r in records if r["kind"] == "door_trim"]
        self.assertEqual(sorted((r["label"], tuple(round(v, 3) for v in r["u"]),
                                 tuple(round(v, 3) for v in r["z"]), round(r["projection"], 3))
                                for r in trims), [
            ("D0_head", (5.40, 8.60), (2.45, 2.57), .083),
            ("D0_left", (5.28, 5.40), (0.0, 2.57), .05),
            ("D0_right", (8.60, 8.72), (0.0, 2.57), .05)])
        sign = next(r for r in records if r["kind"] == "sign_panel")
        self.assertEqual((sign["u"], sign["z"], sign["projection"]), ((5.30, 8.70), (2.60, 2.90), .04))
        plaque = next(r for r in records if r["kind"] == "plaque")
        self.assertEqual((plaque["u"], plaque["z"], plaque["projection"]), ((8.82, 9.18), (1.25, 1.75), .073))
        for record in records:
            if record["kind"] == "cornice":
                self.assertEqual((record["z"], record["projection"]), ((5.95, 6.22), .09))
            if record["kind"] == "plinth":
                self.assertEqual((record["z"][0], record["z"][1], record["projection"]), (0.0, .45, .05))
            if record["kind"] == "render":
                self.assertTrue(.45 - 1e-9 <= record["z"][0] and record["z"][1] <= 5.95 + 1e-9)
                self.assertEqual(record["projection"], .02)
            if record["kind"] == "batten_panel":
                self.assertTrue(3.85 - 1e-9 <= record["z"][0] and record["z"][1] <= 5.60 + 1e-9)
                self.assertTrue(record["projection"] <= .045 + 1e-9)
        for record in records:
            if record["kind"] == "stringcourse":
                self.assertEqual((record["z"], record["projection"]), ((2.62, 2.86), .05))
                if record["face"] == "front":
                    self.assertTrue(record["u"][1] <= 5.25 + 1e-9 or record["u"][0] >= 8.75 - 1e-9)
        # Window mullions follow the frozen schedule: ceil(width/0.90)-1.
        schedule = {"W1": 3, "W5": 3, "W6": 3, "S1": 3, "B1": 3,
                    "W2": 2, "W3": 2, "W8": 2, "R1": 2, "C1": 2, "C2": 2,
                    "W7": 2, "R3": 2, "R2": 2, "W4": 2, "W9": 2, "C3": 2}
        by_group = {}
        for record in records:
            if record["kind"] == "window_joinery":
                by_group.setdefault(record["group"], []).append(record)
        self.assertEqual(len(by_group), 25)
        for group, boxes in by_group.items():
            label = boxes[0]["label"]
            verticals = [b for b in boxes
                         if abs((b["u"][1] - b["u"][0]) - .05) < 1e-9
                         and b["z"][1] - b["z"][0] > .05]
            self.assertEqual(len(verticals), 2 * schedule[label], group)
            transoms = [b for b in boxes if abs((b["z"][1] - b["z"][0]) - .05) < 1e-9
                        and b["u"][1] - b["u"][0] > .5]
            self.assertEqual(len(transoms), 1, group)
            floor = int(group.rsplit(".", 1)[1])
            expected_transom = (1.90, 1.95) if floor == 0 else (5.10, 5.15)
            self.assertEqual(tuple(round(v, 3) for v in transoms[0]["z"]), expected_transom)
        wings = {f"{face}{floor}": face for face in
                 ("front", "left", "right", "rear", "wing_side", "recess") for floor in (0, 1)}
        self._assert_facade_avoids_openings(building, wings)
        self._assert_joinery_inside_openings(building, wings)
        metadata = json.loads(json.dumps(building_metadata(building, [])))
        self.assertEqual(metadata["facade"]["system"], "L-01 Reading Court")
        self.assertIn("notes", metadata["facade"])

    def test_market_facade_matches_frozen_stall_arcade(self):
        building = generate_building(building_type="market-hall", market_form="linear",
                                     profile="concrete", seed=17)
        walls = {f"{face}{floor}": face for face in ("front", "left", "right", "rear")
                 for floor in (0, 1)}
        tables = self._wall_openings_by_face(building, walls)
        for floor in (0, 1):
            for face in ("left", "right", "rear"):
                self.assertEqual(tables[face][floor], [])
        facade = building.facade
        self.assertEqual(facade["system"], "M-01 Stall Arcade")
        self.assertEqual(facade["summary"]["max_applied_projection_m"], .09)
        records = facade["records"]
        self.assertTrue(all(r["projection"] <= .09 + 1e-9 for r in records))
        self.assertTrue(all(r["material"] in SURFACES for r in records))
        counts = facade["summary"]["counts"]
        self.assertEqual(counts["window_surround"]["groups"], 8)
        self.assertEqual(counts["window_joinery"]["groups"], 8)
        self.assertEqual(counts["pier"]["groups"], 17)
        self.assertEqual(counts["blind_frame"]["groups"], 16)
        self.assertEqual(sum(1 for r in records if r["kind"] == "corner_board"), 8)
        piers = [r for r in records if r["kind"] == "pier"]
        by_face = {}
        for record in piers:
            by_face.setdefault(record["face"], set()).add(
                (round((record["u"][0] + record["u"][1]) / 2, 3),
                 round(record["u"][1] - record["u"][0], 3)))
            self.assertIn((round(record["z"][0], 3), round(record["z"][1], 3)),
                          ((.45, 2.95), (2.95, 5.95)))
            self.assertEqual(round(record["projection"], 3), .07)
        self.assertEqual(by_face, {
            "front": {(4.45, .4), (7.0, .2), (11.05, .4), (14.75, .2)},
            "left": {(3.0, .5), (6.0, .5), (9.0, .5), (12.0, .5)},
            "right": {(3.0, .5), (6.0, .5), (9.0, .5), (12.0, .5)},
            "rear": {(3.0, .5), (6.0, .5), (9.0, .5), (12.0, .5), (15.0, .5)}})
        frames_by_face = {}
        frames = {}
        for record in records:
            if record["kind"] == "blind_frame":
                frames.setdefault(record["group"], []).append(record)
        for group, boxes in frames.items():
            center = (min(b["u"][0] for b in boxes) + max(b["u"][1] for b in boxes)) / 2
            width = max(b["u"][1] for b in boxes) - min(b["u"][0] for b in boxes)
            frames_by_face.setdefault(boxes[0]["face"], set()).add(round(center, 3))
            self.assertAlmostEqual(width, 2.0)
        self.assertEqual(frames_by_face["left"], {1.5, 4.5, 7.5, 10.5, 13.8})
        self.assertEqual(frames_by_face["right"], {1.5, 4.5, 7.5, 10.5, 13.8})
        self.assertEqual(frames_by_face["rear"], {1.5, 4.5, 7.5, 10.5, 13.5, 16.5})
        for record in records:
            if record["kind"] == "blind_frame":
                self.assertTrue(3.75 - 1e-9 <= record["z"][0] and record["z"][1] <= 5.50 + 1e-9)
                self.assertEqual(round(record["projection"], 3), .045)
            if record["kind"] == "brick_veneer":
                self.assertTrue(.45 - 1e-9 <= record["z"][0] and record["z"][1] <= 2.95 + 1e-9)
                self.assertEqual(round(record["projection"], 3), .03)
            if record["kind"] == "render":
                self.assertTrue(3.35 - 1e-9 <= record["z"][0] and record["z"][1] <= 5.95 + 1e-9)
                self.assertEqual(round(record["projection"], 3), .02)
            if record["kind"] == "stringcourse":
                self.assertEqual((record["z"], round(record["projection"], 3)), ((2.95, 3.35), .059))
            if record["kind"] == "stringcourse_stripe":
                self.assertEqual((record["z"], round(record["projection"], 3)), ((3.05, 3.13), .06))
            if record["kind"] == "cornice":
                self.assertEqual((record["z"], record["projection"]), ((5.95, 6.22), .09))
            if record["kind"] == "trade_plate":
                self.assertEqual((record["z"][0], record["z"][1], round(record["projection"], 3)),
                                 (1.25, 1.65, .085))
        front_plinth = sorted((r["u"][0], r["u"][1]) for r in records
                              if r["kind"] == "plinth" and r["face"] == "front")
        self.assertEqual(front_plinth, [(0.0, 1.5), (3.0, 7.25), (10.75, 18.0)])
        sign = next(r for r in records if r["kind"] == "sign_panel")
        self.assertEqual((sign["u"], sign["z"], sign["projection"]), ((7.30, 10.70), (2.60, 2.90), .04))
        service = next(r for r in records if r["kind"] == "service_plate")
        self.assertEqual((service["u"], service["z"], service["projection"]),
                         ((1.65, 2.85), (2.35, 2.65), .06))
        trims = [r for r in records if r["kind"] == "door_trim"]
        self.assertEqual(sorted((r["label"], round(r["projection"], 3)) for r in trims), [
            ("D1_head", .06), ("D1_left", .06), ("D1_right", .06),
            ("S0_head", .045), ("S0_left", .045), ("S0_right", .045)])
        plates = {r["label"]: r for r in records if r["kind"] == "trade_plate"}
        self.assertEqual(set(plates), {"P1:produce", "P2:crafts"})
        self.assertEqual((tuple(round(v, 3) for v in plates["P1:produce"]["u"]),
                          plates["P1:produce"]["material"]), ((4.30, 4.60), "produce_green"))
        self.assertEqual((tuple(round(v, 3) for v in plates["P2:crafts"]["u"]),
                          plates["P2:crafts"]["material"]), ((10.90, 11.20), "shop_sign"))
        # Mullion schedule: floor(width/1.10).
        schedule = {"M1": 1, "M5": 1, "M2": 2, "M4": 2, "M6": 2, "M7": 2, "M3": 2, "M8": 2}
        by_group = {}
        for record in records:
            if record["kind"] == "window_joinery":
                by_group.setdefault(record["group"], []).append(record)
        self.assertEqual(len(by_group), 8)
        for group, boxes in by_group.items():
            label = boxes[0]["label"]
            verticals = [b for b in boxes
                         if abs((b["u"][1] - b["u"][0]) - .05) < 1e-9
                         and b["z"][1] - b["z"][0] > .05]
            self.assertEqual(len(verticals), 2 * schedule[label], group)
            transoms = [b for b in boxes if abs((b["z"][1] - b["z"][0]) - .05) < 1e-9
                        and b["u"][1] - b["u"][0] > .5]
            self.assertEqual(len(transoms), 1, group)
            floor = int(group.rsplit(".", 1)[1])
            expected_transom = (2.05, 2.10) if floor == 0 else (5.25, 5.30)
            self.assertEqual(tuple(round(v, 3) for v in transoms[0]["z"]), expected_transom)
        self.assertEqual(sum(1 for r in records if r["kind"] == "window_transom_accent"), 8)
        self._assert_facade_avoids_openings(building, walls)
        self._assert_joinery_inside_openings(building, walls)
        metadata = json.loads(json.dumps(building_metadata(building, [])))
        self.assertEqual(metadata["facade"]["system"], "M-01 Stall Arcade")
        custom = generate_building(building_type="market-hall", market_form="linear",
                                   profile="concrete", market_trades=("books", "produce", "dry_goods", "books"),
                                   seed=17)
        custom_plates = {r["label"]: r["material"] for r in custom.facade["records"]
                         if r["kind"] == "trade_plate"}
        self.assertEqual(custom_plates, {"P1:books": "bed_cover", "P2:dry_goods": "produce_yellow"})

    def test_facade_variants_stay_inside_envelope_and_profiles_stay_separate(self):
        for form in ("wing", "compact"):
            for width in (14.4, 18.0, 21.6, 24.0, 28.8):
                with self.subTest(form=form, width=width):
                    building = generate_building(building_type="library-hall", library_form=form,
                                                 library_width=width, lot_width=width,
                                                 profile="concrete", seed=17)
                    self.assertIsNotNone(building.facade)
                    self.assertTrue(all(r["projection"] <= .09 + 1e-9
                                        for r in building.facade["records"]))
                    self.assertTrue(all(r["material"] in SURFACES
                                        for r in building.facade["records"]))
                    self._assert_joinery_inside_openings(
                        building, {f"{face}{floor}": face for face in
                                   ("front", "left", "right", "rear",
                                    "wing_side" if form == "wing" else "right_rear",
                                    "recess" if form == "wing" else "wing_side")
                                   for floor in (0, 1) if f"{face}{floor}" in
                                   {w["id"] for w in building.walls}})
        for kind, options in (("library-hall", {}), ("market-hall", {"market_form": "linear"})):
            masonry = generate_building(building_type=kind, profile="masonry", **options)
            self.assertFalse(hasattr(masonry, "facade"))
            self.assertNotIn("facade", building_metadata(masonry, []))
            concrete = generate_building(building_type=kind, profile="concrete", **options)
            self.assertTrue(hasattr(concrete, "facade"))
            self.assertIn("facade", building_metadata(concrete, []))

    @staticmethod
    def _front_door_hardware(building):
        records = building.facade["records"]
        shell = building.chunks["shell"]
        # Facade boxes are appended one-per-record after all authored geometry.
        authored = shell[:-len(records)] if records else shell
        return [box for box in authored
                if box.material in ("steel", "metal", "door_wood")
                and box.low[0] < building.w and box.high[0] > 0
                and box.low[1] < .25 and box.high[1] > -.4
                and box.low[2] >= -.01]

    @staticmethod
    def _leaf_pose_boxes(leaf, fraction):
        boxes = []
        for part in leaf.parts:
            if leaf.slide:
                lo = (part.low[0] + fraction * leaf.slide, *part.low[1:])
                hi = (part.high[0] + fraction * leaf.slide, *part.high[1:])
            elif leaf.slide_z:
                lo = (*part.low[:2], part.low[2] + fraction * leaf.slide_z)
                hi = (*part.high[:2], part.high[2] + fraction * leaf.slide_z)
            elif leaf.turn:
                angle = fraction * leaf.turn
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                xs, ys = [], []
                for x in (part.low[0], part.high[0]):
                    for y in (part.low[1], part.high[1]):
                        dx, dy = x - leaf.pivot[0], y - leaf.pivot[1]
                        xs.append(leaf.pivot[0] + dx * cos_a - dy * sin_a)
                        ys.append(leaf.pivot[1] + dx * sin_a + dy * cos_a)
                lo = (min(xs), min(ys), part.low[2])
                hi = (max(xs), max(ys), part.high[2])
            else:
                lo, hi = part.low, part.high
            boxes.append(Box(lo, hi, part.material))
        return boxes

    @staticmethod
    def _boxes_overlap(first, second, tolerance=1e-7):
        return all(min(first.high[i], second.high[i]) - max(first.low[i], second.low[i]) > tolerance
                   for i in range(3))

    @staticmethod
    def _sweep_part_bounds(part, *, slide=0, slide_z=0, turn=0, pivot=(0, 0, 0)):
        """Exact swept AABB of one authored box over the full leaf motion.

        Axis-aligned translation gives the exact swept box. For rotation about
        the vertical pivot axis, x/y are bounded analytically over the closed
        angle interval using all corners and every derivative-zero angle, so
        no intermediate pose is sampled or missed.
        """
        if slide:
            return Box((min(part.low[0], part.low[0] + slide), part.low[1], part.low[2]),
                       (max(part.high[0], part.high[0] + slide), part.high[1], part.high[2]),
                       part.material)
        if slide_z:
            return Box((part.low[0], part.low[1], min(part.low[2], part.low[2] + slide_z)),
                       (part.high[0], part.high[1], max(part.high[2], part.high[2] + slide_z)),
                       part.material)
        if turn:
            low_angle, high_angle = sorted((0.0, turn))
            angles = {low_angle, high_angle}
            for x in (part.low[0], part.high[0]):
                for y in (part.low[1], part.high[1]):
                    dx, dy = x - pivot[0], y - pivot[1]
                    for base in (math.atan2(-dy, dx), math.atan2(dx, dy)):
                        for shift in (-2, -1, 0, 1, 2):
                            candidate = base + shift * math.pi
                            if low_angle < candidate < high_angle:
                                angles.add(candidate)
            xs, ys = [], []
            for angle in angles:
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                for x in (part.low[0], part.high[0]):
                    for y in (part.low[1], part.high[1]):
                        dx, dy = x - pivot[0], y - pivot[1]
                        xs.append(pivot[0] + dx * cos_a - dy * sin_a)
                        ys.append(pivot[1] + dx * sin_a + dy * cos_a)
            return Box((min(xs), min(ys), part.low[2]),
                       (max(xs), max(ys), part.high[2]), part.material)
        return Box(part.low, part.high, part.material)

    def test_public_hall_door_hardware_clears_facade_in_every_pose(self):
        cases = (
            ("library-hall", {}, {"library_entry"}),
            ("market-hall", {"market_form": "linear"}, {"market_entry", "market_service_entry"}))
        for kind, options, interactions in cases:
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete", seed=17, **options)
                records = building.facade["records"]
                facade_boxes = [Box(r["low"], r["high"], r["material"]) for r in records]
                fixed = self._front_door_hardware(building)
                self.assertTrue(fixed)
                hardware = [("fixed", box) for box in fixed]
                leaves = [leaf for leaf in building.leaves if leaf.interaction_id in interactions]
                self.assertTrue(leaves)
                for leaf in leaves:
                    for fraction in (0, .25, .5, .75, 1):
                        for box in self._leaf_pose_boxes(leaf, fraction):
                            hardware.append((f"{leaf.id}@{fraction}", box))
                for source, box in hardware:
                    for record, facade_box in zip(records, facade_boxes):
                        self.assertFalse(
                            self._boxes_overlap(box, facade_box),
                            f"{kind}: {source} intersects facade {record['group']} ({record['kind']})")

    def test_library_track_and_market_shutter_clear_trims_and_signs(self):
        library = generate_building(building_type="library-hall", library_form="wing",
                                    profile="concrete", seed=17)
        records = library.facade["records"]
        header = next(box for box in self._front_door_hardware(library)
                      if abs(box.low[2] - 2.45) < 1e-9 and abs(box.high[2] - 2.57) < 1e-9)
        self.assertEqual((header.low[0], header.high[0]), (5.40, 8.60))
        sign_box = next(Box(r["low"], r["high"], r["material"]) for r in records
                        if r["kind"] == "sign_panel")
        self.assertLessEqual(header.high[2], sign_box.low[2] + 1e-9)
        for record in records:
            box = Box(record["low"], record["high"], record["material"])
            if record["kind"] in ("door_trim", "sign_panel", "pilaster", "window_surround",
                                  "render", "stringcourse", "plinth"):
                self.assertFalse(self._boxes_overlap(header, box),
                                 f"library header overlaps {record['group']}")
        head_trim = next(r for r in records if r["label"] == "D0_head")
        self.assertAlmostEqual(head_trim["s"][0], .072, places=9)
        self.assertAlmostEqual(head_trim["s"][1], .083, places=9)
        self.assertAlmostEqual(head_trim["s"][0], -library.t / 2 - header.low[1], places=9)
        plaque = next(Box(r["low"], r["high"], r["material"]) for r in records
                      if r["kind"] == "plaque")
        for leaf in [leaf for leaf in library.leaves if leaf.interaction_id == "library_entry"]:
            for fraction in (0, .25, .5, .75, 1):
                for box in self._leaf_pose_boxes(leaf, fraction):
                    self.assertFalse(self._boxes_overlap(box, plaque),
                                     f"library plaque intersects {leaf.id} at {fraction}")

        market = generate_building(building_type="market-hall", market_form="linear",
                                   profile="concrete", seed=17)
        records = market.facade["records"]
        housing = next(box for box in self._front_door_hardware(market)
                       if abs(box.low[2] - 2.45) < 1e-9)
        self.assertEqual((housing.low[0], housing.high[0]), (7.25, 10.75))
        self.assertAlmostEqual(housing.high[2], 2.60, places=9)
        sign_box = next(Box(r["low"], r["high"], r["material"]) for r in records
                        if r["kind"] == "sign_panel")
        self.assertLessEqual(housing.high[2], sign_box.low[2] + 1e-9)
        for record in records:
            box = Box(record["low"], record["high"], record["material"])
            if record["kind"] in ("door_trim", "sign_panel", "brick_veneer"):
                self.assertFalse(self._boxes_overlap(housing, box),
                                 f"market shutter header overlaps {record['group']}")
        service_frame = [box for box in self._front_door_hardware(market)
                         if box.low[0] < 1.6 and box.high[0] > 2.8]
        self.assertTrue(service_frame)
        self.assertTrue(all(box.low[1] >= -market.t / 2 - 1e-9 for box in service_frame))
        for record in records:
            box = Box(record["low"], record["high"], record["material"])
            if record["kind"] in ("door_trim", "brick_veneer", "plinth"):
                for frame in service_frame:
                    self.assertFalse(self._boxes_overlap(frame, box),
                                     f"S0 frame overlaps {record['group']}")

    def test_public_hall_projection_envelopes_after_door_clearance(self):
        cases = (
            ("library-hall", {}, {"library_entry"}, .089),
            ("market-hall", {"market_form": "linear"}, {"market_entry", "market_service_entry"}, .04))
        for kind, options, interactions, expected_hardware in cases:
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete", seed=17, **options)
                records = building.facade["records"]
                applied = max(record["projection"] for record in records)
                self.assertEqual(applied, building.facade["summary"]["max_applied_projection_m"])
                self.assertLessEqual(applied, .09 + 1e-9)
                self.assertAlmostEqual(applied, .09, places=9)
                skin = -building.t / 2
                projections = [skin - box.low[1] for box in self._front_door_hardware(building)]
                for leaf in building.leaves:
                    if leaf.interaction_id not in interactions:
                        continue
                    for fraction in (0, .25, .5, .75, 1):
                        for box in self._leaf_pose_boxes(leaf, fraction):
                            projections.append(skin - box.low[1])
                self.assertAlmostEqual(max(projections), expected_hardware, places=9)
                self.assertLessEqual(max(projections), .09 + 1e-9)

    def test_public_hall_door_hardware_keeps_openable_interaction_semantics(self):
        library = generate_building(building_type="library-hall", library_form="wing",
                                    profile="concrete", seed=17)
        leaves = [leaf for leaf in library.leaves if leaf.interaction_id == "library_entry"]
        self.assertEqual([leaf.id for leaf in leaves],
                         ["library_entry_leaf_0", "library_entry_leaf_1"])
        self.assertAlmostEqual(leaves[0].slide, -1.64, places=9)
        self.assertAlmostEqual(leaves[1].slide, 1.64, places=9)
        self.assertTrue(all(leaf.street and not leaf.turn and not leaf.slide_z for leaf in leaves))
        closed = [(min(p.low[0] for p in leaf.parts), max(p.high[0] for p in leaf.parts))
                  for leaf in leaves]
        self.assertEqual(closed, [(5.4, 7.0), (7.0, 8.6)])
        opened = [(low + leaf.slide, high + leaf.slide)
                  for (low, high), leaf in zip(closed, leaves)]
        self.assertLessEqual(opened[0][1], 5.4 - 1e-9)
        self.assertGreaterEqual(opened[1][0], 8.6 + 1e-9)
        for leaf in leaves:
            self.assertTrue(any(part.material == "shop_glass" for part in leaf.parts))
            self.assertLessEqual(max(p.high[1] - p.low[1] for p in leaf.parts), .015 + 1e-9)
            self.assertAlmostEqual(leaf.pivot[1], -library.t / 2 - .089 + .0075, places=9)

        market = generate_building(building_type="market-hall", market_form="linear",
                                   profile="concrete", seed=17)
        slats = [leaf for leaf in market.leaves if leaf.interaction_id == "market_entry"]
        self.assertEqual(len(slats), 14)
        self.assertTrue(all(leaf.slide_z > 0 and not leaf.slide and not leaf.turn
                            for leaf in slats))
        self.assertTrue(all(min(p.low[2] for p in slat.parts) + slat.slide_z > 2.45 + 1e-9
                            for slat in slats))
        service = [leaf for leaf in market.leaves if leaf.id == "market_service_entry"]
        self.assertEqual(len(service), 1)
        self.assertTrue(service[0].turn and service[0].street
                        and not service[0].slide and not service[0].slide_z)

    def test_public_hall_door_continuous_sweeps_clear_facade(self):
        cases = (
            ("library-hall", {}, {"library_entry"}),
            ("market-hall", {"market_form": "linear"}, {"market_entry", "market_service_entry"}))
        for kind, options, interactions in cases:
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete", seed=17, **options)
                records = building.facade["records"]
                facade_boxes = [Box(r["low"], r["high"], r["material"]) for r in records]
                leaves = [leaf for leaf in building.leaves if leaf.interaction_id in interactions]
                self.assertTrue(leaves)
                self.assertTrue(any(leaf.slide for leaf in leaves) or
                                any(leaf.slide_z for leaf in leaves) or
                                any(leaf.turn for leaf in leaves))
                for leaf in leaves:
                    for part in leaf.parts:
                        swept = self._sweep_part_bounds(
                            part, slide=leaf.slide, slide_z=leaf.slide_z,
                            turn=leaf.turn, pivot=leaf.pivot)
                        for record, facade_box in zip(records, facade_boxes):
                            self.assertFalse(
                                self._boxes_overlap(swept, facade_box),
                                f"{kind}: continuous sweep of {leaf.id} intersects {record['group']}")
                if any(leaf.turn for leaf in leaves):
                    # Analytical separation proof for rotation: the swept bounds
                    # remain behind every front-facade box on the y axis (no
                    # sampling). Side/rear facade boxes are still covered by the
                    # full 3D swept-AABB overlap assertions above.
                    max_facade_y = max(record["high"][1] for record in records
                                       if record["face"] == "front")
                    for leaf in (leaf for leaf in leaves if leaf.turn):
                        for part in leaf.parts:
                            swept = self._sweep_part_bounds(
                                part, turn=leaf.turn, pivot=leaf.pivot)
                            self.assertGreater(swept.low[1], max_facade_y + 1e-9)

    def test_continuous_sweep_detects_mid_interval_collision_missed_by_five_samples(self):
        # Translation: slide 1.0 m along +x; obstacle only at the 12.5% pose.
        part = Box((0.0, -0.20, 0.0), (0.10, -0.15, 1.0), "steel")
        obstacle = Box((0.14, -0.20, 0.0), (0.18, -0.15, 1.0), "stone")
        leaf = SimpleNamespace(parts=(part,), slide=1.0, slide_z=0, turn=0, pivot=(0, 0, 0))
        samples = [self._leaf_pose_boxes(leaf, fraction)[0]
                   for fraction in (0, .25, .5, .75, 1)]
        self.assertFalse(any(self._boxes_overlap(box, obstacle) for box in samples))
        self.assertTrue(self._boxes_overlap(self._leaf_pose_boxes(leaf, .125)[0], obstacle))
        self.assertTrue(self._boxes_overlap(self._sweep_part_bounds(part, slide=1.0), obstacle))

        # Rotation: 90-degree swing about z; obstacle only at the 12.5% angle.
        arm = Box((0.9, -0.01, 0.0), (1.0, 0.01, 1.0), "steel")
        angle = math.radians(90 * .125)
        cx, cy = .95 * math.cos(angle), .95 * math.sin(angle)
        obstacle = Box((cx - .02, cy - .02, 0.0), (cx + .02, cy + .02, 1.0), "stone")
        leaf = SimpleNamespace(parts=(arm,), slide=0, slide_z=0, turn=math.pi / 2, pivot=(0, 0, 0))
        samples = [self._leaf_pose_boxes(leaf, fraction)[0]
                   for fraction in (0, .25, .5, .75, 1)]
        self.assertFalse(any(self._boxes_overlap(box, obstacle) for box in samples))
        self.assertTrue(self._boxes_overlap(self._leaf_pose_boxes(leaf, .125)[0], obstacle))
        swept = self._sweep_part_bounds(arm, turn=math.pi / 2, pivot=(0, 0, 0))
        self.assertTrue(self._boxes_overlap(swept, obstacle))

    # ------------------------------------------------------------------
    # Interior / furniture design stage checks

    @staticmethod
    def _interior_overlap3(a, b, eps=1e-7):
        return all(min(a[i + 3], b[i + 3]) - max(a[i], b[i]) > eps for i in range(3))

    @staticmethod
    def _interior_overlap2(a, b, eps=1e-7):
        return min(a[2], b[2]) - max(a[0], b[0]) > eps and min(a[3], b[3]) - max(a[1], b[1]) > eps

    @staticmethod
    def _interior_point_segment(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        if length <= 1e-12:
            return math.hypot(px - ax, py - ay)
        f = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
        return math.hypot(px - (ax + f * dx), py - (ay + f * dy))

    @classmethod
    def _interior_segment_rect(cls, p, q, rect):
        if any(rect[0] <= pt[0] <= rect[2] and rect[1] <= pt[1] <= rect[3] for pt in (p, q)):
            return 0.0

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        def hits(a, b, c, d):
            d1, d2 = cross(c, d, a), cross(c, d, b)
            d3, d4 = cross(a, b, c), cross(a, b, d)
            return ((d1 > 0 > d2 or d2 > 0 > d1) and (d3 > 0 > d4 or d4 > 0 > d3))

        corners = ((rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3]))
        edges = list(zip(corners, corners[1:] + corners[:1]))
        best = float("inf")
        for a, b in edges:
            if hits(p, q, a, b):
                return 0.0
            best = min(best,
                       cls._interior_point_segment(*a, *p, *q),
                       cls._interior_point_segment(*b, *p, *q),
                       cls._interior_point_segment(*p, *a, *b),
                       cls._interior_point_segment(*q, *a, *b))
        return best

    @staticmethod
    def _interior_route_segments(building, floor):
        z = floor * building.h
        segments = []
        for name, points in building.routes:
            same = [p for p in points if abs(p[2] - z) <= .25]
            for p, q in zip(same, same[1:]):
                if abs(p[2] - z) <= .25 and abs(q[2] - z) <= .25:
                    segments.append((name, (p[0], p[1]), (q[0], q[1])))
        return segments

    @staticmethod
    def _interior_openings(building):
        doors, windows = [], []
        for wall in building.walls:
            level = int(round(wall["z"] / building.h))
            axis, line = wall["axis"], wall["line"]
            for a, b, low, high, kind in wall["openings"]:
                if kind == "door":
                    if axis == "x":
                        rect = (a - .02, line - .95, b + .02, line + .95)
                    else:
                        rect = (line - .95, a - .02, line + .95, b + .02)
                    doors.append((level, rect, wall["id"]))
                elif kind == "window":
                    z0, z1 = wall["z"] + low, wall["z"] + high
                    if axis == "x":
                        rect = (a - .02, line - .30, b + .02, line + .30)
                    else:
                        rect = (line - .30, a - .02, line + .30, b + .02)
                    windows.append((level, rect, z0, z1, wall["id"]))
        return doors, windows

    def _assert_interior_geometry_clean(self, building):
        t = building.t
        rooms = {(r["id"], r["floor"]): r["xy"] for r in building.rooms}
        items = building.interior["items"]
        collision = [i for i in items if i["collision"]]
        self.assertTrue(collision)
        for item in items:
            self.assertIn((item["room"], item["floor"]), rooms,
                          f"{item['id']} is not in a defined room")
            x0, y0, x1, y1 = rooms[(item["room"], item["floor"])]
            inner = (x0 + t / 2, y0 + t / 2, x1 - t / 2, y1 - t / 2)
            bounds = item["bounds"]
            self.assertGreaterEqual(bounds[0], inner[0] - 1e-4, item["id"])
            self.assertGreaterEqual(bounds[1], inner[1] - 1e-4, item["id"])
            self.assertLessEqual(bounds[3], inner[2] + 1e-4, item["id"])
            self.assertLessEqual(bounds[4], inner[3] + 1e-4, item["id"])
            z = item["floor"] * building.h
            self.assertGreaterEqual(bounds[2], z - 1e-4, item["id"])
            self.assertLessEqual(bounds[5], z + building.h - building.rules["slab"] + 1e-4,
                                 item["id"])
            if item["collision"] and bounds[2] > z + .06:
                supported = any(
                    other is not item and
                    abs(other["bounds"][5] - bounds[2]) <= .03 and
                    self._interior_overlap2((bounds[0], bounds[1], bounds[3], bounds[4]),
                                            (other["bounds"][0], other["bounds"][1],
                                             other["bounds"][3], other["bounds"][4]))
                    for other in collision)
                self.assertTrue(supported, f"{item['id']} is not grounded or supported")
        # furniture pieces do not overlap each other
        for index, a in enumerate(collision):
            for b in collision[index + 1:]:
                self.assertFalse(self._interior_overlap3(a["bounds"], b["bounds"]),
                                 f"{a['id']} overlaps {b['id']}")
        doors, windows = self._interior_openings(building)
        columns = []
        if building.building_type == "library-hall":
            n = 1
            while 4.5 * n < building.w - .5:
                for cy in (3.0, 9.8):
                    columns.append((4.5 * n, cy))
                n += 1
        for item in collision:
            b = item["bounds"]
            z = item["floor"] * building.h
            rect = (b[0], b[1], b[3], b[4])
            for level, door_rect, wall_id in doors:
                if level == item["floor"]:
                    self.assertFalse(self._interior_overlap2(rect, door_rect),
                                     f"{item['id']} blocks {wall_id} door approach")
            for level, rect_w, z0, z1, wall_id in windows:
                if level == item["floor"] and b[5] > z0 - .02 and b[2] < z1 + .02:
                    self.assertFalse(self._interior_overlap2(rect, rect_w),
                                     f"{item['id']} blocks {wall_id} window")
            for name, p, q in self._interior_route_segments(building, item["floor"]):
                self.assertGreaterEqual(self._interior_segment_rect(p, q, rect), .30 - 1e-6,
                                        f"{item['id']} too close to route {name}")
            for cx, cy in columns:
                column = (cx - .16, cy - .16, z, cx + .16, cy + .16, z + building.h)
                self.assertFalse(self._interior_overlap3(b, column),
                                 f"{item['id']} overlaps library column ({cx}, {cy})")
            if item["floor"] == 1:
                self.assertFalse(self._interior_overlap2(rect, (1.5, 8.0, 3.3, 13.6)),
                                 f"{item['id']} intrudes on stair void")
            self.assertFalse(rect[2] <= 4.5 + 1e-6 and rect[3] > 6.5 + 1e-6,
                             f"{item['id']} intrudes on the shared core")
        for stall in getattr(building, "stalls", []):
            if getattr(building, "form", None) == "linear":
                # Linear market stall fit-out is interior design: it must exist
                # inside its own stall room and keep a solid counter at the
                # stall centerline for the customer approach route.
                room_items = [i for i in collision if i["room"] == stall["room"]]
                self.assertTrue(room_items, f"stall {stall['room']} has no trade interior")
                cx, cy, _ = stall["center"]
                self.assertTrue(any(
                    i["bounds"][0] <= cx <= i["bounds"][3] and
                    i["bounds"][1] <= cy <= i["bounds"][4] for i in room_items),
                    f"stall {stall['room']} lost its centerline counter anchor")
                continue
            footprint = tuple(stall["footprint"])
            for item in collision:
                if item["floor"] != stall.get("floor", 0):
                    continue
                b = item["bounds"]
                self.assertFalse(self._interior_overlap2((b[0], b[1], b[3], b[4]), footprint),
                                 f"{item['id']} intrudes on stall {stall['room']} activity envelope")

    def test_library_interior_two_storey_program_and_reproducibility(self):
        building = generate_building(building_type="library-hall", library_form="wing",
                                     profile="concrete", seed=17)
        same = generate_building(building_type="library-hall", library_form="wing",
                                 profile="concrete", seed=17)
        self.assertEqual(building.chunks, same.chunks)
        self.assertEqual(building.interior["items"], same.interior["items"])
        self.assertEqual(building.interior["skipped"], [])
        totals = building.interior["totals"]
        self.assertGreaterEqual(totals["collision_pieces"], 110)
        self.assertGreaterEqual(totals["detail_boxes"], 700)
        self.assertEqual([floor["pieces"] > 0 for floor in totals["floors"]], [True, True])
        by_room = {}
        for item in building.interior["items"]:
            by_room.setdefault((item["room"], item["floor"]), set()).add(item["kind"])
        expected = {
            ("library_staff", 0): {"staff_desk", "office_chair", "staff_cabinet", "window_bench"},
            ("library_lobby", 0): {"welcome_desk", "return_bin", "new_arrivals_shelf", "entry_mat"},
            ("library_children", 0): {"family_reading_table", "children_table", "children_stool",
                                      "low_divider_shelf", "picture_book_display", "window_bench"},
            ("library_reading0", 0): {"open_stack_row", "reading_table", "return_cart"},
            ("library_wing0", 0): {"stacks_shelf", "reading_table", "window_bench"},
            ("library_group_study", 1): {"group_table", "whiteboard", "study_bookshelf"},
            ("library_upper_hall", 1): {"hold_shelf", "window_bench", "display_table",
                                        "catalog_kiosk"},
            ("library_quiet", 1): {"study_table", "quiet_bookshelf"},
            ("library_reading1", 1): {"open_stack_row", "reading_table"},
            ("library_wing1", 1): {"stacks_shelf", "reading_table", "window_bench"},
        }
        for key, kinds in expected.items():
            self.assertTrue(kinds <= by_room.get(key, set()), (key, kinds - by_room.get(key, set())))
        for floor in (0, 1):
            rows = [i for i in building.interior["items"]
                    if i["kind"] == "open_stack_row" and i["floor"] == floor]
            self.assertEqual(len(rows), 8)
        meta = json.loads(json.dumps(building_metadata(building, [])))
        self.assertEqual(meta["interior"]["design"], "library-reading-court-interior")
        self.assertEqual(meta["interior"]["totals"]["pieces"], totals["pieces"])

    def test_market_interior_two_storey_program_and_reproducibility(self):
        building = generate_building(building_type="market-hall", market_form="linear",
                                     profile="concrete", seed=17)
        same = generate_building(building_type="market-hall", market_form="linear",
                                 profile="concrete", seed=17)
        self.assertEqual(building.chunks, same.chunks)
        self.assertEqual(building.interior["items"], same.interior["items"])
        self.assertEqual(building.interior["skipped"], [])
        totals = building.interior["totals"]
        self.assertGreaterEqual(totals["pieces"], 125)
        self.assertEqual([floor["pieces"] > 0 for floor in totals["floors"]], [True, True])
        self.assertTrue(all(floor["detail_boxes"] > 0 for floor in totals["floors"]))
        by_room = {}
        for item in building.interior["items"]:
            by_room.setdefault((item["room"], item["floor"]), set()).add(item["kind"])
            if item["kind"] == "assembly_seat":
                self.assertEqual(item["floor"], 1)
        expected = {
            ("market_receiving", 0): {"parcel_shelf", "packing_bench", "receiving_pallet",
                                      "hand_truck"},
            ("market_stall_left_front", 0): {"trade_produce_island",
                                             "trade_produce_stock_shelf",
                                             "trade_produce_cool_cabinet",
                                             "trade_produce_bowl"},
            ("market_stall_left_rear", 0): {"trade_dry_goods_bulk_counter",
                                            "trade_dry_goods_pantry_shelf",
                                            "trade_dry_goods_sacks",
                                            "trade_dry_goods_jar"},
            ("market_stall_right_front", 0): {"trade_crafts_work_counter",
                                              "trade_crafts_cell_shelf",
                                              "trade_crafts_display_table",
                                              "trade_crafts_toolboard",
                                              "trade_crafts_work_desk"},
            ("market_stall_right_rear", 0): {"trade_books_service_counter",
                                             "trade_books_wall_shelf",
                                             "trade_books_browse_table",
                                             "trade_books_reading_chair"},
            ("market_aisle", 0): {"aisle_end_bench", "community_noticeboard", "bin"},
            ("market_storage_left", 0): {"storage_shelf", "storage_left_pallet"},
            ("market_storage_right", 0): {"storage_shelf", "storage_right_pallet"},
            ("market_office", 1): {"office_desk", "office_chair", "office_credenza",
                                   "interview_table", "office_noticeboard"},
            ("civic_assembly", 1): {"assembly_seat", "assembly_dais", "lectern",
                                    "rear_credenza", "assembly_display_shelf",
                                    "community_cabinet"},
        }
        for key, kinds in expected.items():
            self.assertTrue(kinds <= by_room.get(key, set()), (key, kinds - by_room.get(key, set())))
        seats = [i for i in building.interior["items"] if i["kind"] == "assembly_seat"]
        self.assertGreaterEqual(len(seats), 80)
        # two seating blocks with a cross aisle aligned to the core door, rear zone kept clear
        seat_ys = sorted({round((i["bounds"][1] + i["bounds"][4]) / 2, 2) for i in seats})
        self.assertTrue(any(b - a >= 1.0 for a, b in zip(seat_ys, seat_ys[1:])))
        self.assertTrue(all(i["bounds"][4] < 11.8 for i in seats))
        meta = json.loads(json.dumps(building_metadata(building, [])))
        self.assertEqual(meta["interior"]["design"], "market-stall-arcade-interior")
        self.assertEqual(meta["interior"]["totals"]["pieces"], totals["pieces"])

    def test_market_trade_stalls_have_distinct_designs_and_instance_mapping(self):
        building = generate_building(building_type="market-hall", market_form="linear",
                                     profile="concrete", seed=17)
        same = generate_building(building_type="market-hall", market_form="linear",
                                 profile="concrete", seed=17)
        mapping = building.interior_stalls
        self.assertEqual(mapping, same.interior_stalls)
        self.assertEqual(building.chunks, same.chunks)
        self.assertEqual([s["stable_id"] for s in mapping],
                         ["stall-LF", "stall-LR", "stall-RF", "stall-RR"])
        self.assertEqual(len({s["stable_id"] for s in mapping}), 4)
        self.assertEqual(len({s["trade"] for s in mapping}), 4)
        self.assertEqual(len({(s["room"], s["trade"]) for s in mapping}), 4)
        rooms = {(r["id"], r["floor"]): r for r in building.rooms}
        kinds_by_stall = []
        for record in mapping:
            room = rooms[(record["room"], record["floor"])]
            self.assertEqual(room["trade"], record["trade"])
            self.assertEqual(record["center"], list(building.stalls[
                [s["room"] for s in building.stalls].index(record["room"])]["center"]))
            self.assertTrue(record["label"])
            self.assertTrue(record["design"]["layout"])
            self.assertTrue(record["design"]["display_forms"])
            self.assertTrue(record["design"]["materials"])
            self.assertTrue(record["design"]["lighting"])
            self.assertTrue(record["design"]["facilities"])
            self.assertTrue(record["design"]["unimplemented"])
            self.assertTrue(record["assets"], record["room"])
            self.assertGreater(record["collision_pieces"], 0)
            kinds = {item["kind"] for item in record["exported_items"]}
            kinds_by_stall.append(kinds)
        # Each stall trade has a visibly different generated/exported program.
        for index, kinds in enumerate(kinds_by_stall):
            for other in kinds_by_stall[index + 1:]:
                self.assertNotEqual(kinds, other)
        produce = next(s for s in mapping if s["trade"] == "produce")
        self.assertTrue(any("refrigeration" in note
                            for note in produce["design"]["unimplemented"]))
        # Trade permutations keep stable stall IDs and re-fit each room.
        swapped = generate_building(
            building_type="market-hall", market_form="linear", profile="concrete", seed=17,
            market_trades=("books", "books", "produce", "crafts"))
        swapped_map = swapped.interior_stalls
        self.assertEqual([s["stable_id"] for s in swapped_map],
                         ["stall-LF", "stall-LR", "stall-RF", "stall-RR"])
        self.assertEqual([s["trade"] for s in swapped_map],
                         ["books", "books", "produce", "crafts"])
        self.assertTrue(all(s["assets"] for s in swapped_map))
        self.assertEqual(swapped.interior["skipped"], [])

    def test_interior_geometry_clears_routes_doors_windows_columns_and_stalls(self):
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                self._assert_interior_geometry_clean(building)
        # frozen columns remain and market remains column free
        library = generate_building(building_type="library-hall", profile="concrete", seed=17)
        for floor in (0, 1):
            z = floor * library.h
            columns = [b for b in library.chunks[f"floor{floor}"]
                       if abs(b.high[0] - b.low[0] - .32) < 1e-9
                       and abs(b.high[1] - b.low[1] - .32) < 1e-9
                       and abs(b.high[2] - b.low[2] - 3.2) < 1e-9
                       and abs(b.low[2] - z) < 1e-9]
            self.assertEqual(len(columns), 8)

    def test_interior_two_storey_chunks_stay_separated_and_grounded(self):
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                for item in building.interior["items"]:
                    floor = item["floor"]
                    z = floor * building.h
                    ceiling = z + building.h - building.rules["slab"]
                    if item["collision"]:
                        self.assertLessEqual(item["bounds"][5], ceiling - .08 + 1e-4, item["id"])
                        if floor == 0:
                            self.assertLess(item["bounds"][5], building.h - building.rules["slab"])
                        else:
                            self.assertGreaterEqual(item["bounds"][2], building.h - 1e-4)
                    else:
                        self.assertGreaterEqual(item["bounds"][2], z - 1e-4, item["id"])
                        self.assertLessEqual(item["bounds"][5], ceiling + 1e-4, item["id"])
                    self.assertNotIn(item["room"], ("landing0", "landing1", "common"))
                # each recorded piece corresponds to actual boxes in its own chunk
                for floor in (0, 1):
                    floor_boxes = building.chunks[f"floor{floor}"]
                    detail_boxes = building.chunks.get(f"detail{floor}", ())
                    for item in building.interior["items"]:
                        if item["floor"] != floor:
                            continue
                        b = item["bounds"]
                        if item["collision"]:
                            self.assertTrue(any(
                                bx.material == item["primary_material"] and
                                b[0] - 1e-6 <= bx.low[0] and bx.high[0] <= b[3] + 1e-6 and
                                b[1] - 1e-6 <= bx.low[1] and bx.high[1] <= b[4] + 1e-6 and
                                b[2] - 1e-6 <= bx.low[2] and bx.high[2] <= b[5] + 1e-6
                                for bx in floor_boxes), item["id"])
                        else:
                            self.assertTrue(any(
                                bx.material == item["primary_material"] and
                                b[0] - 1e-6 <= bx.low[0] and bx.high[0] <= b[3] + 1e-6 and
                                b[1] - 1e-6 <= bx.low[1] and bx.high[1] <= b[4] + 1e-6 and
                                b[2] - 1e-6 <= bx.low[2] and bx.high[2] <= b[5] + 1e-6
                                for bx in detail_boxes), item["id"])
                self.assertTrue(building.interior["totals"]["collision_pieces"] > 0)
                self.assertTrue(building.interior["totals"]["detail_only_pieces"] > 0)

    def test_interior_variants_keep_library_program_and_required_reading_table(self):
        allowed_skips = {("library_children", "children_table")}
        for profile in ("concrete", "masonry"):
            for form in ("wing", "compact"):
                for width in (14.4, 16.8, 18.0, 21.6, 24.0, 28.8):
                    with self.subTest(profile=profile, form=form, width=width):
                        building = generate_building(
                            building_type="library-hall", library_form=form,
                            library_width=width, profile=profile, seed=17)
                        self.assertTrue(all((s["room"], s["kind"]) in allowed_skips
                                            for s in building.interior["skipped"]))
                        pieces = building.interior["totals"]["floors"]
                        self.assertTrue(all(f["pieces"] > 0 for f in pieces))
                        for floor, room in ((0, "library_children"), (1, "library_quiet")):
                            tables = [i for i in building.interior["items"]
                                      if i["room"] == room and i["floor"] == floor
                                      and i["collision"] and i["kind"] in
                                      ("family_reading_table", "study_table")]
                            required = [i for i in tables
                                        if 10.0 < i["bounds"][0] < i["bounds"][3] < width and
                                        1.0 < i["bounds"][1] < i["bounds"][4] < 3.5 and
                                        i["bounds"][3] - i["bounds"][0] >= .8 and
                                        floor * building.h + .6 <= i["bounds"][5] <=
                                        floor * building.h + .9]
                            self.assertTrue(required, (room, width))

    def test_interior_market_variants_all_trades_generate_clean(self):
        for profile in ("concrete", "masonry"):
            for trades in (("produce", "dry_goods", "crafts", "books"),
                           ("books", "books", "produce", "crafts"),
                           ("dry_goods", "crafts", "books", "dry_goods")):
                with self.subTest(profile=profile, trades=trades):
                    building = generate_building(
                        building_type="market-hall", market_form="linear",
                        profile=profile, seed=17, market_trades=trades)
                    self.assertEqual(building.interior["skipped"], [])
                    self._assert_interior_geometry_clean(building)
                    self.assertTrue(all(f["pieces"] > 0 for f in
                                        building.interior["totals"]["floors"]))

    def test_interior_metadata_uses_existing_materials_and_preserves_frozen_geometry(self):
        for kind, options, module in (
                ("library-hall", {"library_form": "wing"}, "city_building.library"),
                ("market-hall", {"market_form": "linear"}, "city_building.market")):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                meta = json.loads(json.dumps(building_metadata(building, [])))
                interior = meta["interior"]
                self.assertEqual(interior["status"], "procedural-prototype")
                self.assertEqual(interior["units"], "m")
                self.assertIn("clearance", interior)
                self.assertEqual(interior["totals"]["pieces"],
                                 len(building.interior["items"]))
                for value in interior["material_placeholders"].values():
                    for token in value.split("/"):
                        self.assertIn(token, SURFACES)
                used = {item["primary_material"] for item in building.interior["items"]}
                self.assertTrue(used <= set(SURFACES))
                for chunk in ("floor0", "floor1", "detail0", "detail1"):
                    for box in building.chunks.get(chunk, ()):
                        self.assertIn(box.material, SURFACES, (chunk, box.material))
                # shell, stair, doors, openings, facade and routes must not change
                # when the interior builder is disabled.
                noop = "build_library_interior" if kind == "library-hall" else "build_market_interior"
                with patch(f"{module}.{noop}", lambda _b: None):
                    bare = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                self.assertFalse(hasattr(bare, "interior"))
                self.assertEqual(building.chunks["shell"], bare.chunks["shell"])
                self.assertEqual(building.chunks["stair0"], bare.chunks["stair0"])
                self.assertEqual(building.leaves, bare.leaves)
                self.assertEqual(building.walls, bare.walls)
                self.assertEqual(building.routes, bare.routes)
                self.assertEqual(building.rooms, bare.rooms)
                self.assertEqual(building.facade, bare.facade)
                for floor in (0, 1):
                    base = bare.chunks[f"floor{floor}"]
                    self.assertEqual(building.chunks[f"floor{floor}"][:len(base)], base)
                self.assertNotIn("interior", building_metadata(bare, []))

    def test_interior_proxy_reduces_real_interior_without_claiming_mapping(self):
        from city_building.interior_proxy import (
            PROXY_MIN_EXTENT_M, build_interior_proxy, interior_proxy_summary)
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                shell_before = list(building.chunks["shell"])
                boxes = build_interior_proxy(building)
                self.assertTrue(boxes)
                self.assertEqual(building.chunks["shell"], shell_before)
                self.assertEqual(boxes, build_interior_proxy(generate_building(
                    building_type=kind, profile="concrete", seed=17, **options)))
                materials = set()
                for box in boxes:
                    self.assertIsInstance(box, Box)
                    self.assertIn(box.material, SURFACES)
                    self.assertGreaterEqual(SURFACES[box.material][4], 1)
                    extents = [hi - lo for lo, hi in zip(box.low, box.high)]
                    self.assertGreaterEqual(max(extents), PROXY_MIN_EXTENT_M)
                    materials.add(box.material)
                    self.assertGreaterEqual(box.low[0], -1e-6)
                    self.assertGreaterEqual(box.low[1], -1e-6)
                    self.assertLessEqual(box.high[0], building.w + 1e-6)
                    self.assertLessEqual(box.high[1], building.depth + 1e-6)
                    self.assertGreaterEqual(box.low[2], -building.rules["slab"] - 1e-6)
                    self.assertLessEqual(box.high[2], building.floors * building.h + 1e-6)
                self.assertTrue(materials & {"partition", "shop_paint", "baseboard", "wainscot"})
                self.assertTrue(materials & {"concrete", "vinyl", "epoxy", "timber"})
                summary = interior_proxy_summary(building, boxes)
                self.assertEqual(summary["kind"], "geometry-interior-proxy")
                self.assertEqual(summary["box_count"], len(boxes))
                self.assertEqual(summary["material_counts"]["partition"],
                                 sum(1 for b in boxes if b.material == "partition"))
                self.assertFalse(summary["collision"])
                self.assertGreater(summary["omitted_mesh_assets"], 0)
                self.assertTrue(any("not shader" in text for text in summary["limitations"]))

    def test_interior_map_p1_covers_all_exterior_windows_and_verified_entrances(self):
        from city_building.interior_map import (
            ATLAS_CELL, PORTAL_DEPTH_BEHIND_WALL_M, PORTAL_THICKNESS_M,
            build_interior_map_spec, public_spec, runtime_text)
        expected = {
            "library-hall": {
                "rooms": {
                    ("library_staff", 0): 1, ("library_lobby", 0): 2,
                    ("library_children", 0): 5, ("library_reading0", 0): 4,
                    ("library_wing0", 0): 2, ("library_group_study", 1): 1,
                    ("library_upper_hall", 1): 1, ("library_quiet", 1): 5,
                    ("library_reading1", 1): 4, ("library_wing1", 1): 2,
                },
                "portals": 27,
                "doors": 1,
            },
            "market-hall": {
                "rooms": {
                    ("market_aisle", 0): 1, ("market_receiving", 0): 1,
                    ("market_stall_left_front", 0): 1,
                    ("market_stall_right_front", 0): 2,
                    ("civic_assembly", 1): 4, ("market_office", 1): 1,
                },
                "portals": 10,
                "doors": 2,
            },
        }
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                shell_before = list(building.chunks["shell"])
                spec = build_interior_map_spec(building)
                self.assertEqual(building.chunks["shell"], shell_before)
                self.assertEqual(spec["schema"], 2)
                self.assertEqual(spec["kind"], "shader-ray-box-interior-map")
                self.assertIn("p1", spec["feature"])
                self.assertEqual(spec["atlas_layout"], {
                    "columns": 3, "rows": 2, "cell_size": ATLAS_CELL,
                    "face_order": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]})
                self.assertEqual(spec["excluded"], [])
                self.assertEqual(len(spec["boxes"]), expected[kind]["portals"])
                self.assertEqual(len(spec["doors"]), expected[kind]["doors"])
                rooms = {(r["room"], r["floor"]): r for r in spec["rooms"]}
                self.assertEqual(set(rooms), set(expected[kind]["rooms"]))
                self.assertEqual(len(rooms), len(spec["rooms"]))
                for (room_id, floor), count in expected[kind]["rooms"].items():
                    room = rooms[(room_id, floor)]
                    self.assertEqual(room["material"], f"interior_map_{room_id}_f{floor}")
                    self.assertEqual(room["atlas"], f"city_im_{room_id}_f{floor}.png")
                    self.assertEqual(len(room["portals"]), count)
                    self.assertEqual(len(room["openings"]), count)
                    self.assertTrue(room["material"].startswith("interior_map_"))
                    self.assertTrue(room["atlas"].startswith("city_im_"))
                    z0, z1 = floor * building.h, floor * building.h + building.h - building.rules["slab"]
                    self.assertAlmostEqual(room["box_min"][2], z0, places=6)
                    self.assertAlmostEqual(room["box_max"][2], z1, places=6)
                    self.assertLess(room["box_min"][0], room["box_max"][0])
                    self.assertLess(room["box_min"][1], room["box_max"][1])
                    self.assertLess(room["box_min"][2], room["box_max"][2])
                    for portal in room["portals"]:
                        self.assertIn(portal["kind"], ("window", "door"))
                        self.assertEqual(portal["segment_count"], sum(
                            1 for r in spec["rooms"] for p in r["portals"]
                            if p["opening"] == portal["opening"]))
                        low, high = portal["low"], portal["high"]
                        self.assertGreater(high[0], low[0])
                        self.assertGreater(high[1], low[1])
                        self.assertGreater(high[2], low[2])
                        axis = portal["axis"]
                        inward = portal["inward"]
                        wall = next(w for w in building.walls
                                    if w["owner"] == "shell" and w["id"] == portal["wall"])
                        expected_plane = (wall["line"] +
                                          inward * (wall["thickness"] / 2 + PORTAL_DEPTH_BEHIND_WALL_M))
                        if axis == "x":
                            near_cross = low[1] if inward > 0 else high[1]
                            self.assertAlmostEqual(near_cross, expected_plane, places=5)
                            self.assertAlmostEqual(high[1] - low[1], PORTAL_THICKNESS_M, places=5)
                            self.assertGreaterEqual(low[0], room["box_min"][0] - 1e-5)
                            self.assertLessEqual(high[0], room["box_max"][0] + 1e-5)
                        else:
                            near_cross = low[0] if inward > 0 else high[0]
                            self.assertAlmostEqual(near_cross, expected_plane, places=5)
                            self.assertAlmostEqual(high[0] - low[0], PORTAL_THICKNESS_M, places=5)
                            self.assertGreaterEqual(low[1], room["box_min"][1] - 1e-5)
                            self.assertLessEqual(high[1], room["box_max"][1] + 1e-5)
                for box in spec["boxes"]:
                    self.assertIn(box.material, {r["material"] for r in spec["rooms"]})
                # Every exterior shell opening is registered exactly once per room
                # segment; no unbacked or blocked hole gets a placeholder.
                opening_ids = {}
                for room in spec["rooms"]:
                    for opening in room["openings"]:
                        opening_ids.setdefault(opening["id"], []).append(opening)
                shell_openings = [(f"{wall['id']}:{kind}:{index}", a, b)
                                  for wall in building.walls if wall["owner"] == "shell"
                                  for index, (a, b, low, high, kind) in enumerate(wall["openings"])]
                self.assertEqual(set(opening_ids), {item[0] for item in shell_openings})
                for opening_id, a, b in shell_openings:
                    spans = sorted(tuple(item["span"]) for item in opening_ids[opening_id])
                    self.assertAlmostEqual(spans[0][0], a, places=6)
                    self.assertAlmostEqual(spans[-1][1], b, places=6)
                    for (_, end), (start, _) in zip(spans, spans[1:]):
                        self.assertAlmostEqual(start, end, places=6)
                doors = {d["opening"]: d for d in spec["doors"]}
                if kind == "library-hall":
                    door = doors["front0:door:1"]
                    self.assertEqual(door["policy"], "transparent-glazed-entrance")
                    self.assertTrue(door["transparent"])
                    self.assertTrue(door["movable"])
                    self.assertEqual(door["floor"], 0)
                else:
                    self.assertEqual(doors["front0:door:0"]["policy"], "transparent-glazed-entrance")
                    shutter = doors["front0:door:2"]
                    self.assertEqual(shutter["policy"], "opaque-movable-occluding-entrance")
                    self.assertFalse(shutter["transparent"])
                    self.assertTrue(shutter["movable"])
                    self.assertEqual(len(shutter["leaves"]), 14)
                self.assertNotIn("boxes", public_spec(spec))
                text = runtime_text(spec)
                self.assertTrue(text.startswith("GEFS_INTERIOR_MAP 2\natlas 3 2 256\n"))
                self.assertIn(rooms[("library_lobby", 0) if kind == "library-hall"
                                    else ("market_receiving", 0)]["material"], text)
                self.assertIn(" city_im_", text)
                again = generate_building(building_type=kind, profile="concrete",
                                          seed=17, **options)
                self.assertEqual(text, runtime_text(build_interior_map_spec(again)))
        for other in (
            generate_building(building_type="mixed-use", profile="masonry", seed=17),
            generate_building(building_type="walkup", profile="masonry", seed=17),
            generate_building(building_type="mixed-use", profile="concrete", floors=4,
                              seed=17, exhaust="roof-shafts"),
        ):
            self.assertIsNone(build_interior_map_spec(other))

    def test_interior_map_p1_scope_rejects_legacy_market_and_other_forms(self):
        import contextlib
        import importlib.util
        import io
        import pathlib
        import sys
        import tempfile
        import types
        from unittest.mock import patch
        from city_building.interior_map import (
            build_interior_map_spec, interior_map_scope_error)

        legacy = generate_building(building_type="market-hall", profile="concrete", seed=17)
        self.assertFalse(hasattr(legacy, "form"))
        compact = generate_building(building_type="library-hall", profile="concrete",
                                    seed=17, library_form="compact")
        masonry_market = generate_building(building_type="market-hall", profile="masonry",
                                           seed=17, market_form="linear")
        concrete_linear = generate_building(building_type="market-hall", profile="concrete",
                                            seed=17, market_form="linear")
        concrete_wing = generate_building(building_type="library-hall", profile="concrete",
                                          seed=17, library_form="wing")
        masonry_mixed = generate_building(building_type="mixed-use", profile="masonry", seed=17)
        masonry_walkup = generate_building(building_type="walkup", profile="masonry", seed=17)
        roof_mixed = generate_building(building_type="mixed-use", profile="concrete", floors=4,
                                       seed=17, exhaust="roof-shafts")
        concrete_mixed = generate_building(building_type="mixed-use", profile="concrete",
                                           floors=4, seed=17)
        concrete_walkup = generate_building(building_type="walkup", profile="concrete", seed=17)

        for building, pattern in ((legacy, "market-hall linear.*legacy"),
                                  (compact, "library-hall wing"),
                                  (masonry_market, "concrete profile"),
                                  (masonry_mixed, "concrete profile"),
                                  (masonry_walkup, "concrete profile"),
                                  (roof_mixed, "roof-shafts")):
            with self.subTest(pattern=pattern):
                self.assertIsNotNone(interior_map_scope_error(building))
                self.assertRegex(interior_map_scope_error(building), pattern)
                self.assertIsNone(build_interior_map_spec(building))

        for legal, expected_portals in ((concrete_linear, 10), (concrete_wing, 27)):
            self.assertIsNone(interior_map_scope_error(legal))
            spec = build_interior_map_spec(legal)
            self.assertIsNotNone(spec)
            self.assertEqual(len(spec["boxes"]), expected_portals)
            self.assertEqual(spec["excluded"], [])
        for legal, expected_portals, expected_excluded in (
                (concrete_mixed, 27, 12), (concrete_walkup, 31, 16)):
            self.assertIsNone(interior_map_scope_error(legal))
            spec = build_interior_map_spec(legal)
            self.assertIsNotNone(spec)
            self.assertEqual(len(spec["boxes"]), expected_portals)
            self.assertEqual(len(spec["excluded"]), expected_excluded)
            self.assertTrue(all(item["reason"] == "unsupported-opening-kind"
                                for item in spec["excluded"]))

        script = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "generate_city_building.py"

        def load_export(stubs):
            for name, module in stubs.items():
                sys.modules.setdefault(name, module)
            try:
                return importlib.import_module("city_building.export")
            finally:
                for name in stubs:
                    sys.modules.pop(name, None)

        bpy_stubs = {}
        for name in ("bpy", "bpy_extras", "bpy_extras.mesh_utils", "mathutils"):
            module = types.ModuleType(name)
            if name == "bpy":
                module.types = SimpleNamespace()
                module.data = SimpleNamespace()
            if name == "mathutils":
                module.Matrix = object
                module.Vector = object
            if name == "bpy_extras.mesh_utils":
                module.mesh_linked_uv_islands = lambda mesh: []
            bpy_stubs[name] = module
        export_module = load_export(bpy_stubs)
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            with self.assertRaisesRegex(ValueError, "market-hall linear.*legacy"):
                export_module.export(legacy, out, interior_map=True)
            with self.assertRaisesRegex(ValueError, "library-hall wing"):
                export_module.export(compact, out, interior_map=True)
            with self.assertRaisesRegex(ValueError, "concrete profile"):
                export_module.export(masonry_market, out, interior_map=True)
            with self.assertRaisesRegex(ValueError, "concrete profile"):
                export_module.export(masonry_mixed, out, interior_map=True)
            with self.assertRaisesRegex(ValueError, "roof-shafts"):
                export_module.export(roof_mixed, out, interior_map=True)

        spec = importlib.util.spec_from_file_location("generate_city_building_under_test", script)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        calls = []

        def fake_export(building, out, bake_options=None, *, bake_door_window=False,
                        texture_repeat_m=None, interior_map=False):
            calls.append((building, out, interior_map))

        fake_export_module = types.ModuleType("city_building.export")
        fake_export_module.export = fake_export
        import city_building
        previous_export = getattr(city_building, "export", None)
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            common = [str(script), "--", "--out", str(out), "--profile", "concrete",
                      "--seed", "17", "--interior-map"]
            linear_args = common + ["--building-type", "market-hall", "--market-form", "linear"]
            legacy_args = common + ["--building-type", "market-hall"]
            mixed_args = common + ["--building-type", "mixed-use", "--floors", "4"]
            walkup_args = common + ["--building-type", "walkup"]
            with patch.dict(sys.modules, {"city_building.export": fake_export_module}):
                city_building.export = fake_export_module
                try:
                    with patch.object(sys, "argv", linear_args):
                        cli.main()
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0][0].form, "linear")
                    self.assertTrue(calls[0][2])
                    self.assertEqual(calls[0][1], out.resolve())

                    stderr = io.StringIO()
                    with self.assertRaises(SystemExit) as raised, \
                            contextlib.redirect_stderr(stderr):
                        with patch.object(sys, "argv", legacy_args):
                            cli.main()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertRegex(stderr.getvalue(), "market-hall linear.*legacy")
                    self.assertEqual(len(calls), 1)

                    with patch.object(sys, "argv", mixed_args):
                        cli.main()
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[1][0].building_type, "mixed-use")
                    self.assertTrue(calls[1][2])

                    with patch.object(sys, "argv", walkup_args):
                        cli.main()
                    self.assertEqual(len(calls), 3)
                    self.assertEqual(calls[2][0].building_type, "walkup")
                    self.assertTrue(calls[2][2])
                finally:
                    if previous_export is None:
                        del city_building.export
                    else:
                        city_building.export = previous_export

    def test_interior_map_p1_cross_room_segmentation_and_unbacked_hole_exclusion(self):
        from types import SimpleNamespace
        from city_building.geometry import Box, DoorLeaf
        from city_building.interior_map import build_interior_map_spec

        building = generate_building(building_type="library-hall", profile="concrete",
                                     seed=17, library_form="wing")
        spec = build_interior_map_spec(building)
        w2 = [(r["room"], o) for r in spec["rooms"] for o in r["openings"]
              if o["id"] == "front0:window:2"]
        self.assertEqual(sorted((room, o["segment"], o["segment_count"], tuple(o["span"]))
                                for room, o in w2),
                         [("library_children", 1, 2, (10.0, 12.4)),
                          ("library_lobby", 0, 2, (9.8, 10.0))])
        others = [o for r in spec["rooms"] for o in r["openings"]
                  if o["id"] != "front0:window:2"]
        self.assertTrue(all(o["segment_count"] == 1 and o["segment"] == 0 for o in others))

        class Stub:
            pass

        stub = Stub()
        stub.building_type = "library-hall"
        stub.profile = "concrete"
        stub.form = "wing"
        stub.seed = 1
        stub.h, stub.t, stub.floors = 3.2, .2, 1
        stub.rules = {"slab": .28}
        stub.rooms = [dict(id="room_a", use="room", floor=0, xy=(0, 0, 4, 4))]
        stub.walls = [
            dict(id="front0", axis="x", line=0, span=(0, 4), z=0, thickness=.2,
                 owner="shell", openings=[
                     (1.0, 2.0, .5, 1.5, "window"),
                     (2.0, 3.0, .5, 1.5, "vent"),
                     (3.0, 4.0, 0.0, 2.0, "door"),
                 ]),
            dict(id="left0", axis="y", line=0, span=(0, 6), z=0, thickness=.2,
                 owner="shell", openings=[(5.0, 6.0, .5, 1.5, "window")]),
        ]
        stub.leaves = [
            DoorLeaf("fixed_opaque_door", "shell", (3.0, .1, 0), parts=(
                Box((3.0, .09, 0), (4.0, .11, 2.0), "door_wood"),), street=True)]
        stub_spec = build_interior_map_spec(stub)
        self.assertIsNotNone(stub_spec)
        self.assertEqual([p["opening"] for r in stub_spec["rooms"] for p in r["portals"]],
                         ["front0:window:0"])
        reasons = {item["opening"]: item["reason"] for item in stub_spec["excluded"]}
        self.assertEqual(reasons["front0:vent:1"], "unsupported-opening-kind")
        self.assertEqual(reasons["front0:door:2"], "opaque-fixed-door")
        self.assertEqual(reasons["left0:window:0"], "no-adjacent-room")
        self.assertEqual(len(stub_spec["boxes"]), 1)

    def test_interior_map_p1_rotation_dual_instance_and_parallax_ray_box(self):
        import math
        from city_building.interior_map import build_interior_map_spec

        building = generate_building(building_type="library-hall", profile="concrete",
                                     seed=17, library_form="wing")
        spec = build_interior_map_spec(building)
        room = next(r for r in spec["rooms"]
                    if r["room"] == "library_lobby" and r["floor"] == 0)
        box_min, box_max = room["box_min"], room["box_max"]

        def hit_local(origin, yaw, cam_world, target_world):
            c, s = math.cos(yaw), math.sin(yaw)
            rel = [cam_world[i] - origin[i] for i in range(3)]
            ray = [target_world[i] - cam_world[i] for i in range(3)]
            o = [rel[0] * c + rel[1] * s, -rel[0] * s + rel[1] * c, rel[2]]
            d = [ray[0] * c + ray[1] * s, -ray[0] * s + ray[1] * c, ray[2]]
            safe = [v if abs(v) >= 1e-8 else (1e-8 if v >= 0 else -1e-8) for v in d]
            inv = [1.0 / v for v in safe]
            a = [(box_min[i] - o[i]) * inv[i] for i in range(3)]
            b = [(box_max[i] - o[i]) * inv[i] for i in range(3)]
            tmin = [min(a[i], b[i]) for i in range(3)]
            tmax = [max(a[i], b[i]) for i in range(3)]
            tn = max(tmin)
            tf = min(tmax)
            if not (tf > max(tn, 0.0) and tf > 0.0):
                return None
            x, y, z = (o[i] + d[i] * tf for i in range(3))
            size = [box_max[i] - box_min[i] for i in range(3)]
            if tf == tmax[0]:
                return (0, (box_max[1] - y) / size[1], (z - box_min[2]) / size[2]) if d[0] > 0 else \
                       (1, (y - box_min[1]) / size[1], (z - box_min[2]) / size[2])
            if tf == tmax[1]:
                return (2, (x - box_min[0]) / size[0], (z - box_min[2]) / size[2]) if d[1] > 0 else \
                       (3, (box_max[0] - x) / size[0], (z - box_min[2]) / size[2])
            return (4, (box_max[0] - x) / size[0], (y - box_min[1]) / size[1]) if d[2] > 0 else \
                   (5, (x - box_min[0]) / size[0], (y - box_min[1]) / size[1])

        # Two distinct instances: identity and a 90-degree rotated/offset copy.
        placements = [((0, 0, 0), 0.0), ((40, 25, 4), math.pi / 2)]
        cams = [(7.0, -2.0, 1.57), (6.0, -1.7, 1.57), (8.0, -1.7, 1.57)]
        targets = [(7.0, 0.21, 1.5), (6.8, 0.21, 1.4), (7.2, 0.21, 1.4)]
        local_hits = []
        for origin, yaw in placements:
            c, s = math.cos(yaw), math.sin(yaw)
            def world(point):
                return (origin[0] + point[0] * c - point[1] * s,
                        origin[1] + point[0] * s + point[1] * c,
                        origin[2] + point[2])
            instance_hits = [hit_local(origin, yaw, world(cam), world(target))
                             for cam, target in zip(cams, targets)]
            self.assertTrue(all(hit is not None for hit in instance_hits))
            local_hits.append(instance_hits)
            self.assertEqual(instance_hits[0][0], instance_hits[1][0])
            self.assertNotAlmostEqual(instance_hits[0][1], instance_hits[1][1], places=4)
            self.assertNotEqual(instance_hits[0][0], instance_hits[2][0])
        for first, second in zip(*local_hits):
            self.assertEqual(first[0], second[0])
            self.assertAlmostEqual(first[1], second[1], places=5)
            self.assertAlmostEqual(first[2], second[2], places=5)
        # A ray aimed through the same world point from the other instance
        # does not hit this instance's room box (instances stay independent).
        self.assertIsNone(hit_local((0, 0, 0), 0.0, (40, 25, 4), (41, 25, 5)))

    def test_interior_map_atlas_half_texel_inset_prevents_linear_filter_bleed(self):
        import math
        import struct
        from pathlib import Path
        from city_building.interior_map import ATLAS_CELL, ATLAS_COLUMNS, ATLAS_ROWS

        def f32(value):
            return struct.unpack("f", struct.pack("f", value))[0]

        cell = ATLAS_CELL
        width, height = cell * ATLAS_COLUMNS, cell * ATLAS_ROWS

        def atlas_sample(face, face_u, face_v, inset):
            u_face = f32(min(max(f32(face_u), inset), f32(1.0 - inset)))
            v_face = f32(min(max(f32(face_v), inset), f32(1.0 - inset)))
            col, row = face % ATLAS_COLUMNS, face // ATLAS_COLUMNS
            atlas_u = f32((f32(col) + u_face) / f32(ATLAS_COLUMNS))
            atlas_v = f32((f32(row) + f32(1.0 - v_face)) / f32(ATLAS_ROWS))
            px = f32(atlas_u * f32(width) - 0.5)
            py = f32(atlas_v * f32(height) - 0.5)
            x0, y0 = math.floor(px), math.floor(py)
            fx, fy = px - x0, py - y0

            def texel(x, y):
                x %= width
                y %= height
                return float((x // cell) + (y // cell) * ATLAS_COLUMNS)

            top = texel(x0, y0) * (1.0 - fx) + texel(x0 + 1, y0) * fx
            bottom = texel(x0, y0 + 1) * (1.0 - fx) + texel(x0 + 1, y0 + 1) * fx
            return top * (1.0 - fy) + bottom * fy

        inset = f32(0.5 / cell)
        edge_uvs = [
            (0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0),
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
            (1e-5, 0.5), (1.0 - 1e-5, 0.5), (0.5, 1e-5), (0.5, 1.0 - 1e-5),
        ]
        for face in range(ATLAS_COLUMNS * ATLAS_ROWS):
            for face_u, face_v in edge_uvs:
                sampled = atlas_sample(face, face_u, face_v, inset)
                self.assertAlmostEqual(
                    sampled, float(face), places=3,
                    msg=f"face {face} uv=({face_u},{face_v}) bled into a neighbour")
        # Without the half-texel inset the same edge taps blend adjacent faces;
        # this guards the test's sensitivity to the original bug.
        legacy_bleed = max(
            abs(atlas_sample(face, 0.0, 0.5, 0.0) - face)
            for face in range(ATLAS_COLUMNS * ATLAS_ROWS))
        self.assertGreater(legacy_bleed, 0.25)
        source = (Path(__file__).resolve().parents[2] / "Asset" / "Shaders" / "HLSL" /
                  "pbr.frag.hlsl").read_text(encoding="utf-8")
        self.assertIn("const float inset = interiorYaw.z;", source)
        self.assertIn(
            "faceUv = clamp(faceUv, float2(inset, inset), float2(1.0f - inset, 1.0f - inset));",
            source)

    def test_interior_map_floor_capture_selects_only_floor_surface_layer(self):
        from city_building.interior_map import (
            FLOOR_CAPTURE_BELOW_TOL_M, FLOOR_CAPTURE_MAX_RELIEF_M,
            floor_capture_object_allowed, floor_capture_polygon_indices,
            floor_capture_polygon_selected)
        z = 3.2
        up, down = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)

        def box_faces(top_z, bottom_z):
            verts = [(0, 0, bottom_z), (1, 0, bottom_z), (1, 1, bottom_z), (0, 1, bottom_z),
                     (0, 0, top_z), (1, 0, top_z), (1, 1, top_z), (0, 1, top_z)]
            polys = [((4, 5, 6, 7), up), ((0, 1, 2, 3), down),
                     ((0, 1, 5, 4), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
                     ((1, 2, 6, 5), (1, 0, 0)), ((3, 0, 4, 7), (-1, 0, 0))]
            return verts, polys

        # Floor finish top (+0.004), floor mat top (+0.014) and rugs (+0.012)
        # are captured; downward faces and vertical sides are never floor surface.
        for top, bottom in ((z + .004, z - .001), (z + .014, z + .006),
                            (z + .012, z + .006)):
            verts, polys = box_faces(top, bottom)
            self.assertEqual(floor_capture_polygon_indices(verts, polys, z), [0])
        # A composite finish mesh holding both a floor box and a ceiling box
        # keeps only the floor top face, so floor finishes are not lost when
        # the same material is shared with ceiling geometry.
        floor_verts, floor_polys = box_faces(z + .004, z - .001)
        ceil_verts, ceil_polys = box_faces(z + 2.92, z + 2.908)
        comp_verts = floor_verts + ceil_verts
        comp_polys = list(floor_polys) + [
            (tuple(index + 8 for index in indices), normal)
            for indices, normal in ceil_polys]
        self.assertEqual(floor_capture_polygon_indices(comp_verts, comp_polys, z), [0])
        # Ceiling fixture/diffuser, shelf plinth, desk/welcome-desk tops and
        # furniture bodies above the floor slab never project onto the floor.
        for top in (z + .042, z + .82, z + 2.842, z + 2.86):
            verts, polys = box_faces(top, top - .06)
            self.assertEqual(floor_capture_polygon_indices(verts, polys, z), [])
        spanning = [(0, 0, z + .004), (1, 0, z + .004), (1, 0, z + .2), (0, 0, z + .2)]
        self.assertFalse(floor_capture_polygon_selected(spanning, up, z))
        # Structural slab top at the floor plane is accepted as surface
        # fallback; its underside below the tolerance is rejected.
        slab_verts, slab_polys = box_faces(z, z - .28)
        self.assertEqual(floor_capture_polygon_indices(slab_verts, slab_polys, z), [0])
        low = z - FLOOR_CAPTURE_BELOW_TOL_M - .01
        self.assertFalse(floor_capture_polygon_selected(
            [(0, 0, low), (1, 0, low), (1, 1, low), (0, 1, low)], up, z))
        self.assertLess(FLOOR_CAPTURE_MAX_RELIEF_M, .042)  # cell shelf plinth
        self.assertLess(FLOOR_CAPTURE_MAX_RELIEF_M, .82)   # welcome desk top
        # Box finishes/mats/decal materials and the rug asset participate;
        # furniture mesh assets are excluded from floor capture.
        for materials in (["timber"], ["vinyl"], ["furniture"], ["infinigen_rug"]):
            self.assertTrue(floor_capture_object_allowed(materials))
        for materials in (["infinigen_desk"], ["infinigen_dining_table"],
                          ["infinigen_cell_shelf"], ["infinigen_desk", "infinigen_rug"]):
            self.assertFalse(floor_capture_object_allowed(materials))

    def test_interior_map_material_is_opt_in_and_opaque(self):
        from city_building.appearance import COLORS, SURFACES, register_interior_map_material
        name = "interior_map_unit_test_f0"
        self.assertNotIn(name, SURFACES)
        register_interior_map_material(name)
        try:
            self.assertIn(name, COLORS)
            self.assertEqual(SURFACES[name][4], 1)
        finally:
            COLORS.pop(name, None)
            SURFACES.pop(name, None)
        with self.assertRaises(ValueError):
            register_interior_map_material("not_an_interior_map")

    def test_interior_map_p1r_residential_openings_rooms_and_policies(self):
        from city_building.interior_map import (
            BALCONY_DOOR_POLICY, DISPLAY_WINDOW_POLICY, PORTAL_DEPTH_BEHIND_WALL_M,
            PORTAL_THICKNESS_M, build_interior_map_spec, public_spec, runtime_text)

        specs = {}
        for kind, floors in (("mixed-use", 4), ("walkup", 4)):
            building = generate_building(building_type=kind, profile="concrete",
                                         floors=floors, seed=17)
            spec = build_interior_map_spec(building)
            specs[kind] = (building, spec)
            self.assertIsNotNone(spec)
            self.assertEqual(spec["schema"], 2)
            self.assertIn("p1r", spec["feature"])
            rooms = {(r["room"], r["floor"]): r for r in spec["rooms"]}
            if kind == "mixed-use":
                expected_rooms = {("shop0", 0), ("shop1", 0)}
                expected_rooms |= {("landing", f) for f in range(4)}
                expected_rooms |= {(f"home{f}_{u}_{use}", f)
                                   for f in range(1, 4) for u in (0, 1)
                                   for use in ("living", "bedroom")}
                expected_portals, expected_doors = 27, 9
            else:
                expected_rooms = {("landing", f) for f in range(4)}
                expected_rooms |= {(f"home{f}_{u}_{use}", f)
                                   for f in range(4) for u in (0, 1)
                                   for use in ("living", "bedroom")}
                expected_portals, expected_doors = 31, 1
            self.assertEqual(set(rooms), expected_rooms)
            self.assertEqual(len(spec["boxes"]), expected_portals)
            self.assertEqual(len(spec["doors"]), expected_doors)
            # Rooms without exterior openings never get a material or atlas.
            for absent in ("kitchen", "bath", "utility", "gallery"):
                self.assertFalse(any(key[0].endswith(absent) for key in rooms))
            if kind == "mixed-use":
                self.assertFalse(any(key[0].startswith("stock") for key in rooms))
            for (room_id, floor), room in rooms.items():
                self.assertEqual(room["material"], f"interior_map_{room_id}_f{floor}")
                self.assertEqual(room["atlas"], f"city_im_{room_id}_f{floor}.png")
                self.assertGreater(room["box_max"][0], room["box_min"][0])
                self.assertGreater(room["box_max"][1], room["box_min"][1])
                self.assertGreater(room["box_max"][2], room["box_min"][2])
                self.assertAlmostEqual(room["box_min"][2],
                                       floor * building.h, places=6)
                self.assertAlmostEqual(room["box_max"][2],
                                       floor * building.h + building.h - building.rules["slab"],
                                       places=6)
                if room_id == "landing":
                    self.assertEqual(room["use"], "circulation")
                    self.assertEqual(room["provenance"]["zone"], "circulation")
                    self.assertEqual(room["provenance"]["source"], "Building.common_bounds")
                    self.assertAlmostEqual(room["box_min"][0], building.core_left + building.t / 2)
                    self.assertAlmostEqual(room["box_max"][0], building.core_right - building.t / 2)
                    self.assertAlmostEqual(room["box_min"][1],
                                           (0 if floor == 0 else 6.5) + building.t / 2)
                    self.assertAlmostEqual(room["box_max"][1], 15.6 - building.t / 2)
                for portal in room["portals"]:
                    self.assertIn(portal["kind"], ("window", "door", "display_window"))
                    self.assertEqual(portal["segment_count"], sum(
                        1 for r in spec["rooms"] for p in r["portals"]
                        if p["opening"] == portal["opening"]))
                    low, high = portal["low"], portal["high"]
                    self.assertGreater(high[0], low[0])
                    self.assertGreater(high[1], low[1])
                    self.assertGreater(high[2], low[2])
                    wall = next(w for w in building.walls
                                if w["owner"] == "shell" and w["id"] == portal["wall"])
                    expected_plane = (wall["line"] + portal["inward"] *
                                      (wall["thickness"] / 2 + PORTAL_DEPTH_BEHIND_WALL_M))
                    if portal["axis"] == "x":
                        near = low[1] if portal["inward"] > 0 else high[1]
                        self.assertAlmostEqual(near, expected_plane, places=5)
                        self.assertAlmostEqual(high[1] - low[1], PORTAL_THICKNESS_M, places=5)
                        self.assertGreaterEqual(low[0], room["box_min"][0] - 1e-5)
                        self.assertLessEqual(high[0], room["box_max"][0] + 1e-5)
                    else:
                        near = low[0] if portal["inward"] > 0 else high[0]
                        self.assertAlmostEqual(near, expected_plane, places=5)
                        self.assertAlmostEqual(high[0] - low[0], PORTAL_THICKNESS_M, places=5)
                        self.assertGreaterEqual(low[1], room["box_min"][1] - 1e-5)
                        self.assertLessEqual(high[1], room["box_max"][1] + 1e-5)
            # Every shell opening is either mapped with contiguous spans or
            # listed as an excluded vent with its visible effect.
            shell_openings = {f"{wall['id']}:{kind_name}:{index}":
                              (a, b, kind_name)
                              for wall in building.walls if wall["owner"] == "shell"
                              for index, (a, b, low, high, kind_name) in
                              enumerate(wall["openings"])}
            mapped = {}
            for room in spec["rooms"]:
                for opening in room["openings"]:
                    mapped.setdefault(opening["id"], []).append(
                        (tuple(opening["span"]), opening["segment"],
                         opening["segment_count"], room["room"], room["floor"]))
            excluded = {item["opening"]: item for item in spec["excluded"]}
            self.assertEqual(set(mapped) | set(excluded), set(shell_openings))
            self.assertFalse(set(mapped) & set(excluded))
            for opening_id, segments in mapped.items():
                a, b, _ = shell_openings[opening_id]
                spans = sorted(item[0] for item in segments)
                self.assertAlmostEqual(spans[0][0], a, places=6)
                self.assertAlmostEqual(spans[-1][1], b, places=6)
                self.assertEqual(sorted(item[1] for item in segments),
                                 list(range(len(segments))))
                for (_, end), (start, _), in zip(spans, spans[1:]):
                    self.assertAlmostEqual(start, end, places=6)
            vent_count = 12 if kind == "mixed-use" else 16
            self.assertEqual(len(excluded), vent_count)
            for item in excluded.values():
                self.assertEqual(item["kind"], "vent")
                self.assertEqual(item["reason"], "unsupported-opening-kind")
                self.assertEqual(item["visible_effect"],
                                 "opaque-louvered-vent-keeps-real-slats-no-interior-visible")
            self.assertNotIn("boxes", public_spec(spec))
            text = runtime_text(spec)
            self.assertTrue(text.startswith("GEFS_INTERIOR_MAP 2\natlas 3 2 256\n"))
            room_lines = [line for line in text.splitlines() if line.startswith("room ")]
            self.assertEqual(len(room_lines), len(rooms))
            for floor in range(4):
                self.assertTrue(any(f" {floor} " in line for line in room_lines))
            again = generate_building(building_type=kind, profile="concrete",
                                      floors=4, seed=17)
            self.assertEqual(text, runtime_text(build_interior_map_spec(again)))

        mixed, mixed_spec = specs["mixed-use"]
        mixed_rooms = {(r["room"], r["floor"]): r for r in mixed_spec["rooms"]}
        opening_owner = {}
        for (room_id, floor), room in mixed_rooms.items():
            for opening in room["openings"]:
                opening_owner[opening["id"]] = (room_id, floor, opening)
        self.assertEqual(opening_owner["front0:door:0"][:2], ("shop0", 0))
        self.assertEqual(opening_owner["front0:door:1"][:2], ("landing", 0))
        self.assertEqual(opening_owner["front0:door:2"][:2], ("shop1", 0))
        self.assertEqual(opening_owner["front0:display_window:3"][:2], ("shop0", 0))
        self.assertEqual(opening_owner["front0:display_window:4"][:2], ("shop1", 0))
        self.assertEqual(opening_owner["front0:display_window:3"][2]["occlusion"],
                         DISPLAY_WINDOW_POLICY)
        self.assertEqual(mixed_rooms[("shop0", 0)]["portals"][1]["occlusion"],
                         DISPLAY_WINDOW_POLICY)
        self.assertEqual(opening_owner["rear0:window:0"][:2], ("landing", 0))
        for floor in range(1, 4):
            self.assertEqual(opening_owner[f"front{floor}:window:0"][:2],
                             (f"home{floor}_0_living", floor))
            self.assertEqual(opening_owner[f"front{floor}:door:1"][2]["occlusion"],
                             BALCONY_DOOR_POLICY)
            self.assertEqual(opening_owner[f"front{floor}:window:2"][:2],
                             (f"home{floor}_1_living", floor))
            self.assertEqual(opening_owner[f"front{floor}:door:3"][2]["occlusion"],
                             BALCONY_DOOR_POLICY)
            self.assertEqual(opening_owner[f"rear{floor}:window:0"][:2],
                             ("landing", floor))
            self.assertEqual(opening_owner[f"rear{floor}:window:1"][:2],
                             (f"home{floor}_0_bedroom", floor))
            self.assertEqual(opening_owner[f"rear{floor}:window:2"][:2],
                             (f"home{floor}_1_bedroom", floor))
        door_policies = {d["opening"]: d for d in mixed_spec["doors"]}
        self.assertEqual(len(door_policies), 9)
        for name in ("front0:door:0", "front0:door:1", "front0:door:2"):
            self.assertEqual(door_policies[name]["policy"], "transparent-glazed-entrance")
            self.assertTrue(door_policies[name]["transparent"])
            self.assertTrue(door_policies[name]["movable"])
        self.assertEqual(door_policies["front0:door:1"]["leaves"], ["residential_entrance"])
        self.assertEqual(door_policies["front0:door:0"]["leaves"],
                         ["shopfront_0_0", "shopfront_0_1"])
        self.assertEqual(door_policies["front0:door:2"]["leaves"],
                         ["shopfront_2_0", "shopfront_2_1"])
        for name, policy in door_policies.items():
            if ":door:1" == name[-7:] or ":door:3" == name[-7:]:
                if name.startswith("front") and not name.startswith("front0"):
                    self.assertEqual(policy["policy"], BALCONY_DOOR_POLICY)
                    self.assertEqual(policy["leaves"], [f"balcony{policy['floor']}_"
                                                       f"{'0' if name.endswith(':1') else '1'}"])
        # Exact portal span/outset for the transparent shop display window.
        display_portal = mixed_rooms[("shop0", 0)]["portals"][1]
        self.assertAlmostEqual(display_portal["low"][0], .47, places=6)
        self.assertAlmostEqual(display_portal["high"][0], 2.12, places=6)
        self.assertAlmostEqual(display_portal["low"][2], .27, places=6)
        self.assertAlmostEqual(display_portal["high"][2], 2.66, places=6)
        # Balcony doors keep their real leaf ids and remain transparent movers.
        for name, policy in door_policies.items():
            if policy["policy"] == BALCONY_DOOR_POLICY:
                self.assertEqual(len(policy["leaves"]), 1)
                self.assertTrue(policy["leaves"][0].startswith("balcony"))

        walkup, walkup_spec = specs["walkup"]
        walkup_rooms = {(r["room"], r["floor"]): r for r in walkup_spec["rooms"]}
        walkup_owner = {}
        for (room_id, floor), room in walkup_rooms.items():
            for opening in room["openings"]:
                walkup_owner.setdefault(opening["id"], []).append(
                    (room_id, floor, opening["segment"], tuple(opening["span"]),
                     opening.get("occlusion")))
        for entries in walkup_owner.values():
            entries.sort(key=lambda item: item[2])
        def assert_segment(record, owner, floor, segment, span, occlusion=None):
            self.assertEqual(record[0:3], (owner, floor, segment))
            self.assertEqual(record[4], occlusion)
            self.assertAlmostEqual(record[3][0], span[0], places=5)
            self.assertAlmostEqual(record[3][1], span[1], places=5)

        self.assertEqual(len(walkup_owner["front0:door:0"]), 1)
        assert_segment(walkup_owner["front0:door:0"][0], "landing", 0, 0,
                       (7.15, 8.45), "transparent-glazed-entrance")
        self.assertEqual(walkup_spec["doors"][0]["leaves"], ["residential_entrance"])
        front0_wall = next(w for w in walkup.walls
                           if w["owner"] == "shell" and w["id"] == "front0")
        split_two = walkup_owner["front0:window:2"]
        self.assertEqual(len(split_two), 2)
        assert_segment(split_two[0], "home0_0_living", 0, 0,
                       (front0_wall["openings"][2][0], 6.05))
        assert_segment(split_two[1], "landing", 0, 1,
                       (6.05, front0_wall["openings"][2][1]))
        split_three = walkup_owner["front0:window:3"]
        self.assertEqual(len(split_three), 2)
        assert_segment(split_three[0], "landing", 0, 0,
                       (front0_wall["openings"][3][0], 9.55))
        assert_segment(split_three[1], "home0_1_living", 0, 1,
                       (9.55, front0_wall["openings"][3][1]))
        assert_segment(walkup_owner["rear0:window:0"][0], "landing", 0, 0, (7.25, 8.35))
        # Portal quads stop at the real partition faces; the wall end remains
        # visible instead of a portal crossing the partition.
        split_portals = {(p["opening"], p["segment"]): p
                         for r in walkup_spec["rooms"] for p in r["portals"]}
        self.assertAlmostEqual(split_portals[("front0:window:2", 0)]["high"][0], 5.95,
                               places=6)
        self.assertAlmostEqual(split_portals[("front0:window:2", 1)]["low"][0], 6.15,
                               places=6)
        self.assertAlmostEqual(split_portals[("front0:window:3", 0)]["high"][0], 9.45,
                               places=6)
        self.assertAlmostEqual(split_portals[("front0:window:3", 1)]["low"][0], 9.65,
                               places=6)
        assert_segment(walkup_owner["front0:window:1"][0], "home0_0_living", 0, 0,
                       (front0_wall["openings"][1][0], front0_wall["openings"][1][1]))
        assert_segment(walkup_owner["front0:window:4"][0], "home0_1_living", 0, 0,
                       (front0_wall["openings"][4][0], front0_wall["openings"][4][1]))
        for floor in range(1, 4):
            wall = next(w for w in walkup.walls
                        if w["owner"] == "shell" and w["id"] == f"front{floor}")
            for index, unit in ((0, 0), (1, 0), (2, 1), (3, 1)):
                a, b = wall["openings"][index][0:2]
                assert_segment(walkup_owner[f"front{floor}:window:{index}"][0],
                               f"home{floor}_{unit}_living", floor, 0, (a, b))
        for floor in range(4):
            wall = next(w for w in walkup.walls
                        if w["owner"] == "shell" and w["id"] == f"rear{floor}")
            for index, (owner, span) in enumerate((
                    ("landing", (7.25, 8.35)),
                    (f"home{floor}_0_bedroom", (2.2, 3.85)),
                    (f"home{floor}_1_bedroom", (11.75, 13.4)))):
                a, b = wall["openings"][index][0:2]
                self.assertAlmostEqual(a, span[0], places=5)
                self.assertAlmostEqual(b, span[1], places=5)
                assert_segment(walkup_owner[f"rear{floor}:window:{index}"][0],
                               owner, floor, 0, (a, b))
        # Default five-storey mixed-use is supported by the same room logic.
        default_mixed = generate_building(building_type="mixed-use", profile="concrete",
                                          seed=1)
        self.assertEqual(default_mixed.floors, 5)
        default_spec = build_interior_map_spec(default_mixed)
        self.assertIsNotNone(default_spec)
        self.assertEqual(len(default_spec["rooms"]), 23)
        self.assertEqual(len(default_spec["excluded"]), 16)

    def test_interior_map_p1r_rotation_dual_instance_and_parallax(self):
        import math
        from city_building.interior_map import build_interior_map_spec

        def hit_local(box_min, box_max, origin, yaw, cam_world, target_world):
            c, s = math.cos(yaw), math.sin(yaw)
            rel = [cam_world[i] - origin[i] for i in range(3)]
            ray = [target_world[i] - cam_world[i] for i in range(3)]
            o = [rel[0] * c + rel[1] * s, -rel[0] * s + rel[1] * c, rel[2]]
            d = [ray[0] * c + ray[1] * s, -ray[0] * s + ray[1] * c, ray[2]]
            safe = [v if abs(v) >= 1e-8 else (1e-8 if v >= 0 else -1e-8) for v in d]
            inv = [1.0 / v for v in safe]
            a = [(box_min[i] - o[i]) * inv[i] for i in range(3)]
            b = [(box_max[i] - o[i]) * inv[i] for i in range(3)]
            tmin = [min(a[i], b[i]) for i in range(3)]
            tmax = [max(a[i], b[i]) for i in range(3)]
            tn = max(tmin)
            tf = min(tmax)
            if not (tf > max(tn, 0.0) and tf > 0.0):
                return None
            x, y, z = (o[i] + d[i] * tf for i in range(3))
            size = [box_max[i] - box_min[i] for i in range(3)]
            if tf == tmax[0]:
                return (0, (box_max[1] - y) / size[1], (z - box_min[2]) / size[2]) \
                    if d[0] > 0 else (1, (y - box_min[1]) / size[1],
                                      (z - box_min[2]) / size[2])
            if tf == tmax[1]:
                return (2, (x - box_min[0]) / size[0], (z - box_min[2]) / size[2]) \
                    if d[1] > 0 else (3, (box_max[0] - x) / size[0],
                                      (z - box_min[2]) / size[2])
            return (4, (box_max[0] - x) / size[0], (y - box_min[1]) / size[1]) \
                if d[2] > 0 else (5, (x - box_min[0]) / size[0],
                                  (y - box_min[1]) / size[1])

        cases = [
            ("mixed-use", dict(floors=4, seed=17), "shop0", 0,
             [(1.5, -2.0, 1.57), (1.0, -1.7, 1.57), (2.0, -1.7, 1.57)],
             [(1.5, 0.21, 1.5), (1.2, 0.21, 1.4), (1.8, 0.21, 1.4)]),
            ("walkup", dict(seed=17), "home2_0_living", 2,
             [(1.5, -2.0, 7.5), (1.0, -1.7, 7.5), (2.0, -1.7, 7.5)],
             [(1.5, 0.21, 7.0), (1.2, 0.21, 6.9), (1.8, 0.21, 6.9)]),
        ]
        for kind, options, room_id, floor, cams, targets in cases:
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             **options)
                spec = build_interior_map_spec(building)
                room = next(r for r in spec["rooms"]
                            if r["room"] == room_id and r["floor"] == floor)
                box_min, box_max = room["box_min"], room["box_max"]
                placements = [((0, 0, 0), 0.0), ((40, 25, 4), math.pi / 2)]
                local_hits = []
                for origin, yaw in placements:
                    instance_hits = []
                    for cam, target in zip(cams, targets):
                        c, s = math.cos(yaw), math.sin(yaw)
                        def to_world(p, origin=origin, c=c, s=s):
                            return (origin[0] + c * p[0] - s * p[1],
                                    origin[1] + s * p[0] + c * p[1],
                                    origin[2] + p[2])
                        instance_hits.append(hit_local(
                            box_min, box_max, origin, yaw, to_world(cam),
                            to_world(target)))
                    local_hits.append(instance_hits)
                for first, second in zip(*local_hits):
                    self.assertIsNotNone(first)
                    self.assertEqual(first[0], second[0])
                    self.assertAlmostEqual(first[1], second[1], places=5)
                    self.assertAlmostEqual(first[2], second[2], places=5)
                self.assertNotAlmostEqual(local_hits[0][0][1], local_hits[0][1][1],
                                          places=4)
                # Same world ray from the rotated instance does not hit the
                # identity instance's room box (instances stay independent).
                self.assertIsNone(hit_local(box_min, box_max, (0, 0, 0), 0.0,
                                            (40, 25, 4), (41, 25, 5)))

    def test_interior_map_p1r_cli_default_off_and_out_of_scope_rejection(self):
        import contextlib
        import importlib.util
        import io
        import pathlib
        import sys
        import tempfile
        import types
        from unittest.mock import patch

        script = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "generate_city_building.py"
        spec = importlib.util.spec_from_file_location("generate_city_building_p1r_under_test",
                                                      script)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        calls = []

        def fake_export(building, out, bake_options=None, *, bake_door_window=False,
                        texture_repeat_m=None, interior_map=False):
            calls.append((building.building_type, building.profile, interior_map))

        fake_export_module = types.ModuleType("city_building.export")
        fake_export_module.export = fake_export
        import city_building
        previous_export = getattr(city_building, "export", None)
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            base = [str(script), "--", "--out", str(out), "--profile", "concrete", "--seed", "17"]
            with patch.dict(sys.modules, {"city_building.export": fake_export_module}):
                city_building.export = fake_export_module
                try:
                    with patch.object(sys, "argv", base + ["--building-type", "mixed-use",
                                                           "--floors", "4"]):
                        cli.main()
                    self.assertEqual(calls[-1], ("mixed-use", "concrete", False))
                    with patch.object(sys, "argv", base + ["--building-type", "walkup"]):
                        cli.main()
                    self.assertEqual(calls[-1], ("walkup", "concrete", False))
                    for args, pattern in (
                            (["--building-type", "mixed-use", "--profile", "masonry"],
                             "concrete profile"),
                            (["--building-type", "walkup", "--profile", "masonry"],
                             "concrete profile"),
                            (["--building-type", "mixed-use", "--floors", "4",
                              "--exhaust", "roof-shafts"], "roof-shafts")):
                        stderr = io.StringIO()
                        with self.assertRaises(SystemExit) as raised, \
                                contextlib.redirect_stderr(stderr):
                            with patch.object(sys, "argv", base + ["--interior-map"] + args):
                                cli.main()
                        self.assertEqual(raised.exception.code, 2)
                        self.assertRegex(stderr.getvalue(), pattern)
                    before = len(calls)
                    with patch.object(sys, "argv", base + ["--building-type", "mixed-use",
                                                           "--floors", "4", "--interior-map"]):
                        cli.main()
                    self.assertEqual(calls[-1], ("mixed-use", "concrete", True))
                    self.assertEqual(len(calls), before + 1)
                finally:
                    if previous_export is None:
                        del city_building.export
                    else:
                        city_building.export = previous_export

    def test_interior_mapping_links_rooms_openings_and_capture_gaps(self):
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                mapping = json.loads(json.dumps(building_metadata(building, [])
                                                ["interior_mapping"]))
                self.assertEqual(mapping["status"], "offline-prototype-input")
                self.assertEqual(mapping["design"], building.interior["design"])
                self.assertFalse(mapping["capture_contract"]["runtime_changes"])
                self.assertTrue(mapping["gaps"])
                room_summary = {(r["room"], r["floor"]): r
                                for r in building.interior["rooms"]}
                mapped = {(r["id"], r["floor"]): r for r in mapping["rooms"]}
                self.assertEqual(set(mapped), set(room_summary))
                for (room_id, floor), record in mapped.items():
                    self.assertAlmostEqual(record["z_floor"], floor * building.h)
                    self.assertGreater(record["z_ceiling"], record["z_floor"])
                    x0, y0, x1, y1 = record["rect"]
                    for anchor in record["capture_anchors"]:
                        ax, ay, az = anchor["position"]
                        self.assertTrue(x0 <= ax <= x1 and y0 <= ay <= y1)
                        self.assertAlmostEqual(az, record["z_floor"] +
                                               mapping["eye_height_m"], places=4)
                    self.assertEqual(record["pieces"], room_summary[(room_id, floor)]["pieces"])
                self.assertTrue(any(w["rooms"] for w in mapping["windows"]))
                self.assertTrue(any(d["rooms"] for d in mapping["doors"]))
                for opening in mapping["windows"] + mapping["doors"]:
                    self.assertEqual(opening["kind"] in ("window", "door"), True)
                    self.assertLess(opening["z_abs"][0], opening["z_abs"][1])
                    self.assertLess(opening["span"][0], opening["span"][1])

    def test_interior_surfaces_and_lighting_design_follow_room_schedule(self):
        from city_building.appearance import interior_lights
        from city_building.visibility import Visibility
        for kind, options in (("library-hall", {"library_form": "wing"}),
                              ("market-hall", {"market_form": "linear"})):
            with self.subTest(kind=kind):
                building = generate_building(building_type=kind, profile="concrete",
                                             seed=17, **options)
                surfaces = building.interior_surfaces
                self.assertEqual(surfaces["status"], "procedural-design-prototype")
                self.assertFalse(surfaces["compliance_claim"])
                self.assertFalse(surfaces["daylight_simulation"])
                self.assertTrue(surfaces["not_claimed"])
                room_keys = {(r["room"], r["floor"]) for r in building.interior["rooms"]}
                records = surfaces["rooms"]
                self.assertEqual({(r["room"], r["floor"]) for r in records}, room_keys)
                schedule = building.interior_lighting
                lights = list(interior_lights(Visibility(building).cells, building))
                names = [light[0] for light in lights]
                self.assertEqual(len(names), len(set(names)))
                for record in records:
                    key = (record["room"], record["floor"])
                    self.assertIn(record["wall"]["base_material"], SURFACES)
                    self.assertIn(record["floor_finish"]["material"], SURFACES)
                    self.assertIn(record["ceiling"]["material"], SURFACES)
                    if record["wall"]["dado_material"]:
                        self.assertIn(record["wall"]["dado_material"], SURFACES)
                        self.assertGreater(record["wall"]["dado_height_m"], .5)
                    self.assertTrue(record["daylight"]["strategy"])
                    self.assertTrue(record["artificial"]["strategy"])
                    summary = record["lighting_schedule"]
                    self.assertEqual(summary["fixtures"], len(schedule[record["room"]]))
                    self.assertEqual(
                        summary["panels"] + summary["flush"] + summary["track_spots"],
                        summary["fixtures"])
                    self.assertGreater(summary["fixtures"], 0)
                    for spec in schedule[record["room"]]:
                        self.assertIn(spec["form"], ("panel", "flush", "track"))
                wall_items = [i for i in building.interior["items"]
                              if i["kind"] == "wall_finishes"]
                self.assertEqual({(i["room"], i["floor"]) for i in wall_items}, room_keys)
                self.assertTrue(all(not i["collision"] for i in wall_items))
                for floor in (0, 1):
                    detail = building.chunks.get(f"detail{floor}", ())
                    self.assertTrue(any(b.material == "baseboard" for b in detail))
                    self.assertTrue(any(b.material in ("shop_paint", "concrete", "wainscot")
                                        for b in detail))

    def test_interior_export_floor_and_ceiling_match_trade_room_designs(self):
        import sys
        import types
        from city_building import interior_surfaces

        building = generate_building(building_type="market-hall", profile="concrete",
                                     seed=17, market_form="linear")
        expected = {
            "market_stall_left_front": ("produce", "epoxy", "concrete"),
            "market_stall_left_rear": ("dry_goods", "vinyl", "ceiling_paint"),
            "market_stall_right_front": ("crafts", "timber", "ceiling_paint"),
            "market_stall_right_rear": ("books", "timber", "timber"),
        }
        rooms = {room["id"]: room for room in building.rooms}
        designs = building.interior_room_designs
        records = {(record["room"], record["floor"]): record
                   for record in building.interior_surfaces["rooms"]}
        for room_id, (trade, floor_material, ceiling_material) in expected.items():
            room = rooms[room_id]
            self.assertEqual(room.get("trade"), trade)
            design = designs.get((room_id, room["floor"]))
            self.assertIsNotNone(design, f"{room_id} missing from interior_room_designs")
            self.assertEqual(design, interior_surfaces.room_design(room_id, trade))
            self.assertEqual(design["floor"]["material"], floor_material)
            self.assertEqual(design["ceiling"]["material"], ceiling_material)
            record = records[(room_id, room["floor"])]
            self.assertEqual(record["floor_finish"]["material"], floor_material)
            self.assertEqual(record["ceiling"]["material"], ceiling_material)

        # Shared path for non-trade rooms stays keyed without a trade.
        for record in building.interior_surfaces["rooms"]:
            room_id = record["room"]
            if room_id.startswith("market_stall_"):
                continue
            self.assertEqual(designs.get((room_id, record["floor"])),
                             interior_surfaces.room_design(room_id))
        library = generate_building(building_type="library-hall", profile="concrete",
                                    seed=17, library_form="wing")
        for record in library.interior_surfaces["rooms"]:
            self.assertEqual(library.interior_room_designs.get((record["room"], record["floor"])),
                             interior_surfaces.room_design(record["room"]))

        # Exercise the actual export helpers with bpy/mathutils unavailable outside Blender.
        stubs = {}
        for name in ("bpy", "bpy_extras", "bpy_extras.mesh_utils", "mathutils"):
            if name in sys.modules:
                continue
            module = types.ModuleType(name)
            if name == "bpy":
                module.types = SimpleNamespace()
                module.data = SimpleNamespace()
            if name == "mathutils":
                module.Matrix = object
                module.Vector = object
            if name == "bpy_extras.mesh_utils":
                module.mesh_linked_uv_islands = lambda mesh: []
            stubs[name] = module
        sys.modules.update(stubs)
        try:
            from city_building import export
        finally:
            for name in stubs:
                sys.modules.pop(name, None)

        boxes = list(export.floor_finishes(building, 0, []))
        floor_boxes = [box for box in boxes if box.high[2] <= .02]
        ceiling_boxes = [box for box in boxes if box.low[2] >= 2.8]

        def surface_at(candidates, x, y, label):
            hits = [box.material for box in candidates
                    if box.low[0] <= x <= box.high[0] and box.low[1] <= y <= box.high[1]]
            self.assertEqual(len(hits), 1, (label, x, y, hits))
            return hits[0]

        for room_id, (_, floor_material, ceiling_material) in expected.items():
            x0, y0, x1, y1 = rooms[room_id]["xy"]
            xs = (x0 + .2, (x0 + x1) / 2, x1 - .2)
            ys = (y0 + .2, (y0 + y1) / 2, y1 - .2)
            for x in xs:
                for y in ys:
                    self.assertEqual(surface_at(floor_boxes, x, y, f"{room_id} floor"),
                                     floor_material)
                    self.assertEqual(surface_at(ceiling_boxes, x, y, f"{room_id} ceiling"),
                                     ceiling_material)
