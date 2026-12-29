"""Generate a mixed-use, walk-up, or public-hall building in Blender."""

import argparse
from pathlib import Path
import sys


def main():
    # Blender's --python does not guarantee that the script directory is on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from city_building import generate_building
    from city_building.appearance import texture_repeats
    from city_building.layout import PROFILES
    from city_building.market_stall import LINEAR_MARKET_TRADES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--building-type", choices=("mixed-use", "walkup", "market-hall", "library-hall"),
                        default="mixed-use")
    parser.add_argument("--profile", choices=PROFILES, default=None,
                        help="Default: concrete for independent public halls, masonry otherwise")
    parser.add_argument("--floors", type=int, choices=(2, 4, 5, 6))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lot-width", type=float)
    parser.add_argument("--library-form", choices=("wing", "compact", "auto"), default="wing")
    parser.add_argument("--library-width", type=float, help="Library frontage in metres (14.4 to 28.8)")
    parser.add_argument("--market-form", choices=("legacy", "linear"), default="legacy",
                        help="Select the experimental independent linear market layout")
    parser.add_argument("--market-trades", nargs=4, choices=LINEAR_MARKET_TRADES,
                        metavar=("LEFT_FRONT", "LEFT_REAR", "RIGHT_FRONT", "RIGHT_REAR"),
                        help="Set the four supported trade units in the linear market")
    parser.add_argument("--shop-trades", nargs=2, choices=LINEAR_MARKET_TRADES,
                        metavar=("LEFT_SHOP", "RIGHT_SHOP"),
                        help="Add a supported functional unit to each mixed-use street shop")
    parser.add_argument("--exhaust", choices=("sidewall", "roof-shafts"), default="sidewall")
    parser.add_argument("--street-doors", choices=("open", "closed"), default="open")
    parser.add_argument("--texture-repeat", nargs=3, action="append", default=[],
                        metavar=("MATERIAL", "WIDTH_M", "HEIGHT_M"),
                        help="Set metres per image repeat for a named material; repeatable")
    parser.add_argument("--bake-lighting", action="store_true", help="Bake four Cycles lightmap layers")
    parser.add_argument("--bake-door-window", action="store_true",
                        help="Also bake the first shop door's open-state window-light difference")
    parser.add_argument("--interior-map", action="store_true",
                        help="Export the opt-in shader ray-box interior map for the concrete "
                             "library-hall wing, concrete market-hall linear, or concrete "
                             "sidewall-exhaust mixed-use / walkup forms (default off)")
    parser.add_argument("--lightmap-size", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--lightmap-samples", type=int, choices=range(4, 129), default=128,
                        metavar="4..128")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.bake_door_window and (not args.bake_lighting or args.street_doors != "closed" or
                                 args.building_type != "mixed-use"):
        parser.error("--bake-door-window requires a baked mixed-use building with --street-doors closed")
    try:
        repeats = texture_repeats(args.texture_repeat)
        building = generate_building(building_type=args.building_type, profile=args.profile,
                                     floors=args.floors, seed=args.seed, lot_width=args.lot_width,
                                     exhaust=args.exhaust, street_doors=args.street_doors,
                                     library_form=args.library_form, library_width=args.library_width,
                                     market_form=args.market_form, market_trades=args.market_trades,
                                     shop_trades=args.shop_trades)
    except ValueError as error:
        parser.error(str(error))

    if args.interior_map:
        from city_building.interior_map import interior_map_scope_error
        scope_error = interior_map_scope_error(building)
        if scope_error is not None:
            parser.error(scope_error)

    from city_building.export import export

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    export(building, out, (args.lightmap_size, args.lightmap_samples) if args.bake_lighting else None,
           bake_door_window=args.bake_door_window, texture_repeat_m=repeats,
           interior_map=args.interior_map)


if __name__ == "__main__":
    main()
