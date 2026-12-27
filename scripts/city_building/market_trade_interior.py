"""Trade-specific interior fit-out for the linear market stalls.

Structure owns stall boundaries, rooms, routes, fixed walls/openings and the
column-free envelope. Each stall's trade, counters, furniture, displays,
facilities, materials and lighting are authored here as interior design.
Seafood/bakery/flower trades are not selected for the four supported dry-trade
stall rooms; no refrigeration, water, drainage, cold-chain or hygiene function
is implemented or claimed.
"""

STALL_TRADE_IDS = {
    "market_stall_left_front": "stall-LF",
    "market_stall_left_rear": "stall-LR",
    "market_stall_right_front": "stall-RF",
    "market_stall_right_rear": "stall-RR",
}

TRADE_DESIGN = {
    "produce": dict(
        label="Fresh produce stall",
        layout="Sloped three-tier produce island facing the aisle, open stock shelving on the outer wall, passive cool-cabinet placeholder, crate/pallet display and bowls",
        display_forms="Timber stepped crates with red/green/yellow produce details and Infinigen bowl assets",
        materials="shop_joinery green island carcass, timber crates, steel cool-cabinet placeholder, epoxy floor",
        lighting="One recessed panel plus two cool-white track accents over the produce tiers",
        facilities=["stock shelving", "passive cool-cabinet placeholder (non-functional)"],
        unimplemented=["refrigeration/cold-chain cooling, condensate drainage and temperature control are not implemented"],
    ),
    "dry_goods": dict(
        label="Dry goods and bulk foods stall",
        layout="Long gravity-bin counter with scoopable bulk bins, outer-wall pantry shelving, sack stack and a weighing/scale desk",
        display_forms="Timber bulk bins with dry-goods fills, Infinigen jar assets, paper sacks and a box-built scale placeholder",
        materials="wainscot counter body, timber bins, baseboard/shop_sign sacks, vinyl floor",
        lighting="One recessed panel plus two warm track accents over bins and pantry shelving",
        facilities=["bulk bins", "pantry shelving", "sack storage", "scale placeholder (non-functional)"],
        unimplemented=["weighing/scale electronics and food-contact certification are not implemented"],
    ),
    "crafts": dict(
        label="Craft makers and studio stall",
        layout="Central work counter, outer-wall cell shelving for material bins, open display table and a toolboard with Infinigen work desk and stool",
        display_forms="Infinigen dining_table and bowl assets, folded textile/ceramic/tool boxes in shop_joinery/shop_sign/furniture materials",
        materials="shop_joinery work counter, timber top, timber floor, cell_shelf wood cubbies",
        lighting="Two neutral panels plus track accents over display table and workbench",
        facilities=["work counter", "material cubby shelving", "display table", "toolboard", "workbench desk"],
        unimplemented=["power tools, dust extraction and electrical outlets are not modeled"],
    ),
    "books": dict(
        label="Book and print stall",
        layout="Service counter with book stacks, outer-wall tall shelving, central browse table and reading chair in the wide room",
        display_forms="Infinigen large_shelf shelving, dining_table browse table, book_stack assets and multi-colour book rows",
        materials="wainscot counter body, timber top/floor, dark large_shelf shelving, warm timber ceiling",
        lighting="Two warm panels plus a single warm track accent over the browse table",
        facilities=["service counter", "tall wall shelving", "browse table", "reading chair"],
        unimplemented=["catalog/index system and reading-room acoustic treatment are not implemented"],
    ),
}


def _box(x0, y0, z0, x1, y1, z1, material):
    return ((x0, y0, z0), (x1, y1, z1), material)


def _rb(xa, xb, ya, yb, z0, z1, material):
    return _box(min(xa, xb), min(ya, yb), z0, max(xa, xb), max(ya, yb), z1, material)


def _span(c, half):
    return c - half, c + half


def _shelf_wall(plan, room, stall, kind, asset_id, ys, *, yaw, scale=1.0):
    x0, y0, x1, y1 = plan.room(room, 0)
    f = stall["facing"]
    for index, cy in enumerate(ys):
        if f > 0:
            sx = x0 + .01 + .1713
            use_yaw = 0
        else:
            sx = x1 - .01 - .1713
            use_yaw = 180
        plan.add_asset(room, 0, kind, asset_id, sx, cy, yaw_deg=use_yaw,
                       scale=scale, required=index == 0,
                       tags=(stall["trade"], "market_trade_stall"))


def _shelf_goods(plan, room, stall, kind, shelf_x, shelf_ys, trade):
    """Fill Infinigen large_shelf bays with trade-appropriate goods details."""
    x0, y0, x1, y1 = plan.room(room, 0)
    z = plan.zb(0)
    f = stall["facing"]
    boxes = []
    levels = (.084, .447, .812, 1.177, 1.543)
    for level_index, sy in enumerate(shelf_ys):
        for row, lvl in enumerate(levels):
            if (row + level_index) % 5 == 4 and trade != "books":
                continue
            zb = z + lvl + .018
            if trade == "books":
                for i in range(7):
                    by = sy - .38 + i * .108
                    h = (.25, .29, .27, .31)[(i + row + level_index) % 4]
                    mat = ("shop_joinery", "shop_sign", "shop_paint", "baseboard")[
                        (i * 3 + row + level_index) % 4]
                    if f > 0:
                        boxes.append(_box(shelf_x + .055, by, zb,
                                          shelf_x + .155, by + .085, zb + h, mat))
                    else:
                        boxes.append(_box(shelf_x - .155, by, zb,
                                          shelf_x - .055, by + .085, zb + h, mat))
            elif trade == "produce":
                for i in range(3):
                    by = sy - .36 + i * .25
                    mat = ("produce_green", "produce_red", "produce_yellow")[
                        (i + row + level_index) % 3]
                    if f > 0:
                        boxes.append(_box(shelf_x + .05, by, zb,
                                          shelf_x + .15, by + .20, zb + .17, mat))
                        boxes.append(_box(shelf_x + .065, by + .02, zb - .015,
                                          shelf_x + .14, by + .185, zb + .005, "timber"))
                    else:
                        boxes.append(_box(shelf_x - .15, by, zb,
                                          shelf_x - .05, by + .20, zb + .17, mat))
                        boxes.append(_box(shelf_x - .14, by + .02, zb - .015,
                                          shelf_x - .065, by + .185, zb + .005, "timber"))
            else:
                for i in range(3):
                    by = sy - .38 + i * .26
                    mat = ("baseboard", "produce_yellow", "shop_paint", "shop_sign")[
                        (i + row + level_index) % 4]
                    if f > 0:
                        boxes.append(_box(shelf_x + .05, by, zb,
                                          shelf_x + .15, by + .21, zb + .22, mat))
                        boxes.append(_box(shelf_x + .055, by + .04, zb + .22,
                                          shelf_x + .145, by + .17, zb + .25, "timber"))
                    else:
                        boxes.append(_box(shelf_x - .15, by, zb,
                                          shelf_x - .05, by + .21, zb + .22, mat))
                        boxes.append(_box(shelf_x - .145, by + .04, zb + .22,
                                          shelf_x - .055, by + .17, zb + .25, "timber"))
    if boxes:
        plan.add(room, 0, kind, (), boxes, collision=False, required=False,
                 record_skip=False, tags=(trade, "market_trade_stall"))


def _counter(plan, room, stall, kind, boxes, details, *, tags=()):
    return plan.add(room, 0, kind, boxes, details, collision=True, required=True,
                    tags=(stall["trade"], "market_trade_stall") + tuple(tags))


def _produce(plan, room, stall):
    x0, y0, x1, y1 = plan.room(room, 0)
    z = plan.zb(0)
    f = stall["facing"]
    cx, cy = stall["center"][0], stall["center"][1]
    wide = (x1 - x0) >= 4.0
    # --- stepped produce island (collision anchor at stall centre)
    xl, xr = cx - .36, cx + .36
    yl, yr = cy - 1.05, cy + 1.05
    boxes = [
        _box(xl, yl, z, xr, yr, z + .64, "shop_joinery"),
        _box(xl - .02, yl - .02, z + .64, xr + .02, yr + .02, z + .72, "timber"),
    ]
    details = []
    tier_specs = ((f * .19, .84, ("produce_green", "produce_red", "produce_yellow")),
                  (0.0, .96, ("produce_yellow", "produce_green", "produce_red")),
                  (-f * .19, 1.08, ("produce_red", "produce_yellow", "produce_green")))
    for tx, top, colors in tier_specs:
        xa, xb = cx + tx - .105, cx + tx + .105
        boxes.append(_box(min(xa, xb), cy - .94, z + .72, max(xa, xb), cy + .94,
                          z + top, "timber"))
        for i in range(6):
            py = cy - .78 + i * .31
            mat = colors[i % 3]
            details.append(_box(cx + tx - .075, py - .07, z + top + .005,
                                cx + tx + .075, py + .07, z + top + .075, mat))
        details.append(_box(cx + tx - .095, cy - .90, z + top - .008,
                            cx + tx + .095, cy + .90, z + top + .006, "shop_joinery"))
    _counter(plan, room, stall, "trade_produce_island", boxes, details,
             tags=("display",))
    # Infinigen bowls sit in the cube-row gaps on the lower customer tier
    for sy in (-.625, -.005, .615):
        plan.add_asset(room, 0, "trade_produce_bowl", "bowl",
                       cx + f * .19, cy + sy, scale=.8, collision=False,
                       z_base=z + .84, required=False, record_skip=False,
                       tags=(stall["trade"], "market_trade_stall"))
    # --- outer-wall stock shelving
    if wide:
        ys = [cy - 1.45, cy + 1.45]
    else:
        ys = [cy - 1.10]
    _shelf_wall(plan, room, stall, "trade_produce_stock_shelf", "large_shelf", ys,
                yaw=0, scale=1.0)
    shelf_x = (x0 + .01 + .1713) if f > 0 else (x1 - .01 - .1713)
    _shelf_goods(plan, room, stall, "trade_produce_shelf_goods", shelf_x, ys, "produce")
    # --- passive cool-cabinet placeholder against the outer wall (no cold chain claim)
    outer_x = x0 if f > 0 else x1
    sx = outer_x + (0.01 if f > 0 else -0.01)
    depth = .58 if wide else .44
    length = 1.15 if wide else .80
    cy_cool = cy + (.25 if wide else (2.75 if y1 < 11.6 else 1.45))
    xa, xb = (sx, sx + depth) if f > 0 else (sx - depth, sx)
    yc0, yc1 = cy_cool - length / 2, cy_cool + length / 2
    box = [
        _box(xa, yc0, z, xb, yc1, z + 1.55, "steel"),
        _box(xa - .01 if f > 0 else xa - .01, yc0 - .01, z + 1.55,
             xb + .01, yc1 + .01, z + 1.61, "metal"),
    ]
    det = []
    door_x = xb + .004 if f > 0 else xa - .004
    det.append(_box(door_x - .002, yc0 + .05, z + .12, door_x + .002, yc1 - .05,
                    z + 1.42, "shop_glass"))
    det.append(_box(door_x - .015, yc1 - .20, z + .85, door_x + .015, yc1 - .15,
                    z + 1.10, "metal"))
    for i in range(4):
        det.append(_box(door_x - .006, yc0 + .08, z + .2 + i * .14,
                        door_x + .006, yc1 - .08, z + .23 + i * .14, "fixture_body"))
    plan.add(room, 0, "trade_produce_cool_cabinet", box, det, collision=True,
             required=True, tags=(stall["trade"], "market_trade_stall",
                                  "placeholder_nonfunctional"))
    if wide:
        # pallet display and a small prep table in the operator zone
        px, py = 13.75, y0 + 1.15
        pallet_id = plan.add_asset(room, 0, "trade_produce_pallet", "pallet", px, py,
                                   scale=.5, required=False, record_skip=False,
                                   tags=(stall["trade"], "market_trade_stall"))
        if pallet_id:
            ptop = z + .2046 * .5
            plan.add(room, 0, "trade_produce_pallet_crates", [], [
                _box(px - .25, py - .22, ptop, px - .03, py + .02, ptop + .24, "baseboard"),
                _box(px + .0, py - .04, ptop, px + .24, py + .20, ptop + .20, "baseboard"),
                _box(px - .24, py - .21, ptop + .24, px - .04, py + .01, ptop + .29, "produce_yellow"),
            ], collision=False, required=False, record_skip=False,
                tags=(stall["trade"], "market_trade_stall"))
        ty = cy + (1.5 if y1 < 11.6 else -1.5)
        plan.add_asset(room, 0, "trade_produce_prep_table", "dining_table",
                       15.0, ty, scale=.8, required=False, record_skip=False,
                       tags=(stall["trade"], "market_trade_stall"))
        plan.add(room, 0, "trade_produce_prep_detail", [], [
            _box(14.72, ty - .22, z + .58, 15.02, ty + .05, z + .74, "timber"),
            _box(15.08, ty + .02, z + .58, 15.34, ty + .26, z + .70, "baseboard"),
        ], collision=False, required=False, record_skip=False,
            tags=(stall["trade"], "market_trade_stall"))


def _dry_goods(plan, room, stall):
    x0, y0, x1, y1 = plan.room(room, 0)
    z = plan.zb(0)
    f = stall["facing"]
    cx, cy = stall["center"][0], stall["center"][1]
    wide = (x1 - x0) >= 4.0
    xl, xr = cx - .33, cx + .33
    yl, yr = cy - 1.05, cy + 1.05
    boxes = [
        _box(xl, yl, z, xr, yr, z + .80, "wainscot"),
        _box(xl - .025, yl - .025, z + .80, xr + .025, yr + .025, z + .86, "timber"),
    ]
    details = []
    for i in range(4):
        by = cy - .96 + i * .48
        boxes.append(_box(xl + .03, by, z + .86, xr - .03, by + .42, z + 1.12, "timber"))
        details.append(_box(xl + .06, by + .04, z + 1.12, xr - .06, by + .38, z + 1.19,
                            ("baseboard", "produce_yellow", "shop_paint", "shop_sign")[i]))
        details.append(_box(xl + .09, by + .05, z + .93, xl + .12, by + .37, z + .96,
                            "steel"))
    # small box-built scale placeholder inside the counter run
    boxes.append(_box(cx - .10, cy - 1.02, z + .86, cx + .10, cy - .78, z + .98, "metal"))
    details.append(_box(cx - .08, cy - 1.00, z + .98, cx + .08, cy - .80, z + 1.00, "steel"))
    details.append(_box(cx - .015, cy - .90, z + 1.00, cx + .015, cy - .87, z + 1.17, "metal"))
    details.append(_box(cx - .06, cy - .95, z + 1.15, cx + .06, cy - .84, z + 1.27, "shop_joinery"))
    _counter(plan, room, stall, "trade_dry_goods_bulk_counter", boxes, details,
             tags=("display",))
    # outer-wall pantry shelving
    if wide:
        count = 4 if y1 < 11.6 else 3
        ys = [y0 + 1.05 + i * .973 for i in range(count)]
    else:
        ys = [cy - 1.10, cy - .13]
    _shelf_wall(plan, room, stall, "trade_dry_goods_pantry_shelf", "large_shelf", ys,
                yaw=0, scale=1.0)
    shelf_x = (x0 + .01 + .1713) if f > 0 else (x1 - .01 - .1713)
    _shelf_goods(plan, room, stall, "trade_dry_goods_shelf_goods", shelf_x, ys, "dry_goods")
    # Infinigen jars on the bin tops as bulk containers
    jar_xy = ((cx, cy - .74), (cx, cy - .26), (cx, cy + .70))
    for jx, jy in jar_xy:
        plan.add_asset(room, 0, "trade_dry_goods_jar", "jar", jx, jy, scale=1.8,
                       collision=False, z_base=z + 1.13, required=False,
                       record_skip=False, tags=(stall["trade"], "market_trade_stall"))
    # sack stack against the outer wall
    outer_x = x0 if f > 0 else x1
    sx = outer_x + (.01 if f > 0 else -.01)
    sy = cy + ((1.48 if y1 >= 11.6 else 0.0) if wide else
               (2.70 if y1 < 11.6 else 1.48))
    if wide and y1 < 11.6:
        sy = y1 - .95
    xa, xb = (sx, sx + .46) if f > 0 else (sx - .46, sx)
    sboxes = [
        _box(xa, sy - .42, z, xb, sy + .42, z + .30, "baseboard"),
        _box(xa + .03, sy - .32, z + .30, xb - .03, sy + .32, z + .60, "baseboard"),
        _box(xa + .07, sy - .22, z + .60, xb - .07, sy + .20, z + .82, "shop_sign"),
    ]
    sdet = [
        _box(xa + .04, sy - .38, z + .30, xb - .04, sy - .34, z + .58, "timber"),
        _box(xa + .08, sy + .18, z + .60, xb - .08, sy + .22, z + .80, "timber"),
        _box(xa + .15, sy - .12, z + .82, xa + .30, sy + .02, z + .90, "baseboard"),
    ]
    plan.add(room, 0, "trade_dry_goods_sacks", sboxes, sdet, collision=True,
             required=True, tags=(stall["trade"], "market_trade_stall"))
    if wide:
        # weighing / packing desk and pallet of sacks in the operator zone
        ty = cy + (1.5 if y1 < 11.6 else -1.6)
        plan.add_asset(room, 0, "trade_dry_goods_scale_desk", "desk",
                       15.45, ty, yaw_deg=90, scale=.9, required=False,
                       record_skip=False, tags=(stall["trade"], "market_trade_stall"))
        plan.add(room, 0, "trade_dry_goods_desk_detail", [], [
            _box(15.30, ty - .16, z + .66, 15.56, ty + .10, z + .80, "metal"),
            _box(15.34, ty - .02, z + .80, 15.52, ty + .08, z + .86, "steel"),
            _box(15.34, ty + .18, z + .66, 15.58, ty + .42, z + .78, "baseboard"),
            _box(15.38, ty + .21, z + .78, 15.54, ty + .39, z + .84, "produce_yellow"),
        ], collision=False, required=False, record_skip=False,
            tags=(stall["trade"], "market_trade_stall"))
        px, py = 13.7, y0 + 1.2
        pallet_id = plan.add_asset(room, 0, "trade_dry_goods_pallet", "pallet",
                                   px, py, scale=.5, required=False,
                                   record_skip=False, tags=(stall["trade"], "market_trade_stall"))
        if pallet_id:
            ptop = z + .2046 * .5
            plan.add(room, 0, "trade_dry_goods_pallet_sacks", [], [
                _box(px - .23, py - .20, ptop, px + .02, py + .04, ptop + .28, "baseboard"),
                _box(px - .02, py - .02, ptop, px + .23, py + .22, ptop + .22, "shop_sign"),
            ], collision=False, required=False, record_skip=False,
                tags=(stall["trade"], "market_trade_stall"))


def _crafts(plan, room, stall):
    x0, y0, x1, y1 = plan.room(room, 0)
    z = plan.zb(0)
    f = stall["facing"]
    cx, cy = stall["center"][0], stall["center"][1]
    wide = (x1 - x0) >= 4.0
    xl, xr = cx - .36, cx + .36
    yl, yr = cy - 1.02, cy + 1.02
    boxes = [
        _box(xl, yl, z, xr, yr, z + .80, "shop_joinery"),
        _box(xl - .03, yl - .03, z + .80, xr + .03, yr + .03, z + .88, "timber"),
        _box(xl + .02, yl + .06, z + .20, xl + .06, yr - .06, z + .78, "timber") if f > 0
        else _box(xr - .06, yl + .06, z + .20, xr - .02, yr - .06, z + .78, "timber"),
    ]
    details = []
    # tool tray, vise and material blanks on the work counter
    details.append(_box(cx - .22, cy - .70, z + .88, cx + .10, cy - .40, z + .94, "steel"))
    details.append(_box(cx - .15, cy - .64, z + .94, cx - .05, cy - .46, z + .99, "shop_sign"))
    details.append(_box(cx + .08, cy + .42, z + .88, cx + .20, cy + .72, z + 1.02, "metal"))
    for i in range(3):
        details.append(_box(cx - .20 + (i % 2) * .18, cy + .05 + i * .10, z + .88,
                            cx - .08 + (i % 2) * .18, cy + .15 + i * .10, z + .94 + .02 * i,
                            ("furniture", "shop_paint", "shop_sign")[i]))
    _counter(plan, room, stall, "trade_crafts_work_counter", boxes, details,
             tags=("display", "workbench"))
    # outer-wall cell shelving for material cubbies
    cell_x = (x0 + .01 + .3631 * .85 / 2) if f > 0 else (x1 - .01 - .3631 * .85 / 2)
    cell_yaw = 180 if f > 0 else 0
    if wide:
        cell_ys = [cy - 1.45, cy + 1.45]
    else:
        cell_ys = [cy - 1.40 if y1 < 11.6 else cy - .40]
    for index, ccy in enumerate(cell_ys):
        plan.add_asset(room, 0, "trade_crafts_cell_shelf", "cell_shelf",
                       cell_x, ccy, yaw_deg=cell_yaw, scale=.85,
                       required=index == 0, tags=(stall["trade"], "market_trade_stall"))
        plan.add(room, 0, "trade_crafts_cell_fill", [], [
            _box(cell_x - .10, ccy - .52, z + .05, cell_x + .10, ccy - .34, z + .20, "furniture"),
            _box(cell_x - .10, ccy - .10, z + .05, cell_x + .10, ccy + .08, z + .18, "shop_sign"),
            _box(cell_x - .10, ccy + .33, z + .05, cell_x + .10, ccy + .51, z + .22, "baseboard"),
        ], collision=False, required=False, record_skip=False,
            tags=(stall["trade"], "market_trade_stall"))
    # display table + bowls and folded goods
    if wide:
        ty = (cy - 1.7) if y1 < 11.6 else (cy - 1.6)
        tx = 14.4
    elif y1 < 11.6:
        ty, tx = cy + 2.70, 5.05
    else:
        ty, tx = cy, 5.45
    table_id = plan.add_asset(room, 0, "trade_crafts_display_table", "dining_table",
                              tx, ty, scale=.85, required=True,
                              tags=(stall["trade"], "market_trade_stall"))
    if table_id:
        ttop = z + .7296 * .85
        plan.add_asset(room, 0, "trade_crafts_bowl_a", "bowl", tx - .18, ty - .12,
                       scale=1.35, collision=False, z_base=ttop, required=False,
                       record_skip=False, tags=(stall["trade"], "market_trade_stall"))
        plan.add_asset(room, 0, "trade_crafts_bowl_b", "bowl", tx + .15, ty + .10,
                       scale=1.1, collision=False, z_base=ttop, required=False,
                       record_skip=False, tags=(stall["trade"], "market_trade_stall"))
        plan.add(room, 0, "trade_crafts_table_detail", [], [
            _box(tx - .30, ty + .06, ttop, tx - .04, ty + .30, ttop + .10, "furniture"),
            _box(tx + .05, ty - .28, ttop, tx + .32, ty - .02, ttop + .08, "shop_sign"),
            _box(tx + .08, ty - .26, ttop + .08, tx + .30, ty - .04, ttop + .12, "shop_paint"),
        ], collision=False, required=False, record_skip=False,
            tags=(stall["trade"], "market_trade_stall"))
    # toolboard mounted on the outer wall above the cell shelving (non-colliding)
    outer_x = x0 if f > 0 else x1
    wall_face = outer_x + (.002 if f > 0 else -.002)
    tb_y0 = cell_ys[0] - .78
    tb_y1 = cell_ys[0] + .78
    if f > 0:
        bx0, bx1 = outer_x + .002, outer_x + .022
    else:
        bx0, bx1 = outer_x - .022, outer_x - .002
    tb = [
        _box(bx0, tb_y0, z + 1.04, bx1, tb_y1, z + 1.94, "shop_joinery"),
        _box(bx0, tb_y0 - .02, z + 1.02, bx1, tb_y0, z + 1.96, "timber"),
        _box(bx0, tb_y1, z + 1.02, bx1, tb_y1 + .02, z + 1.96, "timber"),
        _box(bx0, tb_y0 - .02, z + 1.02, bx1, tb_y1 + .02, z + 1.04, "timber"),
        _box(bx0, tb_y0 - .02, z + 1.94, bx1, tb_y1 + .02, z + 1.96, "timber"),
    ]
    face = bx1 if f > 0 else bx0
    for i in range(3):
        hy = tb_y0 + .22 + i * .45
        tb.append(_box(face - .012 if f > 0 else face - .012, hy,
                       z + 1.22 + .08 * (i % 2),
                       face + .012, hy + .045,
                       z + 1.58 + .08 * (i % 2), "metal"))
    plan.add(room, 0, "trade_crafts_toolboard", [], tb, collision=False,
             required=False, record_skip=False,
             tags=(stall["trade"], "market_trade_stall"))
    if wide:
        wb_y = (cy + 1.15) if y1 < 11.6 else (cy + 1.05)
        wb_x = 16.0
        plan.add_asset(room, 0, "trade_crafts_work_desk", "desk", wb_x, wb_y,
                       yaw_deg=0, scale=.9, required=False, record_skip=False,
                       tags=(stall["trade"], "market_trade_stall"))
        plan.add(room, 0, "trade_crafts_desk_detail", [], [
            _box(wb_x - .22, wb_y - .38, z + .70, wb_x - .02, wb_y - .18, z + .82, "metal"),
            _box(wb_x + .06, wb_y + .05, z + .70, wb_x + .28, wb_y + .24, z + .76, "shop_paint"),
            _box(wb_x - .24, wb_y + .12, z + .70, wb_x - .02, wb_y + .32, z + .76, "shop_sign"),
        ], collision=False, required=False, record_skip=False,
            tags=(stall["trade"], "market_trade_stall"))
        plan.add_asset(room, 0, "trade_crafts_stool", "bar_chair", 15.25,
                       wb_y - .65, yaw_deg=0, scale=.55, required=False,
                       record_skip=False, tags=(stall["trade"], "market_trade_stall"))


def _books(plan, room, stall):
    x0, y0, x1, y1 = plan.room(room, 0)
    z = plan.zb(0)
    f = stall["facing"]
    cx, cy = stall["center"][0], stall["center"][1]
    wide = (x1 - x0) >= 4.0
    xl, xr = cx - .34, cx + .34
    yl, yr = cy - 1.00, cy + 1.00
    boxes = [
        _box(xl, yl, z, xr, yr, z + .78, "wainscot"),
        _box(xl - .03, yl - .03, z + .78, xr + .03, yr + .03, z + .86, "timber"),
    ]
    details = []
    # raised cash desk block and book rows on the customer face/top
    boxes.append(_box(xl + .10, cy - .32, z + .86, xr - .10, cy + .34, z + 1.18, "shop_joinery"))
    details.append(_box(xl + .16, cy - .22, z + 1.18, xr - .16, cy + .24, z + 1.20, "stone"))
    for i in range(6):
        by = cy - .92 + i * .31
        if abs(by - cy) < .38:
            continue
        details.append(_box(xl + .04, by, z + .86, xr - .04, by + .20,
                            z + .86 + .16 + .025 * (i % 3),
                            ("shop_joinery", "shop_sign", "shop_paint", "baseboard")[i % 4]))
    _counter(plan, room, stall, "trade_books_service_counter", boxes, details,
             tags=("display", "service"))
    plan.add_asset(room, 0, "trade_books_counter_stack", "book_stack",
                   cx + f * .05, cy + .62, scale=.6, yaw_deg=20, collision=False,
                   z_base=z + .86, required=False, record_skip=False,
                   tags=(stall["trade"], "market_trade_stall"))
    # tall outer-wall shelving
    if wide:
        ys = [y0 + .75 + i * .973 for i in range(4)]
    else:
        ys = ([cy - 1.10, cy + 2.70] if y1 < 11.6 else [cy - 1.10, cy + 1.25])
    _shelf_wall(plan, room, stall, "trade_books_wall_shelf", "large_shelf", ys,
                yaw=0, scale=1.0)
    shelf_x = (x0 + .01 + .1713) if f > 0 else (x1 - .01 - .1713)
    _shelf_goods(plan, room, stall, "trade_books_shelf_goods", shelf_x, ys, "books")
    if wide:
        ty = (cy - 1.65) if y1 < 11.6 else (cy - 1.6)
        tx = 14.4
        table_id = plan.add_asset(room, 0, "trade_books_browse_table", "dining_table",
                                  tx, ty, scale=.85, required=True,
                                  tags=(stall["trade"], "market_trade_stall"))
        if table_id:
            ttop = z + .7296 * .85
            plan.add_asset(room, 0, "trade_books_table_stack_a", "book_stack",
                           tx - .16, ty - .10, scale=.65, yaw_deg=15, collision=False,
                           z_base=ttop, required=False, record_skip=False,
                           tags=(stall["trade"], "market_trade_stall"))
            plan.add_asset(room, 0, "trade_books_table_stack_b", "book_stack",
                           tx + .16, ty + .12, scale=.55, yaw_deg=-30, collision=False,
                           z_base=ttop, required=False, record_skip=False,
                           tags=(stall["trade"], "market_trade_stall"))
            plan.add(room, 0, "trade_books_table_detail", [], [
                _box(tx - .28, ty + .08, ttop, tx - .04, ty + .30, ttop + .07, "shop_paint"),
                _box(tx + .04, ty - .28, ttop, tx + .30, ty - .04, ttop + .06, "shop_sign"),
            ], collision=False, required=False, record_skip=False,
                tags=(stall["trade"], "market_trade_stall"))
        chair_y = (cy + 1.75) if y1 < 11.6 else (cy - 2.55)
        plan.add_asset(room, 0, "trade_books_reading_chair", "chair", 13.35,
                       chair_y, yaw_deg=90 if f < 0 else -90, scale=.85,
                       required=False, record_skip=False,
                       tags=(stall["trade"], "market_trade_stall"))


BUILDERS = {"produce": _produce, "dry_goods": _dry_goods,
            "crafts": _crafts, "books": _books}


def build_market_trade_stalls(plan):
    """Design and place every market stall interior by trade; return mapping."""
    building = plan.building
    mapping = []
    for stall in getattr(building, "stalls", ()):
        room = stall["room"]
        trade = stall["trade"]
        builder = BUILDERS.get(trade)
        if builder is None:
            continue
        before = len(plan.items)
        builder(plan, room, stall)
        items = plan.items[before:]
        design = TRADE_DESIGN[trade]
        mapping.append(dict(
            stable_id=STALL_TRADE_IDS.get(room, room),
            room=room, trade=trade, floor=stall.get("floor", 0),
            label=design["label"], footprint=list(stall["footprint"]),
            center=list(stall["center"]), facing=stall["facing"],
            customer_zone=list(stall["customer_zone"]),
            operator_zone=list(stall["operator_zone"]),
            service_needs=list(stall["service_needs"]),
            design=dict(layout=design["layout"], display_forms=design["display_forms"],
                        materials=design["materials"], lighting=design["lighting"],
                        facilities=list(design["facilities"]),
                        unimplemented=list(design["unimplemented"])),
            exported_items=[
                dict(id=item["id"], kind=item["kind"], collision=item["collision"],
                     source=item.get("source", "box"),
                     asset=item.get("asset"),
                     bounds=list(item["bounds"]),
                     triangles=item.get("triangles"))
                for item in items],
            assets=[dict(asset=item["asset"], kind=item["kind"], id=item["id"],
                         yaw_deg=item["yaw_deg"], scale=item["scale"])
                    for item in items if item.get("asset")],
            pieces=len(items),
            collision_pieces=sum(1 for item in items if item["collision"]),
        ))
    building.interior_stalls = mapping
    return mapping


def market_stalls_metadata(building):
    return getattr(building, "interior_stalls", [])
