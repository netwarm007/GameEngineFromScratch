"""Repeatable PBR maps and room fixtures shared by the Blender and GEFS exports."""

import math
import os
import struct
import tempfile
import zlib
from pathlib import Path

from .vegetation import LEAF_ATLAS


COLORS = {
    "brick": (.54, .24, .16), "masonry": (.56, .39, .31),
    "infill": (.73, .67, .54), "concrete": (.51, .53, .55),
    "partition": (.84, .82, .73), "glass": (.64, .79, .84),
    "timber": (.53, .37, .22), "roof": (.22, .25, .28),
    "furniture": (.27, .42, .34), "walkway": (.42, .42, .40),
    "stone": (.64, .58, .48), "frame": (.46, .38, .28),
    "metal": (.37, .40, .42), "steel": (.50, .53, .55),
    "shop_joinery": (.12, .29, .26), "shop_sign": (.53, .37, .20),
    "shop_glass": (.76, .86, .88), "door_wood": (.46, .27, .15),
    "shop_paint": (.79, .79, .73), "ceiling_paint": (.87, .86, .82),
    "baseboard": (.75, .70, .62), "wainscot": (.44, .31, .22),
    "epoxy": (.42, .45, .44), "vinyl": (.62, .60, .54),
    "fixture_diffuser": (.93, .91, .84), "fixture_body": (.25, .26, .25),
    "produce_red": (.72, .12, .07), "produce_green": (.18, .48, .12),
    "produce_yellow": (.88, .68, .10), "ice": (.72, .87, .92),
    "seafood": (.47, .55, .58), "bed_cover": (.24, .39, .56),
    "warm_brick": (.80, .60, .43), "limestone": (.96, .85, .70),
    "basalt": (.18, .17, .16), "pine_metal": (.19, .29, .26),
    "roof_seam": (.125, .195, .18), "brass": (.69, .54, .31),
    "oak_door": (.55, .35, .20), "smoked_glass": (.30, .40, .46),
    "grey_brick": (.38, .40, .41),
    "sidewalk_stone": (.55, .55, .52), "road": (.34, .35, .34),
    "soil": (.24, .19, .14), "foliage": (.31, .42, .29),
    "vegetation_bark": (.24, .14, .07), "vegetation_leaf": (.12, .34, .10),
    "school_furniture": (.48, .56, .63), "school_floor": (.84, .82, .77),
    "school_tile": (.78, .84, .85), "school_wall": (.95, .94, .91),
    "school_board": (.15, .27, .37), "school_sign_text": (.96, .94, .89),
    "school_wood": (.76, .60, .39),
}
# Pattern, repeat size in metres, metallic, roughness, opacity.
SURFACES = {
    "brick": ("asset", (2.05, 2.05), 0, .78, 1),
    "masonry": ("asset", (2.05, 2.05), 0, .84, 1),
    "infill": ("plaster", (1.00, 1.00), 0, .84, 1),
    "concrete": ("mineral", (1.15, 1.15), 0, .81, 1),
    "partition": ("plaster", (.95, .95), 0, .76, 1),
    "glass": ("glass", (1, 1), 0, .12, .25),
    "shop_glass": ("glass", (1, 1), 0, .10, .18),
    "timber": ("asset", (2.25, 2.25), 0, .53, 1),
    "door_wood": ("asset", (1.9, .95), 0, .43, 1),
    "frame": ("asset", (1.9, .95), 0, .55, 1),
    "shop_joinery": ("paint", (.70, .70), 0, .46, 1),
    "roof": ("mineral", (1.15, 1.15), 0, .91, 1),
    "furniture": ("plaster", (.80, .80), 0, .59, 1),
    "walkway": ("tile", (1.20, 1.20), 0, .89, 1),
    "stone": ("tile", (1.40, 1.40), 0, .68, 1),
    "metal": ("metal", (.65, .65), .82, .37, 1),
    "steel": ("metal", (.65, .65), .90, .28, 1),
    "shop_sign": ("plaster", (.85, .85), 0, .61, 1),
    "shop_paint": ("paint", (1, 1), 0, .68, 1),
    "ceiling_paint": ("paint", (1, 1), 0, .88, 1),
    "baseboard": ("paint", (1, 1), 0, .46, 1),
    "wainscot": ("asset", (1.9, .95), 0, .51, 1),
    "epoxy": ("resin", (.65, .65), 0, .31, 1),
    "vinyl": ("resin", (.85, .85), 0, .49, 1),
    "fixture_diffuser": ("solid", (1, 1), 0, .57, 1),
    "fixture_body": ("solid", (1, 1), 0, .42, 1),
    "produce_red": ("solid", (1, 1), 0, .55, 1),
    "produce_green": ("solid", (1, 1), 0, .55, 1),
    "produce_yellow": ("solid", (1, 1), 0, .55, 1),
    "ice": ("solid", (1, 1), 0, .3, 1),
    "seafood": ("solid", (1, 1), 0, .48, 1),
    "bed_cover": ("solid", (1, 1), 0, .7, 1),
    "warm_brick": ("asset", (.92, .86), 0, .78, 1),
    "limestone": ("mineral", (1.40, 1.40), 0, .68, 1),
    "basalt": ("mineral", (1.15, 1.15), 0, .55, 1),
    "pine_metal": ("metal", (.50, .50), .25, .43, 1),
    "roof_seam": ("metal", (.50, .50), .25, .40, 1),
    "brass": ("metal", (.30, .30), .90, .35, 1),
    "oak_door": ("asset", (1.90, .95), 0, .45, 1),
    "smoked_glass": ("glass", (1, 1), 0, .12, .42),
    "grey_brick": ("asset", (2.05, 2.05), 0, .80, 1),
    "sidewalk_stone": ("tile", (1.20, 1.20), 0, .89, 1),
    "road": ("mineral", (2, 2), 0, .91, 1),
    "soil": ("mineral", (1, 1), 0, .95, 1),
    "foliage": ("solid", (1, 1), 0, .80, 1),
    "vegetation_bark": ("mineral", (1, 1), 0, .88, 1),
    "vegetation_leaf": ("k41_atlas", (1, 1), 0, .70, 1),
    "school_furniture": ("paint", (.80, .80), 0, .58, 1),
    "school_floor": ("resin", (.85, .85), 0, .55, 1),
    "school_tile": ("tile", (1.20, 1.20), 0, .68, 1),
    "school_wall": ("paint", (1, 1), 0, .84, 1),
    "school_board": ("solid", (1, 1), 0, .72, 1),
    "school_sign_text": ("solid", (1, 1), 0, .42, 1),
    "school_wood": ("paint", (1.9, .95), 0, .50, 1),
}


def texture_repeats(overrides=()):
    """Return metres per texture repeat, preserving legacy defaults unless overridden."""
    repeats = {name: values[1] for name, values in SURFACES.items()}
    seen = set()
    for name, width, height in overrides:
        if name not in repeats or name in seen:
            raise ValueError(f"unknown or duplicate texture material: {name}")
        try:
            size = (float(width), float(height))
        except (TypeError, ValueError):
            raise ValueError(f"invalid texture repeat for {name}") from None
        if not all(math.isfinite(value) and value > 0 for value in size):
            raise ValueError(f"texture repeat for {name} must be finite and positive")
        seen.add(name)
        repeats[name] = size
    return repeats


def texture_scale_assessment(repeat, source_extent):
    """Compare one authored UV repeat with one source image's physical extent."""
    if len(repeat) != 2 or not all(math.isfinite(v) and v > 0 for v in repeat):
        raise ValueError("UV repeat must contain two positive finite dimensions")
    if source_extent is None:
        return dict(status="unknown", source_extent_m=None, uv_repeat_m=list(repeat))
    if len(source_extent) != 2 or not all(math.isfinite(v) and v > 0 for v in source_extent):
        raise ValueError("source extent must contain two positive finite dimensions")
    factors = [actual / source for actual, source in zip(repeat, source_extent)]
    return dict(status="matched" if all(abs(value - 1) < 1e-6 for value in factors) else "mismatch",
                source_extent_m=list(source_extent), uv_repeat_m=list(repeat),
                uv_multiplier_to_match_source=factors)


def package_texture_scale(metadata, material, source_extent):
    """Assess package UVs; legacy defaults are assumptions, not measured UVs."""
    if metadata is None:
        return dict(status="unknown", reason="missing building metadata",
                    source_extent_m=source_extent, uv_repeat_m=None)
    if "material_uv_repeat_m" not in metadata:
        repeat = texture_repeats()[material]
        origin = "legacy_default_assumed"
    else:
        repeat = metadata["material_uv_repeat_m"].get(material)
        if repeat is None:
            return dict(status="unknown", reason="missing material repeat",
                        source_extent_m=source_extent, uv_repeat_m=None)
        origin = "package_metadata"
    result = texture_scale_assessment(repeat, source_extent)
    result["repeat_origin"] = origin
    return result


BRICK = tuple(f"redbricks2b-{name}.png" for name in
              ("albedo", "normal", "metalness", "rough", "ao"))
WOOD = tuple(f"bamboo-wood-semigloss-{name}.png" for name in
             ("albedo", "normal", "metal", "roughness", "ao"))
FLOOR = tuple(f"mahogfloor_{name}.png" if name else None for name in
              ("basecolor", "normal", None, "roughness", "AO"))
SOURCE_MAPS = {"brick": BRICK, "masonry": BRICK, "timber": FLOOR,
               "door_wood": WOOD, "frame": WOOD, "wainscot": WOOD,
               "warm_brick": BRICK, "grey_brick": BRICK, "oak_door": WOOD}

# Brick-family members share one luminance/structure map plus one normal and
# one MRA backing in the shared cache; only base color is baked per recipe.
BRICK_FAMILY = {"brick": "red_brick", "masonry": "red_brick",
                "warm_brick": "warm_brick", "grey_brick": "grey_brick"}
BRICK_RECIPES = {
    "red_brick": dict(color=None, contrast=1.0, contrast_range=(.78, 1.25),
                      mortar=None, wear=None),
    "warm_brick": dict(color=COLORS["warm_brick"], contrast=1.40,
                       contrast_range=(.70, 1.32),
                       mortar=dict(threshold=1.24, strength=.34,
                                   color=(.86, .77, .61)),
                       wear=dict(strength=.05, scale=6.0)),
    "grey_brick": dict(color=COLORS["grey_brick"], contrast=1.35,
                       contrast_range=(.58, 1.42),
                       mortar=dict(threshold=1.10, strength=.85,
                                   color=(.22, .22, .21)),
                       wear=dict(strength=.10, scale=5.0)),
}

SIZE = 64


def shared_material_root():
    """Return the per-machine material cache shared by sibling worktrees."""
    configured = os.environ.get("GEFS_SHARED_MATERIAL_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    return repository.parent / "_shared-assets" / "city-materials"


def link_shared_file(shared_path, package_path, *, overwrite=True):
    """Reference a shared file without copying its contents into a package."""
    shared_path = Path(shared_path).resolve()
    package_path = Path(package_path)
    if not shared_path.is_file():
        raise FileNotFoundError(f"shared material is missing: {shared_path}")
    package_path.parent.mkdir(parents=True, exist_ok=True)

    if package_path.exists() or package_path.is_symlink():
        if package_path.is_dir() and not package_path.is_symlink():
            raise IsADirectoryError(package_path)
        if package_path.exists() and os.path.samefile(package_path, shared_path):
            return "existing"
        if not overwrite:
            raise FileExistsError(f"refusing to replace {package_path}")
        package_path.unlink()

    try:
        package_path.symlink_to(shared_path)
        return "symlink"
    except OSError:
        try:
            os.link(shared_path, package_path)
        except OSError as error:
            raise OSError(
                f"cannot create a symbolic or hard link for {package_path}; "
                "material copies are disabled"
            ) from error
        return "hardlink"


def _noise(x, y):
    seed = (x * 374761393 + y * 668265263) & 0xFFFFFFFF
    seed = ((seed ^ (seed >> 13)) * 1274126177) & 0xFFFFFFFF
    return (seed >> 8) / 0xFFFFFF - .5


def _surface(kind, x, y):
    u, v = (x + .5) / SIZE, (y + .5) / SIZE
    grain = _noise(x, y)
    if kind == "tile":
        ux, vy = (u * 2) % 1, (v * 2) % 1
        mortar = max(0., 1 - min(ux, 1 - ux, vy, 1 - vy) / .064)
        return 1 + .11 * grain, mortar, -.036 * mortar + .005 * grain
    if kind in ("glass", "solid"):
        return 1., 0., 0.
    if kind == "paint":
        return 1 + .025 * grain, 0., .004 * grain
    if kind == "resin":
        return 1 + .17 * grain + (.15 if grain > .46 else 0), 0., .002 * grain
    if kind == "metal":
        lines = math.cos(math.tau * v * 13)
        return 1 + .045 * lines + .027 * grain, 0., .0014 * lines
    amplitude = .16 if kind == "mineral" else .067
    blotch = math.sin(math.tau * (u * 3 + v * 2)) * math.sin(math.tau * v * 3)
    return 1 + amplitude * (.45 * blotch + grain), 0., amplitude * .043 * (blotch * .6 + grain)


def _byte(value):
    return round(min(1., max(0., value)) * 255)


def _tint_asset_map(rgba, color):
    luminance = [(rgba[i] * .2126 + rgba[i + 1] * .7152 + rgba[i + 2] * .0722)
                 for i in range(0, len(rgba), 4)]
    average = sum(luminance) / len(luminance) if luminance else 0
    if average <= 0:
        raise ValueError("cannot tint an empty or black source map")
    target = tuple(_byte(channel) for channel in color)
    output = bytearray(rgba)
    for pixel, value in enumerate(luminance):
        scale = min(1.4, max(.62, value / average))
        offset = pixel * 4
        for channel in range(3):
            output[offset + channel] = _byte(target[channel] / 255 * scale)
    return bytes(output)


def brick_recipe(name):
    """Return the brick-family recipe for a material, or None for other materials."""
    recipe = BRICK_FAMILY.get(name)
    return BRICK_RECIPES[recipe] if recipe is not None else None


def _luminance_rgba(rgba):
    """Reduce an RGBA structure map to luminance while keeping alpha."""
    output = bytearray(len(rgba))
    for index in range(0, len(rgba), 4):
        value = round(rgba[index] * .2126 + rgba[index + 1] * .7152 +
                      rgba[index + 2] * .0722)
        output[index] = output[index + 1] = output[index + 2] = value
        output[index + 3] = rgba[index + 3]
    return bytes(output)


def _apply_brick_recipe(structure, recipe, *, size=512):
    """Recolor one shared luminance/structure map with a variant recipe."""
    color = recipe["color"]
    if color is None:
        raise ValueError("the neutral red brick recipe reuses the source base map")
    low, high = recipe["contrast_range"]
    contrast = recipe["contrast"]
    mortar, wear = recipe.get("mortar"), recipe.get("wear")
    values = [structure[index] / 255 for index in range(0, len(structure), 4)]
    average = sum(values) / len(values) if values else 0
    if average <= 0:
        raise ValueError("cannot recolor an empty or black structure map")
    target = tuple(_byte(channel) for channel in color)
    output = bytearray(structure)
    for pixel, value in enumerate(values):
        ratio = value / average
        scale = min(high, max(low, 1.0 + (ratio - 1.0) * contrast))
        mortar_mix = 0.0
        if mortar is not None:
            mortar_mix = min(mortar["strength"],
                             max(0.0, (ratio - mortar["threshold"]) / .22) *
                             mortar["strength"])
        wear_scale = 1.0
        if wear is not None and wear["strength"] > 0:
            x, y = pixel % size, pixel // size
            field = (_noise(x, y) + .5) * (
                1 + math.sin(math.tau * (x * wear["scale"] / size +
                                         y * wear["scale"] / (size * 2))))
            wear_scale = 1.0 - wear["strength"] * min(1.0, max(0.0, field))
        offset = pixel * 4
        for channel in range(3):
            result = target[channel] / 255 * scale
            if mortar_mix:
                result = result * (1 - mortar_mix) + mortar["color"][channel] * mortar_mix
            output[offset + channel] = _byte(result * wear_scale)
    return bytes(output)


def _write_png(path, size, rgba, *, height=None):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    stride = size * 4
    rows = b"".join(b"\0" + rgba[i:i + stride] for i in range(0, len(rgba), stride))
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", size, size if height is None else height, 8, 6, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == png:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(png)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_maps(out, name, read_asset, color=None, *, shared_root=None):
    shared_root = shared_material_root() if shared_root is None else Path(shared_root)
    shared_root = shared_root / "procedural"
    if SURFACES[name][0] == "k41_atlas":
        return _write_leaf_atlas_maps(out, name)
    kind, _, metal, rough, alpha = SURFACES[name]
    color = COLORS[name] if color is None else color
    if name in BRICK_FAMILY:
        return _write_brick_family_maps(out, name, read_asset, shared_root=shared_root)
    if kind == "asset":
        size = 512
        base, normal, metalness, roughness, ao = (
            read_asset(file, size) if file else bytes(size * size * 4)
            for file in SOURCE_MAPS[name])
        if color != COLORS[name]:
            base = bytearray(base)
            for index in range(0, len(base), 4):
                for channel in range(3):
                    factor = color[channel] / COLORS[name][channel]
                    base[index + channel] = _byte(base[index + channel] / 255 * factor)
        if name == "timber":
            base = base.translate(bytes(min(255, round(255 * (n / 255) ** .76)) for n in range(256)))
        elif name in ("warm_brick", "oak_door"):
            base = _tint_asset_map(base, color)
        packed = bytearray(b"\xff" * (size * size * 4))
        packed[0::4], packed[1::4], packed[2::4] = metalness[0::4], roughness[0::4], ao[0::4]
        return _write_maps(out, name, size, base, normal, packed, shared_root=shared_root)
    size = 1 if kind in ("glass", "solid") else SIZE
    samples = [_surface(kind, x, y) for y in range(size) for x in range(size)]
    base, normal, orm = bytearray(), bytearray(), bytearray()
    mortar_color = (.27, .22, .17)
    height = lambda x, y: samples[y % size * size + x % size][2]
    for i, (tone, seam, _) in enumerate(samples):
        x, y = i % size, i // size
        blend = seam * .86
        base.extend(_byte(c * tone * (1 - blend) + joint * blend) for c, joint in zip(color, mortar_color))
        base.append(_byte(alpha))
        dx = height(x - 1, y) - height(x + 1, y)
        dy = height(x, y + 1) - height(x, y - 1)
        length = math.sqrt(1 + dx * dx + dy * dy)
        normal.extend((_byte(.5 + .5 * dx / length), _byte(.5 + .5 * dy / length), _byte(.5 + .5 / length), 255))
        orm.extend((_byte(metal), _byte(rough + .52 * (1 - tone) + seam * .10),
                    _byte(.96 - .24 * seam), 255))
    return _write_maps(out, name, size, base, normal, orm, shared_root=shared_root)


def _write_leaf_atlas_maps(out, name):
    """Package the K-41 alpha-cutout leaf atlas with flat normal and matte MRA."""
    if not LEAF_ATLAS.is_file():
        raise FileNotFoundError(f"K-41 leaf atlas is missing: {LEAF_ATLAS}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    size = 256
    base_bytes = LEAF_ATLAS.read_bytes()
    if base_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"K-41 leaf atlas is not a PNG: {LEAF_ATLAS}")
    base_path = out / f"city_{name}_base.png"
    if not base_path.exists() or base_path.read_bytes() != base_bytes:
        base_path.write_bytes(base_bytes)
    normal = bytes((128, 128, 255, 255)) * (size * size)
    orm = bytes((0, _byte(.70), 255, 255)) * (size * size)
    normal_path = out / f"city_{name}_normal.png"
    mra_path = out / f"city_{name}_mra.png"
    _write_png(normal_path, size, normal)
    _write_png(mra_path, size, orm)
    return {"base": base_path, "normal": normal_path, "mra": mra_path}


def _write_brick_family_maps(out, name, read_asset, *, shared_root, size=512):
    """Link one brick-family package member to shared structure/normal/MRA maps."""
    if read_asset is None:
        raise ValueError("brick family maps require the source texture reader")
    base, normal, metalness, roughness, ao = (
        read_asset(file, size) for file in SOURCE_MAPS[name])
    packed = bytearray(b"\xff" * (size * size * 4))
    packed[0::4], packed[1::4], packed[2::4] = metalness[0::4], roughness[0::4], ao[0::4]
    structure = _luminance_rgba(base)
    recipe_name = BRICK_FAMILY[name]
    recipe = BRICK_RECIPES[recipe_name]
    variant_base = base if recipe["color"] is None else _apply_brick_recipe(
        structure, recipe, size=size)
    shared = {
        "structure": shared_root / "brick_family_structure.png",
        "normal": shared_root / "brick_family_normal.png",
        "mra": shared_root / "brick_family_mra.png",
        "base": shared_root / f"brick_{recipe_name}_base.png",
    }
    _write_png(shared["structure"], size, structure)
    _write_png(shared["normal"], size, normal)
    _write_png(shared["mra"], size, bytes(packed))
    _write_png(shared["base"], size, variant_base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    maps = {}
    for tag in ("base", "normal", "mra"):
        file = out / f"city_{name}_{tag}.png"
        link_shared_file(shared[tag], file)
        maps[tag] = file
    return maps


def _write_maps(out, name, size, base, normal, orm, *, shared_root):
    maps = {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for tag, data in (("base", base), ("normal", normal), ("mra", orm)):
        filename = f"city_{name}_{tag}.png"
        shared_path = shared_root / filename
        file = out / filename
        _write_png(shared_path, size, data)
        link_shared_file(shared_path, file)
        maps[tag] = file
    return maps


def interior_lights(cells, building=None):
    for name, low, high in cells[1:]:
        x, y = ((low[i] + high[i]) / 2 for i in range(2))
        span = min(high[0] - low[0], high[1] - low[1])
        height = high[2] - .27
        hints = getattr(building, "lighting_positions", {}).get(name)
        if hints is not None:
            for index, (px, py) in enumerate(hints):
                yield f"{name}__panel_{index}_0", (px, py, height), (1., .94, .86), 3.6, 5., "point", "panel"
            continue
        if name.startswith(("shop", "market_stall", "library_")):
            nx = max(1, math.ceil((high[0] - low[0]) / 4))
            ny = max(1, math.ceil((high[1] - low[1]) / 4))
            for row in range(ny):
                for column in range(nx):
                    position = (low[0] + (column + .5) * (high[0] - low[0]) / nx,
                                low[1] + (row + .5) * (high[1] - low[1]) / ny, height)
                    yield f"{name}__panel_{row}_{column}", position, (1., .94, .86), 3.6, 5., "point", "panel"
            target = None
            if name == "shop0":
                target = (1.3, 4.32)
            elif name.startswith(("market_stall_left_", "market_stall_right_")):
                target = (high[0] - .65 if "_left_" in name else low[0] + .65,
                          2.8 if name.endswith("_front") else 9.4)
            elif name.startswith("market_stall"):
                target = (x, 2.0)
            if target:
                yield f"{name}__accent", (*target, height), (1., .94, .84), 2., 4., "spot", "track"
            continue
        if name.startswith("landing"):
            for suffix, position in (
                ("", (x, low[1] + 1.0, height)),
                ("__stair", (low[0] + .24 * (high[0] - low[0]), 10.1, height)),
                ("__rear", (x, high[1] - 1.1, height)),
            ):
                yield name + suffix, position, (1., .88, .75), 3.2, 4.3, "point", "flush"
            continue
        panel = name.startswith("stock") or name.endswith(("_kitchen", "_bath", "_utility"))
        color = (1., .95, .88) if panel else (1., .86, .72)
        length = max(high[0] - low[0], high[1] - low[1])
        axis = 0 if high[0] - low[0] > high[1] - low[1] else 1
        rows = (("", .32), ("__fill", .68)) if length >= 4.25 else (("", .5),)
        for suffix, f in rows:
            position = [x, y, height]
            position[axis] = low[axis] + f * length
            yield name + suffix, tuple(position), color, 3.6 if panel else 3.0, (
                min(5., max(3.2, span * .64 + 1.8))), "point", "panel" if panel else "flush"
