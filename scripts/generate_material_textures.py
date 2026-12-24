import argparse
import os
import struct
import zlib


def png_chunk(chunk_type, data):
    payload = chunk_type + data
    return (
        struct.pack(">I", len(data))
        + payload
        + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
    )


def write_rgba_png(path, width, height, pixels):
    scanlines = bytearray()
    stride = width * 4
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * stride:(y + 1) * stride])
    png = b"\x89PNG\r\n\x1a\n"
    png += png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += png_chunk(b"IDAT", zlib.compress(bytes(scanlines), 9))
    png += png_chunk(b"IEND", b"")
    with open(path, "wb") as stream:
        stream.write(png)


def generate_atlas(path, width, height, species_color):
    pixels = bytearray(width * height * 4)
    r, g, b = species_color
    for y in range(height):
        for x in range(width):
            nx = (x - width * 0.5) / (width * 0.5)
            ny = (y - height * 0.5) / (height * 0.5)
            ellipse = nx * nx + ny * ny
            alpha = 255 if ellipse <= 0.82 else 0
            i = (y * width + x) * 4
            pixels[i:i + 4] = bytes((r, g, b, alpha))
    write_rgba_png(path, width, height, pixels)


def _cell_jitter(cell_index, channel):
    # Deterministic per-cell colour jitter so leaf cells differ without RNG.
    hash_value = (cell_index * 2654435761 + channel * 40503) & 0xFFFFFFFF
    return ((hash_value >> 16) & 0xFF) / 255.0


def generate_leaf_atlas(path, width, height, species_color, cells=4):
    """Grid of lanceolate leaf cutouts with per-cell colour variation.

    Each cell maps to one leaf card UV region; leaves keep the whole-cell UV
    (0..1 per axis) with jitter so repeated cards are not identical.
    """
    pixels = bytearray(width * height * 4)
    base_r, base_g, base_b = species_color
    cell_w = width // cells
    cell_h = height // cells
    for cy in range(cells):
        for cx in range(cells):
            cell_index = cy * cells + cx
            vary = _cell_jitter(cell_index, 0)
            vary2 = _cell_jitter(cell_index, 1)
            r = int(max(0, min(255, base_r + (vary - 0.5) * 46)))
            g = int(max(0, min(255, base_g + (vary2 - 0.5) * 40)))
            b = int(max(0, min(255, base_b + (vary - 0.5) * 26)))
            for py in range(cell_h):
                # v: +1 at PNG row 0 so the leaf tip points up on the card
                # after the engine's v flip (pbr.vert samples 1 - input v).
                v = 1.0 - (py + 0.5) / cell_h * 2.0
                for px in range(cell_w):
                    u = (px + 0.5) / cell_w * 2.0 - 1.0
                    # Lanceolate outline: widest slightly below the middle,
                    # pointed tip, narrow base.
                    half_width = 0.62 * (1.0 - v * v) ** 0.75 * (1.0 - 0.30 * v)
                    edge = half_width - abs(u)
                    if v < -0.94 or v > 0.97 or half_width <= 0.0:
                        alpha = 0
                    else:
                        alpha = 255 if edge > 0.0 else 0
                        if 0.0 <= edge < 0.06:
                            alpha = int(255 * (edge / 0.06))
                    if alpha:
                        # Midrib and a hint of edge shading.
                        if abs(u) < 0.05 + 0.03 * (1.0 - abs(v)):
                            shade = 0.78
                        elif edge < 0.08:
                            shade = 0.88
                        else:
                            shade = 1.0
                        cr = int(r * shade)
                        cg = int(g * shade)
                        cb = int(b * shade)
                    else:
                        cr = cg = cb = 0
                    x = cx * cell_w + px
                    y = cy * cell_h + py
                    i = (y * width + x) * 4
                    pixels[i:i + 4] = bytes((cr, cg, cb, alpha))
    write_rgba_png(path, width, height, pixels)


def generate_petal_atlas(path, width, height, species_color, cells=4):
    """Grid of rounded petal cutouts in one flower species' colour.

    Same cell/UV contract as generate_leaf_atlas: the card keeps whole-cell
    UVs with the petal tip at the top of every cell, the silhouette comes
    from the alpha channel, and the base colour is the species' petal
    colour because pbr.frag reads albedo from the texture alone.
    """
    pixels = bytearray(width * height * 4)
    base_r, base_g, base_b = species_color
    cell_w = width // cells
    cell_h = height // cells
    for cy in range(cells):
        for cx in range(cells):
            cell_index = cy * cells + cx
            vary = _cell_jitter(cell_index, 0)
            vary2 = _cell_jitter(cell_index, 1)
            r = int(max(0, min(255, base_r + (vary - 0.5) * 26)))
            g = int(max(0, min(255, base_g + (vary2 - 0.5) * 24)))
            b = int(max(0, min(255, base_b + (vary - 0.5) * 20)))
            for py in range(cell_h):
                # v: +1 at PNG row 0 so the petal tip points up on the
                # card after the engine's v flip (same as the leaf atlas).
                v = 1.0 - (py + 0.5) / cell_h * 2.0
                for px in range(cell_w):
                    u = (px + 0.5) / cell_w * 2.0 - 1.0
                    # Rounded petal: elliptical outline widest a little
                    # above the middle with a gently tapered base.
                    half_width = (
                        0.72
                        * max(0.0, 1.0 - v * v) ** 0.5
                        * (1.0 + 0.14 * v)
                    )
                    edge = half_width - abs(u)
                    if v < -0.96 or v > 0.97 or half_width <= 0.0:
                        alpha = 0
                    else:
                        alpha = 255 if edge > 0.0 else 0
                        if 0.0 <= edge < 0.05:
                            alpha = int(255 * (edge / 0.05))
                    if alpha:
                        # Centre vein, soft edge shade, brighter tip.
                        if abs(u) < 0.05 + 0.02 * (1.0 - abs(v)):
                            shade = 0.88
                        elif edge < 0.07:
                            shade = 0.93
                        else:
                            shade = 1.0
                        shade *= 0.94 + 0.10 * (v + 1.0) * 0.5
                        cr = int(min(255, r * shade))
                        cg = int(min(255, g * shade))
                        cb = int(min(255, b * shade))
                    else:
                        cr = cg = cb = 0
                    x = cx * cell_w + px
                    y = cy * cell_h + py
                    i = (y * width + x) * 4
                    pixels[i:i + 4] = bytes((cr, cg, cb, alpha))
    write_rgba_png(path, width, height, pixels)


def generate_grass_atlas(path, width, height, cells=4):
    """Fully opaque 4x4 grid of lengthwise grass-blade stripes.

    Grass blades are solid geometry (their tapered quad provides the
    silhouette), so every texel stays alpha=255 and no cutout can punch
    holes through a blade. The vertical stripes read as blade veins once
    the narrow blade quad stretches one cell across its width.
    """
    base_r, base_g, base_b = (61, 107, 26)
    pixels = bytearray(width * height * 4)
    cell_w = width // cells
    cell_h = height // cells
    for cy in range(cells):
        for cx in range(cells):
            cell_index = cy * cells + cx
            vary = _cell_jitter(cell_index, 0)
            vary2 = _cell_jitter(cell_index, 1)
            r = int(max(0, min(255, base_r + (vary - 0.5) * 34)))
            g = int(max(0, min(255, base_g + (vary2 - 0.5) * 30)))
            b = int(max(0, min(255, base_b + (vary - 0.5) * 16)))
            for py in range(cell_h):
                v = 1.0 - (py + 0.5) / cell_h * 2.0
                # Blades are darker where they meet the ground.
                root_shade = 0.80 + 0.20 * (v + 1.0) * 0.5
                for px in range(cell_w):
                    phase = px % 8
                    if phase < 2:
                        stripe = 0.78
                    elif phase == 4:
                        stripe = 1.14
                    else:
                        stripe = 1.0
                    shade = root_shade * stripe
                    x = cx * cell_w + px
                    y = cy * cell_h + py
                    i = (y * width + x) * 4
                    pixels[i:i + 4] = bytes(
                        (
                            int(min(255, r * shade)),
                            int(min(255, g * shade)),
                            int(min(255, b * shade)),
                            255,
                        )
                    )
    write_rgba_png(path, width, height, pixels)


def generate_needle_atlas(path, width, height):
    """Fully opaque conifer needle streaks for the tier cones.

    Cone primitives keep their generated UVs, so the whole surface samples
    this texture; vertical streaks with per-column colour jitter read as
    needles. Alpha stays 255 everywhere: a cutout on a closed cone would
    expose its interior.
    """
    base_r, base_g, base_b = (20, 61, 26)
    pixels = bytearray(width * height * 4)
    for x in range(width):
        col = _cell_jitter(x, 0)
        col2 = _cell_jitter(x, 5)
        r = int(max(0, min(255, base_r + (col - 0.5) * 22)))
        g = int(max(0, min(255, base_g + (col2 - 0.5) * 40)))
        b = int(max(0, min(255, base_b + (col - 0.5) * 14)))
        # Every seventh column is the dark gap between needle bundles.
        stripe = 0.62 if (x % 7) == 0 else (0.90 + 0.20 * col2)
        for y in range(height):
            band = 1.0 if ((y // 14) % 2 == 0) else 0.92
            shade = stripe * band
            i = (y * width + x) * 4
            pixels[i:i + 4] = bytes(
                (
                    int(min(255, r * shade)),
                    int(min(255, g * shade)),
                    int(min(255, b * shade)),
                    255,
                )
            )
    write_rgba_png(path, width, height, pixels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="build/vegetation-materials")
    args = parser.parse_args()
    output = os.path.abspath(args.output)
    os.makedirs(output, exist_ok=True)

    generate_atlas(
        os.path.join(output, "flower-petal-atlas.png"),
        256,
        256,
        (210, 78, 54),
    )
    generate_leaf_atlas(
        os.path.join(output, "leaf-atlas.png"),
        256,
        256,
        (70, 118, 42),
    )
    generate_leaf_atlas(
        os.path.join(output, "groundcover-atlas.png"),
        256,
        256,
        (55, 92, 36),
    )
    petal_colors = {
        "flower-daisy": (230, 219, 158),
        "flower-bell": (122, 77, 184),
        "flower-broad": (209, 51, 61),
    }
    for species, color in petal_colors.items():
        generate_petal_atlas(
            os.path.join(output, f"flower-petal-atlas-{species}.png"),
            256,
            256,
            color,
        )
    generate_grass_atlas(os.path.join(output, "grass-atlas.png"), 256, 256)
    generate_needle_atlas(
        os.path.join(output, "conifer-needle-atlas.png"), 256, 256
    )
    print(output)


if __name__ == "__main__":
    main()
