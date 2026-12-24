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
    print(output)


if __name__ == "__main__":
    main()
