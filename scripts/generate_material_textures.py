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
    generate_atlas(
        os.path.join(output, "leaf-atlas.png"),
        256,
        256,
        (70, 118, 42),
    )
    generate_atlas(
        os.path.join(output, "groundcover-atlas.png"),
        256,
        256,
        (55, 92, 36),
    )
    print(output)


if __name__ == "__main__":
    main()
