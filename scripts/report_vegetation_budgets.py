"""Report per-species LOD triangle budgets from the installed vegetation catalog.

Reads each ``<species>_scene.ogex`` in ProceduralCatalog, counts triangles per
LOD (sum of all material index groups), and compares the totals against the
design-doc family budgets in ``validate_vegetation.FAMILY_TRIANGLE_BUDGETS``.

Usage:
    python scripts/report_vegetation_budgets.py \
        --directory Asset/Vegetation/ProceduralCatalog [--format text]
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from validate_vegetation import FAMILY_TRIANGLE_BUDGETS  # noqa: E402

MESH_RE = re.compile(
    r'Mesh \(lod = (\d+), primitive = "triangles"\)(.*?)(?=\s*Mesh \(lod = |\Z)',
    re.S,
)
INDEX_ARRAY_HEAD_RE = re.compile(r"IndexArray \(material = \d+\)")
TRIANGLE_RE = re.compile(r"\d+\s*,\s*\d+\s*,\s*\d+")


def _index_array_triples(body):
    """Total triangle count of every IndexArray group inside one Mesh block."""
    total = 0
    for head in INDEX_ARRAY_HEAD_RE.finditer(body):
        segment = body[head.end():]
        open_brace = segment.find("{")
        if open_brace < 0:
            continue
        depth = 0
        close = None
        for i in range(open_brace, len(segment)):
            if segment[i] == "{":
                depth += 1
            elif segment[i] == "}":
                depth -= 1
                if depth == 0:
                    close = i
                    break
        if close is None:
            continue
        total += len(TRIANGLE_RE.findall(segment[open_brace + 1:close]))
    return total


def species_family(species_id, species_dir):
    """Family from the species manifest (falls back to the id prefix)."""
    manifest = os.path.join(species_dir, species_id + "_manifest.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as stream:
            match = re.search(r'"family"\s*:\s*"([^"]+)"', stream.read())
        if match:
            return match.group(1)
    return species_id.split("-", 1)[0]


def count_lod_triangles(ogex_path):
    with open(ogex_path, encoding="utf-8", errors="ignore") as stream:
        text = stream.read()
    lods = {}
    for mesh in MESH_RE.finditer(text):
        lod = int(mesh.group(1))
        triangles = _index_array_triples(mesh.group(2))
        lods[lod] = lods.get(lod, 0) + triangles
    return [lods.get(i, 0) for i in range(max(lods, default=-1) + 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--format", choices=["markdown", "text"], default="markdown")
    args = parser.parse_args()

    rows = []
    for entry in sorted(os.listdir(args.directory)):
        species_dir = os.path.join(args.directory, entry)
        ogex = os.path.join(species_dir, entry + "_scene.ogex")
        if not os.path.isdir(species_dir) or not os.path.exists(ogex):
            continue
        family = species_family(entry, species_dir)
        triangles = count_lod_triangles(ogex)
        budgets = FAMILY_TRIANGLE_BUDGETS.get(family)
        status = []
        for lod_index, count in enumerate(triangles):
            if budgets is None or lod_index >= len(budgets):
                status.append("?")
                continue
            low, high = budgets[lod_index]
            status.append("ok" if low <= count <= high else
                          ("under" if count < low else "over"))
        rows.append((entry, family, triangles, status))

    if args.format == "markdown":
        print("| species | family | LOD0 | LOD1 | LOD2 | status |")
        print("| --- | --- | ---: | ---: | ---: | --- |")
        for entry, family, triangles, status in rows:
            counts = " | ".join(str(t) for t in triangles)
            print(f"| {entry} | {family} | {counts} | {','.join(status)} |")
        print()
        print("Budgets: " + "; ".join(
            f"{family} " + "/".join(f"{lo}-{hi}" for lo, hi in budget)
            for family, budget in FAMILY_TRIANGLE_BUDGETS.items()
        ))
    else:
        for entry, family, triangles, status in rows:
            print(f"{entry} ({family}): " +
                  "/".join(str(t) for t in triangles) +
                  " [" + ",".join(status) + "]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
