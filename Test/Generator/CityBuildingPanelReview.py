import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time

parser = argparse.ArgumentParser(description="Interactive D3D12 panel-light regression")
parser.add_argument("viewer", type=Path)
parser.add_argument("building", type=Path)
parser.add_argument("review", type=Path)
parser.add_argument("--kitchen", action="store_true", help="compare an open-entry walkup instead of a closed-entry shop")
parser.add_argument("--viewport", type=int, nargs=4, default=(293, 52, 715, 485),
                    metavar=("X", "Y", "WIDTH", "HEIGHT"))
args = parser.parse_args()
kitchen_x = None
if args.kitchen:
    metadata = json.loads((args.building / "building.json").read_text(encoding="ascii"))
    doors = [opening for wall in metadata["walls"] if wall["id"] == "home0_0_front_join"
             for opening in wall["openings"] if opening[4] == "door"]
    if len(doors) != 1:
        raise ValueError("Expected one ground-floor kitchen doorway")
    kitchen_x = (doors[0][0] + doors[0][1]) / 2
review = args.review.resolve()
review.mkdir(parents=True, exist_ok=True)
ui = ctypes.windll.user32
callback = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
ui.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
ui.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
ui.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
ui.IsWindowVisible.argtypes = [wt.HWND]


def run(mode, package):
    png = review / f"panel-shadow-{mode}.png"
    marker = png.with_suffix(".ready")
    png.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GEFS_CITY_", "GEFS_DISABLE_CITY_", "GEFS_DISABLE_LTC_"))}
    env.update(GEFS_TRACE_SCENE_GEOMETRY="1", GEFS_TRACE_CITY_TIMING="1",
               GEFS_TRACE_D3D12_GPU_TIMING="1",
               GEFS_SCREENSHOT_PATH=str(png), GEFS_SCREENSHOT_WAIT_FOR=str(marker),
               GEFS_CITY_NIGHT="1", GEFS_CITY_LIGHTING_VIEW="direct",
               GEFS_DISABLE_CITY_FIXTURE_EMISSION="1")
    if "point" in mode:
        env["GEFS_DISABLE_LTC_AREA_LIGHTS"] = "1"
    if "allcells" in mode:
        env["GEFS_DISABLE_CITY_VISIBILITY"] = "1"
    if "shadow" in mode:
        env["GEFS_CITY_AREA_SHADOW_PILOT"] = "1"
    command = [str(args.viewer.resolve()), "--city-building", str(package),
               "--show-imgui"]  # fixed viewport crop relies on the docked overlay
    with png.with_suffix(".err").open("wb") as err, png.with_suffix(".out").open("w") as out:
        proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                stderr=err, text=True, errors="replace")
        lines, windows = [], []

        def capture():
            for line in proc.stdout:
                lines.append(line)
                out.write(line)
                out.flush()
        reader = threading.Thread(target=capture)
        reader.start()

        @callback
        def find(hwnd, _):
            pid = wt.DWORD()
            ui.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == proc.pid and ui.IsWindowVisible(hwnd):
                windows.append(hwnd)
                return False
            return True

        def wait(pattern, start=0, timeout=16):
            end = time.monotonic() + timeout
            while time.monotonic() < end and proc.poll() is None:
                for line in lines[start:]:
                    match = re.search(pattern, line)
                    if match:
                        return match
                time.sleep(.015)
            raise RuntimeError(f"{mode}: no {pattern}; {lines[-8:]}")

        def key(code):
            for msg in (0x100, 0x101):
                assert ui.PostMessageW(windows[0], msg, code, 1 if msg == 0x100 else 0)

        def drag(dx, dy):
            origin = 100 | (220 << 16)
            shifted = (100 + dx) | ((220 + dy) << 16)
            for msg, btn, pos in ((0x204, 2, origin), (0x200, 2, shifted), (0x205, 0, shifted)):
                ui.SendMessageW(windows[0], msg, btn, pos)

        try:
            wait("D3D12_SCENE_GEOMETRY uploaded", timeout=50)
            time.sleep(.8)
            ui.EnumWindows(find, 0)
            assert windows
            if not args.kitchen:
                start = len(lines)
                key(85)
                wait(r"door=shopfront_0 opening=1", start)
                time.sleep(1.7)
            y = -2
            point = r"CITY_VIEWER foot=([-\d.]+),([-\d.]+),[-\d.]+"
            while y < (7.1 if args.kitchen or mode.startswith("stock-") else 5.2):
                start = len(lines)
                key(38)
                match = wait(point, start, timeout=5)
                x, new_y = map(float, match.groups())
                assert new_y > y
                y = new_y
            if args.kitchen:
                while x > kitchen_x + .065:
                    start = len(lines)
                    key(37)
                    new_x = float(wait(point, start, timeout=5)[1])
                    assert new_x < x
                    x = new_x
            if args.kitchen or "away" in mode:
                drag(785, 0)
            if "closed" in mode:
                start = len(lines)
                key(85)
                door = "home0_0_front_join_door_0" if args.kitchen else "shop_back0_door_0"
                wait(f"door={door} opening=0", start)
                time.sleep(1.7)
            drag(0, 90)
            if "away" in mode or ("closed" in mode and "allcells" not in mode):
                wait(r"lamps=2 active=0", start)
            start = len(lines)
            time.sleep(1.5)
            marker.touch()
            assert proc.wait(timeout=20) == 0 and png.stat().st_size > 10000
            timings = [float(m[1]) for line in lines[start:]
                       if (m := re.search(r"D3D12_GPU_FRAME ms=([\d.]+)", line))]
            timings.sort()
            print(png.name, x, y, "GPU median ms:",
                  timings[len(timings) // 2] if timings else "unavailable", flush=True)
        finally:
            marker.unlink(missing_ok=True)
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
            reader.join()


def luma(mode, rect):
    from PIL import Image, ImageStat
    with Image.open(review / f"panel-shadow-{mode}.png") as image:
        x, y, w, h = args.viewport
        x0, y0, x1, y1 = rect
        if x + w > image.width or y + h > image.height:
            raise RuntimeError("The configured Viewer viewport does not fit the capture")
        crop = image.crop((x + w*x0, y + h*y0, x + w*x1, y + h*y1))
        return ImageStat.Stat(crop.convert("L")).mean[0]


with tempfile.TemporaryDirectory(prefix="isolated-panels-", dir=review) as temp:
    package = Path(temp)
    shutil.copytree(args.building, package, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.blend"))
    fixture = b"home0_0_kitchen" if args.kitchen else b"stock0"
    for path in package.glob("floor*.ogex"):
        source = path.read_bytes()
        text = re.sub(rb"^LightNode \$lamp_(?!" + fixture + rb"(?:__fill)? )[A-Za-z0-9_]+[^\r\n]*[\r\n]+",
                      b"", source, flags=re.M)
        if text != source:
            path.write_bytes(text)
    if args.kitchen:
        for mode in ("kitchen-open", "kitchen-closed"):
            run(mode, package)
        viewport = (0, 0, 1, 1)
        assert luma("kitchen-open", viewport) > 10, "open kitchen doorway was not lit"
        assert luma("kitchen-closed", viewport) < 1, "closed kitchen doorway leaked light"
        raise SystemExit(0)
    for mode in ("open", "closed", "point-open", "shadow-open", "allcells-closed", "allcells-shadow-closed",
                 "away", "stock-panel", "stock-point"):
        run(mode, package)
    ground = package / "floor0.ogex"
    text, count = re.subn(
        rb"(LightNode \$lamp_stock0(?:__fill)? [^\r\n]+?Translation \{float\[3\] \{\{[^}]+\}\}\}) \}",
        rb'\1 Rotation (kind = "x") {float {3.14159265}} }', ground.read_bytes())
    assert count == 2, "expected two stockroom panels"
    ground.write_bytes(text)
    run("stock-back", package)

threshold = (.405, .975, .63, .995)
interior = (.448, .56, .615, .73)
assert luma("closed", threshold) < 1, "closed door leaked light with portal culling"
assert luma("allcells-closed", threshold) > 5, "control did not reproduce spill without portal culling"
assert luma("allcells-shadow-closed", threshold) < .35 * luma("allcells-closed", threshold), "closed door did not block the center ray"
assert luma("shadow-open", interior) > .85 * luma("open", interior) > 10, "open door darkened the stockroom"
floor = (.30, .52, .60, .88)
ceiling = (.29, .012, .575, .086)
assert luma("stock-panel", floor) > 15 and luma("stock-back", floor) < 1, "panels must emit on one side"
assert luma("stock-point", ceiling) > 8 and luma("stock-panel", ceiling) < 1, "point fallback or one-sided LTC is broken"
