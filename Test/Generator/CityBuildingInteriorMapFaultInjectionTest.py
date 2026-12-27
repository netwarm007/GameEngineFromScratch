"""Fault-injection regression for interior-map floor capture transactions.

Run inside Blender 4.5.10:

    blender --background --factory-startup --python-exit-code 1 \
        --python Test/Generator/CityBuildingInteriorMapFaultInjectionTest.py -- <out-dir>

Covers the floor-capture error paths, not just the successful render:
- activation failure after the first source object has been hidden;
- activation failure after temporary mesh/object data has been partially created
  (mesh creation, object creation, collection link and later selection failures);
- floor switching in ``render_interior_map_atlases`` (successful switch and a
  failed switch after the previous floor was restored);
- idempotent duplicate cleanup of an already restored capture manifest.

Every failure case verifies that the original injected exception propagates and
that all source objects/meshes, hide states, collection membership and
temporary-resource counts are restored exactly.
"""

import json
import sys
from pathlib import Path

import bpy


class InjectedFloorCaptureError(RuntimeError):
    pass


def material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (.2, .3, .4, 1.0)
    return mat


def box_geometry(low, high):
    x0, y0, z0 = low
    x1, y1, z1 = high
    return [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ], [
        (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ]


def add_box(name, low, high, mat, mesh_name=None):
    vertices, faces = box_geometry(low, high)
    mesh = bpy.data.meshes.new(mesh_name or f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_composite_floor(name, floor_z, mat, mesh_name=None):
    """Floor finish box plus a blocker box; only the floor top is selected."""
    vertices_a, faces_a = box_geometry(
        (0.0, 0.0, floor_z - .001), (2.0, 2.0, floor_z + .004))
    vertices_b, faces_b = box_geometry(
        (0.0, 0.0, floor_z + .9), (2.0, 2.0, floor_z + 1.0))
    base = len(vertices_a)
    vertices = vertices_a + vertices_b
    faces = faces_a + [tuple(base + index for index in face) for face in faces_b]
    mesh = bpy.data.meshes.new(mesh_name or f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_upward_plane(name, floor_z, mat):
    vertices = [(0.0, 0.0, floor_z + .004), (1.0, 0.0, floor_z + .004),
                (1.0, 1.0, floor_z + .004), (0.0, 1.0, floor_z + .004)]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3)])
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_light(scene, name="lamp_test"):
    data = bpy.data.lights.new(name, "POINT")
    data.energy = 80.0
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = (1.0, 1.0, 1.8)
    return obj


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def build_capture_scene(floor_z=0.0):
    scene = reset_scene()
    mat = material("test_capture_mat")
    # Object iteration order is alphabetical; a_roof_blocker is hidden first.
    add_box("a_roof_blocker", (0.0, 0.0, floor_z + 1.2),
            (1.0, 1.0, floor_z + 1.4), mat)
    add_composite_floor("b_composite_floor", floor_z, mat)
    add_composite_floor("c_second_composite_floor", floor_z, mat)
    add_upward_plane("d_pure_floor_plane", floor_z, mat)
    hidden = add_box("e_already_hidden_mesh", (0.0, 0.0, floor_z + 1.5),
                     (1.0, 1.0, floor_z + 1.6), mat)
    hidden.hide_render = True
    add_composite_floor("f_source_floor_capture", floor_z, mat,
                        mesh_name="source_floor_capture_mesh")
    add_light(scene)
    return scene


def build_switch_scene():
    scene = reset_scene()
    mat = material("test_switch_mat")
    add_box("a_low_blocker", (0.0, 0.0, 1.0), (1.0, 1.0, 1.2), mat)
    add_composite_floor("b_floor0_finish", 0.0, mat)
    add_composite_floor("c_floor1_finish", 3.2, mat)
    add_light(scene, "switch_lamp")
    return scene


def scene_snapshot(scene):
    collection_names = sorted(obj.name for obj in scene.collection.objects)
    collection_set = set(collection_names)
    objects = {}
    for obj in sorted(bpy.data.objects, key=lambda item: item.name):
        data = obj.data if obj.type == "MESH" else None
        objects[obj.name] = {
            "type": obj.type,
            "hide_render": bool(obj.hide_render),
            "data": data.name if data is not None else None,
            "data_ptr": data.as_pointer() if data is not None else None,
            "verts": len(data.vertices) if data is not None else None,
            "polys": len(data.polygons) if data is not None else None,
            "in_scene": obj.name in collection_set,
        }
    meshes = {}
    for mesh in sorted(bpy.data.meshes, key=lambda item: item.name):
        meshes[mesh.name] = {
            "ptr": mesh.as_pointer(),
            "verts": len(mesh.vertices),
            "polys": len(mesh.polygons),
            "users": mesh.users,
        }
    return {
        "objects": objects,
        "meshes": meshes,
        "object_count": len(bpy.data.objects),
        "mesh_count": len(bpy.data.meshes),
        "collection_objects": collection_names,
    }


def assert_snapshots_equal(before, after, label):
    if before == after:
        return
    details = {}
    if before["objects"] != after["objects"]:
        details["objects"] = {
            "missing": sorted(set(before["objects"]) - set(after["objects"])),
            "extra": sorted(set(after["objects"]) - set(before["objects"])),
            "changed": {
                name: (before["objects"].get(name), after["objects"].get(name))
                for name in sorted(set(before["objects"]) | set(after["objects"]))
                if before["objects"].get(name) != after["objects"].get(name)},
        }
    if before["meshes"] != after["meshes"]:
        details["meshes"] = {
            "missing": sorted(set(before["meshes"]) - set(after["meshes"])),
            "extra": sorted(set(after["meshes"]) - set(before["meshes"])),
            "changed": {
                name: (before["meshes"].get(name), after["meshes"].get(name))
                for name in sorted(set(before["meshes"]) | set(after["meshes"]))
                if before["meshes"].get(name) != after["meshes"].get(name)},
        }
    if before["collection_objects"] != after["collection_objects"]:
        details["collection_objects"] = (
            before["collection_objects"], after["collection_objects"])
    if before["object_count"] != after["object_count"]:
        details["object_count"] = (before["object_count"], after["object_count"])
    if before["mesh_count"] != after["mesh_count"]:
        details["mesh_count"] = (before["mesh_count"], after["mesh_count"])
    raise AssertionError(f"{label}: scene snapshot changed: {details}")


def assert_original_exception(injected, callable_obj, *args):
    try:
        callable_obj(*args)
    except InjectedFloorCaptureError as error:
        assert error is injected, (
            "expected the original injected exception", type(error), error)
        return error
    except BaseException as error:  # noqa: BLE001
        raise AssertionError(
            f"expected InjectedFloorCaptureError, got {type(error).__name__}: {error}"
        ) from error
    raise AssertionError("expected InjectedFloorCaptureError, no exception raised")


class _ObjectsProxy:
    def __init__(self, real, controller):
        self._real = real
        self._controller = controller

    def new(self, *args, **kwargs):
        self._controller.object_new_calls += 1
        if self._controller.object_new_fail_at == self._controller.object_new_calls:
            raise self._controller.injected
        return self._real.new(*args, **kwargs)

    def remove(self, *args, **kwargs):
        self._controller.object_remove_calls += 1
        return self._real.remove(*args, **kwargs)

    def __iter__(self):
        return iter(self._real)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _MeshesProxy:
    def __init__(self, real, controller):
        self._real = real
        self._controller = controller

    def new(self, *args, **kwargs):
        self._controller.mesh_new_calls += 1
        if self._controller.mesh_new_fail_at == self._controller.mesh_new_calls:
            raise self._controller.injected
        return self._real.new(*args, **kwargs)

    def remove(self, *args, **kwargs):
        self._controller.mesh_remove_calls += 1
        return self._real.remove(*args, **kwargs)

    def __iter__(self):
        return iter(self._real)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _DataProxy:
    def __init__(self, real, controller):
        self._real = real
        self.objects = _ObjectsProxy(real.objects, controller)
        self.meshes = _MeshesProxy(real.meshes, controller)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _BpyProxy:
    def __init__(self, controller):
        self._real = bpy
        self.data = _DataProxy(bpy.data, controller)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _CollectionObjectsProxy:
    def __init__(self, real, controller):
        self._real = real
        self._controller = controller

    def link(self, obj):
        self._controller.link_calls += 1
        if self._controller.link_fail_at == self._controller.link_calls:
            raise self._controller.injected
        return self._real.link(obj)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _CollectionProxy:
    def __init__(self, real, controller):
        self._real = real
        self.objects = _CollectionObjectsProxy(real.objects, controller)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _SceneProxy:
    def __init__(self, real, controller):
        self._real = real
        self.collection = _CollectionProxy(real.collection, controller)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _FaultController:
    def __init__(self, injected, *, mesh_new_fail_at=None,
                 object_new_fail_at=None, link_fail_at=None):
        self.injected = injected
        self.mesh_new_fail_at = mesh_new_fail_at
        self.object_new_fail_at = object_new_fail_at
        self.link_fail_at = link_fail_at
        self.mesh_new_calls = 0
        self.mesh_remove_calls = 0
        self.object_new_calls = 0
        self.object_remove_calls = 0
        self.link_calls = 0


def case_success_and_duplicate_cleanup(interior_map):
    scene = build_capture_scene(0.0)
    before = scene_snapshot(scene)
    restore, temporary = interior_map._activate_floor_capture(bpy, scene, 0.0)
    assert restore and temporary, (restore, temporary)
    assert len(temporary) == 3, [obj.name for obj in temporary]
    assert bpy.data.objects["a_roof_blocker"].hide_render is True
    assert bpy.data.objects["b_composite_floor"].hide_render is True
    assert bpy.data.objects["c_second_composite_floor"].hide_render is True
    assert bpy.data.objects["d_pure_floor_plane"].hide_render is False
    assert bpy.data.objects["e_already_hidden_mesh"].hide_render is True
    assert bpy.data.objects["f_source_floor_capture"].hide_render is True
    assert bpy.data.objects["lamp_test"].hide_render is False
    source_polys = len(bpy.data.objects["b_composite_floor"].data.polygons)
    assert source_polys == before["objects"]["b_composite_floor"]["polys"] == 12
    temp_names = sorted(obj.name for obj in temporary)
    for temp in temporary:
        assert temp.name in scene.collection.objects, temp.name
        assert temp.name.endswith("_floor_capture"), temp.name
        assert len(temp.data.polygons) == 1, (temp.name, len(temp.data.polygons))
        assert [mat.name for mat in temp.data.materials] == ["test_capture_mat"]
    active = scene_snapshot(scene)
    assert active["object_count"] == before["object_count"] + 3
    assert active["mesh_count"] == before["mesh_count"] + 3
    interior_map._restore_floor_capture(bpy, restore, temporary)
    after = scene_snapshot(scene)
    assert_snapshots_equal(before, after, "success restore")
    # Repeat cleanup: must be harmless and must never delete source data.
    interior_map._restore_floor_capture(bpy, restore, temporary)
    duplicate = scene_snapshot(scene)
    assert_snapshots_equal(before, duplicate, "duplicate restore")
    return {
        "temporary_objects": temp_names,
        "source_polygons_after": len(
            bpy.data.objects["b_composite_floor"].data.polygons),
        "duplicate_cleanup_ok": True,
    }


def case_failure_after_first_hide(interior_map):
    scene = build_capture_scene(0.0)
    before = scene_snapshot(scene)
    baseline_names = set(before["objects"])
    original = interior_map._floor_capture_selection
    injected = InjectedFloorCaptureError("after-first-hide")
    state = {"order": [], "raised": False}

    def failing_selection(obj, floor_z):
        state["order"].append(obj.name)
        changed = [
            name for name, info in before["objects"].items()
            if info["type"] == "MESH"
            and bpy.data.objects[name].hide_render != info["hide_render"]]
        if changed and not state["raised"]:
            state["raised"] = True
            state["changed_hidden"] = changed
            raise injected
        return original(obj, floor_z)

    assert set(obj.name for obj in bpy.data.objects) == baseline_names
    interior_map._floor_capture_selection = failing_selection
    try:
        assert_original_exception(
            injected, interior_map._activate_floor_capture, bpy, scene, 0.0)
    finally:
        interior_map._floor_capture_selection = original
    assert state["raised"] is True, state
    assert "a_roof_blocker" in state["changed_hidden"], state
    after = scene_snapshot(scene)
    assert_snapshots_equal(before, after, "failure after first hide")
    assert bpy.data.objects["a_roof_blocker"].hide_render is False
    return {"order": state["order"], "changed_hidden": state["changed_hidden"]}


def case_failure_after_partial_temp(interior_map):
    scene = build_capture_scene(0.0)
    before = scene_snapshot(scene)
    baseline_objects = set(before["objects"])
    baseline_meshes = set(before["meshes"])
    original = interior_map._floor_capture_selection
    injected = InjectedFloorCaptureError("after-partial-temp")
    state = {"raised": False}

    def failing_selection(obj, floor_z):
        extra_objects = sorted(
            item.name for item in bpy.data.objects
            if item.name not in baseline_objects)
        extra_meshes = sorted(
            item.name for item in bpy.data.meshes
            if item.name not in baseline_meshes)
        changed = [
            name for name, info in before["objects"].items()
            if info["type"] == "MESH"
            and bpy.data.objects[name].hide_render != info["hide_render"]]
        if extra_objects and extra_meshes and changed and not state["raised"]:
            state["raised"] = True
            state["extra_objects"] = extra_objects
            state["extra_meshes"] = extra_meshes
            state["changed_hidden"] = changed
            raise injected
        return original(obj, floor_z)

    interior_map._floor_capture_selection = failing_selection
    try:
        assert_original_exception(
            injected, interior_map._activate_floor_capture, bpy, scene, 0.0)
    finally:
        interior_map._floor_capture_selection = original
    assert state["raised"] is True, state
    after = scene_snapshot(scene)
    assert_snapshots_equal(before, after, "failure after partial temp")
    return {
        "temp_objects_at_failure": state["extra_objects"],
        "temp_meshes_at_failure": state["extra_meshes"],
        "changed_hidden_at_failure": state["changed_hidden"],
    }


def case_partial_creation_faults(interior_map):
    results = {}
    subcases = {
        "mesh_new_second": {"mesh_new_fail_at": 2},
        "object_new_second": {"object_new_fail_at": 2},
        "collection_link_second": {"link_fail_at": 2},
    }
    for name, options in subcases.items():
        scene = build_capture_scene(0.0)
        before = scene_snapshot(scene)
        injected = InjectedFloorCaptureError(f"partial-{name}")
        controller = _FaultController(injected, **options)
        bpy_proxy = _BpyProxy(controller)
        scene_proxy = _SceneProxy(scene, controller)
        assert_original_exception(
            injected, interior_map._activate_floor_capture,
            bpy_proxy, scene_proxy, 0.0)
        after = scene_snapshot(scene)
        assert_snapshots_equal(before, after, f"partial creation {name}")
        results[name] = {
            "mesh_new_calls": controller.mesh_new_calls,
            "mesh_remove_calls": controller.mesh_remove_calls,
            "object_new_calls": controller.object_new_calls,
            "object_remove_calls": controller.object_remove_calls,
            "link_calls": controller.link_calls,
        }
    assert results["mesh_new_second"]["mesh_new_calls"] == 2
    assert results["mesh_new_second"]["mesh_remove_calls"] == 1
    assert results["object_new_second"]["mesh_new_calls"] == 2
    assert results["object_new_second"]["mesh_remove_calls"] == 2
    assert results["object_new_second"]["object_new_calls"] == 2
    assert results["collection_link_second"]["link_calls"] == 2
    assert results["collection_link_second"]["mesh_remove_calls"] == 2
    return results


def render_switch_spec(cell):
    return {
        "atlas_layout": {"columns": 3, "rows": 2, "cell_size": cell,
                         "face_order": ["-Z"]},
        "rooms": [
            {"material": "interior_map_switch_test_f0",
             "atlas": "switch_f0.png",
             "box_min": [0.0, 0.0, 0.0], "box_max": [2.0, 2.0, 1.4]},
            {"material": "interior_map_switch_test_f1",
             "atlas": "switch_f1.png",
             "box_min": [0.0, 0.0, 3.2], "box_max": [2.0, 2.0, 4.6]},
        ],
    }


def case_render_floor_switch_success(interior_map, out):
    out = out / "switch-success"
    out.mkdir(parents=True, exist_ok=True)
    scene = build_switch_scene()
    before = scene_snapshot(scene)
    baseline_objects = set(before["objects"])
    baseline_meshes = set(before["meshes"])
    original_face_order = interior_map.FACE_ORDER
    original_activate = interior_map._activate_floor_capture
    original_restore = interior_map._restore_floor_capture
    activations = []
    restores = []

    def activate_spy(b, s, floor_z):
        extra_objects = sorted(
            item.name for item in bpy.data.objects
            if item.name not in baseline_objects)
        extra_meshes = sorted(
            item.name for item in bpy.data.meshes
            if item.name not in baseline_meshes)
        activations.append({"floor_z": floor_z, "extra_objects": extra_objects,
                            "extra_meshes": extra_meshes})
        return original_activate(b, s, floor_z)

    def restore_spy(b, restore, temporary, meshes=None):
        restores.append((id(restore), id(temporary)))
        if meshes is None:
            return original_restore(b, restore, temporary)
        return original_restore(b, restore, temporary, meshes)

    interior_map.FACE_ORDER = ("-Z",)
    interior_map._activate_floor_capture = activate_spy
    interior_map._restore_floor_capture = restore_spy
    try:
        interior_map.render_interior_map_atlases(
            render_switch_spec(16), out, scene)
    finally:
        interior_map.FACE_ORDER = original_face_order
        interior_map._activate_floor_capture = original_activate
        interior_map._restore_floor_capture = original_restore
    after = scene_snapshot(scene)
    assert_snapshots_equal(before, after, "switch success render")
    assert [entry["floor_z"] for entry in activations] == [0.0, 3.2], activations
    for entry in activations:
        assert entry["extra_objects"] == [], entry
        assert entry["extra_meshes"] == [], entry
    assert len(restores) == 2, restores
    assert len(set(restores)) == len(restores), restores
    atlases = sorted(path.name for path in out.glob("*.png"))
    assert atlases == ["switch_f0.png", "switch_f1.png"], atlases
    return {"activations": activations, "restores": len(restores),
            "atlases": atlases}


def case_render_floor_switch_failure(interior_map, out):
    out = out / "switch-failure"
    out.mkdir(parents=True, exist_ok=True)
    scene = build_switch_scene()
    before = scene_snapshot(scene)
    original_face_order = interior_map.FACE_ORDER
    original_activate = interior_map._activate_floor_capture
    original_restore = interior_map._restore_floor_capture
    original_selection = interior_map._floor_capture_selection
    injected = InjectedFloorCaptureError("floor-switch-partial")
    state = {"activations": 0, "selection_calls": 0, "raised": False,
             "restores": []}

    def selection_wrapper(obj, floor_z):
        if state["activations"] == 2:
            state["selection_calls"] += 1
            changed = [
                name for name, info in before["objects"].items()
                if info["type"] == "MESH"
                and bpy.data.objects[name].hide_render != info["hide_render"]]
            if changed and not state["raised"]:
                state["raised"] = True
                state["changed_hidden"] = changed
                raise injected
        return original_selection(obj, floor_z)

    def activate_wrapper(b, s, floor_z):
        state["activations"] += 1
        return original_activate(b, s, floor_z)

    def restore_wrapper(b, restore, temporary, meshes=None):
        state["restores"].append((id(restore), id(temporary)))
        if meshes is None:
            return original_restore(b, restore, temporary)
        return original_restore(b, restore, temporary, meshes)

    interior_map.FACE_ORDER = ("-Z",)
    interior_map._activate_floor_capture = activate_wrapper
    interior_map._restore_floor_capture = restore_wrapper
    interior_map._floor_capture_selection = selection_wrapper
    try:
        assert_original_exception(
            injected, interior_map.render_interior_map_atlases,
            render_switch_spec(16), out, scene)
    finally:
        interior_map.FACE_ORDER = original_face_order
        interior_map._activate_floor_capture = original_activate
        interior_map._restore_floor_capture = original_restore
        interior_map._floor_capture_selection = original_selection
    assert state["activations"] == 2, state
    assert state["raised"] is True, state
    assert state["changed_hidden"], state
    assert len(state["restores"]) == 2, state["restores"]
    assert len(set(state["restores"])) == len(state["restores"]), state["restores"]
    after = scene_snapshot(scene)
    assert_snapshots_equal(before, after, "switch failure render")
    return {"activations": state["activations"],
            "selection_calls": state["selection_calls"],
            "changed_hidden_at_failure": state["changed_hidden"],
            "restore_manifests": len(state["restores"]),
            "unique_restore_manifests": len(set(state["restores"]))}


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = Path(args[0] if args else "interior-map-fault-injection-test").resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "scripts"))
    from city_building import interior_map

    results = {}
    results["success_and_duplicate_cleanup"] = \
        case_success_and_duplicate_cleanup(interior_map)
    results["failure_after_first_hide"] = \
        case_failure_after_first_hide(interior_map)
    results["failure_after_partial_temp"] = \
        case_failure_after_partial_temp(interior_map)
    results["partial_creation_faults"] = \
        case_partial_creation_faults(interior_map)
    results["render_floor_switch_success"] = \
        case_render_floor_switch_success(interior_map, out)
    results["render_floor_switch_failure"] = \
        case_render_floor_switch_failure(interior_map, out)

    report = {"all_passed": True, "cases": results}
    (out / "floor_capture_fault_injection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("FLOOR_CAPTURE_FAULT_INJECTION_PASS",
          json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        print("FLOOR_CAPTURE_FAULT_INJECTION_FAIL", repr(error), flush=True)
        raise
