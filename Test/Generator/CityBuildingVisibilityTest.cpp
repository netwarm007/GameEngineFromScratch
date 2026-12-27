#include "BuildingVisibility.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using My::BuildingVisibility;

void Expect(bool passes, const char* message) {
    if (!passes) throw std::runtime_error(message);
}

void CheckTraversal() {
    std::istringstream input(R"(GEFS_VISIBILITY 1
cell entry -1 -2 0 1 4 3
cell hall 1 -2 0 3 4 3
cell straight 3 -2 0 5 1 3
cell around_corner 3 1 0 5 4 3
cell upper 1 -2 3 3 4 6
portal 0 1 0 -1 -1 0 1 3
portal 1 2 0 1 -0.5 0 0.5 3
blocker 1 swing 1 -0.5 0 1.57079633 0.97 -0.5 0 1.03 0.5 3
portal 2 4 0 3 2 0 3 3
portal 2 3 0 3 -0.5 0 0.5 3
portal 2 5 2 3 1 -1 3 1
batch floor0 inside 1 3
batch floor0 shared 2 1 2
batch detail0 corner 1 4
batch detail1 straight 1 3
batch detail2 hall 1 2
)");
    const BuildingVisibility graph(input);
    const BuildingVisibility::View forward{{0, 0, 1.5}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1};
    const auto closed = graph.VisibleCells(forward, [](const auto&) { return 0.; });
    Expect(closed[1] && !closed[2] && !closed[3], "closed opaque door did not stop traversal");
    const auto half = graph.VisibleCells(forward, [](const auto&) { return .35; });
    Expect(half[2] && half[3] && !half[4], "open sightline was dropped or escaped around a corner");
    Expect(graph.BatchVisible("floor0", "inside", half) && !graph.BatchVisible("floor0", "inside", closed) &&
           graph.BatchVisible("floor0", "shared", closed) &&
           !graph.BatchVisible("detail0", "corner", half) &&
           graph.BatchVisible("shell", "untagged", half), "batch ownership did not follow cell visibility");
    auto otherView = forward;
    otherView.forward = {-1, 0, 0};
    const auto away = graph.VisibleCells(otherView, [](const auto&) { return 1.; });
    Expect(!away[2] && away[0], "turning away did not remove the interior from the draw mask");
    const auto opened = [](const auto&) { return 1.; };
    const auto shut = [](const auto&) { return 0.; };
    Expect(graph.DetailPriority("detail1", forward, half, opened) == 2 &&
           graph.DetailPriority("detail2", forward, closed, opened) == 1 &&
           graph.DetailPriority("detail2", forward, closed, shut) == 0 &&
           graph.DetailPriority("detail2", otherView, closed, opened) == 0 &&
           graph.DetailPriority("detail1", forward, BuildingVisibility::Mask(graph.CellCount(), true), opened) == 0,
           "speculation did not distinguish visible, adjacent, blocked or fail-open cells");
    otherView = {{2, 0, 1.5}, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}, 1, 1};
    Expect(graph.VisibleCells(otherView, [](const auto&) { return 0.; })[5],
           "horizontal portal did not reveal the upper landing");
}

void CheckGlazingAndSlide() {
    std::istringstream input(R"(GEFS_VISIBILITY 1
cell street_shop -2 0 0 2 3 3
cell display -2 3 0 2 5 3
portal 0 1 1 0 -1 0 1 3
blocker 0 slide 0 0 -1 0 -1 -0.03 0 0 0.03 3
blocker 0 slide 0 0 1 0 0 -0.03 0 1 0.03 3
portal 1 2 1 3 -1 0 1 3
blocker 1 glazed 0 3 0 0 -1 2.98 0 1 3.02 1
portal 0 2 1 5 -1 0 1 3
)");
    const BuildingVisibility graph(input);
    const BuildingVisibility::View view{{0, -2, 1.5}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, .4, .4};
    const auto closed = graph.VisibleCells(view, [](const auto&) { return 0.; });
    Expect(!closed[1] && !closed[2], "closed front door leaked through the far facade");
    const auto open = graph.VisibleCells(view, [](const auto& id) { return id == "slide" ? .2 : 0.; });
    Expect(open[1] && open[2], "sliding gap or closed transparent panel did not transmit visibility");
}

void CheckVerticalShutter() {
    std::istringstream input(R"(GEFS_VISIBILITY 2
cell market -2 0 0 2 4 3
portal 0 1 1 0 -1.5 0 1.5 2.4
blocker_z 0 shutter 0 0 0 0 2.4 -1.5 -0.03 0 1.5 0.03 2.4
)");
    const BuildingVisibility graph(input);
    const BuildingVisibility::View view{{0, -2, 1.5}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, .4, .4};
    Expect(!graph.VisibleCells(view, [](const auto&) { return 0.; })[1],
           "closed shutter did not block visibility");
    Expect(graph.VisibleCells(view, [](const auto&) { return .5; })[1] &&
           graph.VisibleCells(view, [](const auto&) { return 1.; })[1],
           "rising shutter did not reveal the opening");
}

void CheckGenerated(const std::filesystem::path& directory) {
    const BuildingVisibility graph(directory / "building.visibility");
    const auto doors = [](const auto&) { return 0.; };
    const auto cell = [&](const std::string& name) {
        for (size_t i = 0; i < graph.CellCount(); ++i) if (graph.CellName(i) == name) return i;
        throw std::runtime_error("Missing generated visibility cell: " + name);
    };
    const BuildingVisibility::View street{{7.2, -2, 1.57}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, .7, .7};
    const auto visible = graph.VisibleCells(street, doors);
    Expect(visible[0] && visible[cell("landing0")] && !visible[cell("home3_0_bath")],
           "street query failed to retain the glazed lobby or cull a hidden room");
    const BuildingVisibility::View stairs{{8.05, 9.0, 1.57}, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}, .6, .6};
    const auto up = graph.VisibleCells(stairs, doors);
    Expect(up[cell("landing0")] && up[cell("landing1")] && !up[cell("home1_1_bath")],
           "generated stair opening did not reveal the upper landing");
    Expect(graph.DetailPriority("detail1", stairs, up, doors) == 2,
           "the generated upper detail could not be predicted from the staircase");
    const BuildingVisibility::View atDoor{{6.15, 7.15, 4.57}, {-1, 0, 0}, {0, 1, 0}, {0, 0, 1}, .1, .1};
    const auto gallery = cell("home1_0_gallery");
    Expect(!graph.VisibleCells(atDoor, doors)[gallery] &&
           graph.VisibleCells(atDoor, [](const auto& id) { return id == "core1_0_door_0" ? 1. : 0.; })[gallery],
           "generated opaque landing door did not control the gallery sightline");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        CheckTraversal();
        CheckGlazingAndSlide();
        CheckVerticalShutter();
        for (int i = 1; i < argc; ++i) CheckGenerated(argv[i]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
